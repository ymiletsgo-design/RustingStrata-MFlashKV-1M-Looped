//! Private, opt-in measurement. Never sends token IDs to HTTP clients or logs.
//! This is an identity witness, not evidence of speed, NVMe I/O or target hardware.
use std::{
    io::{self, Read, Write},
    net::{SocketAddr, TcpStream},
    sync::OnceLock,
    time::{Duration, Instant},
};

const LIMIT: usize = 4096;
const TIMEOUT: Duration = Duration::from_secs(8);

// ASCII, fixed-size random nonces; no cipher or home-made hash.
type Nonce = [u8; 32];
fn nonce(s: &str) -> Option<Nonce> {
    let n: Nonce = s.as_bytes().try_into().ok()?;
    n.iter().all(|&c| matches!(c, b'0'..=b'9' | b'a'..=b'f')).then_some(n)
}

struct Sink {
    port: u16,
    session: Nonce,
    receiver: Nonce,
}
fn sink() -> Option<&'static Sink> {
    static SINK: OnceLock<Option<Sink>> = OnceLock::new();
    SINK.get_or_init(|| {
        let port = std::env::var("FASTLY_ACCEPT_PORT").ok()?.parse::<u16>().ok()?;
        let session = nonce(&std::env::var("FASTLY_ACCEPT_SESSION").ok()?)?;
        let receiver = nonce(&std::env::var("FASTLY_ACCEPT_RECEIVER").ok()?)?;
        if port == 0 || session == receiver { return None; }
        Some(Sink { port, session, receiver })
    }).as_ref()
}

pub(crate) struct Capture {
    sink: &'static Sink,
    trial: Nonce,
    seq: u64,
    server_port: u16,
    client_port: u16,
    entries: Vec<(u32, u64)>,
    start: Instant,
    invalid: bool,
}

impl Capture {
    // Caller has already applied auth, Host, non-proxy Origin and stream-route checks.
    pub(crate) fn new(w: &TcpStream, seq: usize, n: usize, trial: Option<&str>) -> Option<Self> {
        let trial = nonce(trial?)?;
        let sink = sink()?;
        let a = w.local_addr().ok()?;
        let b = w.peer_addr().ok()?;
        let host = std::net::IpAddr::V4(std::net::Ipv4Addr::LOCALHOST);
        if a.ip() != host || b.ip() != host || !(1..=LIMIT).contains(&n) { return None; }
        Some(Self { sink, trial, seq: seq.try_into().ok()?, server_port:a.port(), client_port:b.port(),
            entries:Vec::with_capacity(n), start:Instant::now(), invalid:false })
    }
    pub(crate) fn start_decode(&mut self, start: Instant) { self.start = start; }
    pub(crate) fn committed(&mut self, id: u32) {
        if self.entries.len() >= self.entries.capacity() || self.entries.len() == LIMIT {
            self.invalid = true;
        } else if let Ok(ns) = self.start.elapsed().as_nanos().try_into() {
            self.entries.push((id, ns));
        } else { self.invalid = true; }
    }
    pub(crate) fn forced(&mut self) { self.invalid = true; }

    // Only AFTER terminal HTTP usage + [DONE] have been written and the HTTP send half shut down.
    // Probe and authenticate the private receiver BEFORE any IDs or per-token times leave memory.
    pub(crate) fn deliver(self, out: &[u32]) -> io::Result<()> {
        if self.invalid || out.is_empty() || out.len() > LIMIT ||
            !self.entries.iter().map(|(id,_)| id).eq(out.iter()) { return Ok(()); }
        let deadline = Instant::now() + TIMEOUT;
        let left = || deadline.checked_duration_since(Instant::now())
            .filter(|t| !t.is_zero()).ok_or_else(|| io::Error::from(io::ErrorKind::TimedOut));
        let addr = SocketAddr::from(([127,0,0,1], self.sink.port));
        let mut s = TcpStream::connect_timeout(&addr, left()?)?;
        let mut header = Vec::with_capacity(88);
        header.extend_from_slice(b"FAR1");
        header.extend_from_slice(&self.sink.session);
        header.extend_from_slice(&self.trial);
        header.extend_from_slice(&std::process::id().to_le_bytes());
        header.extend_from_slice(&self.server_port.to_le_bytes());
        header.extend_from_slice(&self.client_port.to_le_bytes());
        header.extend_from_slice(&self.seq.to_le_bytes());
        header.extend_from_slice(&(out.len() as u32).to_le_bytes());
        let send = |s: &mut TcpStream, mut buf: &[u8]| -> io::Result<()> {
            while !buf.is_empty() {
                s.set_write_timeout(Some(left()?))?;
                match s.write(buf)? {
                    0 => return Err(io::ErrorKind::WriteZero.into()),
                    n => buf = &buf[n..],
                }
            }
            Ok(())
        };
        send(&mut s, &header)?;
        let mut ack = [0u8; 68];
        let mut pos = 0;
        while pos < ack.len() {
            s.set_read_timeout(Some(left()?))?;
            let n = s.read(&mut ack[pos..])?;
            if n == 0 { return Err(io::ErrorKind::UnexpectedEof.into()); }
            pos += n;
        }
        if &ack[..4] != b"FAA1" || ack[4..36] != self.sink.receiver || ack[36..] != self.trial {
            return Err(io::ErrorKind::PermissionDenied.into());
        }
        let mut body = Vec::with_capacity(out.len() * 12);
        for (t, ns) in self.entries {
            body.extend_from_slice(&t.to_le_bytes());
            body.extend_from_slice(&ns.to_le_bytes());
        }
        send(&mut s, &body)?;
        s.shutdown(std::net::Shutdown::Write)
    }
}

#[cfg(test)]
mod tests;
