//! All IDs and capabilities here are fixed test values. No engine, external endpoint or model.
use super::*;
use std::net::TcpListener;
use std::time::Duration;

fn cap(sink: &'static Sink, n: usize) -> Capture {
    Capture { sink, trial: [b'3'; 32], seq: 258, server_port: 772, client_port: 1029,
        entries: Vec::with_capacity(n), start: Instant::now(), invalid: false }
}
fn local() -> TcpListener {
    TcpListener::bind(("127.0.0.1", 0)).expect("local test listener")
}
fn at(cell: &'static OnceLock<Sink>, l: &TcpListener) -> &'static Sink {
    cell.get_or_init(|| Sink { port: l.local_addr().unwrap().port(), session: [b'1'; 32], receiver: [b'2'; 32] })
}

#[test]
fn explicit_process_config_and_request_bounds() {
    // OnceLock is process-wide. Use fresh test subprocesses, never mutate the parallel test runner's environment.
    const MODE: &str = "STRATA_TEST_PRIVATE_CAPTURE_CHILD_MODE";
    if let Ok(mode) = std::env::var(MODE) {
        let l = local();
        let _client = TcpStream::connect(l.local_addr().unwrap()).unwrap();
        let w = l.accept().unwrap().0;
        let trial = "3".repeat(32);
        let make = |n, tr: Option<&str>| Capture::new(&w, 19, n, tr);
        if mode == "on" {
            assert!(make(1, Some(&trial)).is_some());
            assert!(make(LIMIT, Some(&trial)).is_some());
            assert!(make(0, Some(&trial)).is_none() && make(LIMIT+1, Some(&trial)).is_none());
            assert!(make(1, None).is_none());
            for bad in ["3".repeat(31), "3".repeat(33), "F".repeat(32), "x".repeat(32)] {
                assert!(make(1, Some(&bad)).is_none());
            }
        } else {
            assert!(matches!(mode.as_str(), "off" | "equal"));
            assert!(make(1, Some(&trial)).is_none());
        }
        return;
    }
    for mode in ["off", "equal", "on"] {
        let mut cmd = std::process::Command::new(std::env::current_exe().unwrap());
        cmd.args(["--exact", "private_accepted::tests::explicit_process_config_and_request_bounds"])
            .env(MODE, mode).env_remove("FASTLY_ACCEPT_PORT")
            .env_remove("FASTLY_ACCEPT_SESSION").env_remove("FASTLY_ACCEPT_RECEIVER");
        if mode != "off" {
            cmd.env("FASTLY_ACCEPT_PORT","1").env("FASTLY_ACCEPT_SESSION","1".repeat(32))
                .env("FASTLY_ACCEPT_RECEIVER", if mode == "on" { "2" } else { "1" }.repeat(32));
        }
        let result = cmd.output().expect("start isolated test");
        assert!(result.status.success() && String::from_utf8_lossy(&result.stdout).contains("1 passed;"),
            "isolated gate test did not pass exactly one case");
    }
}

#[test]
fn excluded_sequences_do_not_open_a_private_connection() {
    static S: OnceLock<Sink> = OnceLock::new();
    let l = local(); l.set_nonblocking(true).unwrap(); let s = at(&S, &l);
    cap(s, 1).deliver(&[]).unwrap();
    let mut c = cap(s,2); c.committed(11); c.committed(22); c.deliver(&[22,11]).unwrap();
    let mut c = cap(s,1); c.committed(11); c.forced(); c.deliver(&[11]).unwrap();
    let mut c = cap(s,LIMIT); for _ in 0..=LIMIT { c.committed(11); }
    assert!(c.invalid && c.entries.len() == LIMIT);
    c.deliver(&vec![11;LIMIT]).unwrap();
    assert!(matches!(l.accept(),Err(e) if e.kind()==io::ErrorKind::WouldBlock),
        "invalid sample opened a private connection");
}

#[test]
fn only_acknowledged_ordered_entries_reach_the_receiver() {
    static S: OnceLock<Sink> = OnceLock::new();
    let l = local(); l.set_nonblocking(true).unwrap(); let s = at(&S, &l);
    for valid_ack in [false,true] {
        let receiver = l.try_clone().unwrap();
        let worker = std::thread::spawn(move || {
            // A broken producer must fail this test, not leave a blocking accept behind.
            let end = Instant::now() + Duration::from_secs(3);
            let mut wire = loop {
                match receiver.accept() {
                    Ok((c,_)) => break c,
                    Err(e) if e.kind()==io::ErrorKind::WouldBlock && Instant::now()<end =>
                        std::thread::sleep(Duration::from_millis(2)),
                    _ => panic!("missing local test connection"),
                }
            };
            wire.set_nonblocking(false).unwrap();
            wire.set_read_timeout(Some(Duration::from_secs(3))).unwrap();
            wire.set_write_timeout(Some(Duration::from_secs(3))).unwrap();
            let mut h = [0;88]; wire.read_exact(&mut h).unwrap();
            assert!(h[0..4]==*b"FAR1" && h[4..36]==[b'1';32] && h[36..68]==[b'3';32]);
            assert!(h[68..72]==std::process::id().to_le_bytes() && h[72..74]==772u16.to_le_bytes() &&
                h[74..76]==1029u16.to_le_bytes() && h[76..84]==258u64.to_le_bytes() && h[84..88]==2u32.to_le_bytes());
            let mut ack = [b'3';68]; ack[..4].copy_from_slice(b"FAA1");
            ack[4..36].fill(if valid_ack { b'2' } else { b'0' });
            wire.write_all(&ack).unwrap();
            let mut body = Vec::new();
            wire.take(25).read_to_end(&mut body).unwrap(); // read through EOF; reject one extra byte
            if valid_ack {
                assert!(body.len()==24 && body[..4]==11u32.to_le_bytes() && body[12..16]==22u32.to_le_bytes());
                assert!(u64::from_le_bytes(body[4..12].try_into().unwrap())<=u64::from_le_bytes(body[16..24].try_into().unwrap()));
            } else { assert!(body.is_empty(),"unacknowledged sample was emitted"); }
        });
        let mut c=cap(s,2); c.start_decode(Instant::now()); c.committed(11); c.committed(22);
        let result=c.deliver(&[11,22]);
        worker.join().expect("local test receiver failed");
        if valid_ack { result.unwrap(); }
        else { assert!(matches!(result,Err(e) if e.kind()==io::ErrorKind::PermissionDenied)); }
    }
}
