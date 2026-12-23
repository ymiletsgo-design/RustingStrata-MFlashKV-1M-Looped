//! Opt-in zero-overhead host-side decode phase profiler (`STRATA_FASTLY_PROF=1`).
//!
//! Tracks exact per-request deltas for:
//! - CPU expert worker busy time, mailbox writes/reads, hits/misses
//! - MFlashKV LRU planning time vs NVMe overlapped read time, hits/misses/evictions, SSD pages
//! - PLE embedding lookup time
//! - MFlashKV dirty flush sync count and duration
//! - MTP verify/draft round counts and accepted tokens
//!
//! When `STRATA_FASTLY_PROF` is unset or "0", every hook is a single relaxed atomic bool check.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::OnceLock;

static LEVEL: OnceLock<u8> = OnceLock::new();

#[inline]
pub fn level() -> u8 {
    *LEVEL.get_or_init(|| {
        std::env::var("STRATA_FASTLY_PROF")
            .ok()
            .and_then(|v| v.parse::<u8>().ok())
            .unwrap_or(0)
    })
}

#[inline]
pub fn enabled() -> bool {
    level() >= 1
}

pub static IN_DECODE: AtomicBool = AtomicBool::new(false);

pub static MFKV_CB_CALLS: AtomicU64 = AtomicU64::new(0);
pub static MFKV_LRU_NS: AtomicU64 = AtomicU64::new(0);
pub static MFKV_READ_NS: AtomicU64 = AtomicU64::new(0);
pub static MFKV_MISS_BLKS: AtomicU64 = AtomicU64::new(0);
pub static MFKV_FLUSH_CALLS: AtomicU64 = AtomicU64::new(0);
pub static MFKV_FLUSH_NS: AtomicU64 = AtomicU64::new(0);
pub static MFKV_FLUSH_SYNCS: AtomicU64 = AtomicU64::new(0);
pub static MFKV_L2_HITS: AtomicU64 = AtomicU64::new(0);
pub static MFKV_L2_MISSES: AtomicU64 = AtomicU64::new(0);

pub static PLE_CALLS: AtomicU64 = AtomicU64::new(0);
pub static PLE_NS: AtomicU64 = AtomicU64::new(0);

pub static DECODE_ROUNDS: AtomicU64 = AtomicU64::new(0);
pub static DECODE_EMBED_NS: AtomicU64 = AtomicU64::new(0);
pub static DECODE_PASS_NS: AtomicU64 = AtomicU64::new(0);
pub static DECODE_WAIT_NS: AtomicU64 = AtomicU64::new(0);
pub static DECODE_AFTER_NS: AtomicU64 = AtomicU64::new(0);
pub static DECODE_MTP_NS: AtomicU64 = AtomicU64::new(0);
pub static DECODE_MTP_CALLS: AtomicU64 = AtomicU64::new(0);

#[derive(Clone, Copy, Debug, Default)]
pub struct Snapshot {
    pub mfkv_cb_calls: u64,
    pub mfkv_lru_ns: u64,
    pub mfkv_read_ns: u64,
    pub mfkv_miss_blks: u64,
    pub mfkv_flush_calls: u64,
    pub mfkv_flush_ns: u64,
    pub mfkv_flush_syncs: u64,
    pub mfkv_l2_hits: u64,
    pub mfkv_l2_misses: u64,
    pub ple_calls: u64,
    pub ple_ns: u64,
    pub decode_rounds: u64,
    pub decode_embed_ns: u64,
    pub decode_pass_ns: u64,
    pub decode_wait_ns: u64,
    pub decode_after_ns: u64,
    pub decode_mtp_ns: u64,
    pub decode_mtp_calls: u64,
}

impl Snapshot {
    pub fn take() -> Self {
        Self {
            mfkv_cb_calls: MFKV_CB_CALLS.load(Ordering::Relaxed),
            mfkv_lru_ns: MFKV_LRU_NS.load(Ordering::Relaxed),
            mfkv_read_ns: MFKV_READ_NS.load(Ordering::Relaxed),
            mfkv_miss_blks: MFKV_MISS_BLKS.load(Ordering::Relaxed),
            mfkv_flush_calls: MFKV_FLUSH_CALLS.load(Ordering::Relaxed),
            mfkv_flush_ns: MFKV_FLUSH_NS.load(Ordering::Relaxed),
            mfkv_flush_syncs: MFKV_FLUSH_SYNCS.load(Ordering::Relaxed),
            mfkv_l2_hits: MFKV_L2_HITS.load(Ordering::Relaxed),
            mfkv_l2_misses: MFKV_L2_MISSES.load(Ordering::Relaxed),
            ple_calls: PLE_CALLS.load(Ordering::Relaxed),
            ple_ns: PLE_NS.load(Ordering::Relaxed),
            decode_rounds: DECODE_ROUNDS.load(Ordering::Relaxed),
            decode_embed_ns: DECODE_EMBED_NS.load(Ordering::Relaxed),
            decode_pass_ns: DECODE_PASS_NS.load(Ordering::Relaxed),
            decode_wait_ns: DECODE_WAIT_NS.load(Ordering::Relaxed),
            decode_after_ns: DECODE_AFTER_NS.load(Ordering::Relaxed),
            decode_mtp_ns: DECODE_MTP_NS.load(Ordering::Relaxed),
            decode_mtp_calls: DECODE_MTP_CALLS.load(Ordering::Relaxed),
        }
    }

    pub fn format_delta(
        &self,
        after: &Self,
        tokens: usize,
        decode_ms: f64,
        cpu_busy_ms: f64,
        hits: usize,
        misses: usize,
        draft_made: usize,
        draft_acc: usize,
        mf_hits: u64,
        mf_misses: u64,
        mf_evicts: u64,
        mf_ssd_read_blks: u64,
        mf_ssd_read_ms: f64,
        mf_ssd_write_blks: u64,
    ) -> String {
        let d = |a: u64, b: u64| b.saturating_sub(a);
        let ms = |ns: u64| ns as f64 / 1e6;
        let t = tokens.max(1) as f64;
        let rounds = d(self.decode_rounds, after.decode_rounds);
        let e = if rounds > 0 { tokens as f64 / rounds as f64 } else { 0.0 };
        let cb_calls = d(self.mfkv_cb_calls, after.mfkv_cb_calls);
        let lru_ms = ms(d(self.mfkv_lru_ns, after.mfkv_lru_ns));
        let mread_ms = ms(d(self.mfkv_read_ns, after.mfkv_read_ns));
        let mmiss = d(self.mfkv_miss_blks, after.mfkv_miss_blks);
        let fcalls = d(self.mfkv_flush_calls, after.mfkv_flush_calls);
        let fms = ms(d(self.mfkv_flush_ns, after.mfkv_flush_ns));
        let fsync = d(self.mfkv_flush_syncs, after.mfkv_flush_syncs);
        let l2_hit = d(self.mfkv_l2_hits, after.mfkv_l2_hits);
        let l2_miss = d(self.mfkv_l2_misses, after.mfkv_l2_misses);
        let ple_ms = ms(d(self.ple_ns, after.ple_ns));
        let ple_n = d(self.ple_calls, after.ple_calls);
        let emb_ms = ms(d(self.decode_embed_ns, after.decode_embed_ns));
        let pass_ms = ms(d(self.decode_pass_ns, after.decode_pass_ns));
        let wait_ms = ms(d(self.decode_wait_ns, after.decode_wait_ns));
        let aft_ms = ms(d(self.decode_after_ns, after.decode_after_ns));
        let mtp_ms = ms(d(self.decode_mtp_ns, after.decode_mtp_ns));
        let mtp_n = d(self.decode_mtp_calls, after.decode_mtp_calls);
        let exp_tot = hits + misses;
        let exp_pct = if exp_tot > 0 { 100.0 * hits as f64 / exp_tot as f64 } else { 0.0 };
        let d_pct = if draft_made > 0 { 100.0 * draft_acc as f64 / draft_made as f64 } else { 0.0 };
        format!(
            "FASTLY_PROF tok={tokens} ms={decode_ms:.2} tps={:.2} rounds={rounds} E={e:.2} \
             draft={draft_acc}/{draft_made}({d_pct:.1}%) exp_hit={hits}/{exp_tot}({exp_pct:.1}%) \
             cpu_busy_ms={cpu_busy_ms:.2}({:.2}/tok) \
             emb_ms={emb_ms:.2} ple_ms={ple_ms:.2}({ple_n}) pass_sub_ms={pass_ms:.2} \
             gpu_wait_ms={wait_ms:.2}({:.2}/tok) after_ms={aft_ms:.2} mtp_ms={mtp_ms:.2}({mtp_n}) \
             mfkv_cb={cb_calls} lru_ms={lru_ms:.2} nvme_cb_ms={mread_ms:.2} miss_blks={mmiss} \
             mf_hit={mf_hits} mf_miss={mf_misses} mf_evict={mf_evicts} \
             ssd_r_blks={mf_ssd_read_blks} ssd_r_ms={mf_ssd_read_ms:.2} ssd_w_blks={mf_ssd_write_blks} \
             l2_hit={l2_hit} l2_miss={l2_miss} \
             flush={fcalls}({fms:.2}ms,{fsync}syncs)",
            1000.0 * tokens as f64 / decode_ms.max(0.001),
            cpu_busy_ms / t,
            wait_ms / t,
        )
    }
}
