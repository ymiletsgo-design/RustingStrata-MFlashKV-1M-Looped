//! Optional, current-thread attribution for one main-engine benchmark decode.
//! No CUDA calls, callbacks, synchronization, pointers, weights, text or token IDs here.
use std::{cell::Cell, marker::PhantomData, rc::Rc, time::{Duration, Instant}};

#[derive(Clone, Copy)]
pub(super) enum Event { ScoreF32, ScoreQ8, Select, Merge, MailboxDeviceWait, HostAttnCallback, GraphCapture, GraphReplay }
#[derive(Clone, Copy, Default)]
struct Counters { events: [u64; 8], waits: u64, wait_ns: u128, invalid: bool }
thread_local! { static ACTIVE: Cell<Option<Counters>> = const { Cell::new(None) }; }

fn update(f: impl FnOnce(&mut Counters)) {
    ACTIVE.with(|cell| if let Some(mut c) = cell.get() { f(&mut c); cell.set(Some(c)); });
}
pub(super) fn hit(event: Event) {
    update(|c| {
        let v = &mut c.events[event as usize];
        if let Some(n) = v.checked_add(1) { *v = n; } else { c.invalid = true; }
    });
}
// This is the existing Gpu::wait CPU-side operation, not a GPU timestamp.
// Includes bind + existing event record/poll overhead, not every H2D/D2H/worker wait.
pub(super) fn start_wait() -> Option<Instant> { ACTIVE.with(|c| c.get().map(|_| Instant::now())) }
pub(super) fn end_wait(t: Option<Instant>) { if let Some(t) = t { record_wait(t.elapsed()); } }
fn record_wait(dt: Duration) {
    update(|c| match (c.waits.checked_add(1), c.wait_ns.checked_add(dt.as_nanos())) {
        (Some(n), Some(ns)) => { c.waits = n; c.wait_ns = ns; }
        _ => c.invalid = true,
    });
}

/// RAII lease: no cross-thread moves, repeats or serializable handles. Failed decode drops the data.
pub struct Scope { active: bool, _thread: PhantomData<Rc<()>> }
impl Scope {
    pub fn begin(single_cuda_part: bool) -> Option<Self> {
        if !single_cuda_part || std::env::var_os("STRATA_BENCH_DECODE_PHASES").as_deref() != Some(std::ffi::OsStr::new("1"))
            || std::env::var_os("STRATA_CUDA_SYNC").is_some() { return None; }
        Self::open()
    }
    fn open() -> Option<Self> {
        ACTIVE.with(|cell| {
            if let Some(mut outer) = cell.get() { outer.invalid = true; cell.set(Some(outer)); return None; }
            cell.set(Some(Counters::default())); Some(Self { active: true, _thread: PhantomData })
        })
    }
    /// No receipt for overflow, a nested scope, an empty reply or an unusable clock window.
    pub fn finish(mut self, pp: usize, rep0: usize, accepted: usize, wall: Duration) -> Option<String> {
        self.active = false;
        let c = ACTIVE.with(Cell::take)?;
        if c.invalid || accepted == 0 || wall.is_zero() || c.wait_ns > wall.as_nanos() { return None; }
        let [score_f32, score_q8, sel, merge, mb, cb, captures, replays] = c.events;
        // A replay skips Rust launch sites; capture records patterns, not eager launches.
        // Never extrapolate or silently report zeroes for graph-internal work.
        let submissions = if captures != 0 || replays != 0 { "null".to_owned() } else {
            format!(r#"{{"qsa_score_f32":{score_f32},"qsa_score_q8":{score_q8},"qsa_select":{sel},"attn_merge":{merge},"ha_wait_device":{mb},"host_attn_callback":{cb}}}"#)
        };
        // All interpolated values are unsigned integers or the fixed JSON above.
        Some(format!(r#"{{"schema":"strata.bench.decode_phase.v1","scope":"single_cuda_part_bench_caller_thread","prompt_tokens":{pp},"rep_zero_based":{rep0},"returned_output_tokens":{accepted},"decode_wall_ns":{},"cuda_wait_completed_calls":{},"cuda_wait_host_inclusive_ns":{},"graph_captures_started":{captures},"cached_graph_launch_submissions":{replays},"eager_host_submissions":{submissions},"gpu_phase_durations_ns":null,"all_host_wait_ns":null}}"#,wall.as_nanos(),c.waits,c.wait_ns))
    }
}
impl Drop for Scope {
    fn drop(&mut self) { if self.active { ACTIVE.with(|cell| cell.set(None)); } }
}

#[cfg(test)]
mod tests {
    use super::*;
    const WALL: Duration = Duration::from_nanos(50);
    #[test]
    fn eager_counts_and_inclusive_host_wait_are_distinct() {
        let s = Scope::open().unwrap();
        for e in [Event::ScoreQ8, Event::Select, Event::Select, Event::Merge, Event::MailboxDeviceWait,
                  Event::HostAttnCallback] { hit(e); }
        record_wait(Duration::from_nanos(12)); record_wait(Duration::from_nanos(5));
        let j = s.finish(1000, 3, 5, WALL).unwrap();
        for field in [r#""qsa_score_f32":0"#,r#""qsa_score_q8":1"#,r#""qsa_select":2"#,r#""attn_merge":1"#,
                      r#""ha_wait_device":1"#,r#""host_attn_callback":1"#,r#""cuda_wait_completed_calls":2"#,
                      r#""cuda_wait_host_inclusive_ns":17"#,r#""returned_output_tokens":5"#,r#""decode_wall_ns":50"#,
                      r#""gpu_phase_durations_ns":null"#,r#""all_host_wait_ns":null"#] { assert!(j.contains(field)); }
    }
    #[test]
    fn either_graph_path_nulls_all_device_submission_detail() {
        for event in [Event::GraphCapture, Event::GraphReplay] {
            let s = Scope::open().unwrap(); hit(Event::ScoreF32); hit(event);
            let j = s.finish(2, 0, 1, WALL).unwrap();
            assert!(j.contains(r#""eager_host_submissions":null"#)); assert!(!j.contains(r#""qsa_score_f32""#));
        }
    }
    #[test]
    fn nested_cancelled_empty_overflow_and_out_of_scope_refused() {
        assert!(start_wait().is_none()); hit(Event::Merge);
        let s = Scope::open().unwrap(); assert!(Scope::open().is_none());
        assert!(s.finish(2,0,1,WALL).is_none());
        let s = Scope::open().unwrap(); hit(Event::Merge); drop(s);
        let j = Scope::open().unwrap().finish(2,0,1,WALL).unwrap();
        assert!(j.contains(r#""attn_merge":0"#));
        assert!(Scope::open().unwrap().finish(2,0,0,WALL).is_none());
        assert!(Scope::open().unwrap().finish(2,0,1,Duration::ZERO).is_none());
        let s = Scope::open().unwrap(); record_wait(Duration::from_secs(2));
        assert!(s.finish(2,0,1,WALL).is_none());
        let s = Scope::open().unwrap(); update(|c| c.events[Event::Select as usize]=u64::MAX);
        hit(Event::Select); assert!(s.finish(2,0,1,WALL).is_none());
    }
    #[test]
    fn another_thread_never_contributes_to_this_lease() {
        let s = Scope::open().unwrap();
        std::thread::spawn(|| { hit(Event::Select); assert!(start_wait().is_none()); }).join().unwrap();
        assert!(s.finish(2,0,1,WALL).unwrap().contains(r#""qsa_select":0"#));
    }
}
