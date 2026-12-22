//! MFlashKV SSD-backed paged KV cache + Exact-LRU VRAM block planner for QSA sparse attention.
//!
//! Backs full 1M+ token contexts on local NVMe SSD in 4 KiB blocks via our Windows/CUDA port of
//! MiniMax's MFlashKV (`mflashkv_wincuda.dll`), keeping only a compact hot working set of QSA
//! blocks in VRAM. All decode planning runs inside a single `cuLaunchHostFunc` node with ZERO
//! CUDA API calls so CUDA Graphs stay active at full decode speed.

use anyhow::{Context, bail};
use libloading::Library;
use std::ffi::CString;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

pub const PAGE_BYTES: usize = 4096;
pub const QSA_BLK_TOKS: usize = 4;
/// Maximum missed QSA blocks staged in one decode/verify wave (32 MiB / 4 KiB = 8192 pages).
pub const MAX_STAGE_PAGES: usize = 8192;

static CLI_ENABLED: AtomicBool = AtomicBool::new(false);

pub fn set_cli_enabled(v: bool) {
    CLI_ENABLED.store(v, Ordering::Relaxed);
}

/// True when `--mflashkv` or `STRATA_MFLASHKV=1` is set.
pub fn enabled() -> bool {
    CLI_ENABLED.load(Ordering::Relaxed)
        || std::env::var("STRATA_MFLASHKV").is_ok_and(|v| !v.is_empty() && v != "0")
}

/// True when compressed int8 QSA index pool is active (auto-enabled with MFlashKV or `STRATA_QSA_Q8=1`).
pub fn qsa_q8_enabled() -> bool {
    if let Ok(v) = std::env::var("STRATA_QSA_Q8") {
        return !v.is_empty() && v != "0";
    }
    enabled()
}

/// Number of 4-token QSA block slots kept resident in VRAM per attention layer.
/// Default 4096 blocks = 16,384 hot tokens/layer (~99 MB total across 11 layers in q4, 8x top_k=2048).
pub fn pool_blocks(ctx: usize) -> usize {
    let total_blks = ctx.div_ceil(QSA_BLK_TOKS).max(1);
    let want = std::env::var("STRATA_MFLASHKV_SLOTS")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(4096);
    want.clamp(1024.min(total_blks), total_blks)
}

pub fn backing_path() -> PathBuf {
    if let Ok(p) = std::env::var("STRATA_MFLASHKV_PATH") {
        if !p.is_empty() {
            return PathBuf::from(p);
        }
    }
    if let Ok(local) = std::env::var("LOCALAPPDATA") {
        let dir = PathBuf::from(local).join("rusting_strata");
        let _ = std::fs::create_dir_all(&dir);
        return dir.join("mflashkv_cache.bin");
    }
    std::env::temp_dir().join("mflashkv_cache.bin")
}

// ---------------- Dynamic FFI to mflashkv_wincuda.dll ----------------

#[repr(C)]
struct MFlashKvFileOpaque {
    _unused: [u8; 0],
}

#[repr(C)]
#[derive(Default, Clone, Copy, Debug)]
pub struct MFlashKvStats {
    pub read_blocks: u64,
    pub write_blocks: u64,
    pub read_ops: u64,
    pub write_ops: u64,
    pub read_ns: u64,
    pub write_ns: u64,
    pub async_write_blocks: u64,
    pub errors: u64,
}

type FnOpen = unsafe extern "C" fn(*const std::ffi::c_char, u64, i32, i32, i32, u32) -> *mut MFlashKvFileOpaque;
type FnClose = unsafe extern "C" fn(*mut MFlashKvFileOpaque);
type FnRead = unsafe extern "C" fn(*mut MFlashKvFileOpaque, *const u64, *mut u8, u32) -> i32;
type FnWrite = unsafe extern "C" fn(*mut MFlashKvFileOpaque, *const u64, *const u8, u32) -> i32;
type FnWriteAsync = unsafe extern "C" fn(*mut MFlashKvFileOpaque, *const u64, *const u8, u32) -> i32;
type FnDrain = unsafe extern "C" fn(*mut MFlashKvFileOpaque) -> i32;
type FnStats = unsafe extern "C" fn(*const MFlashKvFileOpaque, *mut MFlashKvStats);

struct DllApi {
    _lib: Library,
    open: FnOpen,
    close: FnClose,
    read_blocks: FnRead,
    write_blocks: FnWrite,
    write_blocks_async: FnWriteAsync,
    drain_writes: FnDrain,
    stats: FnStats,
}

unsafe impl Send for DllApi {}
unsafe impl Sync for DllApi {}

static DLL: OnceLock<Result<DllApi, String>> = OnceLock::new();

fn candidate_dll_paths() -> Vec<PathBuf> {
    let mut out = Vec::new();
    if let Ok(p) = std::env::var("STRATA_MFLASHKV_DLL") {
        if !p.is_empty() {
            out.push(PathBuf::from(p));
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            out.push(dir.join("mflashkv_wincuda.dll"));
            if let Some(p2) = dir.parent().and_then(|d| d.parent()) {
                out.push(p2.join("MFlashKV").join("build").join("win_cuda").join("mflashkv_wincuda.dll"));
            }
        }
    }
    out.push(PathBuf::from("mflashkv_wincuda.dll"));
    out.push(PathBuf::from(
        r"C:\Users\Yrik2\Documents\Codex\2026-12-06\04-12-2026-8-56-qwen4\work\MFlashKV\build\win_cuda\mflashkv_wincuda.dll",
    ));
    out
}

fn load_dll() -> anyhow::Result<&'static DllApi> {
    let res = DLL.get_or_init(|| {
        let mut last_err = String::new();
        for p in candidate_dll_paths() {
            let loaded = unsafe { Library::new(&p) };
            match loaded {
                Ok(lib) => unsafe {
                    let open = match lib.get::<FnOpen>(b"mflashkv_file_open\0") {
                        Ok(f) => *f,
                        Err(e) => { last_err = format!("{}: {e}", p.display()); continue; }
                    };
                    let close = match lib.get::<FnClose>(b"mflashkv_file_close\0") {
                        Ok(f) => *f,
                        Err(e) => { last_err = format!("{}: {e}", p.display()); continue; }
                    };
                    let read_blocks = match lib.get::<FnRead>(b"mflashkv_file_read_blocks\0") {
                        Ok(f) => *f,
                        Err(e) => { last_err = format!("{}: {e}", p.display()); continue; }
                    };
                    let write_blocks = match lib.get::<FnWrite>(b"mflashkv_file_write_blocks\0") {
                        Ok(f) => *f,
                        Err(e) => { last_err = format!("{}: {e}", p.display()); continue; }
                    };
                    let write_blocks_async = match lib.get::<FnWriteAsync>(b"mflashkv_file_write_blocks_async\0") {
                        Ok(f) => *f,
                        Err(e) => { last_err = format!("{}: {e}", p.display()); continue; }
                    };
                    let drain_writes = match lib.get::<FnDrain>(b"mflashkv_file_drain_writes\0") {
                        Ok(f) => *f,
                        Err(e) => { last_err = format!("{}: {e}", p.display()); continue; }
                    };
                    let stats = match lib.get::<FnStats>(b"mflashkv_file_stats\0") {
                        Ok(f) => *f,
                        Err(e) => { last_err = format!("{}: {e}", p.display()); continue; }
                    };
                    crate::say!("MFlashKV: loaded {}", p.display());
                    return Ok(DllApi {
                        _lib: lib,
                        open,
                        close,
                        read_blocks,
                        write_blocks,
                        write_blocks_async,
                        drain_writes,
                        stats,
                    });
                },
                Err(e) => last_err = format!("{}: {e}", p.display()),
            }
        }
        Err(format!("failed to load mflashkv_wincuda.dll (last error: {last_err})"))
    });
    match res {
        Ok(api) => Ok(api),
        Err(e) => bail!("{e}"),
    }
}

pub struct SsdStore {
    api: &'static DllApi,
    handle: *mut MFlashKvFileOpaque,
    pub path: PathBuf,
    pub total_pages: u64,
}

unsafe impl Send for SsdStore {}
unsafe impl Sync for SsdStore {}

impl SsdStore {
    pub fn open(path: &Path, total_pages: u64, queue_depth: u32) -> anyhow::Result<Self> {
        let api = load_dll()?;
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                let _ = std::fs::create_dir_all(parent);
            }
        }
        let cpath = CString::new(path.to_string_lossy().as_bytes())
            .context("invalid MFlashKV backing file path")?;
        let no_buf = std::env::var("STRATA_MFLASHKV_BUFFERED").is_err() as i32;
        let handle = unsafe { (api.open)(cpath.as_ptr(), total_pages, 1, 1, no_buf, queue_depth) };
        anyhow::ensure!(
            !handle.is_null(),
            "MFlashKV failed to open NVMe backing file {} ({} pages = {:.2} GiB)",
            path.display(),
            total_pages,
            (total_pages as f64 * PAGE_BYTES as f64) / (1024.0 * 1024.0 * 1024.0)
        );
        Ok(Self {
            api,
            handle,
            path: path.to_path_buf(),
            total_pages,
        })
    }

    #[inline]
    pub fn read_pages(&self, page_ids: &[u64], aligned_dst: *mut u8) -> i32 {
        if page_ids.is_empty() {
            return 0;
        }
        unsafe { (self.api.read_blocks)(self.handle, page_ids.as_ptr(), aligned_dst, page_ids.len() as u32) }
    }

    #[inline]
    pub fn write_pages(&self, page_ids: &[u64], aligned_src: *const u8) -> i32 {
        if page_ids.is_empty() {
            return 0;
        }
        unsafe { (self.api.write_blocks)(self.handle, page_ids.as_ptr(), aligned_src, page_ids.len() as u32) }
    }

    #[inline]
    pub fn write_pages_async(&self, page_ids: &[u64], src: *const u8) -> i32 {
        if page_ids.is_empty() {
            return 0;
        }
        unsafe { (self.api.write_blocks_async)(self.handle, page_ids.as_ptr(), src, page_ids.len() as u32) }
    }

    pub fn drain_writes(&self) {
        unsafe {
            let _ = (self.api.drain_writes)(self.handle);
        }
    }

    pub fn stats(&self) -> MFlashKvStats {
        let mut st = MFlashKvStats::default();
        unsafe { (self.api.stats)(self.handle, &mut st) };
        st
    }
}

impl Drop for SsdStore {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            unsafe { (self.api.close)(self.handle) };
            self.handle = std::ptr::null_mut();
        }
    }
}

// ---------------- Exact-LRU Per-Layer Block Cache Planner ----------------

pub struct LayerPlanner {
    pub layer_ord: usize,
    pub model_layer: usize,
    pub n_logical: usize,
    pub pool_blocks: usize,
    pub k_blk_bytes: usize,
    pub v_blk_bytes: usize,
    pub pages_per_blk: u64,
    pub ssd_base_page: u64,

    // Exact O(1) LRU structures
    logical_to_slot: Vec<i32>,
    slot_to_logical: Vec<i32>,
    prev: Vec<i32>,
    next: Vec<i32>,
    head: i32, // MRU
    tail: i32, // LRU
    free_top: usize,
    pinned_gen: Vec<u64>,
    cur_gen: u64,
    dirty_slot: Vec<bool>,
    /// Logical blocks written in VRAM that have not yet been flushed to SSD: (logical_blk, slot).
    pending_flush: Vec<(u32, i32)>,
    /// Blocks that have been written to SSD at least once (so reading back recovers valid KV).
    on_ssd: Vec<u8>,

    pub hits: u64,
    pub misses: u64,
    pub evictions: u64,
    pub ssd_reads: u64,
    pub ssd_writes: u64,
}

impl LayerPlanner {
    pub fn new(
        layer_ord: usize,
        model_layer: usize,
        n_logical: usize,
        pool_blocks: usize,
        k_blk_bytes: usize,
        v_blk_bytes: usize,
        pages_per_blk: u64,
        ssd_base_page: u64,
    ) -> Self {
        Self {
            layer_ord,
            model_layer,
            n_logical,
            pool_blocks,
            k_blk_bytes,
            v_blk_bytes,
            pages_per_blk,
            ssd_base_page,
            logical_to_slot: vec![-1; n_logical],
            slot_to_logical: vec![-1; pool_blocks],
            prev: vec![-1; pool_blocks],
            next: vec![-1; pool_blocks],
            head: -1,
            tail: -1,
            free_top: 0,
            pinned_gen: vec![0; pool_blocks],
            cur_gen: 1,
            dirty_slot: vec![false; pool_blocks],
            pending_flush: Vec::with_capacity(64),
            on_ssd: vec![0; n_logical.div_ceil(8)],
            hits: 0,
            misses: 0,
            evictions: 0,
            ssd_reads: 0,
            ssd_writes: 0,
        }
    }

    pub fn reset(&mut self) {
        self.logical_to_slot.fill(-1);
        self.slot_to_logical.fill(-1);
        self.prev.fill(-1);
        self.next.fill(-1);
        self.head = -1;
        self.tail = -1;
        self.free_top = 0;
        self.pinned_gen.fill(0);
        self.cur_gen = 1;
        self.dirty_slot.fill(false);
        self.pending_flush.clear();
        self.on_ssd.fill(0);
    }

    /// Truncate logical state past `keep_pos` (used by rollback/restore_state; keeps prefix `< keep_pos` intact!).
    pub fn truncate_after(&mut self, keep_pos: usize) {
        let first_stale = keep_pos.div_ceil(QSA_BLK_TOKS);
        self.pending_flush.retain(|&(b, s)| {
            let keep = (b as usize) < first_stale;
            if !keep {
                self.dirty_slot[s as usize] = false;
            }
            keep
        });
        for s in 0..self.pool_blocks {
            let b = self.slot_to_logical[s];
            if b >= 0 && (b as usize) >= first_stale {
                self.logical_to_slot[b as usize] = -1;
                self.slot_to_logical[s] = -1;
                self.dirty_slot[s] = false;
            }
        }
        if first_stale < self.n_logical {
            let first_byte = first_stale >> 3;
            let rem_bits = first_stale & 7;
            if rem_bits == 0 {
                self.on_ssd[first_byte..].fill(0);
            } else {
                self.on_ssd[first_byte] &= (1u8 << rem_bits) - 1;
                if first_byte + 1 < self.on_ssd.len() {
                    self.on_ssd[first_byte + 1..].fill(0);
                }
            }
        }
    }

    #[inline]
    fn is_on_ssd(&self, b: usize) -> bool {
        (self.on_ssd[b >> 3] & (1u8 << (b & 7))) != 0
    }

    #[inline]
    pub fn mark_on_ssd(&mut self, b: usize) {
        self.on_ssd[b >> 3] |= 1u8 << (b & 7);
    }

    #[inline]
    pub fn ssd_page_of(&self, b: usize, part: u64) -> u64 {
        self.ssd_base_page + (b as u64) * self.pages_per_blk + part
    }

    #[inline]
    fn unlink(&mut self, s: i32) {
        let p = self.prev[s as usize];
        let n = self.next[s as usize];
        if p >= 0 {
            self.next[p as usize] = n;
        } else if self.head == s {
            self.head = n;
        }
        if n >= 0 {
            self.prev[n as usize] = p;
        } else if self.tail == s {
            self.tail = p;
        }
        self.prev[s as usize] = -1;
        self.next[s as usize] = -1;
    }

    #[inline]
    fn push_front(&mut self, s: i32) {
        self.prev[s as usize] = -1;
        self.next[s as usize] = self.head;
        if self.head >= 0 {
            self.prev[self.head as usize] = s;
        } else {
            self.tail = s;
        }
        self.head = s;
    }

    #[inline]
    fn touch(&mut self, s: i32) {
        if self.head != s {
            self.unlink(s);
            self.push_front(s);
        }
    }

    #[inline]
    pub fn begin_step(&mut self) {
        self.cur_gen = self.cur_gen.wrapping_add(1);
        if self.cur_gen == 0 {
            self.pinned_gen.fill(0);
            self.cur_gen = 1;
        }
    }

    /// Ensure logical block `b` has a VRAM slot and pin it for the current step.
    /// Returns `(slot, needs_ssd_read)`.
    pub fn map_block(&mut self, b: usize, for_write_overwrite_full: bool) -> (i32, bool) {
        debug_assert!(b < self.n_logical);
        let cur = self.logical_to_slot[b];
        if cur >= 0 {
            self.pinned_gen[cur as usize] = self.cur_gen;
            self.touch(cur);
            self.hits += 1;
            return (cur, false);
        }
        // Allocate free slot or evict least-recently-used unpinned clean slot.
        let s = if self.free_top < self.pool_blocks {
            let s = self.free_top as i32;
            self.free_top += 1;
            self.push_front(s);
            s
        } else {
            // Walk from LRU tail to find first unpinned & clean slot (fallback: unpinned).
            let mut cand = self.tail;
            let mut fallback = -1i32;
            while cand >= 0 {
                let cu = cand as usize;
                if self.pinned_gen[cu] != self.cur_gen {
                    if !self.dirty_slot[cu] {
                        break;
                    }
                    if fallback < 0 {
                        fallback = cand;
                    }
                }
                cand = self.prev[cu];
            }
            let s = if cand >= 0 {
                cand
            } else if fallback >= 0 {
                fallback
            } else {
                panic!(
                    "MFlashKV pool exhausted on layer {} (pool_blocks={}): increase STRATA_MFLASHKV_SLOTS",
                    self.model_layer, self.pool_blocks
                );
            };
            let old_b = self.slot_to_logical[s as usize];
            if old_b >= 0 {
                self.logical_to_slot[old_b as usize] = -1;
                self.evictions += 1;
            }
            self.dirty_slot[s as usize] = false;
            self.touch(s);
            s
        };
        self.logical_to_slot[b] = s;
        self.slot_to_logical[s as usize] = b as i32;
        self.pinned_gen[s as usize] = self.cur_gen;
        let need_read = !for_write_overwrite_full && self.is_on_ssd(b);
        if need_read {
            self.misses += 1;
        }
        (s, need_read)
    }

    pub fn mark_written(&mut self, b: usize, s: i32) {
        if !self.dirty_slot[s as usize] {
            self.dirty_slot[s as usize] = true;
            self.pending_flush.push((b as u32, s));
        }
    }

    /// Take all currently dirty `(logical_blk, slot)` pairs to flush to SSD; clears dirty flag on them.
    pub fn take_dirty_for_flush(&mut self) -> Vec<(u32, i32)> {
        let mut out = Vec::new();
        self.take_dirty_for_flush_into(&mut out);
        out
    }

    /// Reuse both buffers across flushes without changing order or stale-slot filtering.
    pub(crate) fn take_dirty_for_flush_into(&mut self, out: &mut Vec<(u32, i32)>) {
        out.clear();
        out.reserve(self.pending_flush.len());
        for i in 0..self.pending_flush.len() {
            let (b, s) = self.pending_flush[i];
            if self.slot_to_logical[s as usize] == b as i32 {
                self.dirty_slot[s as usize] = false;
                self.mark_on_ssd(b as usize);
                out.push((b, s));
            }
        }
        self.pending_flush.clear();
    }

    pub fn has_dirty(&self) -> bool {
        !self.pending_flush.is_empty()
    }
}

// ---------------- Decode Callback Context (Zero CUDA API Calls Inside!) ----------------

/// Mapped pinned staging buffers shared across all layers (allocated via `cuMemHostAlloc`).
/// Stores host and device addresses separately — zero UVA assumption (100% Windows WDDM safe!).
pub struct StageBufs {
    pub step_in_h: *mut i32,
    pub step_in_d: u64,
    pub sel_in_h: *mut i32,
    pub sel_in_d: u64,
    pub sel_phys_h: *mut i32,
    pub sel_phys_d: u64,
    /// Control block: `[0]=miss_count, [1..1+TMAX]=write_phys_pos[0..TMAX]`.
    pub ctrl_h: *mut i32,
    pub ctrl_d: u64,
    /// Lock-free GPU<->CPU mailbox (eliminates Windows WDDM cuLaunchHostFunc stalls!).
    /// Words: [0]=req_seq, [1]=stop_flag, [4..6]=ctx_ptr(u64), [16]=done_seq.
    pub mb_h: *mut u32,
    pub mb_d: u64,
    pub seq_d: u64,
    pub miss_slots_h: *mut i32,
    pub miss_slots_d: u64,
    /// 4 KiB-aligned pinned page buffer (`MAX_STAGE_PAGES * 4096` bytes) for NVMe DMA <-> GPU scatter/gather.
    pub pages_h: *mut u8,
    pub pages_d: u64,
    /// Scratch buffers for prefill tile descriptors (phys_blocks, orig_blocks, compact_mask).
    pub pf_phys_h: *mut i32,
    pub pf_phys_d: u64,
    pub pf_orig_h: *mut i32,
    pub pf_orig_d: u64,
    pub pf_mask_h: *mut u32,
    pub pf_mask_d: u64,
    pub pf_write_pos_h: *mut i32,
    pub pf_write_pos_d: u64,
    pub sst: usize,
    pub tmax: usize,
    /// Keeps the underlying `Buf` allocations alive.
    pub _keep: Vec<crate::backend::Buf>,
}

unsafe impl Send for StageBufs {}
unsafe impl Sync for StageBufs {}

/// Passed as `user_data` to `cuLaunchHostFunc` during CUDA Graph decode.
pub struct DecodeCbCtx {
    pub ssd: Arc<SsdStore>,
    pub layer: Arc<Mutex<LayerPlanner>>,
    pub stage_step_in: usize,
    pub stage_sel_in: usize,
    pub stage_sel_phys: usize,
    pub stage_ctrl: usize,
    pub stage_miss_slots: usize,
    pub stage_pages: usize,
    pub nt: usize,
    pub sst: usize,
    pub top_blks: usize,
}

unsafe impl Send for DecodeCbCtx {}
unsafe impl Sync for DecodeCbCtx {}

/// Runs on the host thread inside `cuLaunchHostFunc` during decode (NO CUDA API CALLS!).
pub unsafe extern "C" fn decode_plan_callback(user: *mut std::ffi::c_void) {
    let ctx = unsafe { &*(user as *const DecodeCbCtx) };
    let mut lp = ctx.layer.lock().unwrap();
    lp.begin_step();

    let step_in = unsafe { std::slice::from_raw_parts(ctx.stage_step_in as *const i32, 2 * ctx.nt) };
    let sel_in = unsafe { std::slice::from_raw_parts(ctx.stage_sel_in as *const i32, ctx.nt * ctx.sst) };
    let sel_phys = unsafe { std::slice::from_raw_parts_mut(ctx.stage_sel_phys as *mut i32, ctx.nt * ctx.sst) };
    let ctrl = unsafe { std::slice::from_raw_parts_mut(ctx.stage_ctrl as *mut i32, 64) };
    let miss_slots = unsafe { std::slice::from_raw_parts_mut(ctx.stage_miss_slots as *mut i32, MAX_STAGE_PAGES) };
    let pages_h = ctx.stage_pages as *mut u8;

    let pos0 = step_in[0].max(0) as usize;
    let pages_per_blk = lp.pages_per_blk;

    // Collect (ssd_page_id, dst_slot) for blocks that must be read from NVMe SSD.
    let mut miss_blocks: Vec<(usize, i32)> = Vec::with_capacity(64);

    // 1. Map and pin write slots for the `nt` new tokens at `pos0 .. pos0 + nt`.
    for t in 0..ctx.nt {
        let p = pos0 + t;
        let b = p / QSA_BLK_TOKS;
        let rem = p % QSA_BLK_TOKS;
        // If writing token offset 0 of a fresh block, no need to read prior tokens from SSD.
        let (slot, need_read) = lp.map_block(b, rem == 0);
        if need_read {
            miss_blocks.push((b, slot));
        }
        lp.mark_written(b, slot);
        ctrl[1 + t] = slot * (QSA_BLK_TOKS as i32) + (rem as i32);
    }

    // 2. Map and pin all selected QSA blocks for each of the `nt` tokens.
    // First pass: ensure every referenced block is mapped & pinned before building sel_phys.
    for t in 0..ctx.nt {
        let p = pos0 + t;
        let row_in = &sel_in[t * ctx.sst..(t + 1) * ctx.sst];
        let cnt = row_in[0];
        if cnt < 0 {
            // Dense regime (pos < 4*(top+1)): attend to all positions 0..=p.
            let last_b = p / QSA_BLK_TOKS;
            for b in 0..=last_b {
                let (slot, need_read) = lp.map_block(b, false);
                if need_read {
                    miss_blocks.push((b, slot));
                }
            }
        } else {
            let cnt = (cnt as usize).min(ctx.sst.saturating_sub(1));
            let mut prev_b = usize::MAX;
            for j in 0..cnt {
                let cell = row_in[1 + j].max(0) as usize;
                let b = cell / QSA_BLK_TOKS;
                if b != prev_b {
                    prev_b = b;
                    let (slot, need_read) = lp.map_block(b, false);
                    if need_read {
                        miss_blocks.push((b, slot));
                    }
                }
            }
        }
    }

    // 3. Emit physical cell lists `sel_phys` for `attn_decode` (all blocks are now pinned in VRAM).
    for t in 0..ctx.nt {
        let p = pos0 + t;
        let row_in = &sel_in[t * ctx.sst..(t + 1) * ctx.sst];
        let row_out = &mut sel_phys[t * ctx.sst..(t + 1) * ctx.sst];
        let cnt = row_in[0];
        if cnt < 0 {
            let total = (p + 1).min(ctx.sst.saturating_sub(1));
            row_out[0] = total as i32;
            for cell in 0..total {
                let b = cell / QSA_BLK_TOKS;
                let slot = lp.logical_to_slot[b];
                row_out[1 + cell] = slot * (QSA_BLK_TOKS as i32) + (cell % QSA_BLK_TOKS) as i32;
            }
        } else {
            let cnt = (cnt as usize).min(ctx.sst.saturating_sub(1));
            row_out[0] = cnt as i32;
            for j in 0..cnt {
                let cell = row_in[1 + j].max(0) as usize;
                let b = cell / QSA_BLK_TOKS;
                let slot = lp.logical_to_slot[b];
                row_out[1 + j] = slot * (QSA_BLK_TOKS as i32) + (cell % QSA_BLK_TOKS) as i32;
            }
        }
    }

    // 4. Execute overlapped NVMe read for all missed blocks via MFlashKV!
    let max_miss_blks = MAX_STAGE_PAGES / pages_per_blk as usize;
    if miss_blocks.len() > max_miss_blks {
        eprintln!(
            "MFlashKV WARNING: decode miss_blocks {} exceeded stage cap {} on layer {}; clamping",
            miss_blocks.len(),
            max_miss_blks,
            lp.model_layer
        );
    }
    let n_miss = miss_blocks.len().min(max_miss_blks);
    if n_miss > 0 {
        let mut page_ids = Vec::with_capacity(n_miss * pages_per_blk as usize);
        for (i, &(b, slot)) in miss_blocks[..n_miss].iter().enumerate() {
            miss_slots[i] = slot;
            for part in 0..pages_per_blk {
                page_ids.push(lp.ssd_page_of(b, part));
            }
        }
        let rc = ctx.ssd.read_pages(&page_ids, pages_h);
        if rc != 0 {
            eprintln!(
                "MFlashKV WARNING: decode read_pages failed rc={rc} on layer {} ({n_miss} blocks)",
                lp.model_layer
            );
        }
        lp.ssd_reads += n_miss as u64;
    }
    ctrl[0] = n_miss as i32;
}

/// Dedicated mailbox worker thread: spins briefly for ~2 us decode wakeup, then naps when idle.
fn start_mailbox_worker(mb_addr: usize) -> std::thread::JoinHandle<()> {
    std::thread::Builder::new()
        .name("mflashkv-mb".into())
        .spawn(move || {
            let w = mb_addr as *mut u32;
            let mut last = 0u32;
            let mut idle = std::time::Instant::now();
            loop {
                if unsafe { std::ptr::read_volatile(w.add(1)) } != 0 {
                    break;
                }
                let r = unsafe { std::ptr::read_volatile(w) };
                if r != last {
                    std::sync::atomic::fence(std::sync::atomic::Ordering::Acquire);
                    let ctx = unsafe { std::ptr::read_volatile(w.add(4) as *const u64) } as usize;
                    unsafe { decode_plan_callback(ctx as *mut std::ffi::c_void) };
                    std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
                    unsafe { std::ptr::write_volatile(w.add(16), r) };
                    last = r;
                    idle = std::time::Instant::now();
                } else {
                    let el = idle.elapsed();
                    if el > std::time::Duration::from_millis(2) {
                        std::thread::sleep(std::time::Duration::from_micros(100));
                    } else if el > std::time::Duration::from_micros(120) {
                        std::thread::yield_now();
                    } else {
                        std::hint::spin_loop();
                    }
                }
            }
        })
        .expect("mflashkv-mb thread")
}

/// Top-level MFlashKV manager owned by `GpuModel`.
pub struct MFlashKvManager {
    pub ssd: Arc<SsdStore>,
    pub layers: Vec<Arc<Mutex<LayerPlanner>>>,
    /// Map from model layer index `il` (`0..=n_layer`) -> index in `layers`.
    pub layer_map: Vec<Option<usize>>,
    pub pool_blocks: usize,
    pub k_blk_bytes: usize,
    pub v_blk_bytes: usize,
    pub pages_per_blk: u64,
    pub stage: StageBufs,
    /// Cached leaked `DecodeCbCtx` pointers keyed by `(layer_ord, nt)` so CUDA Graphs keep stable addresses.
    cb_cache: Mutex<Vec<(usize, usize, usize)>>,
    mb_worker: Option<std::thread::JoinHandle<()>>,
}

impl Drop for MFlashKvManager {
    fn drop(&mut self) {
        if !self.stage.mb_h.is_null() {
            unsafe { std::ptr::write_volatile(self.stage.mb_h.add(1), 1) };
        }
        if let Some(h) = self.mb_worker.take() {
            let _ = h.join();
        }
    }
}

impl MFlashKvManager {
    pub fn new(
        attn_layers: &[usize],
        max_layer_idx: usize,
        ctx: usize,
        k_blk_bytes: usize,
        v_blk_bytes: usize,
        _sst: usize,
        _tmax: usize,
        stage: StageBufs,
    ) -> anyhow::Result<Self> {
        let n_logical = ctx.div_ceil(QSA_BLK_TOKS).max(1);
        let pool_blks = pool_blocks(ctx);
        let pages_per_blk: u64 = if k_blk_bytes + v_blk_bytes <= PAGE_BYTES {
            1
        } else if k_blk_bytes <= PAGE_BYTES && v_blk_bytes <= PAGE_BYTES {
            2
        } else {
            bail!(
                "MFlashKV: QSA block size K={k_blk_bytes} B + V={v_blk_bytes} B exceeds 2x4KiB; use --kv q4, q8, q2, turbo4 or f16"
            );
        };
        let total_pages = (attn_layers.len() as u64) * (n_logical as u64) * pages_per_blk;
        let path = backing_path();
        let ssd = Arc::new(SsdStore::open(&path, total_pages, 256)?);

        let mut layers = Vec::with_capacity(attn_layers.len());
        let mut layer_map = vec![None; max_layer_idx + 1];
        for (ord, &il) in attn_layers.iter().enumerate() {
            let base = (ord as u64) * (n_logical as u64) * pages_per_blk;
            layers.push(Arc::new(Mutex::new(LayerPlanner::new(
                ord,
                il,
                n_logical,
                pool_blks,
                k_blk_bytes,
                v_blk_bytes,
                pages_per_blk,
                base,
            ))));
            layer_map[il] = Some(ord);
        }

        let vram_mb = (attn_layers.len() * pool_blks * (k_blk_bytes + v_blk_bytes)) as f64 / 1048576.0;
        let ssd_gb = (total_pages as f64 * PAGE_BYTES as f64) / (1024.0 * 1024.0 * 1024.0);
        crate::say!(
            "MFlashKV: {} attn layers, ctx {} ({} QSA blocks/layer), VRAM LRU pool {} blocks/layer ({:.0} MB total), SSD file {} ({:.2} GiB sparse, {}x4KiB/block)",
            attn_layers.len(),
            ctx,
            n_logical,
            pool_blks,
            vram_mb,
            path.display(),
            ssd_gb,
            pages_per_blk,
        );

        let mb_worker = Some(start_mailbox_worker(stage.mb_h as usize));
        Ok(Self {
            ssd,
            layers,
            layer_map,
            pool_blocks: pool_blks,
            k_blk_bytes,
            v_blk_bytes,
            pages_per_blk,
            stage,
            cb_cache: Mutex::new(Vec::new()),
            mb_worker,
        })
    }

    pub fn layer_for(&self, il: usize) -> Option<&Arc<Mutex<LayerPlanner>>> {
        self.layer_map.get(il).copied().flatten().map(|ord| &self.layers[ord])
    }

    pub fn decode_cb_ptr(&self, il: usize, nt: usize, top_blks: usize) -> Option<usize> {
        let ord = self.layer_map.get(il).copied().flatten()?;
        let mut cache = self.cb_cache.lock().unwrap();
        if let Some(&(_, _, ptr)) = cache.iter().find(|&&(o, n, _)| o == ord && n == nt) {
            return Some(ptr);
        }
        let boxed = Box::new(DecodeCbCtx {
            ssd: Arc::clone(&self.ssd),
            layer: Arc::clone(&self.layers[ord]),
            stage_step_in: self.stage.step_in_h as usize,
            stage_sel_in: self.stage.sel_in_h as usize,
            stage_sel_phys: self.stage.sel_phys_h as usize,
            stage_ctrl: self.stage.ctrl_h as usize,
            stage_miss_slots: self.stage.miss_slots_h as usize,
            stage_pages: self.stage.pages_h as usize,
            nt,
            sst: self.stage.sst,
            top_blks,
        });
        let ptr = Box::into_raw(boxed) as usize;
        cache.push((ord, nt, ptr));
        Some(ptr)
    }

    pub fn reset(&self) {
        self.ssd.drain_writes();
        for l in &self.layers {
            l.lock().unwrap().reset();
        }
    }

    pub fn truncate_after(&self, keep_pos: usize) {
        self.ssd.drain_writes();
        for l in &self.layers {
            l.lock().unwrap().truncate_after(keep_pos);
        }
    }

    pub fn summary_stats(&self) -> (u64, u64, u64, u64, MFlashKvStats) {
        let mut hits = 0u64;
        let mut misses = 0u64;
        let mut evicts = 0u64;
        let mut writes = 0u64;
        for l in &self.layers {
            let lp = l.lock().unwrap();
            hits += lp.hits;
            misses += lp.misses;
            evicts += lp.evictions;
            writes += lp.ssd_writes;
        }
        (hits, misses, evicts, writes, self.ssd.stats())
    }
}

#[cfg(test)]
mod dirty_batch_buffer_tests {
    use super::{LayerPlanner, QSA_BLK_TOKS};

    fn planner(n: usize, slots: usize) -> LayerPlanner {
        LayerPlanner::new(0, 0, n, slots, 4096, 4096, 2, 0)
    }
    fn put(p: &mut LayerPlanner, b: usize) -> i32 {
        let (s, _) = p.map_block(b, true);
        p.mark_written(b, s);
        s
    }

    #[test]
    fn reuses_both_slots_and_replaces_caller_contents() {
        let mut p = planner(120, 100);
        let mut out = vec![(9999, -1)];
        let order: Vec<_> = (0..96).map(|i| (i * 43) % 97).collect();
        let wanted: Vec<_> = order.iter().map(|&b| (b as u32, put(&mut p, b))).collect();
        let pending_ptr = p.pending_flush.as_ptr();
        let pending_cap = p.pending_flush.capacity();
        p.take_dirty_for_flush_into(&mut out);
        assert_eq!(out, wanted);
        assert_eq!(p.pending_flush.as_ptr(), pending_ptr);
        assert_eq!(p.pending_flush.capacity(), pending_cap);
        let out_ptr = out.as_ptr();
        let out_cap = out.capacity();
        for &(b,s) in &wanted { p.mark_written(b as usize, s); }
        p.take_dirty_for_flush_into(&mut out);
        assert_eq!(out, wanted);
        assert_eq!(out.as_ptr(), out_ptr);
        p.take_dirty_for_flush_into(&mut out);
        assert!(out.is_empty());
        assert_eq!(out.capacity(), out_cap);
        assert_eq!(p.pending_flush.as_ptr(), pending_ptr);
    }

    #[test]
    fn stale_slot_is_not_emitted_or_marked_on_disk() {
        let mut p = planner(8, 1);
        let old_s = put(&mut p, 2);
        p.begin_step();
        let live_s = put(&mut p, 6);
        assert_eq!(old_s, live_s);
        p.mark_written(6, live_s);
        let mut out = vec![(2, old_s)];
        p.take_dirty_for_flush_into(&mut out);
        assert_eq!(out, [(6, live_s)]);
        assert!(!p.is_on_ssd(2));
        assert!(p.is_on_ssd(6));
        assert!(!p.has_dirty());
    }

    #[test]
    fn pending_requeue_truncation_and_reset_preserve_order() {
        let mut p = planner(32, 8);
        let mut out = Vec::new();
        let s1 = put(&mut p, 1);
        let s7 = put(&mut p, 7);
        let s3 = put(&mut p, 3);
        p.take_dirty_for_flush_into(&mut out);
        assert_eq!(out, [(1,s1),(7,s7),(3,s3)]);
        // mflashkv_flush_dirty requeues short runs when flush_partial is false.
        for &(b,s) in &out { p.mark_written(b as usize, s); }
        p.truncate_after(4 * QSA_BLK_TOKS);
        p.take_dirty_for_flush_into(&mut out);
        assert_eq!(out, [(1,s1),(3,s3)]);
        assert!(!p.is_on_ssd(7));
        p.mark_written(3,s3);
        p.reset();
        p.take_dirty_for_flush_into(&mut out);
        assert!(out.is_empty());
        assert!(!p.is_on_ssd(1) && !p.is_on_ssd(3));
    }

    #[test]
    fn same_caller_buffer_does_not_leak_between_layers() {
        let mut a = planner(16, 8);
        let mut b = planner(16, 8);
        let mut out = vec![(77, -1)];
        let a_s = put(&mut a, 11);
        a.take_dirty_for_flush_into(&mut out);
        assert_eq!(out, [(11, a_s)]);
        b.take_dirty_for_flush_into(&mut out);
        assert!(out.is_empty());
        let b_s = put(&mut b, 5);
        let from_compat_api = b.take_dirty_for_flush();
        assert_eq!(from_compat_api, [(5, b_s)]);
        b.mark_written(5,b_s);
        b.take_dirty_for_flush_into(&mut out);
        assert_eq!(out, from_compat_api);
        assert!(!a.is_on_ssd(5) && !b.is_on_ssd(11));
    }
}
