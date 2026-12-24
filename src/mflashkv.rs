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
use std::sync::atomic::{AtomicBool, AtomicI32, Ordering};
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

/// True when NVMe miss reads overlap behind QKV projections, norm and RoPE (`STRATA_MFLASHKV_OVERLAP`, default 1).
pub fn overlap_enabled() -> bool {
    std::env::var("STRATA_MFLASHKV_OVERLAP")
        .ok()
        .is_none_or(|v| v.is_empty() || v != "0")
}

/// True when compressed int4 QSA index pool is active (72 B/block, 1.83x smaller than Q8; default on with MFlashKV, `STRATA_QSA_Q4=0` disables).
pub fn qsa_q4_enabled() -> bool {
    if let Ok(v) = std::env::var("STRATA_QSA_Q4") {
        return !v.is_empty() && v != "0";
    }
    enabled()
}

/// True when multi-CTA parallel exact `qsa_select` is enabled (`STRATA_QSA_FAST_SELECT`, default on dynamically for `pos >= 131,072`).
pub fn qsa_fast_select_enabled() -> bool {
    std::env::var("STRATA_QSA_FAST_SELECT").ok().is_none_or(|v| v.is_empty() || v != "0")
}

/// Bounded Host-RAM L2 clean-page LRU cache size in MiB (`STRATA_MFLASHKV_RAM_MB`, default 1024 MiB, 0 disables).
pub fn ram_cache_mb() -> usize {
    std::env::var("STRATA_MFLASHKV_RAM_MB")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(1024)
}

/// True when MTP Layer 40 uses a compact resident 2048-token ring KV window instead of MFlashKV/1M QSA pool.
pub fn mtp_local_qsa_enabled(ctx: usize) -> bool {
    if ctx <= 16384 {
        return false;
    }
    std::env::var("STRATA_MTP_LOCAL_QSA").ok().is_none_or(|v| v.is_empty() || v != "0")
}

pub const MTP_LOCAL_CAP: usize = 2048;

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

const L2_WAYS: usize = 4;

/// Strictly bounded 4-way set-associative Host-RAM L2 clean-page LRU cache over the NVMe sparse backing file.
/// Every page written to NVMe is mirrored here coherently; decode misses hitting L2 avoid Kingston NV2 QLC I/O completely.
struct RamL2Cache {
    n_sets: usize,
    set_bits: u32,
    set_mask: usize,
    tags: Vec<u64>,
    age: Vec<u32>,
    tick: u32,
    data: Vec<u8>,
    miss_buf: *mut u8,
    miss_layout: std::alloc::Layout,
    miss_ids: Vec<u64>,
    miss_pos: Vec<usize>,
    pub hits: u64,
    pub misses: u64,
}

unsafe impl Send for RamL2Cache {}

impl Drop for RamL2Cache {
    fn drop(&mut self) {
        if !self.miss_buf.is_null() {
            unsafe { std::alloc::dealloc(self.miss_buf, self.miss_layout) };
            self.miss_buf = std::ptr::null_mut();
        }
    }
}

impl RamL2Cache {
    fn new(ram_mb: usize, total_pages: u64) -> Option<Self> {
        if ram_mb == 0 || total_pages == 0 {
            return None;
        }
        let want_pages = ((ram_mb.saturating_mul(1024 * 1024)) / PAGE_BYTES).min(total_pages.max(L2_WAYS as u64) as usize);
        let want_sets = (want_pages / L2_WAYS).max(1);
        let n_sets = if want_sets.is_power_of_two() {
            want_sets
        } else {
            want_sets.next_power_of_two() >> 1
        }
        .max(1);
        let cap_pages = n_sets * L2_WAYS;
        let set_bits = n_sets.trailing_zeros();
        let miss_bytes = MAX_STAGE_PAGES * PAGE_BYTES;
        let miss_layout = std::alloc::Layout::from_size_align(miss_bytes, PAGE_BYTES).ok()?;
        let miss_buf = unsafe { std::alloc::alloc(miss_layout) };
        if miss_buf.is_null() {
            return None;
        }
        Some(Self {
            n_sets,
            set_bits,
            set_mask: n_sets - 1,
            tags: vec![u64::MAX; cap_pages],
            age: vec![0; cap_pages],
            tick: 1,
            data: vec![0u8; cap_pages * PAGE_BYTES],
            miss_buf,
            miss_layout,
            miss_ids: Vec::with_capacity(256),
            miss_pos: Vec::with_capacity(256),
            hits: 0,
            misses: 0,
        })
    }

    #[inline]
    fn cap_pages(&self) -> usize {
        self.n_sets * L2_WAYS
    }

    #[inline]
    fn next_tick(&mut self) -> u32 {
        let t = self.tick.wrapping_add(1);
        if t == 0 {
            for a in &mut self.age {
                *a >>= 1;
            }
            self.tick = u32::MAX / 2 + 1;
        } else {
            self.tick = t;
        }
        self.tick
    }

    #[inline]
    fn set_of(&self, pid: u64) -> usize {
        if self.set_bits == 0 {
            return 0;
        }
        ((pid.wrapping_mul(0x9E37_79B9_7F4A_7C15)) >> (64 - self.set_bits)) as usize & self.set_mask
    }

    fn put_pages(&mut self, page_ids: &[u64], src: *const u8) {
        let dst_base = self.data.as_mut_ptr();
        for (i, &pid) in page_ids.iter().enumerate() {
            if pid == u64::MAX {
                continue;
            }
            let base = self.set_of(pid) * L2_WAYS;
            let mut target = base;
            let mut min_age = u32::MAX;
            for w in 0..L2_WAYS {
                let s = base + w;
                let tg = self.tags[s];
                if tg == pid {
                    target = s;
                    break;
                }
                if tg == u64::MAX {
                    target = s;
                    // Keep checking remaining ways in case `pid` already exists later in the set.
                    for w2 in (w + 1)..L2_WAYS {
                        let s2 = base + w2;
                        if self.tags[s2] == pid {
                            target = s2;
                            break;
                        }
                    }
                    break;
                }
                if self.age[s] < min_age {
                    min_age = self.age[s];
                    target = s;
                }
            }
            let tk = self.next_tick();
            self.tags[target] = pid;
            self.age[target] = tk;
            unsafe {
                std::ptr::copy_nonoverlapping(
                    src.add(i * PAGE_BYTES),
                    dst_base.add(target * PAGE_BYTES),
                    PAGE_BYTES,
                );
            }
        }
    }

    /// Coherently updates pages that are already resident in L2 without inserting/evicting on cold prefill writes.
    fn update_existing(&mut self, page_ids: &[u64], src: *const u8) {
        let dst_base = self.data.as_mut_ptr();
        for (i, &pid) in page_ids.iter().enumerate() {
            if pid == u64::MAX {
                continue;
            }
            let base = self.set_of(pid) * L2_WAYS;
            for w in 0..L2_WAYS {
                let s = base + w;
                if self.tags[s] == pid {
                    let tk = self.next_tick();
                    self.age[s] = tk;
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            src.add(i * PAGE_BYTES),
                            dst_base.add(s * PAGE_BYTES),
                            PAGE_BYTES,
                        );
                    }
                    break;
                }
            }
        }
    }

    fn read_into(&mut self, page_ids: &[u64], aligned_dst: *mut u8) -> (usize, usize) {
        self.miss_ids.clear();
        self.miss_pos.clear();
        let mut hits = 0usize;
        let src_base = self.data.as_ptr();
        for (i, &pid) in page_ids.iter().enumerate() {
            let base = self.set_of(pid) * L2_WAYS;
            let mut hit_slot = usize::MAX;
            for w in 0..L2_WAYS {
                let s = base + w;
                if self.tags[s] == pid {
                    hit_slot = s;
                    break;
                }
            }
            if hit_slot != usize::MAX {
                let tk = self.next_tick();
                self.age[hit_slot] = tk;
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        src_base.add(hit_slot * PAGE_BYTES),
                        aligned_dst.add(i * PAGE_BYTES),
                        PAGE_BYTES,
                    );
                }
                hits += 1;
            } else {
                self.miss_ids.push(pid);
                self.miss_pos.push(i);
            }
        }
        let misses = self.miss_ids.len();
        self.hits += hits as u64;
        self.misses += misses as u64;
        (hits, misses)
    }

    fn clear(&mut self) {
        self.tags.fill(u64::MAX);
        self.age.fill(0);
        self.tick = 1;
    }

    fn invalidate_range(&mut self, lo: u64, hi: u64) {
        if lo >= hi {
            return;
        }
        for (tg, ag) in self.tags.iter_mut().zip(self.age.iter_mut()) {
            if *tg >= lo && *tg < hi {
                *tg = u64::MAX;
                *ag = 0;
            }
        }
    }
}

pub struct SsdStore {
    api: &'static DllApi,
    handle: *mut MFlashKvFileOpaque,
    pub path: PathBuf,
    pub total_pages: u64,
    /// Sticky non-zero I/O error code so decode/flush fail closed instead of silently returning corrupt KV.
    last_error: AtomicI32,
    ram_cache: Option<Mutex<RamL2Cache>>,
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
        let ram_mb = ram_cache_mb();
        let ram_cache = RamL2Cache::new(ram_mb, total_pages).map(|c| {
            crate::say!(
                "MFlashKV RAM L2 cache: {} pages ({:.0} MiB, {}-way LRU, STRATA_MFLASHKV_RAM_MB={ram_mb})",
                c.cap_pages(),
                (c.cap_pages() * PAGE_BYTES) as f64 / 1048576.0,
                L2_WAYS
            );
            Mutex::new(c)
        });
        Ok(Self {
            api,
            handle,
            path: path.to_path_buf(),
            total_pages,
            last_error: AtomicI32::new(0),
            ram_cache,
        })
    }

    #[inline]
    pub fn record_error(&self, rc: i32) {
        if rc != 0 {
            let _ = self.last_error.compare_exchange(0, rc, Ordering::AcqRel, Ordering::Acquire);
        }
    }

    #[inline]
    pub fn last_error(&self) -> i32 {
        self.last_error.load(Ordering::Acquire)
    }

    #[inline]
    pub fn take_error(&self) -> i32 {
        self.last_error.swap(0, Ordering::AcqRel)
    }

    #[inline]
    pub fn read_pages(&self, page_ids: &[u64], aligned_dst: *mut u8) -> i32 {
        if page_ids.is_empty() {
            return 0;
        }
        let Some(rc_m) = &self.ram_cache else {
            let rc = unsafe { (self.api.read_blocks)(self.handle, page_ids.as_ptr(), aligned_dst, page_ids.len() as u32) };
            if rc != 0 { self.record_error(rc); }
            return rc;
        };
        let mut cache = rc_m.lock().unwrap();
        let (hits, misses) = cache.read_into(page_ids, aligned_dst);
        if crate::fastly_prof::enabled() && crate::fastly_prof::IN_DECODE.load(Ordering::Relaxed) {
            crate::fastly_prof::MFKV_L2_HITS.fetch_add(hits as u64, Ordering::Relaxed);
            crate::fastly_prof::MFKV_L2_MISSES.fetch_add(misses as u64, Ordering::Relaxed);
        }
        if misses == 0 {
            return 0;
        }
        if misses == page_ids.len() {
            let rc = unsafe { (self.api.read_blocks)(self.handle, page_ids.as_ptr(), aligned_dst, page_ids.len() as u32) };
            if rc != 0 {
                self.record_error(rc);
                return rc;
            }
            cache.put_pages(page_ids, aligned_dst);
            return 0;
        }
        // Partial hit: fetch only missed pages into the 4 KiB-aligned scratch buffer and scatter into `aligned_dst`.
        let mut off = 0usize;
        while off < misses {
            let n = (misses - off).min(MAX_STAGE_PAGES);
            let miss_buf = cache.miss_buf;
            let rc = unsafe {
                (self.api.read_blocks)(
                    self.handle,
                    cache.miss_ids[off..off + n].as_ptr(),
                    miss_buf,
                    n as u32,
                )
            };
            if rc != 0 {
                self.record_error(rc);
                return rc;
            }
            for k in 0..n {
                let dst_i = cache.miss_pos[off + k];
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        miss_buf.add(k * PAGE_BYTES),
                        aligned_dst.add(dst_i * PAGE_BYTES),
                        PAGE_BYTES,
                    );
                }
            }
            let ids_tmp = std::mem::take(&mut cache.miss_ids);
            cache.put_pages(&ids_tmp[off..off + n], miss_buf);
            cache.miss_ids = ids_tmp;
            off += n;
        }
        0
    }

    #[inline]
    pub fn write_pages(&self, page_ids: &[u64], aligned_src: *const u8) -> i32 {
        if page_ids.is_empty() {
            return 0;
        }
        if let Some(rc_m) = &self.ram_cache {
            rc_m.lock().unwrap().put_pages(page_ids, aligned_src);
        }
        let rc = unsafe { (self.api.write_blocks)(self.handle, page_ids.as_ptr(), aligned_src, page_ids.len() as u32) };
        if rc != 0 { self.record_error(rc); }
        rc
    }

    #[inline]
    pub fn write_pages_async(&self, page_ids: &[u64], src: *const u8) -> i32 {
        if page_ids.is_empty() {
            return 0;
        }
        if let Some(rc_m) = &self.ram_cache {
            rc_m.lock().unwrap().put_pages(page_ids, src);
        }
        let rc = unsafe { (self.api.write_blocks_async)(self.handle, page_ids.as_ptr(), src, page_ids.len() as u32) };
        if rc != 0 { self.record_error(rc); }
        rc
    }

    /// Cold-prefill async write: updates already-cached L2 tags for coherence without thrashing L2 with sequential pages.
    #[inline]
    pub fn write_pages_async_no_insert(&self, page_ids: &[u64], src: *const u8) -> i32 {
        if page_ids.is_empty() {
            return 0;
        }
        if let Some(rc_m) = &self.ram_cache {
            rc_m.lock().unwrap().update_existing(page_ids, src);
        }
        let rc = unsafe { (self.api.write_blocks_async)(self.handle, page_ids.as_ptr(), src, page_ids.len() as u32) };
        if rc != 0 { self.record_error(rc); }
        rc
    }

    pub fn clear_ram_cache(&self) {
        if let Some(rc_m) = &self.ram_cache {
            rc_m.lock().unwrap().clear();
        }
    }

    pub fn invalidate_ram_range(&self, lo: u64, hi: u64) {
        if let Some(rc_m) = &self.ram_cache {
            rc_m.lock().unwrap().invalidate_range(lo, hi);
        }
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
    /// Reusable scratch buffers for zero-allocation decode planning.
    scratch_miss: Vec<(usize, i32)>,
    scratch_pages: Vec<u64>,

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
            scratch_miss: Vec::with_capacity(256),
            scratch_pages: Vec::with_capacity(512),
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
        if self.pending_flush.is_empty() {
            return Vec::new();
        }
        let pending = std::mem::take(&mut self.pending_flush);
        let mut out = Vec::with_capacity(pending.len());
        for (b, s) in pending {
            if self.slot_to_logical[s as usize] == b as i32 {
                self.dirty_slot[s as usize] = false;
                self.mark_on_ssd(b as usize);
                out.push((b, s));
            }
        }
        out
    }

    pub fn dirty_count(&self) -> usize {
        self.pending_flush.len()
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
    let prof = crate::fastly_prof::enabled() && crate::fastly_prof::IN_DECODE.load(Ordering::Relaxed);
    let t_cb0 = prof.then(std::time::Instant::now);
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

    // Collect (ssd_page_id, dst_slot) for blocks that must be read from NVMe SSD (zero-alloc reuse).
    let mut miss_blocks = std::mem::take(&mut lp.scratch_miss);
    miss_blocks.clear();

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
            "MFlashKV ERROR: decode miss_blocks {} exceeded stage cap {} on layer {}",
            miss_blocks.len(),
            max_miss_blks,
            lp.model_layer
        );
        ctx.ssd.record_error(-105); // ENOBUFS: fail closed
    }
    let n_miss = miss_blocks.len().min(max_miss_blks);
    let t_read0 = prof.then(std::time::Instant::now);
    let mut page_ids = std::mem::take(&mut lp.scratch_pages);
    page_ids.clear();
    if n_miss > 0 {
        for (i, &(b, slot)) in miss_blocks[..n_miss].iter().enumerate() {
            miss_slots[i] = slot;
            for part in 0..pages_per_blk {
                page_ids.push(lp.ssd_page_of(b, part));
            }
        }
        let rc = ctx.ssd.read_pages(&page_ids, pages_h);
        if rc != 0 {
            eprintln!(
                "MFlashKV ERROR: decode read_pages failed rc={rc} on layer {} ({n_miss} blocks)",
                lp.model_layer
            );
            ctx.ssd.record_error(rc);
        }
        lp.ssd_reads += n_miss as u64;
    }
    lp.scratch_miss = miss_blocks;
    lp.scratch_pages = page_ids;
    if let (Some(t_cb0), Some(t_read0)) = (t_cb0, t_read0) {
        let t_end = std::time::Instant::now();
        crate::fastly_prof::MFKV_CB_CALLS.fetch_add(1, Ordering::Relaxed);
        crate::fastly_prof::MFKV_LRU_NS.fetch_add(t_read0.duration_since(t_cb0).as_nanos() as u64, Ordering::Relaxed);
        crate::fastly_prof::MFKV_READ_NS.fetch_add(t_end.duration_since(t_read0).as_nanos() as u64, Ordering::Relaxed);
        crate::fastly_prof::MFKV_MISS_BLKS.fetch_add(n_miss as u64, Ordering::Relaxed);
    }
    ctrl[0] = if ctx.ssd.last_error() != 0 { 0 } else { n_miss as i32 };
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
        if let Ok(mut cache) = self.cb_cache.lock() {
            for (_, _, ptr) in cache.drain(..) {
                if ptr != 0 {
                    unsafe { drop(Box::from_raw(ptr as *mut DecodeCbCtx)) };
                }
            }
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
        self.ssd.clear_ram_cache();
        for l in &self.layers {
            l.lock().unwrap().reset();
        }
    }

    pub fn truncate_after(&self, keep_pos: usize) {
        self.ssd.drain_writes();
        let keep_blk = keep_pos.div_ceil(QSA_BLK_TOKS);
        for l in &self.layers {
            let mut lp = l.lock().unwrap();
            let lo = lp.ssd_base_page + (keep_blk as u64) * lp.pages_per_blk;
            let hi = lp.ssd_base_page + (lp.n_logical as u64) * lp.pages_per_blk;
            self.ssd.invalidate_ram_range(lo, hi);
            lp.truncate_after(keep_pos);
        }
    }

    pub fn check_error(&self) -> anyhow::Result<()> {
        let rc = self.ssd.last_error();
        if rc != 0 {
            bail!("MFlashKV I/O error rc={rc} (fail-closed abort)");
        }
        let st = self.ssd.stats();
        if st.errors != 0 {
            bail!("MFlashKV NVMe backend reported {} error(s) (fail-closed abort)", st.errors);
        }
        Ok(())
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
mod tests {
    use super::*;

    fn page_bytes(seed: u64) -> Vec<u8> {
        let mut out = vec![0u8; PAGE_BYTES];
        for (i, b) in out.iter_mut().enumerate() {
            *b = seed.wrapping_mul(31).wrapping_add(i as u64 * 17) as u8;
        }
        out
    }

    #[test]
    fn ram_l2_cache_hits_evicts_coheres_and_invalidates() {
        // 1 set x 4 ways = 4 pages total to deterministically test 4-way LRU eviction.
        let mut c = RamL2Cache::new(0, 4);
        assert!(c.is_none());
        let mut cache = RamL2Cache {
            n_sets: 1,
            set_bits: 0,
            set_mask: 0,
            tags: vec![u64::MAX; L2_WAYS],
            age: vec![0; L2_WAYS],
            tick: 1,
            data: vec![0u8; L2_WAYS * PAGE_BYTES],
            miss_buf: std::ptr::null_mut(),
            miss_layout: std::alloc::Layout::from_size_align(PAGE_BYTES, PAGE_BYTES).unwrap(),
            miss_ids: Vec::new(),
            miss_pos: Vec::new(),
            hits: 0,
            misses: 0,
        };
        let p0 = page_bytes(1);
        let p1 = page_bytes(2);
        let p2 = page_bytes(3);
        let p3 = page_bytes(4);
        let p4 = page_bytes(5);
        let p1_v2 = page_bytes(99);
        cache.put_pages(&[10, 11, 12, 13], [&p0[..], &p1[..], &p2[..], &p3[..]].concat().as_ptr());

        // Hit pages 10 and 11 (makes 12 the LRU victim).
        let mut dst = vec![0u8; 2 * PAGE_BYTES];
        let (h, m) = cache.read_into(&[10, 11], dst.as_mut_ptr());
        assert_eq!((h, m), (2, 0));
        assert_eq!(&dst[..PAGE_BYTES], &p0[..]);
        assert_eq!(&dst[PAGE_BYTES..], &p1[..]);

        // In-place overwrite coherence for page 11.
        cache.put_pages(&[11], p1_v2.as_ptr());
        let (h, m) = cache.read_into(&[11], dst.as_mut_ptr());
        assert_eq!((h, m), (1, 0));
        assert_eq!(&dst[..PAGE_BYTES], &p1_v2[..]);

        // update_existing refreshes resident page 10 without inserting/evicting uncached page 99.
        cache.update_existing(&[10, 99], [&p1_v2[..], &p4[..]].concat().as_ptr());
        let mut check_upd = vec![0u8; 2 * PAGE_BYTES];
        let (h, m) = cache.read_into(&[10, 99], check_upd.as_mut_ptr());
        assert_eq!((h, m), (1, 1));
        assert_eq!(cache.miss_ids, vec![99]);
        assert_eq!(&check_upd[..PAGE_BYTES], &p1_v2[..]);
        cache.update_existing(&[10], p0.as_ptr());

        // Inserting page 14 evicts LRU page 12 (not 10, 11, or 13? Actually 13 was inserted before 10/11 were read, so 12 is oldest).
        cache.put_pages(&[14], p4.as_ptr());
        let mut check = vec![0u8; 2 * PAGE_BYTES];
        let (h, m) = cache.read_into(&[12, 14], check.as_mut_ptr());
        assert_eq!((h, m), (1, 1));
        assert_eq!(cache.miss_ids, vec![12]);
        assert_eq!(cache.miss_pos, vec![0]);
        assert_eq!(&check[PAGE_BYTES..], &p4[..]);

        // Range invalidation clears only matching tags.
        cache.invalidate_range(13, 15);
        let (h, m) = cache.read_into(&[10, 11, 13, 14], vec![0u8; 4 * PAGE_BYTES].as_mut_ptr());
        assert_eq!((h, m), (2, 2));
        assert_eq!(cache.miss_ids, vec![13, 14]);

        // Full clear removes everything.
        cache.clear();
        let (h, m) = cache.read_into(&[10, 11], dst.as_mut_ptr());
        assert_eq!((h, m), (0, 2));

        // 4 KiB-aligned destination exercises the AVX-512/AVX2 non-temporal streaming store path.
        let layout = std::alloc::Layout::from_size_align(2 * PAGE_BYTES, PAGE_BYTES).unwrap();
        let aligned = unsafe { std::alloc::alloc(layout) };
        assert!(!aligned.is_null());
        cache.put_pages(&[20, 21], [&p0[..], &p1_v2[..]].concat().as_ptr());
        let (h, m) = cache.read_into(&[20, 21], aligned);
        assert_eq!((h, m), (2, 0));
        let got = unsafe { std::slice::from_raw_parts(aligned, 2 * PAGE_BYTES) };
        assert_eq!(&got[..PAGE_BYTES], &p0[..]);
        assert_eq!(&got[PAGE_BYTES..], &p1_v2[..]);
        unsafe { std::alloc::dealloc(aligned, layout) };
        let _ = c.take();
    }
}
