//! Looped-Qwen4-35B-A3B (`v2.2` / Open-Channel `v4` / `alesha-v3`) pure-recurrence adapter runtime.
//!
//! Runs Jason Titus's 24.4 MB (`12.8M`-param, `lora_rank = 0`) between-pass recurrence bridge over
//! `L12..27` + 4 QSA boundary cross-pass mixers (`L15, 19, 23, 27`) with 100% frozen base weights
//! (`T = 1` bit-identical to stock, `T = 2..=3` looped depth up to 72 effective layers).
//! Compatible with MFlashKV 1M SSD KV cache, CUDA Graphs, MTP speculative decoding, and per-request
//! `"loop_passes": 1 | 2 | 3` switching.

use crate::backend::{Backend, Buf, GpuTensor};
use crate::quant::GgmlType;
use anyhow::{Context, bail, ensure};
use serde_json::Value;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

/// Maximum tokens per temporary low-rank projection wave during prefill (`cat`/`delta` stay ~12 MB).
pub const LOOP_SUB_CHUNK: usize = 128;

#[derive(Clone, Debug)]
pub struct CliLoopConfig {
    pub path: PathBuf,
    pub passes: usize,
    pub cd_omega: f32,
}

static CLI_LOOP: Mutex<Option<CliLoopConfig>> = Mutex::new(None);

pub fn set_cli_loop(path: Option<PathBuf>, passes: Option<usize>, cd_omega: f32) {
    let mut g = CLI_LOOP.lock().unwrap();
    *g = path.map(|p| CliLoopConfig {
        path: p,
        passes: passes.unwrap_or(3).clamp(1, 8),
        cd_omega,
    });
}

pub fn cli_loop() -> Option<CliLoopConfig> {
    CLI_LOOP.lock().unwrap().clone()
}

/// Parsed adapter configuration from sibling `<stem>.json` (or defaults for `looped-qwen4-exp-v1`).
#[derive(Clone, Debug)]
pub struct LoopAdapterCfg {
    pub core_start: usize,
    pub core_end: usize,
    pub default_passes: usize,
    pub max_passes: usize,
    pub max_trained_passes: usize,
    pub hc_count: usize,
    pub hidden_size: usize,
    pub entry_rank: usize,
    pub mixer_rank: usize,
    pub mixer_layers: Vec<usize>,
    pub per_pass_conditioning: bool,
    pub s_hat_rms_match: bool,
    pub delta_rms_match: bool,
    pub mixer_source_core_exit: bool,
    pub loop_cd_omega: f32,
    pub loop_cd_ref_first: bool,
    pub loop_cd_rms_match: bool,
}

impl LoopAdapterCfg {
    pub fn stream_dim(&self) -> usize { self.hc_count * self.hidden_size }
    pub fn max_extra_passes(&self) -> usize { self.max_passes.saturating_sub(1) }
    pub fn max_trained_slot(&self) -> usize { self.max_trained_passes.saturating_sub(2) }

    /// Clamped `(p_eff, r_eff)` for extra pass `p in 1..total_passes` matching `loop_math.py:105`.
    pub fn pass_indices(&self, pass_idx: usize, total_passes: usize) -> (usize, usize) {
        let cap = self.max_extra_passes().saturating_sub(1).min(self.max_trained_slot());
        let p_raw = pass_idx.saturating_sub(1);
        let r_raw = total_passes.saturating_sub(1 + pass_idx);
        (p_raw.min(cap), r_raw.min(cap))
    }

    pub fn slot_dim(&self) -> usize {
        if !self.per_pass_conditioning || self.max_extra_passes() == 0 {
            1
        } else {
            self.max_extra_passes().saturating_sub(1).min(self.max_trained_slot()) + 1
        }
    }

    pub fn slot_index(&self, pass_idx: usize, total_passes: usize) -> usize {
        let sd = self.slot_dim();
        if sd <= 1 {
            0
        } else {
            let (pe, re) = self.pass_indices(pass_idx, total_passes);
            pe * sd + re
        }
    }
}

/// Round-to-nearest-even `f32 -> bf16` (`u16`).
#[inline]
fn f32_to_bf16(v: f32) -> u16 {
    let bits = v.to_bits();
    let exp = (bits >> 23) & 0xff;
    if exp == 0xff {
        return ((bits >> 16) | if (bits & 0x7fffff) != 0 { 0x0040 } else { 0 }) as u16;
    }
    let lsb = (bits >> 16) & 1;
    let rounded = bits.wrapping_add(0x7fff + lsb);
    (rounded >> 16) as u16
}

#[inline]
fn f16_to_f32(h: u16) -> f32 {
    let s = ((h >> 15) as u32) << 31;
    let e = ((h >> 10) & 0x1f) as u32;
    let m = (h & 0x3ff) as u32;
    let bits = if e == 0 {
        if m == 0 {
            s
        } else {
            let mut mm = m;
            let mut ee = 127 - 14;
            while (mm & 0x400) == 0 {
                mm <<= 1;
                ee -= 1;
            }
            s | (ee << 23) | ((mm & 0x3ff) << 13)
        }
    } else if e == 31 {
        s | (0xff << 23) | (m << 13)
    } else {
        s | ((e + 127 - 15) << 23) | (m << 13)
    };
    f32::from_bits(bits)
}

#[inline]
fn bf16_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

struct SafeTensorsFile {
    data: Vec<u8>,
    base: usize,
    tensors: HashMap<String, (String, Vec<usize>, usize, usize)>,
}

impl SafeTensorsFile {
    fn open(path: &Path) -> anyhow::Result<Self> {
        let data = std::fs::read(path).with_context(|| format!("reading loop adapter {}", path.display()))?;
        ensure!(data.len() >= 8, "safetensors file too short: {}", path.display());
        let hlen = u64::from_le_bytes(data[0..8].try_into().unwrap()) as usize;
        ensure!(8 + hlen <= data.len(), "corrupt safetensors header in {}", path.display());
        let hdr: Value = serde_json::from_slice(&data[8..8 + hlen]).context("parsing safetensors JSON header")?;
        let obj = hdr.as_object().context("safetensors header is not a JSON object")?;
        let mut tensors = HashMap::with_capacity(obj.len());
        for (k, v) in obj {
            if k == "__metadata__" { continue; }
            let dtype = v["dtype"].as_str().unwrap_or("").to_string();
            let shape: Vec<usize> = v["shape"].as_array().context("missing shape")?
                .iter().map(|x| x.as_u64().unwrap_or(0) as usize).collect();
            let offs = v["data_offsets"].as_array().context("missing data_offsets")?;
            let s = offs[0].as_u64().unwrap_or(0) as usize;
            let e = offs[1].as_u64().unwrap_or(0) as usize;
            tensors.insert(k.clone(), (dtype, shape, s, e));
        }
        Ok(Self { data, base: 8 + hlen, tensors })
    }

    fn get_f32(&self, name: &str) -> anyhow::Result<(Vec<usize>, Vec<f32>)> {
        let (dtype, shape, s, e) = self.tensors.get(name)
            .with_context(|| format!("loop adapter missing tensor `{name}`"))?;
        let raw = &self.data[self.base + *s..self.base + *e];
        let vals = match dtype.as_str() {
            "F32" => raw.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect(),
            "BF16" => raw.chunks_exact(2).map(|b| bf16_to_f32(u16::from_le_bytes(b.try_into().unwrap()))).collect(),
            "F16" => raw.chunks_exact(2).map(|b| f16_to_f32(u16::from_le_bytes(b.try_into().unwrap()))).collect(),
            other => bail!("unsupported safetensors dtype `{other}` for `{name}`"),
        };
        Ok((shape.clone(), vals))
    }

    fn has(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }
}

fn upload_bf16_matrix(gpu: &dyn Backend, rows: usize, cols: usize, vals: &[f32]) -> anyhow::Result<GpuTensor> {
    ensure!(vals.len() == rows * cols, "matrix size mismatch: {} vs {rows}x{cols}", vals.len());
    let mut bytes = Vec::with_capacity(vals.len() * 2);
    for &v in vals {
        bytes.extend_from_slice(&f32_to_bf16(v).to_le_bytes());
    }
    let buf = gpu.alloc(bytes.len())?;
    gpu.htod(&bytes, &buf, 0)?;
    Ok(GpuTensor::new(GgmlType::BF16, rows, cols, buf))
}

fn upload_f32_vec(gpu: &dyn Backend, vals: &[f32]) -> anyhow::Result<Buf> {
    let buf = gpu.zeros::<f32>(vals.len())?;
    gpu.put(vals, &buf, 0)?;
    Ok(buf)
}

fn fold_gates(
    base: &[f32],
    pass_t: Option<&[f32]>,
    rem_t: Option<&[f32]>,
    stream_dim: usize,
    sd: usize,
    apply_tanh: bool,
    add_one: bool,
) -> Vec<Vec<f32>> {
    let mut out = Vec::with_capacity(sd * sd);
    for pe in 0..sd {
        for re in 0..sd {
            let mut v = Vec::with_capacity(stream_dim);
            for i in 0..stream_dim {
                let mut x = base[i];
                if let Some(p) = pass_t { x += p[pe * stream_dim + i]; }
                if let Some(r) = rem_t { x += r[re * stream_dim + i]; }
                if apply_tanh { x = x.tanh(); }
                if add_one { x += 1.0; }
                v.push(x);
            }
            out.push(v);
        }
    }
    out
}

pub struct WorkspaceEntryGpu {
    pub norm_a_w: Buf,         // [stream_dim], already (1.0 + weight)
    pub norm_s_w: Buf,         // [stream_dim], already (1.0 + weight)
    pub entry_a: GpuTensor,    // BF16 [rank, 2 * stream_dim]
    pub entry_b: GpuTensor,    // BF16 [stream_dim, rank]
    pub gs_eff: Vec<Buf>,      // [sd * sd], pre-folded tanh(gs)
    pub gm_eff: Vec<Buf>,      // [sd * sd], pre-folded tanh(gm) (or gm)
}

pub struct CrossPassMixerGpu {
    pub norm_w: Buf,              // [stream_dim], already (1.0 + weight)
    pub mix_a: GpuTensor,         // BF16 [rank, stream_dim]
    pub mix_b: GpuTensor,         // BF16 [stream_dim, rank]
    pub one_plus_dk: Vec<Buf>,    // [sd * sd], pre-folded 1 + tanh(dk)
    pub gamma: Vec<Buf>,          // [sd * sd], pre-folded tanh(gamma)
}

/// Extra-pass DeltaNet recurrent state for one core layer (`L12..27`).
pub struct ExtraDeltaState {
    pub conv: Buf,
    pub s: Buf,
    pub snap: Option<(Buf, Buf, Buf, Buf, Buf)>,
    pub saved: Option<(Buf, Buf)>,
}

/// Extra-pass QSA attention cache state for one core attention layer (`L15, 19, 23, 27`).
pub struct ExtraAttnState {
    pub kc: Buf,
    pub vc: Buf,
    pub qsa_pool: Option<Buf>,
    pub qsa_ring_off: u64,
    pub mflash_il: usize,
}

/// All mutable per-pass KV + DeltaNet states for one extra pass `p in 1..max_alloc_passes`.
pub struct ExtraPassState {
    pub delta: HashMap<usize, ExtraDeltaState>,
    pub attn: HashMap<usize, ExtraAttnState>,
}

/// Live GPU runtime for `Looped-Qwen4-35B-A3B`.
pub struct LoopRuntime {
    pub cfg: LoopAdapterCfg,
    pub max_alloc_passes: usize,
    pub entry: WorkspaceEntryGpu,
    pub mixers: HashMap<usize, CrossPassMixerGpu>,
    pub extra: Vec<ExtraPassState>,
    /// Shared QSA ring buffer + saved copy for all extra-pass QSA layers (indexed by `qsa_ring_off`).
    pub extra_qsa_ring: Option<(Buf, Buf)>,
    /// Reusable activation buffers (`[max_nt, stream_dim]`).
    pub anchor: Buf,
    pub s_prev: Buf,
    pub s_0: Option<Buf>,
    /// Sub-chunked low-rank scratch (`[LOOP_SUB_CHUNK, ...]`).
    pub cat: Buf,
    pub tmp: Buf,
    pub delta: Buf,
    pub stats: Buf,
    pub bytes_weights: usize,
    pub bytes_state: usize,
}

impl LoopRuntime {
    pub fn parse_cfg(path: &Path, cli: &CliLoopConfig, hc_n: usize, n_embd: usize, n_layer: usize) -> anyhow::Result<LoopAdapterCfg> {
        let json_path = path.with_extension("json");
        let raw: Option<Value> = if json_path.exists() {
            let txt = std::fs::read_to_string(&json_path)
                .with_context(|| format!("reading loop config {}", json_path.display()))?;
            Some(serde_json::from_str(&txt).context("parsing loop config JSON")?)
        } else {
            None
        };
        let lc = raw.as_ref().and_then(|v| v.get("loop_config").or(Some(v)));
        let u = |k: &str, d: usize| lc.and_then(|v| v.get(k)).and_then(Value::as_u64).map(|x| x as usize).unwrap_or(d);
        let b = |k: &str, d: bool| lc.and_then(|v| v.get(k)).and_then(Value::as_bool).unwrap_or(d);
        let s = |k: &str, d: &str| lc.and_then(|v| v.get(k)).and_then(Value::as_str).unwrap_or(d).to_string();
        let f = |k: &str, d: f32| lc.and_then(|v| v.get(k)).and_then(Value::as_f64).map(|x| x as f32).unwrap_or(d);

        let core_start = u("core_start", 12);
        let core_end = u("core_end", 28);
        let max_passes = u("max_passes", 8);
        let max_trained_passes = u("max_trained_passes",
            raw.as_ref().and_then(|v| v.get("T_max")).and_then(Value::as_u64).map(|x| x as usize).unwrap_or(3));
        let hc_count = u("hc_count", hc_n);
        let hidden_size = u("hidden_size", n_embd);
        let entry_rank = u("entry_rank", 128);
        let mixer_rank = u("mixer_rank", 128);
        let mixer_layers: Vec<usize> = lc.and_then(|v| v.get("mixer_layers")).and_then(Value::as_array)
            .map(|a| a.iter().filter_map(|x| x.as_u64().map(|y| y as usize)).collect())
            .unwrap_or_else(|| vec![15, 19, 23, 27]);
        let lora_rank = u("lora_rank", 0);
        if lora_rank > 0 {
            crate::say!("warning: loop adapter declares lora_rank={lora_rank}; only pure-recurrence bridge weights are applied");
        }
        ensure!(hc_count == hc_n && hc_n > 0, "loop adapter hc_count={hc_count} != model hc_n={hc_n}");
        ensure!(hidden_size == n_embd, "loop adapter hidden_size={hidden_size} != model n_embd={n_embd}");
        ensure!(core_start < core_end && core_end <= n_layer, "loop adapter core {core_start}..{core_end} invalid for {n_layer} layers");

        let s_hat_mode = s("s_hat_mode", "rms_match");
        let mixer_source = s("mixer_source", "core_exit");
        ensure!(mixer_source == "core_exit", "unsupported loop mixer_source `{mixer_source}` (expected `core_exit`)");
        let cd_omega = if cli.cd_omega != 0.0 { cli.cd_omega } else { f("loop_cd_omega", 0.0) };
        let cd_ref = s("loop_cd_ref", "first");

        Ok(LoopAdapterCfg {
            core_start,
            core_end,
            default_passes: cli.passes.clamp(1, max_passes),
            max_passes,
            max_trained_passes,
            hc_count,
            hidden_size,
            entry_rank,
            mixer_rank,
            mixer_layers,
            per_pass_conditioning: b("per_pass_conditioning", true),
            s_hat_rms_match: s_hat_mode == "rms_match",
            delta_rms_match: b("delta_rms_match", true),
            mixer_source_core_exit: true,
            loop_cd_omega: cd_omega,
            loop_cd_ref_first: cd_ref == "first",
            loop_cd_rms_match: b("loop_cd_rms_match", true),
        })
    }

    pub fn load_weights(
        gpu: &dyn Backend,
        path: &Path,
        cfg: LoopAdapterCfg,
        max_alloc_passes: usize,
        max_nt: usize,
    ) -> anyhow::Result<Self> {
        let sf = SafeTensorsFile::open(path)?;
        let sd_dim = cfg.stream_dim();
        let slot_d = cfg.slot_dim();
        let mut bytes_weights = 0usize;

        // 1. WorkspaceEntry
        let (_, mut na_w) = sf.get_f32("workspace_entry.norm_a.weight")?;
        let (_, mut ns_w) = sf.get_f32("workspace_entry.norm_s.weight")?;
        for x in &mut na_w { *x += 1.0; }
        for x in &mut ns_w { *x += 1.0; }
        let norm_a_w = upload_f32_vec(gpu, &na_w)?;
        let norm_s_w = upload_f32_vec(gpu, &ns_w)?;
        let (ea_sh, ea_v) = sf.get_f32("workspace_entry.entry_a")?;
        let (eb_sh, eb_v) = sf.get_f32("workspace_entry.entry_b")?;
        ensure!(ea_sh == [cfg.entry_rank, 2 * sd_dim], "entry_a shape {ea_sh:?}");
        ensure!(eb_sh == [sd_dim, cfg.entry_rank], "entry_b shape {eb_sh:?}");
        let entry_a = upload_bf16_matrix(gpu, ea_sh[0], ea_sh[1], &ea_v)?;
        let entry_b = upload_bf16_matrix(gpu, eb_sh[0], eb_sh[1], &eb_v)?;
        bytes_weights += norm_a_w.len() + norm_s_w.len() + entry_a.bytes() + entry_b.bytes();

        let (_, gs_base) = sf.get_f32("workspace_entry.g_state_base")?;
        let (_, gm_base) = sf.get_f32("workspace_entry.g_mix_base")?;
        let gs_pass = if cfg.per_pass_conditioning && sf.has("workspace_entry.g_state_pass") {
            Some(sf.get_f32("workspace_entry.g_state_pass")?.1)
        } else { None };
        let gs_rem = if cfg.per_pass_conditioning && sf.has("workspace_entry.g_state_rem") {
            Some(sf.get_f32("workspace_entry.g_state_rem")?.1)
        } else { None };
        let gm_pass = if cfg.per_pass_conditioning && sf.has("workspace_entry.g_mix_pass") {
            Some(sf.get_f32("workspace_entry.g_mix_pass")?.1)
        } else { None };
        let gm_rem = if cfg.per_pass_conditioning && sf.has("workspace_entry.g_mix_rem") {
            Some(sf.get_f32("workspace_entry.g_mix_rem")?.1)
        } else { None };

        let gs_folded = fold_gates(&gs_base, gs_pass.as_deref(), gs_rem.as_deref(), sd_dim, slot_d, true, false);
        let gm_folded = fold_gates(&gm_base, gm_pass.as_deref(), gm_rem.as_deref(), sd_dim, slot_d, cfg.delta_rms_match, false);
        let gs_eff: Vec<Buf> = gs_folded.iter().map(|v| upload_f32_vec(gpu, v)).collect::<anyhow::Result<_>>()?;
        let gm_eff: Vec<Buf> = gm_folded.iter().map(|v| upload_f32_vec(gpu, v)).collect::<anyhow::Result<_>>()?;
        for b in gs_eff.iter().chain(&gm_eff) { bytes_weights += b.len(); }

        let entry = WorkspaceEntryGpu { norm_a_w, norm_s_w, entry_a, entry_b, gs_eff, gm_eff };

        // 2. CrossPassMixers (`L15, 19, 23, 27`)
        let mut mixers = HashMap::with_capacity(cfg.mixer_layers.len());
        for &lid in &cfg.mixer_layers {
            let pfx = format!("cross_pass_mixers.{lid}");
            let (_, mut nw) = sf.get_f32(&format!("{pfx}.norm.weight"))?;
            for x in &mut nw { *x += 1.0; }
            let norm_w = upload_f32_vec(gpu, &nw)?;
            let (ma_sh, ma_v) = sf.get_f32(&format!("{pfx}.mix_a"))?;
            let (mb_sh, mb_v) = sf.get_f32(&format!("{pfx}.mix_b"))?;
            ensure!(ma_sh == [cfg.mixer_rank, sd_dim], "{pfx}.mix_a shape {ma_sh:?}");
            ensure!(mb_sh == [sd_dim, cfg.mixer_rank], "{pfx}.mix_b shape {mb_sh:?}");
            let mix_a = upload_bf16_matrix(gpu, ma_sh[0], ma_sh[1], &ma_v)?;
            let mix_b = upload_bf16_matrix(gpu, mb_sh[0], mb_sh[1], &mb_v)?;
            let (_, g_base) = sf.get_f32(&format!("{pfx}.gamma"))?;
            let (_, dk_base) = sf.get_f32(&format!("{pfx}.delta_kappa"))?;
            let g_pass = if cfg.per_pass_conditioning && sf.has(&format!("{pfx}.gamma_pass")) {
                Some(sf.get_f32(&format!("{pfx}.gamma_pass"))?.1)
            } else { None };
            let g_rem = if cfg.per_pass_conditioning && sf.has(&format!("{pfx}.gamma_rem")) {
                Some(sf.get_f32(&format!("{pfx}.gamma_rem"))?.1)
            } else { None };
            let dk_pass = if cfg.per_pass_conditioning && sf.has(&format!("{pfx}.dkappa_pass")) {
                Some(sf.get_f32(&format!("{pfx}.dkappa_pass"))?.1)
            } else { None };
            let dk_rem = if cfg.per_pass_conditioning && sf.has(&format!("{pfx}.dkappa_rem")) {
                Some(sf.get_f32(&format!("{pfx}.dkappa_rem"))?.1)
            } else { None };

            let g_f = fold_gates(&g_base, g_pass.as_deref(), g_rem.as_deref(), sd_dim, slot_d, cfg.delta_rms_match, false);
            let dk_f = fold_gates(&dk_base, dk_pass.as_deref(), dk_rem.as_deref(), sd_dim, slot_d, cfg.delta_rms_match, true);
            let gamma: Vec<Buf> = g_f.iter().map(|v| upload_f32_vec(gpu, v)).collect::<anyhow::Result<_>>()?;
            let one_plus_dk: Vec<Buf> = dk_f.iter().map(|v| upload_f32_vec(gpu, v)).collect::<anyhow::Result<_>>()?;
            bytes_weights += norm_w.len() + mix_a.bytes() + mix_b.bytes();
            for b in gamma.iter().chain(&one_plus_dk) { bytes_weights += b.len(); }
            mixers.insert(lid, CrossPassMixerGpu { norm_w, mix_a, mix_b, one_plus_dk, gamma });
        }

        // 3. Scratch buffers
        let sub = LOOP_SUB_CHUNK.min(max_nt).max(1);
        let anchor = gpu.zeros::<f32>(max_nt * sd_dim)?;
        let s_prev = gpu.zeros::<f32>(max_nt * sd_dim)?;
        let s_0 = if cfg.loop_cd_omega != 0.0 { Some(gpu.zeros::<f32>(max_nt * sd_dim)?) } else { None };
        let rank_max = cfg.entry_rank.max(cfg.mixer_rank);
        let cat = gpu.zeros::<f32>(sub * 2 * sd_dim)?;
        let tmp = gpu.zeros::<f32>(sub * rank_max)?;
        let delta = gpu.zeros::<f32>(sub * sd_dim)?;
        let stats = gpu.zeros::<f32>(sub * cfg.hc_count * 2)?;

        Ok(Self {
            cfg,
            max_alloc_passes,
            entry,
            mixers,
            extra: Vec::new(),
            extra_qsa_ring: None,
            anchor,
            s_prev,
            s_0,
            cat,
            tmp,
            delta,
            stats,
            bytes_weights,
            bytes_state: 0,
        })
    }

    /// Run `FourStreamWorkspaceEntry` from `anchor_addr` + `s_prev_addr` -> `out_addr` for `nt` tokens.
    #[allow(clippy::too_many_arguments)]
    pub fn run_workspace_entry(
        &self,
        gpu: &dyn Backend,
        anchor_addr: u64,
        s_prev_addr: u64,
        out_addr: u64,
        nt: usize,
        pass_idx: usize,
        total_passes: usize,
        use_gemm: bool,
    ) -> anyhow::Result<()> {
        let sd = self.cfg.stream_dim();
        let d = self.cfg.hidden_size;
        let hc = self.cfg.hc_count;
        let rank = self.cfg.entry_rank;
        let si = self.cfg.slot_index(pass_idx, total_passes);
        let gs = self.entry.gs_eff[si].addr();
        let gm = self.entry.gm_eff[si].addr();
        let row_bytes = (4 * sd) as u64;
        for off in (0..nt).step_by(LOOP_SUB_CHUNK) {
            let sub = (nt - off).min(LOOP_SUB_CHUNK);
            let a_p = anchor_addr + (off as u64) * row_bytes;
            let s_p = s_prev_addr + (off as u64) * row_bytes;
            let o_p = out_addr + (off as u64) * row_bytes;
            gpu.loop_entry_prep(a_p, s_p, self.entry.norm_a_w.addr(), self.entry.norm_s_w.addr(), self.cat.addr(), self.stats.addr(), sub, d, hc, self.cfg.s_hat_rms_match)?;
            if use_gemm {
                gpu.gemm_dense(&self.entry.entry_a, sub, self.cat.addr(), 2 * sd, self.tmp.addr(), rank, 0)?;
                gpu.gemm_dense(&self.entry.entry_b, sub, self.tmp.addr(), rank, self.delta.addr(), sd, 0)?;
            } else {
                gpu.gemvn(&self.entry.entry_a, self.cat.addr(), 2 * sd, self.tmp.addr(), rank, sub)?;
                gpu.gemvn(&self.entry.entry_b, self.tmp.addr(), rank, self.delta.addr(), sd, sub)?;
            }
            gpu.loop_entry_apply(a_p, self.cat.addr(), self.delta.addr(), self.stats.addr(), gs, gm, o_p, sub, d, hc, self.cfg.delta_rms_match)?;
        }
        Ok(())
    }

    /// Run `GroupedCrossPassMixer` in-place on `x_addr` using `m_prev_addr` before layer `il`.
    #[allow(clippy::too_many_arguments)]
    pub fn run_mixer(
        &self,
        gpu: &dyn Backend,
        il: usize,
        x_addr: u64,
        m_prev_addr: u64,
        nt: usize,
        pass_idx: usize,
        total_passes: usize,
        use_gemm: bool,
    ) -> anyhow::Result<()> {
        let Some(mx) = self.mixers.get(&il) else { return Ok(()); };
        let sd = self.cfg.stream_dim();
        let d = self.cfg.hidden_size;
        let hc = self.cfg.hc_count;
        let rank = self.cfg.mixer_rank;
        let si = self.cfg.slot_index(pass_idx, total_passes);
        let opdk = mx.one_plus_dk[si].addr();
        let gam = mx.gamma[si].addr();
        let row_bytes = (4 * sd) as u64;
        for off in (0..nt).step_by(LOOP_SUB_CHUNK) {
            let sub = (nt - off).min(LOOP_SUB_CHUNK);
            let x_p = x_addr + (off as u64) * row_bytes;
            let m_p = m_prev_addr + (off as u64) * row_bytes;
            gpu.loop_mixer_norm(m_p, mx.norm_w.addr(), self.cat.addr(), sub, d, hc)?;
            if use_gemm {
                gpu.gemm_dense(&mx.mix_a, sub, self.cat.addr(), sd, self.tmp.addr(), rank, 0)?;
                gpu.gemm_dense(&mx.mix_b, sub, self.tmp.addr(), rank, self.delta.addr(), sd, 0)?;
            } else {
                gpu.gemvn(&mx.mix_a, self.cat.addr(), sd, self.tmp.addr(), rank, sub)?;
                gpu.gemvn(&mx.mix_b, self.tmp.addr(), rank, self.delta.addr(), sd, sub)?;
            }
            gpu.loop_mixer_apply(x_p, self.delta.addr(), opdk, gam, sub, d, hc, self.cfg.delta_rms_match)?;
        }
        Ok(())
    }

    pub fn run_loop_cd(&self, gpu: &dyn Backend, final_addr: u64, nt: usize) -> anyhow::Result<()> {
        if self.cfg.loop_cd_omega == 0.0 { return Ok(()); }
        let Some(ref_buf) = &self.s_0 else { return Ok(()); };
        gpu.loop_cd_hidden(final_addr, ref_buf.addr(), self.cfg.loop_cd_omega, nt, self.cfg.hidden_size, self.cfg.hc_count, self.cfg.loop_cd_rms_match)
    }
}
