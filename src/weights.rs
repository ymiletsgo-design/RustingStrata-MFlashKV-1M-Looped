//! Named tensor views over the mmapped GGUF, page cache advice for them, and a reference parallel matvec.

use crate::config::ModelConfig;
use crate::gguf::Gguf;
use crate::quant::{GgmlType, dequant_row};
use anyhow::Context;
use rayon::prelude::*;
use std::collections::HashMap;

#[derive(Clone, Copy)]
pub struct Tensor<'a> {
    pub ty: GgmlType,
    /// Elements per row (GGUF dims[0]).
    pub cols: usize,
    /// Product of the remaining dims; for 3-D expert tensors this is out_rows * n_expert.
    pub rows: usize,
    pub data: &'a [u8],
    /// Optional per-tensor post-dequant multiplier (e.g. NVFP4 `<stem>.scale` F32 scalar, else `1.0`).
    pub scale: f32,
}

impl<'a> Tensor<'a> {
    pub fn row_bytes(&self) -> usize { self.ty.row_bytes(self.cols as u64) }

    pub fn row(&self, r: usize, out: &mut [f32]) {
        let rb = self.row_bytes();
        self.row_of(&self.data[r * rb..(r + 1) * rb], out);
    }

    /// A row of this tensor from `bytes`, its bytes read elsewhere (`DirectRows`).
    pub fn row_of(&self, bytes: &[u8], out: &mut [f32]) {
        dequant_row(self.ty, bytes, out);
        if self.scale != 1.0 {
            for v in out.iter_mut() { *v *= self.scale; }
        }
    }

    /// Borrow the native F32 values when the mapped tensor needs no conversion.
    pub(crate) fn as_f32(&self) -> Option<&'a [f32]> {
        if self.ty != GgmlType::F32 || self.scale != 1.0 || !cfg!(target_endian = "little") { return None; }
        // Safety: every bit pattern is a valid f32 and align_to checks the alignment of the middle slice.
        let (prefix, values, _) = unsafe { self.data.align_to::<f32>() };
        if !prefix.is_empty() { return None; }
        values.get(..self.rows.checked_mul(self.cols)?)
    }

    /// y[r] = row_r · x for all rows.
    pub fn matvec(&self, x: &[f32], y: &mut [f32]) {
        self.matvec_with(x, y, |w, x| w.iter().zip(x).map(|(a, b)| a * b).sum());
    }

    fn matvec_with(&self, x: &[f32], y: &mut [f32], dot: fn(&[f32], &[f32]) -> f32) {
        assert_eq!((x.len(), y.len()), (self.cols, self.rows));
        if let Some(w) = self.as_f32() {
            return y.par_chunks_mut(16).enumerate().for_each(|(ci, ys)| {
                for (k, yv) in ys.iter_mut().enumerate() {
                    let r = ci * 16 + k;
                    *yv = dot(&w[r * self.cols..(r + 1) * self.cols], x);
                }
            });
        }
        y.par_chunks_mut(16).enumerate().for_each_init(|| vec![0f32; self.cols], |buf, (ci, ys)| {
            for (k, yv) in ys.iter_mut().enumerate() {
                self.row(ci * 16 + k, buf);
                *yv = dot(buf, x);
            }
        });
    }

    /// out[t][r] = row_r · x[t] for all rows and tokens. `x` is `n_tokens * cols`, `out` is `n_tokens * rows`.
    pub fn matmul(&self, x: &[f32], n_tokens: usize, out: &mut [f32]) {
        assert_eq!((x.len(), out.len()), (n_tokens * self.cols, n_tokens * self.rows));
        if n_tokens <= 1 {
            if n_tokens == 1 {
                self.matvec_with(x, out, dot);
            }
            return;
        }
        // Row-outer: each weight row is decoded once, whatever n_tokens is. Blocks of rows that fit the L2 cache stay
        // there while every token passes over them.
        let block = (1 << 16) / self.cols.max(1) + 1;
        let mut by_row = vec![0f32; out.len()];
        by_row.par_chunks_mut(block * n_tokens).enumerate().for_each_init(|| vec![0f32; block * self.cols], |buf, (b, ys)| {
            let nr = ys.len() / n_tokens;
            for (r, w) in buf.chunks_exact_mut(self.cols).take(nr).enumerate() { self.row(b * block + r, w); }
            for (t, xt) in x.chunks_exact(self.cols).enumerate() {
                for (r, w) in buf.chunks_exact(self.cols).take(nr).enumerate() { ys[r * n_tokens + t] = dot(w, xt); }
            }
        });
        out.par_chunks_mut(self.rows).enumerate().for_each(|(t, ys)| {
            for (r, yv) in ys.iter_mut().enumerate() { *yv = by_row[r * n_tokens + t]; }
        });
    }

    /// Rows belonging to expert `e` of an [cols, out, n_expert] tensor.
    pub fn expert(&self, e: usize, n_expert: usize) -> Tensor<'a> {
        let rows = self.rows / n_expert;
        let rb = self.row_bytes();
        Tensor { rows, data: &self.data[e * rows * rb..(e + 1) * rows * rb], ..*self }
    }

    pub fn to_f32(&self) -> Vec<f32> {
        let mut v = vec![0f32; self.rows * self.cols];
        for (r, out) in v.chunks_exact_mut(self.cols).enumerate() { self.row(r, out); }
        v
    }
}

pub struct Weights<'a> {
    pub g: &'a Gguf,
    pub aux_g: Option<&'a Gguf>,
    aliases: &'static [(&'static str, &'static str)],
    phys_layer: Vec<usize>,
    /// Loader-owned overrides: synthesized `ssm_beta`/`ssm_alpha` and LoRA-baked tensors.
    pub built: HashMap<String, Tensor<'a>>,
    /// Heap storage the baked tensors in `built` point into. Kept beside `built` so a reload frees it instead of
    /// leaking the F32 copy; `built` is cleared before `baked` so no tensor outlives its bytes.
    baked: HashMap<String, Box<[u8]>>,
    pub lora_baked: std::collections::HashSet<String>,
    /// Heap storage of the PTQ1_0 tensors `repack_ptq1_0` put in `built`. Declared after `built`, so it is dropped
    /// after the tensors that point into it, and `clear_baked` does not touch it.
    repacked: Vec<Box<[u8]>>,
}

impl<'a> Weights<'a> {
    pub fn new(g: &'a Gguf) -> anyhow::Result<Weights<'a>> {
        Self::new_with_aux(g, None)
    }

    pub fn new_with_aux(g: &'a Gguf, aux_g: Option<&'a Gguf>) -> anyhow::Result<Weights<'a>> {
        let c = ModelConfig::from_gguf(g)?;
        let mut w = Weights {
            g,
            aux_g,
            aliases: c.aliases,
            phys_layer: c.phys_layer.clone(),
            built: HashMap::new(),
            baked: HashMap::new(),
            lora_baked: std::collections::HashSet::new(),
            repacked: Vec::new(),
        };
        // llama.cpp src/models/qwen3next.cpp: per key head group, r = nv / nk beta rows, then r alpha rows.
        for il in 0..c.n_layer {
            let p = c.phys_layer.get(il).copied().unwrap_or(il);
            if p != il { continue; }
            let leak = |v: Vec<u8>| -> &'a [u8] { Box::leak(v.into_boxed_slice()) };
            if let Ok(qkvg) = w.layer(il, "attn_qkv_gate.weight") {
                let channels = c.ssm_d_inner + 2 * c.ssm_n_group * c.ssm_d_state;
                let rb = qkvg.row_bytes();
                anyhow::ensure!(qkvg.rows == channels + c.ssm_d_inner,
                    "blk.{il}.attn_qkv_gate: {} rows, expected {}", qkvg.rows, channels + c.ssm_d_inner);
                let split_at = channels * rb;
                w.built.insert(format!("blk.{il}.attn_qkv.weight"), Tensor { rows: channels, data: &qkvg.data[..split_at], ..qkvg });
                w.built.insert(format!("blk.{il}.attn_gate.weight"), Tensor { rows: c.ssm_d_inner, data: &qkvg.data[split_at..], ..qkvg });
            }
            if let Ok(ba) = w.layer(il, "ssm_beta_alpha.weight") {
                let (nv, rb) = (c.ssm_dt_rank, ba.row_bytes());
                anyhow::ensure!(nv > 0 && ba.rows == 2 * nv, "blk.{il}.ssm_beta_alpha: {} rows for {nv}", ba.rows);
                let split_at = nv * rb;
                let half = Tensor { rows: nv, ..ba };
                w.built.insert(format!("blk.{il}.ssm_beta.weight"), Tensor { data: &ba.data[..split_at], ..half });
                w.built.insert(format!("blk.{il}.ssm_alpha.weight"), Tensor { data: &ba.data[split_at..], ..half });
            }
            let Ok(ba) = w.layer(il, "ssm_ba.weight") else { continue };
            let (nk, nv, rb) = (c.ssm_n_group, c.ssm_dt_rank, ba.row_bytes());
            anyhow::ensure!(nk > 0 && nv > 0 && nv % nk == 0 && ba.rows == 2 * nv && ba.data.len() == ba.rows * rb,
                "blk.{il}.ssm_ba: {} rows, {} bytes for group_count {nk}, time_step_rank {nv}", ba.rows, ba.data.len());
            let r = nv / nk;
            let (mut b, mut a) = (Vec::with_capacity(ba.data.len() / 2), Vec::with_capacity(ba.data.len() / 2));
            for grp in ba.data.chunks_exact(2 * r * rb) {
                b.extend_from_slice(&grp[..r * rb]);
                a.extend_from_slice(&grp[r * rb..]);
            }
            // ponytail: leaked, a few KB per layer per load; own the bytes in Weights if one process loads many models.
            let half = Tensor { rows: ba.rows / 2, ..ba };
            w.built.insert(format!("blk.{il}.ssm_beta.weight"), Tensor { data: leak(b), ..half });
            w.built.insert(format!("blk.{il}.ssm_alpha.weight"), Tensor { data: leak(a), ..half });
        }
        // Qwen4 (qwen4exp) converters merge the hyper-connection down and inject matmuls: hc_rank hc_down rows, then
        // hc_n hc_inject rows (llama.cpp src/models/qwen4exp.cpp `create_merged`). The nextn block has them too.
        // A standalone MTP draft GGUF (`--mtp-model`) holds the block in the companion file: the target then has no
        // `nextn_predict_layers`, n_nextn is 0, and blk.{n_layer} still needs the split.
        for il in 0..c.n_layer + c.n_nextn.max(1) {
            for m in ["attn", "ffn"] {
                // Only an absent tensor is skipped (other architectures); a type or shape error stops the load.
                let di = match w.layer(il, &format!("hc_{m}_down_inject.weight")) {
                    Ok(t) => t,
                    Err(e) if e.to_string().starts_with("missing tensor ") => continue,
                    Err(e) => return Err(e),
                };
                anyhow::ensure!(c.hc_n > 0 && di.rows == c.hc_rank + c.hc_n,
                    "blk.{il}.hc_{m}_down_inject: {} rows, expected {}", di.rows, c.hc_rank + c.hc_n);
                let split_at = c.hc_rank * di.row_bytes();
                w.built.insert(format!("blk.{il}.hc_{m}_down.weight"), Tensor { rows: c.hc_rank, data: &di.data[..split_at], ..di });
                w.built.insert(format!("blk.{il}.hc_{m}_inject.weight"), Tensor { rows: c.hc_n, data: &di.data[split_at..], ..di });
            }
        }
        // Standalone llama.cpp DFlash / DFlash2 GGUF (`general.architecture = "dflash"` with unprefixed tensors).
        if let Some(ag) = aux_g.filter(|ag| {
            !ag.tensors.contains_key("dflash.fc.weight")
                && ag.meta.get("general.architecture").and_then(|v| v.as_str()) == Some("dflash")
        }) {
            for (name, t) in &ag.tensors {
                let Ok(ty) = GgmlType::from_u32(t.ty) else { continue };
                let dst = match name.as_str() {
                    "fc.weight" => "dflash.fc.weight".to_string(),
                    "enc.output_norm.weight" => "dflash.hidden_norm.weight".to_string(),
                    "output_norm.weight" => "dflash.norm.weight".to_string(),
                    "selector_hidden.weight" => "dflash.selector.hidden_proj.weight".to_string(),
                    "selector_predecessor.weight" => "dflash.selector.pred_codebook.weight".to_string(),
                    "selector_successor.weight" => "dflash.selector.succ_codebook.weight".to_string(),
                    _ if name.starts_with("blk.") => {
                        if let Some(s) = name.strip_suffix("_base") {
                            format!("dflash.{}_base.weight", s.replace(".ffn_conv", ".mlp_conv"))
                        } else if let Some(rest) = name.strip_prefix("blk.") {
                            format!("dflash.blk.{}", rest.replace(".ffn_conv", ".mlp_conv"))
                        } else {
                            continue;
                        }
                    }
                    _ => continue,
                };
                let Some(&cols) = t.dims.first() else { continue };
                w.built.insert(dst, Tensor {
                    ty,
                    cols: cols as usize,
                    rows: t.dims[1..].iter().product::<u64>() as usize,
                    data: ag.bytes(t),
                    scale: 1.0,
                });
            }
        }
        // Standalone EAGLE3 draft GGUF: remap layer-0 draft weights onto blk.{n_layer}.* so they never shadow layer 0.
        if let Some(ag) = aux_g.filter(|ag| {
            ag.tensors.contains_key("fc.weight")
                && ag.meta.get("general.architecture").and_then(|v| v.as_str()) != Some("dflash")
        }) {
            let nl = c.n_layer;
            for (name, t) in &ag.tensors {
                if matches!(name.as_str(), "d2t" | "t2d" | "token_embd.weight") { continue; }
                let Ok(ty) = GgmlType::from_u32(t.ty) else { continue };
                let dst = match name.as_str() {
                    "fc.weight" => format!("blk.{nl}.eagle3.fc.weight"),
                    "output.weight" => format!("blk.{nl}.eagle3.output.weight"),
                    "output_norm.weight" => format!("blk.{nl}.nextn.shared_head_norm.weight"),
                    "blk.0.attn_norm.weight" => format!("blk.{nl}.nextn.enorm.weight"),
                    "blk.0.attn_norm_2.weight" => format!("blk.{nl}.nextn.hnorm.weight"),
                    "blk.0.ffn_norm.weight" => format!("blk.{nl}.post_attention_norm.weight"),
                    _ if name.starts_with("blk.0.") => format!("blk.{nl}.{}", &name["blk.0.".len()..]),
                    _ => continue,
                };
                w.built.insert(dst, Tensor {
                    ty,
                    cols: t.dims[0] as usize,
                    rows: t.dims[1..].iter().product::<u64>() as usize,
                    data: ag.bytes(t),
                    scale: 1.0,
                });
            }
        }
        Ok(w)
    }

    /// `name` with the architecture's alias for a canonical suffix tried second.
    pub fn get(&self, name: &str) -> anyhow::Result<Tensor<'a>> {
        if let Some(t) = self.built.get(name) { return Ok(*t); }
        let find_t = |g: &'a Gguf| -> Option<(&'a crate::gguf::TensorInfo, &'a Gguf)> {
            if let Some(t) = g.tensors.get(name) {
                return Some((t, g));
            }
            if let Some(t) = self.aliases.iter().find_map(|&(c, a)| g.tensors.get(&format!("{}{a}", name.strip_suffix(c)?))) {
                return Some((t, g));
            }
            None
        };
        let (t, owner_g) = find_t(self.g)
            .or_else(|| self.aux_g.and_then(find_t))
            .with_context(|| format!("missing tensor {name}"))?;
        let ty = GgmlType::from_u32(t.ty).with_context(|| format!("tensor {name}"))?;
        let scale = t.name.strip_suffix(".weight")
            .and_then(|stem| owner_g.tensors.get(&format!("{stem}.scale")))
            .and_then(|st| {
                if st.ty == 0 && owner_g.bytes(st).len() == 4 {
                    Some(f32::from_le_bytes(owner_g.bytes(st).try_into().unwrap()))
                } else {
                    None
                }
            })
            .unwrap_or(1.0);
        Ok(Tensor {
            ty,
            cols: t.dims[0] as usize,
            rows: t.dims[1..].iter().product::<u64>() as usize,
            data: owner_g.bytes(t),
            scale,
        })
    }

    pub fn layer(&self, il: usize, suffix: &str) -> anyhow::Result<Tensor<'a>> {
        let p = self.phys_layer.get(il).copied().unwrap_or(il);
        if p != il
            && let Ok(t) = self.get(&format!("blk.{il}.{suffix}"))
        {
            return Ok(t);
        }
        self.get(&format!("blk.{p}.{suffix}"))
    }

    /// Every PTQ1_0 tensor but the token embedding (a row lookup, never a matvec) as a PTQ1_0R heap copy for the CPU
    /// integer kernels, which unpack its 2-bit codes with a shift and a mask instead of base-3 arithmetic. The copy is
    /// 34/28 of the file's bytes, read in place of them; the file's pages stay in the page cache, where the kernel can
    /// drop them. Returns the bytes copied.
    pub fn repack_ptq1_0(&mut self) -> usize {
        let mut names: Vec<String> = self.g.tensors.keys().chain(self.built.keys()).cloned().collect();
        names.sort();
        names.dedup();
        let mut total = 0;
        for name in names {
            if name == "token_embd.weight" || self.lora_baked.contains(&name) { continue; }
            let Ok(t) = self.get(&name) else { continue };
            if t.ty != GgmlType::PTQ1_0 || t.data.len() % 28 != 0 { continue; }
            let mut bytes = vec![0u8; t.data.len() / 28 * 34].into_boxed_slice();
            const CHUNK: usize = 28 * 512;
            bytes.par_chunks_mut(CHUNK / 28 * 34).zip(t.data.par_chunks(CHUNK))
                .for_each(|(d, s)| crate::quant::repack_ptq1_0(s, d));
            // `bytes` stays in `self.repacked` until `self` drops, after `built`.
            let data: &'a [u8] = unsafe { std::slice::from_raw_parts(bytes.as_ptr(), bytes.len()) };
            total += bytes.len();
            self.built.insert(name, Tensor { ty: GgmlType::PTQ1R, data, ..t });
            self.repacked.push(bytes);
        }
        total
    }

    /// Refuse files containing quant types this engine does not implement, except in the MTP (nextn) layers, blocks
    /// `n_layer` on: false if one of those has such a type, so that the model loads without MTP.
    /// Drop the LoRA-baked overrides and the heap copies they point into; synthesized `ssm_*` tensors stay.
    pub fn clear_baked(&mut self) {
        for name in std::mem::take(&mut self.lora_baked) { self.built.remove(&name); }
        self.baked.clear();
    }

    pub fn bake_lora(&mut self, loras: &[crate::model::Lora]) -> anyhow::Result<()> {
        let mut todo = vec![];
        for lora in loras {
            for (name, entry) in &lora.entries {
                if name.ends_with("ffn_down_exps.weight") { continue; }
                if entry.n_expert != 1 {
                    crate::say!("lora: target {name} has {} experts, expected 1; skipping", entry.n_expert);
                    continue;
                }
                let base = match self.get(name) { Ok(t) => t, Err(_) => { crate::say!("lora: target {name} not found, skipping"); continue; } };
                if base.cols != entry.in_dim || base.rows != entry.out_dim {
                    crate::say!("lora: target {name} is {}x{}, adapter is {}x{}; skipping", base.rows, base.cols, entry.out_dim, entry.in_dim);
                    continue;
                }
                todo.push((lora, name, entry));
            }
        }
        // Each target becomes an F32 copy: a dense model with every projection targeted needs 4 bytes a weight
        // (about 100 GB for 27B), which swapped for minutes with no message (issue #142). Refuse that up front.
        let mut names: Vec<&String> = todo.iter().map(|t| t.1).collect();
        names.sort();
        names.dedup();
        let need: u64 = names.iter().map(|n| self.get(n).map_or(0, |t| (t.rows * t.cols * 4) as u64)).sum();
        if let Some(avail) = crate::memory::available_ram() {
            anyhow::ensure!(need < avail, "lora: the adapter targets {} tensors, which take {} MB of host RAM as F32 once \
                applied, and only {} MB is available; use an adapter with fewer targets (for example only attn_output and ffn_down)",
                names.len(), need >> 20, avail >> 20);
        }
        if !names.is_empty() { crate::say!("lora: applying to {} tensors ({} MB as F32)", names.len(), need >> 20); }
        for (lora, name, entry) in todo {
            let base = self.get(name)?;
            let mut w = base.to_f32();
            let (a, b) = (&entry.a[0], &entry.b[0]);
            let (rank, in_dim) = (entry.rank, entry.in_dim);
            let mult = if lora.alpha > 0.0 { lora.scale * lora.alpha / rank as f32 } else { lora.scale };
            // Row o of W += sum over r of (m * B[o][r]) * row r of A: contiguous rows, one output row per task.
            w.par_chunks_mut(in_dim).enumerate().for_each(|(o, row)| {
                for r in 0..rank {
                    let c = mult * b[o * rank + r];
                    for (wv, av) in row.iter_mut().zip(&a[r * in_dim..(r + 1) * in_dim]) { *wv += c * av; }
                }
            });
            self.built.remove(name);
            self.baked.remove(name);
            let bytes: Box<[u8]> = w.iter().flat_map(|f| f.to_le_bytes()).collect();
            // `bytes` lives in `self.baked` until `clear_baked`, which removes the tensor below first.
            let data: &'a [u8] = unsafe { std::slice::from_raw_parts(bytes.as_ptr(), bytes.len()) };
            let t = Tensor { ty: crate::quant::GgmlType::F32, cols: base.cols, rows: base.rows, data, scale: 1.0 };
            self.baked.insert(name.clone(), bytes);
            self.built.insert(name.clone(), t);
            self.lora_baked.insert(name.clone());
        }
        Ok(())
    }
    pub fn validate(&self, n_layer: usize) -> anyhow::Result<bool> {
        let mut nextn = true;
        let iter = self.g.tensors.values().chain(self.aux_g.into_iter().flat_map(|ag| ag.tensors.values()));
        for t in iter {
            if matches!(t.name.as_str(), "d2t" | "t2d") { continue; }
            if let Err(e) = GgmlType::from_u32(t.ty) {
                let il = t.name.strip_prefix("blk.").and_then(|r| r.split('.').next()).and_then(|i| i.parse::<usize>().ok());
                if il.is_some_and(|il| il >= n_layer) { nextn = false; continue; }
                return Err(e).with_context(|| format!("tensor {}", t.name));
            }
        }
        Ok(nextn)
    }
}

#[cfg(target_os = "linux")]
fn madvise(p: usize, n: usize, advice: i32) {
    unsafe extern "C" { fn madvise(addr: *mut std::ffi::c_void, len: usize, advice: i32) -> i32; }
    unsafe { madvise(p as *mut _, n, advice) };
}
#[cfg(not(target_os = "linux"))]
fn madvise(_: usize, _: usize, _: i32) {}

/// Pins mapped pages in RAM (`mlock`): the kernel cannot reclaim them, so memory pressure leaves them in place and a
/// prompt that streams them does not fault them back in. Returns 0, or -1 with the errno in
/// `std::io::Error::last_os_error()` (`ENOMEM` when the pages would exceed the `ulimit -l` locked-memory limit). The
/// lock lasts until the process exits or `munlock` releases it. A no-op elsewhere.
#[cfg(target_os = "linux")]
pub fn mlock(p: usize, n: usize) -> i32 {
    unsafe extern "C" { fn mlock(addr: *mut std::ffi::c_void, len: usize) -> i32; }
    unsafe { mlock(p as *mut _, n) }
}
#[cfg(not(target_os = "linux"))]
pub fn mlock(_: usize, _: usize) -> i32 { 0 }

/// Releases an `mlock`.
#[cfg(target_os = "linux")]
pub fn munlock(p: usize, n: usize) {
    unsafe extern "C" { fn munlock(addr: *const std::ffi::c_void, len: usize) -> i32; }
    unsafe { munlock(p as *const _, n); }
}
#[cfg(not(target_os = "linux"))]
pub fn munlock(_: usize, _: usize) {}

/// Windows counts the file pages a process has touched as its memory, so a model on the card looked loaded twice in
/// Task Manager. Emptying the working set after the upload leaves the pages in the file cache; the ones the CPU still
/// reads come back on use (issue #100).
pub fn trim_working_set() {
    #[cfg(windows)]
    {
        unsafe extern "system" {
            fn GetCurrentProcess() -> isize;
            fn SetProcessWorkingSetSize(p: isize, min: usize, max: usize) -> i32;
        }
        unsafe { SetProcessWorkingSetSize(GetCurrentProcess(), usize::MAX, usize::MAX) };
    }
}

/// Starts reading multiple mapped byte ranges into the page cache in one call on Windows.
pub fn prefetch_ranges(ranges: &[(usize, usize)]) {
    if ranges.is_empty() { return; }
    #[cfg(windows)]
    {
        #[repr(C)]
        struct Range { va: usize, n: usize }
        unsafe extern "system" {
            fn GetCurrentProcess() -> isize;
            fn PrefetchVirtualMemory(p: isize, count: usize, ranges: *const Range, flags: u32) -> i32;
        }
        let mut rs = Vec::with_capacity(ranges.len());
        for &(p, n) in ranges {
            if n == 0 { continue; }
            let va = p & !4095;
            rs.push(Range { va, n: (p + n) - va });
        }
        if !rs.is_empty() {
            unsafe { PrefetchVirtualMemory(GetCurrentProcess(), rs.len(), rs.as_ptr(), 0) };
        }
    }
    #[cfg(not(windows))]
    {
        for &(p, n) in ranges {
            if n > 0 { will_need(p, n); }
        }
    }
}

/// Starts reading mapped bytes p..p + n into the page cache without waiting (MADV_WILLNEED).
pub fn will_need(p: usize, n: usize) {
    // Windows has no madvise: PrefetchVirtualMemory (Windows 8+) queues the reads of the whole range at once. Without
    // it the model on a hard disk was read a page fault at a time while it decoded.
    #[cfg(windows)]
    {
        #[repr(C)]
        struct Range { va: usize, n: usize }
        unsafe extern "system" {
            fn GetCurrentProcess() -> isize;
            fn PrefetchVirtualMemory(p: isize, count: usize, ranges: *const Range, flags: u32) -> i32;
        }
        let r = Range { va: p & !4095, n: p + n - (p & !4095) };
        unsafe { PrefetchVirtualMemory(GetCurrentProcess(), 1, &r, 0) };
    }
    // One call reads at most one readahead window and silently skips the rest of its range (16 MB steps on a 4 MB
    // window read 25% of a file). The window is read_ahead_kb, 128 KB unless the system or the file system raised it.
    #[cfg(not(windows))]
    {
        let (mut a, end) = (p & !4095, p + n);
        while a < end {
            let l = (end - a).min(128 << 10);
            madvise(a, l, 3);
            a += l;
        }
    }
}

/// Bytes of the GGUF files this process has mapped now.
static MAPPED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Whether the mapped model files fit in RAM with 4 GiB to spare: then their pages stay in the page cache (`cold` is
/// a no-op) and `preload` reads them. RAM is the total, or less what other programs hold when that is known (read
/// once: a 22 GB file on a 30 GB desktop with 20 GB available thrashed the page cache when it was preloaded).
/// `STRATA_PRELOAD=0`/`1` overrides.
pub fn fits_ram() -> bool {
    match std::env::var("STRATA_PRELOAD").ok().as_deref() {
        Some("0") => false,
        Some(_) => true,
        None => {
            static RAM: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
            let ram = *RAM.get_or_init(|| crate::memory::total_ram().map(|t| crate::memory::available_ram().map_or(t, |a| a.min(t))));
            ram.is_some_and(|t| MAPPED.load(std::sync::atomic::Ordering::Relaxed) + (4 << 30) <= t)
        }
    }
}

/// Whether `path` is on a network file system (SMB, NFS, 9p, Ceph, Gluster or a FUSE mount), from
/// `/proc/self/mountinfo`. `preload` asks for the whole file at once: a server on the network then gets every read
/// together, and they take the link from all other programs (issue #94). So such a file is read when its pages are
/// touched. `STRATA_PRELOAD=1` reads it ahead all the same.
pub fn net_fs(path: &std::path::Path) -> bool {
    if std::env::var_os("STRATA_PRELOAD").is_some() { return false; }
    let (Ok(p), Ok(mounts)) = (path.canonicalize(), std::fs::read_to_string("/proc/self/mountinfo")) else { return false };
    net_fs_in(&p, &mounts)
}

/// `net_fs` for the text of a mountinfo file.
fn net_fs_in(p: &std::path::Path, mounts: &str) -> bool {
    fs_type_in(p, mounts).is_some_and(|t| ["cifs", "smb3", "smbfs", "nfs", "nfs4", "9p", "ceph", "glusterfs"].contains(&t) || t.starts_with("fuse."))
}

/// The mountinfo line of `p`'s mount: the longest mount point that is a prefix of `p` decides.
// ponytail: a mount point with a space is written with \040 and does not match, so the mount above it decides.
fn mount_line<'m>(p: &std::path::Path, mounts: &'m str) -> Option<&'m str> {
    mounts.lines().filter_map(|l| Some((l.split_once(" - ")?.0.split(' ').nth(4)?, l)))
        .filter(|(m, _)| p.starts_with(m)).max_by_key(|(m, _)| m.len()).map(|(_, l)| l)
}

/// The file system type of `p` in the text of a mountinfo file.
fn fs_type_in<'m>(p: &std::path::Path, mounts: &'m str) -> Option<&'m str> {
    mount_line(p, mounts)?.split_once(" - ")?.1.split(' ').next()
}

/// `p` is on a btrfs mount with `compress` or `compress-force` (the CachyOS default). A model that does not fit in RAM
/// re-reads expert pages from the drive, and each re-read decompresses: on a 7900 XTX + 9800X3D the CPU worker took
/// 11.6-12.3 ms a token instead of 5.4 on XFS, decode 48-78 tok/s instead of 76-86 (issue #168).
fn btrfs_compressed_in(p: &std::path::Path, mounts: &str) -> bool {
    mount_line(p, mounts).and_then(|l| l.split_once(" - ")).is_some_and(|(_, b)| {
        let mut f = b.split(' ');
        f.next() == Some("btrfs") && f.nth(1).is_some_and(|o| o.split(',').any(|o| o.starts_with("compress")))
    })
}

/// The file has `chattr +m` (no compression) or `+C` (no copy-on-write, which btrfs never compresses) set (issue #177).
#[cfg(target_os = "linux")]
fn uncompressed_file(p: &std::path::Path) -> bool {
    use std::os::fd::AsRawFd;
    unsafe extern "C" { fn ioctl(fd: i32, req: u64, ...) -> i32; }
    const FS_IOC_GETFLAGS: u64 = 0x8008_6601;
    const FS_NOCOMP_FL: u32 = 0x400;
    const FS_NOCOW_FL: u32 = 0x80_0000;
    let Ok(f) = std::fs::File::open(p) else { return false };
    let mut flags = 0u64; // the kernel writes an int; a long-sized buffer is safe either way
    unsafe { ioctl(f.as_raw_fd(), FS_IOC_GETFLAGS, &mut flags) == 0 && flags as u32 & (FS_NOCOMP_FL | FS_NOCOW_FL) != 0 }
}
#[cfg(not(target_os = "linux"))]
fn uncompressed_file(_: &std::path::Path) -> bool { false }

/// Says once when a model that does not fit in RAM is on a compressed btrfs mount (`btrfs_compressed_in`).
pub fn warn_compressed_fs(path: &std::path::Path) {
    static ONCE: std::sync::Once = std::sync::Once::new();
    if fits_ram() || ONCE.is_completed() { return; }
    let (Ok(p), Ok(m)) = (path.canonicalize(), std::fs::read_to_string("/proc/self/mountinfo")) else { return };
    if btrfs_compressed_in(&p, &m) && !uncompressed_file(&p) {
        ONCE.call_once(|| crate::say!("note: {} is on a btrfs mount with compression and does not fit in RAM, so reading it from the drive is slow. \
            Copy it into a folder with `chattr +m` or `chattr +C`, or onto another file system.", path.display()));
    }
}

/// Which I/O transport `Model::ple_embed_batch` uses for cold rows on Windows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PleIoMode {
    Iocp,
    Prefetch,
    Mmap,
}

pub fn ple_io_mode() -> PleIoMode {
    match std::env::var("STRATA_PLE_IO").ok().as_deref().map(|s| s.trim().to_ascii_lowercase()).as_deref() {
        Some("iocp") | Some("direct") => PleIoMode::Iocp,
        Some("prefetch") => PleIoMode::Prefetch,
        Some("mmap") | Some("0") => PleIoMode::Mmap,
        _ => {
            if cfg!(windows) && !fits_ram() {
                PleIoMode::Prefetch
            } else {
                PleIoMode::Mmap
            }
        }
    }
}

/// Rows of a mapped table read from its file past the page cache and OS readahead:
/// - Linux: `pread` with `O_DIRECT`.
/// - Windows: Win32 `FILE_FLAG_OVERLAPPED | FILE_FLAG_NO_BUFFERING` + `IOCP` batched parallel reads.
#[cfg(windows)]
mod win_direct {
    use std::ffi::c_void;
    use std::io;
    use std::os::windows::ffi::OsStrExt;
    use std::path::Path;
    use std::ptr;
    use std::sync::Mutex;

    pub const PAGE: usize = 4096;
    const MAX_QD: usize = 128;
    const MAX_COALESCE: usize = 32; // 128 KiB max contiguous transfer

    type Handle = isize;
    const INVALID_HANDLE_VALUE: Handle = -1;
    const GENERIC_READ: u32 = 0x8000_0000;
    const FILE_SHARE_READ: u32 = 0x1;
    const FILE_SHARE_WRITE: u32 = 0x2;
    const OPEN_EXISTING: u32 = 3;
    const FILE_FLAG_RANDOM_ACCESS: u32 = 0x1000_0000;
    const FILE_FLAG_NO_BUFFERING: u32 = 0x2000_0000;
    const FILE_FLAG_OVERLAPPED: u32 = 0x4000_0000;
    const FILE_SKIP_COMPLETION_PORT_ON_SUCCESS: u8 = 0x1;
    const FILE_SKIP_SET_EVENT_ON_HANDLE: u8 = 0x2;
    const ERROR_IO_PENDING: u32 = 997;
    const ERROR_HANDLE_EOF: u32 = 38;

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Overlapped {
        internal: usize,
        internal_high: usize,
        offset_low: u32,
        offset_high: u32,
        h_event: Handle,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct OverlappedEntry {
        completion_key: usize,
        lp_overlapped: *mut Overlapped,
        internal: usize,
        bytes_transferred: u32,
    }

    unsafe extern "system" {
        fn CreateFileW(
            name: *const u16,
            access: u32,
            share: u32,
            sec: *mut c_void,
            disp: u32,
            flags: u32,
            tmpl: Handle,
        ) -> Handle;
        fn CreateIoCompletionPort(file: Handle, existing: Handle, key: usize, threads: u32) -> Handle;
        fn SetFileCompletionNotificationModes(file: Handle, flags: u8) -> i32;
        fn ReadFile(file: Handle, buf: *mut c_void, len: u32, read: *mut u32, ov: *mut Overlapped) -> i32;
        fn GetQueuedCompletionStatusEx(
            port: Handle,
            entries: *mut OverlappedEntry,
            count: u32,
            removed: *mut u32,
            timeout_ms: u32,
            alertable: i32,
        ) -> i32;
        fn CloseHandle(h: Handle) -> i32;
        fn GetLastError() -> u32;
    }

    struct AlignedBuf {
        ptr: *mut u8,
        cap: usize,
    }
    unsafe impl Send for AlignedBuf {}
    impl AlignedBuf {
        fn empty() -> Self { Self { ptr: ptr::null_mut(), cap: 0 } }
        fn ensure(&mut self, bytes: usize) -> io::Result<*mut u8> {
            let need = bytes.max(PAGE).next_multiple_of(PAGE);
            if self.cap < need {
                if !self.ptr.is_null() {
                    unsafe { std::alloc::dealloc(self.ptr, std::alloc::Layout::from_size_align_unchecked(self.cap, PAGE)) };
                }
                let layout = std::alloc::Layout::from_size_align(need, PAGE)
                    .map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, e))?;
                let p = unsafe { std::alloc::alloc(layout) };
                if p.is_null() { return Err(io::ErrorKind::OutOfMemory.into()); }
                self.ptr = p;
                self.cap = need;
            }
            Ok(self.ptr)
        }
    }
    impl Drop for AlignedBuf {
        fn drop(&mut self) {
            if !self.ptr.is_null() {
                unsafe { std::alloc::dealloc(self.ptr, std::alloc::Layout::from_size_align_unchecked(self.cap, PAGE)) };
            }
        }
    }

    struct Slot {
        ov: Overlapped,
        expected: u32,
        buf_off: usize,
    }

    struct Scratch {
        slots: Box<[Slot]>,
        entries: Vec<OverlappedEntry>,
        free: Vec<usize>,
        pages: Vec<u64>,
        runs: Vec<(u64, u32, usize)>, // (start_page, n_pages, buf_page_idx)
        buf: AlignedBuf,
    }

    pub struct WinDirectRows {
        file: Handle,
        iocp: Handle,
        skip_on_success: bool,
        at: u64,
        row: usize,
        scratch: Mutex<Scratch>,
    }
    unsafe impl Send for WinDirectRows {}
    unsafe impl Sync for WinDirectRows {}

    impl Drop for WinDirectRows {
        fn drop(&mut self) {
            unsafe {
                if self.iocp != 0 && self.iocp != INVALID_HANDLE_VALUE { CloseHandle(self.iocp); }
                if self.file != INVALID_HANDLE_VALUE { CloseHandle(self.file); }
            }
        }
    }

    impl WinDirectRows {
        pub fn open(path: &Path, at: u64, row: usize) -> io::Result<Self> {
            let mut wpath: Vec<u16> = path.as_os_str().encode_wide().collect();
            wpath.push(0);
            let flags = FILE_FLAG_OVERLAPPED | FILE_FLAG_RANDOM_ACCESS | FILE_FLAG_NO_BUFFERING;
            let file = unsafe {
                CreateFileW(wpath.as_ptr(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, ptr::null_mut(), OPEN_EXISTING, flags, 0)
            };
            if file == INVALID_HANDLE_VALUE {
                return Err(io::Error::last_os_error());
            }
            let iocp = unsafe { CreateIoCompletionPort(file, 0, 0, 0) };
            if iocp == 0 {
                let e = io::Error::last_os_error();
                unsafe { CloseHandle(file); }
                return Err(e);
            }
            let skip_on_success = unsafe {
                SetFileCompletionNotificationModes(file, FILE_SKIP_COMPLETION_PORT_ON_SUCCESS | FILE_SKIP_SET_EVENT_ON_HANDLE) != 0
            };
            let slots: Box<[Slot]> = (0..MAX_QD)
                .map(|_| Slot {
                    ov: Overlapped { internal: 0, internal_high: 0, offset_low: 0, offset_high: 0, h_event: 0 },
                    expected: 0,
                    buf_off: 0,
                })
                .collect::<Vec<_>>()
                .into_boxed_slice();
            let scratch = Scratch {
                slots,
                entries: vec![OverlappedEntry { completion_key: 0, lp_overlapped: ptr::null_mut(), internal: 0, bytes_transferred: 0 }; 64],
                free: Vec::with_capacity(MAX_QD),
                pages: Vec::with_capacity(256),
                runs: Vec::with_capacity(128),
                buf: AlignedBuf::empty(),
            };
            Ok(Self { file, iocp, skip_on_success, at, row, scratch: Mutex::new(scratch) })
        }

        pub fn read_batch(&self, rows: &[usize], mut on_row: impl FnMut(usize, &[u8])) -> io::Result<()> {
            if rows.is_empty() { return Ok(()); }
            let mut sc = self.scratch.lock().unwrap();
            let row_len = self.row;
            let at = self.at;

            // Collect all 4 KiB pages touched by the requested rows (handles rows crossing a 4 KiB boundary).
            sc.pages.clear();
            for &r in rows {
                let o = at + (r as u64) * (row_len as u64);
                let p0 = o >> 12;
                let p1 = (o + row_len as u64 - 1) >> 12;
                sc.pages.push(p0);
                if p1 != p0 { sc.pages.push(p1); }
            }
            sc.pages.sort_unstable();
            sc.pages.dedup();
            let n_pages = sc.pages.len();
            let buf_ptr = sc.buf.ensure(n_pages * PAGE)?;

            // Coalesce consecutive pages into runs up to MAX_COALESCE (128 KiB).
            sc.runs.clear();
            let mut i = 0;
            while i < n_pages {
                let p0 = sc.pages[i];
                let mut len = 1usize;
                while i + len < n_pages && len < MAX_COALESCE && sc.pages[i + len] == p0 + len as u64 {
                    len += 1;
                }
                sc.runs.push((p0, len as u32, i));
                i += len;
            }

            let Scratch { slots, entries, free, runs, .. } = &mut *sc;
            free.clear();
            for s in (0..MAX_QD).rev() { free.push(s); }
            let slots_base = slots.as_mut_ptr();
            let mut next_run = 0usize;
            let mut inflight = 0usize;
            let mut first_err: Option<io::Error> = None;

            let reap = |min_reap: usize, inflight: &mut usize, free: &mut Vec<usize>, entries: &mut [OverlappedEntry], buf_ptr: *mut u8| -> io::Result<()> {
                let mut reaped = 0usize;
                while reaped < min_reap && *inflight > 0 {
                    let mut removed = 0u32;
                    let ok = unsafe {
                        GetQueuedCompletionStatusEx(self.iocp, entries.as_mut_ptr(), entries.len() as u32, &mut removed, 30000, 0)
                    };
                    if ok == 0 {
                        return Err(io::Error::last_os_error());
                    }
                    for e in &entries[..removed as usize] {
                        let sid = unsafe { (e.lp_overlapped as *const Slot).offset_from(slots_base) as usize };
                        let sl = unsafe { &*slots_base.add(sid) };
                        if e.bytes_transferred < sl.expected {
                            // Tail page EOF: zero the remainder so callers never see stale bytes.
                            unsafe {
                                ptr::write_bytes(buf_ptr.add(sl.buf_off + e.bytes_transferred as usize), 0, (sl.expected - e.bytes_transferred) as usize);
                            }
                        }
                        free.push(sid);
                        *inflight -= 1;
                        reaped += 1;
                    }
                }
                Ok(())
            };

            while next_run < runs.len() || inflight > 0 {
                while next_run < runs.len() && !free.is_empty() {
                    let sid = free.pop().unwrap();
                    let (p0, rlen, buf_pg) = runs[next_run];
                    next_run += 1;
                    let sl = unsafe { &mut *slots_base.add(sid) };
                    let byte_off = p0 << 12;
                    sl.ov = Overlapped {
                        internal: 0,
                        internal_high: 0,
                        offset_low: byte_off as u32,
                        offset_high: (byte_off >> 32) as u32,
                        h_event: 0,
                    };
                    sl.expected = rlen * PAGE as u32;
                    sl.buf_off = buf_pg * PAGE;
                    let dst = unsafe { buf_ptr.add(sl.buf_off) };
                    let ok = unsafe { ReadFile(self.file, dst as *mut c_void, sl.expected, ptr::null_mut(), &mut sl.ov) };
                    if ok == 0 {
                        let gle = unsafe { GetLastError() };
                        if gle == ERROR_IO_PENDING {
                            inflight += 1;
                        } else if gle == ERROR_HANDLE_EOF {
                            unsafe { ptr::write_bytes(dst, 0, sl.expected as usize); }
                            free.push(sid);
                        } else {
                            free.push(sid);
                            if first_err.is_none() {
                                first_err = Some(io::Error::from_raw_os_error(gle as i32));
                            }
                        }
                    } else if self.skip_on_success {
                        let xfer = sl.ov.internal_high as usize;
                        if xfer < sl.expected as usize {
                            unsafe { ptr::write_bytes(dst.add(xfer), 0, sl.expected as usize - xfer); }
                        }
                        free.push(sid);
                    } else {
                        inflight += 1;
                    }
                }
                if inflight > 0 {
                    let need = if next_run < runs.len() { 1 } else { inflight };
                    if let Err(e) = reap(need, &mut inflight, free, entries, buf_ptr) {
                        if first_err.is_none() { first_err = Some(e); }
                        break;
                    }
                }
            }
            if let Some(e) = first_err {
                return Err(e);
            }

            // Scatter requested rows back (copy only when a row straddles two non-contiguous sorted pages).
            let buf_slice = unsafe { std::slice::from_raw_parts(buf_ptr, n_pages * PAGE) };
            let mut tmp = Vec::with_capacity(row_len);
            for (idx, &r) in rows.iter().enumerate() {
                let o = at + (r as u64) * (row_len as u64);
                let p0 = o >> 12;
                let off0 = (o & 4095) as usize;
                let pg_i0 = sc.pages.binary_search(&p0).unwrap();
                if off0 + row_len <= PAGE {
                    let base = pg_i0 * PAGE + off0;
                    on_row(idx, &buf_slice[base..base + row_len]);
                } else {
                    let p1 = p0 + 1;
                    let pg_i1 = sc.pages.binary_search(&p1).unwrap();
                    let first = PAGE - off0;
                    tmp.clear();
                    tmp.extend_from_slice(&buf_slice[pg_i0 * PAGE + off0..pg_i0 * PAGE + PAGE]);
                    tmp.extend_from_slice(&buf_slice[pg_i1 * PAGE..pg_i1 * PAGE + (row_len - first)]);
                    on_row(idx, &tmp);
                }
            }
            Ok(())
        }
    }
}

#[cfg(target_os = "linux")]
pub struct DirectRows { f: std::fs::File, at: u64, row: usize }
#[cfg(windows)]
pub struct DirectRows { win: win_direct::WinDirectRows }
#[cfg(not(any(target_os = "linux", windows)))]
#[allow(dead_code)]
pub struct DirectRows { _unused: () }

impl DirectRows {
    /// For the table at byte `at` of `path`, `row` bytes a row.
    #[cfg_attr(not(any(target_os = "linux", windows)), allow(unused_variables))]
    pub fn open(path: &std::path::Path, at: u64, row: usize) -> Option<DirectRows> {
        #[cfg(windows)]
        {
            if ple_io_mode() != PleIoMode::Iocp {
                return None;
            }
            match win_direct::WinDirectRows::open(path, at, row) {
                Ok(win) => {
                    crate::say!("PLE direct I/O: Win32 NO_BUFFERING IOCP on {} ({row} B/row, STRATA_PLE_IO=prefetch|mmap overrides)", path.display());
                    return Some(DirectRows { win });
                }
                Err(e) => crate::say!("PLE Win32 IOCP open of {}: {e}; falling back to mapped reads", path.display()),
            }
            return None;
        }
        #[cfg(target_os = "linux")]
        {
            let on = match std::env::var("STRATA_DIRECT_ROWS").ok().as_deref() {
                Some("0") => false,
                Some(_) => true,
                None => !fits_ram() && path.canonicalize().ok().zip(std::fs::read_to_string("/proc/self/mountinfo").ok())
                    .is_some_and(|(p, m)| fs_type_in(&p, &m) == Some("zfs")),
            };
            if !on { return None; }
            use std::os::unix::fs::OpenOptionsExt;
            const O_DIRECT: i32 = if cfg!(any(target_arch = "aarch64", target_arch = "arm")) { 0o200000 }
                else if cfg!(any(target_arch = "powerpc", target_arch = "powerpc64")) { 0o400000 } else { 0o40000 };
            match std::fs::OpenOptions::new().read(true).custom_flags(O_DIRECT).open(path) {
                Ok(f) => {
                    crate::say!("reading rows of {} with O_DIRECT (STRATA_DIRECT_ROWS=0 maps them)", path.display());
                    return Some(DirectRows { f, at, row });
                }
                Err(e) => crate::say!("O_DIRECT open of {}: {e}; its rows are read through the map", path.display()),
            }
        }
        #[allow(unreachable_code)]
        None
    }

    #[cfg(windows)]
    pub fn open_win_iocp(path: &std::path::Path, at: u64, row: usize) -> std::io::Result<DirectRows> {
        Ok(DirectRows { win: win_direct::WinDirectRows::open(path, at, row)? })
    }

    /// Read a batch of rows in parallel and invoke `on_row(idx_in_rows, raw_row_bytes)` for each.
    pub fn read_batch(&self, rows: &[usize], on_row: impl FnMut(usize, &[u8])) -> std::io::Result<()> {
        #[cfg(windows)]
        {
            return self.win.read_batch(rows, on_row);
        }
        #[cfg(target_os = "linux")]
        {
            let mut buf = Vec::new();
            for (idx, &r) in rows.iter().enumerate() {
                let b = self.read(r, &mut buf)?;
                on_row(idx, b);
            }
            return Ok(());
        }
        #[cfg(not(any(target_os = "linux", windows)))]
        {
            let _ = (rows, &mut on_row);
            Err(std::io::ErrorKind::Unsupported.into())
        }
    }

    /// The bytes of row `r`, read into `buf` (whole 4 KiB pages, as O_DIRECT/NO_BUFFERING needs).
    pub fn read<'b>(&self, r: usize, buf: &'b mut Vec<u8>) -> std::io::Result<&'b [u8]> {
        #[cfg(windows)]
        {
            let mut out = None;
            self.win.read_batch(&[r], |_, b| {
                buf.clear();
                buf.extend_from_slice(b);
                out = Some(b.len());
            })?;
            return match out {
                Some(n) => Ok(&buf[..n]),
                None => Err(std::io::ErrorKind::UnexpectedEof.into()),
            };
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::FileExt;
            const P: u64 = 4096;
            let o = self.at + (r * self.row) as u64;
            let a = o & !(P - 1);
            let (len, start) = ((((o + self.row as u64) + P - 1) & !(P - 1)) - a, (o - a) as usize);
            buf.resize(len as usize + P as usize, 0);
            let s = buf.as_ptr().align_offset(P as usize);
            let w = &mut buf[s..s + len as usize];
            let mut n = 0;
            // The last page of the file reads short; the row is in it.
            while n < start + self.row {
                let k = self.f.read_at(&mut w[n..], a + n as u64)?;
                if k == 0 { return Err(std::io::ErrorKind::UnexpectedEof.into()); }
                n += k;
            }
            Ok(&buf[s + start..s + start + self.row])
        }
        #[cfg(not(any(unix, windows)))]
        { let _ = (r, buf); Err(std::io::ErrorKind::Unsupported.into()) }
    }
}

#[test]
fn net_fs_reads_mountinfo() {
    let m = "22 1 8:2 / / rw,relatime shared:1 - ext4 /dev/sda2 rw\n\
             40 22 0:35 / /mnt/nas rw,relatime shared:20 - cifs //nas/models rw,vers=3.1.1\n\
             41 40 8:17 / /mnt/nas/local rw - xfs /dev/sdb1 rw\n\
             42 22 0:40 / /home/u/remote rw,nosuid - fuse.sshfs u@host:/ rw\n\
             43 22 8:33 / /mnt/win rw - fuseblk /dev/sdc1 rw\n";
    let on = |p: &str| net_fs_in(std::path::Path::new(p), m);
    assert!(on("/mnt/nas/a.gguf") && on("/home/u/remote/a.gguf"));
    assert!(!on("/mnt/nas/local/a.gguf") && !on("/mnt/nasty/a.gguf") && !on("/home/u/a.gguf") && !on("/mnt/win/a.gguf"));
}

#[test]
fn btrfs_compression_reads_super_options() {
    let m = "22 1 0:30 /@ / rw,noatime - btrfs /dev/nvme0n1p2 rw,compress=zstd:1,ssd,subvol=/@\n\
             23 22 0:31 /@m /mnt/m rw - btrfs /dev/nvme1n1p1 rw,ssd,subvol=/@m\n\
             24 22 0:32 / /mnt/x rw - xfs /dev/sdb1 rw,compress\n\
             25 22 0:33 /@f /mnt/f rw - btrfs /dev/sdc1 rw,compress-force=zstd\n";
    let on = |p: &str| btrfs_compressed_in(std::path::Path::new(p), m);
    assert!(on("/home/u/a.gguf") && on("/mnt/f/a.gguf"));
    assert!(!on("/mnt/m/a.gguf") && !on("/mnt/x/a.gguf"));
}

#[cfg(windows)]
#[test]
fn win_direct_rows_read_batch_bit_exact_including_page_boundary() {
    let path = std::env::temp_dir().join(format!("strata_win_direct_rows_{}.bin", std::process::id()));
    let row = 72usize; // Same as Qwen4 IQ4_NL row size
    let at = 32usize;  // Unaligned tensor start (forces rows to straddle 4 KiB page boundaries!)
    let n_rows = 2000usize;
    let total = at + n_rows * row;
    let mut data = vec![0u8; total];
    for (i, b) in data.iter_mut().enumerate() {
        *b = ((i.wrapping_mul(131)).wrapping_add(i >> 8).wrapping_mul(17)) as u8;
    }
    std::fs::write(&path, &data).unwrap();

    let dr = DirectRows::open_win_iocp(&path, at as u64, row).unwrap();
    // Pick rows crossing 4 KiB boundary (row 56: 32+56*72 = 4064..4136!), duplicates, row 0, and last row.
    let mut query = vec![56usize, 0, n_rows - 1, 56, 113, 170, 500, 1234, 1999, 1];
    // Find every row that actually straddles a 4 KiB boundary and test them too.
    for r in 0..n_rows {
        let o = at + r * row;
        if (o >> 12) != ((o + row - 1) >> 12) {
            query.push(r);
        }
    }
    let mut got = vec![vec![0u8; row]; query.len()];
    dr.read_batch(&query, |idx, b| {
        assert_eq!(b.len(), row);
        got[idx].copy_from_slice(b);
    }).unwrap();
    for (idx, &r) in query.iter().enumerate() {
        let off = at + r * row;
        assert_eq!(&got[idx][..], &data[off..off + row], "mismatch at row {r} (idx {idx})");
    }
    // Single row helper must also match.
    let mut single = Vec::new();
    let s = dr.read(56, &mut single).unwrap();
    assert_eq!(s, &data[at + 56 * row..at + 57 * row]);
    drop(dr);
    let _ = std::fs::remove_file(&path);
}

#[cfg(target_os = "linux")]
#[test]
fn direct_rows_read_what_the_file_holds() {
    let path = std::env::temp_dir().join(format!("strata-direct-{}", std::process::id()));
    let bytes: Vec<u8> = (0..19_017u32).map(|i| (i * 7 % 251) as u8).collect();
    std::fs::write(&path, &bytes).unwrap();
    // SAFETY: tests that read this variable run in no other thread of this binary.
    unsafe { std::env::set_var("STRATA_DIRECT_ROWS", "1") };
    // A table at an odd offset with rows that cross pages; the last row ends 4 bytes before EOF.
    let (at, row) = (13u64, 1000usize);
    let d = DirectRows::open(&path, at, row);
    unsafe { std::env::remove_var("STRATA_DIRECT_ROWS") };
    // tmpfs has no O_DIRECT before Linux 6.6; then there is nothing to check.
    if let Some(d) = d {
        let mut buf = Vec::new();
        for r in [0, 3, 4, 18] {
            let o = at as usize + r * row;
            assert_eq!(d.read(r, &mut buf).unwrap(), &bytes[o..o + row], "row {r}");
        }
    }
    std::fs::remove_file(&path).ok();
}

#[cfg(test)]
thread_local! {
    /// `(total_calls, read_calls, started_reads)` recorded by `preload` on the current thread.
    static THREAD_PRELOAD: std::cell::Cell<(usize, usize, usize)> = const { std::cell::Cell::new((0, 0, 0)) };
}

#[cfg(test)]
pub(crate) fn thread_preload_counts() -> (usize, usize, usize) {
    THREAD_PRELOAD.with(std::cell::Cell::get)
}

/// Counts a newly mapped model file; with `read`, when the files fit in RAM (`fits_ram`), a background thread starts
/// reading it into the page cache, so experts that run on the CPU do not wait for the drive on their first use
/// (issue #49).
pub fn preload(b: &[u8], read: bool) {
    #[cfg(test)]
    THREAD_PRELOAD.with(|c| {
        let (total, reads, starts) = c.get();
        c.set((total + 1, reads + usize::from(read), starts));
    });
    MAPPED.fetch_add(b.len() as u64, std::sync::atomic::Ordering::Relaxed);
    let (p, n) = (b.as_ptr() as usize, b.len());
    // The thread holds no borrow: MADV_WILLNEED on a range unmapped in the meantime fails without a fault.
    if read && fits_ram() {
        #[cfg(test)]
        THREAD_PRELOAD.with(|c| {
            let (total, reads, starts) = c.get();
            c.set((total, reads, starts + 1));
        });
        PRELOADING.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        std::thread::spawn(move || {
            // One reader per CPU, taking 2 MB pieces in file order. A page cache page lands on the NUMA node of the
            // thread that reads it, so on a two-socket host the model spreads over both nodes instead of filling the
            // first. Not measured on two nodes; `numactl --interleave=all` is the sure way (docs/DEEPSEEK_L40S.md).
            let next = std::sync::atomic::AtomicUsize::new(0);
            let k = std::thread::available_parallelism().map_or(1, |k| k.get());
            std::thread::scope(|s| for _ in 0..k { s.spawn(|| loop {
                let a = next.fetch_add(2 << 20, std::sync::atomic::Ordering::Relaxed);
                if a >= n { break; }
                will_need(p + a, (2 << 20).min(n - a));
            }); });
            PRELOADING.fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
        });
    }
}

/// Takes the bytes of an unmapped model file off the count.
pub fn unmapped(n: usize) {
    MAPPED.fetch_sub(n as u64, std::sync::atomic::Ordering::Relaxed);
}

/// `preload` threads still queueing reads.
static PRELOADING: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Whether every read `preload` asked for is queued: from then on a readahead request for a part of the model adds
/// nothing. False until then, and always when the model does not fit in RAM.
pub fn preloaded() -> bool {
    static FITS: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    PRELOADING.load(std::sync::atomic::Ordering::Relaxed) == 0 && *FITS.get_or_init(fits_ram)
}

/// Drops the whole pages of `b` (MADV_DONTNEED): bytes now on the GPU, whose host copy competes with the experts that
/// missed VRAM for page cache. Expert files exceed the page cache, so pages read once at load would otherwise outlive
/// the experts a prompt reads from it. `STRATA_COLD_KEEP` only marks them reclaimable (MADV_COLD) instead. Nothing is
/// dropped when the model fits in RAM (`fits_ram`).
pub fn cold(b: &[u8]) {
    if fits_ram() { return; }
    let (a, e) = ((b.as_ptr() as usize + 4095) & !4095, (b.as_ptr() as usize + b.len()) & !4095);
    if e > a { madvise(a, e - a, if std::env::var_os("STRATA_COLD_KEEP").is_some() { 20 } else { 4 }); }
}

/// `cold` for weights a VRAM copy now serves: MADV_PAGEOUT drops the pages from the page cache too, so a model
/// larger than RAM keeps room there for the experts it still reads from the host. STRATA_NO_PAGEOUT turns it off.
pub fn drop_cached(b: &[u8]) {
    if fits_ram() || std::env::var_os("STRATA_NO_PAGEOUT").is_some() { return cold(b); }
    let (a, e) = ((b.as_ptr() as usize + 4095) & !4095, (b.as_ptr() as usize + b.len()) & !4095);
    if e > a { madvise(a, e - a, 21); }
}

/// Reads ranges of mapped weights into the page cache from a background thread (`will_need`), in the order sent, so
/// a cold read keeps many drive reads in flight instead of one page fault at a time. Dropping it joins the thread.
pub struct Prefetch { tx: Option<std::sync::mpsc::Sender<Vec<(usize, usize)>>>, th: Option<std::thread::JoinHandle<()>> }

impl Prefetch {
    pub fn start() -> Prefetch {
        let (tx, rx) = std::sync::mpsc::channel::<Vec<(usize, usize)>>();
        let th = std::thread::spawn(move || for rs in rx { for (p, n) in rs { will_need(p, n); } });
        Prefetch { tx: Some(tx), th: Some(th) }
    }
    /// (address, bytes) ranges of mapped weights.
    pub fn send(&self, rs: Vec<(usize, usize)>) { let _ = self.tx.as_ref().unwrap().send(rs); }
}

impl Drop for Prefetch {
    fn drop(&mut self) {
        self.tx = None;
        if let Some(t) = self.th.take() { let _ = t.join(); }
    }
}

/// Dot product with 16 independent partial sums, so the compiler vectorizes it (a single running f32 sum cannot
/// be). 32 and 64 sums measured slower.
pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut acc = [0f32; 16];
    let (ca, cb) = (a.chunks_exact(16), b.chunks_exact(16));
    let tail: f32 = ca.remainder().iter().zip(cb.remainder()).map(|(x, y)| x * y).sum();
    for (x, y) in ca.zip(cb) { for i in 0..16 { acc[i] += x[i] * y[i]; } }
    acc.iter().sum::<f32>() + tail
}

#[cfg(target_os = "linux")]
#[test]
fn nocow_file_counts_as_uncompressed() {
    let d = std::env::temp_dir().join(format!("strata-nocow-{}", std::process::id()));
    std::fs::create_dir_all(&d).unwrap();
    let f = d.join("m");
    std::fs::write(&f, b"").unwrap();
    let plain = uncompressed_file(&f);
    // Only btrfs (and a few others) take +C; elsewhere there is nothing to check.
    let set = std::process::Command::new("chattr").arg("+C").arg(&f).status().is_ok_and(|s| s.success());
    let after = uncompressed_file(&f);
    std::fs::remove_dir_all(&d).ok();
    assert!(!plain);
    if set { assert!(after) }
}
