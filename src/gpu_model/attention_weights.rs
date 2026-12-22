//! Weight payload of the six mandatory ordinary-attention roles. No KV, expert pool or workspace.
use crate::config::{LayerKind, ModelConfig};
use crate::quant::GgmlType;
use crate::weights::Weights;
use std::{collections::HashSet, ops::Range};

pub(super) const ROLES: [&str; 6] = [
    "attn_q.weight", "attn_k.weight", "attn_v.weight",
    "attn_q_norm.weight", "attn_k_norm.weight", "attn_output.weight",
];

/// Bytes requested by successful ordinary core uploads on this part, before allocator rounding.
/// If a future architecture aliases a core name, keep the old estimate rather than count its file twice.
pub(super) fn logical_bytes(w: &Weights<'_>, c: &ModelConfig, range: Range<usize>) -> Option<usize> {
    if c.aliases.iter().any(|&(from, to)| ROLES.iter().any(|s| s.ends_with(from) || s.ends_with(to))) {
        return None;
    }
    let mut keys = HashSet::new();
    let mut sum = 0usize;
    for il in range {
        if *c.layers.get(il)? != LayerKind::Attn { continue; }
        for (i, suffix) in ROLES.iter().enumerate() {
            let (block, direct) = w.layer_source(il, suffix);
            if !keys.insert((block, i)) { continue; }
            let t = match direct {
                Some(t) => t,
                None => w.get(&format!("blk.{block}.{suffix}")).ok()?,
            };
            let n = if t.ty == GgmlType::F16 && crate::backend::upload_type(t.ty) == GgmlType::F32 {
                t.rows.checked_mul(t.cols)?.checked_mul(4)?
            } else {
                t.data.len()
            };
            sum = sum.checked_add(n)?;
        }
    }
    Some(sum)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::{Gguf,MoeOptions,Value};

    #[test]
    fn direct_fp16_and_inherited_weights_count_once_per_range() {
        let t=std::env::temp_dir().join(format!("strata-attn-payload-{}.gguf",std::process::id()));
        crate::testutil::make_qwen3(&t,8);
        let mut g=Gguf::open_with_ple(&t,MoeOptions::default(),None).unwrap();
        g.meta.insert("qwen3.block_count".into(),Value::U32(4));
        g.meta.insert("qwen3.loop.end".into(),Value::U32(1));
        let mut override_q=g.tensors["blk.0.attn_q.weight"].clone();
        override_q.name="blk.1.attn_q.weight".into(); override_q.ty=1; // GGML F16
        g.tensors.insert(override_q.name.clone(),override_q);
        let mut c=ModelConfig::from_gguf(&g).unwrap();
        let w=Weights::new(&g).unwrap();
        // Four 64*64 matrices and two 64-wide vectors, each uploaded as F32.
        let base=(4*64*64+2*64)*4;
        assert_eq!(logical_bytes(&w,&c,0..0),Some(0));
        assert_eq!(logical_bytes(&w,&c,0..1),Some(base));
        assert_eq!(logical_bytes(&w,&c,1..2),Some(base));
        assert_eq!(logical_bytes(&w,&c,1..4),Some(base+64*64*4));
        c.layers[1]=LayerKind::Delta;
        assert_eq!(logical_bytes(&w,&c,1..4),Some(base));
        c.aliases=&[("attn_q.weight","future_q_storage.weight")];
        assert_eq!(logical_bytes(&w,&c,0..4),None);
        drop(w);drop(g);std::fs::remove_file(t).ok();
    }
}
