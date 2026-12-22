use super::*;
use crate::{config::ModelConfig, gguf::{Gguf, MoeOptions, Value}, quant::GgmlType};
use std::cell::Cell;

const K: &str = "indexer.k_proj.weight";
const DOWN: &str = "ffn_down_shexp.weight";
const NORM: &str = "post_attention_norm.weight";

fn fixture(f: impl FnOnce(&Weights<'_>)) {
    struct Temp(std::path::PathBuf);
    impl Drop for Temp { fn drop(&mut self) { let _ = std::fs::remove_dir_all(&self.0); } }
    use std::sync::atomic::{AtomicUsize, Ordering};
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    let at = std::env::temp_dir().join(format!("strata-layer-upload-{}-{}",
        std::process::id(), NEXT.fetch_add(1, Ordering::Relaxed)));
    std::fs::create_dir(&at).unwrap();
    let dir = Temp(at);
    let open = |name: &str, seed| {
        let p = dir.0.join(name);
        crate::testutil::make_qwen3(&p, seed);
        Gguf::open_with_ple(&p, MoeOptions::default(), None).unwrap()
    };
    let (mut g, mut aux) = (open("base.gguf", 0), open("aux.gguf", 63));
    g.meta.insert("qwen3.block_count".into(), Value::U32(6));
    g.meta.insert("qwen3.loop.end".into(), Value::U32(1));
    fn role(g: &mut Gguf, from: &str, il: usize, suffix: &str) {
        let mut info = g.tensors[&format!("blk.0.{from}")].clone();
        info.name = format!("blk.{il}.{suffix}");
        g.tensors.insert(info.name.clone(), info);
    }
    role(&mut g, "attn_q.weight", 0, K);
    role(&mut g, "attn_k.weight", 1, K);
    role(&mut g, "attn_v.weight", 3, K);
    role(&mut aux, "attn_k.weight", 3, K); // primary precedes aux
    role(&mut aux, "attn_k.weight", 4, K);
    role(&mut g, "ffn_down.weight", 0, DOWN);
    role(&mut aux, "ffn_gate.weight", 4, DOWN);
    role(&mut g, "attn_v.weight", 1, "ffn_norm.weight"); // qwen3 alias, not raw canonical name
    role(&mut g, "attn_v.weight", 5, K);
    g.tensors.get_mut(&format!("blk.5.{K}")).unwrap().ty = u32::MAX; // unresolved direct falls back, like CPU layer()
    assert_eq!(ModelConfig::from_gguf(&g).unwrap().phys_layer, [0; 6]);
    let mut weights = Weights::new_with_aux(&g, Some(&aux)).unwrap();
    let t = weights.get(&format!("blk.0.{DOWN}")).unwrap();
    weights.built.insert(format!("blk.2.{DOWN}"), Tensor { scale: 3.0, ..t });
    f(&weights);
}

// Compare the actual source bytes, shape, dtype and post-dequant scale, not just tensor names.
#[derive(Clone, PartialEq, Eq)]
struct Bytes(Vec<u8>);
impl std::fmt::Debug for Bytes {
    fn fmt(&self, out: &mut std::fmt::Formatter<'_>) -> std::fmt::Result { write!(out, "{} bytes", self.0.len()) }
}
fn mark(t: &Tensor<'_>) -> (Bytes, usize, usize, GgmlType, u32) {
    (Bytes(t.data.to_vec()), t.rows, t.cols, t.ty, t.scale.to_bits())
}

#[test]
fn logical_overrides_do_not_replace_the_physical_upload() {
    fixture(|w| {
        let cache = Default::default();
        let calls = Cell::new(0);
        let mut seen = HashMap::new();
        for il in [0, 1, 2, 3, 4, 5, 2, 1, 0] {
            for (s, sources) in [(K, [0, 1, 0, 3, 4, 0]), (DOWN, [0, 0, 2, 0, 4, 0]),
                                  (NORM, [0, 1, 0, 0, 0, 0])] {
                let source = sources[il];
                let expected = mark(&w.get(&format!("blk.{source}.{s}")).unwrap());
                assert_eq!(mark(&w.layer(il, s).unwrap()), expected);
                let (serial, contents) = cached(&cache, w, il, s, |t| {
                    calls.set(calls.get() + 1);
                    Ok((calls.get(), mark(t)))
                }).unwrap();
                assert_eq!(contents, expected, "wrong source: layer {il}, role {s}");
                assert_eq!(*seen.entry((source, s)).or_insert(serial), serial);
            }
        }
        assert_eq!(seen.len(), 9); // four K sources, three shared-down sources, two norms
        assert_eq!(calls.get(), 9);
    });
}

#[test]
fn each_part_uploads_its_own_fallback_even_if_a_virtual_override_is_first() {
    fixture(|w| {
        let caches = [Default::default(), Default::default()];
        let mut n = 0;
        let mut serial = |part, il| cached(&caches[part], w, il, K, |t| {
            n += 1;
            Ok((n, mark(t)))
        }).unwrap();
        let first = serial(0, 1);
        let shared0 = serial(0, 2);
        let second = serial(1, 3);
        let shared1 = serial(1, 5);
        assert_ne!(first.1, shared0.1);
        assert_ne!(second.1, shared1.1);
        assert_eq!(shared0.1, shared1.1);
        assert_ne!(shared0.0, shared1.0);
        assert_eq!(serial(0, 0), shared0);
        assert_eq!(serial(1, 2), shared1);
        assert_eq!(n, 4);
    });
}

#[test]
fn unresolved_and_failed_uploads_never_replace_cached_successes() {
    fixture(|w| {
        let cache = Default::default();
        let base = cached(&cache, w, 0, K, |t| Ok(mark(t))).unwrap();
        assert!(cached(&cache, w, 1, K, |_| anyhow::bail!("synthetic upload failure")).is_err());
        assert_eq!(cached(&cache, w, 2, K, |_| panic!("physical weight re-uploaded")).unwrap(), base);
        assert!(cached(&cache, w, 3, "absent.role", |_| panic!("missing weight uploaded")).is_err());
        assert_eq!(cache.borrow().len(), 1);
        let direct = cached(&cache, w, 1, K, |t| Ok(mark(t))).unwrap();
        assert_ne!(direct, base);
        assert_eq!(cached(&cache, w, 1, K, |_| panic!("direct weight re-uploaded")).unwrap(), direct);
        assert_eq!(cached(&cache, w, 5, K, |_| panic!("fallback to existing physical weight")).unwrap(), base);
    });
}
