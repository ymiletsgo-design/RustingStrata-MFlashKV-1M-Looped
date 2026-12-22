use super::*;
use crate::{config::ModelConfig, gguf::{Gguf, MoeOptions, Value}};
use std::{path::PathBuf, sync::atomic::{AtomicUsize, Ordering}};

fn tiny(run: impl FnOnce(&Weights<'_>)) {
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    struct Temp(PathBuf);
    impl Drop for Temp { fn drop(&mut self) { let _ = std::fs::remove_dir_all(&self.0); } }
    let p = std::env::temp_dir().join(format!("strata-mhc-pair-{}-{}", std::process::id(), NEXT.fetch_add(1, Ordering::Relaxed)));
    std::fs::create_dir(&p).unwrap(); let dir = Temp(p);
    let open = |name, seed| {
        let path = dir.0.join(name);
        crate::testutil::make_qwen3(&path, seed);
        Gguf::open_with_ple(&path, MoeOptions::default(), None).unwrap()
    };
    let (mut g, mut aux) = (open("base.gguf", 3), open("aux.gguf", 68));
    // Keep only small local fixture data. Use the real SenseNova alias table and a two-block loop.
    for (k,v) in g.meta.clone() {
        if let Some(s) = k.strip_prefix("qwen3.") { g.meta.insert(format!("sensenova_loop.{s}"), v); }
    }
    g.meta.insert("general.architecture".into(), Value::Str("sensenova_loop".into()));
    for (key,n) in [("block_count",8),("loop.end",2),("mhc.streams",2)] {
        g.meta.insert(format!("sensenova_loop.{key}"), Value::U32(n));
    }
    g.meta.insert("sensenova_loop.attention.recurrent_layers".into(), Value::Arr(vec![Value::Bool(false);8]));
    g.meta.insert("sensenova_loop.mhc.layer_kinds".into(), Value::Arr([1,2,1,2,1,2,1,2].into_iter().map(Value::U32).collect()));
    fn role(g: &mut Gguf, source: &str, il: usize, suffix: &str, dims: &[u64]) {
        let mut t = g.tensors[&format!("blk.0.{source}")].clone();
        t.name = format!("blk.{il}.{suffix}"); t.dims = dims.to_vec();
        g.tensors.insert(t.name.clone(), t);
    }
    role(&mut g,"attn_norm.weight",1,"attn_norm.weight",&[64]);
    for il in 0..2 {
        for p in ["mhc_attn","mhc_ffn"] {
            role(&mut g, if il==0 {"attn_q.weight"} else {"attn_k.weight"}, il, &format!("{p}.weight"), &[128,8]);
            role(&mut g, if il==0 {"attn_v.weight"} else {"ffn_up.weight"}, il, &format!("{p}.bias"), &[8]);
        }
    }
    role(&mut g,"ffn_gate.weight",2,"mhc_attn.bias",&[8]);
    role(&mut g,"attn_v.weight",3,"hc_ffn_fn.weight",&[128,8]);
    role(&mut g,"ffn_up.weight",4,"mhc_ffn.weight",&[128,8]);
    role(&mut g,"ffn_down.weight",4,"mhc_ffn.bias",&[8]);
    role(&mut aux,"attn_k.weight",5,"hc_attn_fn.weight",&[128,8]);
    role(&mut aux,"attn_v.weight",4,"hc_attn_fn.bias",&[8]);
    role(&mut g,"attn_v.weight",6,"mhc_ffn.bias",&[8]);
    g.tensors.get_mut("blk.6.mhc_ffn.bias").unwrap().ty = u32::MAX; // matches CPU physical fallback
    assert_eq!(ModelConfig::from_gguf(&g).unwrap().phys_layer, [0,1,0,1,0,1,0,1]);
    let mut w=Weights::new_with_aux(&g,Some(&aux)).unwrap();
    let t=w.get("blk.0.mhc_attn.bias").unwrap();
    w.built.insert("blk.7.mhc_ffn.bias".into(), Tensor{scale:-2.,..t});
    run(&w);
}

fn bits(t: &Tensor<'_>) -> Vec<u32> { t.to_f32().iter().map(|x|x.to_bits()).collect() }

#[test]
fn bias_and_matrix_select_independent_sources_for_each_router_role() {
    tiny(|w| {
        for order in [[0,1,2,3,4,5,6,7],[7,4,3,1,6,2,0,5]] {
            let cache = Cache::default();
            let mut builds=0;
            let mut seen=HashMap::new();
            for il in order.into_iter().chain(order.into_iter().rev()) {
                for (p, wm, bm) in [
                    ("mhc_attn", [0,1,0,1,0,5,0,1], [0,1,2,1,4,1,0,1]),
                    ("mhc_ffn", [0,1,0,3,4,1,0,1], [0,1,0,1,4,1,0,7]),
                ] {
                    let expected_w=bits(&w.get(&format!("blk.{}.{p}.weight",wm[il])).unwrap());
                    let expected_b=bits(&w.get(&format!("blk.{}.{p}.bias",bm[il])).unwrap());
                    let (id,mat,bias)=cached(&cache,w,il,p,|s,b| {
                        builds+=1; Ok((builds,bits(&w.layer(il,s)?),bits(b)))
                    }).unwrap();
                    assert!(mat==expected_w && bias==expected_b,"wrong layer or prefix: {il} {p}");
                    let pair=(p,wm[il],bm[il]);
                    if let Some(prev)=seen.get(&pair) { assert_eq!(id,*prev); }
                    else { assert!(!seen.values().any(|&v|v==id)); seen.insert(pair,id); }
                }
            }
            assert_eq!(seen.len(),builds);
        }
    });
}

#[test]
fn build_failure_never_commits_a_partial_pair_or_changes_the_baseline() {
    tiny(|w| {
        let first = Cache::default();
        assert_eq!(cached(&first,w,0,"mhc_attn",|_,_|Ok(11)).unwrap(),11);
        assert!(cached(&first,w,2,"mhc_attn",|_,_|anyhow::bail!("synthetic failed upload")).is_err());
        assert_eq!(first.borrow().len(),1);
        assert_eq!(cached(&first,w,6,"mhc_attn",|_,_|panic!("lost physical fallback")).unwrap(),11);
        assert_eq!(cached(&first,w,2,"mhc_attn",|_,_|Ok(12)).unwrap(),12);
        assert!(cached(&first,w,2,"missing_prefix",|_,_|panic!("built with a missing bias")).is_err());
        assert_eq!(first.borrow().len(),2);
        let other_part = Cache::default();
        assert_eq!(cached(&other_part,w,2,"mhc_attn",|_,_|Ok(21)).unwrap(),21);
    });
}
