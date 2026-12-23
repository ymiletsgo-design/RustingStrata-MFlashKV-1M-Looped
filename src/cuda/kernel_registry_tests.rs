// Included inside cuda::tests so existing filtered unit-test names keep working.
type KernelSet = std::collections::BTreeSet<String>;

// 5b7dc5bb: the QSA pool/scorer, paged KV/attention and loop-state kernels have
// explicit host launch sites. They are required fixed exports even when that
// type of model isn't being run; this is a loader contract, not a feature test.
const PAGED_LOOP_EXPORTS: [&str; 21] = [
    "qsa_pool_q8", "qsa_score_q8", "qsa_hist_11", "qsa_hist_thresh", "qsa_compact_cand", "qsa_select_final", "qsa_ring_sel", "qsa_pool_q4", "qsa_score_q4", "qsa_score_q4_dec",
    "kv_store_paged", "kv_store_paged_turbo",
    "mflashkv_post_req", "mflashkv_scatter_kv", "mflashkv_gather_kv", "attn_prefill_paged_256",
    "loop_entry_prep", "loop_entry_apply", "loop_mixer_norm", "loop_mixer_apply", "loop_cd_hidden",
];

fn checked_registry(names: Vec<String>, required_count: usize) -> KernelSet {
    let count = names.len();
    let names: KernelSet = names.into_iter().collect();
    assert_eq!(names.len(), count, "duplicate kernel in the required registry");
    assert_eq!(count, required_count);
    for name in PAGED_LOOP_EXPORTS {
        assert!(names.contains(name), "required paged/loop export {name} removed");
    }
    assert!(!names.contains("ink_attn_q8_hd128"), "q8/q8 decode is an optional, separate lookup");
    names
}

fn assert_same_kernels(expected: &KernelSet, actual: &KernelSet, label: &str) {
    let missing: Vec<_> = expected.difference(actual).collect();
    let extra: Vec<_> = actual.difference(expected).collect();
    assert!(missing.is_empty() && extra.is_empty(), "{label}: missing {missing:?}; extra {extra:?}");
}

fn int8_registry(base: &KernelSet, prefixes: &[&str]) -> KernelSet {
    let mut expanded = base.clone();
    for ty in super::QTYPES.into_iter().filter(|ty| !ty.float_x()) {
        for p in prefixes {
            assert!(expanded.insert(super::kname(p, ty)), "unexpected preexisting int8 family");
        }
    }
    expanded
}

#[test]
fn kernel_names() {
    let sm70 = checked_registry(super::kernel_names(false), 419);
    let sm80 = checked_registry(super::kernel_names(true), 491);
    assert!(!sm70.iter().any(|name| name.starts_with("gemmi") || name.starts_with("gemmd")));
    for anchor in ["gemmi_q4_k", "gemmis_q2_k", "gemmd_q8_0"] {
        assert!(sm80.contains(anchor), "missing literal device entry {anchor}");
    }
    let expected = int8_registry(&sm70, &["gemmi", "gemmis", "gemmd"]);
    assert_same_kernels(&expected, &sm80, "sm_80 int8 matrix-core families");
}

#[test]
fn kernel_names_tu11x_dp4a() {
    let sm70 = checked_registry(super::kernel_names(false), 419);
    let tu11x = checked_registry(super::kernel_names_with(false, true), 467);
    for anchor in ["gemmi_q4_k", "gemmis_q8_0"] {
        assert!(tu11x.contains(anchor), "missing literal Turing entry {anchor}");
    }
    assert!(tu11x.iter().all(|name| !name.starts_with("gemmd")));
    let expected = int8_registry(&sm70, &["gemmi", "gemmis"]);
    assert_same_kernels(&expected, &tu11x, "TU11x DP4A; no gemmd_*");
}

// The literal anchors express the intended difference; membership is read from the
// production HIP loader. A lost entry must fail even without a HIP driver or CXX.
#[test]
fn kernel_names_hip() {
    let mut expected = checked_registry(super::kernel_names(false), 419);
    let hip = checked_registry(crate::hip::required_kernel_names_for_test(), 422);
    expected.extend(["mla_attn_wmma", "idx_score_wmma", "mla_qpack"].map(String::from));
    assert_same_kernels(&expected, &hip, "HIP loader vs base CUDA plus HIP-only entries");
}

// The host preprocessor handles conditional exports and token-pasted names. It
// does NOT assemble device code. Count only *definitions* (possibly followed by
// another definition on the same expanded line), never declarations or calls.
fn cuda_export_definitions(source: &str) -> KernelSet {
    let source = source.split_ascii_whitespace().collect::<Vec<_>>().join(" ");
    let mut names = KernelSet::new();
    for decl in source.split("extern \"C\"").skip(1) {
        let Some(decl) = decl.trim_start().strip_prefix("__global__") else { continue };
        let decl = decl.trim_start().strip_prefix("void ").expect("unexpected global return type");
        let (name, args) = decl.split_once('(').expect("missing kernel parameters");
        let name = name.trim();
        assert!(!name.is_empty() && name.bytes().all(|c| c.is_ascii_alphanumeric() || c == b'_'),
                "invalid kernel name {name:?}");
        let mut depth = 1u32;
        let close = args.char_indices().find_map(|(i, c)| {
            if c == '(' { depth += 1; }
            if c == ')' { depth -= 1; }
            (depth == 0).then_some(i)
        }).expect("unterminated kernel parameters");
        if args[close + 1..].trim_start().starts_with('{') {
            assert!(names.insert(name.to_owned()), "duplicate device export {name}");
        }
    }
    names
}

#[test]
fn kernel_export_parser_drops_declarations() {
    let sample = "extern \"C\" __global__ void placeholder(int x);\nextern \"C\" __global__ void\nreal(void (*f)(int)) { f(0); }";
    assert_eq!(cuda_export_definitions(sample), ["real".to_owned()].into_iter().collect());
}

// CPU-only, opt-in. From the repository:
// cargo test --lib cuda::tests::kernel_registry_preprocessed_exports -- --exact --ignored
// CXX can select a GCC- or
// Clang-compatible preprocessor executable. No CUDA/HIP SDK, GPU or model.
#[test]
#[ignore = "requires a GCC/Clang-compatible host C++ preprocessor"]
fn kernel_registry_preprocessed_exports() {
    let cxx = std::env::var_os("CXX").unwrap_or_else(|| "c++".into());
    let file = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src/cuda/kernels.cu");
    // HIP's compat.h sets STRATA_HIP=1 and __CUDA_ARCH__=700. We test its
    // kernel declarations, not the SDK header or machine code behind them.
    // TU11x still compiles DP4A exports with MMA_FMA=1 when STRATA_NO_DP4A
    // disables loading them; the binary and the required registry then differ by 48.
    for (arch, fma, hip, wmma, no_dp4a) in [
        (700,0,0,0,false), (750,0,0,0,false), (750,1,0,0,false), (750,1,0,0,true),
        (800,0,0,0,false), (860,0,0,0,false), (700,0,1,0,false), (700,0,1,1,false),
    ] {
        for (k,v) in [(0,0),(1,1),(2,2),(4,4),(1,4)] {
            let output = std::process::Command::new(&cxx)
                .args(["-E","-P","-x","c++","-D__launch_bounds__(...)="])
                .args([format!("-D__CUDA_ARCH__={arch}"),format!("-DMMA_FMA={fma}"),
                       format!("-DSTRATA_HIP={hip}"),format!("-DGEMM_WMMA={wmma}"),
                       format!("-DK_MODE={k}"),format!("-DV_MODE={v}"),format!("-DKV_MODE={k}")])
                .arg(&file).output().expect("cannot start host C++ preprocessor; set CXX");
            assert!(output.status.success(), "preprocessing failed: {}", String::from_utf8_lossy(&output.stderr));
            let actual = cuda_export_definitions(&String::from_utf8(output.stdout).unwrap());
            let required = if hip == 1 {
                checked_registry(crate::hip::required_kernel_names_for_test(), 422)
            } else {
                let dp4a = fma == 1 && !no_dp4a;
                let count = if arch >= 800 { 491 } else if dp4a { 467 } else { 419 };
                checked_registry(super::kernel_names_with(arch >= 800, dp4a), count)
            };
            let mut expected = if no_dp4a {
                let compiled = int8_registry(&required, &["gemmi","gemmis"]);
                assert_eq!(compiled.difference(&required).count(), 48);
                compiled
            } else { required };
            // Both source backends emit an extra definition in q8/q8 mode; CUDA's
            // optional lookup does not make it a member of its required registry.
            if k == 1 && v == 1 { assert!(expected.insert("ink_attn_q8_hd128".to_owned())); }
            assert_same_kernels(&expected, &actual, &format!("arch={arch} fma={fma} hip={hip} wmma={wmma} no_dp4a={no_dp4a} kv={k}/{v}"));
        }
    }
}
