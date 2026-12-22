#!/usr/bin/env python3
"""Offline source-bound scheduling fixture: rustc-only trace, no GPU/CUDA or model run."""
import argparse
import hashlib
import os
import re
from pathlib import Path
import subprocess
import tempfile

root=Path(__file__).resolve().parents[1]
P="aaa67e59aa4df87792b5448706e6a38388b7c9de"
def prior(name):
    return subprocess.check_output(["git","-C",str(root),"show",P+":"+name])
pins={"src/gpu_model.rs":"86ad92a35eb1f588c943ca1e49640b3a1a870fa023d1b8bf9f3f45a7b84707be",
      "src/backend.rs":"f25b4fd15dc3b6a7f22cd6f78e9be44c11313414e009d2b8830d4a0c40c7c7f6",
      "src/cuda/mod.rs":"95fa9163a8930543ead818095ebeabdfea219ffb4d8d7ad3c2c2f1bb0359d8ca",
      "src/cuda/kernels.cu":"6c3a25962def701ca2323f2a1172caee1d79a920787ddb580640d82b0fa81aa6",
      "src/quant/mod.rs":"76850efa9daa0efe0521be81d4787386dfe2d2a81dd3c12a26f64ade755fb82e",
      "Cargo.lock":"90ecbd89570a8e43da510d6ce636ec55c69413b432f982801aa89dbce8c7b5ba"}
raw={name:prior(name) for name in pins}
assert all(hashlib.sha256(raw[name]).hexdigest()==v for name,v in pins.items())
for name in pins:
    if name!="src/gpu_model.rs":
        assert (root/name).read_bytes()==raw[name], "backend/driver pins changed"
old=raw["src/gpu_model.rs"].decode()
new=(root/"src/gpu_model.rs").read_text()
cuda=raw["src/cuda/mod.rs"].decode();backend=raw["src/backend.rs"].decode()
kernel=raw["src/cuda/kernels.cu"].decode()
assert "fn moe_down_combine(" not in cuda and "fn moe_down_combine(" in backend
assert 'sizes.into_iter().map(|(name, n)| Ok((name, gpu.zeros::<f32>(TMAX * n)?)))' in new
assert 'self.gemvq_pair(w, x, x_stride, xq, y, y_stride, nt, (0, 0, 0, 1.0f32), 1)' in cuda
assert 'let mut b = $g.st().launch_builder(f);' in cuda
assert 'if nt == 1 {' in cuda  # eager/capture share this st->launch path.
assert 'if (e < 0) return;' in kernel and 'if (mb)' in kernel
assert 'return Ok(g.0.launch()?);' in cuda and 'let r = f();' in cuda and 'self.stream.end_capture(' in cuda

def between(s,left,right):
    assert s.count(left)==1, left
    a=s.index(left);z=s.index(right,a+len(left))
    return s[a:z]

def fragment(s):
    return between(s,'''                    if sh_gemm {
                        let s = shared.as_ref().unwrap();
                        g.gemm_dense(&s.down,''',"                    if !self.m.loras.is_empty()")
# Construct real before/after blocks with the same synthetic typed arguments and spy GPU. Kernels
# from upstream are NOT compiled or replaced on the target; the trace exercises scheduling, not logits.
# Directly compile the pinned dtype catalog, packed row geometry, CUDA width checker and native
# sw closure. This is host-only, without cudarc, device data, or model execution.
quant=raw["src/quant/mod.rs"].decode()
kind=between(quant,"#[derive(Clone, Copy, Debug, PartialEq, Eq)]\npub enum GgmlType","\nimpl GgmlType")
enums=re.search(r"pub enum GgmlType \{([^}]+)",kind).group(1).strip().split(", ")
enum_list=", ".join("GgmlType::"+t.strip() for t in enums)
typemethods=between(quant,"    pub fn float_x(self)","\n}\n")
actual_catalog=between(kernel,"#define FTYPES(X)","#define QTYPES(X)")
available=re.findall(r"X\(\d+, (\w+),",actual_catalog)
float_kernels=re.findall(r"X\(\d+, (\w+),",actual_catalog.split("#define ITYPES(X)")[0])
assert len(available)==len(set(available)) and 'FTYPES(DEF_FGEMV)' in kernel and 'ITYPES(DEF_IGEMV)' in kernel
assert 'extern "C" __global__ void moe_gemv_##NAME' in kernel
gemvcheck=between(cuda,"    fn gemv_cols(","\n    /// Whether the prefill GEMM")
native_sw=between(old,"        let sw = |ty: GgmlType","\n        let (dk,")
assert 'if let Some(g) = self.graphs.lock().unwrap().get(&key) { return Ok(g.0.launch()?); }' in cuda
assert 'std::env::var_os("STRATA_NO_GRAPH").is_some()' in cuda and 'std::env::var_os("STRATA_CUDA_SYNC").is_some()' in cuda
assert 'None => sw(md.ty, "ge", "ue", c.n_ff_exp, kt, "ffq")' in old
assert 'sq = sw(s.down.ty, "shg", "shu", c.n_ff_shexp, nt, "shq")?' in old
setup=r"""
let nt=f.nt; let resume=f.resume; let sh_gemm=f.gemm; let ne=f.ne; let k=f.k; let kt=nt*k;
let il=if f.draft_head{30usize}else{7}; let pass=if f.recurrent{1usize}else{0};
let c=Config{n_layer:30,n_expert:f.experts,n_ff_exp:f.rc,n_ff_shexp:f.sc}; let l=Layer{hc:f.hc.then_some(1),mhc:f.mhc.then_some(1)};
let rot=f.rot.then_some(1);
let off=ne.saturating_mul(c.n_ff_exp).saturating_mul(8); // two synthetic F32 gate/up matrices
let bytes=f.rd.row_bytes(c.n_ff_exp as u64).saturating_mul(ne);
let md=Mat{ty:f.rd,rows: if f.badshape {ne-1}else{ne},cols:c.n_ff_exp,ptr:0,off,bytes};
let shared_storage=f.has_shared.then_some(Shared{down:Mat{ty:f.sd,rows:ne,cols:if f.badshared{c.n_ff_shexp-1}else{c.n_ff_shexp},ptr:f.sp,off:0,bytes:0},gate_inp:f.gate.then_some(1)});
let shared=&shared_storage;
let mut dq=if resume&&!md.ty.float_x() {p("ffq")}else{0u64};
let step=202u64<<32; let mb=if f.miss{201u64<<32}else{0}; let x=131u64<<32; let base=f.base;
let stride=match f.stride{Some(x)=>x,None=>off.saturating_add(bytes).saturating_add(15) & !15usize}; let slots=118u64<<32;
let w=W{layout:Layout{y:f.yoff}};let hs=if self.host_exp.is_some() && f.miss && !resume && rot.is_none() {Some((221u64<<32,5,HL{down:619u64<<32,stride_d:stride}))}else{None};
""" + native_sw + r"""
let sq=if let Some(s)=shared.as_ref().filter(|_| !resume&&!sh_gemm) {
    sw(s.down.ty,"shg","shu",c.n_ff_shexp,nt,"shq")?
} else {0};
g.call("P",vec![step,slots,mb])?;
let swd=||->R<u64>{
    if rot.is_some(){g.call("A",vec![p("ge"),kt as _,c.n_ff_exp as _,0])?;Ok(0)}
    else {sw(md.ty,"ge","ue",c.n_ff_exp,kt,"ffq")}
};
"""
knob=between(new,'static CUDA_MOE_DOWN_OVERLAP:',"\n\n")
width_check=between(new,"fn cuda_moe_down_width(","\n}\n")+"\n}"
elig=between(new,"                    let overlap_shared = if","\n                    if !resume {")
assert new.count("overlap_shared")==3
def variant(name,s,gate):
    return "fn "+name+"(&self,g:&Gpu,f:F)->R<()>{\n"+setup+gate+"\nif !resume {\n"+fragment(s)+"\n Ok(())\n}\n"
h=(root/"tools/fixtures/cuda_moe_down_order_host.rs").read_text()
for key,value in {
    "/* KNOB */":knob+"\n"+width_check,
    "/* REAL TYPES */":kind+"\nimpl GgmlType {\n"+typemethods+"\n}\n",
    "/* TYPE LIST */":enum_list,
    "/* FLOAT NAMES */":", ".join('"'+n+'"' for n in float_kernels),
    "/* CUDA NAMES */":", ".join('"'+n+'"' for n in available),
    "/* CUDA COLS */":gemvcheck,
    "/* CUDA KNAME */":between(cuda,"pub(crate) fn kname(","\n"),
    "/* GPU_STREAM_SELECTOR */":between(cuda,"    fn st(&self)","    pub fn ptr<T>"),
    "/* GPU_BATCH */":between(cuda,"    fn batch(&self,","    fn beside_overlaps(&self)"),
    "/* DEFAULT_DOWN_COMBINE */":between(backend,"    fn moe_down_combine(&self,","\n}\n\n/// Typed copies."),
    "/* REAL_VARIANTS */":variant("base",old,"")+variant("changed",new,elig+"\ng.selected.set(overlap_shared.is_some());")+"\n#[allow(unused_mut)]\nfn probe(&self,g:&Gpu,f:F)->R<bool>{\n"+setup+elig+"\nOk(overlap_shared.is_some())\n}\n"
}.items():
    assert h.count(key)==1
    h=h.replace(key,value)
args=argparse.ArgumentParser(description=__doc__)
args.add_argument("--rustc",default="rustc")
args.add_argument("--cudarc-core",type=Path,help="optional offline locked cudarc 0.19.10 source dependency check")
a=args.parse_args()
if a.cudarc_core:
    driver=a.cudarc_core.read_bytes()
    assert hashlib.sha256(driver).hexdigest()=="f04355eb2d7884c54ff99bf560920af610a4fd27b87c437d0032541aa215106b", "unreviewed driver source"
    c=driver.decode()
    assert c.count("self.wait(&other.record_event(None)?)")==1
    assert "let event = self.ctx.new_event(flags)?;\n        event.record(self)?;" in c
    assert "result::stream::wait_event(" in c and "result::event::destroy(self.cu_event)" in c
    print("Pinned lockfile driver family; supplied local cudarc join creates/records event then issues wait.",flush=True)
with tempfile.TemporaryDirectory(prefix="fastly-moe-down-order-") as work:
    w=Path(work);src=w/"moe_host.rs";binary=w/"host-check";src.write_text(h)
    subprocess.run([a.rustc,"--edition=2024",str(src),"-o",str(binary)],check=True)
    for spelling in (None,"","0","true","2","1"):
        e=os.environ.copy();e.pop("STRATA_CUDA_MOE_DOWN_OVERLAP",None)
        if spelling is not None:e["STRATA_CUDA_MOE_DOWN_OVERLAP"]=spelling
        subprocess.run([str(binary),"on" if spelling=="1" else "off"],env=e,check=True)
