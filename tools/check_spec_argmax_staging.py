#!/usr/bin/env python3
"""Build a tiny, offline Rust A/B fixture from pinned argmax producers/consumers; neither run is a GPU engine."""
import argparse,hashlib,subprocess,tempfile
from pathlib import Path
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--rustc',default='rustc');args=p.parse_args()
root=Path(__file__).resolve().parents[1]
ref='aaa67e59aa4df87792b5448706e6a38388b7c9de'
def prior(n):return subprocess.check_output(['git','-C',root,'show',ref+':'+n]).decode()
def chunk(s,a,b):
    if s.count(a)!=1:raise ValueError((a[:80],s.count(a)))
    i=s.index(a); return s[i:s.index(b,i+len(a))]
base={n:prior(n) for n in ('src/gpu_model.rs','src/backend.rs','src/cuda/mod.rs','src/cpu_worker.rs')}
assert hashlib.sha256(base['src/gpu_model.rs'].encode()).hexdigest()=='86ad92a35eb1f588c943ca1e49640b3a1a870fa023d1b8bf9f3f45a7b84707be'
assert hashlib.sha256(base['src/backend.rs'].encode()).hexdigest()=='f25b4fd15dc3b6a7f22cd6f78e9be44c11313414e009d2b8830d4a0c40c7c7f6'
assert 'fn verify_rows(&self) -> usize { 4 }' in base['src/backend.rs'] and 'fn verify_rows(' not in base['src/cuda/mod.rs']
assert 'pub const TMAX: usize = 17;' in base['src/cpu_worker.rs']
def blocks(src):
    g=src['src/gpu_model.rs'];be=src['src/backend.rs']
    v=chunk(g,'    fn verify_greedy(','    /// Enqueue the forward')
    w=chunk(v,'        let t = self.tail();','        let t3 = ')
    m=chunk(g,'    fn mtp_run_inner(','    /// After a forward and its wait')
    mark='        let is_eagle = self.mtp.as_ref().is_some_and(|h| h.eagle.is_some());\n'
    s=m.split(mark)[1].split('        let h = self.mtp.as_mut().unwrap();')[0]
    get=chunk(be,'    pub(crate) fn get_into<T: Plain>' if 'pub(crate) fn get_into<T: Plain>' in be else '    pub fn get<T: Plain>','\n}\n\n#[cfg(test)]')
    return w,s,get
post={n:(root/n).read_text() for n in ('src/gpu_model.rs','src/backend.rs')}
orig=blocks(base);new=blocks(post)
def mask(s,frags):
    for i,frag in enumerate(frags):s=s.replace(frag,'/* region '+str(i)+' */')
    return s
assert mask(base['src/gpu_model.rs'],orig[:2])==mask(post['src/gpu_model.rs'],new[:2]),'unexpected changes outside these two consumers'
template=(root/'tools/fixtures/spec_argmax_staging_host.rs').read_text()
with tempfile.TemporaryDirectory(prefix='spec-staging-') as d:
    d=Path(d)
    for opt in ('0','3'):
        out=[]
        for i,variant in enumerate((orig,new)):
            s=template
            for key,body in zip(('/* VERIFY */','/* MTP */','/* GET */'),variant):
                assert s.count(key)==1;s=s.replace(key,body)
            s=s.replace('/* GET_INTO_CASE */','' if i==0 else 'let mut dst=vec![<$ty>::default();n];g.get_into(&buf,at,&mut dst).unwrap();assert_eq!(dst.into_iter().flat_map(|x|x.to_ne_bytes()).collect::<Vec<_>>(),got);')
            f=d/'audit.rs';exe=d/'fixture';f.write_text(s)
            subprocess.run([args.rustc,'--edition=2024','-C','opt-level='+opt,f,'-o',exe],check=True)
            data=subprocess.check_output([exe],text=True).split()
            # Digest covers source-scoped transferred bytes/ranges, request order, errors and selected results.
            assert len(data)==8,data
            out.append((data[0],*[int(n) for n in data[1:]]))
        a,b=out
        assert a[:2]==b[:2] and a[1]>=900, 'A/B function or trace mismatch'
        assert a[2]>0 and b[2]==0 and a[3]>0 and b[3]==0, 'expected inline decode/head readback allocation not established'
        assert a[4]>0 and b[4]>0 and a[5]>0 and a[6]==b[6] and a[7]==b[7]
        print(f'opt={opt}: {b[1]} equal synthetic outcomes/digest; successful <=17-row heap calls {a[2]} -> {b[2]}; scalar draft-head {a[3]} -> {b[3]}; oversized path allocates in both; {b[6]} copy calls, {b[7]} bytes in both.')
