#!/usr/bin/env python3
"""Exercise the norm portion and first ungated result of the real before/after CUDA attn_merge in a host sim.
Git, Python 3, host C++20 with coroutines only. No driver, model, NVRTC, install or network."""
import argparse, os, subprocess, tempfile
from pathlib import Path
CU='src/cuda/kernels.cu'; BASE='aaa67e59aa4df87792b5448706e6a38388b7c9de'
FUN='extern "C" __global__ void attn_merge('; END='        o = o / L;'; ENTRY='STRATA_ATTN_MERGE_ONCE'
def cmd(a,**kw):return subprocess.check_output(a,**kw)
def one(s,a,b):
    if s.count(a)!=1: raise RuntimeError('source shape differs from expected CUDA function')
    return s.replace(a,b)
def kernel(s):
    if s.count(FUN)!=1: raise RuntimeError('ambiguous function')
    return (FUN+s.split(FUN,1)[1]).split('\n}\n',1)[0]+'\n}\n'
def host(s,name):
    s=one(s,FUN,'static Lane '+name+'(')
    s=s[:s.index(END)+len(END)]+'''
        out[h * hd + d] = o; // pre-gate, pre-inverse WHT, pre-output quantization
    }
    observed_l[threadIdx.x] = bits(L);
    if (threadIdx.x == 0) for (int j=0; j<ns; ++j) observed_w[j]=bits(ws[j]);
    (void)xq;
}
'''
    return one(s,'const float* pp = part + (size_t)h * ns * (hd + 2);','Parts pp{part + (size_t)h * ns * (hd + 2),hd};')
def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--cxx',default=os.getenv('CXX','c++'))
    parser.add_argument('--selftest-mutants',action='store_true');args=parser.parse_args()
    root=Path(__file__).resolve().parents[1]
    a=kernel(cmd(['git','-C',root,'show',BASE+':'+CU],text=True));b=kernel((root/CU).read_text())
    suffix='    for (int d = threadIdx.x; d < hd; d += blockDim.x) {'
    if a[a.index(suffix):]!=b[b.index(suffix):]:raise RuntimeError('downstream output/WHT/gate/quantization changed')
    if 'for o in extra_opts().split_whitespace()' not in (root/'src/cuda/nvrtc.rs').read_text() or 'nvrtc::extra_opts()).trim_end()' not in (root/'src/cuda/mod.rs').read_text():raise RuntimeError('compiler options or cache key changed')
    def pre(src,opts):return cmd([args.cxx,'-E','-P','-x','c++','-',*opts],input=src,text=True).split()
    for v in (0,4):
        for defs in (['-DSTRATA_HIP=0'],['-DSTRATA_HIP=0','-D'+ENTRY+'=0'],['-DSTRATA_HIP=0','-D'+ENTRY+'=2'],['-DSTRATA_HIP=1','-D'+ENTRY+'=1']):
            flags=['-DV_MODE='+str(v),*defs]
            if pre(a,flags)!=pre(b,flags):raise RuntimeError('baseline/HIP source has changed')
    with tempfile.TemporaryDirectory() as td:
        w=Path(td);fixture=root/'tools/fixtures/attn_merge_once_host.cpp';binary=w/'host'
        def run(new,fast,negative=False):
            body='#define STRATA_HIP 0\n#define V_MODE 0\n'+host(a,'original')+'\n'+host(b,'disabled')+'\n'
            body+=f'#define {ENTRY} 1\n'+host(new,'enabled')+'\n#undef STRATA_HIP\n#define STRATA_HIP 1\n'+host(b,'hipoff')+'\n'
            (w/'merge_bodies.inc').write_text(body)
            math_flags=['-ffp-contract='+('fast' if fast else 'off')]
            if fast:math_flags+=['-march=native']
            subprocess.run([args.cxx,'-std=c++20','-O2','-Wall','-Wextra','-Werror',*math_flags,'-I',w,fixture,'-o',binary],check=True)
            cp=subprocess.run([binary],capture_output=True,timeout=90)
            if negative:
                if cp.returncode!=1 or cp.stderr.strip() not in (b'normalized outputs, broadcast or weights differ', b'opt-in source counter mismatch', b'baseline source counter mismatch', b'partial value load changed'):
                    raise RuntimeError('functional regression was not detected')
            else:
                cp.check_returncode();print(('contraction permitted: ' if fast else 'contraction off: ')+cp.stdout.decode().strip())
        run(b,False);run(b,True)
        if args.selftest_mutants:
            for name,x,y in [
                ('reorder denominator','den += split_l[s] * ws[s]','den += split_l[ns - 1 - s] * ws[ns - 1 - s]'),
                ('remove denominator fence','head_l = den;\n    }\n    __syncthreads();','head_l = den;\n    }'),
                ('ignore sink in max','if (sink) m = fmaxf(m, sink[h]);','if (false && sink) m = fmaxf(m, sink[h]);'),
                ('read adjacent split','split_l[threadIdx.x] = pp[threadIdx.x * (hd + 2) + hd + 1];','split_l[threadIdx.x] = pp[((threadIdx.x + 1) % ns) * (hd + 2) + hd + 1];'),
            ]:
                run(one(b,x,y),False,True);print('rejected mutation:',name)
if __name__=='__main__':main()
