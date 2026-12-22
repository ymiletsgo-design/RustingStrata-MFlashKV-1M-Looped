#!/usr/bin/env python3
"""CUDA-free check of the ORIGINAL and candidate qsa_select bodies on the pinned base.
A host coroutine models each of the 1024 CUDA threads. The only modeled collective
besides a CTA barrier is the pre-existing exclusive block_scan (unchanged).
Requires git + C++20 with coroutines. No CUDA toolchain, network or model."""
import argparse, os, re, subprocess, tempfile
from pathlib import Path
BASE='aaa67e59aa4df87792b5448706e6a38388b7c9de'
CU='src/cuda/kernels.cu'
FUN='extern "C" __global__ void __launch_bounds__(1024) qsa_select('
ENTRY='STRATA_QSA_FULL_BUCKET_EXIT'
def one(s,a,b):
    if s.count(a)!=1: raise RuntimeError('source shape differs from pinned qsa_select')
    return s.replace(a,b)
def extract(s):
    if s.count(FUN)!=1: raise RuntimeError('kernel missing/ambiguous')
    return (FUN+s.split(FUN,1)[1]).split('\n}\n',1)[0]+'\n}\n'
def host(s,name):
    s=one(s,FUN,'static Lane '+name+'(')
    s=one(s,'        return;','        co_return;')
    return one(s,'if ((u[i] & hi) == thr) atomicAdd','if ((++visits[sh/8], (u[i] & hi) == thr)) atomicAdd')
def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--cxx',default=os.getenv('CXX','c++'))
    parser.add_argument('--selftest-mutants',action='store_true',help='also reject fixed functional regressions in the mask path')
    args=parser.parse_args();root=Path(__file__).resolve().parents[1]
    old=extract(subprocess.check_output(['git','-C',root,'show',BASE+':'+CU],text=True))
    candidate=extract((root/CU).read_text());nvrtc=(root/'src/cuda/nvrtc.rs').read_text();cuda=(root/'src/cuda/mod.rs').read_text()
    if 'for o in extra_opts().split_whitespace()' not in nvrtc or 'std::env::var("STRATA_NVRTC_OPTS").unwrap_or_default()' not in nvrtc or 'nvrtc::extra_opts()).trim_end()' not in cuda:
        raise RuntimeError('pre-existing compiler opt-in/cache route changed')
    with tempfile.TemporaryDirectory() as td:
        w=Path(td);out=w/'case';fixture=(root/'tools/fixtures/qsa_fullbucket_host.cpp').resolve()
        def pre(body, defs):
            return subprocess.check_output([args.cxx,'-E','-P','-x','c++','-',*defs],input=body,text=True).split()
        for defs in (['-DSTRATA_HIP=0'],['-DSTRATA_HIP=0','-D'+ENTRY+'=0'],['-DSTRATA_HIP=1','-D'+ENTRY+'=1'],
                     ['-DSTRATA_HIP=0','-D'+ENTRY+'=2']):
            if pre(old,defs)!=pre(candidate,defs): raise RuntimeError('default or unsupported configuration differs from exact original')
        def check_run(new, expect_fail=False):
            abi='#define STRATA_HIP 0\n'+host(old,'oldkernel')+'\n'+host(candidate,'offkernel')+'\n'
            abi+=f'#define {ENTRY} 1\n'+host(new,'onkernel')+'\n#undef STRATA_HIP\n#define STRATA_HIP 1\n'+host(candidate,'hipkernel')+'\n'
            (w/'qsa_bodies.inc').write_text(abi)
            flags=['-DMASK_ONLY_NEGATIVE=1'] if expect_fail else []
            subprocess.run([args.cxx,'-std=c++20','-O2','-Wall','-Wextra','-Werror','-I',w,*flags,fixture,'-o',out],check=True)
            cp=subprocess.run([out],capture_output=True,timeout=240)
            if expect_fail:
                if cp.returncode!=1 or cp.stderr.strip() not in (b'A/B ordered output mismatch',b'no coverage of each possible exit',b'radix visit bound'):
                    raise RuntimeError('expected functional regression was not detected')
            else:
                cp.check_returncode();print(cp.stdout.decode().strip())
        check_run(candidate)
        if args.selftest_mutants:
            defects=[
                ('partial-prefix-included','kk == hist[bin]', 'kk <= hist[bin]'),
                ('lost-equal-rank','{ kk = -kk; break; }','{ kk = 0; break; }'),
                ('wrong-sign-at-empty','skk = -kk;', 'skk = kk;'),
                ('promoted-prefix-bound','skk = -kk;', 'skk = -kk, sthr |= (1u << sh) - 1u;'),
            ]
            for name,a,b in defects:
                check_run(one(candidate,a,b),True)
                print('rejected mutation:',name)
if __name__=='__main__':main()
