"""Non-native ABBA diagnostic for the PR1 host-pack CLI schema. Can launch only its built-in fixture."""
from __future__ import annotations
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import stat
import subprocess
import sys
import time

# A read-only system mount and a pinned executable are prerequisites; never discover or fall back.
EXE = Path("/usr/bin/python3.13")
MOUNT = Path("/usr")
EXE_SHA = "889c603f0d17cb54060951bcf4c4f9b8c9ebd9e52b392c70209bbb9755d797d9"
ENV = (("LANG","C"), ("LC_ALL","C"), ("TZ","UTC"))
ABBA = ("stock","packed","packed","stock")
OPTIONS = ("bench","--model","fixture.gguf","--prompt-file","fixture-prompt.txt","--gpu","--backend","cuda",
           "--device","0","--pp","17","--ctx","32","--chunk","5","--short","1","--tg","1","--mtp","0","--kv","f16","--reps","1")
# Deliberately nonsecret synthetic bytes. The fixture transports these exact bytes through stdin, not mutable paths.
PROMPT = b"map fern silver elm linden"
WEIGHTS = bytes((n * 17 + 3) % 256 for n in range(32))
MODEL = "fixture.gguf"
ARGV_END = ("--json-out","arm.json")
MARK = "fastly.synthetic.hostpack.fixture.v1"
CAP = 65536

def must(ok: bool, why: str) -> None:
    if not ok:
        raise ValueError(why)
def digest(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()
def canonical(x) -> bytes:
    return json.dumps(x,ensure_ascii=True,sort_keys=True,separators=(",",":"),allow_nan=False).encode("ascii")
def unique(pairs):
    out={}
    for k,v in pairs:
        must(k not in out,"duplicate JSON key"); out[k]=v
    return out
def invalid_num(s):
    raise ValueError("nonfinite JSON value: "+s)
def uint(s):
    v=int(s);must(-(1<<63)<=v<(1<<64),"integer out of bounds");return v
def finite(s):
    v=float(s);must(math.isfinite(v),"nonfinite JSON value");return v
def read_json(raw: bytes):
    must(0<len(raw)<=CAP,"empty or excessive result")
    try:
        return json.loads(raw.decode("utf-8"), object_pairs_hook=unique, parse_constant=invalid_num, parse_int=uint, parse_float=finite)
    except (UnicodeError, RecursionError) as err:
        raise ValueError("invalid or nested JSON") from err

def exact_int(x,n):
    return type(x) is int and x==n
def fields(record, arm: str, pid: int) -> None:
    """Validate actual PR V2 output keys, not fixture-only metadata. This alone is NOT native evidence."""
    must(arm in ("stock","packed") and type(pid) is int and pid>0,"invalid expected arm or pid")
    must(type(record) is dict and record.get("schema")=="strata.bench.v1","wrong engine schema")
    unix=record.get("unix_time")
    must(type(unix) is int and 0<unix<(1<<63),"invalid timestamp")
    must(record.get("backend")=="cuda" and record.get("backend_arg")=="cuda","wrong backend selection")
    dev=record.get("device");must(type(dev) is list and len(dev)==1 and exact_int(dev[0],0),"wrong device")
    model=record.get("model");must(type(model) is dict and model.get("name")==MODEL and model.get("path")==MODEL,"wrong model")
    must(record.get("kv")=="f16","wrong KV setting")
    for k,n in (("ctx",32),("chunk",5),("tg",1),("reps",1),("mtp",0)):
        must(exact_int(record.get(k),n),"wrong "+k)
    drafts=record.get("drafts")
    must(type(drafts) is dict and exact_int(drafts.get("made"),0) and exact_int(drafts.get("accepted"),0),"unexpected drafts")
    rows=record.get("results");must(type(rows) is list and len(rows)==1 and type(rows[0]) is dict and exact_int(rows[0].get("pp"),17),"wrong prompt shape")
    for key in ("prefill_tok_s","decode_tok_s"):
        v=rows[0].get(key);must(type(v) is dict,"missing rate")
        values=[v.get(k) for k in ("min","mean","max")]
        must(all(type(x) in (float,int) and math.isfinite(x) and x>0 for x in values),"invalid rate")
        must(values[0]==values[1]==values[2],"single-sample rate fields disagree")
    probe=record.get("host_pack_arm")
    must(type(probe) is dict and probe.get("schema")=="strata.bench.host-pack.v1" and probe.get("arm")==arm,"wrong host arm")
    c=(17+5-1)//5
    for k,n in (("process_id",pid),("text_rows",17),("stock_chunks",c if arm=="stock" else 0),("packed_chunks",c if arm=="packed" else 0)):
        must(exact_int(probe.get(k),n),"wrong "+k)
    # Numerical fields were validated structurally, never interpreted as measured performance.

# Controller and child are separate processes. The child computes its own observations from the bytes and
# arguments it actually received, creates arm.json itself, and cannot choose a path or new program.
CHILD = r'''import hashlib, json, os, struct, sys, time
def sha(x): return hashlib.sha256(x).hexdigest()
a=sys.argv[1:]
if not (a[:1]==["bench"] and len(a[1:])%2==1 and "--gpu" in a): sys.exit(71)
p=a[1:].copy();p.remove("--gpu")
d=dict(zip(p[::2],p[1::2]))
if d.get("--json-out")!="arm.json" or d.get("--model")!="fixture.gguf" or d.get("--prompt-file")!="fixture-prompt.txt":sys.exit(72)
arm=d["--host-pack-arm"]
if arm not in ("stock","packed"):sys.exit(73)
raw=sys.stdin.buffer.read(4097)
if len(raw)>4096:sys.exit(74)
inp=json.loads(raw);w=bytes.fromhex(inp["weights"]);prompt=bytes.fromhex(inp["prompt"])
if len(w)!=32 or not prompt:sys.exit(75)
n,cs=int(d["--pp"]),int(d["--chunk"])
if not (0<int(d["--short"])<=n<int(d["--ctx"]) and cs>0):sys.exit(76)
base=[sum(word)%len(w) for word in prompt.split()]
ids=(base*((n+len(base)-1)//len(base)))[:n]
out=bytearray(); stock=packed=rows=0
for j in range(0,n,cs):
    sub=ids[j:j+cs]
    if arm=="stock":
        rs=[bytes([w[i]])*4 for i in sub];out.extend(b"".join(rs));stock+=1
    else:
        chunk=bytearray(len(sub)*4)
        for k,i in enumerate(sub): chunk[4*k:4*k+4]=bytes([w[i]])*4
        out.extend(chunk);packed+=1
    rows+=len(sub)
v={"schema":"strata.bench.v1","unix_time":int(time.time()),"backend":"cuda","backend_arg":d["--backend"],"device":[int(d["--device"])],
   "model":{"name":d["--model"],"path":d["--model"]},"ctx":int(d["--ctx"]),"chunk":cs,"kv":d["--kv"],
   "mtp":int(d["--mtp"]),"tg":int(d["--tg"]),"reps":int(d["--reps"]),"drafts":{"made":0,"accepted":0},
   "results":[{"pp":n,"prefill_tok_s":{"mean":1.0,"min":1.0,"max":1.0},"decode_tok_s":{"mean":1.0,"min":1.0,"max":1.0}}],
   "host_pack_arm":{"schema":"strata.bench.host-pack.v1","arm":arm,"process_id":os.getpid(),"text_rows":rows,"stock_chunks":stock,"packed_chunks":packed},
   "synthetic_fixture":{"marker":"fastly.synthetic.hostpack.fixture.v1","input_sha256":sha(raw),"weights_sha256":sha(w),"prompt_sha256":sha(prompt),
   "tokens_sha256":sha(struct.pack("<"+"I"*n,*ids)),"staged_sha256":sha(out),"exe":sys.executable,
   "runtime":sys.version,"flags":[sys.flags.isolated,sys.flags.no_site,sys.dont_write_bytecode],
   "env_sha256":sha(json.dumps([(k,os.environ.get(k)) for k in ("LANG","LC_ALL","TZ")],separators=(",",":")).encode("ascii")),
   "argv_sha256":sha(json.dumps(a,ensure_ascii=True,sort_keys=True,separators=(",",":")).encode("ascii")),
   "test_values_not_measurements":True}}
envelope={"schema":"fastly.synthetic.hostpack.fixture.v1","native_or_performance":False,"engine_record":v}
with open("arm.json","x",encoding="ascii") as f:json.dump(envelope,f,allow_nan=False,separators=(",",":"));f.write("\n")
'''
# The measured fixture is the fixed command above, not an arbitrary script from a plan file.
CHILD_SHA = "39b5ffbee794096c38440a6991989846a6ecd6f18095631f904ca6b33713f5d6"

def static_argv(arm):
    must(arm in ("stock","packed"),"unknown arm")
    return (*OPTIONS,"--host-pack-arm",arm,*ARGV_END)
def checked_argv(args,arm):
    must(type(args) is tuple and args==static_argv(arm),"argv is not the fixed fixture command")
    return args[:-3]+("stock",)+args[-2:]
def executable():
    must(MOUNT==Path("/usr") and EXE==Path("/usr/bin/python3.13"),"fixed interpreter path required")
    must(sys.platform=="linux" and os.geteuid()!=0,"qualified fixture requires a non-root Linux process")
    must(os.path.ismount(MOUNT) and not MOUNT.is_symlink(),"read-only /usr mount unavailable")
    for p in (MOUNT,MOUNT/"bin",EXE):
        must(not p.is_symlink() and (os.statvfs(p).f_flag & os.ST_RDONLY)!=0,"fixture executable namespace must be read only")
    st=EXE.stat()
    must(stat.S_ISREG(st.st_mode) and 0<st.st_size<=16*1024*1024,"wrong interpreter file")
    must(digest(EXE.read_bytes())==EXE_SHA,"interpreter hash mismatch")
    return (st.st_dev,st.st_ino,st.st_size,st.st_mtime_ns)
def oracle():
    ws=PROMPT.split()
    ids=[sum(ws[i%len(ws)])%32 for i in range(17)]
    token_bytes=b"".join(i.to_bytes(4,"little") for i in ids)
    out=b"".join(WEIGHTS[i:i+1] * 4 for i in ids)
    return digest(token_bytes),digest(out)
def private_raw(p):
    fd=os.open(p,os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK)
    with os.fdopen(fd,"rb") as f:
        st=os.fstat(f.fileno())
        must(stat.S_ISREG(st.st_mode) and st.st_nlink==1 and 0<st.st_size<=CAP,"invalid result file")
        raw=f.read(CAP+1)
        after=os.fstat(f.fileno())
        must(len(raw)==st.st_size==after.st_size and st.st_mtime_ns==after.st_mtime_ns,"result changed")
        return raw

def observe(envelope,arm,pid,args,input_sha,tokens,staged,env_sha,start,end):
    checked_argv(args,arm)
    must(type(envelope) is dict and envelope.get("schema")==MARK and envelope.get("native_or_performance") is False,"not a fixture envelope")
    record=envelope.get("engine_record");fields(record,arm,pid)
    must(start<=record["unix_time"]<=end,"child timestamp outside invocation")
    f=record.get("synthetic_fixture")
    must(type(f) is dict and f.get("marker")==MARK and f.get("test_values_not_measurements") is True,"not an explicitly synthetic record")
    for key,value in (("input_sha256",input_sha),("weights_sha256",digest(WEIGHTS)),("prompt_sha256",digest(PROMPT)),
                      ("tokens_sha256",tokens),("staged_sha256",staged),("env_sha256",env_sha),("exe",str(EXE)),("argv_sha256",digest(canonical(args)))):
        must(f.get(key)==value,"child observation mismatch: "+key)
    flags=f.get("flags")
    must(type(flags)is list and len(flags)==3 and type(flags[0])is int and flags[0]==1 and type(flags[1])is int and flags[1]==1 and flags[2] is True,"unexpected runtime flags")
    r=f.get("runtime");must(type(r)is str and 0<len(r)<=256,"missing runtime")
    return record,r

def check_block(samples):
    must(type(samples) is list and len(samples)==4,"ABBA needs four samples")
    seen=set();runtime=None
    for i,arm in enumerate(("stock","packed","packed","stock")):
        s=samples[i]
        must(type(s)is dict and exact_int(s.get("index"),i) and s.get("arm")==arm,"wrong ABBA order")
        pid=s.get("pid");must(type(pid)is int and pid>0 and pid not in seen,"missing or repeated process");seen.add(pid)
        must(exact_int(s.get("rows"),17) and exact_int(s.get("stock_chunks"),4 if arm=="stock" else 0)
             and exact_int(s.get("packed_chunks"),4 if arm=="packed" else 0),"ABBA observation disagrees")
        must(s.get("argv_sha256")==digest(canonical(static_argv(arm))),"ABBA args disagree")
        rt=s.get("runtime")
        must(type(rt)is str and 0<len(rt)<=256 and (runtime is None or runtime==rt),"ABBA runtime changed");runtime=rt
        must(s.get("env_sha256")==digest(canonical(ENV)),"ABBA environment changed")
        h=s.get("raw_sha256");must(type(h)is str and len(h)==64 and all(c in "0123456789abcdef" for c in h),"bad record digest")
    must(len({s["raw_sha256"] for s in samples})==4,"reused record")

def run_fixture(root: Path):
    # No read of a model, user's environment, registry or process listings. No shell, network or real engine.
    exe_identity=executable()
    frozen_child=CHILD;frozen_env=tuple(ENV);env_sha=digest(canonical(frozen_env))
    child_hash=digest(frozen_child.encode("ascii"));must(child_hash==CHILD_SHA,"fixed child bytes changed")
    raw=canonical({"prompt":PROMPT.hex(),"weights":WEIGHTS.hex()}); input_sha=digest(raw); tokens,staged=oracle()
    normalized=static_argv("stock");samples=[];seen=set();runtime=None
    root.mkdir(mode=0o700,parents=False,exist_ok=False)
    for i,arm in enumerate(ABBA):
        args=static_argv(arm)
        must(checked_argv(args,arm)==normalized,"non-arm argv differs")
        d=root/f"{i:02d}-{arm}";d.mkdir(mode=0o700);path=d/"arm.json"
        must(executable()==exe_identity,"executable identity drift")
        command=(str(EXE),"-I","-S","-B","-c",frozen_child,*args)
        before=int(time.time())
        with subprocess.Popen(command,cwd=d,env=dict(frozen_env),stdin=subprocess.PIPE,stdout=subprocess.DEVNULL,
                              stderr=subprocess.DEVNULL,shell=False,close_fds=True) as p:
            try: p.communicate(input=raw,timeout=10)
            except subprocess.TimeoutExpired:
                p.kill();p.wait();raise ValueError("fixture child timed out")
            must(p.returncode==0,"fixture process failed");pid=p.pid
        must(pid not in seen and pid!=os.getpid(),"same PID would make process attribution ambiguous");seen.add(pid)
        result_bytes=private_raw(path)
        record,r=observe(read_json(result_bytes),arm,pid,args,input_sha,tokens,staged,env_sha,before,int(time.time()))
        if runtime is None: runtime=r
        must(runtime==r and executable()==exe_identity,"runtime differs across arms")
        f=record["synthetic_fixture"]
        samples.append({"index":i,"arm":arm,"pid":pid,"raw_sha256":digest(result_bytes),"argv_sha256":f["argv_sha256"],"runtime":r,"env_sha256":f["env_sha256"],
                        "rows":record["host_pack_arm"]["text_rows"],"stock_chunks":record["host_pack_arm"]["stock_chunks"],
                        "packed_chunks":record["host_pack_arm"]["packed_chunks"]})
    check_block(samples)
    summary={"kind":MARK,"status":"PASS_FIXTURE_ONLY","native_or_performance":False,"sequence":list(ABBA),"exe_sha256":EXE_SHA,
             "child_sha256":child_hash,"runtime":runtime,"env_sha256":env_sha,
             "argv_masked_sha256":digest(canonical(normalized)),"input_sha256":input_sha,"weights_sha256":digest(WEIGHTS),
             "prompt_sha256":digest(PROMPT),"tokens_sha256":tokens,"staged_sha256":staged,"samples":samples}
    tmp=root/"summary.pending"
    with tmp.open("xb") as f: f.write(canonical(summary)+b"\n")
    # Publish only a complete file; never overwrite another summary.
    os.link(tmp,root/"summary.json");tmp.unlink()
    return summary

if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument("--fixture-run",type=Path,required=True,metavar="NEW_DIRECTORY")
    a=ap.parse_args();res=run_fixture(a.fixture_run);print(res["status"],"4 fresh subprocesses; no native/GPU performance result.")
