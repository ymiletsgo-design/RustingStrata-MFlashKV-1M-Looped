// Synthetic host runtime only. Real base/candidate schedule fragments and CUDA st/batch methods
// are injected by check_cuda_moe_down_host.py. Does not link, load or emulate a GPU.
#![allow(dead_code, unused_assignments, unused_variables, non_snake_case)]
use std::sync::{Arc, Mutex, atomic::{AtomicUsize, Ordering::Relaxed}};
mod anyhow { pub type Result<T> = std::result::Result<T, &'static str>; }
type R<T> = anyhow::Result<T>;
/* REAL TYPES */
/* CUDA KNAME */
const TYPELIST:&[GgmlType]=&[/* TYPE LIST */]; const CUDA_NAMES:&[&str]=&[/* CUDA NAMES */]; const FLOAT_NAMES:&[&str]=&[/* FLOAT NAMES */];
macro_rules! bail { ($($arg:tt)*) => { return Err("unsupported GEMV width") } }
fn has_kernel(ty:GgmlType)->bool{CUDA_NAMES.iter().any(|k|*k==ty.name().to_ascii_lowercase())}
const HOST_BLOCKS:usize=8;
const BESIDE:usize=usize::MAX-1;
/* KNOB */
#[derive(Clone,Debug,PartialEq,Eq)]
enum Op { Wait(usize,usize), Call(usize,&'static str,Vec<u64>) }
struct CudaStream { lane:usize, ops:Arc<Mutex<Vec<Op>>> }
impl CudaStream {
    fn join(&self, other:&CudaStream)->R<()> {
        self.ops.lock().unwrap().push(Op::Wait(self.lane,other.lane)); Ok(())
    }
}
struct Gpu { stream:Arc<CudaStream>,side:Arc<CudaStream>,nb:AtomicUsize,selected:std::cell::Cell<bool>,name:&'static str,fail:&'static str }
impl Gpu {
    fn new(name:&'static str,fail:&'static str)->Self {
        let ops=Arc::new(Mutex::new(Vec::new()));let stream=Arc::new(CudaStream{lane:0,ops:ops.clone()});
        let side=Arc::new(CudaStream{lane:1,ops}); Self{stream,side,nb:AtomicUsize::new(usize::MAX),selected:std::cell::Cell::new(false),name,fail}
    }
    fn name(&self)->&'static str {self.name}
    fn copy_trace(&self)->Vec<Op>{self.stream.ops.lock().unwrap().clone()}
    fn call(&self,name:&'static str,args:Vec<u64>)->R<()> {
        let st=self.st();
        if self.fail==name {return Err("injected fake launch failure");}
        st.ops.lock().unwrap().push(Op::Call(st.lane,name,args));Ok(())
    }
    /* GPU_STREAM_SELECTOR */
    /* GPU_BATCH */
    /* CUDA COLS */
    fn swiglu(&self,g:u64,u:u64,n:usize)->R<()>{
        if g==p("ge"){self.call("A",vec![g,u,n as _,0])?;} else {assert_eq!((g,u),(p("shg"),p("shu")));}
        Ok(())
    }
    fn swiglu_q(&self,g:u64,u:u64,n:usize,rows:usize,q:u64)->R<u64>{
        if g==p("ge"){self.call("A",vec![g,u,n as _,rows as _,q])?;} else {assert_eq!((g,u,q),(p("shg"),p("shu"),p("shq")));}
        Ok(q)
    }
    /* DEFAULT_DOWN_COMBINE */
    fn gemm_dense(&self,w:&Mat,t:usize,x:u64,n:usize,y:u64,ne:usize,m:usize)->R<()>{
        self.call("D",vec![w.ptr,t as _,x,n as _,y,ne as _,m as _])
    }
    fn gemvq(&self,w:&Mat,x:u64,xs:usize,xq:u64,y:u64,ys:usize,t:usize)->R<()>{
        Self::gemv_cols("gemv",w.ty,w.cols)?;
        if !has_kernel(w.ty){return Err("no generated GEMV kernel");}
        self.call("S",vec![w.ptr,x,xs as _,xq,y,ys as _,t as _, w.ty as _,w.rows as _,w.cols as _])
    }
    fn moe_gemv(&self,ty:GgmlType,rr:usize,cc:usize,w:u64,stride:usize,ids:u64,k:usize,x:u64,xs:usize,xg:usize,
                y:u64,pair:Option<(i64,i64)>,xq:u64)->R<()>{
        assert_eq!(pair,None);
        Self::gemv_cols("moe_gemv",ty,cc)?;
        if !has_kernel(ty){return Err("no generated routed GEMV kernel");}
        self.call("R",vec![ty as _,rr as _,cc as _,w,stride as _,ids,k as _,x,xs as _,xg as _,y,xq])
    }
    fn moe_gemv_blocks(&self,ty:GgmlType,rr:usize,cc:usize,w:u64,stride:usize,ids:u64,k:usize,x:u64,xs:usize,
                xg:usize,y:u64,pair:Option<(i64,i64)>,xq:u64,blocks:usize)->R<()>{
        assert_eq!(pair,None);
        self.call("H",vec![ty as _,rr as _,cc as _,w,stride as _,ids,k as _,x,xs as _,xg as _,y,xq,blocks as _])
    }
    fn moe_combine(&self,x:u64,ye:u64,ww:u64,k:usize,sh:u64,sg:u64,mb:u64,y_off:usize,step:u64,
                   slots:u64,n:usize,t:usize)->R<()> {
        self.call("C",vec![x,ye,ww,k as _,sh,sg,mb,y_off as _,step,slots,n as _,t as _])
    }
}
#[derive(Clone,Copy)] struct Mat{ty:GgmlType,rows:usize,cols:usize,ptr:u64,off:usize,bytes:usize}
struct Shared{down:Mat,gate_inp:Option<u8>}
struct Layer{hc:Option<u8>,mhc:Option<u8>}
struct Config{n_expert:usize,n_layer:usize,n_ff_exp:usize,n_ff_shexp:usize}
struct Weights{loras:Vec<u8>}
struct Model{m:Weights,host_exp:Option<u8>}
struct Layout{y:usize}
struct W{layout:Layout}
#[derive(Clone,Copy)]struct HL{down:u64,stride_d:usize}
fn p(n:&str)->u64{(match n {"shg"=>101,"shy"=>102,"ge"=>103,"ye"=>104,"wh"=>105,"sg"=>106,"mo"=>107,"ffq"=>108,"shq"=>109,"ue"=>110,"shu"=>111,_=>panic!("unexpected scratch")}) << 32}
#[derive(Clone,Copy)]struct F{nt:usize,resume:bool,gemm:bool,rot:bool,hc:bool,mhc:bool,lora:bool,host:bool,has_shared:bool,rd:GgmlType,sd:GgmlType,rc:usize,sc:usize,ne:usize,experts:usize,yoff:usize,stride:Option<usize>,base:u64,sp:u64,miss:bool,gate:bool,badshape:bool,badshared:bool,k:usize,draft_head:bool,recurrent:bool,api:&'static str}
fn fit()->F{F{nt:1,resume:false,gemm:false,rot:false,hc:false,mhc:false,lora:false,host:false,has_shared:true,rd:GgmlType::IQ4XS,sd:GgmlType::Q4K,rc:512,sc:768,ne:2048,experts:128,yoff:4096,stride:None,base:511u64<<32,sp:303u64<<32,miss:true,gate:true,badshape:false,badshared:false,k:3,draft_head:false,recurrent:false,api:"cuda"}}
impl Model {
    /* REAL_VARIANTS */
}
fn trace(f:F,patch:bool,fail:&'static str)->(Vec<Op>,bool,bool) {
    let m=Model{m:Weights{loras:if f.lora{vec![1]}else{vec![]}},host_exp:f.host.then_some(1)};
    let g=Gpu::new(f.api,fail);
    let r=if patch{m.changed(&g,f)}else{m.base(&g,f)};
    assert_eq!(g.nb.load(Relaxed),usize::MAX,"selector was not released");
    (g.copy_trace(),r.is_ok(),g.selected.get())
}
fn sorted_args(ops:&[Op])->Vec<(&'static str,Vec<u64>)>{
    let mut xs=ops.iter().filter_map(|x|match x{Op::Call(_,n,a)=>Some((*n,a.clone())),_=>None}).collect::<Vec<_>>();
    xs.sort();xs
}
fn waits(ops:&[Op])->usize{ops.iter().filter(|x|matches!(x,Op::Wait(..))).count()}
// A two-lane happens-before oracle; its edges come only from lane FIFO or an actual recorded wait.
fn causal_trace(events:&[Op],overlap:bool)->bool {
    // At most eight calls/wave. Distinct bits per replay detect accidentally reading a previous layer's scratch.
    let mut lane=[0u64;2];
    let mut prior_end=0;
    for wave in 0..3 {
        let shift=wave*8; let bit=|i:u32|1u64<<(shift+i);
        for e in events {
            match e {
                Op::Wait(dst,src)=>lane[*dst]|=lane[*src],
                Op::Call(l,n,_)=>{
                    let before=lane[*l]; let has=|b|before & b == b;
                    let flag=match *n {
                        "P"=>{if *l!=0 || !has(prior_end){return false;} bit(0)}
                        "A"=>{if !has(bit(0)){return false;}bit(1)}
                        "S"=>{if !has(bit(0)) || !overlap && has(bit(1)) || overlap && (!has(bit(1)) || has(bit(2))){return false;}bit(3)}
                        "R"=>{if !has(bit(0)|bit(1)) || !overlap&&!has(bit(3)) || overlap&&has(bit(3)){return false;}bit(2)}
                        "C"=>{if *l!=0 || !has(bit(2)|bit(3)){return false;}bit(4)}
                        _=>return false,
                    };
                    lane[*l]|=flag;
                }
            }
        }
        prior_end=bit(4);
    }
    true
}
fn main(){
    let arg=std::env::args().nth(1).unwrap();let requested=arg=="on";assert_eq!(*CUDA_MOE_DOWN_OVERLAP,requested);
    // Actual pinned type catalog agrees with generated FP and int GEMV entry points; the
    // real gemv_cols is the oracle for both legal superblocks and partial last rows.
    for &ty in TYPELIST{
        assert_eq!(ty.gpu("cuda"),has_kernel(ty),"unexpected kernel family {ty:?}");
        if has_kernel(ty){assert_eq!(ty.float_x(),FLOAT_NAMES.contains(&ty.name().to_ascii_lowercase().as_str()));}
        for width in [0,8,12,31,32,63,64,96,128,255,256,320,512,768] {
            let native=Gpu::gemv_cols("gemv",ty,width);
            let want=width!=0 && has_kernel(ty) && native.is_ok();
            assert_eq!(cuda_moe_down_width(ty,width),want,"{ty:?}, {width}");
            if let Ok((c,name))=native{assert_eq!(c as usize,width);assert_eq!(name.ends_with("_p"),width%256!=0);}
        }
    }
    let mut valid=0;let mut coverage=0;
    for &rd in TYPELIST.iter().filter(|&&t|has_kernel(t)) {for &sd in TYPELIST.iter().filter(|&&t|has_kernel(t)) {
       for partial in [false,true]{
        let rc=if partial{rd.block_elems().max(32)}else{512};let sc=if partial{sd.block_elems().max(32)}else{768};
        // Alternate mailbox and shared gate; verify all four independently on the focus mix.
        let f=F{rd,sd,rc,sc,miss:valid%2==0,gate:(valid/2)%2==0,..fit()};
        valid+=1;
        let (old,ok,base_selected)=trace(f,false,"");let (new,ok2,selected)=trace(f,true,"");
        assert!(ok&&ok2&&!base_selected);assert_eq!(selected,requested);assert_eq!(sorted_args(&old),sorted_args(&new));
        assert_eq!(waits(&old),2);assert_eq!(waits(&new),2);
        assert!(causal_trace(&old,false));assert!(causal_trace(&new,requested));
        if !requested{assert_eq!(old,new);}
        let sr=sorted_args(&new);
        let c=&sr.iter().find(|(n,_)|*n=="C").unwrap().1;
        assert_eq!(c[6],if f.miss{201u64<<32}else{0});assert_eq!(c[5],if f.gate{p("sg")}else{0});
        let r=&sr.iter().find(|(n,_)|*n=="R").unwrap().1;let sh=&sr.iter().find(|(n,_)|*n=="S").unwrap().1;
        assert_eq!((r[0],r[1],r[2],r[11]),(rd as u64,f.ne as u64,rc as u64,if rd.float_x(){0}else{p("ffq")}));
        assert_eq!((sh[7],sh[8],sh[9],sh[3]),(sd as u64,f.ne as u64,sc as u64,if sd.float_x(){0}else{p("shq")}));
       }
    }}
    for miss in [false,true]{for gate in [false,true]{
        let f=F{miss,gate,..fit()};let (new,ok,selected)=trace(f,true,"");assert!(ok);assert_eq!(selected,requested);
        let c=sorted_args(&new).into_iter().find(|(n,_)|*n=="C").unwrap().1;
        assert_eq!(c[6],if miss{201u64<<32}else{0});assert_eq!(c[5],if gate{p("sg")}else{0});
        if requested{
            assert!(new.iter().any(|e|matches!(e,Op::Call(0,"R",_))) && new.iter().any(|e|matches!(e,Op::Call(1,"S",_))));
            for i in [new.iter().position(|o|matches!(o,Op::Wait(1,0))).unwrap(),
                      new.iter().position(|o|matches!(o,Op::Wait(0,1))).unwrap()] {
                let mut bad=new.clone();bad.remove(i);assert!(!causal_trace(&bad,true));
            }
        }
        coverage+=1;
    }}
    let mut cases=Vec::new();
    for mode in 0..11 {let mut f=fit();match mode{
        0=>f.nt=2,1=>f.resume=true,2=>f.gemm=true,3=>f.rot=true,4=>f.host=true,5=>f.lora=true,6=>f.hc=true,
        7=>f.mhc=true,8=>f.api="vulkan",9=>f.has_shared=false,10=>f.badshape=true,_=>unreachable!()};
        cases.push(f);
    }
    cases.push(F{badshared:true,..fit()});cases.push(F{k:0,..fit()});cases.push(F{host:true,miss:false,..fit()});
    cases.push(F{draft_head:true,..fit()});cases.push(F{recurrent:true,..fit()});
    cases.extend([
        F{rd:GgmlType::Q2_0,sd:GgmlType::IQ1S,rc:8,sc:12,..fit()}, // the invalid R1 fixture
        F{rd:GgmlType::Q2_0,rc:32,..fit()}, F{sd:GgmlType::IQ1S,sc:128,..fit()},
        F{rd:GgmlType::F32,sd:GgmlType::F32,rc:36,sc:512,..fit()},
        F{rd:GgmlType::F32,sd:GgmlType::F32,rc:256,sc:44,..fit()},
        F{rd:GgmlType::F32,rc:33,..fit()}, F{sd:GgmlType::F32,sc:31,..fit()},
        F{rc:0,..fit()},F{sc:0,..fit()},F{ne:31,..fit()},F{ne:0,..fit()},
        F{ne:i32::MAX as usize+1,..fit()},F{rc:i32::MAX as usize+1,..fit()},F{sc:i32::MAX as usize+1,..fit()},
        F{rc:1usize<<30,k:3,..fit()},F{ne:1usize<<30,k:3,..fit()},
        F{k:33,..fit()},F{experts:513,..fit()},F{k:8,experts:4,..fit()},
        F{yoff:i32::MAX as usize+1,..fit()},F{stride:Some(32),..fit()},
        F{base:0,..fit()},F{sp:0,..fit()},
    ]);
    if usize::BITS>32 {cases.push(F{stride:Some(usize::MAX),..fit()});}
    for &ty in TYPELIST.iter().filter(|&&t|!has_kernel(t)){
        cases.push(F{rd:ty,..fit()});cases.push(F{sd:ty,..fit()});
    }
    // A dense shared GEMM only exists when a shared expert is present. Resume reads preexisting mutable state.
    for f in &cases {let a=trace(*f,false,"");let b=trace(*f,true,"");assert!(!b.2,"unsupported shape took the alternate path");assert_eq!(a,b);}
    // A deliberately overflowing device address cannot run even the original debug fragment.
    // Probe just the actual source guard, not the baseline pointer arithmetic.
    let m=Model{m:Weights{loras:vec![]},host_exp:None};let g=Gpu::new("cuda","");
    assert_eq!(m.probe(&g,fit()).unwrap(),requested);
    assert!(!m.probe(&g,F{base:u64::MAX,..fit()}).unwrap());
    if requested{
        for stage in ["A","S","R"]{
            let (o,ok,sel)=trace(fit(),true,stage);assert!(sel);assert!(!ok && !o.iter().any(|e|matches!(e,Op::Call(_,"C",_))));
            if stage!="A"{assert!(matches!(o.last(),Some(Op::Wait(0,1))));}
        }
    }
    println!("CPU trace only: {} legal dtype/shape pairs, {} mailbox/gate, {} fallback shapes; knob {}.",valid,coverage,cases.len(),arg);
}
