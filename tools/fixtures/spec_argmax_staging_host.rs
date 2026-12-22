// Offline, in-process only. Compiled twice with the exact source fragments; never loads a model.
#![allow(dead_code,unused_mut,unused_variables,unused_imports)]
use std::{alloc::{GlobalAlloc, Layout,System},cell::Cell,hint::black_box,mem::{size_of,size_of_val},sync::atomic::{AtomicBool,AtomicUsize,Ordering::Relaxed}};
mod anyhow {pub type Result<T>=std::result::Result<T,u8>;}
type R<T>=anyhow::Result<T>;const TMAX:usize=17;
struct Meter;
static METER:AtomicBool=AtomicBool::new(false); static CALLS:AtomicUsize=AtomicUsize::new(0);
unsafe impl GlobalAlloc for Meter{
 unsafe fn alloc(&self,l:Layout)->*mut u8{if METER.load(Relaxed){CALLS.fetch_add(1,Relaxed);}unsafe{System.alloc(l)}}
 unsafe fn dealloc(&self,p:*mut u8,l:Layout){unsafe{System.dealloc(p,l)}}
 unsafe fn realloc(&self,p:*mut u8,l:Layout,n:usize)->*mut u8{if METER.load(Relaxed){CALLS.fetch_add(1,Relaxed);}unsafe{System.realloc(p,l,n)}}
}
#[global_allocator] static ALLOC:Meter=Meter;
fn meter<T>(f:impl FnOnce()->T)->(T,usize){CALLS.store(0,Relaxed);METER.store(true,Relaxed);let r=black_box(f());METER.store(false,Relaxed);(r,CALLS.load(Relaxed))}
unsafe trait Plain:Copy+Default+'static{} unsafe impl Plain for u32{} unsafe impl Plain for i32{} unsafe impl Plain for u8{} unsafe impl Plain for u16{} unsafe impl Plain for u64{} unsafe impl Plain for f32{}
#[derive(Clone,Copy)] struct Buf(u64);impl Buf{fn addr(&self)->u64{self.0}}
#[derive(Clone,Copy,Debug)] struct Trace{events:[u8;12],n:usize,fail:usize,copies:usize,bytes:usize,phase:u8,reread:bool}
impl Trace{fn new(redo:bool,fail:usize)->Self{Self{events:[0;12],n:0,fail,copies:0,bytes:0,phase:0,reread:redo}}}
struct G{tr:Cell<Trace>}
fn word(i:usize,phase:u8)->u32{
 let w=[0u32,0xffff_ffff,0x8000_0000,0x7fff_ffff,7859,0x0102_fefe,0x0100_0000,0xff00_00ff][i%8];
 w.wrapping_add((phase as u32).wrapping_mul(0x0153_7725)).wrapping_add((i/8)as u32)
}
impl G{
 fn op(&self,event:u8)->R<()>{let mut t=self.tr.get();t.events[t.n]=event;t.n+=1;self.tr.set(t);if t.fail==t.n{Err(event)}else{Ok(())}}
 fn argmax_rows(&self,src:u64,vocab:usize,n:usize,dst:u64)->R<()>{assert_eq!((src,vocab,dst),(11,514,22));self.op(b'A')}
 #[inline(never)] fn dtoh(&self,src:&Buf,off:usize,out:&mut[u8])->R<()>{
  if src.addr()==777 {
   let end=off.checked_add(out.len()).ok_or(b'B')?; if end>256{return Err(b'B')}
   for (i,b) in out.iter_mut().enumerate(){*b=((off+i)*43+159)as u8;}return Ok(())
  }
  assert_eq!((src.addr(),off),(22,0)); assert_eq!(out.len()%4,0);self.op(b'D')?;
  let mut tr=self.tr.get();tr.copies+=1;tr.bytes+=out.len();self.tr.set(tr);
  for (i,c) in black_box(out).chunks_exact_mut(4).enumerate(){c.copy_from_slice(&word(i,tr.phase).to_ne_bytes());}Ok(())
 }
 fn sync(&self)->R<()>{self.op(b'S')}
 /* GET */
}
struct Model {gpu:G,logits:Buf,amax:Buf,pos:usize}
fn gq_min(pos:usize,nt:usize)->i32 {(pos+nt)as i32}
impl Model{
 fn make(redo:bool,fail:usize)->Self{Self{gpu:G{tr:Cell::new(Trace::new(redo,fail))},logits:Buf(11),amax:Buf(22),pos:100}}
 fn tail(&self)->&Self{self}
 fn finish(&self,nt:usize,gq:i32,mtp:Option<(u64,bool,bool)>)->R<bool>{
  assert_eq!(gq,(100+nt)as i32);self.gpu.op(b'F')?;let mut t=self.gpu.tr.get();
  if t.reread{t.phase+=1;self.gpu.tr.set(t);}Ok(t.reread)
 }
 fn verify(&self,nt:usize,k:usize)->R<(usize,u32)>{
  let nvoc=514;
  let keep=|ids:&[u32]|{
   assert_eq!(ids.len(),nt);let tr=self.gpu.tr.get();for (i,&id) in ids.iter().enumerate(){assert_eq!(id,word(i,tr.phase));}k
  };
  /* VERIFY */
  self.gpu.op(b'P')?;Ok((n,am[n]))
 }
 fn mtp(&self,is_eagle:bool,head:bool,nt:usize,short_on:bool)->R<u32>{
  let g=&self.gpu;let hid=111;let gq=gq_min(self.pos,nt);
  /* MTP */
  Ok(d)
 }
}
fn mix(mut acc:u64,x:u64)->u64{acc=acc.rotate_left(13)^x;acc.wrapping_mul(0x0010_0000_01b3)}
#[derive(Default)]struct Stats{dig:u64,cases:usize,small:usize,scalar:usize,large:usize,redone:usize,copies:usize,bytes:usize}
impl Stats{
 fn add(&mut self,tag:u32,tr:Trace,r:R<(usize,u32)>,expected:&[u8]){
  self.cases+=1;self.copies+=tr.copies;self.bytes+=tr.bytes;
  let lim=if tr.fail>0&&tr.fail<=expected.len(){tr.fail}else{expected.len()};
  assert_eq!(&tr.events[..tr.n],&expected[..lim]);if tr.fail>0&&tr.fail<=expected.len(){assert_eq!(r,Err(expected[lim-1]));}else{assert!(r.is_ok());}
  self.dig=mix(self.dig,tag as u64);for &e in &tr.events[..tr.n]{self.dig=mix(self.dig,e as u64)}
  self.dig=mix(self.dig,tr.bytes as u64);let (n,res)=r.unwrap_or_else(|e|(usize::MAX,e as u32));self.dig=mix(mix(self.dig,n as u64),res as u64);
 }
}
fn main(){
 let bytes=|off:usize,n:usize| (0..n).map(|i|((off+i)*43+159)as u8).collect::<Vec<_>>();
 let m=Model::make(false,0);let g=&m.gpu;let buf=Buf(777);
 macro_rules! typed {($ty:ty) => {{
  for at in [0,1,7]{for n in [0,1,3] {
   let got=g.get::<$ty>(&buf,at,n).unwrap().into_iter().flat_map(|x|x.to_ne_bytes()).collect::<Vec<_>>();
   assert_eq!(got,bytes(at*size_of::<$ty>(),n*size_of::<$ty>()));
   /* GET_INTO_CASE */
  }}
  assert_eq!(g.get::<$ty>(&buf,254,5).unwrap_err(),b'B');
 }}}
 typed!(u8);typed!(u16);typed!(u32);typed!(i32);typed!(f32);typed!(u64);
 let mut z=Stats::default();
 for &nt in &[1,2,3,4,8,17,18,24]{for k in 0..nt{for redo in [false,true]{
  let expected:&[u8]=if redo{b"ADFADP"}else{b"ADFP"};
  for fail in 0..=expected.len(){
   let m=Model::make(redo,fail);let(r,alloc)=meter(||m.verify(nt,k));let tr=m.gpu.tr.get();
   if r.is_ok(){assert_eq!(r,Ok((k,word(k,u8::from(redo)))));if nt<=TMAX{z.small+=alloc}else{z.large+=alloc}if redo{z.redone+=1}}
   z.add(nt as u32,tr,r,expected);
  }
 }}}
 for eagle in [false,true]{for head in [false,true]{for short in [false,true]{for redo in [false,true]{
  let expected:&[u8]=if head{if redo{b"DFD"}else{b"DF"}}else if eagle{b"F"}else{b"SF"};
  for fail in 0..=expected.len(){let m=Model::make(redo,fail);let(r,alloc)=meter(||m.mtp(eagle,head,2,short));
   if r.is_ok(){assert_eq!(r,Ok(if head{word(0,u8::from(redo))}else{0}));if head{z.scalar+=alloc;}}z.add(101,m.gpu.tr.get(),r.map(|n|(0,n)),expected);
  }
 }}}}
 println!("{:x} {} {} {} {} {} {} {}",z.dig,z.cases,z.small,z.scalar,z.large,z.redone,z.copies,z.bytes);
}
