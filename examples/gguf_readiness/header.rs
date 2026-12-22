// GGUF v2/v3 declared-header walker. Unbuffered reads; skip unneeded values without loading them.
// Reuses the engine's exact dtype IDs and storage geometry. No mmap, GGUF preload, tensor data or tokenizer.
use rusting_strata::quant::GgmlType;
use std::collections::{BTreeMap, BTreeSet};
use std::io::{Read, Seek, SeekFrom};

pub type R<T> = Result<T, &'static str>;
pub const ARCHS: &[&str] = &["qwen3","qwen3moe","qwen3next","qwen35","qwen35moe","qwen4exp","flint","sensenova_loop"];
pub const LIMIT:u64=128<<20;
pub const TOTAL_LIMIT:u64=256<<20;
pub const LAYERS:usize=2048;
pub const TENSORS:usize=100_000;
pub const SHARDS:usize=128;
const KEYS:u64=8192;
const VALUES:u64=2_000_000;
const KEYPATH:u64=256;

#[derive(Clone,Debug,Eq,PartialEq)]
pub enum Val{U(u64), A(Vec<u64>), S(String)}
#[derive(Clone,Debug)]
pub struct Tensor{pub dims:Vec<u64>,pub id:u32,pub ty:GgmlType,pub shard:usize}
pub type Meta=BTreeMap<String,Val>;
pub type Tensors=BTreeMap<String,Tensor>;
pub struct Head{pub meta:Meta,pub tensors:Tensors,pub header:u64,pub io:u64,pub version:u32}

struct Walk<'a,S>{s:&'a mut S,p:u64,cap:u64,read:u64,items:u64}
impl<S:Read+Seek> Walk<'_,S>{
    fn dest(&self,n:u64)->R<u64>{self.p.checked_add(n).filter(|v|*v<=self.cap).ok_or("truncated or over-budget header")}
    fn take(&mut self,out:&mut[u8])->R<()>{
        let end=self.dest(out.len() as u64)?;self.s.read_exact(out).map_err(|_|"header read failed")?;
        self.p=end;self.read+=out.len() as u64;Ok(())
    }
    fn skip(&mut self,n:u64)->R<()>{
        let end=self.dest(n)?;if n!=0 && self.s.seek(SeekFrom::Start(end)).map_err(|_|"header seek failed")?!=end{return Err("header seek failed");}
        self.p=end;Ok(())
    }
    fn num<const N:usize>(&mut self)->R<[u8;N]>{let mut b=[0;N];self.take(&mut b)?;Ok(b)}
    fn u64(&mut self)->R<u64>{Ok(u64::from_le_bytes(self.num()?))}
    fn u32(&mut self)->R<u32>{Ok(u32::from_le_bytes(self.num()?))}
    fn text(&mut self,max:u64)->R<String>{
        let n=self.u64()?;if n==0||n>max{return Err("invalid header identifier");}
        self.dest(n)?;let mut buf=vec![0;n as usize];self.take(&mut buf)?;
        let t=String::from_utf8(buf).map_err(|_|"invalid header identifier")?;
        if t.chars().any(|c|c.is_control()){return Err("invalid header identifier");} Ok(t)
    }
    fn count(&mut self,n:u64)->R<()>{
        self.items=self.items.checked_add(n).filter(|v|*v<=VALUES).ok_or("metadata element budget exceeded")?;
        Ok(())
    }
    fn scalar(&mut self,t:u32)->R<u64>{
        let bad="invalid integer metadata";
        Ok(match t{
            0=>u8::from_le_bytes(self.num()?) as u64,1=>u64::try_from(i8::from_le_bytes(self.num()?)).map_err(|_|bad)?,
            2=>u16::from_le_bytes(self.num()?) as u64,3=>u64::try_from(i16::from_le_bytes(self.num()?)).map_err(|_|bad)?,
            4=>self.u32()? as u64,5=>u64::try_from(i32::from_le_bytes(self.num()?)).map_err(|_|bad)?,
            7=>{let b=self.num::<1>()?[0];if b>1{return Err(bad);}b as u64},
            10=>self.u64()?,11=>u64::try_from(i64::from_le_bytes(self.num()?)).map_err(|_|bad)?,
            _=>return Err(bad)
        })
    }
    fn scalar_width(t:u32)->Option<u64>{Some(match t{0|1|7=>1,2|3=>2,4|5|6=>4,10|11|12=>8,_=>return None})}
    fn skip_val(&mut self,t:u32)->R<()>{
        match t{
            8=>{let n=self.u64()?;self.skip(n)},
            9=>{let et=self.u32()?;let n=self.u64()?;self.count(n)?;
                if let Some(size)=Self::scalar_width(et){self.skip(n.checked_mul(size).ok_or("array overflow")?)}
                else if et==8{for _ in 0..n{let len=self.u64()?;self.skip(len)?;}Ok(())}
                else{Err("unsupported array element type")}},
            _=>self.skip(Self::scalar_width(t).ok_or("unsupported metadata type")?)
        }
    }
}
const INTS:&[&str]=&["block_count","nextn_predict_layers","embedding_length","expert_count","expert_used_count",
    "leading_dense_block_count","expert_feed_forward_length","expert_shared_feed_forward_length","hyper_connection.count",
    "mhc.streams","mhc.start","mhc.end","loop.start","loop.end","loop.count","full_attention_interval",
    "attention.indexer.top_k","attention.indexer.head_count","attention.indexer.key_length"];
const VECS:&[&str]=&["attention.recurrent_layers","mhc.layer_kinds"];
fn kind(k:&str)->u8{
    if k=="general.architecture"{return 1;}
    if ["general.alignment","split.no","split.count","split.tensors.count","prism.hadamard.version"].contains(&k){return 2;}
    let Some((a,suffix))=k.split_once('.')else{return 0;};
    if !ARCHS.contains(&a){return 0;}
    if INTS.contains(&suffix){2}else if VECS.contains(&suffix){3}else{0}
}
pub fn parse_bound<S:Read+Seek>(s:&mut S,file_bytes:u64,cap:u64,tensor_cap:usize)->R<Head>{
    if cap==0||cap>LIMIT{return Err("invalid header budget");}
    if s.stream_position().map_err(|_|"header position failed")?!=0{return Err("expected header at offset zero");}
    let mut r=Walk{s,p:0,cap:cap.min(file_bytes),read:0,items:0};
    if &r.num::<4>()?!=b"GGUF"{return Err("not GGUF");}
    let version=r.u32()?;if !(2..=3).contains(&version){return Err("unsupported GGUF version or byte order");}
    let nt=r.u64()?;let nk=r.u64()?;
    if nt>TENSORS.min(tensor_cap) as u64 || nk>KEYS{return Err("header table limit exceeded");}
    let mut meta=Meta::new();let mut seen=BTreeSet::new();
    for _ in 0..nk{
        let k=r.text(KEYPATH)?;if !seen.insert(k.clone()){return Err("duplicate metadata key");}
        let t=r.u32()?;
        let v=match kind(&k){
            0=>{r.skip_val(t)?;continue;},
            1=>{if t!=8{return Err("invalid architecture metadata");}Val::S(r.text(64)?)},
            2=>{if t==7{return Err("boolean is not a scalar count");}Val::U(r.scalar(t)?)},
            _=>{if t!=9{return Err("invalid layer flags");}
                let et=r.u32()?;if ![0,1,2,3,4,5,7,10,11].contains(&et){return Err("invalid layer flag type");}
                let n=r.u64()?;if n>LAYERS as u64{return Err("layer flag budget exceeded");}
                r.count(n)?;let mut values=Vec::with_capacity(n as usize);
                for _ in 0..n{values.push(r.scalar(et)?);}Val::A(values)}
        };meta.insert(k,v);
    }
    let align=match meta.get("general.alignment"){None=>32,Some(Val::U(n))=>*n,_=>return Err("invalid alignment")};
    if !align.is_power_of_two()||align>65536{return Err("invalid alignment");}
    let mut tensors=Tensors::new();let mut spans=Vec::with_capacity(nt as usize);
    for _ in 0..nt{
        let name=r.text(KEYPATH)?;let rd=r.u32()?;if !(1..=4).contains(&rd){return Err("invalid tensor rank");}
        let mut dims=Vec::with_capacity(rd as usize);for _ in 0..rd{let n=r.u64()?;if n==0{return Err("empty tensor dimension");}dims.push(n);}
        let id=r.u32()?;let ty=GgmlType::from_u32(id).map_err(|_|"unknown tensor storage layout; no eligibility verdict")?;
        let off=r.u64()?;let block=ty.block_elems() as u64;
        if off%align!=0||dims[0]%block!=0{return Err("unaligned tensor or partial quant block");}
        let mut bytes=(dims[0]/block).checked_mul(ty.block_bytes() as u64).ok_or("tensor size overflow")?;
        for &d in &dims[1..]{bytes=bytes.checked_mul(d).ok_or("tensor size overflow")?;}
        spans.push((off,off.checked_add(bytes).ok_or("tensor end overflow")?));
        if tensors.insert(name,Tensor{dims,id,ty,shard:0}).is_some(){return Err("duplicate tensor in shard");}
    }
    let data=r.p.checked_add(align-1).ok_or("tensor data offset overflow")? & !(align-1);
    let extent=file_bytes.checked_sub(data).ok_or("truncated metadata alignment")?;
    spans.sort_unstable();let mut last=0;
    for (begin,end) in spans{if begin<last||end>extent{return Err("overlapping or truncated tensor extent");}last=end;}
    // Do not read alignment padding or tensor payload. Header walk is bounded even when input is malformed.
    Ok(Head{meta,tensors,header:r.p,io:r.read,version})
}
pub struct Inventory{pub meta:Meta,pub tensors:Tensors,pub shards:usize,pub header:u64,pub io:u64}
pub fn merge(heads:Vec<Head>)->R<Inventory>{
    let n=heads.len();if !(1..=SHARDS).contains(&n){return Err("invalid number of shards");}
    let count:usize=heads.iter().map(|h|h.tensors.len()).try_fold(0usize,|x,y|x.checked_add(y)).filter(|n|*n<=TENSORS).ok_or("aggregate tensor budget exceeded")?;
    if count==0{return Err("empty tensor set");}
    let sum=heads.iter().map(|h|h.header).sum::<u64>();if sum>TOTAL_LIMIT{return Err("aggregate header budget exceeded");}
    let io=heads.iter().map(|h|h.io).sum();
    let mut slots:Vec<Option<Head>>=(0..n).map(|_|None).collect();
    for h in heads{
        let sc=h.meta.get("split.count");let sn=h.meta.get("split.no");let st=h.meta.get("split.tensors.count");
        let split=n>1 || sc.is_some() || sn.is_some() || st.is_some();
        let idx=if split{
            if sc!=Some(&Val::U(n as u64))||st!=Some(&Val::U(count as u64)){return Err("incomplete or inconsistent split set");}
            match sn{Some(Val::U(i)) if *i<n as u64=>*i as usize,_=>return Err("invalid split number")}
        }else{0};
        if slots[idx].replace(h).is_some(){return Err("duplicate split number");}
    }
    let mut it=slots.into_iter();let primary=it.next().flatten().ok_or("missing first shard")?;
    if !matches!(primary.meta.get("general.architecture"),Some(Val::S(_))){return Err("first shard lacks architecture");}
    let version=primary.version;let meta=primary.meta;let mut tensors=primary.tensors;
    for (j,h) in it.enumerate(){
        let h=h.ok_or("missing split member")?;if h.version!=version{return Err("different GGUF versions");}
        for (k,v) in &h.meta{
            if k.starts_with("split.")||k=="general.alignment"{continue;}
            if meta.get(k)!=Some(v){return Err("inconsistent model metadata across shards");}
        }
        for (name,mut t) in h.tensors{
            t.shard=j+1;if tensors.insert(name,t).is_some(){return Err("duplicate tensor across shards");}
        }
    }
    Ok(Inventory{meta,tensors,shards:n,header:sum,io})
}
