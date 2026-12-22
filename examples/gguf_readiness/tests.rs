use super::*;
use std::io::{Cursor,Read,Seek,SeekFrom};
use std::time::{SystemTime,UNIX_EPOCH};

fn u16v(b:&mut Vec<u8>,n:u16){b.extend_from_slice(&n.to_le_bytes());}
fn u32v(b:&mut Vec<u8>,n:u32){b.extend_from_slice(&n.to_le_bytes());}
fn u64v(b:&mut Vec<u8>,n:u64){b.extend_from_slice(&n.to_le_bytes());}
fn text(b:&mut Vec<u8>,s:&str){u64v(b,s.len() as u64);b.extend_from_slice(s.as_bytes());}
#[derive(Clone)]
enum KV{Str(String,String),Int(String,u32),Split(String,u16),Flags(String,Vec<u8>),Raw(String,u32,Vec<u8>)}
impl KV{
    fn append(&self,b:&mut Vec<u8>){match self{
        KV::Str(k,s)=>{text(b,k);u32v(b,8);text(b,s)},KV::Int(k,n)=>{text(b,k);u32v(b,4);u32v(b,*n)},
        KV::Split(k,n)=>{text(b,k);u32v(b,2);u16v(b,*n)},KV::Flags(k,a)=>{text(b,k);u32v(b,9);u32v(b,7);u64v(b,a.len() as u64);b.extend(a);},
        KV::Raw(k,t,v)=>{text(b,k);u32v(b,*t);b.extend(v)}
    }}
}
#[derive(Clone)]struct T(String,Vec<u64>,u32,u64);
struct Sample{head:Vec<u8>,size:u64}
fn pack(k:&[KV],t:&[T])->Sample{
    let mut b=b"GGUF".to_vec();u32v(&mut b,3);u64v(&mut b,t.len() as u64);u64v(&mut b,k.len() as u64);
    for v in k{v.append(&mut b);}for T(s,ds,ty,off) in t{text(&mut b,s);u32v(&mut b,ds.len() as u32);
        for d in ds{u64v(&mut b,*d);}u32v(&mut b,*ty);u64v(&mut b,*off);}
    let end=b.len() as u64;Sample{head:b,size:end.next_multiple_of(32)+16*1024*1024}
}
fn metadata()->Vec<KV>{
    let mut k=vec![KV::Str("general.architecture".into(),"qwen4exp".into())];
    for (s,n) in [("block_count",2),("nextn_predict_layers",1),("embedding_length",256),("expert_count",4),("expert_used_count",2),
        ("expert_feed_forward_length",512),("expert_shared_feed_forward_length",256),("attention.indexer.top_k",512),("attention.indexer.head_count",4),("attention.indexer.key_length",128)]{
        k.push(KV::Int(format!("qwen4exp.{s}"),n));
    }
    k.push(KV::Flags("qwen4exp.attention.recurrent_layers".into(),vec![0]));k
}
fn weights()->Vec<T>{
    let mut t=Vec::new();
    for (i,(r,dims,ty)) in [
        ("attn_norm.weight",vec![256],0),("indexer.k_proj.weight",vec![256,128],30),
        ("indexer.q_proj.weight",vec![256,512],23),("indexer.k_norm.weight",vec![128],0),("indexer.q_norm.weight",vec![128],1),
        ("ffn_gate_inp.weight",vec![256,4],0),("ffn_gate_exps.weight",vec![256,512,4],23),
        ("ffn_up_exps.weight",vec![256,512,4],23),("ffn_down_exps.weight",vec![512,256,4],23),
        ("ffn_gate_shexp.weight",vec![256,256],1),("ffn_up_shexp.weight",vec![256,256],1),("ffn_down_shexp.weight",vec![256,256],1)
    ].into_iter().enumerate(){t.push(T(format!("blk.0.{r}"),dims,ty,i as u64*1024*1024));}
    t
}
// Models the declared file size but physically exposes only header bytes. A single tensor read fails the test.
struct Spy{c:Cursor<Vec<u8>>,max:u64}
impl Read for Spy{fn read(&mut self,buf:&mut[u8])->std::io::Result<usize>{assert!(self.c.position()+buf.len() as u64<=self.max,"payload read");self.c.read(buf)}}
impl Seek for Spy{fn seek(&mut self,pos:SeekFrom)->std::io::Result<u64>{self.c.seek(pos)}}
fn head(x:Sample)->R<Head>{let l=x.head.len() as u64;let mut src=Spy{c:Cursor::new(x.head),max:l};header::parse_bound(&mut src,x.size,l,header::TENSORS)}
fn single(k:&[KV],t:&[T])->Value{assess(&header::merge(vec![head(pack(k,t)).unwrap()]).unwrap()).unwrap()}
fn add_split(k:&mut Vec<KV>,id:u16,n:u16,total:u32){
    k.push(KV::Split("split.no".into(),id));k.push(KV::Split("split.count".into(),n));k.push(KV::Int("split.tensors.count".into(),total));
}
#[test]
fn positive_actual_header_reader_quant_layouts_and_f16_shared_down(){
    let x=single(&metadata(),&weights());
    assert_eq!(x["qsa_header_candidate_layers"],json!([0]));assert_eq!(x["moe_header_candidate_layers"],json!([0]));
    assert_eq!(x["layers"][0]["tensors"]["ffn_down_exps.weight"]["stored_dtype"],"IQ4_XS");
    assert_eq!(x["layers"][0]["tensors"]["ffn_down_shexp.weight"]["stored_dtype"],"F16");
    assert_eq!(x["native_performance_measured"],false); assert_eq!(x["qsa_sparse_possible_at_1000000_positions"],true);
}
#[test]
fn unsigned_sizes_offsets_alignment_and_truncation_fail_closed(){
    let k=metadata();
    for t in [T("a".into(),vec![],0,0),T("x".into(),vec![1,2,3,4,5],0,0),T("x".into(),vec![1,0],0,0),
        T("x".into(),vec![u64::MAX],0,0),T("x".into(),vec![256,u64::MAX],23,0),T("z".into(),vec![2],0,u64::MAX-31),
        T("a".into(),vec![31,8],23,0),T("x".into(),vec![32],0,1),T("x".into(),vec![12],987,0)]{
        assert!(head(pack(&k,&[t])).is_err());
    }
    let mut t=weights();t[6].3=t[5].3;assert!(head(pack(&k,&t)).is_err());
    let mut x=pack(&k,&[T("x".into(),vec![32],0,0)]);x.size=(x.head.len() as u64).next_multiple_of(32)+127;
    assert!(head(x).is_err());
    for a in [0,3,131072]{let mut v=k.clone();v.push(KV::Int("general.alignment".into(),a));assert!(head(pack(&v,&weights())).is_err());}
}
#[test]
fn malformed_or_huge_header_and_unknown_metadata_do_not_allocate_from_claims(){
    let mut empty=pack(&[],&[]);empty.head[16..24].copy_from_slice(&u64::MAX.to_le_bytes());assert!(head(empty).is_err());
    let mut wrong=pack(&[],&[]);wrong.head[4..8].copy_from_slice(&[0,0,0,3]);assert!(head(wrong).is_err());
    let mut z=Vec::new();u32v(&mut z,8);u64v(&mut z,2_000_001);
    for kv in [KV::Raw("junk".into(),9,z),KV::Raw("junk".into(),13,vec![]),
        KV::Raw("junk".into(),8,u64::MAX.to_le_bytes().to_vec()),KV::Raw("junk".into(),9,[9u32.to_le_bytes().as_slice(),1u64.to_le_bytes().as_slice()].concat()),
        KV::Raw("qwen4exp.block_count".into(),7,vec![1]),KV::Flags("qwen4exp.attention.recurrent_layers".into(),vec![9])]{
        assert!(head(pack(&[kv],&[])).is_err());
    }
    let x=pack(&metadata(),&weights());let n=x.head.len() as u64;let mut c=Cursor::new(x.head);
    assert!(header::parse_bound(&mut c,x.size,n-1,header::TENSORS).is_err());c.set_position(0);
    assert!(header::parse_bound(&mut c,x.size,n,weights().len()-1).is_err());
}
#[test]
fn unrelated_tokenizer_entries_skipped_and_not_emitted(){
    let mut k=metadata();let mut b=Vec::new();u32v(&mut b,8);u64v(&mut b,3);
    for value in ["PRIVATE_TEST_TOKEN","skip-me","nice try"]{text(&mut b,value);}
    k.push(KV::Raw("tokenizer.ggml.tokens".into(),9,b));
    let x=single(&k,&weights());assert!(x["bytes_read_by_parser"].as_u64().unwrap()<x["header_bytes_walked"].as_u64().unwrap());
    assert!(!x.to_string().contains("PRIVATE_TEST_TOKEN"));assert!(!x.to_string().contains("skip-me"));
}
#[test]
fn real_metadata_and_per_layer_shapes_not_filename_control_the_gates(){
    let v=weights();let k=metadata();
    for (ix,dims,id,okq,okm) in [
        (1,vec![256,127],30,false,true),(2,vec![256,511],23,false,true),(3,vec![128],30,false,true),
        (6,vec![256,512,4],1,false,false),(8,vec![512,256,3],23,true,false),(11,vec![512,256],1,true,false),
        (5,vec![256,4],0,true,true)]{
        let mut t=v.clone();t[ix].1=dims;t[ix].2=id;let x=single(&k,&t);
        assert_eq!(x["qsa_header_candidate_layers"]==json!([0]),okq);assert_eq!(x["moe_header_candidate_layers"]==json!([0]),okm);
    }
    for (key,value,okq,okm) in [("attention.indexer.top_k",0,false,true),("attention.indexer.top_k",3,false,true),
        ("attention.indexer.head_count",1,false,true),("attention.indexer.key_length",64,false,true),
        ("expert_used_count",0,true,false),("expert_used_count",5,true,false),("expert_shared_feed_forward_length",0,true,false)]{
        let mut z=k.clone();for kv in &mut z{if let KV::Int(n,x)=kv && n==&format!("qwen4exp.{key}"){*x=value;}}
        let x=single(&z,&v);assert_eq!(x["qsa_header_candidate_layers"]==json!([0]),okq);assert_eq!(x["moe_header_candidate_layers"]==json!([0]),okm);
    }
    for key in ["qwen4exp.hyper_connection.count","prism.hadamard.version"]{
        let mut z=k.clone();z.push(KV::Int(key.into(),1));let x=single(&z,&v);assert_eq!(x["moe_header_candidate_layers"],json!([]));
    }
    let mut z=k.clone();z.retain(|v|!matches!(v,KV::Flags(..)));let x=single(&z,&v);
    assert_eq!(x["qsa_header_candidate_layers"],json!([]));assert_eq!(x["moe_header_candidate_layers"],json!([0]));
}
#[test]
fn virtual_layer_override_and_mtp_not_counted_as_active_base_layers(){
    let mut k=metadata();for kv in &mut k{match kv{KV::Int(n,x) if n.ends_with(".block_count")=>*x=3,KV::Flags(_,a)=>a.push(0),_=>{}}}
    let mut t=weights();let x=single(&k,&t);assert_eq!(x["qsa_header_candidate_layers"],json!([0,1]));assert_eq!(x["layers"][1]["physical"],0);
    t.push(T("blk.1.indexer.k_proj.weight".into(),vec![256,127],30,13*1024*1024));let x=single(&k,&t);
    assert_eq!(x["qsa_header_candidate_layers"],json!([0]));
    let t:Vec<_>=weights().into_iter().map(|T(n,d,id,off)|T(n.replace("blk.0.","blk.1."),d,id,off)).collect();
    let x=single(&metadata(),&t);assert_eq!(x["metadata"]["indexer_k_projection_present_in_base"],false);
}
#[test]
fn invalid_shard_sets_or_ambiguous_names_have_no_success(){
    let mut k=metadata();let mut k1=Vec::new();let t=weights();let mid=5;add_split(&mut k,0,2,t.len() as u32);add_split(&mut k1,1,2,t.len() as u32);
    let primary=||head(pack(&k,&t[..mid])).unwrap();
    let second=||head(pack(&k1,&t[mid..])).unwrap();
    let x=assess(&header::merge(vec![second(),primary()]).unwrap()).unwrap();
    assert_eq!(x["layers"][0]["tensors"]["ffn_down_exps.weight"]["shard_index"],1);
    assert!(header::merge(vec![primary()]).is_err());
    let mut h=second();h.meta.insert("split.no".into(),Val::U(0));assert!(header::merge(vec![h,primary()]).is_err());
    let mut h=second();h.meta.insert("qwen4exp.embedding_length".into(),Val::U(127));assert!(header::merge(vec![h,primary()]).is_err());
    let mut h=second();h.version=2;assert!(header::merge(vec![h,primary()]).is_err());
    let mut h=second();let (_,v)=h.tensors.pop_first().unwrap();h.tensors.insert(t[0].0.clone(),v);assert!(header::merge(vec![h,primary()]).is_err());
    let mut dup=k.clone();dup.push(k[0].clone());assert!(head(pack(&dup,&t)).is_err());
    assert!(head(pack(&[],&[t[0].clone(),t[0].clone()])).is_err());
    assert!(verify_name(Path::new("x-00002-of-00002.gguf"),2,0).is_err());assert!(local_path(Path::new("//host/file")).is_err());
}
#[test]
fn explicit_cli_files_use_a_complete_sibling_set_without_exposing_paths(){
    use std::io::Write;
    let d=std::env::temp_dir().join(format!("fastly-readiness-fixture-{}-{}",std::process::id(),SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos()));
    std::fs::create_dir(&d).unwrap();
    struct Keep(PathBuf);impl Drop for Keep{fn drop(&mut self){
        for name in ["not-an-arch-00001-of-00002.gguf","not-an-arch-00002-of-00002.gguf","another-00002-of-00002.gguf"]{
            let _=std::fs::remove_file(self.0.join(name));
        }let _=std::fs::remove_dir(&self.0);
    }}
    let _cleanup=Keep(d.clone());let mut c=metadata();let mut c2=Vec::new();let t=weights();add_split(&mut c,0,2,t.len() as u32);add_split(&mut c2,1,2,t.len() as u32);
    let mut p=Vec::new();let mut caps=Vec::new();
    for (id,x) in [pack(&c,&t[..5]),pack(&c2,&t[5..])].into_iter().enumerate(){
        let path=d.join(format!("not-an-arch-{:05}-of-00002.gguf",id+1));let mut f=File::create(&path).unwrap();f.write_all(&x.head).unwrap();f.set_len(x.size).unwrap();
        p.push(path);caps.push(x.head.len() as u64);
    }
    let exact=inspect(&p,&caps).unwrap();assert_eq!(exact["architecture"],"qwen4exp");assert_eq!(exact["requested_tensor_payload_bytes"],0);
    assert!(!exact.to_string().contains("not-an-arch"));assert!(inspect(&[p[0].clone(),p[0].clone()],&caps).is_err());
    assert!(inspect(&p,&[caps[0]-1,caps[1]]).is_err());let other=d.join("another-00002-of-00002.gguf");std::fs::rename(&p[1],&other).unwrap();
    p[1]=other;assert!(inspect(&p,&caps).is_err());assert!(run([OsString::from("--not-supported")]).is_err());
}
#[test]
fn deny_incoherent_primary_input_and_do_not_echo_arbitrary_architecture(){
    let mut k=metadata();for kv in &mut k{if let KV::Str(_,s)=kv{*s="private-label-not-for-output".into();}}
    let v=single(&k,&weights());assert_eq!(v["architecture"],"other");assert!(!v.to_string().contains("private-label"));
    let mut k=metadata();for kv in &mut k{if let KV::Int(n,v)=kv && n.ends_with(".nextn_predict_layers"){*v=3;}}
    assert!(assess(&header::merge(vec![head(pack(&k,&weights())).unwrap()]).unwrap()).is_err());
}

#[test]
fn previous_direct_virtual_lt_override_quarantines_only_fallback_gate_and_role(){
    let mut k=metadata();for kv in &mut k{match kv{KV::Int(n,x) if n.ends_with(".block_count")=>*x=4,
        KV::Flags(_,a)=>a.extend([0,0]),_=>{}}}
    let mut both=weights();both.push(T("blk.1.indexer.k_proj.weight".into(),vec![256,127],30,13<<20));
    both.push(T("blk.1.ffn_down_shexp.weight".into(),vec![96,256],1,14<<20));
    let a=single(&k,&both);for path in ["qsa","moe"]{assert_eq!(a[format!("{path}_header_candidate_layers")],json!([0]));
        assert_eq!(a["layers"][2][path],"unverified_lt_cache_alias");}
    assert_eq!(a["layers"][2]["unverified_uploaded_indexer_roles"],json!(["indexer.k_proj.weight"]));
    assert_eq!(a["layers"][2]["unverified_uploaded_moe_roles"],json!(["ffn_down_shexp.weight"]));
    // These are the raw fallback rows; the report explicitly does not assert they were uploaded.
    assert_eq!(a["layers"][2]["tensors"]["indexer.k_proj.weight"]["dimensions"],json!([256,128]));
    assert_eq!(a["tensor_evidence_scope"],"declared_file_descriptors_not_effective_cached_uploads");
    both.push(T("blk.2.indexer.k_proj.weight".into(),vec![256,128],30,15<<20));
    let a=single(&k,&both);assert_eq!(a["qsa_header_candidate_layers"],json!([0,2]));
    assert_eq!(a["moe_header_candidate_layers"],json!([0]));
    let mut raw=weights();raw.push(T("blk.1.ffn_down_exps.weight".into(),vec![512,192,4],23,13<<20));
    let a=single(&k,&raw);assert_eq!(a["moe_header_candidate_layers"],json!([0,2]));
    assert_eq!(a["layers"][2]["unverified_uploaded_moe_roles"],json!([]));assert_eq!(a["qsa_header_candidate_layers"],json!([0,1,2]));
    let mut opt=weights();opt.push(T("blk.1.ffn_gate_inp_shexp.weight".into(),vec![256],1,13<<20));
    let a=single(&k,&opt);assert_eq!(a["layers"][2]["unverified_uploaded_moe_roles"],json!(["ffn_gate_inp_shexp.weight"]));assert_eq!(a["moe_header_candidate_layers"],json!([0,1]));
}
#[test]
fn signed_selector_stride_uses_full_pool_and_header_word(){
    let max=i32::MAX as u32;
    for (top,ok) in [(max-6,true),(max-5,true),(max-4,false),(max-1,false),(max,false),(u32::MAX,false)]{
        let mut k=metadata();for kv in &mut k{if let KV::Int(n,x)=kv{if n.ends_with(".attention.indexer.top_k"){*x=top;}}}
        let a=single(&k,&weights());assert_eq!(a["qsa_header_candidate_layers"],if ok{json!([0])}else{json!([])});
        assert_eq!(a["layers"][0]["qsa_notes"].as_array().unwrap().iter().any(|r|r=="selector_stride_exceeds_i32"),!ok);
        assert_eq!(a["moe_header_candidate_layers"],json!([0]));
    }
}
#[test]
fn numbered_singleton_without_proof_refused_before_file_access(){
    assert_eq!(numbered_name(Path::new("β-01234-OF-56789.GGUF")),Some((1234,56789)));
    assert_eq!(numbered_name(Path::new("plain-2.gguf")),None);
    for name in ["missing-00002-of-00002.gguf","missing-00000-of-00001.gguf","missing-00003-of-00001.GGUF"]{
        assert_eq!(inspect(&[std::env::temp_dir().join(name)],&[]).unwrap_err(),"numbered filename contradicts submitted shard set");
    }
    use std::io::Write;
    let d=std::env::temp_dir().join(format!("fastly-gguf-single-{}-{}",std::process::id(),SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos()));
    std::fs::create_dir(&d).unwrap();struct Temp(PathBuf);impl Drop for Temp{fn drop(&mut self){let _=std::fs::remove_file(self.0.join("x-00001-of-00001.gguf"));let _=std::fs::remove_dir(&self.0);}}let _del=Temp(d.clone());
    let f=d.join("x-00001-of-00001.gguf");let tensors=weights();for with_tags in [false,true]{let mut k=metadata();if with_tags{add_split(&mut k,0,1,tensors.len() as u32);}
        let b=pack(&k,&tensors);let mut h=File::create(&f).unwrap();h.write_all(&b.head).unwrap();h.set_len(b.size).unwrap();drop(h);
        let r=inspect(std::slice::from_ref(&f),&[]);if with_tags{assert_eq!(r.unwrap()["shards"],1);}else{assert_eq!(r.unwrap_err(),"numbered filenames require all split metadata");}
    }
}
