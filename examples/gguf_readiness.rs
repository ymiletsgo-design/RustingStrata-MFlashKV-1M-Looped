//! Read explicit GGUF shard headers only. No model initialization, device, model bytes, server or network client.
//! The JSON identifies candidates for diagnostic testing, never a proof of activation, speed, or SSD residency.
#[path="gguf_readiness/header.rs"] mod header;
#[cfg(test)] #[path="gguf_readiness/tests.rs"] mod tests;
use header::{ARCHS,Head,Inventory,Meta,R,Tensor,Tensors,Val};
use rusting_strata::{backend::upload_type,quant::GgmlType};
use serde_json::{Value,json};
use std::collections::{BTreeSet,BTreeMap};
use std::ffi::OsString;
use std::fs::{File,Metadata};
use std::path::{Component,Path,PathBuf};

const INDEX_ROLES:&[&str]=&["indexer.k_proj.weight","indexer.q_proj.weight","indexer.k_norm.weight","indexer.q_norm.weight"];
const MOE_ROLES:&[&str]=&["ffn_gate_inp.weight","ffn_gate_exps.weight","ffn_up_exps.weight","ffn_down_exps.weight","ffn_gate_shexp.weight","ffn_up_shexp.weight","ffn_down_shexp.weight"];

fn get(meta:&Meta,k:&str)->R<Option<u64>>{match meta.get(k){None=>Ok(None),Some(Val::U(n))=>Ok(Some(*n)),_=>Err("invalid count metadata")}}
fn layer<'a>(t:&'a Tensors,i:usize,p:usize,name:&str)->Option<&'a Tensor>{
    t.get(&format!("blk.{i}.{name}")).or_else(|| if p==i{None}else{t.get(&format!("blk.{p}.{name}"))})
}
fn shape(t:&Tensor,want:&[u64])->bool{
    t.dims.starts_with(want) && t.dims[want.len()..].iter().all(|n|*n==1)
}
fn cuda_width(t:&Tensor,cols:u64,routed:bool)->bool{
    let ty=if routed{t.ty}else{upload_type(t.ty)};
    cols>0 && cols<=i32::MAX as u64 && ty.gpu("cuda") && cols%(ty.block_elems().max(32) as u64)==0
}
// Only these roles use GpuModel::load_part's per-(physical, role) uploaded `lt` cache.
// Routed expert banks (the `_exps.weight` tensors) are read through a different path.
const LT_MOE_ROLES:&[&str]=&["ffn_gate_inp.weight","ffn_gate_shexp.weight","ffn_up_shexp.weight","ffn_down_shexp.weight","ffn_gate_inp_shexp.weight"];
// Native CUDA: QSA_POOL=4, sst=1+idx_top_k+QSA_POOL; sst is passed to the kernel as i32.
const QSA_POOL:u64=4;
fn tensor_evidence(t:Option<&Tensor>)->Value{t.map(|x|json!({"type_id":x.id,"stored_dtype":x.ty.name(),"dimensions":x.dims,"shard_index":x.shard})).unwrap_or(Value::Null)}
fn verdict(reasons:&[&str],uncertain:bool)->&'static str{
    if uncertain{"unverified_lt_cache_alias"}else if reasons.is_empty(){"candidate_header_only"}else{"not_qualified_by_header"}
}
pub fn assess(g:&Inventory)->R<Value>{
    let Some(Val::S(arch))=g.meta.get("general.architecture") else{return Err("missing architecture");};
    let dedicated=rusting_strata::config::OWN_ARCHS.contains(&arch.as_str());
    let mut out=json!({"schema":"fastly.gguf-readiness.v2","scope":"declared_headers_only","architecture":if ARCHS.contains(&arch.as_str())||dedicated{arch.as_str()}else{"other"},
        "header_bytes_walked":g.header,"bytes_read_by_parser":g.io,"shards":g.shards,"tensor_records":g.tensors.len(),
        "requested_tensor_payload_bytes":0,"weights_hashed":false,"model_identity_verified":false,"runtime_activation_measured":false,"native_performance_measured":false});
    if !ARCHS.contains(&arch.as_str()){out["status"]=json!(if dedicated{"dedicated_engine_route_outside_these_gates"}else{"unknown_to_pinned_engine"});return Ok(out);}
    let n=|k:&str|->R<u64>{Ok(get(&g.meta,&format!("{arch}.{k}"))?.unwrap_or(0))};
    let arr=|k:&str|->R<Option<&Vec<u64>>>{match g.meta.get(&format!("{arch}.{k}")){None=>Ok(None),Some(Val::A(v))=>Ok(Some(v)),_=>Err("invalid layer flags")}};
    let total=n("block_count")?;let mtp=n("nextn_predict_layers")?;
    let count=total.checked_sub(mtp).filter(|c|*c>0 && total<=header::LAYERS as u64).ok_or("invalid layer count")? as usize;
    let ne=n("embedding_length")?;if ne==0||ne>i32::MAX as u64{return Err("invalid embedding width");}
    let dense=n("leading_dense_block_count")?;if dense>count as u64{return Err("invalid dense layer count");}
    let experts=n("expert_count")?;let k=n("expert_used_count")?;let ff=n("expert_feed_forward_length")?;let fs=n("expert_shared_feed_forward_length")?;
    let top=n("attention.indexer.top_k")?;let nh=n("attention.indexer.head_count")?;let hd=n("attention.indexer.key_length")?;
    let hc=n("hyper_connection.count")?;let streams=n("mhc.streams")?;if ![0,2,4].contains(&streams){return Err("unsupported mHC streams");}
    let rotary=g.meta.contains_key("prism.hadamard.version");
    let hybrid=matches!(arch.as_str(),"qwen35"|"qwen35moe"|"qwen4exp"|"qwen3next"|"sensenova_loop");
    let every=n("full_attention_interval")?;let interval=if every==0{4}else{every};
    let rec=arr("attention.recurrent_layers")?;
    if rec.is_some_and(|a|a.len()<count||a.iter().any(|v|*v>1)){return Err("invalid recurrence flags");}
    let is_attn=|i:usize|rec.map(|a|a[i]==0).unwrap_or(!hybrid || (i as u64+1)%interval==0);
    let st=n("loop.start")?;let en=n("loop.end")?;
    let mut kinds=vec![0u64;count];
    if let Some(v)=arr("mhc.layer_kinds")? {
        if v.len()<count||v.iter().any(|n|*n>255){return Err("unsupported mHC layer kinds");} kinds.copy_from_slice(&v[..count]);
    }else if streams>0{
        let a=n("mhc.start")?;let b=n("mhc.end")?;
        if b>a{let end=(b-a).checked_mul(n("loop.count")?.max(1)).and_then(|v|v.checked_add(a)).ok_or("invalid mHC loop extent")?.min(count as u64);
            for (i,z) in kinds.iter_mut().enumerate(){let i=i as u64;if i>=a&&i<end{*z=if i==a{1}else if i+1==end{2}else{4};}}
        }
    }
    let span=if en>st{if en>count as u64{return Err("unsupported loop span");}Some((st as usize,en as usize))}
        else{kinds.iter().position(|k|k&1!=0).and_then(|a|kinds[a..].iter().position(|k|k&2!=0).map(|d|(a,a+d+1)))};
    let has=|i:usize|g.tensors.contains_key(&format!("blk.{i}.attn_norm.weight"))||g.tensors.contains_key(&format!("blk.{i}.hc_attn_norm.weight"));
    let first=(0..count).find(|i|!has(*i));
    let physical:Vec<usize>=(0..count).map(|i|{
        if has(i){i}
        else if let Some((a,b))=span{a+(i.saturating_sub(a))%(b-a)}
        else if let Some(f)=first.filter(|f|*f>0){let e=(f..count).find(|j|has(*j)).unwrap_or(count);let w=(e-f).min(f).max(1);(f-w)+(i-f)%w}
        else{i}
    }).collect();
    // src/gpu_model.rs::load_part: a non-CPU-only unsupported type prevents the general CUDA model from loading.
    let bad_upload=g.tensors.iter().filter(|(name,t)|name.as_str()!="per_layer_token_embd.weight" &&
        !t.ty.gpu("cuda") && !(t.ty==GgmlType::F16&&!name.contains("_exps.")&&!name.starts_with("dflash."))).count();
    let mut rows=Vec::with_capacity(count);let mut qs=Vec::new();let mut ms=Vec::new();let mut any_k=false;
    // A prior direct virtual tensor can replace the uploaded entry used by later fallback aliases.
    // The part range/runtime path is unknown: never present a raw physical descriptor as the
    // effective uploaded tensor in this case. Track only whitelisted small role names, not weights.
    let mut overridden:BTreeSet<(usize,&'static str)>=BTreeSet::new();
    for (i,&p) in physical.iter().enumerate(){
        let mut uncertain_q=Vec::new();let mut uncertain_m=Vec::new();
        if i!=p{
            for (roles,dst) in [(INDEX_ROLES,&mut uncertain_q),(LT_MOE_ROLES,&mut uncertain_m)]{
                for &role in roles{
                    if g.tensors.contains_key(&format!("blk.{i}.{role}")){overridden.insert((p,role));}
                    else if overridden.contains(&(p,role)){dst.push(role);}
                }
            }
        }
        let t=|role:&str|layer(&g.tensors,i,p,role);
        let mut qr=Vec::new();let mut mr=Vec::new();
        if bad_upload!=0{qr.push("cuda_weight_upload_rejected");mr.push("cuda_weight_upload_rejected");}
        if !has(p){qr.push("physical_layer_not_identified");mr.push("physical_layer_not_identified");}
        if !is_attn(i){qr.push("recurrent_layer_not_attention");}
        if top==0{qr.push("no_indexer_top_k");}
        else if top/QSA_POOL==0{qr.push("shortcut_unreachable_at_zero_block_rank");}
        if top.checked_add(1 + QSA_POOL).is_none_or(|sst|sst>i32::MAX as u64){qr.push("selector_stride_exceeds_i32");}
        if (nh,hd)!=(4,128){qr.push("indexer_heads_or_width");}
        any_k|=t(INDEX_ROLES[0]).is_some();
        let wanted=[vec![ne,128],vec![ne,512],vec![128],vec![128]];
        for (ix,role) in INDEX_ROLES.iter().enumerate(){
            let valid=t(role).is_some_and(|x| shape(x,&wanted[ix]) && if ix<2{cuda_width(x,ne,false)}else{upload_type(x.ty)==GgmlType::F32});
            if !valid{qr.push(INDEX_ROLES[ix]);}
        }
        let dims=[vec![ne,experts],vec![ne,ff,experts],vec![ne,ff,experts],vec![ff,ne,experts],vec![ne,fs],vec![ne,fs],vec![fs,ne]];
        if (i as u64)<dense||experts==0{mr.push("not_routed_layer");}
        if !(1..=32).contains(&k)||experts<k||experts>512{mr.push("expert_active_or_count");}
        if k==0||ne%32!=0||ne>i32::MAX as u64/k.max(1)||ff==0||ff>i32::MAX as u64/k.max(1)||fs==0{mr.push("moe_width_or_integer_limit");}
        if hc>0 || (streams>0 && kinds[i]!=0){mr.push("hyperconnections_on_this_layer");}
        if rotary{mr.push("model_declares_hadamard");}
        for (ix,role) in MOE_ROLES.iter().enumerate(){
            let routed=(1..=3).contains(&ix);
            if !t(role).is_some_and(|x|shape(x,&dims[ix]) && cuda_width(x,dims[ix][0],routed)){mr.push(MOE_ROLES[ix]);}
        }
        if let Some(x)=t("ffn_gate_inp_shexp.weight"){
            if !shape(x,&[ne])||!cuda_width(x,ne,false){mr.push("optional_shared_gate_input_shape_or_type");}
        }
        if !uncertain_q.is_empty(){qr.push("uploaded_indexer_role_unverified_after_virtual_override");}
        if !uncertain_m.is_empty(){mr.push("uploaded_moe_role_unverified_after_virtual_override");}
        if qr.is_empty(){qs.push(i);}
        if mr.is_empty(){ms.push(i);}
        let evidence:BTreeMap<&str,Value>=INDEX_ROLES.iter().chain(MOE_ROLES).chain([&"ffn_gate_inp_shexp.weight"]).map(|role|(*role,tensor_evidence(t(role)))).collect();
        rows.push(json!({"layer":i,"physical":p,"attention":is_attn(i),"qsa":verdict(&qr,!uncertain_q.is_empty()),"qsa_notes":qr,
            "moe":verdict(&mr,!uncertain_m.is_empty()),"moe_notes":mr,"tensors":evidence,
            "unverified_uploaded_indexer_roles":uncertain_q,"unverified_uploaded_moe_roles":uncertain_m}));
    }
    out["status"]=json!("header_inspection_only");out["metadata"]=json!({"base_layers":count,"nextn_layers_excluded":mtp,"embedding_width":ne,
        "idx_top_k":top,"indexer_heads":nh,"indexer_head_width":hd,"indexer_k_projection_present_in_base":any_k,"expert_count":experts,"expert_used_count":k,
        "expert_width":ff,"shared_expert_width":fs,"leading_dense":dense,"hc_count":hc,"mhc_streams":streams,"declares_hadamard":rotary,
        "source_cuda_load_unsupported_tensor_count":bad_upload});
    out["qsa_header_candidate_layers"]=json!(qs);out["moe_header_candidate_layers"]=json!(ms);
    out["qsa_sparse_possible_at_1000000_positions"]=json!(!qs.is_empty() && 1000000u64/QSA_POOL>top/QSA_POOL);
    out["tensor_evidence_scope"]=json!("declared_file_descriptors_not_effective_cached_uploads");
    out["layers"]=json!(rows);
    out["future_runtime_controls"]=json!({"qsa":"CUDA, matching NVRTC opt-in and sparse row; compare actual ordered block IDs/masks",
        "moe":"CUDA + explicit opt-in, single row, pass 0, not resumed, eligible shared/routed path; compare actual accepted output",
        "ssd":"QSA-capable model alone is not SSD evidence; placement, one active slot, backing, IO and filled context must be observed separately"});
    out["unknown_from_headers"]=json!(["full_model_load_and_file_identity","cuda_and_real_branch_execution","requested_context_and_actual_selection","routine_flags_and_active_layer_range","weights_content_and_quality","cache_residency_and_ssd_io","accepted_tokens_and_speed"]);
    Ok(out)
}

// Inspect only the terminal ASCII convention. Non-ASCII model stems need not be decoded.
fn numbered_name(p:&Path)->Option<(usize,usize)>{
    let b=p.file_name()?.as_encoded_bytes();let tail=b.get(b.len().checked_sub(20)?..)?;
    if tail[0]!=b'-'||!tail[6..10].eq_ignore_ascii_case(b"-of-")||!tail[15..20].eq_ignore_ascii_case(b".gguf"){return None;}
    let count=|v:&[u8]| v.iter().try_fold(0usize,|acc,&c|c.is_ascii_digit().then(||acc*10+usize::from(c-b'0')));
    Some((count(&tail[1..6])?,count(&tail[10..15])?))
}
fn numbered_expected(p:&Path,n:usize)->R<bool>{
    let Some((idx,count))=numbered_name(p) else{return Ok(false);};
    if count!=n||idx==0||idx>count{return Err("numbered filename contradicts submitted shard set");}
    Ok(true)
}
fn verify_name(p:&Path,n:usize,idx:usize)->R<Option<(&Path,&str)>>{
    if let Some((ordinal,_))=numbered_name(p){numbered_expected(p,n)?;if ordinal!=idx+1{return Err("filename does not identify supplied shard ordinal");}}
    if n==1{return Ok(None);}
    let s=p.file_name().and_then(|s|s.to_str()).ok_or("invalid split name")?;
    let suffix=format!("-{:05}-of-{n:05}.gguf",idx+1);
    let stem=s.strip_suffix(&suffix).filter(|s|!s.is_empty()).ok_or("filename does not identify supplied shard ordinal")?;
    Ok(Some((p.parent().unwrap_or(Path::new("")),stem)))
}
fn local_path(p:&Path)->R<()>{
    if p.as_os_str().is_empty()||p.components().any(|x|matches!(x,Component::ParentDir)){return Err("expected explicit local model file");}
    // Avoid UNC/device namespace and wildcard discovery. No directory enumeration or path printed.
    let s=p.as_os_str().to_string_lossy();
    if s.starts_with(r"\\")||s.starts_with("//")||s.contains('*')||s.contains('?'){return Err("expected explicit local model file");}
    #[cfg(windows)] {
        use std::path::Prefix;
        use std::os::windows::fs::MetadataExt;
        // A mapped network drive can look like C:. Only fixed local disks, no directory/reparse or on-demand placeholders.
        #[link(name="kernel32")] unsafe extern "system" {fn GetDriveTypeW(root:*const u16)->u32;}
        let Some(Component::Prefix(pref))=p.components().next() else{return Err("expected absolute local drive path");};
        let Prefix::Disk(letter)=pref.kind() else{return Err("expected absolute local drive path");};
        if !p.is_absolute(){return Err("expected absolute local drive path");}
        let root=[u16::from(letter),58,92,0];if unsafe{GetDriveTypeW(root.as_ptr())}!=3{return Err("expected fixed local disk");}
        let mut cur=PathBuf::new();
        for c in p.components(){cur.push(c.as_os_str());if matches!(c,Component::Normal(_)){
            let attr=std::fs::symlink_metadata(&cur).map_err(|_|"model path unavailable")?.file_attributes();
            if attr & (0x400|0x1000|0x40000|0x400000)!=0{return Err("reparse or offline model path refused");}
        }}
    }
    Ok(())
}
fn metadata_ok(m:&Metadata)->bool{m.is_file()}
fn inspect(paths:&[PathBuf],caps:&[u64])->R<Value>{
    let n=paths.len();if !(1..=header::SHARDS).contains(&n)||(!caps.is_empty()&&caps.len()!=n){return Err("supply one or more explicit shards and either no limits or one per shard");}
    let mut handles=Vec::with_capacity(n);let mut heads=Vec::new();let mut siblings=None;
    let mut used=0;let mut nt=0usize;let mut names=BTreeSet::new();
    // Refuse contradictory canonical filenames before opening or reading even the first shard.
    for path in paths{numbered_expected(path,n)?;local_path(path)?;}
    for (i,path) in paths.iter().enumerate(){if !names.insert(path){return Err("duplicate shard path");}
        let entry=std::fs::symlink_metadata(path).map_err(|_|"model file unavailable")?;
        if !metadata_ok(&entry) || entry.file_type().is_symlink(){return Err("expected regular file");}
        let mut f=File::open(path).map_err(|_|"model file unavailable")?;
        let meta=f.metadata().map_err(|_|"file metadata unavailable")?;
        if !metadata_ok(&meta){return Err("expected regular file");}
        let changed=meta.modified().map_err(|_|"modification time unavailable")?;
        let bound=if caps.is_empty(){header::LIMIT}else{caps[i]};
        if bound==0||bound>header::LIMIT{return Err("invalid per-file header limit");}
        let cap=bound.min(header::TOTAL_LIMIT-used);
        let h:Head=header::parse_bound(&mut f,meta.len(),cap,header::TENSORS-nt)?;
        if numbered_name(path).is_some() && ["split.no","split.count","split.tensors.count"].iter().any(|key|!h.meta.contains_key(*key)){
            return Err("numbered filenames require all split metadata");
        }
        let idx=usize::try_from(get(&h.meta,"split.no")?.unwrap_or(0)).ok().filter(|i|*i<n).ok_or("invalid split index")?;
        if let Some(common)=verify_name(path,n,idx)?{if siblings.is_some_and(|v|v!=common){return Err("files are not one explicitly named sibling set");}siblings=Some(common);}
        used+=h.header;nt+=h.tensors.len();handles.push((f,meta.len(),changed));heads.push(h);
    }
    let g=header::merge(heads)?;
    let result=assess(&g)?;
    for (f,len,time) in handles{let m=f.metadata().map_err(|_|"file metadata unavailable")?;
        if m.len()!=len||m.modified().ok()!=Some(time){return Err("file changed while reading headers");}}
    Ok(result)
}
fn run(args:impl IntoIterator<Item=OsString>)->R<Value>{
    let mut paths=Vec::new();let mut limits=Vec::new();
    for s in args{
        if let Some(raw)=s.to_str().and_then(|s|s.strip_prefix("--header-limit=")){
            limits.push(raw.parse::<u64>().map_err(|_|"invalid header limit")?);
        }else if s.to_string_lossy().starts_with("--"){return Err("unknown option");}else{paths.push(PathBuf::from(s));}
        if paths.len()>header::SHARDS||limits.len()>header::SHARDS{return Err("too many shards/limits");}
    }
    inspect(&paths,&limits)
}
fn main(){
    match run(std::env::args_os().skip(1)){
        Ok(v)=>println!("{v}"),Err(e)=>{eprintln!("GGUF header check refused: {e}");std::process::exit(2);}
    }
}
