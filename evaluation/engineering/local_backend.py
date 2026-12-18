"""SAC-E1C Gate 1A-R2: verified regular-file acquisition and local GGUF generation."""
from pathlib import Path
import gc, hashlib, json, os, platform, subprocess, sys, time, shutil
import pilot
VERSION='0.3.16'

def gpu_detected():
    try: return subprocess.run(['nvidia-smi','-L'],capture_output=True,text=True,timeout=10).returncode==0
    except (OSError,subprocess.TimeoutExpired): return False

def install(prefer_gpu=True, log_dir=None):
    """Try pinned wheels, then compile the same pinned llama.cpp bindings from source."""
    import importlib.util, shutil
    log_dir=Path(log_dir or 'backend_logs'); log_dir.mkdir(parents=True,exist_ok=True)
    report={'python':sys.version,'platform':platform.platform(),'gpu_detected':gpu_detected(),'nvcc':shutil.which('nvcc'),'attempts':[]}
    def save(): pilot.write_json(log_dir/'installation.json',report)
    def attempt(name,cmd,timeout,env=None):
        path=log_dir/(name+'.log'); rec={'name':name,'command':cmd,'log':path.name}; report['attempts'].append(rec); save()
        print('Backend setup:',name,'(log:',path,')',flush=True)
        with path.open('w') as f:
            try:
                result=subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT,timeout=timeout,env=env)
                rec['returncode']=result.returncode
            except (OSError,subprocess.TimeoutExpired) as e: rec['error']=str(e)
        save(); ok=rec.get('returncode')==0
        if not ok: print(path.read_text(errors='replace')[-2500:],flush=True)
        return ok
    def probe():
        try:
            p=subprocess.run([sys.executable,'-c','import llama_cpp; print(llama_cpp.__version__); print(int(llama_cpp.llama_supports_gpu_offload()))'],capture_output=True,text=True,timeout=60)
            (log_dir/'probe.log').write_text(p.stdout+'\n'+p.stderr)
            if p.returncode==0:
                lines=p.stdout.strip().splitlines(); return lines[-2],lines[-1]=='1'
        except (OSError,subprocess.TimeoutExpired,IndexError) as e: (log_dir/'probe.log').write_text(str(e))
        return None,False
    pip=[sys.executable,'-m','pip','install','--disable-pip-version-check','--timeout','60','--retries','2']
    if importlib.util.find_spec('huggingface_hub') is None:
        if not attempt('hub',pip+['huggingface_hub>=0.26,<2'],600): raise RuntimeError('Hugging Face dependency installation failed; see backend_logs/hub.log')
    v,gpu=probe()
    want_gpu=prefer_gpu and report['gpu_detected']
    def finish(method,gpu):
        report.update(method=method,backend_version=VERSION,gpu_offload_requested=bool(gpu and want_gpu)); save()
        return report['gpu_offload_requested']
    if v==VERSION: return finish('existing',gpu)
    indexes=['cu124','cu125','cpu'] if want_gpu else ['cpu']
    for ix in indexes:
        cmd=pip+['--only-binary=:all:','--extra-index-url',f'https://abetlen.github.io/llama-cpp-python/whl/{ix}',f'llama-cpp-python=={VERSION}']
        if v is not None: cmd+=['--upgrade']
        if attempt('wheel_'+ix,cmd,360):
            v,gpu=probe()
            if v==VERSION: return finish('wheel_'+ix,gpu)
    # Source distribution includes the native llama.cpp source. Bounded parallelism avoids Colab OOM.
    # CPU compilation is the reliable fallback; CUDA is optional and not required for the study.
    env=os.environ.copy(); env['CMAKE_ARGS']='-DGGML_CUDA=OFF -DGGML_NATIVE=ON'; env['CMAKE_BUILD_PARALLEL_LEVEL']='2'; env['FORCE_CMAKE']='1'
    cmd=pip+['--index-url','https://pypi.org/simple','--no-binary=llama-cpp-python','--upgrade',f'llama-cpp-python=={VERSION}']
    if attempt('native_cpu_build',cmd,2400,env):
        v,gpu=probe()
        if v==VERSION: return finish('native_cpu_build',False)
    report['method']='FAILED'; save()
    raise RuntimeError('Pinned backend installation failed after wheel and native source build attempts. Full logs in backend_logs; inspect native_cpu_build.log and probe.log.')

def file_sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''): h.update(block)
    return h.hexdigest()

def resolve_config(root,out):
    """Reuse the immutable model metadata recovered from the prior diagnostics."""
    frozen=Path(out)/'resolved_models.json'; base=json.loads((Path(root)/'local_models.json').read_text())
    cfg=json.loads((Path(root)/'pinned_models.json').read_text())
    if len(cfg)!=len(base) or [{k:m[k] for k in b} for b,m in zip(base,cfg)]!=base:
        raise RuntimeError('Embedded pinned model configuration mismatch')
    if frozen.exists():
        if json.loads(frozen.read_text())!=cfg: raise RuntimeError('Frozen model configuration mismatch; do not mix model revisions')
    else: pilot.write_json(frozen,cfg)
    return cfg

def stage_local(source, local_dir, digest, size):
    """Copy verified weights off the Drive filesystem before native model loading."""
    source=Path(source); local_dir=Path(local_dir); local_dir.mkdir(parents=True,exist_ok=True)
    dest=local_dir/(digest+'.gguf'); tmp=dest.with_suffix('.part')
    if dest.exists() and dest.stat().st_size==size and file_sha(dest)==digest:
        with dest.open('rb') as f:
            if f.read(4)==b'GGUF': return dest
    dest.unlink(missing_ok=True); tmp.unlink(missing_ok=True)
    # Keep only the active model locally. Original immutable weights remain in Drive.
    for other in local_dir.glob('*.gguf'):
        if other!=dest: other.unlink()
    for other in local_dir.glob('*.part'): other.unlink()
    if shutil.disk_usage(local_dir).free < size+512*1024*1024:
        raise RuntimeError('Insufficient local scratch space to stage verified GGUF; free at least 6 GB in /content.')
    if source.stat().st_size!=size: raise RuntimeError('Cached GGUF byte count mismatch')
    try:
        shutil.copyfile(source,tmp)
        if file_sha(tmp)!=digest: raise RuntimeError('Staged GGUF SHA256 mismatch')
        with tmp.open('rb') as f:
            if f.read(4)!=b'GGUF': raise RuntimeError('Invalid GGUF header')
        os.replace(tmp,dest)
    finally: tmp.unlink(missing_ok=True)
    return dest

def system_snapshot():
    report={'platform':platform.platform(),'python':sys.version}
    try: report['meminfo']=Path('/proc/meminfo').read_text()
    except OSError: pass
    for name in ('memory.max','memory.current','memory.events'):
        try: report[name]=Path('/sys/fs/cgroup',name).read_text()
        except OSError: pass
    try: report['nvidia_smi']=subprocess.run(['nvidia-smi'],capture_output=True,text=True,timeout=10).stdout
    except (OSError,subprocess.TimeoutExpired): pass
    return report

def acquire_local(m, cache, local_dir, report_path, downloader):
    """Recover valid legacy blobs, otherwise use a regular-file download directory.

    Never ask the Hub to resolve a snapshot link in the legacy Drive cache.
    A model is usable only after byte count, SHA-256 and GGUF magic validation.
    The new download directory persists on Drive, including Hub partial files.
    """
    cache=Path(cache); local_dir=Path(local_dir); digest=m['weight_sha256']; size=m['weight_bytes']
    report={'model':m,'system':system_snapshot(),'attempts':[]}
    def save(): pilot.write_json(report_path,report)
    def check(path, origin):
        path=Path(path); rec={'origin':origin,'path':str(path)}; report['attempts'].append(rec)
        try:
            rec['bytes']=path.stat().st_size; rec['symlink']=path.is_symlink()
            if rec['bytes']!=size: raise RuntimeError(f"Byte count mismatch: observed {rec['bytes']}, expected {size}")
            if origin.startswith('regular') and rec['symlink']: raise RuntimeError('Unexpected link in regular-file cache')
            dest=stage_local(path,local_dir,digest,size)
            rec.update(status='verified',local_path=str(dest)); save(); return dest
        except (OSError,RuntimeError) as exc:
            rec.update(status='rejected',error=str(exc)); save(); print(origin,rec['error'],flush=True); return None
    # Local copy may survive a repeated run in the same Colab VM.
    local=local_dir/(digest+'.gguf')
    if local.exists():
        rec={'origin':'local','path':str(local),'bytes':local.stat().st_size}; report['attempts'].append(rec)
        with local.open('rb') as f: magic=f.read(4)
        if rec['bytes']==size and magic==b'GGUF' and file_sha(local)==digest:
            rec['status']='verified'; save(); return local
        rec['status']='rejected'; save(); local.unlink()
    regular=cache/'verified_regular'/digest
    regular.mkdir(parents=True,exist_ok=True)
    regular_file=regular/m['filename']
    had_regular=regular_file.exists() or regular_file.is_symlink()
    if had_regular:
        got=check(regular_file,'regular_existing')
        if got: return got
        # Remove only an invalid file in the NEW cache; do not touch the legacy cache.
        regular_file.unlink(missing_ok=True)
    legacy=cache/('models--'+m['model'].replace('/','--'))
    for path,origin in [(legacy/'blobs'/digest,'legacy_blob'),(legacy/'snapshots'/m['revision']/m['filename'],'legacy_snapshot')]:
        if path.exists() or path.is_symlink():
            got=check(path,origin)
            if got: return got
    # local_dir is the Hub's regular-file download mode. Keep the old snapshot
    # cache out of the download's cache_dir so corrupt links cannot be reused.
    scratch=local_dir/'hub_metadata_cache'; scratch.mkdir(parents=True,exist_ok=True)
    rec={'origin':'regular_download','directory':str(regular),'status':'started','force_download':had_regular}; report['attempts'].append(rec); save()
    print('Acquiring pinned GGUF as a regular file:',m['filename'],flush=True)
    try:
        path=downloader(repo_id=m['model'],filename=m['filename'],revision=m['revision'],local_dir=str(regular),cache_dir=str(scratch),token=False,force_download=had_regular)
        rec['status']='download_returned'; save()
        got=check(path,'regular_downloaded')
        if got: return got
        raise RuntimeError('Downloaded GGUF failed integrity validation; inspect acquisition report.')
    except Exception as exc:
        rec.update(status='failed',error=repr(exc)); save(); raise

class LocalGenerator:
    def __init__(self,cache,use_gpu=False,log_dir=None,local_dir=None):
        self.cache=Path(cache); self.cache.mkdir(parents=True,exist_ok=True); self.use_gpu=bool(use_gpu); self.llm=None; self.current=None; self.weight=None
        self.log_dir=Path(log_dir or "loader_logs"); self.log_dir.mkdir(parents=True,exist_ok=True)
        self.local_dir=Path(local_dir or os.environ.get("SAC_LOCAL_WEIGHTS","/content/SAC_E1C_Gate1A_local_weights"))
        self.threads=max(1,min(8,len(os.sched_getaffinity(0)) if hasattr(os,'sched_getaffinity') else (os.cpu_count() or 2)))
    def close(self):
        if self.llm is not None:
            self.llm.close(); self.llm=None
        self.current=None; gc.collect()
    def load(self,m):
        from huggingface_hub import hf_hub_download
        from llama_cpp import Llama, __version__
        if __version__!=VERSION: raise RuntimeError('Unexpected inference backend version')
        self.close(); start=time.perf_counter()
        print('Loading',m['model'],m['revision'][:12],flush=True)
        digest=m['weight_sha256']
        print('Acquiring and staging verified weights...',flush=True)
        local=acquire_local(m,self.cache,self.local_dir,self.log_dir/(m['label']+'_acquisition.json'),hf_hub_download)
        report={'model':m,'local_path':str(local),'local_free_bytes':shutil.disk_usage(self.local_dir).free,'system':system_snapshot(),'attempts':[]}
        report_path=self.log_dir/(m['label']+'_load.json')
        kwargs=dict(model_path=str(local),n_ctx=m['n_ctx'],n_threads=self.threads,n_batch=256,seed=m['seed'],verbose=True)
        # Local mmap first; retry with mmap disabled. Retain the native loader log.
        for mmap in (True,False):
            rec={'use_mmap':mmap,'n_gpu_layers':-1 if self.use_gpu else 0}; report['attempts'].append(rec); pilot.write_json(report_path,report)
            print('Native load attempt: mmap=',mmap,flush=True)
            try:
                self.llm=Llama(**kwargs,n_gpu_layers=rec['n_gpu_layers'],use_mmap=mmap)
                rec['status']='loaded'; pilot.write_json(report_path,report); break
            except (ValueError,RuntimeError,OSError) as exc:
                rec.update(status='failed',error=repr(exc)); pilot.write_json(report_path,report)
                self.llm=None; gc.collect()
                if not mmap: raise RuntimeError('Both local GGUF loading modes failed; inspect native worker log and load report.') from exc
        if not self.llm.metadata.get('tokenizer.chat_template'):
            self.close(); raise RuntimeError('GGUF missing native chat template: '+m['model'])
        self.current=m['label']; self.weight=digest
        print('Loaded in %.1fs (%s)'%(time.perf_counter()-start,'GPU offload requested' if self.use_gpu else 'CPU'),flush=True)
    def __call__(self,m,system,user):
        if self.current!=m['label']: self.load(m)
        # No grammar constraints, no response cleanup, no truncation of input. Strict original parser scores output.
        t=time.perf_counter(); raw=self.llm.create_chat_completion(messages=[{'role':'system','content':system},{'role':'user','content':user}],max_tokens=m['max_output_tokens'],temperature=m['temperature'],seed=m['seed'])
        ms=(time.perf_counter()-t)*1000; c=raw['choices'][0]; text=c['message'].get('content') or ''
        usage=raw.get('usage',{}); print(m['label'],f'{ms/1000:.1f}s',usage.get('completion_tokens'),'tokens',c.get('finish_reason'),flush=True)
        return {'text':text,'raw_response':raw,'returned_model':m['model']+'@'+m['revision'],'usage':usage,'finish_reason':c.get('finish_reason'),'inference_ms':ms,'timestamp':pilot.now(),'runtime':{'backend':'llama-cpp-python','version':VERSION,'gpu_offload_requested':self.use_gpu,'threads':self.threads,'weight_sha256':self.weight,'platform':platform.platform()}}
