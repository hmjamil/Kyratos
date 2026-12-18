import json, pathlib, itertools, operator, copy
import pytest
from pcai.model import *
from pcai.engine import AuthorizationEngine
from compact import *
from trusted import CertifiedSession
from synthesis import Fixture,solve
E=AuthorizationEngine()
SCHEMA={'price':'real','parking':'bool','city':'string','distance':'real','wifi':'bool','rating':'real'}
ROWS=[json.loads(l) for l in (pathlib.Path(__file__).parents[1]/'data/authorization_benchmark.jsonl').read_text().splitlines()]

def infer_schema(r):
    schema={}
    def walk(x):
        if isinstance(x,dict):
            if 'attr' in x:
                v=x.get('value'); t='bool' if type(v) is bool else 'real' if type(v) in (int,float) or x.get('direction') in ('minimize','maximize') else 'string' if type(v) is str else 'bool' if x.get('direction')=='prefer_true' else None
                if t: schema[x['attr']]=t
            for y in x.values(): walk(y)
        if isinstance(x,list):
            for y in x: walk(y)
    walk(r); return schema

@pytest.mark.parametrize('row',ROWS,ids=[r['id'] for r in ROWS])
def test_roundtrip(row):
    s=QueryState.from_dict(row['state']); k=CapabilityContract.from_dict(row['contract']); schema=infer_schema(row)
    c=encode_contract(k,s,schema); v=compact_to_verbose(c)
    a=parse_candidate(c,s,schema); b=parse_candidate(v,s,schema,'verbose'); assert a==b
    kk=offline_probe_contract(a,s,schema)
    assert encode_contract(kk,s,schema)==c
    assert k.formula==kk.formula
    signature=lambda x:(x.kind,x.target,x.version,x.payload,x.mode,x.mandatory)
    assert sorted(map(repr,map(signature,k.capabilities.values())))==sorted(map(repr,map(signature,kk.capabilities.values())))
    assert E.is_authorized(s,k,[Action.from_dict(x) for x in row['canonical_batch']])
    for batch in [row['canonical_batch'],*row['fault_batches'].values()]:
        aa=[Action.from_dict(x) for x in batch]; assert E.is_authorized(s,k,aa)==E.is_authorized(s,kk,aa)

def state(): return QueryState('dev',hard={'p':HardObligation('p',0,Constraint('price','<=',120)),'q':HardObligation('q',0,Constraint('price','<=',170)),'park':HardObligation('park',0,Constraint('parking','==',True))})
def draft(s): return parse_candidate({'d':[['R','p',['price','<=',200],'B','M'],['K','q',None,'E','M']],'f':True},s,SCHEMA)
def fixture(): return Fixture(SCHEMA,[dict(price=v,parking=True,city='Seattle',distance=2,wifi=True,rating=4.0) for v in (100,120,130,150,170,180,200)])
def relax(v): return Action(ActionKind.RELAX,'p',0,Constraint('price','<=',v))

def test_interior_solution_and_sql():
    s=state(); k=offline_probe_contract(draft(s),s,SCHEMA); f=fixture(); u=[relax(x) for x in (125,130,150,170,200,210)]
    res=solve(s,k,u,f,[{'metric':'min_bound_change','target':'p'}],min_rows=3,required_productive=True)
    assert res['status']=='OPTIMAL_FINITE' and res['indices']==[1] and res['score']==[10] and res['rows']==[0,1,2] and res['subsets_checked']==64
    # Independently calculate row count/allowed grid; no checker in this oracle.
    good=[(x-120,i) for i,x in enumerate((125,130,150,170,200,210)) if 120<x<=200 and sum(v<=min(x,170) for v in (100,120,130,150,170,180,200))>=3]
    assert min(good)==(res['score'][0],res['indices'][0]); f.close()

def test_no_solution_and_limit():
    s=state(); k=offline_probe_contract(draft(s),s,SCHEMA); f=fixture()
    assert solve(s,k,[relax(130),relax(200)],f,[],min_rows=6)['status']=='NO_FINITE_SOLUTION'
    with pytest.raises(ValueError,match='RESOURCE_LIMIT'): solve(s,k,[relax(130)]*17,f,[])
    f.close()

def test_trusted_boundary_and_persistence():
    s=state(); d=draft(s); ses=CertifiedSession(s,SCHEMA); f=fixture()
    assert isinstance(ses.commit('fake',[relax(200)]),Rejection)
    with pytest.raises(ValueError): ses.approve_reviewed(d,reviewed_fingerprint='fake',reviewer='test fixture',utterance='test',turn=1)
    h=ses.approve_reviewed(d,reviewed_fingerprint=d.fingerprint,reviewer='development fixture (not human label)',utterance='test',turn=1)
    assert isinstance(ses.commit(h,[relax(200),Action(ActionKind.DROP_H,'q',0)]),Rejection)
    assert ses.state.to_dict()==s.to_dict()
    assert isinstance(ses.commit(h,[relax(200)]),Acceptance)
    assert f.select(ses.state)==[0,1,2,3,4] and 'q' in ses.state.hard
    assert isinstance(ses.commit(h,[relax(200)]),Rejection)
    with pytest.raises(ValueError): ses.approve_reviewed(d,reviewed_fingerprint=d.fingerprint,reviewer='fixture',utterance='test',turn=1)
    f.close()

def test_fabricated_metadata_rejected():
    s=state(); o=strict_json(draft(s).encoded)
    with pytest.raises(ValueError): parse_candidate({**o,'status':'confirmed'},s,SCHEMA)
    with pytest.raises(ValueError): strict_json('{"d":[],"d":[],"f":true}')
    with pytest.raises(ValueError): parse_candidate({'d':[['R','p',['price','<=',True],'B','M']],'f':True},s,SCHEMA)
    with pytest.raises(ValueError): parse_candidate({'d':[['R','p',['price','<=',200],'B','M']],'f':['V',['R','p',['price','<=',200]]]},s,SCHEMA)

def test_all_formula_ops_and_effects():
    s=state(); o={'d':[['R','p',['price','<=',200],'B','O'],['DH','park',None,'E','O'],['AH',None,['wifi','==',True],'E','O'],['AP',None,['distance','minimize',None],'E','O']], 'f':['AND',['XOR',['V',['R','p',None]],['V',['DH','park',None]]],['IMPLIES',['V',['AH',None,['wifi','==',True]]],['OR',['V',['AP',None,['distance','minimize',None]]],['NOT',['V',['K','q',None]]]]]]}
    d=parse_candidate(o,s,SCHEMA); assert d==parse_candidate(compact_to_verbose(o),s,SCHEMA,'verbose')
    k=offline_probe_contract(d,s,SCHEMA); f=fixture()
    u=[relax(150),Action(ActionKind.DROP_H,'park',0),Action(ActionKind.ADD_H,payload=Constraint('wifi','==',True)),Action(ActionKind.ADD_P,payload=Preference('distance','minimize'))]
    res=solve(s,k,u,f,[{'metric':'max_rows'},{'metric':'edit_count'}]); assert res['subsets_checked']==16
    expected=[]
    for mask in itertools.product((False,True),repeat=4):
        r,drop,w,p=mask
        if r==drop or (w and not p): continue
        ids=[i for i,row in enumerate(f.rows) if row['price']<= (150 if r else 120)]
        idx=tuple(i for i,v in enumerate(mask) if v); expected.append(((-len(ids),len(idx)),idx))
    assert (tuple(res['score']),tuple(res['indices']))==min(expected); f.close()

def test_keep_outcome_and_drop_preference():
    s=state(); s.prefs['pref']=PreferenceObligation('pref',1,Preference('distance','minimize'))
    o={'d':[['DP','pref',None,'E','M'],['K','q',None,'E','M']],'f':['V',['K','q',None]]}
    d=parse_candidate(o,s,SCHEMA); k=offline_probe_contract(d,s,SCHEMA)
    assert E.is_authorized(s,k,[Action(ActionKind.DROP_P,'pref',1)])
    assert not E.is_authorized(s,k,[])

@pytest.mark.parametrize('op', ['==','!=','<','<=','>','>='])
def test_sql_python_agreement(op):
    s=QueryState('s',hard={'x':HardObligation('x',0,Constraint('price',op,150))}); f=fixture()
    pred={'==':operator.eq,'!=':operator.ne,'<':operator.lt,'<=':operator.le,'>':operator.gt,'>=':operator.ge}[op]
    assert f.select(s)==[i for i,r in enumerate(f.rows) if pred(r['price'],150)]; f.close()

def test_preflight_dev_cases_and_prompt():
    import preflight
    rows=preflight.load_cases(); assert len(rows)==4
    for rid,arm in preflight.DEV:
        row=rows[rid]; s=QueryState.from_dict(row['state']); k=CapabilityContract.from_dict(row['contract']); model={'label':'qwen3_8b'}
        sysmsg,user=preflight.prompt(row,arm,model); assert user.endswith('/no_think')
        if arm in ('A','B'): text=canonical({'batch':row['canonical_batch']})
        else:
            c=encode_contract(k,s,preflight.SCHEMA); text=canonical(c if arm=='compact' else compact_to_verbose(c))
        result=preflight.evaluate(row,arm,text); assert result['json_ok'] and result['representation_ok']
        if arm in ('A','B'): assert result['authorized_reference']
        else: assert result['reference_encoding_equal'] and result['overauthorization_probes']==result['underauthorization_probes']==0

def test_preflight_rejects_malformed():
    import preflight
    r=preflight.load_cases()['XO-000']; assert not preflight.evaluate(r,'compact','{"d":')['json_ok']
    assert not preflight.evaluate(r,'compact','{"d":[],"f":true,"status":"confirmed"}')['representation_ok']

def test_preflight_summary_resume(tmp_path):
    import preflight,pilot
    calls=tmp_path/'calls'; calls.mkdir()
    for m in ('a','b'):
        for i in range(4):
            pilot.write_json(calls/f'{m}{i}.json',{'status':'ok','model':{'label':m},'seconds':10,'evaluation':{'json_ok':True,'representation_ok':True},'finish_reason':'stop'})
            if m=='a' and i==2: assert preflight.summarize(tmp_path)['calls_completed']==3
    x=preflight.summarize(tmp_path); assert x['complete'] and x['new_confirmatory_calls']==0 and x['projected_288_inference_hours']==0.8

def test_process_timeout():
    import chunk,sys
    r=chunk.bounded_run([sys.executable,'-c','import time;time.sleep(3)'],0.1); assert r['timeout']

def test_local_stage(tmp_path):
    from local_backend import stage_local,file_sha
    source=tmp_path/'drive.gguf'; source.write_bytes(b'GGUF'+b'1234')
    target=stage_local(source,tmp_path/'local',file_sha(source),8)
    assert target.read_bytes()==source.read_bytes()
    assert stage_local(source,tmp_path/'local',file_sha(source),8)==target
    with pytest.raises(RuntimeError): stage_local(source,tmp_path/'local','0'*64,8)
    assert source.exists() and not list((tmp_path/'local').glob('*.part'))

def test_worker_native_log(tmp_path):
    import chunk,sys
    f=tmp_path/'worker.log'
    r=chunk.bounded_run([sys.executable,'-c','import sys;print("native diagnostic",file=sys.stderr)'],5,f)
    assert r['returncode']==0 and 'native diagnostic' in f.read_text()

def test_loader_local_mmap_fallback(tmp_path,monkeypatch):
    import sys,types,json
    import local_backend as lb
    src=tmp_path/'drive.gguf'; src.write_bytes(b'GGUFtest')
    seen=[]
    class FakeLlama:
        def __init__(self,**kw):
            seen.append(kw)
            if kw['use_mmap']: raise ValueError('fixture mmap failure')
            self.metadata={'tokenizer.chat_template':'test'}
        def close(self): pass
    monkeypatch.setitem(sys.modules,'huggingface_hub',types.SimpleNamespace(hf_hub_download=lambda **kw:str(src)))
    monkeypatch.setitem(sys.modules,'llama_cpp',types.SimpleNamespace(Llama=FakeLlama,__version__=lb.VERSION))
    monkeypatch.setattr(lb,'system_snapshot',lambda:{'fixture':True})
    g=lb.LocalGenerator(tmp_path/'cache',False,tmp_path/'logs',tmp_path/'local')
    m={'label':'fixture','model':'fixture/model','filename':'fixture.gguf','revision':'fixture-revision','weight_sha256':lb.file_sha(src),'weight_bytes':8,'n_ctx':4096,'seed':1}
    g.load(m)
    assert [x['use_mmap'] for x in seen]==[True,False]
    assert all(pathlib.Path(x['model_path']).parent==tmp_path/'local' for x in seen)
    report=json.loads((tmp_path/'logs/fixture_load.json').read_text())
    assert [a['status'] for a in report['attempts']]==['failed','loaded']
    g.close()

def test_acquire_legacy_blob_bypasses_bad_snapshot(tmp_path):
    import local_backend as lb
    import hashlib
    data=b'GGUFgood'; digest=hashlib.sha256(data).hexdigest()
    m={'model':'org/model','revision':'rev','filename':'m.gguf','weight_sha256':digest,'weight_bytes':len(data)}
    cache=tmp_path/'drive'; legacy=cache/'models--org--model'; blob=legacy/'blobs'/digest; blob.parent.mkdir(parents=True); blob.write_bytes(data)
    snap=legacy/'snapshots/rev/m.gguf'; snap.parent.mkdir(parents=True); snap.write_text('../../blobs/'+digest)
    def no_download(**kwargs): raise AssertionError('valid blob should be reused')
    target=lb.acquire_local(m,cache,tmp_path/'local',tmp_path/'report.json',no_download)
    assert target.read_bytes()==data and snap.exists()

@pytest.mark.parametrize('bad', [b'bad', b'GGUFbad!'])
def test_acquire_repairs_corrupt_cache(tmp_path,bad):
    import local_backend as lb
    import hashlib,json
    data=b'GGUFgood'; digest=hashlib.sha256(data).hexdigest()
    m={'model':'org/model','revision':'rev','filename':'m.gguf','weight_sha256':digest,'weight_bytes':len(data)}
    cache=tmp_path/'drive'; snap=cache/'models--org--model/snapshots/rev/m.gguf'; snap.parent.mkdir(parents=True); snap.write_bytes(bad)
    seen=[]
    def download(**kw):
        seen.append(kw); dest=pathlib.Path(kw['local_dir'])/'m.gguf'; dest.write_bytes(data); return str(dest)
    target=lb.acquire_local(m,cache,tmp_path/'local',tmp_path/'report.json',download)
    assert target.read_bytes()==data and len(seen)==1 and seen[0]['revision']=='rev' and seen[0]['token'] is False
    assert snap.read_bytes()==bad
    report=json.loads((tmp_path/'report.json').read_text()); assert any(r['status']=='rejected' for r in report['attempts'])
    target.unlink()
    assert lb.acquire_local(m,cache,tmp_path/'local',tmp_path/'report2.json',download).read_bytes()==data and len(seen)==1

def test_acquire_invalid_new_file_forces_refresh(tmp_path):
    import local_backend as lb
    import hashlib
    data=b'GGUFgood'; digest=hashlib.sha256(data).hexdigest()
    m={'model':'org/model','revision':'rev','filename':'m.gguf','weight_sha256':digest,'weight_bytes':len(data)}
    cache=tmp_path/'drive'; dest=cache/'verified_regular'/digest/'m.gguf'; dest.parent.mkdir(parents=True); dest.write_bytes(b'broken')
    def download(**kw):
        assert kw['force_download'] and not dest.exists(); dest.write_bytes(data); return str(dest)
    assert lb.acquire_local(m,cache,tmp_path/'local',tmp_path/'report.json',download).read_bytes()==data

def test_acquire_rejects_bad_download(tmp_path):
    import local_backend as lb
    import hashlib
    data=b'GGUFgood'; digest=hashlib.sha256(data).hexdigest()
    m={'model':'org/model','revision':'rev','filename':'m.gguf','weight_sha256':digest,'weight_bytes':len(data)}
    def download(**kw):
        dest=pathlib.Path(kw['local_dir'])/'m.gguf'; dest.write_bytes(b'GGUFbad!'); return str(dest)
    with pytest.raises(RuntimeError): lb.acquire_local(m,tmp_path/'drive',tmp_path/'local',tmp_path/'report.json',download)
    assert not list((tmp_path/'local').glob('*.gguf'))

def test_recover_exact_prior_model_pins(tmp_path):
    import local_backend as lb
    import json
    root=pathlib.Path(lb.__file__).parent
    cfg=lb.resolve_config(root,tmp_path)
    assert cfg==json.loads((root/'pinned_models.json').read_text())
    assert lb.resolve_config(root,tmp_path)==cfg
    cfg[0]['revision']='unexpected'
    (tmp_path/'resolved_models.json').write_text(json.dumps(cfg))
    with pytest.raises(RuntimeError): lb.resolve_config(root,tmp_path)
