"""Offline R7 engineering replay; no inference or network access.
Usage: python replay_gate1.py /path/to/extracted_Gate1A_R2 /path/to/Gate1A_R2_results.zip
"""
import sys, pathlib, json, zipfile, statistics, hashlib
root=pathlib.Path(sys.argv[1]).resolve(); archive=pathlib.Path(sys.argv[2]).resolve()
sys.path.insert(0,str(root))
import preflight
from pcai.model import QueryState, HardObligation, Constraint, Action, ActionKind, Acceptance, Rejection
from pcai.engine import AuthorizationEngine
from compact import parse_candidate, offline_probe_contract
from synthesis import Fixture, solve
cases=preflight.load_cases(); records=[]
with zipfile.ZipFile(archive) as z:
    for n in sorted(z.namelist()):
        if n.startswith('calls/') and n.endswith('.json'):
            r=json.loads(z.read(n)); assert r['status']=='ok'
            e=preflight.evaluate(cases[r['case']],r['arm'],r['text']); assert e==r['evaluation'], n
            records.append({'model':r['model']['label'],'case':r['case'],'arm':r['arm'],'seconds':r['seconds'],'finish_reason':r['finish_reason'],'evaluation':e})
assert len(records)==8
schema={'price':'real'}; prices=(100,120,130,150,170,180,200)
s=QueryState('r7-witness',hard={'i1':HardObligation('i1',0,Constraint('price','<=',120)),'i2':HardObligation('i2',0,Constraint('price','<=',170))})
t=s.clone(); del t.hard['i2']; t.sid='r7-counterfactual'
f=Fixture(schema,[{'price':p} for p in prices]); engine=AuthorizationEngine()
assert f.select(s)==f.select(t)==[0,1]
def issued(state,d): return offline_probe_contract(parse_candidate({'d':d,'f':True},state,schema),state,schema)
empty=issued(s,[]); drop=Action(ActionKind.DROP_H,'i2',0)
assert isinstance(engine.check(s,empty,[drop]),Rejection)
def relax(v): return Action(ActionKind.RELAX,'i1',0,Constraint('price','<=',v))
exact=[['R','i1',['price','<=',200],'E','M']]
a=engine.check(s,issued(s,exact),[relax(200)]); b=engine.check(t,issued(t,exact),[relax(200)])
assert isinstance(a,Acceptance) and isinstance(b,Acceptance)
assert f.select(a.successor)==list(range(5)) and f.select(b.successor)==list(range(7))
k=issued(s,[['R','i1',['price','<=',200],'B','M'],['K','i2',None,'E','M']]); vals=[125,130,150,170,200,210]
r=solve(s,k,[relax(v) for v in vals],f,[{'metric':'min_bound_change','target':'i1'}],min_rows=3,required_productive=True)
assert r['status']=='OPTIMAL_FINITE' and r['indices']==[1] and r['subsets_checked']==64 and r['score']==[10] and r['rows']==[0,1,2]
probe_count=sum(1+len(x['fault_batches']) for x in map(json.loads,(root/'data/authorization_benchmark.jsonl').read_text().splitlines()))
assert probe_count==780
out={'gate1_replay':records,'replayed_calls':len(records),'seconds_total':sum(x['seconds'] for x in records),'projected_288_hours':sum(x['seconds'] for x in records)*36/3600,'roundtrip_test_probe_count':probe_count,'redundant_obligation':{'prices':prices,'initial_rows':f.select(s),'counterfactual_rows':f.select(t),'unauthorized_deletion_rejected':True,'retained_after_relax':f.select(a.successor),'deleted_after_relax':f.select(b.successor)},'finite_optimization':{key:r[key] for key in ('status','candidate_count','subsets_checked','authorized','objective_feasible','indices','score','rows')},'optimal_bound':vals[r['indices'][0]],'new_inference_calls':0}
print(json.dumps(out,indent=2)); f.close()
