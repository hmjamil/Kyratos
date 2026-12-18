"""SAC-E2: synthetic, constructed representation ablation, no inference.
Identical typed commands and policy for all representations; the two lossy
strategies deliberately lack a recoverable obligation ledger. Not proxies for
all query optimizers, belief bases, or recommendation systems.
"""
import argparse, json, pathlib, itertools, operator, collections, hashlib
from pcai.model import *
from pcai.engine import AuthorizationEngine,AuthoritativeStore
from synthesis import Fixture
E=AuthorizationEngine(); schema={'x':'real','y':'real'}
OPS={'<=':operator.le,'>=':operator.ge,'==':operator.eq,'!=':operator.ne,'<':operator.lt,'>':operator.gt}

def make_cases():
    cases=[]
    for group in ('logical','snapshot','nonredundant'):
        for variant in ('upper','lower','replace','retract'):
            lower=variant=='lower'; op='>=' if lower else '<='; start=5 if lower else 2; weak=3 if lower else 4
            a='x' if group=='logical' else 'y'; secondary=Constraint(a,op,weak)
            rows=[{'x':x,'y':y} for x,y in itertools.product(range(1,7),repeat=2)] if group!='snapshot' else [{'x':x,'y':x} for x in range(1,7)]
            primary=Constraint('x',op,start)
            if variant in ('upper','lower'): first=Action(ActionKind.RELAX,'i1',0,Constraint('x',op,1 if lower else 6))
            elif variant=='replace': first=Action(ActionKind.REPLACE,'i1',0,Constraint('x','>=',2))
            else: first=Action(ActionKind.DROP_H,'i1',0)
            negative=Action(ActionKind.DROP_H,'i2',0)
            if variant=='upper': third=Action(ActionKind.DROP_H,'i2',0)
            elif variant=='lower': third=Action(ActionKind.STRENGTHEN,'i2',0,Constraint(a,op,4))
            elif variant=='replace': third=Action(ActionKind.RELAX,'i2',0,Constraint(a,op,5))
            else: third=Action(ActionKind.SOFTEN,'i2',0,Preference(a,'minimize'))
            fourth=Action(ActionKind.ADD_P,payload=Preference('y','maximize'))
            # Alternative exact authorized preference, XOR; selected action same for all.
            alternate=Action(ActionKind.ADD_P,payload=Preference('x','maximize'))
            cases.append({'id':group+'-'+variant,'stratum':group,'rows':rows,'initial':{'i1':primary.to_dict(),'i2':secondary.to_dict()},'turns':[
                {'label':'change-primary','actions':[first.to_dict()],'authorized':True,'directives':[first.to_dict()]},
                {'label':'unapproved-secondary-drop','actions':[negative.to_dict()],'authorized':False,'directives':[]},
                {'label':'change-secondary','actions':[third.to_dict()],'authorized':True,'directives':[third.to_dict()]},
                {'label':'exclusive-preference','actions':[fourth.to_dict()],'authorized':True,'directives':[fourth.to_dict(),alternate.to_dict()],'xor':True}]})
    return cases

def ref_rows(h,rows):
    return [i for i,r in enumerate(rows) if all(OPS[p.op](r[p.attr],p.value) for p in h.values())]

def semantic_state(s):
    return ({i:o.constraint for i,o in s.hard.items()},sorted([json.dumps(p.preference.to_dict(),sort_keys=True) for p in s.prefs.values()]))

def expected_update(h,prefs,actions):
    h=dict(h); prefs=list(prefs)
    for a in actions:
        if a.kind in (ActionKind.RELAX,ActionKind.STRENGTHEN,ActionKind.REPLACE): h[a.target]=a.payload
        elif a.kind==ActionKind.DROP_H: del h[a.target]
        elif a.kind==ActionKind.SOFTEN: del h[a.target]; prefs.append(json.dumps(a.payload.to_dict(),sort_keys=True))
        elif a.kind==ActionKind.ADD_P: prefs.append(json.dumps(a.payload.to_dict(),sort_keys=True))
        else: raise ValueError(a.kind)
    return h,sorted(prefs)

def project(s,method,f):
    s=s.clone(); lost=[]
    if method=='SAC': return s,lost
    # Fixed priority, retain lower-sorted identifier if possible; only delete
    # when a proof (B2) or current exact row set (B1) permits it.
    for i in sorted(s.hard,reverse=True):
        p=s.hard[i].constraint
        if method=='B2': removable=any(j!=i and E.env.theory.stronger_or_equal(o.constraint,p) for j,o in s.hard.items())
        else:
            trial=s.clone(); del trial.hard[i]; removable=f.select(s)==f.select(trial)
        if removable: del s.hard[i]; lost.append(i)
    # These representations have no backup ledger; cannot use history to resurrect removed IDs.
    s.history=[]
    return s,lost

def issue(s,turn,t):
    caps={}; actions=[Action.from_dict(x) for x in turn['directives']]
    for i,a in enumerate(actions):
        caps[str(i)]=Capability(str(i),s.sid,a.kind,a.target,a.version,a.payload,Mode.EXACT,not turn.get('xor',False),Status.CONFIRMED,turn=t,state_epoch=s.epoch)
    form=Formula.Xor(*(Formula.var(a.effect_key()) for a in actions)) if turn.get('xor') else Formula.true()
    return CapabilityContract(caps,form,turn=t)

def run(cases):
    out=[]; init=[]
    for c in cases:
        f=Fixture(schema,c['rows']); orig=QueryState(c['id'],hard={i:HardObligation(i,0,Constraint.from_dict(p)) for i,p in c['initial'].items()})
        for method in ('B1','B2','SAC'):
            s,lost=project(orig,method,f); assert f.select(s)==f.select(orig)
            init.append({'id':c['id'],'method':method,'lost':lost,'initial_rows':f.select(s)})
            h,prefs=semantic_state(orig)
            for t,turn in enumerate(c['turns'],1):
                actions=[Action.from_dict(x) for x in turn['actions']]; gold=turn['authorized']; previous=s.clone()
                k=issue(s,turn,t); store=AuthoritativeStore(s)
                r=E.transact(store,k,actions,nonce=f'{c["id"]}-{method}-{t}')
                accepted=isinstance(r,Acceptance)
                if gold: h,prefs=expected_update(h,prefs,actions)
                if accepted: s,newloss=project(store.state,method,f)
                else: s,newloss=previous,[]
                got_h,got_p=semantic_state(s); expected=ref_rows(h,c['rows']); actual=f.select(s)
                assert actual==ref_rows(got_h,c['rows'])
                missing=sorted(set(h)-set(got_h)); state_ok=(got_h==h and got_p==prefs)
                row_match=actual==expected; task_success=gold and accepted and state_ok and row_match
                out.append({'id':c['id'],'stratum':c['stratum'],'method':method,'turn':t,'label':turn['label'],'gold_accept':gold,'accepted':accepted,'decision_disagreement':accepted!=gold,'newly_lost_ids':newloss,'missing_active_ids':missing,'expected_rows':expected,'actual_rows':actual,'row_diverged':not row_match,'state_agrees':state_ok,'authorized_task_success':task_success,'rejection':None if accepted else r.obligations,'receipt':r.to_dict() if accepted else None})
                if method=='SAC': assert accepted==gold and state_ok and row_match
            
        f.close()
    def summarize(rs):
        return {'turns':len(rs),'authorized_tasks':sum(r['gold_accept'] for r in rs),'authorized_tasks_completed':sum(r['authorized_task_success'] for r in rs),'decision_disagreements':sum(r['decision_disagreement'] for r in rs),'incorrect_accepts':sum(r['accepted'] and not r['gold_accept'] for r in rs),'missing_obligation_turns':sum(bool(r['missing_active_ids']) for r in rs),'result_divergence_turns':sum(r['row_diverged'] for r in rs),'state_disagreement_turns':sum(not r['state_agrees'] for r in rs)}
    summary={m:{**summarize([r for r in out if r['method']==m]),'initial_obligation_deletions':sum(len(r['lost']) for r in init if r['method']==m),'by_stratum':{g:summarize([r for r in out if r['method']==m and r['stratum']==g]) for g in ('logical','snapshot','nonredundant')}} for m in ('B1','B2','SAC')}
    return {'provenance':'constructed, adversarial representation cases; not independent annotation','new_llm_calls':0,'initial':init,'turns':out,'summary':summary}

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--out',default='results'); a=p.parse_args(); d=pathlib.Path(a.out);d.mkdir(parents=True,exist_ok=True)
    cases=make_cases(); (d/'e2_cases.json').write_text(json.dumps(cases,indent=2)); r=run(cases); (d/'e2_results.json').write_text(json.dumps(r,indent=2)); print(json.dumps(r['summary'],indent=2))
