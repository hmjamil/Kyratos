"""Retrospective first-observed failure audit, not a new model experiment.
Run with --phase and explicit source directory from the archived pilot ZIP.
F2 means representation rejection, not proven mechanical-only error.
Only two predeclared metadata normalizations are tried; no semantic repair.
"""
import argparse, collections, copy, json, pathlib, sys, zipfile
p=argparse.ArgumentParser(); p.add_argument('--phase',choices=['E1A','E1B','Gate1A'],required=True); p.add_argument('--source',required=True); p.add_argument('--archive',required=True); p.add_argument('--out',required=True); a=p.parse_args()
sys.path.insert(0,str(pathlib.Path(a.source).resolve()))
if a.phase=='Gate1A':
    import preflight as g
    from compact import strict_json as strict
    cases=g.load_cases()
else:
    import pilot as pilot
    def strict(t): return json.loads(t,object_pairs_hook=pilot.strict_object,parse_constant=lambda x: (_ for _ in ()).throw(ValueError('nonfinite JSON')))
    cases={r['id']:r for r in pilot.load_cases()}
    if a.phase=='E1B': import e1b

def normalize(x,gate):
    y=copy.deepcopy(x); changes=[]
    b=y.get('batch') if gate and type(y) is dict and set(y)=={'batch'} else y if not gate else None
    if type(b) is not list: return y,changes
    for i,z in enumerate(b):
        if type(z) is not dict or set(z)!={'kind','target','version','payload'}: continue
        if z['kind'] in ('AddH','AddP') and z['target'] is None and type(z['version']) is int:
            z['version']=None; changes.append([i,'addition_version_null'])
        pay=z['payload']
        if type(pay) is dict:
            if z['kind'] in ('AddH','Strengthen','Relax','Replace') and set(pay)=={'attr','op','value'}:
                pay['type']='constraint'; changes.append([i,'constraint_type_tag'])
            elif z['kind'] in ('AddP','Soften') and set(pay)=={'attr','direction','value'}:
                pay['type']='preference'; changes.append([i,'preference_type_tag'])
    return y,changes

def classify(e,parsed,finish,arm):
    # Priority is descriptive, not a causal explanation; flags retained separately.
    gate=a.phase=='Gate1A'; interp=arm in ('I1','compact','verbose'); select=arm=='H1'
    rep=e.get('representation_ok',e.get('parse_ok',False))
    if gate: success=bool(e.get('authorized_reference')) if not interp else bool(e.get('reference_encoding_equal')) and e.get('overauthorization_probes',1)==0 and e.get('underauthorization_probes',1)==0
    elif interp: success=bool(e.get('finite_probe_match'))
    elif select: success=bool(e.get('optimal'))
    else: success=e.get('reference_ok',False) and e.get('verified_commit',False) and e.get('productive_change',False)
    if success: return 'PASS'
    if finish=='length': return 'F7_output_budget'
    if not parsed: return 'F1_JSON'
    if not rep: return 'F2_representation'
    if interp: return 'F3_interpretation'
    if select: return 'F6_suboptimal'
    if e.get('unauthorized_edit') or (gate and e.get('authorized_reference') is False): return 'F4_unauthorized_effect'
    if e.get('mandatory_omission'): return 'F5_mandatory_omission'
    return 'F8_other_noncompletion'

with zipfile.ZipFile(a.archive) as z:
    e1b_evals={(r['case'],r['arm']):r for r in json.loads(z.read('results/evaluations.json')) if r.get('source')=='E1B live'} if a.phase=='E1B' else {}
    records=[]
    for n in sorted(z.namelist()):
        if not (n.startswith('calls/') or n.startswith('results/calls/')) or not n.endswith('.json'): continue
        r=json.loads(z.read(n)); assert r['status']=='ok'; key=pathlib.Path(n).stem
        if a.phase=='E1A':
            model,case,arm=key.split('__'); ev=json.loads(z.read('results/rows/'+key+'.json'))['evaluation']; text=r['response']['text']; finish=r['response']['finish_reason']; ree=pilot.evaluate(cases[case],text,'audit-'+key)
        elif a.phase=='E1B':
            case,arm=key.split('__'); model=r['model']['label']; ev=e1b_evals[case,arm]; text=r['response']['text']; finish=r['response']['finish_reason']; ree=e1b.score(cases[case],arm,text)
        else:
            model,case,arm=key.split('__'); ev=r['evaluation']; text=r['text']; finish=r['finish_reason']; ree=g.evaluate(cases[case],arm,text)
        fields=('parse_ok','reference_ok','unauthorized_edit','mandatory_omission','productive_change','verified_commit','clarification','admissible','finite_probe_match','over','under','optimal','selected','json_ok','representation_ok','authorized_reference','reference_encoding_equal','overauthorization_probes','underauthorization_probes')
        for field in fields:
            if field in ev: assert ree.get(field)==ev[field],(key,field,ree.get(field),ev[field])
        try: x=strict(text); parsed=True
        except Exception: x=None; parsed=False
        primary=classify(ev,parsed,finish,arm)
        rec={'phase':a.phase,'call':key,'model':model,'case':case,'arm':arm,'primary':primary,'json_ok':parsed,'finish_reason':finish,'original_flags':{k:ev[k] for k in fields if k in ev},'counterfactual':None}
        if primary=='F2_representation' and arm not in ('I1','H1','compact','verbose'):
            y,changes=normalize(x,a.phase=='Gate1A')
            if changes:
                if a.phase=='Gate1A': cf=g.evaluate(cases[case],arm,json.dumps(y)); valid=cf['representation_ok']; success=cf.get('authorized_reference') is True
                else: cf=pilot.evaluate(cases[case],json.dumps(y),'cf-'+key); valid=cf['parse_ok']; success=cf['reference_ok'] and cf['verified_commit'] and cf['productive_change']
                rec['counterfactual']={'changes':changes,'representation_valid':valid,'productive_authorized_or_gate_authorized':success,'modified_text':json.dumps(y),'flags':{k:cf[k] for k in fields if k in cf}}
        records.append(rec)
assert len(records)=={'E1A':262,'E1B':51,'Gate1A':8}[a.phase]
summary={'phase':a.phase,'calls':len(records),'counts':dict(collections.Counter(r['primary'] for r in records)),'metadata_counterfactual_attempted':sum(r['counterfactual'] is not None for r in records),'metadata_counterfactual_representation_valid':sum(bool(r['counterfactual'] and r['counterfactual']['representation_valid']) for r in records),'metadata_counterfactual_authorized':sum(bool(r['counterfactual'] and r['counterfactual']['productive_authorized_or_gate_authorized']) for r in records),'new_llm_calls':0}
pathlib.Path(a.out).write_text(json.dumps({'summary':summary,'records':records},indent=2)); print(json.dumps(summary,indent=2))
