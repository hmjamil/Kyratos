"""Eight development-only calls, never held-out inference. No paid APIs.
Preflight checks loadability, actual constrained output, budget, and throughput.
The model may fail; such outputs are retained, not repaired or silently retried.
"""
import argparse, json, os, pathlib, statistics, sys, time, traceback
from compact import *
from pcai.model import QueryState,CapabilityContract,Action
from pcai.engine import AuthorizationEngine
import pilot
ROOT=pathlib.Path(__file__).parent
SCHEMA={'price':'real','city':'string','parking':'bool','wifi':'bool','distance':'real','rating':'real'}
DEV=[('BR-000','A'),('AH-000','B'),('XO-000','compact'),('CO-000','verbose')]
# Generic JSON-only grammar, not semantic authorization or a schema guarantee.
GRAMMAR=r'''root ::= ws obj ws
obj ::= "{" ws (string ws ":" ws val (ws "," ws string ws ":" ws val)*)? ws "}"
arr ::= "[" ws (val (ws "," ws val)*)? ws "]"
val ::= obj | arr | string | num | "true" | "false" | "null"
string ::= "\"" ([^"\\\x00-\x1f] | "\\" (["\\/bfnrt] | "u" [0-9a-fA-F] [0-9a-fA-F] [0-9a-fA-F] [0-9a-fA-F]))* "\""
num ::= "-"? ("0" | [1-9] [0-9]*) ("." [0-9]+)? ([eE] [+-]? [0-9]+)?
ws ::= [ \t\n\r]*
'''
CINSTR='''Return one JSON object with keys d (array of directives) and f (composition formula). Each directive is [operation,target,payload,mode,modality]. Codes: AH AddH, S Strengthen, R Relax, DH DropH, X Replace, AP AddP, DP DropP, SO Soften, K KeepH. Target is an active obligation ID or null for additions. Payload for AH,S,R,X is [attribute,comparison,value]; for AP,SO [attribute,direction,value]; for DH,DP,K null. Preference directions minimize,maximize,prefer_true,prefer_value (null value except prefer_value). Mode E exact or B bounded (only R); modality M mandatory or O optional. Formula true for no joint restriction; ["V",[operation,target,payload]] is a semantic effect, with payload only for additions; targeted effects use null payload. Use ["NOT",formula], ["AND",formula,formula,...], ["OR",...], ["XOR",...] exactly one, ["IMPLIES",left,right]. KeepH means successor retains equal-or-stronger obligation. No status, IDs for permissions, epochs, or self-approval. Output is an untrusted candidate, not a certified contract.'''
VINSTR='''Return one JSON object with directives (array) and composition (formula object). Each directive has keys operation (AddH,Strengthen,Relax,DropH,Replace,AddP,DropP,Soften,KeepH), target (active obligation ID, or null for additions), payload (null for DropH,DropP,KeepH, otherwise object with attribute,operator_or_direction,value), mode (exact/bounded; bounded only for Relax), required (boolean). Preference directions minimize,maximize,prefer_true,prefer_value (null value except prefer_value). Formula {"op":"TRUE","args":[]} for no joint restriction, {"op":"VAR","args":[{"operation":...,"target":...,"payload":...}]} for semantic effect; payload only for additions, otherwise null. Other op values NOT,AND,OR,XOR (exactly one),IMPLIES with formula objects as args. KeepH means successor retains equal-or-stronger obligation. No permission IDs, epochs or self-approval. Output is an untrusted candidate, not a certified contract.'''

def load_cases(): return {r['id']:r for r in map(json.loads,(ROOT/'data/authorization_benchmark.jsonl').read_text().splitlines()) if r['id'] in {c for c,a in DEV}}
def prompt(row,arm,model):
    s=QueryState.from_dict(row['state']); k=CapabilityContract.from_dict(row['contract'])
    context={'state':s.to_dict(),'schema':SCHEMA,'utterance':row['utterance']}
    if arm in ('A','B'):
        # Development-only output shape; candidate universe is not the held-out corpus.
        sysmsg='Return JSON {"batch":[actions]} or {"clarify":"question"}. Each action has kind, target, version, payload. kind is AddH, Strengthen, Relax, DropH, Replace, AddP, DropP, Soften, KeepH. Addition target/version null. Constraint payload {"type":"constraint","attr":...,"op":...,"value":...}; preference payload {"type":"preference","attr":...,"direction":...,"value":...}; drop/keep payload null. Preserve all unauthorized obligations. Return JSON only.'
        if arm=='B': context['certified_contract']=encode_contract(k,s,SCHEMA); sysmsg+=' Use the certified compact contract as input, not as output. Codes in that contract: AH AddH, S Strengthen, R Relax, DH DropH, X Replace, AP AddP, DP DropP, SO Soften, K KeepH. Directive fields are operation, target, payload, E exact/B bounded, M mandatory/O optional. Formula true or V/NOT/AND/OR/XOR/IMPLIES over semantic effects. Return the action-batch object specified above, not a contract.'
    else: sysmsg=CINSTR if arm=='compact' else VINSTR
    return sysmsg,canonical(context)+ ('\n/no_think' if model['label']=='qwen3_8b' else '')

def evaluate(row,arm,text):
    s=QueryState.from_dict(row['state']); k=CapabilityContract.from_dict(row['contract']); result={'json_ok':False,'representation_ok':False,'authorized_reference':None}
    try:
        x=strict_json(text); result['json_ok']=True
        if arm in ('compact','verbose'):
            d=parse_candidate(x,s,SCHEMA,arm); result['representation_ok']=True
            result['reference_encoding_equal']=d==parse_candidate(encode_contract(k,s,SCHEMA),s,SCHEMA)
            # No model output is issued or committed. Compare only fixed development probes.
            kk=offline_probe_contract(d,s,SCHEMA); E=AuthorizationEngine(); over=under=0
            for bs in [row['canonical_batch'],*row['fault_batches'].values()]:
                b=[Action.from_dict(a) for a in bs]; gold=E.is_authorized(s,k,b); got=E.is_authorized(s,kk,b); over+=got and not gold; under+=gold and not got
            result.update(overauthorization_probes=over,underauthorization_probes=under)
        elif type(x) is dict and set(x)=={'clarify'} and isinstance(x['clarify'],str): result.update(representation_ok=True,clarification=True)
        else:
            keys(x,('batch',)); require(type(x['batch']) is list,'batch must be a list'); b=[]
            for a in x['batch']:
                keys(a,('kind','target','version','payload')); aa=Action.from_dict(a); require(AuthorizationEngine().action_well_typed(s,aa),'Ill-typed action'); payload(REVERSE[aa.kind.value],pack_payload(aa.payload),SCHEMA); b.append(aa)
            result['representation_ok']=True; result['authorized_reference']=AuthorizationEngine().is_authorized(s,k,b)
    except (ValueError,TypeError,KeyError,OverflowError,AttributeError,RecursionError) as ex: result['error']=f'{type(ex).__name__}: {ex}'
    return result

def summarize(out):
    out=pathlib.Path(out); records=[json.loads(p.read_text()) for p in sorted((out/'calls').glob('*.json'))] if (out/'calls').exists() else []
    ok=[r for r in records if r.get('status')=='ok']; groups={}
    for r in ok: groups.setdefault(r['model']['label'],[]).append(r)
    by={m:{'completed':len(rs),'median_seconds':statistics.median(r['seconds'] for r in rs),'max_seconds':max(r['seconds'] for r in rs),'json_ok':sum(r['evaluation']['json_ok'] for r in rs),'representation_ok':sum(r['evaluation']['representation_ok'] for r in rs),'truncated':sum(r['finish_reason']=='length' for r in rs)} for m,rs in groups.items()}
    report={'stage':'DEVELOPMENT_ONLY','calls_completed':len(ok),'expected':8,'complete':len(ok)==8,'model_summary':by,'new_confirmatory_calls':0,'gate':'HOLD — independent case authorship and adjudication still required'}
    if len(ok)==8 and len(by)==2:
        report['projected_288_inference_hours']=sum(144*statistics.mean(r['seconds'] for r in rs) for rs in groups.values())/3600
        report['projection_note']='Very rough development estimate; excludes loading/compilation and harder held-out contexts.'
    pilot.write_json(out/'summary.json',report); return report

def run(out,session):
    from local_backend import install,resolve_config,LocalGenerator
    out=pathlib.Path(out); out.mkdir(parents=True,exist_ok=True); calls=out/'calls'; calls.mkdir(exist_ok=True)
    rows=load_cases(); require(len(rows)==4,'Missing development fixtures')
    if len(list(calls.glob('*.json')))==8 and summarize(out)['complete']:
        cfg=json.loads((out/'resolved_models.json').read_text())
        require(len(cfg)==2,'Missing frozen model metadata')
        for m in cfg:
            for case,arm in DEV:
                system,user=prompt(rows[case],arm,m); fp=digest([m,system,user,GRAMMAR]); old=json.loads((calls/f'{m["label"]}__{case}__{arm}.json').read_text()); require(old['fingerprint']==fp and old['status']=='ok','Checkpoint mismatch')
        return
    os.environ['PIP_CACHE_DIR']=str(out/'pip_cache'); os.environ['HF_HUB_DISABLE_IMPLICIT_TOKEN']='1'
    gpu=install(True,out/'logs'/session); cfg=resolve_config(ROOT,out)
    from llama_cpp import LlamaGrammar
    LlamaGrammar.from_string(GRAMMAR,verbose=False)
    gen=LocalGenerator(out/'weights',gpu,log_dir=out/'logs'/session)
    try:
        for m in cfg:
            for case,arm in DEV:
                system,user=prompt(rows[case],arm,m); fp=digest([m,system,user,GRAMMAR]); path=calls/f'{m["label"]}__{case}__{arm}.json'
                if path.exists():
                    old=json.loads(path.read_text()); require(old['fingerprint']==fp,'Checkpoint configuration mismatch')
                    if old['status']=='ok': continue
                if gen.current!=m['label']: gen.load(m)
                start=time.perf_counter(); grammar=LlamaGrammar.from_string(GRAMMAR,verbose=False)
                raw=gen.llm.create_chat_completion(messages=[{'role':'system','content':system},{'role':'user','content':user}],max_tokens=m['max_output_tokens'],temperature=m['temperature'],seed=m['seed'],grammar=grammar)
                secs=time.perf_counter()-start; c=raw['choices'][0]; text=c['message'].get('content') or ''
                rec={'status':'ok','stage':'DEVELOPMENT_ONLY','case':case,'arm':arm,'model':m,'fingerprint':fp,'system':system,'user':user,'grammar':GRAMMAR,'text':text,'raw':raw,'seconds':secs,'finish_reason':c.get('finish_reason'),'evaluation':evaluate(rows[case],arm,text),'timestamp':pilot.now(),'threads':gen.threads,'gpu_offload_requested':gen.use_gpu,'chat_template_sha256':digest(gen.llm.metadata.get('tokenizer.chat_template',''))}
                pilot.write_json(path,rec); print(m['label'],case,arm,round(secs,1),'s',rec['evaluation'],flush=True); summarize(out)
    finally: gen.close()

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--out',required=True); p.add_argument('--session',default='local'); p.add_argument('--summary-only',action='store_true'); a=p.parse_args(); out=pathlib.Path(a.out)
    try:
        if not a.summary_only: run(out,a.session)
    except Exception:
        out.mkdir(parents=True,exist_ok=True); pilot.write_json(out/f'error_{a.session}.json',{'traceback':traceback.format_exc()}); traceback.print_exc(); sys.exit(1)
    finally: print(json.dumps(summarize(out),indent=2),flush=True)
