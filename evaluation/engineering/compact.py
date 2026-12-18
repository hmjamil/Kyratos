"""E1C candidate representations. Model output never establishes authority.
Exact lossless field projection within the typed R5 fragment (IDs, provenance
and certification are deliberately not model-supplied). No natural-language
soundness is claimed. JSON arrays are positional, verbose objects are named.
"""
import json, hashlib, math
from dataclasses import dataclass
from pcai.model import *
from pcai.engine import AuthorizationEngine

CODES=dict(AH='AddH',S='Strengthen',R='Relax',DH='DropH',X='Replace',AP='AddP',DP='DropP',SO='Soften',K='KeepH')
REVERSE={v:k for k,v in CODES.items()}
CONS={'AH','S','R','X'}; PREF={'AP','SO'}; ADD={'AH','AP'}
ENGINE=AuthorizationEngine()

def canonical(x): return json.dumps(x,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False)
def digest(x): return hashlib.sha256(canonical(x).encode()).hexdigest()
def require(ok,msg):
    if not ok: raise ValueError(msg)
def keys(x,expected): require(type(x) is dict and set(x)==set(expected),'Unexpected/missing fields')
def strict_json(text):
    def pairs(xs):
        d={}
        for k,v in xs:
            require(k not in d,'Duplicate JSON key'); d[k]=v
        return d
    def bad(v): raise ValueError('Nonfinite JSON number: '+v)
    return json.loads(text,object_pairs_hook=pairs,parse_constant=bad)

def check_value(v,t):
    require(t in ('real','bool','string'),'Unsupported schema type')
    ok=(type(v) is bool if t=='bool' else type(v) is str if t=='string' else type(v) in (int,float) and math.isfinite(v) and abs(v)<=2**53)
    require(ok,'Attribute value violates schema')

def payload(code,p,schema):
    if code in CONS|PREF:
        require(type(p) is list and len(p)==3,'Payload requires [attribute,operator/direction,value]')
        a,o,v=p; require(type(a) is str and a in schema,'Unknown attribute')
        t=schema[a]
        if code in CONS:
            check_value(v,t); require(o in (('==','!=','<','<=','>','>=') if t=='real' else ('==','!=')),'Invalid predicate operator')
            return Constraint(a,o,v)
        require(o in ('minimize','maximize','prefer_true','prefer_value'),'Invalid preference')
        if o in ('minimize','maximize'): require(t=='real' and v is None,'Numeric preference requires null payload')
        elif o=='prefer_true': require(t=='bool' and v is None,'Boolean preference requires null payload')
        else: check_value(v,t)
        return Preference(a,o,v)
    require(p is None,'Unexpected payload'); return None

def pack_payload(p):
    if isinstance(p,Constraint): return [p.attr,p.op,p.value]
    if isinstance(p,Preference): return [p.attr,p.direction,p.value]
    require(p is None,'Unsupported payload'); return None

def target_version(code,target,state):
    if code in ADD: require(target is None,'Addition target must be null'); return None
    obs=state.prefs if code=='DP' else state.hard
    require(type(target) is str and target in obs,'Unknown target'); return obs[target].version

def validate_state(state,schema):
    require(ENGINE.state_well_formed(state),'Malformed state')
    require(type(schema) is dict and all(type(k) is str and k and v in ('real','bool','string') for k,v in schema.items()),'Invalid schema')
    for ob in state.hard.values(): payload('AH',pack_payload(ob.constraint),schema)
    for ob in state.prefs.values(): payload('AP',pack_payload(ob.preference),schema)

def effect_key(desc,state,schema):
    require(type(desc) is list and len(desc)==3,'Effect descriptor must be [op,target,payload]')
    code,t,p=desc; require(type(code) is str and code in CODES,'Unknown effect')
    target_version(code,t,state)
    if code in ADD: p=payload(code,p,schema)
    else: require(p is None,'Targeted effect is operation and target, not a bound'); p=None
    return semantic_effect_key(ActionKind(CODES[code]),t,p)

def effect_descriptor(k):
    kind,rest=k.split(':',1); code=REVERSE[kind]
    if code in ADD:
        p=json.loads(rest); return [code,None,[p['attr'],p['op' if code=='AH' else 'direction'],p.get('value')]]
    return [code,rest,None]

def decode_formula(f,state,schema,depth=0):
    require(depth<32,'Formula nesting exceeds admitted limit')
    if f is True: return Formula.true()
    require(type(f) is list and len(f)>=2,'Formula must be true or [operator,...]')
    op=f[0]; require(type(op) is str and op in ('V','NOT','AND','OR','XOR','IMPLIES'),'Unknown formula operator')
    if op=='V': require(len(f)==2,'V arity'); return Formula.var(effect_key(f[1],state,schema))
    if op=='NOT': require(len(f)==2,'NOT arity')
    elif op=='IMPLIES': require(len(f)==3,'IMPLIES arity')
    else: require(len(f)>=3,'N-ary formula needs >=2 operands')
    return Formula(FormulaOp(op),tuple(decode_formula(x,state,schema,depth+1) for x in f[1:]))

def encode_formula(f):
    if f.op==FormulaOp.TRUE: return True
    if f.op==FormulaOp.VAR: return ['V',effect_descriptor(f.args[0])]
    return [f.op.value,*[encode_formula(a) for a in f.args]]

def compact_to_verbose(obj):
    keys(obj,('d','f')); require(type(obj['d']) is list,'Directives must be array')
    def d(x):
        require(type(x) is list and len(x)==5,'Directive arity')
        c,t,p,m,r=x
        require(type(c) is str and c in CODES and m in ('E','B') and r in ('M','O'),'Bad directive')
        pp=None
        if p is not None:
            require(type(p) is list and len(p)==3,'Payload arity')
            pp={'attribute':p[0],'operator_or_direction':p[1],'value':p[2]}
        return {'operation':CODES[c],'target':t,'payload':pp,'mode':'exact' if m=='E' else 'bounded','required':r=='M'}
    def f(x):
        if x is True: return {'op':'TRUE','args':[]}
        require(type(x) is list and len(x)>=2,'Malformed formula')
        if x[0]=='V':
            require(len(x)==2 and type(x[1]) is list and len(x[1])==3,'Malformed effect')
            c,t,p=x[1]; return {'op':'VAR','args':[{'operation':CODES[c],'target':t,'payload':None if p is None else {'attribute':p[0],'operator_or_direction':p[1],'value':p[2]}}]}
        return {'op':x[0],'args':[f(y) for y in x[1:]]}
    return {'directives':[d(x) for x in obj['d']],'composition':f(obj['f'])}

def verbose_to_compact(obj):
    keys(obj,('directives','composition')); require(type(obj['directives']) is list,'Directives must be array')
    def pp(p):
        if p is None: return None
        keys(p,('attribute','operator_or_direction','value')); return [p['attribute'],p['operator_or_direction'],p['value']]
    def d(x):
        keys(x,('operation','target','payload','mode','required'))
        require(x['operation'] in REVERSE and x['mode'] in ('exact','bounded') and type(x['required']) is bool,'Malformed directive')
        return [REVERSE[x['operation']],x['target'],pp(x['payload']),'E' if x['mode']=='exact' else 'B','M' if x['required'] else 'O']
    def f(x):
        keys(x,('op','args')); a=x['args']; require(type(a) is list,'Formula args must be list')
        if x['op']=='TRUE': require(not a,'TRUE arity'); return True
        if x['op']=='VAR':
            require(len(a)==1,'VAR arity'); e=a[0]; keys(e,('operation','target','payload')); return ['V',[REVERSE[e['operation']],e['target'],pp(e['payload'])]]
        return [x['op'],*[f(y) for y in a]]
    return {'d':[d(x) for x in obj['directives']],'f':f(obj['composition'])}

@dataclass(frozen=True)
class Draft:
    state_hash:str
    schema_hash:str
    encoded:str  # immutable canonical JSON, never a CapabilityContract
    @property
    def fingerprint(self): return digest([self.state_hash,self.schema_hash,self.encoded])

def parse_candidate(obj,state,schema,representation='compact'):
    validate_state(state,schema)
    require(representation in ('compact','verbose'),'Unknown representation')
    if representation=='verbose': obj=verbose_to_compact(obj)
    keys(obj,('d','f')); require(type(obj['d']) is list and len(obj['d'])<=64,'Directive limit')
    normalized=[]
    for item in obj['d']:
        require(type(item) is list and len(item)==5,'Directive arity')
        c,t,p,m,r=item
        require(type(c) is str and c in CODES and m in ('E','B') and r in ('M','O'),'Unknown directive, mode or modality')
        require(m=='E' or c=='R','Only relaxation may be bounded')
        v=target_version(c,t,state); p=payload(c,p,schema)
        normalized.append([c,t,pack_payload(p),m,r])
    formula=decode_formula(obj['f'],state,schema)
    return Draft(digest(state.to_dict()),digest(schema),canonical({'d':normalized,'f':encode_formula(formula)}))

def encode_contract(contract,state,schema):
    require(all(k==c.cid and ENGINE.capability_admissible(state,c) for k,c in contract.capabilities.items()),'Inadmissible source contract')
    obj={'d':[[REVERSE[c.kind.value],c.target,pack_payload(c.payload),'E' if c.mode==Mode.EXACT else 'B','M' if c.mandatory else 'O'] for c in contract.capabilities.values()], 'f':encode_formula(contract.formula)}
    return strict_json(parse_candidate(obj,state,schema).encoded)

def _materialize(draft,state,schema,utterance,turn,status):
    """Trusted host/evaluation-only primitive; never expose to model as a tool."""
    require(type(draft) is Draft and draft.state_hash==digest(state.to_dict()) and draft.schema_hash==digest(schema),'Draft/state/schema mismatch')
    # Revalidate serialized content; manually fabricated Draft cannot bypass typing.
    validated=parse_candidate(strict_json(draft.encoded),state,schema)
    require(validated==draft,'Noncanonical draft')
    x=strict_json(draft.encoded); caps={}
    for i,(c,t,p,m,r) in enumerate(x['d']):
        cid=f'cap_{i:03d}'; caps[cid]=Capability(cid,state.sid,ActionKind(CODES[c]),t,target_version(c,t,state),payload(c,p,schema),Mode.EXACT if m=='E' else Mode.BOUNDED,r=='M',status,turn,None,state.epoch)
    return CapabilityContract(caps,decode_formula(x['f'],state,schema),utterance,turn)

def offline_probe_contract(draft,state,schema):
    """Counterfactual interpretation scoring only. No issuance/commit authority."""
    return _materialize(draft,state,schema,'OFFLINE UNCONFIRMED PROBE',None,Status.EXPLICIT)
