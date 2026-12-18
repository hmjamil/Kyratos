"""Finite exact synthesis and isolated SQLite evaluation; no live database writes.
Candidate universe is supplied and frozen externally, including multiplicities.
Optimization uses an explicit lexicographic objective, never an inferred goal.
"""
import itertools, sqlite3, time, math
from fractions import Fraction
from compact import validate_state,check_value,canonical,require,payload,pack_payload,REVERSE
from pcai.model import Action, Acceptance
from pcai.engine import AuthorizationEngine
ENGINE=AuthorizationEngine()
MAX_CANDIDATES=16

def q(s): return '"'+s.replace('"','""')+'"'

class Fixture:
    def __init__(self,schema,rows):
        self.schema=dict(schema); self.rows=[dict(r) for r in rows]
        require('row_id' not in schema and all(type(k) is str and k for k in schema),'Invalid schema')
        require(len({k.casefold() for k in schema}|{'row_id'})==len(schema)+1,'SQL column name collision')
        self.db=sqlite3.connect(':memory:'); types={'real':'REAL','bool':'INTEGER','string':'TEXT'}
        self.db.execute('CREATE TABLE records (row_id INTEGER PRIMARY KEY,'+','.join(q(k)+' '+types[v]+' NOT NULL' for k,v in schema.items())+')')
        for i,r in enumerate(self.rows):
            require(set(r)==set(schema),'Row/schema mismatch')
            for a,t in schema.items(): check_value(r[a],t)
            self.db.execute('INSERT INTO records VALUES ('+','.join('?' for _ in range(len(schema)+1))+')',[i,*[r[a] for a in schema]])
    def select(self,state):
        validate_state(state,self.schema); clauses=[]; values=[]
        for o in state.hard.values():
            p=o.constraint; clauses.append(q(p.attr)+' '+{'==':'=','!=':'<>','<':'<','<=':'<=','>':'>','>=':'>='}[p.op]+' ?'); values.append(p.value)
        sql='SELECT row_id FROM records'+(' WHERE '+' AND '.join(clauses) if clauses else '')+' ORDER BY row_id'
        return [r[0] for r in self.db.execute(sql,values)]
    def close(self): self.db.close()

# Objective components: explicit ordered list to minimize. No default task utility.
def score(state,batch,successor,ids,objective):
    out=[]
    for o in objective:
        require(type(o) is dict and 'metric' in o,'Invalid objective')
        m=o['metric']
        if m=='edit_count': require(set(o)=={'metric'},'Unexpected objective field'); out.append(len(batch))
        elif m=='max_rows': require(set(o)=={'metric'},'Unexpected objective field'); out.append(-len(ids))
        elif m=='min_bound_change':
            require(set(o)=={'metric','target'},'Target required'); t=o['target']; require(t in state.hard and t in successor.hard,'Bound objective needs persistent target')
            a,b=state.hard[t].constraint,successor.hard[t].constraint
            require(a.attr==b.attr and a.op==b.op and a.op in ('<','<=','>','>=') and type(a.value) in (int,float) and type(b.value) in (int,float),'Bound change needs comparable numeric predicates')
            out.append(abs(Fraction(b.value)-Fraction(a.value)))
        else: raise ValueError('Unsupported objective: '+str(m))
    return tuple(out)

def solve(state,contract,universe,fixture,objective,*,min_rows=0,required_productive=False,max_candidates=MAX_CANDIDATES):
    """Return exact optimum over indexed subsets in fixed order. This does not
    enumerate permutations or unbounded predicates. R5 action order fixed by
    supplied candidate order (new IDs may vary otherwise). Distinct positions
    may contain identical actions. Resource rejection is NOT infeasibility."""
    validate_state(state,fixture.schema); require(type(min_rows) is int and min_rows>=0,'min_rows'); require(type(required_productive) is bool,'required_productive'); require(type(objective) is list,'objective')
    require(all(k==c.cid and ENGINE.capability_admissible(state,c) for k,c in contract.capabilities.items()),'Inadmissible certified contract')
    for c in contract.capabilities.values(): payload(REVERSE[c.kind.value],pack_payload(c.payload),fixture.schema)
    require(len(universe)<=min(max_candidates,MAX_CANDIDATES),'RESOURCE_LIMIT: candidate universe too large; no completeness claim')
    for a in universe:
        require(isinstance(a,Action) and ENGINE.action_well_typed(state,a),'Invalid candidate'); payload(REVERSE[a.kind.value],pack_payload(a.payload),fixture.schema)
    n=len(universe); best=None; checked=authorized=feasible=0; start=time.perf_counter()
    for bits in range(1<<n):
        idx=tuple(i for i in range(n) if bits>>i&1); batch=[universe[i] for i in idx]; checked+=1
        r=ENGINE.check(state,contract,batch,nonce='finite-'+str(bits))
        if not isinstance(r,Acceptance): continue
        authorized+=1; ids=fixture.select(r.successor)
        if len(ids)<min_rows or (required_productive and not any(a.kind.value!='KeepH' for a in batch)): continue
        value=score(state,batch,r.successor,ids,objective); feasible+=1
        # deterministic tie breaking: indexed subset order
        key=(value,idx)
        if best is None or key<best[0]: best=(key,r,ids)
    summary={'candidate_count':n,'subsets_checked':checked,'authorized':authorized,'objective_feasible':feasible,'elapsed_ms':(time.perf_counter()-start)*1000,'scope':'fixed-order indexed subsets only'}
    if best is None: return {**summary,'status':'NO_FINITE_SOLUTION'}
    key,r,ids=best; require(ENGINE.verify_certificate(state,contract,r.certificate),'Internal certificate verification failed')
    return {**summary,'status':'OPTIMAL_FINITE','indices':list(key[1]),'score':[int(v) if isinstance(v,Fraction) and v.denominator==1 else str(v) if isinstance(v,Fraction) else v for v in key[0]],'rows':ids,'receipt':r.to_dict()}
