from fractions import Fraction
import pytest
from pcai.model import QueryState, HardObligation, Constraint, Action, ActionKind
from compact import parse_candidate,offline_probe_contract
from synthesis import Fixture,solve,score

@pytest.mark.parametrize('initial,endpoint,interior',[(2**53,0,0.25),(2**53,0,0.5),(2**52,0,0.125),(2**53,-1,-0.75)])
def test_exact_large_bound(initial,endpoint,interior):
    s=QueryState('exact',hard={'i':HardObligation('i',0,Constraint('x','>=',initial))})
    schema={'x':'real'}
    k=offline_probe_contract(parse_candidate({'d':[['R','i',['x','>=',endpoint],'B','M']], 'f':True},s,schema),s,schema)
    u=[Action(ActionKind.RELAX,'i',0,Constraint('x','>=',v)) for v in (endpoint,interior)]
    f=Fixture(schema,[{'x':initial}]); obj=[{'metric':'min_bound_change','target':'i'}]
    try:
        r=solve(s,k,u,f,obj,min_rows=1,required_productive=True)
        assert r['status']=='OPTIMAL_FINITE' and r['indices']==[1]
        assert Fraction(r['score'][0])==Fraction(initial)-Fraction(interior)
        assert solve(s,k,list(reversed(u)),f,obj,min_rows=1,required_productive=True)['indices']==[0]
    finally: f.close()

def test_exact_tie_order():
    s=QueryState('tie',hard={'i':HardObligation('i',0,Constraint('x','>=',10))}); schema={'x':'real'}
    k=offline_probe_contract(parse_candidate({'d':[['R','i',['x','>=',0],'B','M']], 'f':True},s,schema),s,schema)
    a=Action(ActionKind.RELAX,'i',0,Constraint('x','>=',0.25)); f=Fixture(schema,[{'x':1}])
    try: assert solve(s,k,[a,a],f,[{'metric':'min_bound_change','target':'i'}],min_rows=1)['indices']==[0]
    finally: f.close()
