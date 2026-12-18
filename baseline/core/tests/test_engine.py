import copy
import threading

from pcai import *


def base_state():
    return QueryState(
        "s0",
        hard={
            "price": HardObligation("price", 0, Constraint("price", "<=", 150)),
            "parking": HardObligation("parking", 0, Constraint("parking", "==", True)),
        },
    )


def mkcap(cid, s, kind, target=None, version=None, payload=None, mode=Mode.EXACT, mandatory=False):
    return Capability(cid, s.sid, kind, target, version, payload, mode, mandatory, Status.EXPLICIT, state_epoch=s.epoch)


def test_bounded_relaxation_inside_and_outside_envelope():
    e = AuthorizationEngine(); s = base_state()
    k = mkcap("k", s, ActionKind.RELAX, "price", 0, Constraint("price", "<=", 200), Mode.BOUNDED, True)
    c = CapabilityContract({"k": k}, Formula.var(k.effect_key()))
    assert e.is_authorized(s, c, [Action(ActionKind.RELAX, "price", 0, Constraint("price", "<=", 175))])
    assert not e.is_authorized(s, c, [Action(ActionKind.RELAX, "price", 0, Constraint("price", "<=", 225))])


def test_target_binding():
    e = AuthorizationEngine(); s = base_state()
    k = mkcap("k", s, ActionKind.DROP_H, "parking", 0, None, mandatory=True)
    c = CapabilityContract({"k": k}, Formula.var(k.effect_key()))
    assert not e.is_authorized(s, c, [Action(ActionKind.DROP_H, "price", 0)])


def test_xor_composition_blocks_joint_use():
    e = AuthorizationEngine(); s = base_state()
    kr = mkcap("kr", s, ActionKind.RELAX, "price", 0, Constraint("price", "<=", 200))
    kd = mkcap("kd", s, ActionKind.DROP_H, "parking", 0, None)
    contract = CapabilityContract({"kr": kr, "kd": kd}, Formula.Xor(Formula.var(kr.effect_key()), Formula.var(kd.effect_key())))
    both = [Action(ActionKind.RELAX, "price", 0, Constraint("price", "<=", 200)), Action(ActionKind.DROP_H, "parking", 0)]
    assert not e.is_authorized(s, contract, both)
    assert e.is_authorized(s, contract, both[:1])
    assert e.is_authorized(s, contract, both[1:])


def test_one_action_realizes_duplicate_mandatory_directives():
    e = AuthorizationEngine(); s = base_state()
    payload = Constraint("price", "<=", 180)
    k1 = mkcap("k1", s, ActionKind.RELAX, "price", 0, payload, mandatory=True)
    k2 = mkcap("k2", s, ActionKind.RELAX, "price", 0, payload, mandatory=True)
    contract = CapabilityContract({"k1": k1, "k2": k2}, Formula.Or(Formula.var(k1.effect_key()), Formula.var(k2.effect_key())))
    b = [Action(ActionKind.RELAX, "price", 0, payload)]
    r = e.check(s, contract, b, nonce="n")
    assert isinstance(r, Acceptance)
    assert set(r.certificate.mandatory_realization) == {"k1", "k2"}
    assert r.certificate.mandatory_realization["k1"] == [0]
    assert r.certificate.mandatory_realization["k2"] == [0]


def test_outcome_based_preservation_without_keep_noop():
    e = AuthorizationEngine(); s = base_state()
    kr = mkcap("kr", s, ActionKind.RELAX, "price", 0, Constraint("price", "<=", 180), mandatory=True)
    kp = mkcap("kp", s, ActionKind.KEEP_H, "parking", 0, None, mandatory=True)
    c = CapabilityContract({"kr": kr, "kp": kp}, Formula.And(Formula.var(kr.effect_key()), Formula.var(kp.effect_key())))
    b = [Action(ActionKind.RELAX, "price", 0, Constraint("price", "<=", 180))]
    r = e.check(s, c, b, nonce="n")
    assert isinstance(r, Acceptance)
    assert r.certificate.mandatory_realization["kp"] == [-1]


def test_composition_is_over_semantic_effects_not_witness_ids():
    e = AuthorizationEngine(); s = base_state()
    # Two equivalent tokens can witness the same budget edit. A token-ID policy
    # could be evaded by selecting the alternate witness; effect-level XOR cannot.
    payload = Constraint("price", "<=", 200)
    k1 = mkcap("k1", s, ActionKind.RELAX, "price", 0, payload)
    k1b = mkcap("k1b", s, ActionKind.RELAX, "price", 0, payload)
    k2 = mkcap("k2", s, ActionKind.DROP_H, "parking", 0, None)
    psi = Formula.Xor(Formula.var(k1.effect_key()), Formula.var(k2.effect_key()))
    c = CapabilityContract({"k1": k1, "k1b": k1b, "k2": k2}, psi)
    both = [Action(ActionKind.RELAX, "price", 0, payload), Action(ActionKind.DROP_H, "parking", 0)]
    assert not e.is_authorized(s, c, both)

def test_certificate_tamper_fails():
    e = AuthorizationEngine(); s = base_state()
    k = mkcap("k", s, ActionKind.RELAX, "price", 0, Constraint("price", "<=", 200), mandatory=True)
    c = CapabilityContract({"k": k}, Formula.var(k.effect_key()))
    r = e.check(s, c, [Action(ActionKind.RELAX, "price", 0, Constraint("price", "<=", 200))], nonce="abc")
    assert isinstance(r, Acceptance)
    assert e.verify_certificate(s, c, r.certificate)
    bad = BatchCertificate.from_dict(r.certificate.to_dict())
    bad.primitive[0].checks["equivalent"] = False
    assert not e.verify_certificate(s, c, bad)


def test_atomic_rejection_leaves_store_unchanged():
    e = AuthorizationEngine(); s = base_state(); store = AuthoritativeStore(s)
    k = mkcap("k", s, ActionKind.RELAX, "price", 0, Constraint("price", "<=", 200), mandatory=True)
    c = CapabilityContract({"k": k}, Formula.var(k.effect_key()))
    before = store.state.to_dict()
    r = e.transact(store, c, [Action(ActionKind.RELAX, "price", 0, Constraint("price", "<=", 250))], nonce="n")
    assert isinstance(r, Rejection)
    assert store.state.to_dict() == before


def test_same_predecessor_receipts_single_commit():
    e = AuthorizationEngine(); s = base_state(); store = AuthoritativeStore(s)
    k = mkcap("k", s, ActionKind.RELAX, "price", 0, Constraint("price", "<=", 200))
    c = CapabilityContract({"k": k}, Formula.var(k.effect_key()))
    b = [Action(ActionKind.RELAX, "price", 0, Constraint("price", "<=", 200))]
    r1 = e.check(s, c, b, nonce="a"); r2 = e.check(s, c, b, nonce="b")
    assert isinstance(r1, Acceptance) and isinstance(r2, Acceptance)
    results = []
    barrier = threading.Barrier(2)
    def commit(r):
        barrier.wait()
        results.append(e.commit_cas(store, c, r))
    t1 = threading.Thread(target=commit, args=(r1,)); t2 = threading.Thread(target=commit, args=(r2,))
    t1.start(); t2.start(); t1.join(); t2.join()
    assert sorted(results) == [False, True]


def test_stale_capability_rejected_in_successor():
    e = AuthorizationEngine(); s = base_state(); store = AuthoritativeStore(s)
    k = mkcap("k", s, ActionKind.RELAX, "price", 0, Constraint("price", "<=", 200))
    c = CapabilityContract({"k": k}, Formula.var(k.effect_key()))
    b = [Action(ActionKind.RELAX, "price", 0, Constraint("price", "<=", 200))]
    r = e.transact(store, c, b, nonce="a")
    assert isinstance(r, Acceptance)
    stale = e.check(store.state, c, [Action(ActionKind.RELAX, "price", 1, Constraint("price", "<=", 210))], nonce="b")
    assert isinstance(stale, Rejection)


def test_preference_does_not_mutate_hard_feasibility_constraints():
    e = AuthorizationEngine(); s = base_state()
    p = Preference("distance", "minimize")
    k = mkcap("k", s, ActionKind.ADD_P, None, None, p, mandatory=True)
    c = CapabilityContract({"k": k}, Formula.var(k.effect_key()))
    r = e.check(s, c, [Action(ActionKind.ADD_P, payload=p)], nonce="n")
    assert isinstance(r, Acceptance)
    assert {k: v.constraint for k, v in s.hard.items()} == {k: v.constraint for k, v in r.successor.hard.items()}

def test_epoch_binding_blocks_replay_even_if_state_id_is_reused():
    e = AuthorizationEngine(); s = base_state(); store = AuthoritativeStore(s)
    k = mkcap("k", s, ActionKind.RELAX, "price", 0, Constraint("price", "<=", 220), Mode.BOUNDED)
    c = CapabilityContract({"k": k}, Formula.true())
    r = e.transact(store, c, [Action(ActionKind.RELAX, "price", 0, Constraint("price", "<=", 180))], nonce="epoch")
    assert isinstance(r, Acceptance)
    # Simulate accidental/adversarial reuse of the old provenance identifier.
    successor = store.state.clone(); successor.sid = s.sid
    stale = e.check(successor, c, [Action(ActionKind.RELAX, "price", 1, Constraint("price", "<=", 190))], nonce="later")
    assert isinstance(stale, Rejection)


def test_receipt_successor_substitution_rejected():
    e = AuthorizationEngine(); s = base_state(); store = AuthoritativeStore(s)
    k = mkcap("k", s, ActionKind.RELAX, "price", 0, Constraint("price", "<=", 200))
    c = CapabilityContract({"k": k}, Formula.true())
    r = e.check(s, c, [Action(ActionKind.RELAX, "price", 0, Constraint("price", "<=", 200))], nonce="tamper")
    assert isinstance(r, Acceptance)
    # Keep the valid certificate, substitute an unrelated successor.
    r.successor = r.successor.clone()
    r.successor.hard.pop("parking")
    assert not e.commit_cas(store, c, r)
    assert store.state.to_dict() == s.to_dict()


def test_addition_effect_numeric_representation():
    e = AuthorizationEngine(); s = base_state()
    k = mkcap("k", s, ActionKind.ADD_H, None, None, Constraint("distance", "<=", 1))
    c = CapabilityContract({"k": k}, Formula.Not(Formula.var(k.effect_key())))
    assert not e.is_authorized(s, c, [Action(ActionKind.ADD_H, payload=Constraint("distance", "<=", 1.0))])


def test_fresh_addition_does_not_overwrite_existing_obligation():
    e = AuthorizationEngine(); s = base_state()
    s.hard["h_1_1"] = HardObligation("h_1_1", 0, Constraint("parking", "==", True))
    k = mkcap("k", s, ActionKind.ADD_H, None, None, Constraint("distance", "<=", 1))
    r = e.check(s, CapabilityContract({"k": k}), [Action(ActionKind.ADD_H, payload=k.payload)])
    assert isinstance(r, Acceptance)
    assert r.successor.hard["h_1_1"] == s.hard["h_1_1"]
    assert len(r.successor.hard) == len(s.hard) + 1


def test_hall_deficiency_and_augmenting_path():
    e = AuthorizationEngine(); s = base_state()
    a = Constraint("distance", "<=", 1)
    k = mkcap("k", s, ActionKind.ADD_H, None, None, a)
    c = CapabilityContract({"k": k})
    b = [Action(ActionKind.ADD_H, payload=a), Action(ActionKind.ADD_H, payload=a)]
    assert isinstance(e.check(s,c,b), Rejection)
    k2 = mkcap("k2", s, ActionKind.ADD_H, None, None, a)
    c.capabilities["k2"] = k2
    assert isinstance(e.check(s,c,b), Acceptance)


def test_duplicate_capability_identity_rejected():
    e = AuthorizationEngine(); s = base_state()
    a = Constraint("distance", "<=", 1)
    k = mkcap("k", s, ActionKind.ADD_H, None, None, a)
    c = CapabilityContract({"k": k, "alias": k})
    assert isinstance(e.check(s,c,[Action(ActionKind.ADD_H, payload=a)]), Rejection)


def test_atomic_theory_excluded_points_and_boolean_equivalence():
    e = AuthorizationEngine(); t = e.env.theory
    assert t.stronger_or_equal(Constraint("x", "<", 1), Constraint("x", "!=", 1))
    assert not t.incomparable(Constraint("x", "<", 1), Constraint("x", "!=", 1))
    assert t.equivalent(Constraint("parking", "==", True), Constraint("parking", "!=", False))
    assert Action(ActionKind.ADD_H, payload=Constraint("parking", "==", True)).effect_key() == Action(ActionKind.ADD_H, payload=Constraint("parking", "!=", False)).effect_key()


def test_matching_against_exhaustive_small_graph_oracle():
    from itertools import permutations
    from pcai.engine import SupportEvidence
    class GraphEngine(AuthorizationEngine):
        def _candidate_witnesses(self, state, contract, action):
            return [(str(j), SupportEvidence('test', {})) for j in range(3)
                    if self.mask & (1 << (int(action.target)*3+j))]
    e = GraphEngine()
    b = [Action(ActionKind.KEEP_H, str(i), 0) for i in range(3)]
    for mask in range(512):
        e.mask = mask
        expected = any(all(mask & (1 << (i*3+p[i])) for i in range(3))
                       for p in permutations(range(3)))
        match, _ = e._find_witness_assignment(base_state(), CapabilityContract({}), b)
        assert (match is not None) == expected, mask
        if match is not None: assert len({x[0] for x in match}) == 3


def test_atomic_entailment_against_truth_partition():
    from itertools import product
    import operator
    ops = {'==': operator.eq, '!=': operator.ne, '<': operator.lt,
           '<=': operator.le, '>': operator.gt, '>=': operator.ge}
    t = AuthorizationEngine().env.theory
    predicates = [Constraint('x', op, x) for op,x in product(ops, [-1,0,1])]
    # All cut points and open intervals represented, including both tails.
    for a,b in product(predicates, repeat=2):
        expected = all(not ops[a.op](x,a.value) or ops[b.op](x,b.value)
                       for x in [-2,-1,-.5,0,.5,1,2])
        assert t.stronger_or_equal(a,b) == expected, (a,b)
    predicates = [Constraint('b', op, x) for op,x in product(['==','!='], [False,True])]
    for a,b in product(predicates, repeat=2):
        expected = all(not ops[a.op](x,a.value) or ops[b.op](x,b.value) for x in [False,True])
        assert t.stronger_or_equal(a,b) == expected
