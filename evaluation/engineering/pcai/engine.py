from __future__ import annotations

import copy
import hashlib
import json
import math
import threading
import uuid
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple, Union

from .model import (
    Acceptance,
    Action,
    ActionKind,
    BatchCertificate,
    Capability,
    CapabilityContract,
    Constraint,
    Formula,
    HardObligation,
    Mode,
    Preference,
    PreferenceObligation,
    PrimitiveCertificate,
    QueryState,
    Rejection,
    Status,
)
from .theory import Theory, AtomicConstraintTheory


DESTRUCTIVE = {ActionKind.RELAX, ActionKind.DROP_H, ActionKind.REPLACE, ActionKind.SOFTEN}
MUTATING_HARD = {ActionKind.STRENGTHEN, ActionKind.RELAX, ActionKind.DROP_H, ActionKind.REPLACE, ActionKind.SOFTEN}
MUTATING_PREF = {ActionKind.DROP_P}
EXACT_ONLY = {
    ActionKind.ADD_H,
    ActionKind.STRENGTHEN,
    ActionKind.DROP_H,
    ActionKind.REPLACE,
    ActionKind.ADD_P,
    ActionKind.DROP_P,
    ActionKind.SOFTEN,
    ActionKind.KEEP_H,
}


@dataclass(frozen=True)
class Policy:
    allowed_statuses: Tuple[Status, ...] = (Status.EXPLICIT, Status.CONFIRMED)


@dataclass(frozen=True)
class Environment:
    theory: Theory
    policy: Policy = Policy()


@dataclass
class AuthoritativeStore:
    state: QueryState

    def __init__(self, state: QueryState):
        self.state = state.clone()
        self._lock = threading.Lock()


@dataclass(frozen=True)
class SupportEvidence:
    rule: str
    checks: Dict[str, object]


class AuthorizationEngine:
    def __init__(self, theory: Optional[Theory] = None, policy: Optional[Policy] = None):
        self.env = Environment(theory=theory or AtomicConstraintTheory(), policy=policy or Policy())

    # ---------- serialization / digests ----------
    @staticmethod
    def _stable_json(obj: object) -> str:
        return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)

    def contract_digest(self, contract: CapabilityContract) -> str:
        return hashlib.sha256(self._stable_json(contract.to_dict()).encode()).hexdigest()

    def batch_digest(self, batch: Sequence[Action]) -> str:
        return hashlib.sha256(self._stable_json([a.to_dict() for a in batch]).encode()).hexdigest()

    def fresh_successor_sid(self, predecessor_sid: str, batch: Sequence[Action], nonce: str) -> str:
        raw = self._stable_json({"pred": predecessor_sid, "batch": [a.to_dict() for a in batch], "nonce": nonce})
        return "s_" + hashlib.sha256(raw.encode()).hexdigest()[:20]

    # ---------- well-formedness ----------
    @staticmethod
    def valid_constraint(c):
        if not isinstance(c, Constraint) or not isinstance(c.attr, str) or not c.attr:
            return False
        if type(c.value) in (str, bool): return c.op in ("==", "!=")
        return type(c.value) in (int, float) and (type(c.value) is int or math.isfinite(c.value)) and c.op in ("==", "!=", "<", "<=", ">", ">=")

    def capability_well_formed(self, cap: Capability) -> bool:
        if cap.status not in self.env.policy.allowed_statuses:
            return False
        if cap.kind in EXACT_ONLY and cap.mode != Mode.EXACT:
            return False
        if cap.mode == Mode.BOUNDED and cap.kind != ActionKind.RELAX:
            return False
        if cap.kind in {ActionKind.ADD_H, ActionKind.ADD_P}:
            if cap.target is not None or cap.version is not None:
                return False
        else:
            if cap.target is None or cap.version is None:
                return False
        if cap.kind in {ActionKind.ADD_H, ActionKind.STRENGTHEN, ActionKind.RELAX, ActionKind.REPLACE}:
            if not self.valid_constraint(cap.payload):
                return False
        if cap.kind in {ActionKind.ADD_P, ActionKind.SOFTEN}:
            if not isinstance(cap.payload, Preference):
                return False
        if cap.kind in {ActionKind.DROP_H, ActionKind.DROP_P, ActionKind.KEEP_H} and cap.payload is not None:
            return False
        return True

    def state_well_formed(self, state: QueryState) -> bool:
        if not state.sid or type(state.epoch) is not int or state.epoch < 0:
            return False
        for key, ob in state.hard.items():
            if key != ob.oid or ob.version < 0 or not self.valid_constraint(ob.constraint):
                return False
        for key, p in state.prefs.items():
            if key != p.pid or p.version < 0 or not isinstance(p.preference, Preference):
                return False
        if set(state.hard).intersection(state.prefs):
            return False
        return True

    def action_well_typed(self, state: QueryState, action: Action) -> bool:
        k = action.kind
        if k == ActionKind.ADD_H:
            return action.target is None and action.version is None and self.valid_constraint(action.payload)
        if k == ActionKind.ADD_P:
            return action.target is None and action.version is None and isinstance(action.payload, Preference)
        if k in {ActionKind.STRENGTHEN, ActionKind.RELAX, ActionKind.REPLACE}:
            return (
                action.target in state.hard
                and action.version == state.hard[action.target].version
                and self.valid_constraint(action.payload)
            )
        if k in {ActionKind.DROP_H, ActionKind.KEEP_H}:
            return action.target in state.hard and action.version == state.hard[action.target].version and action.payload is None
        if k == ActionKind.SOFTEN:
            return (
                action.target in state.hard
                and action.version == state.hard[action.target].version
                and isinstance(action.payload, Preference)
            )
        if k == ActionKind.DROP_P:
            return action.target in state.prefs and action.version == state.prefs[action.target].version and action.payload is None
        return False

    def capability_admissible(self, state: QueryState, cap: Capability) -> bool:
        if not self.capability_well_formed(cap):
            return False
        if cap.state_id != state.sid or cap.state_epoch != state.epoch:
            return False
        if cap.kind in {ActionKind.ADD_H, ActionKind.ADD_P}:
            return True
        if cap.kind == ActionKind.DROP_P:
            return cap.target in state.prefs and state.prefs[cap.target].version == cap.version
        return cap.target in state.hard and state.hard[cap.target].version == cap.version

    # ---------- primitive support ----------
    def support(self, state: QueryState, cap: Capability, action: Action) -> Optional[SupportEvidence]:
        T = self.env.theory
        if not self.capability_admissible(state, cap) or not self.action_well_typed(state, action):
            return None
        if cap.kind != action.kind:
            return None
        # Targeted capabilities are authority over one stable obligation/version,
        # not merely over an operation class.
        if action.kind not in {ActionKind.ADD_H, ActionKind.ADD_P}:
            if cap.target != action.target or cap.version != action.version:
                return None

        if action.kind == ActionKind.ADD_H:
            assert isinstance(action.payload, Constraint) and isinstance(cap.payload, Constraint)
            if T.equivalent(action.payload, cap.payload):
                return SupportEvidence("CAP-ADD", {"equivalent": True})
            return None

        if action.kind == ActionKind.STRENGTHEN:
            old = state.hard[action.target].constraint
            assert isinstance(action.payload, Constraint) and isinstance(cap.payload, Constraint)
            if T.equivalent(action.payload, cap.payload) and T.strictly_stronger(action.payload, old):
                return SupportEvidence("CAP-STR", {"equivalent": True, "strictly_stronger": True})
            return None

        if action.kind == ActionKind.RELAX:
            old = state.hard[action.target].constraint
            assert isinstance(action.payload, Constraint) and isinstance(cap.payload, Constraint)
            if cap.mode == Mode.EXACT:
                if T.equivalent(action.payload, cap.payload) and T.strictly_stronger(old, action.payload):
                    return SupportEvidence("CAP-RELAX-E", {"equivalent": True, "strict_relaxation": True})
                return None
            if cap.mode == Mode.BOUNDED:
                # old \sqsubset action \sqsubseteq boundary
                if T.strictly_stronger(old, action.payload) and T.stronger_or_equal(action.payload, cap.payload):
                    return SupportEvidence(
                        "CAP-RELAX-B",
                        {"old_stronger_than_action": True, "action_within_boundary": True},
                    )
                return None

        if action.kind == ActionKind.DROP_H:
            return SupportEvidence("CAP-DROP", {"target_version": True})

        if action.kind == ActionKind.REPLACE:
            old = state.hard[action.target].constraint
            assert isinstance(action.payload, Constraint) and isinstance(cap.payload, Constraint)
            if T.equivalent(action.payload, cap.payload) and T.incomparable(old, action.payload):
                return SupportEvidence("CAP-REPLACE", {"equivalent": True, "incomparable": True})
            return None

        if action.kind == ActionKind.ADD_P:
            assert isinstance(action.payload, Preference) and isinstance(cap.payload, Preference)
            if T.preference_equivalent(action.payload, cap.payload):
                return SupportEvidence("CAP-PREF", {"equivalent_preference": True})
            return None

        if action.kind == ActionKind.DROP_P:
            return SupportEvidence("CAP-UNPREF", {"target_version": True})

        if action.kind == ActionKind.SOFTEN:
            assert isinstance(action.payload, Preference) and isinstance(cap.payload, Preference)
            if T.preference_equivalent(action.payload, cap.payload):
                return SupportEvidence("CAP-SOFT", {"equivalent_preference": True})
            return None

        if action.kind == ActionKind.KEEP_H:
            return SupportEvidence("CAP-KEEP", {"target_version": True})

        return None

    def realizes(self, state: QueryState, cap: Capability, action: Action) -> bool:
        # A semantic action realizes a directive when the capability itself could
        # authorize that action. This is deliberately many-to-one across caps.
        return self.support(state, cap, action) is not None

    # ---------- batch checks ----------
    def conflict_free(self, state: QueryState, batch: Sequence[Action]) -> Tuple[bool, List[str]]:
        problems: List[str] = []
        targeted_mutations: Dict[str, int] = {}
        keeps: Set[str] = set()
        for idx, a in enumerate(batch):
            if not self.action_well_typed(state, a):
                problems.append(f"TypeMismatch(action={idx})")
                continue
            if a.kind in MUTATING_HARD:
                if a.target in targeted_mutations:
                    problems.append(f"ConflictingHardMutation(target={a.target})")
                targeted_mutations[a.target] = idx
            elif a.kind == ActionKind.KEEP_H:
                keeps.add(a.target)
            elif a.kind in MUTATING_PREF:
                if a.target in targeted_mutations:
                    problems.append(f"ConflictingPreferenceMutation(target={a.target})")
                targeted_mutations[a.target] = idx
        for t in keeps:
            if t in targeted_mutations and batch[targeted_mutations[t]].kind in DESTRUCTIVE:
                problems.append(f"KeepMutationConflict(target={t})")
        return (not problems, problems)

    def _candidate_witnesses(self, state: QueryState, contract: CapabilityContract, action: Action) -> List[Tuple[str, SupportEvidence]]:
        out = []
        for cid, cap in contract.capabilities.items():
            ev = self.support(state, cap, action)
            if ev is not None:
                out.append((cid, ev))
        return out

    def _mandatory_realization(
        self, state: QueryState, successor: QueryState, contract: CapabilityContract, batch: Sequence[Action]
    ) -> Tuple[bool, Dict[str, List[int]], List[str]]:
        """Check mandatory directives against the resulting semantic state.

        KeepH is outcome-based: a directive to preserve a hard obligation is
        realized when the successor retains an equal-or-stronger obligation,
        even if no synthetic KeepH no-op was proposed. Other core directives
        are realized by a semantically supported action; duplicate directives
        may therefore share one realizing action. -1 denotes outcome-only
        realization in the certificate.
        """
        realizations: Dict[str, List[int]] = {}
        missing: List[str] = []
        T = self.env.theory
        for cid, cap in contract.capabilities.items():
            if not cap.mandatory:
                continue
            if cap.kind == ActionKind.KEEP_H:
                ok = (
                    cap.target in state.hard
                    and cap.target in successor.hard
                    and state.hard[cap.target].version == cap.version
                    and T.stronger_or_equal(successor.hard[cap.target].constraint, state.hard[cap.target].constraint)
                )
                if ok:
                    realizations[cid] = [-1]
                else:
                    missing.append(cid)
                continue
            idxs = [i for i, a in enumerate(batch) if self.realizes(state, cap, a)]
            if idxs:
                realizations[cid] = idxs
            else:
                missing.append(cid)
        return (not missing, realizations, missing)

    def semantic_effects(self, state: QueryState, batch: Sequence[Action], successor: QueryState) -> Set[str]:
        """Semantic effects used by compositional contracts.

        Crucially this set is derived from the transaction outcome, not from
        the selected capability witnesses, preventing witness-selection
        laundering when multiple tokens can support the same edit.
        """
        effects: Set[str] = {a.effect_key() for a in batch if a.kind != ActionKind.KEEP_H}
        T = self.env.theory
        for oid, old in state.hard.items():
            new = successor.hard.get(oid)
            if new is not None and T.stronger_or_equal(new.constraint, old.constraint):
                effects.add(f"{ActionKind.KEEP_H.value}:{oid}")
        return effects

    def _find_witness_assignment(
        self, state: QueryState, contract: CapabilityContract, batch: Sequence[Action]
    ) -> Tuple[Optional[List[Tuple[str, SupportEvidence]]], List[str]]:
        candidates: List[List[Tuple[str, SupportEvidence]]] = []
        missing: List[str] = []
        for i, a in enumerate(batch):
            cands = self._candidate_witnesses(state, contract, a)
            if not cands:
                missing.append(f"NeedCapability(action={i},kind={a.kind.value})")
            candidates.append(cands)
        if missing:
            return None, missing

        # Augmenting-path bipartite matching: effect constraints no longer
        # depend on the chosen matching. Each successful augmentation grows it.
        owner: Dict[str, int] = {}
        assignment: List[Optional[Tuple[str, SupportEvidence]]] = [None] * len(batch)
        def augment(ai: int, seen: Set[str]) -> bool:
            for cid, ev in candidates[ai]:
                if cid in seen:
                    continue
                seen.add(cid)
                if cid not in owner or augment(owner[cid], seen):
                    owner[cid] = ai
                    assignment[ai] = (cid, ev)
                    return True
            return False
        for ai in sorted(range(len(batch)), key=lambda i: len(candidates[i])):
            if not augment(ai, set()):
                return None, ["NoInjectiveWitnessAssignment"]
        return [x for x in assignment if x is not None], []

    # ---------- deterministic simultaneous apply ----------
    def apply(self, state: QueryState, batch: Sequence[Action], nonce: str) -> QueryState:
        new = state.clone()
        new.sid = self.fresh_successor_sid(state.sid, batch, nonce)
        new.epoch = state.epoch + 1

        # Never overwrite any active or previously allocated identity.
        reserved = set(state.hard) | set(state.prefs)
        for record in state.history:
            for key in ("new_id", "softened_to"):
                if isinstance(record.get(key), str): reserved.add(record[key])
            old = record.get("from", {})
            if isinstance(old, dict):
                for key in ("oid", "pid"):
                    if isinstance(old.get(key), str): reserved.add(old[key])
        def allocate(prefix, index):
            base = f"{prefix}_{new.epoch}_{index}"
            fresh = base
            j = 0
            while fresh in reserved:
                j += 1
                fresh = f"{base}_{j}"
            reserved.add(fresh)
            return fresh
        # Fresh stable identifiers are deterministic relative to the batch.
        add_h_count = 0
        add_p_count = 0
        for idx, a in enumerate(batch):
            k = a.kind
            if k == ActionKind.ADD_H:
                add_h_count += 1
                oid = allocate("h", add_h_count)
                new.hard[oid] = HardObligation(oid, 0, a.payload)
                new.history.append({"action": a.to_dict(), "new_id": oid, "from_sid": state.sid})
            elif k == ActionKind.STRENGTHEN:
                old = state.hard[a.target]
                new.hard[a.target] = HardObligation(a.target, old.version + 1, a.payload)
                new.history.append({"action": a.to_dict(), "from": old.to_dict(), "to_version": old.version + 1})
            elif k == ActionKind.RELAX:
                old = state.hard[a.target]
                new.hard[a.target] = HardObligation(a.target, old.version + 1, a.payload)
                new.history.append({"action": a.to_dict(), "from": old.to_dict(), "to_version": old.version + 1})
            elif k == ActionKind.DROP_H:
                old = state.hard[a.target]
                new.hard.pop(a.target, None)
                new.history.append({"action": a.to_dict(), "from": old.to_dict(), "dropped": True})
            elif k == ActionKind.REPLACE:
                old = state.hard[a.target]
                new.hard[a.target] = HardObligation(a.target, old.version + 1, a.payload)
                new.history.append({"action": a.to_dict(), "from": old.to_dict(), "to_version": old.version + 1})
            elif k == ActionKind.ADD_P:
                add_p_count += 1
                pid = allocate("p", add_p_count)
                new.prefs[pid] = PreferenceObligation(pid, 0, a.payload)
                new.history.append({"action": a.to_dict(), "new_id": pid, "from_sid": state.sid})
            elif k == ActionKind.DROP_P:
                old = state.prefs[a.target]
                new.prefs.pop(a.target, None)
                new.history.append({"action": a.to_dict(), "from": old.to_dict(), "dropped": True})
            elif k == ActionKind.SOFTEN:
                old = state.hard[a.target]
                new.hard.pop(a.target, None)
                add_p_count += 1
                pid = allocate("p", add_p_count)
                new.prefs[pid] = PreferenceObligation(pid, 0, a.payload)
                new.history.append({"action": a.to_dict(), "from": old.to_dict(), "softened_to": pid})
            elif k == ActionKind.KEEP_H:
                new.history.append({"action": a.to_dict(), "kept": True})
            else:
                raise ValueError(f"Unsupported action: {k}")
        return new

    # ---------- check and certificate ----------
    def check(
        self,
        state: QueryState,
        contract: CapabilityContract,
        batch: Sequence[Action],
        nonce: Optional[str] = None,
    ) -> Union[Acceptance, Rejection]:
        obligations: List[str] = []
        if not self.state_well_formed(state):
            obligations.append("MalformedPredecessorState")
        for cid, cap in contract.capabilities.items():
            if cid != cap.cid or not self.capability_admissible(state, cap):
                obligations.append(f"InadmissibleCapability({cid})")
        cf, probs = self.conflict_free(state, batch)
        obligations.extend(probs)
        if obligations:
            return Rejection(obligations)

        assignment, probs = self._find_witness_assignment(state, contract, batch)
        if assignment is None:
            return Rejection(probs)

        nonce = nonce or uuid.uuid4().hex
        successor = self.apply(state, batch, nonce)
        if not self.state_well_formed(successor):
            return Rejection(["MalformedSuccessorState"])

        effects = self.semantic_effects(state, batch, successor)
        if not contract.formula.eval(effects):
            return Rejection(["CompositionContractViolation"])

        realized_ok, realization_map, missing = self._mandatory_realization(state, successor, contract, batch)
        if not realized_ok:
            return Rejection([f"MandatoryDirectiveUnrealized({cid})" for cid in missing])

        used = [cid for cid, _ in assignment]

        primitive = []
        for idx, (action, (cid, ev)) in enumerate(zip(batch, assignment)):
            primitive.append(
                PrimitiveCertificate(
                    action_index=idx,
                    action=action,
                    witness_cid=cid,
                    rule=ev.rule,
                    checks=dict(ev.checks),
                )
            )

        cert = BatchCertificate(
            predecessor_sid=state.sid,
            predecessor_epoch=state.epoch,
            successor_sid=successor.sid,
            successor_epoch=successor.epoch,
            contract_digest=self.contract_digest(contract),
            nonce=nonce,
            primitive=primitive,
            mandatory_realization=realization_map,
            used_cids=used,
            effects=sorted(effects),
            successor=successor,
        )
        return Acceptance(successor=successor, certificate=cert)

    def verify_certificate(
        self,
        state: QueryState,
        contract: CapabilityContract,
        certificate: BatchCertificate,
    ) -> bool:
        if not self.state_well_formed(state) or any(cid != cap.cid or not self.capability_admissible(state, cap) for cid, cap in contract.capabilities.items()):
            return False
        if certificate.predecessor_sid != state.sid or certificate.predecessor_epoch != state.epoch:
            return False
        if certificate.contract_digest != self.contract_digest(contract):
            return False
        if certificate.successor_sid != certificate.successor.sid or certificate.successor_epoch != certificate.successor.epoch:
            return False

        batch: List[Action] = []
        used: List[str] = []
        seen_caps: Set[str] = set()
        expected_indices = list(range(len(certificate.primitive)))
        if [p.action_index for p in certificate.primitive] != expected_indices:
            return False

        for pc in certificate.primitive:
            if pc.witness_cid in seen_caps:
                return False
            cap = contract.capabilities.get(pc.witness_cid)
            if cap is None:
                return False
            ev = self.support(state, cap, pc.action)
            if ev is None or ev.rule != pc.rule:
                return False
            # Check values are explanatory, not trusted: recompute and require equality.
            if dict(ev.checks) != dict(pc.checks):
                return False
            batch.append(pc.action)
            used.append(pc.witness_cid)
            seen_caps.add(pc.witness_cid)

        if used != certificate.used_cids:
            return False
        cf, _ = self.conflict_free(state, batch)
        if not cf:
            return False

        expected_successor = self.apply(state, batch, certificate.nonce)
        if expected_successor.to_dict() != certificate.successor.to_dict():
            return False
        effects = self.semantic_effects(state, batch, expected_successor)
        if sorted(effects) != sorted(certificate.effects):
            return False
        if not contract.formula.eval(effects):
            return False

        mandatory = {cid for cid, cap in contract.capabilities.items() if cap.mandatory}
        ok, expected_realization, _ = self._mandatory_realization(state, expected_successor, contract, batch)
        if not ok or expected_realization != certificate.mandatory_realization:
            return False
        return self.state_well_formed(expected_successor)

    # ---------- linearizable compare-and-swap commit ----------
    def commit_cas(
        self,
        store: AuthoritativeStore,
        contract: CapabilityContract,
        receipt: Union[Acceptance, Rejection],
    ) -> bool:
        if isinstance(receipt, Rejection):
            return False
        with store._lock:
            if (
                store.state.sid != receipt.certificate.predecessor_sid
                or store.state.epoch != receipt.certificate.predecessor_epoch
            ):
                return False
            if not self.verify_certificate(store.state, contract, receipt.certificate):
                return False
            if receipt.successor.to_dict() != receipt.certificate.successor.to_dict():
                return False
            if receipt.certificate.successor.epoch != store.state.epoch + 1:
                return False
            store.state = receipt.certificate.successor.clone()
            return True

    def transact(
        self,
        store: AuthoritativeStore,
        contract: CapabilityContract,
        batch: Sequence[Action],
        nonce: Optional[str] = None,
    ) -> Union[Acceptance, Rejection]:
        receipt = self.check(store.state, contract, batch, nonce=nonce)
        if isinstance(receipt, Acceptance):
            committed = self.commit_cas(store, contract, receipt)
            if not committed:
                return Rejection(["CommitCASFailed"])
        return receipt

    # ---------- oracle diagnostics used by experiments ----------
    def is_authorized(self, state: QueryState, contract: CapabilityContract, batch: Sequence[Action]) -> bool:
        return isinstance(self.check(state, contract, batch, nonce="oracle"), Acceptance)

    def transaction_protection(self, state: QueryState, used_cids: Iterable[str], contract: CapabilityContract) -> Set[Tuple[str, int]]:
        destructive_targets = {
            (cap.target, cap.version)
            for cid in used_cids
            for cap in [contract.capabilities[cid]]
            if cap.kind in DESTRUCTIVE and cap.target is not None and cap.version is not None
        }
        return {
            (oid, ob.version)
            for oid, ob in state.hard.items()
            if (oid, ob.version) not in destructive_targets
        }
