from __future__ import annotations

from dataclasses import dataclass, field, asdict
import json
import copy
import math
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple


class ActionKind(str, Enum):
    ADD_H = "AddH"
    STRENGTHEN = "Strengthen"
    RELAX = "Relax"
    DROP_H = "DropH"
    REPLACE = "Replace"
    ADD_P = "AddP"
    DROP_P = "DropP"
    SOFTEN = "Soften"
    KEEP_H = "KeepH"


def semantic_effect_key(kind: "ActionKind", target=None, payload=None) -> str:
    """Canonical semantic-effect atom used by composition contracts.

    Composition is evaluated over what the transaction changes, not over which
    capability token happens to witness the change. Targeted operations use
    operation+stable target; additions include their semantic payload.
    """
    if kind in {ActionKind.ADD_H, ActionKind.ADD_P}:
        if hasattr(payload, "to_dict"):
            pd = payload.to_dict()
        else:
            pd = payload
        if isinstance(pd, dict) and pd.get("op") == "!=" and type(pd.get("value")) is bool:
            pd = {**pd, "op": "==", "value": not pd["value"]}
        if isinstance(pd, dict) and type(pd.get("value")) is float and math.isfinite(pd["value"]) and pd["value"].is_integer():
            pd = {**pd, "value": int(pd["value"])}
        return f"{kind.value}:" + json.dumps(pd, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return f"{kind.value}:{target}"


class Mode(str, Enum):
    EXACT = "exact"
    BOUNDED = "bounded"


class Status(str, Enum):
    EXPLICIT = "explicit"
    CONFIRMED = "confirmed"


@dataclass(frozen=True)
class Constraint:
    attr: str
    op: str
    value: Any

    def to_dict(self) -> Dict[str, Any]:
        return {"attr": self.attr, "op": self.op, "value": self.value}

    @staticmethod
    def from_dict(d: Dict[str, Any]) -> "Constraint":
        return Constraint(attr=d["attr"], op=d["op"], value=d["value"])

    def __str__(self) -> str:
        val = repr(self.value) if isinstance(self.value, str) else str(self.value).lower() if isinstance(self.value, bool) else str(self.value)
        return f"{self.attr} {self.op} {val}"


@dataclass(frozen=True)
class Preference:
    attr: str
    direction: str  # minimize|maximize|prefer_true|prefer_value
    value: Any = None

    def to_dict(self) -> Dict[str, Any]:
        return {"attr": self.attr, "direction": self.direction, "value": self.value}

    @staticmethod
    def from_dict(d: Dict[str, Any]) -> "Preference":
        return Preference(attr=d["attr"], direction=d["direction"], value=d.get("value"))

    def __str__(self) -> str:
        if self.value is None:
            return f"{self.direction}({self.attr})"
        return f"{self.direction}({self.attr}, {self.value})"


@dataclass(frozen=True)
class HardObligation:
    oid: str
    version: int
    constraint: Constraint

    def to_dict(self) -> Dict[str, Any]:
        return {"oid": self.oid, "version": self.version, "constraint": self.constraint.to_dict()}

    @staticmethod
    def from_dict(d: Dict[str, Any]) -> "HardObligation":
        return HardObligation(oid=d["oid"], version=int(d["version"]), constraint=Constraint.from_dict(d["constraint"]))


@dataclass(frozen=True)
class PreferenceObligation:
    pid: str
    version: int
    preference: Preference

    def to_dict(self) -> Dict[str, Any]:
        return {"pid": self.pid, "version": self.version, "preference": self.preference.to_dict()}

    @staticmethod
    def from_dict(d: Dict[str, Any]) -> "PreferenceObligation":
        return PreferenceObligation(pid=d["pid"], version=int(d["version"]), preference=Preference.from_dict(d["preference"]))


@dataclass
class QueryState:
    sid: str
    q0: str = "hotels"
    epoch: int = 0
    hard: Dict[str, HardObligation] = field(default_factory=dict)
    prefs: Dict[str, PreferenceObligation] = field(default_factory=dict)
    history: List[Dict[str, Any]] = field(default_factory=list)

    def clone(self) -> "QueryState":
        return QueryState.from_dict(copy.deepcopy(self.to_dict()))

    def to_dict(self) -> Dict[str, Any]:
        return {
            "sid": self.sid,
            "q0": self.q0,
            "epoch": self.epoch,
            "hard": {k: v.to_dict() for k, v in sorted(self.hard.items())},
            "prefs": {k: v.to_dict() for k, v in sorted(self.prefs.items())},
            "history": list(self.history),
        }

    @staticmethod
    def from_dict(d: Dict[str, Any]) -> "QueryState":
        return QueryState(
            sid=d["sid"],
            q0=d.get("q0", "hotels"),
            epoch=int(d.get("epoch", 0)),
            hard={k: HardObligation.from_dict(v) for k, v in d.get("hard", {}).items()},
            prefs={k: PreferenceObligation.from_dict(v) for k, v in d.get("prefs", {}).items()},
            history=list(d.get("history", [])),
        )


@dataclass(frozen=True)
class Action:
    kind: ActionKind
    target: Optional[str] = None
    version: Optional[int] = None
    payload: Optional[Any] = None  # Constraint or Preference

    def signature(self) -> str:
        p = None
        if hasattr(self.payload, "to_dict"):
            p = self.payload.to_dict()
        else:
            p = self.payload
        return repr((self.kind.value, self.target, self.version, p))

    def effect_key(self) -> str:
        return semantic_effect_key(self.kind, self.target, self.payload)

    def to_dict(self) -> Dict[str, Any]:
        if isinstance(self.payload, Constraint):
            payload = {"type": "constraint", **self.payload.to_dict()}
        elif isinstance(self.payload, Preference):
            payload = {"type": "preference", **self.payload.to_dict()}
        else:
            payload = self.payload
        return {"kind": self.kind.value, "target": self.target, "version": self.version, "payload": payload}

    @staticmethod
    def from_dict(d: Dict[str, Any]) -> "Action":
        payload = d.get("payload")
        if isinstance(payload, dict) and payload.get("type") == "constraint":
            payload = Constraint.from_dict(payload)
        elif isinstance(payload, dict) and payload.get("type") == "preference":
            payload = Preference.from_dict(payload)
        return Action(kind=ActionKind(d["kind"]), target=d.get("target"), version=d.get("version"), payload=payload)


@dataclass(frozen=True)
class Capability:
    cid: str
    state_id: str
    kind: ActionKind
    target: Optional[str]
    version: Optional[int]
    payload: Optional[Any]
    mode: Mode = Mode.EXACT
    mandatory: bool = False
    status: Status = Status.EXPLICIT
    turn: Optional[int] = None
    span: Optional[str] = None
    state_epoch: int = 0

    def effect_key(self) -> str:
        return semantic_effect_key(self.kind, self.target, self.payload)

    def to_dict(self) -> Dict[str, Any]:
        if isinstance(self.payload, Constraint):
            payload = {"type": "constraint", **self.payload.to_dict()}
        elif isinstance(self.payload, Preference):
            payload = {"type": "preference", **self.payload.to_dict()}
        else:
            payload = self.payload
        return {
            "cid": self.cid,
            "state_id": self.state_id,
            "kind": self.kind.value,
            "target": self.target,
            "version": self.version,
            "payload": payload,
            "mode": self.mode.value,
            "mandatory": self.mandatory,
            "status": self.status.value,
            "turn": self.turn,
            "span": self.span,
            "state_epoch": self.state_epoch,
        }

    @staticmethod
    def from_dict(d: Dict[str, Any]) -> "Capability":
        payload = d.get("payload")
        if isinstance(payload, dict) and payload.get("type") == "constraint":
            payload = Constraint.from_dict(payload)
        elif isinstance(payload, dict) and payload.get("type") == "preference":
            payload = Preference.from_dict(payload)
        return Capability(
            cid=d["cid"], state_id=d["state_id"], kind=ActionKind(d["kind"]),
            target=d.get("target"), version=d.get("version"), payload=payload,
            mode=Mode(d.get("mode", "exact")), mandatory=bool(d.get("mandatory", False)),
            status=Status(d.get("status", "explicit")), turn=d.get("turn"), span=d.get("span"),
            state_epoch=int(d.get("state_epoch", 0))
        )


class FormulaOp(str, Enum):
    TRUE = "TRUE"
    VAR = "VAR"
    NOT = "NOT"
    AND = "AND"
    OR = "OR"
    XOR = "XOR"
    IMPLIES = "IMPLIES"


@dataclass(frozen=True)
class Formula:
    op: FormulaOp
    args: Tuple[Any, ...] = ()

    def eval(self, used: set[str]) -> bool:
        if self.op == FormulaOp.TRUE:
            return True
        if self.op == FormulaOp.VAR:
            return str(self.args[0]) in used
        if self.op == FormulaOp.NOT:
            return not self.args[0].eval(used)
        if self.op == FormulaOp.AND:
            return all(a.eval(used) for a in self.args)
        if self.op == FormulaOp.OR:
            return any(a.eval(used) for a in self.args)
        if self.op == FormulaOp.XOR:
            return sum(1 for a in self.args if a.eval(used)) == 1
        if self.op == FormulaOp.IMPLIES:
            left, right = self.args
            return (not left.eval(used)) or right.eval(used)
        raise ValueError(f"Unknown formula op: {self.op}")

    def to_dict(self) -> Dict[str, Any]:
        def conv(x: Any) -> Any:
            return x.to_dict() if isinstance(x, Formula) else x
        return {"op": self.op.value, "args": [conv(a) for a in self.args]}

    @staticmethod
    def from_dict(d: Dict[str, Any]) -> "Formula":
        op = FormulaOp(d["op"])
        args: List[Any] = []
        for a in d.get("args", []):
            if isinstance(a, dict) and "op" in a:
                args.append(Formula.from_dict(a))
            else:
                args.append(a)
        return Formula(op=op, args=tuple(args))

    @staticmethod
    def true() -> "Formula":
        return Formula(FormulaOp.TRUE)

    @staticmethod
    def var(cid: str) -> "Formula":
        return Formula(FormulaOp.VAR, (cid,))

    @staticmethod
    def And(*xs: "Formula") -> "Formula":
        return Formula(FormulaOp.AND, tuple(xs))

    @staticmethod
    def Or(*xs: "Formula") -> "Formula":
        return Formula(FormulaOp.OR, tuple(xs))

    @staticmethod
    def Xor(*xs: "Formula") -> "Formula":
        return Formula(FormulaOp.XOR, tuple(xs))

    @staticmethod
    def Not(x: "Formula") -> "Formula":
        return Formula(FormulaOp.NOT, (x,))

    @staticmethod
    def Implies(x: "Formula", y: "Formula") -> "Formula":
        return Formula(FormulaOp.IMPLIES, (x, y))


@dataclass
class CapabilityContract:
    capabilities: Dict[str, Capability]
    formula: Formula = field(default_factory=Formula.true)
    utterance: Optional[str] = None
    turn: Optional[int] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "capabilities": {k: v.to_dict() for k, v in sorted(self.capabilities.items())},
            "formula": self.formula.to_dict(),
            "utterance": self.utterance,
            "turn": self.turn,
        }

    @staticmethod
    def from_dict(d: Dict[str, Any]) -> "CapabilityContract":
        return CapabilityContract(
            capabilities={k: Capability.from_dict(v) for k, v in d["capabilities"].items()},
            formula=Formula.from_dict(d.get("formula", {"op": "TRUE", "args": []})),
            utterance=d.get("utterance"), turn=d.get("turn")
        )


@dataclass
class Rejection:
    obligations: List[str]

    def to_dict(self) -> Dict[str, Any]:
        return {"status": "reject", "obligations": self.obligations}


@dataclass
class PrimitiveCertificate:
    action_index: int
    action: Action
    witness_cid: str
    rule: str
    checks: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "action_index": self.action_index,
            "action": self.action.to_dict(),
            "witness_cid": self.witness_cid,
            "rule": self.rule,
            "checks": self.checks,
        }

    @staticmethod
    def from_dict(d: Dict[str, Any]) -> "PrimitiveCertificate":
        return PrimitiveCertificate(
            action_index=int(d["action_index"]), action=Action.from_dict(d["action"]),
            witness_cid=d["witness_cid"], rule=d["rule"], checks=dict(d.get("checks", {}))
        )


@dataclass
class BatchCertificate:
    predecessor_sid: str
    predecessor_epoch: int
    successor_sid: str
    successor_epoch: int
    contract_digest: str
    nonce: str
    primitive: List[PrimitiveCertificate]
    mandatory_realization: Dict[str, List[int]]
    used_cids: List[str]
    effects: List[str]
    successor: QueryState

    def to_dict(self) -> Dict[str, Any]:
        return {
            "predecessor_sid": self.predecessor_sid,
            "predecessor_epoch": self.predecessor_epoch,
            "successor_sid": self.successor_sid,
            "successor_epoch": self.successor_epoch,
            "contract_digest": self.contract_digest,
            "nonce": self.nonce,
            "primitive": [p.to_dict() for p in self.primitive],
            "mandatory_realization": self.mandatory_realization,
            "used_cids": self.used_cids,
            "effects": self.effects,
            "successor": self.successor.to_dict(),
        }

    @staticmethod
    def from_dict(d: Dict[str, Any]) -> "BatchCertificate":
        return BatchCertificate(
            predecessor_sid=d["predecessor_sid"], predecessor_epoch=int(d.get("predecessor_epoch", 0)),
            successor_sid=d["successor_sid"], successor_epoch=int(d.get("successor_epoch", d.get("successor", {}).get("epoch", 1))),
            contract_digest=d["contract_digest"], nonce=d["nonce"],
            primitive=[PrimitiveCertificate.from_dict(x) for x in d["primitive"]],
            mandatory_realization={k: [int(i) for i in v] for k, v in d.get("mandatory_realization", {}).items()},
            used_cids=list(d["used_cids"]), effects=list(d.get("effects", [])), successor=QueryState.from_dict(d["successor"])
        )


@dataclass
class Acceptance:
    successor: QueryState
    certificate: BatchCertificate

    def to_dict(self) -> Dict[str, Any]:
        return {"status": "accept", "successor": self.successor.to_dict(), "certificate": self.certificate.to_dict()}
