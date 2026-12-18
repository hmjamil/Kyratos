from __future__ import annotations

from typing import Any
from .model import Constraint, Preference


class TheoryError(ValueError):
    pass


class Theory:
    """Abstract semantic relation used by the authorization calculus."""

    def equivalent(self, a: Constraint, b: Constraint) -> bool:
        raise NotImplementedError

    def stronger_or_equal(self, a: Constraint, b: Constraint) -> bool:
        r"""Return True iff a semantically entails b (a \sqsubseteq b)."""
        raise NotImplementedError

    def strictly_stronger(self, a: Constraint, b: Constraint) -> bool:
        return self.stronger_or_equal(a, b) and not self.stronger_or_equal(b, a)

    def incomparable(self, a: Constraint, b: Constraint) -> bool:
        return not self.stronger_or_equal(a, b) and not self.stronger_or_equal(b, a)

    def preference_equivalent(self, a: Preference, b: Preference) -> bool:
        return a == b


class AtomicConstraintTheory(Theory):
    """A deterministic, dependency-free theory for atomic benchmark predicates.

    Supported constraints:
      * numeric/string equality: ==, !=
      * numeric order: <=, <, >=, >

    The supported theory is the product of independent non-null dense real,
    Boolean and unrestricted string domains; the caller supplies consistent
    attribute types. There are no cross-attribute axioms.
    """

    # Non-null, independent attributes with dense real, Boolean or string domains.
    # A trusted schema must assign a consistent domain to each attribute.
    def _domain(self, v):
        if type(v) is bool: return "bool"
        if type(v) in (int, float): return "real"
        if type(v) is str: return "string"
        return None

    def equivalent(self, a: Constraint, b: Constraint) -> bool:
        return self.stronger_or_equal(a, b) and self.stronger_or_equal(b, a)

    def stronger_or_equal(self, a: Constraint, b: Constraint) -> bool:
        if a.attr != b.attr or self._domain(a.value) != self._domain(b.value):
            return False
        d = self._domain(a.value)
        av, bv = a.value, b.value
        if d == "bool":
            if a.op not in ("==", "!=") or b.op not in ("==", "!="): return False
            return (av if a.op == "==" else not av) == (bv if b.op == "==" else not bv)
        if a.op == b.op and av == bv: return True
        if d == "string":
            return a.op == "==" and b.op == "!=" and av != bv
        if d != "real": return False
        if a.op == "==":
            return {"==": av == bv, "!=": av != bv, "<": av < bv, "<=": av <= bv,
                    ">": av > bv, ">=": av >= bv}.get(b.op, False)
        if b.op == "!=":
            return {"<": bv >= av, "<=": bv > av, ">": bv <= av, ">=": bv < av,
                    "!=": av == bv}.get(a.op, False)
        if a.op in ("<", "<=") and b.op in ("<", "<="):
            return av < bv or (av == bv and (a.op == "<" or b.op == "<="))
        if a.op in (">", ">=") and b.op in (">", ">="):
            return av > bv or (av == bv and (a.op == ">" or b.op == ">="))
        return False


class OptionalZ3Theory(Theory):
    """Optional adapter placeholder.

    The experimental bundle does not require z3. If z3-solver is installed in
    a later environment this class can be extended without changing the engine
    API. We fail explicitly rather than silently falling back.
    """

    def __init__(self) -> None:
        try:
            import z3  # noqa: F401
        except ImportError as exc:
            raise RuntimeError(
                "z3-solver is not installed. Use AtomicConstraintTheory or install z3-solver."
            ) from exc
        raise NotImplementedError(
            "The Z3 backend is intentionally left as an extension point; the bundled experiments use AtomicConstraintTheory."
        )
