# KYRATOS — reference engine and evaluation

The `pcai` package is the reference authorization checker. `compact.py` parses untrusted authority drafts; `trusted.py` implements state-bound approval; `synthesis.py` enumerates the finite candidate universe and compares numerical bound costs using exact rational arithmetic on admitted decoded numbers. `REPRESENTATION.md` documents the accepted syntax.

- `python -m pytest -q`: 290 engineering tests, including precision and tie-breaking tests.
- `python persistent_evolution.py --out results`: deterministic twelve-trace experiment across three state-representation strategies. Run in a working copy to preserve archived outputs.
- `audit_responses.py`: offline replay and first-observable failure classification of 321 actual model responses; separate metadata-only counterfactual normalization. Use the parent reproduction script with the archived inputs.

The reference checker assumes trusted typed authority and a single protected store. The constructed traces are not independently human annotated; the two lossy baselines do not stand for complete conversational systems. Original experiment identifiers are retained inside executable data and source archives.
