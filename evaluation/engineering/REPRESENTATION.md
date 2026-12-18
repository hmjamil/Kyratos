# KYRATOS compact and verbose authority encodings
A compact candidate is an object with exactly `d` and `f`. Each directive is `[code, target, payload, mode, modality]`. The record shape is uniform and lossless within the admitted syntax; model-generated trusted fields are not permitted.

| Code | Core action | Target | Payload |
|---|---|---|---|
| AH | AddH | null | [attribute, operator, value] |
| S | Strengthen | existing hard ID | constraint triple |
| R | Relax | existing hard ID | constraint triple |
| DH | DropH | existing hard ID | null |
| X | Replace | existing hard ID | constraint triple |
| AP | AddP | null | [attribute, direction, value] |
| DP | DropP | existing preference ID | null |
| SO | Soften | existing hard ID | preference triple |
| K | KeepH | existing hard ID | null |

Mode is E (exact) or B (bounded; R only); modality M (mandatory) or O (optional). Operators and values are schema-typed. All fields, including nulls, are explicit. `K` is outcome-based in the core calculus. Numeric preferences use null value; prefer_true uses null, prefer_value uses a typed value. Compact formulas: `true`, `["V",[code,target,payload]]`, `["NOT",f]`, `["AND",f,f,...]`, `["OR",f,f,...]`, `["XOR",f,f,...]`, `["IMPLIES",f,f]`. Targeted effects use a null payload; addition effects include their canonical payload. XOR means exactly one operand true, not parity. Arbitrary nested formulas in this syntax are allowed up to depth 31. Degenerate zero/one-operand n-ary forms are outside this codec's admitted syntax. Up to 64 directives. Targeted-effect atoms do not encode exact relaxation magnitude: the corresponding primitive capability enforces bounds. Do not treat a predicate about a bound magnitude as an expressible composition atom.

Verbose representation has exactly `directives` and `composition`. Directive named fields: `operation`, `target`, `payload` (null or object `attribute`, `operator_or_direction`, `value`), `mode` (exact/bounded), `required` (Boolean). Composition is `{"op":"TRUE","args":[]}`, or `{"op":"VAR","args":[{"operation":...,"target":...,"payload":...}]}`, or named NOT/AND/OR/XOR/IMPLIES with recursive args. The representations encode the same admitted directives and effect formulas. Round-trip checks compare the multiset of semantic directive fields and formula exactly; trusted IDs and provenance are not model-controlled. No claims for arbitrary first-order theories, unrestricted SQL, conditional data events not established by the trusted host, or semantic equivalence outside the admitted fragment.

Example:
```json
{"d":[["R","h_price",["price","<=",170],"B","M"],["K","h_parking",null,"E","M"],["AP",null,["distance","minimize",null],"E","M"]],"f":true}
```
`parse_candidate` creates an immutable untrusted Draft bound to exact predecessor and schema digests. `offline_probe_contract` materializes it for counterfactual scoring only. `CertifiedSession` accepts an independently reviewed fingerprint through a trusted host-only entry point; only an active handle may authorize commits. A new approval replaces the old one; a successful commit retires it. Trust assumes the host and reviewer are genuine and the model cannot invoke the host approval entry point; the Python process is not an adversarial sandbox. No independent user confirmation study is claimed.

`solve` enumerates all fixed-order indexed subsets of a supplied, declared universe (maximum 16 candidate positions). Repeated candidate positions are permitted; no arbitrary permutations or implicit continuous-domain search. Every accepted candidate is checked by the reference monitor, executed over an isolated SQLite fixture and optimized under the supplied explicit objective and row minimum. A resource/typing error is not a no-solution certificate. The objective language currently supports lexicographic edit_count, max_rows and min_bound_change for persistent numeric bounds. Preference ranking and other objectives are not supported by this solver. SQL execution covers hard predicates only; preference metadata remains in the state. This is a complete finite enumerator for its specified candidate set and objective, not a general efficient synthesis theorem.
