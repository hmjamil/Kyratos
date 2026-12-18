# KYRATOS — formal authorization and conformance benchmark

The reference checker enforces state- and version-bound authority, outcome-based preservation, effect-level composition and linearizable epoch-based commit. Its dependency-light `pcai/` engine and the synthetic benchmark are evaluated independently of language model inference.

See `REPRODUCIBILITY.md` for the reproduction commands and `RESULTS.md` for the archived deterministic counts and timing measurements. The 240 constructed cases span twelve categories; the 500 constructed violations and 40 legitimate alternatives test authorization beyond exact-target matching. The mechanism and stress tests are conformance evaluations, not estimates of real-model error rates. The twenty core regression tests include exhaustive matching and atomic entailment comparisons. Run all generation scripts in a working copy.
