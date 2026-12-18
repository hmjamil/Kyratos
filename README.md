# KYRATOS — computational reproducibility artifact

KYRATOS implements Semantic Authority Conservation for conversational query agents. It distinguishes permission to edit a persistent specification from the ability to generate or execute a query. The reference checker mediates typed edits using state-bound capabilities, semantic-effect composition, mandatory directive realization, recheckable certificates, and atomic commit. The finite solver minimizes a declared objective over a supplied candidate universe.

## Contents
- `baseline/core/`: reference checker, synthetic authorization benchmark, conformance, boundary, mechanism-isolation, proposal-degradation and scaling experiments, archived results and dependency lock.
- `evaluation/`: compact/verbose authority codec, trusted issuance adapter, finite solver, regression tests, persistent-evolution experiment, archived-response audit, raw inputs and replay script.
- `notebooks/`: nine available CPU Colab notebooks. Start with `KYRATOS_Study_A.ipynb`, `KYRATOS_Study_B.ipynb` and `KYRATOS_Study_C.ipynb` for the reported inference studies. Other notebooks are retained to document the execution provenance; they do not represent independent repetitions.
- `historical/`: original computational source and result archives, diagnostics and replay summaries. Overlapping partial exports must not be counted as separate observations.
- `validation/`: offline verification log.

## Offline reproduction
Use a clean Python environment with pytest installed. The replay requires neither API credentials, model weights, a GPU nor live inference. Dependency installation may require network access.

```sh
sha256sum -c MANIFEST.sha256
python -m pip install -r requirements-offline.txt
(cd evaluation && bash reproduce.sh)
```

Expected: 290 passing engineering tests; exact JSON equality for five result files; replay of 321 actual model responses and 144 deterministic persistent-evolution decisions. For the formal conformance, boundary, ablation, stress and scaling experiments, follow `baseline/core/REPRODUCIBILITY.md`. Run baseline generation in a working copy because it overwrites outputs. Wall-clock measurements are hardware-dependent.

## Study identification and provenance
The public-facing name is KYRATOS. The data keys, original archive filenames, module names and immutable model identifiers retain the identifiers used during execution so that raw outputs and evaluation scripts remain traceable and executable. The notebook headings and release documentation have been renamed, not the original observed outputs or embedded executable archives. The public study labels map to the original evaluator keys as follows:

| Public study | Archived evaluator key | Actual model calls |
|---|---|---:|
| Study A: direct proposal, policy prompting and retries | `E1A` | 262 |
| Study B: grammar, examples, certified contract, interpretation and selection | `E1B` | 51 |
| Study C: larger-model feasibility | `Gate1A` | 8 |
| Persistent-evolution experiment | `E2` | 0 |

The 60 reused responses in Study B are not counted as additional calls. The persistent-evolution comparison uses constructed four-decision traces and two deliberately lossy representations; no independent human annotation or confirmatory end-to-end inference study is claimed. The counterfactual metadata normalization preserves original outcomes and is not a measured intervention. Model weights are not redistributed. To repeat actual inference, use the notebooks and pinned model identifiers and hashes; inference requires public model downloads and may differ across hardware/backends.

## Rights and deposit
Proposed licenses are MIT for original code and CC BY 4.0 for original synthetic data, results and documentation, subject to rights-holder approval. Historical license files retain their original copyright placeholders; confirm the copyright holder and review raw logs for private paths or credentials before public release. Third-party dependencies and models retain their own terms. No DOI has yet been assigned. This is a standalone computational artifact, with no research article, supplementary article, manuscript source or bibliography included.
