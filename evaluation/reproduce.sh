#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
ROOT="$PWD"
sha256sum -c MANIFEST.sha256
TMP=$(mktemp -d); trap 'rm -rf "$TMP"' EXIT
mkdir "$TMP/e1a" "$TMP/e1b" "$TMP/gate" "$TMP/new"
python -m zipfile -e inputs/SAC_E1A_R3_Source.zip "$TMP/e1a"
python -m zipfile -e inputs/SAC_E1B_v1.0_Source.zip "$TMP/e1b"
python -m zipfile -e inputs/SAC_E1C_Gate1A_R2_Source.zip "$TMP/gate"
cd engineering
python -m pytest -q
python persistent_evolution.py --out "$TMP/new"
python audit_responses.py --phase E1A --source "$TMP/e1a" --archive "$ROOT/inputs/SAC_E1A_R3_partial_results.zip" --out "$TMP/new/audit_e1a.json"
python audit_responses.py --phase E1B --source "$TMP/e1b" --archive "$ROOT/inputs/SAC_E1B_results.zip" --out "$TMP/new/audit_e1b.json"
python audit_responses.py --phase Gate1A --source "$TMP/gate" --archive "$ROOT/inputs/SAC_E1C_Gate1A_R2_results.zip" --out "$TMP/new/audit_gate1.json"
python - "$TMP/new" <<'PY'
import json,sys,pathlib
p=pathlib.Path(sys.argv[1]); original=pathlib.Path('results')
for f in ('e2_cases.json','e2_results.json','audit_e1a.json','audit_e1b.json','audit_gate1.json'):
    assert json.loads((p/f).read_text())==json.loads((original/f).read_text()),f
    print('Exact replay match:',f)
PY
