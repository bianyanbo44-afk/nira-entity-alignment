"""Paired audit of the revision rerun: every method and field of the submitted analysis (label_free_v2) must be
reproduced by label_free_v3 split by split; only the added methods, diagnostics and the mixed-noise setting are new.

usage: python -I audit_v3.py
"""
from pathlib import Path
import json
import numpy as np

ROOT = Path(__file__).resolve().parents[1] / 'runs'
v2, v3 = ROOT / 'label_free_v2' / 'main', ROOT / 'label_free_v3' / 'main'
files = sorted(v2.glob('*/*_results.json'))
worst, worst_at, compared, missing, rows = 0.0, None, 0, [], []
for f in files:
    g = v3 / f.parent.name / f.name
    if not g.exists():
        missing.append(str(g)); continue
    A, B = json.loads(f.read_text(encoding='utf-8'))['results'], json.loads(g.read_text(encoding='utf-8'))['results']
    for key, res in A.items():
        for k, (sa, sb) in enumerate(zip(res['splits'], B[key]['splits'])):
            for m, d in sa.items():
                if m.startswith('_'):
                    continue
                for field, x in d.items():
                    if not isinstance(x, (int, float)) or x != x:
                        continue
                    diff = abs(x - sb[m][field]); compared += 1
                    rows.append(diff)
                    if diff > worst:
                        worst, worst_at = diff, (str(g), key, k, m, field, x, sb[m][field])
rows = np.array(rows)
report = dict(files_v2=len(files), missing_in_v3=missing, values_compared=compared, max_abs_diff=worst,
              share_exactly_equal=float(np.mean(rows == 0)) if len(rows) else None,
              share_within_1e_6=float(np.mean(rows <= 1e-6)) if len(rows) else None, worst_at=worst_at)
(ROOT / 'label_free_v3' / 'paired_audit_v2_v3.json').write_text(json.dumps(report, indent=1), encoding='utf-8')
print(json.dumps(report, indent=1))
