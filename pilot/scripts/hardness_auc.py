"""Scale-free hardness of corrupted seeds (Fig. 8b of the manuscript).

AUC = P(true-pair score of a corrupted seed < true-pair score of a correctly labelled seed); 0.5 when corruption does
not depend on the score. Two sources:
  (1) the score-dependent sweep of robust_sweep.py --mode scoredep, which corrupts 30% of n = 3,000 seeds with
      probability proportional to (1 - u)^kappa, u the rank of the true-pair score; the selection depends on ranks
      only, so its AUC is simulated (200 replicates per kappa) without the embedding exports;
  (2) the LLM annotator on every DBP15K model, from the frozen embedding exports (inner-product score of the fused
      embeddings) and the original annotations.

usage (from pilot/):  python -I scripts/hardness_auc.py [--out runs/label_free_v3/hardness_auc.json]
requires runs/ext/{rule,pmf}_{zh_en,ja_en,fr_en}_llm_s{1234,2025,3408}.npz and runs/ext/llm/annot_*.jsonl
"""
import argparse
import json
import os
import sys
import numpy as np
from scipy.stats import mannwhitneyu, rankdata

PILOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
ap = argparse.ArgumentParser()
ap.add_argument('--out', default=os.path.join(PILOT, 'runs', 'label_free_v3', 'hardness_auc.json'))
args = ap.parse_args()
sys.stdout.reconfigure(encoding='utf-8')


def auc(scores, wrong):
    return float(mannwhitneyu(scores[~wrong], scores[wrong]).statistic / ((~wrong).sum() * wrong.sum()))


rng = np.random.default_rng(0)
n, k = 3000, 900
res = {'sweep': {}, 'llm': []}
for kap in (0.0, 0.5, 1.0, 2.0):
    aucs = []
    for _ in range(200):
        s = rng.standard_normal(n); u = rankdata(s) / n
        if kap:
            w = (1 - u) ** kap + 1e-12
            sel = rng.choice(n, k, replace=False, p=w / w.sum())
        else:
            sel = rng.choice(n, k, replace=False)
        wrong = np.zeros(n, bool); wrong[sel] = True
        aucs.append(auc(s, wrong))
    res['sweep'][kap] = (float(np.mean(aucs)), float(np.std(aucs)))
    print(f'kappa {kap}: AUC {np.mean(aucs):.3f} +- {np.std(aucs):.3f}')

for model in ('rule', 'pmf'):
    for split in ('zh_en', 'ja_en', 'fr_en'):
        rows = [json.loads(l) for l in open(os.path.join(PILOT, 'runs', 'ext', 'llm', f'annot_{split}.jsonl'), encoding='utf-8')]
        for seed in (1234, 2025, 3408):
            E = np.load(os.path.join(PILOT, 'runs', 'ext', f'{model}_{split}_llm_s{seed}.npz'))
            ref = E['test_ill'].astype(np.int64)
            pos = {int(e): i for i, e in enumerate(E['ent_idx'])}
            J = E['joint'].astype(np.float32)
            L, R = J[[pos[int(e)] for e in ref[:, 0]]], J[[pos[int(e)] for e in ref[:, 1]]]
            tp = {int(t): j for j, t in enumerate(ref[:, 1])}
            llm = {int(r['ref_index']): tp[int(r['choice'])] for r in rows if r['part'] == 'cal' and r['choice'] is not None}
            pool = np.array(sorted(llm)); obs = np.array([llm[int(i)] for i in pool]); wrong = obs != pool
            s = np.einsum('ij,ij->i', L[pool], R[pool])
            u = rankdata(s) / len(s)
            res['llm'].append(dict(model=model, split=split, seed=seed, auc=auc(s, wrong), eta=float(wrong.mean()),
                                   rank_gap=float(np.median(u[~wrong]) - np.median(u[wrong]))))
            print(f'{model} {split} {seed}: AUC {res["llm"][-1]["auc"]:.3f}', flush=True)
a = [r['auc'] for r in res['llm']]
print('LLM annotator AUC %.3f..%.3f' % (min(a), max(a)))
json.dump(res, open(args.out, 'w', encoding='utf-8'), indent=1)
print('->', args.out)
