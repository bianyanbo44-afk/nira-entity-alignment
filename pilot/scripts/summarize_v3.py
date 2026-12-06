"""Summaries of the revision rerun (label_free_v3) for the manuscript: the same-input comparison, the assumption
diagnostics and the decisions with both scores. Per-model values are means over the 20 calibration draws; ranges and
means are then taken over the trained models of each condition.

usage: python -I summarize_v3.py [out.json]
"""
from pathlib import Path
import json
import re
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1] / 'runs' / 'label_free_v3'
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / 'summary_v3.json'
runs = {}
for p in ROOT.glob('main/*/*_results.json'):
    m = re.match(r'(zh_en|ja_en|fr_en|fbdb)_(syn0\.2|syn0\.5|llm)_s(\d+)_results\.json', p.name)
    runs[(p.parent.name, m.group(1), m.group(2), int(m.group(3)))] = json.loads(p.read_text(encoding='utf-8'))['results']

CONDS = {'random0.2': ('syn0.2', 'dot|random|ncal3000'), 'random0.5': ('syn0.5', 'dot|random|ncal3000'),
         'lookalike0.5': ('syn0.5', 'dot|hard|ncal3000'), 'mixed0.5': ('syn0.5', 'dot|mixed|ncal3000'),
         'llm': ('llm', 'dot|llm|ncal3000')}
METHODS = ['M0_oracle', 'M1_naive', 'M2_rule_weight', 'M2b_rule_filter', 'B1_nacp_true_eta', 'B2_nacp_mpe_eta',
           'M3_em_1view', 'S1_name_filter_oracle', 'S2_name_weight', 'S3_fused_select_oracle', 'S4_fused_weight',
           'S5_gmm2', 'S6_npem2', 'M4_em_2view', 'M4n_em_namehard']


def per_model(cond, key, method, field):
    return {k: r[key]['agg'][method][field]['mean'] for k, r in runs.items() if k[2] == cond and key in r}


summary = {'n_runs': len(runs), 'methods': {}, 'diagnostics': {}, 'decisions': {}, 'subtype': {}}
for name, (cond, key) in CONDS.items():
    for scope, keep in (('all', lambda k: True), ('dbp', lambda k: k[1] != 'fbdb'), ('fb', lambda k: k[1] == 'fbdb')):
        out = {}
        for m in METHODS:
            cov = {k: v for k, v in per_model(cond, key, m, 'cov').items() if keep(k)}
            if not cov:
                continue
            size = per_model(cond, key, m, 'size_mean'); orc = per_model(cond, key, 'M0_oracle', 'size_mean')
            ratio = np.array([size[k] / orc[k] for k in cov]); c = np.array(list(cov.values()))
            out[m] = dict(models=len(c), cov_min=float(c.min()), cov_max=float(c.max()), cov_mean=float(c.mean()),
                          abs_err_mean=float(np.abs(c - 0.9).mean()), abs_err_max=float(np.abs(c - 0.9).max()),
                          ratio_geomean=float(np.exp(np.log(ratio).mean())), ratio_min=float(ratio.min()),
                          ratio_max=float(ratio.max()),
                          within_002=int(np.sum(np.abs(c - 0.9) <= 0.02)))
            ref_run = next(r for k, r in runs.items() if k[2] == cond and key in r)
            eh = per_model(cond, key, m, 'eta_hat') if 'eta_hat' in ref_run[key]['agg'].get(m, {}) else {}
            if eh:
                te = {k: r[key]['agg']['_true_eta']['mean'] for k, r in runs.items() if k[2] == cond and key in r}
                err = np.array([eh[k] - te[k] for k in cov])
                out[m].update(eta_err_mean=float(err.mean()), eta_abs_err_max=float(np.abs(err).max()))
        summary['methods'][f'{name}|{scope}'] = out
    diag = {}
    for d in ('_ci_spear_clean', '_ci_spear_noisy', '_ci_spear_all', '_ci_dcor_clean', '_ci_dcor_all', '_ci_spear_krandom',
              '_ci_spear_kshard', '_ci_spear_kvhard', '_overlap_shard_in_vhard', '_overlap_random_in_hard',
              '_eps_star_nira', '_eps_star_m4', '_eps_z_nira', '_cdfgap_nira', '_cdfgap_m4', '_cdfgap_m3',
              '_cdfgap_split', '_fit_tv_nira', '_fit_tv_null_nira', '_fit_tv_m4'):
        vals = np.array([r[key]['agg'][d]['mean'] for k, r in runs.items() if k[2] == cond and key in r])
        diag[d] = dict(min=float(np.nanmin(vals)), max=float(np.nanmax(vals)), mean=float(np.nanmean(vals)))
    summary['diagnostics'][name] = diag
    sub = [r[key]['agg']['_subtype'] for k, r in runs.items() if k[2] == cond and key in r]
    summary['subtype'][name] = {m: np.nanmean(np.array([s[m] for s in sub], float), 0).tolist() for m in sub[0]}
    summary['subtype'][name + '|gap_nira_minus_oracle'] = dict(
        min=np.nanmin(np.array([np.array(s['M4n_em_namehard']) - np.array(s['M0_oracle']) for s in sub]), 0).tolist(),
        max=np.nanmax(np.array([np.array(s['M4n_em_namehard']) - np.array(s['M0_oracle']) for s in sub]), 0).tolist())
for score in ('dot', 'csls'):
    key = f'{score}|llm|ncal3000'
    for m in ('M0_oracle', 'M1_naive', 'M4n_em_namehard'):
        mg = {k: r[key]['agg'][m]['dec_merge']['mean'] for k, r in runs.items() if k[2] == 'llm' and k[1] != 'fbdb'}
        wr = {k: r[key]['agg'][m]['dec_wrong']['mean'] for k, r in runs.items() if k[2] == 'llm' and k[1] != 'fbdb'}
        cv = {k: r[key]['agg'][m]['cov']['mean'] for k, r in runs.items() if k[2] == 'llm' and k[1] != 'fbdb'}
        summary['decisions'][f'{score}|{m}'] = dict(merge_min=min(mg.values()), merge_max=max(mg.values()),
                                                     wrong_max=max(wr.values()), cov_min=min(cv.values()),
                                                     cov_max=max(cv.values()))
OUT.write_text(json.dumps(summary, indent=1), encoding='utf-8')
print('runs', len(runs), '->', OUT)
for name in CONDS:
    o = summary['methods'][f'{name}|all']
    print(f'\n== {name}')
    for m, d in o.items():
        print(f"  {m:24s} cov {d['cov_min']:.3f}-{d['cov_max']:.3f} |err| mean {d['abs_err_mean']:.3f} max {d['abs_err_max']:.3f}"
              f" ratio {d['ratio_geomean']:.2f} [{d['ratio_min']:.2f},{d['ratio_max']:.2f}] within.02 {d['within_002']}/{d['models']}"
              + (f" eta_err {d['eta_err_mean']:+.3f} (max|.| {d['eta_abs_err_max']:.3f})" if 'eta_err_mean' in d else ''))
