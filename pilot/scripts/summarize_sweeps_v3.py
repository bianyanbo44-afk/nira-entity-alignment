"""Summaries of the revision sweeps (runs/label_free_v3/{init,ci,scoredep}) that the manuscript quotes.

init     : spread of coverage and noise-rate estimates over EM starts on the same calibration draw (NIRA: 7 starts;
           kernel-free two-view EM with two classes: 7 starts; with three classes: 6 starts); iterations to convergence;
           effect of capping EM at 50 / 100 / 1000 iterations.
ci       : coverage of NIRA and of the kernel-free EM when the alignment score is mixed into the name view
           (v' = (1 - lam) v + lam u(s)), against the resulting rank correlation within correct seeds.
scoredep : coverage when wrong labels fall preferentially on entities with a low true-pair score, against the clean-seed
           oracle restricted to the correctly labelled seeds.

usage: python -I summarize_sweeps_v3.py  ->  runs/label_free_v3/sweeps_summary.json
"""
import glob
import json
import os
import sys
import numpy as np

sys.stdout.reconfigure(encoding='utf-8')
V3 = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'runs', 'label_free_v3')
TARGET = 0.9
NIRA_STARTS = ['nira_p50', 'nira_p65', 'nira_p80', 'nira_p95', 'nira_rand0', 'nira_rand1', 'nira_rand2']
NPEM2_STARTS = ['npem_q30', 'npem_q50', 'npem_q70', 'npem_q90', 'npem_rand0', 'npem_rand1', 'npem_rand2']
NPEM3_STARTS = ['npem3_strata', 'npem3_rand0', 'npem3_rand1', 'npem3_rand2', 'npem3_rand3', 'npem3_rand4']


def files(mode):
    return sorted(glob.glob(os.path.join(V3, mode, '*.json')))


def main_cov(R, sp, method):
    return sp['cov'][R['deltas'].index(0.1)][R['methods'].index(method)]


def q(x):
    x = np.asarray(x, float)
    return dict(n=int(x.size), min=float(x.min()), median=float(np.median(x)), p95=float(np.quantile(x, 0.95)),
                p99=float(np.quantile(x, 0.99)), max=float(x.max()), mean=float(x.mean()))


out = {}

# ---------------- init ----------------
rows = []
for p in files('init'):
    R = json.load(open(p, encoding='utf-8'))
    for c in R['configs']:
        for sp in c['splits']:
            ex = sp['extra']
            rows.append(dict(
                file=os.path.basename(p), noise=c['noise'],
                nira_cov=[ex[k]['cov'] for k in NIRA_STARTS], nira_eta=[ex[k]['eta_hat'] for k in NIRA_STARTS],
                nira_conv=[ex[k]['conv'] for k in NIRA_STARTS],
                npem2_cov=[ex[k]['cov'] for k in NPEM2_STARTS], npem2_eta=[ex[k]['eta_hat'] for k in NPEM2_STARTS],
                npem3_cov=[ex[k]['cov'] for k in NPEM3_STARTS], npem3_eta=[ex[k]['eta_hat'] for k in NPEM3_STARTS],
                cap_dcov=[abs(ex[k]['cov'] - ex['nira_p80']['cov']) for k in ('nira_T50', 'nira_T100', 'nira_T1000')],
                cap_deta=[abs(ex[k]['eta_hat'] - ex['nira_p80']['eta_hat']) for k in ('nira_T50', 'nira_T100', 'nira_T1000')],
                conv_T1000=ex['nira_T1000']['conv'],
                main_vs_p80=abs(main_cov(R, sp, 'M4n_em_namehard') - ex['nira_p80']['cov'])))
if rows:
    rng = lambda xs: float(np.max(xs) - np.min(xs))  # noqa: E731
    init = dict(n_files=len(files('init')), n_draws=len(rows))
    for name in ('nira', 'npem2', 'npem3'):
        init[f'{name}_cov_range'] = q([rng(r[f'{name}_cov']) for r in rows])
        init[f'{name}_eta_range'] = q([rng(r[f'{name}_eta']) for r in rows])
        init[f'{name}_cov_range_by_noise'] = {nz: q([rng(r[f'{name}_cov']) for r in rows if r['noise'] == nz])
                                              for nz in sorted({r['noise'] for r in rows})}
        init[f'{name}_share_range_gt_0.01'] = float(np.mean([rng(r[f'{name}_cov']) > 0.01 for r in rows]))
    init['nira_conv_iters'] = q([max(r['nira_conv']) for r in rows])
    init['nira_conv_iters_T1000'] = q([r['conv_T1000'] for r in rows])
    init['nira_unconverged_at_300'] = int(sum(max(r['nira_conv']) >= 300 for r in rows))
    init['cap_dcov'] = q([max(r['cap_dcov']) for r in rows])
    init['cap_dcov_T50'] = q([r['cap_dcov'][0] for r in rows])
    init['cap_dcov_T100'] = q([r['cap_dcov'][1] for r in rows])
    init['cap_dcov_T1000'] = q([r['cap_dcov'][2] for r in rows])
    init['cap_deta'] = q([max(r['cap_deta']) for r in rows])
    init['main_vs_p80_maxdiff'] = float(max(r['main_vs_p80'] for r in rows))
    out['init'] = init

# ---------------- ci ----------------
ci = {}
for p in files('ci'):
    R = json.load(open(p, encoding='utf-8'))
    for c in R['configs']:
        sps = c['splits']
        ci.setdefault((c['noise'], c['xp']), []).append(dict(
            model=os.path.basename(p),
            rho=float(np.mean([sp['extra']['_spear_clean'] for sp in sps])),
            rho_noisy=float(np.mean([sp['extra']['_spear_noisy'] for sp in sps])),
            nira=float(np.mean([main_cov(R, sp, 'M4n_em_namehard') for sp in sps])),
            npem=float(np.mean([sp['extra']['npem_q50']['cov'] for sp in sps])),
            split=float(np.mean([main_cov(R, sp, 'M1_naive') for sp in sps])),
            eta_err=float(np.mean([sp['eta_hat'] - sp['true_eta'] for sp in sps]))))
if ci:
    tab = []
    for (nz, lam), ms in sorted(ci.items(), key=lambda kv: (kv[0][0], kv[0][1])):
        tab.append(dict(noise=nz, lam=lam, n_models=len(ms), rho_mean=float(np.mean([m['rho'] for m in ms])),
                        rho_max=float(np.max([m['rho'] for m in ms])),
                        nira_mean=float(np.mean([m['nira'] for m in ms])), nira_min=float(np.min([m['nira'] for m in ms])),
                        nira_max=float(np.max([m['nira'] for m in ms])),
                        nira_maxdev=float(np.max([abs(m['nira'] - TARGET) for m in ms])),
                        npem_mean=float(np.mean([m['npem'] for m in ms])), npem_min=float(np.min([m['npem'] for m in ms])),
                        npem_max=float(np.max([m['npem'] for m in ms])),
                        npem_maxdev=float(np.max([abs(m['npem'] - TARGET) for m in ms])),
                        eta_err_mean=float(np.mean([m['eta_err'] for m in ms]))))
    out['ci'] = dict(n_files=len(files('ci')), table=tab)

# ---------------- scoredep ----------------
sd = {}
for p in files('scoredep'):
    R = json.load(open(p, encoding='utf-8'))
    for c in R['configs']:
        sps = c['splits']
        sd.setdefault((c['noise'], c['xp']), []).append(dict(
            model=os.path.basename(p),
            gap=float(np.mean([sp['extra']['_med_true_score_correct'] - sp['extra']['_med_true_score_wrong'] for sp in sps])),
            nira=float(np.mean([main_cov(R, sp, 'M4n_em_namehard') for sp in sps])),
            oracle_correct=float(np.mean([sp['extra']['oracle_correct']['cov'] for sp in sps])),
            oracle=float(np.mean([main_cov(R, sp, 'M0_oracle') for sp in sps])),
            npem=float(np.mean([sp['extra']['npem_q50']['cov'] for sp in sps])),
            split=float(np.mean([main_cov(R, sp, 'M1_naive') for sp in sps])),
            nacp=float(np.mean([main_cov(R, sp, 'B1_nacp_true_eta') for sp in sps]))))
if sd:
    tab = []
    for (nz, kap), ms in sorted(sd.items(), key=lambda kv: (kv[0][0], kv[0][1])):
        d = [m['nira'] - m['oracle_correct'] for m in ms]
        tab.append(dict(noise=nz, kappa=kap, n_models=len(ms), gap_mean=float(np.mean([m['gap'] for m in ms])),
                        **{f'{k}_mean': float(np.mean([m[k] for m in ms]))
                           for k in ('nira', 'oracle_correct', 'oracle', 'npem', 'split', 'nacp')},
                        nira_min=float(np.min([m['nira'] for m in ms])),
                        nira_minus_oc_mean=float(np.mean(d)), nira_minus_oc_absmax=float(np.max(np.abs(d))),
                        nira_minus_oc_min=float(np.min(d)), nira_minus_oc_max=float(np.max(d))))
    out['scoredep'] = dict(n_files=len(files('scoredep')), table=tab)

json.dump(out, open(os.path.join(V3, 'sweeps_summary.json'), 'w', encoding='utf-8'), indent=1)

# ---------------- console digest ----------------
if 'init' in out:
    I = out['init']
    print(f"init: {I['n_files']} files, {I['n_draws']} draws; main == nira_p80 up to {I['main_vs_p80_maxdiff']:.2g}")
    for name in ('nira', 'npem2', 'npem3'):
        a, b = I[f'{name}_cov_range'], I[f'{name}_eta_range']
        print(f"  {name}: cov range median {a['median']:.4f} p95 {a['p95']:.4f} max {a['max']:.4f} | "
              f"eta range median {b['median']:.4f} max {b['max']:.4f} | share >0.01: {I[f'{name}_share_range_gt_0.01']:.3f}")
        print('    by noise:', {k: round(v['max'], 4) for k, v in I[f'{name}_cov_range_by_noise'].items()})
    print(f"  conv iters (max over starts): median {I['nira_conv_iters']['median']:.0f} p99 {I['nira_conv_iters']['p99']:.0f} "
          f"max {I['nira_conv_iters']['max']:.0f}; unconverged at 300: {I['nira_unconverged_at_300']}; "
          f"T1000 conv max {I['nira_conv_iters_T1000']['max']:.0f}")
    print(f"  cap |dcov| max {I['cap_dcov']['max']:.4f} (T50 {I['cap_dcov_T50']['max']:.4f}, T100 {I['cap_dcov_T100']['max']:.4f},"
          f" T1000 {I['cap_dcov_T1000']['max']:.4f}); |deta| max {I['cap_deta']['max']:.4f}")
if 'ci' in out:
    print(f"ci: {out['ci']['n_files']} files")
    for r in out['ci']['table']:
        print(f"  {r['noise']:6s} lam {r['lam']:.1f} n {r['n_models']:2d} rho {r['rho_mean']:.3f} (max {r['rho_max']:.3f}) | "
              f"NIRA {r['nira_mean']:.3f} [{r['nira_min']:.3f},{r['nira_max']:.3f}] dev {r['nira_maxdev']:.3f} | "
              f"npEM {r['npem_mean']:.3f} [{r['npem_min']:.3f},{r['npem_max']:.3f}] | eta err {r['eta_err_mean']:+.3f}")
if 'scoredep' in out:
    print(f"scoredep: {out['scoredep']['n_files']} files")
    for r in out['scoredep']['table']:
        print(f"  {r['noise']:6s} kap {r['kappa']:.1f} n {r['n_models']:2d} gap {r['gap_mean']:.3f} | NIRA {r['nira_mean']:.3f} "
              f"(min {r['nira_min']:.3f}) OC {r['oracle_correct_mean']:.3f} O {r['oracle_mean']:.3f} | NIRA-OC mean "
              f"{r['nira_minus_oc_mean']:+.4f} [{r['nira_minus_oc_min']:+.4f},{r['nira_minus_oc_max']:+.4f}] | "
              f"npEM {r['npem_mean']:.3f} split {r['split_mean']:.3f} NACP {r['nacp_mean']:.3f}")
