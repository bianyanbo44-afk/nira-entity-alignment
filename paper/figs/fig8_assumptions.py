# Fig. 8 — checking the assumptions of NIRA. One encoding throughout: colour = method, marker = noise mechanism.
# (a) Conditional independence: the alignment score is mixed into the name view, v' = (1 - lam) v + lam u(s), which makes
#     the views dependent within every component; test coverage against the resulting rank correlation within the
#     correct seeds (lines: means over models; bars: range of NIRA over models), with the range observed on the
#     benchmarks shaded.
# (b) Corruption that depends on the entity: wrong labels fall preferentially on hard entities (eta 0.3); coverage against
#     the hardness of the corrupted seeds, measured as the AUC with which the true-pair score separates correctly
#     labelled from corrupted seeds (0.5: corruption independent of the score; scale-free across base models), with the
#     clean-seed oracle restricted to the correctly labelled seeds as reference and the range of the LLM annotator shaded.
# (c) Heterogeneous correct matches: NIRA's coverage minus the clean-seed oracle's within strata of the true pair's name
#     similarity, per trained model (main protocol, 20 draws).
# (d) Label-free goodness of fit: total-variation distance between the seeds' joint score distribution and the fitted
#     mixture, against the distance of a sample drawn from the fitted model.
# Source data: source_data/fig8_*.csv.
import csv, glob, json, os, re, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from style import plt, FIGW, MM, METHOD_STYLE, PILOT, panel_label, save  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'source_data')
V3 = f'{PILOT}/runs/label_free_v3'
NIRA, ORACLE = METHOD_STYLE['M4n_em_namehard']['color'], METHOD_STYLE['M0_oracle']['color']
NOK, SPLIT, FLOOR = METHOD_STYLE['M4_em_2view']['color'], METHOD_STYLE['M1_naive']['color'], '#BDBDBD'
NPEM = '#3F7FA0'
MARK = {'random': 'o', 'hard': 's', 'mixed': 'D', 'llm': '^'}
MS = {'random': 2.8, 'hard': 2.6, 'mixed': 2.4, 'llm': 3.0}
NOISE_LAB = {'random': 'Random', 'hard': 'Look-alike', 'mixed': 'Mixed', 'llm': 'LLM annotation'}
BAND = '#EDEDED'
os.makedirs(SRC, exist_ok=True)


def model_means(files, key_fn):
    """{(noise, xp): [per-model mean of key_fn(split, R) over the model's draws]}"""
    out = {}
    for p in files:
        R = json.load(open(p, encoding='utf-8'))
        for c in R['configs']:
            out.setdefault((c['noise'], c['xp']), []).append(float(np.mean([key_fn(sp, R) for sp in c['splits']])))
    return out


def cov_of(method):
    return lambda sp, R: sp['cov'][R['deltas'].index(0.1)][R['methods'].index(method)]


main = {}
for p in glob.glob(f'{V3}/main/*/*_results.json'):
    m = re.match(r'(zh_en|ja_en|fr_en|fbdb)_(syn0\.2|syn0\.5|llm)_s(\d+)_results\.json', os.path.basename(p))
    main[(os.path.basename(os.path.dirname(p)), m.group(1), m.group(2), int(m.group(3)))] = \
        json.load(open(p, encoding='utf-8'))['results']
MAIN_CONDS = [('random', 'syn0.5', 'dot|random|ncal3000'), ('hard', 'syn0.5', 'dot|hard|ncal3000'),
              ('mixed', 'syn0.5', 'dot|mixed|ncal3000'), ('llm', 'llm', 'dot|llm|ncal3000')]
obs_rho = [r[key]['agg']['_ci_spear_clean']['mean'] for _, cond, key in MAIN_CONDS
           for k, r in main.items() if k[2] == cond and key in r]

fig = plt.figure(figsize=(FIGW, 128 * MM))
gs = fig.add_gridspec(2, 2, left=0.085, right=0.985, bottom=0.095, top=0.875, wspace=0.3, hspace=0.52)
ax_a, ax_b = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])
ax_c, ax_d = fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])


def target_band(ax, lo=0.88, hi=0.92, at=0.9):
    ax.axhspan(lo, hi, color='#F4F4F4', lw=0, zorder=0); ax.axhline(at, color='#A6A6A6', lw=0.6, zorder=1)


# (a) dependent views
ci_files = sorted(glob.glob(f'{V3}/ci/*.json'))
cov_a = model_means(ci_files, cov_of('M4n_em_namehard'))
rho_a = model_means(ci_files, lambda sp, R: sp['extra']['_spear_clean'])
npem_a = model_means(ci_files, lambda sp, R: sp['extra']['npem_q50']['cov'])
rows = []
if obs_rho:
    ax_a.axvspan(min(obs_rho), max(obs_rho), color=BAND, lw=0, zorder=0)
    ax_a.text(max(obs_rho) + 0.012, 0.465, 'observed on\nthe benchmarks', ha='left', va='bottom', fontsize=5.5,
              color='#6B6B6B', linespacing=1.0)
target_band(ax_a)
for noise in NOISE_LAB:
    lams = sorted(x for (nz, x) in cov_a if nz == noise)
    if not lams:
        continue
    xs = np.array([np.mean(rho_a[(noise, l)]) for l in lams])
    for store, col, ls, lw, filled, z in ((npem_a, NPEM, (0, (3, 1.6)), 0.8, False, 3), (cov_a, NIRA, '-', 1.1, True, 4)):
        ys = np.array([np.mean(store[(noise, l)]) for l in lams])
        lo = np.array([np.min(store[(noise, l)]) for l in lams]); hi = np.array([np.max(store[(noise, l)]) for l in lams])
        if filled:
            ax_a.vlines(xs, lo, hi, color=col, lw=0.5, alpha=0.45, zorder=z - 1)
        ax_a.plot(xs, ys, color=col, ls=ls, lw=lw, marker=MARK[noise], ms=MS[noise], mfc=col if filled else 'white',
                  mec=col, mew=0.6, zorder=z)
        rows += [['nira' if filled else 'kernel_free_em', noise, l, f'{x:.4f}', f'{y:.4f}', f'{a:.4f}', f'{b:.4f}',
                  len(store[(noise, l)])] for l, x, y, a, b in zip(lams, xs, ys, lo, hi)]
ax_a.set_xlabel('Rank correlation of the views within correct seeds')
ax_a.set_ylabel('Test coverage'); ax_a.set_ylim(0.45, 1.0); ax_a.set_xlim(-0.08, 1.0)
with open(f'{SRC}/fig8_dependence.csv', 'w', newline='', encoding='utf-8') as f:
    w = csv.writer(f)
    w.writerow(['method', 'noise', 'lambda', 'spearman_clean', 'coverage_mean', 'coverage_min', 'coverage_max', 'n_models'])
    w.writerows(rows)

# (b) corruption of hard entities; x = scale-free hardness (AUC) of the corrupted seeds
hard_auc = json.load(open(f'{V3}/hardness_auc.json', encoding='utf-8'))
auc_of = {float(k): v[0] for k, v in hard_auc['sweep'].items()}
llm_auc = [r['auc'] for r in hard_auc['llm']]
sd_files = sorted(glob.glob(f'{V3}/scoredep/*.json'))
series_b = [('Split CP', cov_of('M1_naive'), SPLIT, '-', 0.8, 2),
            ('Kernel-free EM', lambda sp, R: sp['extra']['npem_q50']['cov'], NPEM, (0, (3, 1.6)), 0.8, 3),
            ('Correct-seed oracle', lambda sp, R: sp['extra']['oracle_correct']['cov'], ORACLE, (0, (1, 1.1)), 1.0, 4),
            ('NIRA', cov_of('M4n_em_namehard'), NIRA, '-', 1.1, 5)]
ax_b.axvspan(min(llm_auc), max(llm_auc), color=BAND, lw=0, zorder=0)
ax_b.text(max(llm_auc) + 0.006, 0.665, 'LLM\nannotator', ha='left', va='bottom', fontsize=5.5, color='#6B6B6B',
          linespacing=1.0)
target_band(ax_b)
rows = []
for name, fn, col, ls, lw, z in series_b:
    vals = model_means(sd_files, fn)
    for noise in ('random', 'hard'):
        kaps = sorted(x for (nz, x) in vals if nz == noise)
        if not kaps:
            continue
        xs = [auc_of[k] for k in kaps]; ys = [np.mean(vals[(noise, k)]) for k in kaps]
        ax_b.plot(xs, ys, color=col, ls=ls, lw=lw, marker=MARK[noise], ms=MS[noise],
                  mfc=col if name in ('NIRA', 'Split CP') else 'white', mec=col, mew=0.6, zorder=z)
        rows += [[name, noise, k, f'{x:.4f}', f'{y:.4f}', f'{np.min(vals[(noise, k)]):.4f}',
                  f'{np.max(vals[(noise, k)]):.4f}', len(vals[(noise, k)])] for k, x, y in zip(kaps, xs, ys)]
ax_b.set_xlabel('Hardness of the corrupted seeds (AUC)')
ax_b.set_ylabel('Test coverage'); ax_b.set_ylim(0.66, 1.01); ax_b.set_xlim(0.48, 0.84)
with open(f'{SRC}/fig8_scoredep.csv', 'w', newline='', encoding='utf-8') as f:
    w = csv.writer(f)
    w.writerow(['method', 'noise', 'kappa', 'hardness_auc', 'coverage_mean', 'coverage_min', 'coverage_max', 'n_models'])
    w.writerows(rows)
    w.writerows([['LLM annotator', r['model'], r['split'], r['seed'], f"{r['auc']:.4f}", '', '', ''] for r in hard_auc['llm']])

# (c) coverage by name-similarity stratum
rows, rng = [], np.random.default_rng(0)
ax_c.axhspan(-0.02, 0.02, color='#F4F4F4', lw=0, zorder=0); ax_c.axhline(0, color='#A6A6A6', lw=0.6, zorder=1)
shares = []
for ci, (noise, cond, key) in enumerate(MAIN_CONDS):
    for k, r in sorted(main.items()):
        if k[2] != cond or key not in r:
            continue
        sub = r[key]['agg']['_subtype']
        if noise == 'random':
            shares.append(sub['share'])
        d = np.array(sub['M4n_em_namehard']) - np.array(sub['M0_oracle'])
        x = np.arange(3) + (ci - 1.5) * 0.19 + rng.uniform(-0.035, 0.035, 3)
        ax_c.scatter(x, d, s=5, marker=MARK[noise], facecolor=NIRA if noise != 'llm' else 'white', edgecolor=NIRA,
                     lw=0.4, alpha=0.75, zorder=3)
        rows += [[noise, '/'.join(map(str, k)), g, f'{d[g]:.5f}'] for g in range(3)]
sh = np.nanmean(np.array(shares), 0)
ax_c.set_xticks(range(3))
ax_c.set_xticklabels([f'$v<0.3$ ({sh[0]:.0%})', f'$0.3\\leq v<0.7$ ({sh[1]:.0%})', f'$v\\geq0.7$ ({sh[2]:.0%})'])
ax_c.set_xlabel('Name similarity of the true pair (share of test entities)')
ax_c.set_ylabel('Coverage minus oracle'); ax_c.set_ylim(-0.05, 0.05); ax_c.set_yticks([-0.04, -0.02, 0, 0.02, 0.04])
ax_c.set_xlim(-0.5, 2.5)
with open(f'{SRC}/fig8_strata.csv', 'w', newline='', encoding='utf-8') as f:
    w = csv.writer(f); w.writerow(['noise', 'model', 'stratum', 'coverage_nira_minus_oracle']); w.writerows(rows)

# (d) label-free goodness of fit
rows = []
for ci, (noise, cond, key) in enumerate(MAIN_CONDS):
    rs = [r for k, r in sorted(main.items()) if k[2] == cond and key in r]
    for j, (field, col) in enumerate((('_fit_tv_null_nira', FLOOR), ('_fit_tv_nira', NIRA), ('_fit_tv_m4', NOK))):
        v = np.array([r[key]['agg'][field]['mean'] for r in rs])
        x = ci + (j - 1) * 0.25 + rng.uniform(-0.05, 0.05, len(v))
        ax_d.scatter(x, v, s=5, marker=MARK[noise], color=col, lw=0, alpha=0.9, zorder=3)
        rows += [[noise, field, f'{y:.5f}'] for y in v]
ax_d.set_xticks(range(len(MAIN_CONDS))); ax_d.set_xticklabels([NOISE_LAB[n] for n, _, _ in MAIN_CONDS])
ax_d.set_xlabel('Noise mechanism')
ax_d.set_ylabel('Fit distance (TV)'); ax_d.set_ylim(0, 0.24); ax_d.set_xlim(-0.5, 3.5)
with open(f'{SRC}/fig8_fit.csv', 'w', newline='', encoding='utf-8') as f:
    w = csv.writer(f); w.writerow(['noise', 'statistic', 'value']); w.writerows(rows)

# one legend for the figure: methods (colour, line) and noise mechanisms (marker)
meth = [Line2D([], [], color=NIRA, lw=1.1, label='NIRA'),
        Line2D([], [], color=NOK, lw=0, marker='o', ms=3.4, label='NIRA w/o name-hard kernel'),
        Line2D([], [], color=NPEM, lw=0.8, ls=(0, (3, 1.6)), label='Kernel-free two-view EM'),
        Line2D([], [], color=ORACLE, lw=1.0, ls=(0, (1, 1.1)), label='Correct-seed oracle'),
        Line2D([], [], color=SPLIT, lw=0.8, label='Split CP'),
        Line2D([], [], color=FLOOR, lw=0, marker='o', ms=3.4, label='Sampling floor')]
noise_h = [Line2D([], [], color='#4D4D4D', lw=0, marker=MARK[nz], ms=MS[nz] + 0.4, label=lab)
           for nz, lab in NOISE_LAB.items()]
leg1 = fig.legend(handles=meth, loc='upper left', bbox_to_anchor=(0.075, 0.995), ncol=3, fontsize=6, handlelength=2.2,
                  columnspacing=1.2, handletextpad=0.5, labelspacing=0.35, borderaxespad=0)
fig.legend(handles=noise_h, loc='upper right', bbox_to_anchor=(0.985, 0.995), ncol=2, fontsize=6, handlelength=1.0,
           columnspacing=1.0, handletextpad=0.4, labelspacing=0.35, borderaxespad=0, title='Noise (marker)',
           title_fontsize=6)

for ax, lab in zip((ax_a, ax_b, ax_c, ax_d), 'abcd'):
    panel_label(ax, lab, x_offset_pt=-24)
print('ci files', len(ci_files), '| scoredep files', len(sd_files), '| main runs', len(main),
      '| observed within-class rho %.3f..%.3f' % (min(obs_rho), max(obs_rho)), '| strata shares', np.round(sh, 3),
      '| LLM AUC %.3f..%.3f' % (min(llm_auc), max(llm_auc)))
print('saved', save(fig, 'fig8_assumptions'))
