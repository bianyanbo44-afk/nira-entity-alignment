# Fig. 7: shared seed scores and the empirical sensitivity to tested EM starts.
# Reference-pair information is an additional input of NIRA; identification does not imply global EM convergence.
# (a) For every method (rows) and noise condition (columns): the share of trained models whose test coverage lies within
#     two points of the 0.90 target (colour) and the range of coverage over the models (text); means over 20 calibration
#     draws per model; 24 models per condition (four benchmarks x two base models x three training seeds).
# (b) Range of the coverage reached from different starts of EM (NIRA: four fixed and three random starts; kernel-free
#     two-view EM with two classes: four rank splits and three random starts; with three classes: a rank split and five
#     random starts), for every model and calibration draw (10 draws per model).
# Source data: source_data/fig7_heatmap.csv, source_data/fig7_starts.csv.
import csv, glob, json, os, re, sys
import numpy as np
import matplotlib as mpl
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from style import plt, FIGW, MM, METHOD_STYLE, PILOT, panel_label, save  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from audit_panel_alignment import require_matplotlib_panel_alignment  # noqa: E402

# Keep the publication contract explicit here as well as in the shared style.
mpl.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
                     'svg.fonttype': 'none', 'pdf.fonttype': 42, 'font.size': 7})

SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'source_data')
V3 = f'{PILOT}/runs/label_free_v3'
CONDS = [('syn0.2', 'dot|random|ncal3000', 'Random\n$\\eta=0.2$'), ('syn0.5', 'dot|random|ncal3000', 'Random\n$\\eta=0.5$'),
         ('syn0.5', 'dot|hard|ncal3000', 'Look-alike\n$\\eta=0.5$'), ('syn0.5', 'dot|mixed|ncal3000', 'Mixed\n$\\eta=0.5$'),
         ('llm', 'dot|llm|ncal3000', 'LLM\nannotation')]
ROWS = [('M1_naive', 'Split CP'), ('M2b_rule_filter', 'Rel.-filtered CP'), ('B1_nacp_true_eta', 'NACP, true $\\eta$'),
        ('S1_name_filter_oracle', 'Name filtering‡'), ('S2_name_weight', 'Name weighting'),
        ('S3_fused_select_oracle', 'Two-score selection‡'), ('S4_fused_weight', 'Two-score weighting'),
        ('S5_gmm2', 'Two-view GMM'), ('S6_npem2', 'Kernel-free two-view EM'),
        ('M4_em_2view', 'NIRA w/o name-hard kernel'), ('M4n_em_namehard', 'NIRA (ours)')]
GROUPS = [(0, 3, 'Published'), (3, 7, 'Seed scores'), (7, 9, 'Mixtures'), (9, 11, 'Ours')]

runs = {}
for p in glob.glob(f'{V3}/main/*/*_results.json'):
    m = re.match(r'(zh_en|ja_en|fr_en|fbdb)_(syn0\.2|syn0\.5|llm)_s(\d+)_results\.json', os.path.basename(p))
    runs[(os.path.basename(os.path.dirname(p)), m.group(1), m.group(2), int(m.group(3)))] = \
        json.load(open(p, encoding='utf-8'))['results']
share = np.zeros((len(ROWS), len(CONDS))); text = [['' for _ in CONDS] for _ in ROWS]; rows_csv = []
for j, (cond, key, lab) in enumerate(CONDS):
    rs = [r for k, r in runs.items() if k[2] == cond and key in r]
    for i, (m, name) in enumerate(ROWS):
        c = np.array([r[key]['agg'][m]['cov']['mean'] for r in rs])
        share[i, j] = np.mean(np.abs(c - 0.9) <= 0.02)
        text[i][j] = f'{c.min():.3f}–{c.max():.3f}'
        rows_csv.append([lab.replace('\n', ' '), name, len(c), f'{share[i, j]:.4f}', f'{c.min():.5f}', f'{c.max():.5f}',
                         f'{c.mean():.5f}'])
os.makedirs(SRC, exist_ok=True)
with open(f'{SRC}/fig7_heatmap.csv', 'w', newline='', encoding='utf-8') as f:
    w = csv.writer(f)
    w.writerow(['condition', 'method', 'models', 'share_within_0.02', 'coverage_min', 'coverage_max', 'coverage_mean'])
    w.writerows(rows_csv)

starts = {}   # (method, condition) -> coverage ranges over starts, one per model and draw
for p in glob.glob(f'{V3}/init/*.json'):
    R = json.load(open(p, encoding='utf-8'))
    for c in R['configs']:
        for sp in c['splits']:
            ex = sp['extra']
            for meth, keys in (('nira', [k for k in ex if k.startswith('nira_p') or k.startswith('nira_rand')]),
                               ('npem2', [k for k in ex if (k.startswith('npem_q') or k.startswith('npem_rand'))]),
                               ('npem3', [k for k in ex if k.startswith('npem3')])):
                cv = [ex[k]['cov'] for k in keys]
                if cv:
                    starts.setdefault((meth, c['noise']), []).append(max(cv) - min(cv))
with open(f'{SRC}/fig7_starts.csv', 'w', newline='', encoding='utf-8') as f:
    w = csv.writer(f); w.writerow(['method', 'noise', 'coverage_range_over_starts'])
    for (meth, noise), vals in sorted(starts.items()):
        w.writerows([[meth, noise, f'{v:.6f}'] for v in vals])

fig = plt.figure(figsize=(FIGW, 118 * MM))
ax = fig.add_axes([0.255, 0.43, 0.62, 0.5])
cmap = LinearSegmentedColormap.from_list('share', ['#FFFFFF', '#CFE3EA', '#4F8FA6', '#1E4E62'])
im = ax.imshow(share, cmap=cmap, vmin=0, vmax=1, aspect='auto')
for i in range(len(ROWS)):
    for j in range(len(CONDS)):
        ax.text(j, i, text[i][j], ha='center', va='center', fontsize=5.6,
                color='white' if share[i, j] > 0.6 else '#1A1A1A',
                fontweight='bold' if ROWS[i][0] == 'M4n_em_namehard' else 'normal')
ax.set_xticks(range(len(CONDS))); ax.set_xticklabels([c[2] for c in CONDS]); ax.xaxis.tick_top()
ax.set_yticks(range(len(ROWS))); ax.set_yticklabels([r[1] for r in ROWS])
ax.tick_params(length=0)
for lab in ax.get_yticklabels():
    if lab.get_text().startswith('NIRA (ours)'):
        lab.set_fontweight('bold'); lab.set_color(METHOD_STYLE['M4n_em_namehard']['color'])
for s in ax.spines.values():
    s.set_visible(False)
for g0, g1, gl in GROUPS:   # group separators, and group names at the left edge of the figure
    if g0:
        ax.axhline(g0 - 0.5, color='white', lw=2.2)
    y_mid = ax.transData.transform((0, (g0 + g1 - 1) / 2))[1]
    fig.text(0.012, fig.transFigure.inverted().transform((0, y_mid))[1], gl, rotation=90, rotation_mode='anchor', ha='center', va='top',
             fontsize=5.6, color='#595959', linespacing=1.0)
cax = fig.add_axes([0.895, 0.43, 0.018, 0.5])
cb = fig.colorbar(im, cax=cax); cb.set_ticks([0, 0.5, 1]); cb.set_ticklabels(['0', '0.5', '1'])
cb.outline.set_linewidth(0.5); cb.ax.tick_params(length=2, width=0.5)
cax.set_ylabel('Share of models within $\\pm$0.02 of target', fontsize=6)
fig.text(0.012, 0.975, 'a', fontsize=8, fontweight='bold', va='top')

axb = fig.add_axes([0.255, 0.075, 0.62, 0.25])
NOISES = [('random', 'Random'), ('hard', 'Look-alike'), ('mixed', 'Mixed'), ('llm', 'LLM annotation')]
METHS = [('nira', 'NIRA (ours)', METHOD_STYLE['M4n_em_namehard']['color']),
         ('npem2', 'Kernel-free EM, 2 classes', '#8FB9C9'), ('npem3', 'Kernel-free EM, 3 classes', '#1E4E62')]
rng = np.random.default_rng(0)
for gi, (noise, nlab) in enumerate(NOISES):
    for mi, (meth, mlab, col) in enumerate(METHS):
        v = np.array(starts.get((meth, noise), []))
        if not len(v):
            continue
        x = gi + (mi - 1) * 0.27 + rng.uniform(-0.08, 0.08, len(v))
        axb.scatter(x, v, s=3.5, color=col, lw=0, alpha=0.75, zorder=3, label=mlab if gi == 0 else None)
        axb.plot([gi + (mi - 1) * 0.27 - 0.11, gi + (mi - 1) * 0.27 + 0.11], [np.median(v)] * 2, color='#1A1A1A',
                 lw=0.8, zorder=4)
axb.set_xticks(range(len(NOISES))); axb.set_xticklabels([n[1] for n in NOISES])
axb.set_xlim(-0.55, len(NOISES) - 0.45)
axb.set_ylabel('Coverage range\nover EM starts')
axb.legend(loc='upper left', ncol=3, handletextpad=0.2, columnspacing=1.0, markerscale=2.2, frameon=False,
           bbox_to_anchor=(0.0, 1.13))
fig.text(0.012, 0.345, 'b', fontsize=8, fontweight='bold', va='top')
print('models per condition:', {c[2].replace(chr(10), ' '): sum(1 for k in runs if k[2] == c[0] and c[1] in runs[k])
                                for c in CONDS}, '| start ranges:', {k: len(v) for k, v in starts.items()})
base = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'fig7_same_inputs')
# These panels have different inferential roles and intentionally unequal heights.
# Their plot areas share left and right edges and width. The colorbar is not a panel.
require_matplotlib_panel_alignment(fig, axes=[ax, axb], panel_ids=['a', 'b'],
                                   column_groups=[['a', 'b']], tolerance_pt=1.5,
                                   json_out=base + '.alignment.json', overlay_svg=base + '.alignment.svg', strict=True)
fig.savefig(base + '.pdf')
fig.savefig(base + '.svg')
fig.savefig(base + '.png', dpi=600)
fig.savefig(base + '.tiff', dpi=600, pil_kwargs={'compression': 'tiff_lzw'})
plt.close(fig)
print('saved', base + '.pdf')
