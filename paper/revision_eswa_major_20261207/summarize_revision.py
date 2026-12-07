"""Reproduce revision tables from saved split results and reference diagnostics."""
from pathlib import Path
import csv
import json
import re
import numpy as np

HERE = Path(__file__).resolve().parent
PAPER = HERE.parent
BASE = PAPER.parent
TABLES = PAPER / 'tables'
CONDS = [('syn0.2', 'random', r'Random, $\eta=0.2$'), ('syn0.5', 'random', r'Random, $\eta=0.5$'),
         ('syn0.5', 'hard', 'Look-alike'), ('syn0.5', 'mixed', 'Mixed'), ('llm', 'llm', 'LLM annotation')]


def dump_csv(path, rows):
    if not rows:
        return
    fields = sorted(set().union(*(r.keys() for r in rows)))
    with path.open('w', newline='', encoding='utf-8-sig') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader(); writer.writerows(rows)


def main():
    files = list((BASE / 'pilot/runs/label_free_v3/main').rglob('*_results.json'))
    runs = []
    for p in files:
        m = re.match(r'(zh_en|ja_en|fr_en|fbdb)_(syn0\.2|syn0\.5|llm)_s(\d+)_results\.json', p.name)
        if m:
            runs.append((p.parent.name, *m.groups(), json.loads(p.read_text(encoding='utf-8'))))
    assert len(runs) == 72
    summary = {'calibration': [], 'decision': [], 'kernels': [], 'quantile_checks': {}}
    rows = []
    table = 'Condition & Model means & NIRA 5th--95th & Oracle 5th--95th & Below 0.88 (\\%) \\\\\n\\midrule\n'
    for cond, kind, label in CONDS:
        samples, oracle, means, model_sds = [], [], [], []
        for mo, sp, co, seed, r in runs:
            key = f'dot|{kind}|ncal3000'
            if co != cond or key not in r['results']:
                continue
            b = r['results'][key]
            v = [s['M4n_em_namehard']['cov'] for s in b['splits']]
            o = [s['M0_oracle']['cov'] for s in b['splits']]
            means.append(float(np.mean(v))); model_sds.append(float(np.std(v, ddof=1)))
            samples += v; oracle += o
            rows += [dict(model=mo, benchmark=sp, training_seed=seed, condition=kind, noise=cond,
                          draw=i, nira_coverage=s['M4n_em_namehard']['cov'], oracle_coverage=s['M0_oracle']['cov'])
                     for i, s in enumerate(b['splits'])]
        q = np.quantile(samples, [.05, .95]); oq = np.quantile(oracle, [.05, .95])
        rec = dict(condition=kind, noise=cond, model_mean_range=[min(means), max(means)],
                   coverage_quantiles_05_95=q.tolist(), oracle_quantiles_05_95=oq.tolist(),
                   coverage_range=[min(samples), max(samples)], model_sd_range=[min(model_sds), max(model_sds)],
                   below_088_count=sum(x < .88 for x in samples), draws=len(samples))
        summary['calibration'].append(rec)
        table += f'{label} & {min(means):.3f}--{max(means):.3f} & {q[0]:.3f}--{q[1]:.3f} & {oq[0]:.3f}--{oq[1]:.3f} & {100 * rec["below_088_count"] / len(samples):.1f} \\\\\n'
    (TABLES / 'tab_calibration_variation.tex').write_text(table + '\\bottomrule\n', encoding='utf-8')
    dump_csv(HERE / 'calibration_split_values.csv', rows)

    decision_rows = []
    for sp in ['zh_en', 'ja_en', 'fr_en']:
        for mo in ['rule', 'pmf']:
            vals = [s['M4n_em_namehard'] for m, p, co, sd, r in runs if m == mo and p == sp and co == 'llm'
                    for s in r['results']['csls|llm|ncal3000']['splits']]
            r = float(np.mean([v['dec_merge'] for v in vals])); p = float(np.mean([v['dec_wrong'] for v in vals]))
            costs = {str(c): float(np.mean([c * v['dec_wrong'] + 1 - v['dec_merge'] for v in vals])) for c in [1, 5, 10, 20, 50]}
            summary['decision'].append(dict(model=mo, benchmark=sp, merge_rate=r, wrong_incidence=p,
                                            costs=costs, break_even_cost_ratio=r / p,
                                            cost5_draw_range=[min(5*v['dec_wrong']+1-v['dec_merge'] for v in vals),
                                                              max(5*v['dec_wrong']+1-v['dec_merge'] for v in vals)]))
            decision_rows += [dict(model=mo, benchmark=sp, record=i, merge_rate=v['dec_merge'],
                                  wrong_incidence=v['dec_wrong'], cost5=5*v['dec_wrong']+1-v['dec_merge']) for i,v in enumerate(vals)]
    table = ('Cost ratio $c_w/c_r$ & \\multicolumn{2}{c}{ZH--EN} & \\multicolumn{2}{c}{JA--EN} & \\multicolumn{2}{c}{FR--EN} \\\\\n'
             '\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}\n & RULE & PMF & RULE & PMF & RULE & PMF \\\\\n\\midrule\n')
    for ratio in [1, 5, 10, 20, 50]:
        table += str(ratio) + ' & ' + ' & '.join(f'{d["costs"][str(ratio)]:.3f}' for d in summary['decision']) + ' \\\\\n'
    table += '\\midrule\nBreak-even ratio & ' + ' & '.join(f'{d["break_even_cost_ratio"]:.1f}' for d in summary['decision']) + ' \\\\\n'
    table += 'Cost range, ratio 5 & ' + ' & '.join(f'{d["cost5_draw_range"][0]:.3f}--{d["cost5_draw_range"][1]:.3f}' for d in summary['decision']) + ' \\\\\n\\bottomrule\n'
    (TABLES / 'tab_decision_cost.tex').write_text(table, encoding='utf-8')
    dump_csv(HERE / 'decision_split_values.csv', decision_rows)

    kernel_rows = []
    diag = BASE / 'pilot/runs/label_free_v4_eswa/kernel_diagnostics'
    diag_files = sorted(diag.glob('*.json'))
    if len(diag_files) == 16 and all(json.loads(p.read_text(encoding='utf-8')).get('protocol_version') == 2 for p in diag_files):
        for p in diag_files:
            kernel_rows += json.loads(p.read_text(encoding='utf-8'))['records']
        table = ('Mechanism & True pairs in hard kernels (\\%) & KS, $s$ / $v$ & TV, joint / product & Cov. / purged & $|\\Delta$cov.$|$ \\\\\n\\midrule\n')
        for kind, label in [('random','Random'),('hard','Look-alike'),('mixed','Mixed'),('llm','LLM annotation')]:
            rs = [r for r in kernel_rows if r['mechanism'] == kind]
            fields = ['structure_true_pair_fraction', 'name_true_pair_fraction', 'ks_alignment', 'ks_name', 'tv_joint_reference',
                      'tv_product_reference', 'cov', 'gold_purged_cov', 'gold_purged_cov_change', 'cdf_gap']
            rec = {'mechanism':kind, 'draws':len(rs)}
            for field in fields:
                vals = [r[field] for r in rs]
                rec[field] = {'mean':float(np.mean(vals)), 'min':min(vals), 'max':max(vals)}
            rec['absolute_cov_change_mean'] = float(np.mean([abs(r['gold_purged_cov_change']) for r in rs]))
            summary['kernels'].append(rec)
            get = lambda k: rec[k]['mean']
            table += f'{label} & {100*get("structure_true_pair_fraction"):.1f} / {100*get("name_true_pair_fraction"):.1f} & {get("ks_alignment"):.3f} / {get("ks_name"):.3f} & {get("tv_joint_reference"):.3f} / {get("tv_product_reference"):.3f} & {get("cov"):.3f} / {get("gold_purged_cov"):.3f} & {rec["absolute_cov_change_mean"]:.3f} \\\\\n'
        (TABLES / 'tab_kernel_approximation.tex').write_text(table+'\\bottomrule\n', encoding='utf-8')
        for count in ['250','3000']:
            vals = [r['reference_quantile_checks'][count][method]['exact_coverage'] - r['reference_quantile_checks'][count][method]['interpolated_coverage']
                    for r in kernel_rows for method in ['oracle','split']]
            summary['quantile_checks'][count] = dict(min=min(vals), max=max(vals), mean_abs=float(np.mean(np.abs(vals))))
        flat = [{k:v for k,v in r.items() if not isinstance(v,dict)} for r in kernel_rows]
        dump_csv(HERE / 'kernel_diagnostic_values.csv', flat)
    (HERE / 'revision_numbers.json').write_text(json.dumps(summary,indent=2), encoding='utf-8')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
