"""Gold-labelled evaluation of reference-kernel approximations on frozen exports.

No labels are used by the ordinary calibration run. Gold labels are used only
to measure reference contamination/discrepancy and for the explicitly labelled
gold-purged reference comparison. Score matrices are opened read-only.
"""
from pathlib import Path
import argparse
import ast
import hashlib
import json
import os
import sys
import time

import numpy as np
import scipy.sparse as sp
from scipy.stats import ks_2samp

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import calibration_runtime as runtime

SOURCE = ROOT / 'scripts' / 'analyze_ext.py'
tree = ast.parse(SOURCE.read_text(encoding='utf-8'))
take = {'edges', 'hist', 'look', 'em_multi', 'wquantile', 'cdf_gap'}
ns = {'np': np}
exec(compile(ast.Module(body=[n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in take], type_ignores=[]), str(SOURCE), 'exec'), ns)
runtime.CONTEXT = ns


def name_view(ref, split):
    path = (ROOT / 'data' / 'FBDB15K/entity_names/tokens_norm.json' if split == 'fbdb'
            else ROOT / 'data/DBP15K/translated_ent_name' / f'dbp_{split}.json')
    names = {int(i): ts for i, ts in json.loads(path.read_text(encoding='utf-8'))}
    rows, cols, vals, vocab = [], [], [], {}
    for i, ent in enumerate(np.concatenate([ref[:, 0], ref[:, 1]])):
        counts = {}
        for word in names.get(int(ent), []):
            word = word.lower()
            for j in range(len(word) - 1):
                token = word[j:j + 2]
                counts[token] = counts.get(token, 0) + 1
        for token, count in counts.items():
            rows.append(i); cols.append(vocab.setdefault(token, len(vocab))); vals.append(count)
    n = len(ref)
    mat = sp.csr_matrix((np.asarray(vals, np.float32), (rows, cols)), shape=(2 * n, max(1, len(vocab))))
    norms = np.sqrt(np.asarray(mat.multiply(mat).sum(1)).ravel()); norms[norms == 0] = 1
    mat = sp.diags(1 / norms) @ mat
    left, right = mat[:n], mat[n:]
    top = np.empty((n, 6), np.int64)
    for start in range(0, n, 512):
        x = (left[start:start + 512] @ right.T).toarray()
        top[start:start + len(x)] = np.argpartition(-x, 6, axis=1)[:, :6]
    def score(i, j):
        return np.asarray(left[i].multiply(right[j]).sum(1)).ravel().astype(np.float32)
    return score, top, path


def joint(x, y, es, ev):
    z = np.histogram2d(x, y, bins=(es, ev))[0]
    return z / z.sum()


def discrepancy(observed, kernels, mixture):
    es = ns['edges'](np.concatenate([observed[0]] + [x[0] for x in kernels]), 8)
    ev = ns['edges'](np.concatenate([observed[1]] + [x[1] for x in kernels]), 8)
    actual = joint(*observed, es, ev)
    ref = np.zeros_like(actual); product = np.zeros_like(actual)
    for weight, kernel in zip(mixture, kernels):
        q = joint(*kernel, es, ev)
        ref += weight * q
        product += weight * np.outer(q.sum(1), q.sum(0))
    grid_s = np.sort(np.concatenate([observed[0]] + [k[0] for k in kernels]))
    grid_v = np.sort(np.concatenate([observed[1]] + [k[1] for k in kernels]))
    ks = []
    for dim, grid in enumerate((grid_s, grid_v)):
        actual_cdf = np.searchsorted(np.sort(observed[dim]), grid, side='right') / len(observed[dim])
        ref_cdf = sum(w * np.searchsorted(np.sort(k[dim]), grid, side='right') / len(k[dim])
                      for w, k in zip(mixture, kernels))
        ks.append(float(np.abs(actual_cdf - ref_cdf).max()))
    return dict(ks_alignment=ks[0], ks_name=ks[1],
                tv_joint_reference=float(.5 * np.abs(actual - ref).sum()),
                tv_product_reference=float(.5 * np.abs(actual - product).sum()))


def run_one(model, split, condition, draws, out):
    result = out / f'{model}_{split}_{condition}_s3408.json'
    if result.exists():
        data = json.loads(result.read_text(encoding='utf-8'))
        if data['draws'] == draws and data.get('protocol_version') == 2:
            return 'cached'
    stem = f'{model}_{split}_{condition}_s3408'
    export = ROOT / 'runs' / ('fbdb' if split == 'fbdb' else 'ext') / f'{stem}.npz'
    result_stem = ROOT / 'runs/label_free_v3/main' / model / f'{split}_{condition}_s3408'
    matrix_path = Path(str(result_stem) + '_dot.npy')
    with np.load(export) as data:
        ref = data['test_ill'].astype(np.int64)
    n = len(ref)
    temporary_matrix = not matrix_path.exists()
    if temporary_matrix:
        matrix_path = out / f'cache_{stem}_dot.npy'
        with np.load(export) as data:
            indices = data['ent_idx'].astype(np.int64)
            positions = {int(e): i for i, e in enumerate(indices)}
            embeddings = data['joint'].astype(np.float32)
        left = embeddings[[positions[int(e)] for e in ref[:, 0]]]
        right = embeddings[[positions[int(e)] for e in ref[:, 1]]]
        del embeddings
        target = np.lib.format.open_memmap(matrix_path, mode='w+', dtype=np.float32, shape=(n, n))
        for start in range(0, n, 1000):
            target[start:start + 1000] = left[start:start + 1000] @ right.T
        target.flush()
        del target, left, right
    matrix = np.load(matrix_path, mmap_mode='r')
    assert matrix.shape == (n, n)
    vscore, vtop, name_path = name_view(ref, split)
    top6 = np.empty((n, 6), np.int64); hard5 = np.empty((n, 5), np.int64)
    for start in range(0, n, 512):
        block = np.array(matrix[start:start + 512])
        top6[start:start + len(block)] = np.argpartition(-block, 6, axis=1)[:, :6]
        block[np.arange(len(block)), start + np.arange(len(block))] = -np.inf
        hard5[start:start + len(block)] = np.argpartition(-block, 5, axis=1)[:, :5]
    llm = {}
    label_path = None
    if condition == 'llm':
        label_path = ROOT / 'runs' / ('fbdb/llm/annot_fbdb.jsonl' if split == 'fbdb' else f'ext/llm/annot_{split}.jsonl')
        target_pos = {int(t): i for i, t in enumerate(ref[:, 1])}
        for line in label_path.read_text(encoding='utf-8').splitlines():
            z = json.loads(line)
            if z['part'] == 'cal' and z['choice'] is not None:
                llm[int(z['ref_index'])] = target_pos[int(z['choice'])]
    records = []
    verified = False
    for kind_index, kind in enumerate(('llm',) if condition == 'llm' else ('random', 'hard', 'mixed')):
        rng = np.random.default_rng(20261207 + 1009 * kind_index)
        for draw in range(draws):
            pool = np.array(sorted(llm)) if llm else np.arange(n)
            cal = rng.permutation(pool)[:3000]
            test = np.setdiff1d(np.arange(n), cal)
            if llm:
                obs = np.array([llm[int(i)] for i in cal], np.int64)
            else:
                obs = cal.copy()
                changed = rng.choice(len(cal), len(cal) // 2, replace=False)
                if kind == 'random':
                    obs[changed] = obs[changed][rng.permutation(len(changed))]
                else:
                    if kind == 'mixed':
                        random_sel, changed = changed[:len(changed) // 2], changed[len(changed) // 2:]
                        obs[random_sel] = obs[random_sel][rng.permutation(len(random_sel))]
                    for q in changed:
                        obs[q] = rng.choice(hard5[cal[q]])
            wrong = obs != cal
            ri = rng.choice(cal, 20000); rj = rng.integers(0, n, 20000)
            hi = np.repeat(cal, 5)
            hj = np.array([[t for t in top6[i] if t != obs[q]][:5] for q, i in enumerate(cal)]).ravel()
            vi = np.repeat(cal, 5)
            vj = np.array([[t for t in vtop[i] if t != obs[q]][:5] for q, i in enumerate(cal)]).ravel()
            pairs = [(ri, rj), (hi, hj), (vi, vj)]
            kernels = [(np.asarray(matrix[i, j]), vscore(i, j)) for i, j in pairs]
            s, v = np.asarray(matrix[cal, obs]), vscore(cal, obs)
            post, eta, beta = runtime.em_multi(s, v, kernels)
            if not verified:
                original = ns['em_multi'](s, v, kernels)
                assert np.max(np.abs(post - original[0])) < 1e-8
                assert abs(eta - original[1]) < 1e-8
                verified = True
            q = ns['wquantile'](-s, post, .9)
            cov = float(np.mean(np.asarray(matrix[test, test]) >= -q))
            purged = [(ks[i != j], kv[i != j]) for (ks, kv), (i, j) in zip(kernels, pairs)]
            pp, pe, pb = runtime.em_multi(s, v, purged)
            pq = ns['wquantile'](-s, pp, .9)
            pcov = float(np.mean(np.asarray(matrix[test, test]) >= -pq))
            mix = {'random': [1, 0, 0], 'hard': [0, 1, 0], 'mixed': [.5, .5, 0], 'llm': [0, 0, 1]}[kind]
            record = dict(model=model, split=split, condition=condition, mechanism=kind, draw=draw,
                          realised_noise=float(wrong.mean()), cov=cov, eta_hat=eta,
                          cdf_gap=ns['cdf_gap'](-s.astype(float), post, -s[~wrong].astype(float)),
                          gold_purged_cov=pcov, gold_purged_cov_change=pcov - cov,
                          gold_purged_eta=pe,
                          structure_true_pair_fraction=float((hi == hj).mean()),
                          name_true_pair_fraction=float((vi == vj).mean()),
                          random_true_pair_fraction=float((ri == rj).mean()))
            record.update(discrepancy((s[wrong], v[wrong]), kernels, mix))
            record['reference_quantile_checks'] = {}
            for count in (250, 3000):
                checks = {}
                for label, a in [('oracle', -np.asarray(matrix[cal[:count], cal[:count]])),
                                 ('split', -s[:count])]:
                    rank = int(np.ceil((count + 1) * .9))
                    exact = float(np.sort(a)[rank - 1]) if rank <= count else np.inf
                    interpolated = float(np.quantile(a, min(1, .9 * (1 + 1 / count))))
                    true_test = np.asarray(matrix[test, test])
                    checks[label] = dict(exact_coverage=float(np.mean(true_test >= -exact)),
                                         interpolated_coverage=float(np.mean(true_test >= -interpolated)))
                record['reference_quantile_checks'][str(count)] = checks
            records.append(record)
    result.write_text(json.dumps(dict(protocol_version=2, model=model, split=split, condition=condition, training_seed=3408,
                                     draws=draws, diagnostic_seed=20261207,
                                     protocol='fresh diagnostic draws, frozen inner-product matrix; gold is evaluation only',
                                     matrix=str(matrix_path), matrix_recomputed_from_frozen_export=temporary_matrix,
                                     export=str(export), names=str(name_path),
                                     label_file=str(label_path) if label_path else None,
                                     reference_em_equivalence_verified=verified, records=records), indent=2), encoding='utf-8')
    del matrix
    if temporary_matrix:
        matrix_path.unlink()
    return 'done'


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--draws', type=int, default=5)
    parser.add_argument('--model', choices=['rule', 'pmf'])
    parser.add_argument('--split', choices=['zh_en', 'ja_en', 'fr_en', 'fbdb'])
    parser.add_argument('--condition', choices=['syn0.5', 'llm'])
    args = parser.parse_args()
    out = ROOT / 'runs/label_free_v4_eswa/kernel_diagnostics'
    out.mkdir(parents=True, exist_ok=True)
    start = time.time()
    for model in ([args.model] if args.model else ['rule', 'pmf']):
        for split in ([args.split] if args.split else ['zh_en', 'ja_en', 'fr_en', 'fbdb']):
            for condition in ([args.condition] if args.condition else ['syn0.5', 'llm']):
                state = run_one(model, split, condition, args.draws, out)
                print(f'{model} {split} {condition} {state}, {time.time() - start:.1f}s', flush=True)
