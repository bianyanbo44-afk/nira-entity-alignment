# Scalability of NIRA's calibration: wall-clock time of each step against
# the candidate-pool size and the number of seeds, on random embeddings (d = 300) and random sparse name vectors of the
# sparsity seen on DBP15K (about 12 bigrams per name), so no benchmark data are needed. The EM, the kernels and the
# weighted quantile are the ones of robust_sweep.py; the alignment scores are computed in chunks, as a base model would.
# usage: python -I scalability.py <out.json> [--threads 8]
import argparse, json, os, sys, time
ap = argparse.ArgumentParser()
ap.add_argument('out'); ap.add_argument('--threads', type=int, default=8)
args = ap.parse_args()
for var in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[var] = str(args.threads)
import numpy as np
import scipy.sparse as sp

sys.stdout.reconfigure(encoding='utf-8')
D, VOCAB, NNZ, K, PAIRS, B, ITERS = 300, 5000, 12, 5, 20000, 40, 300


def rows_per_chunk(pool):
    """score blocks of at most about 400 MB (float32), as a base model scoring against a large pool would"""
    return max(50, min(2000, int(1.0e8 // pool)))


def edges(x, nb=B):
    e = np.unique(np.quantile(x, np.linspace(0, 1, nb + 1)))
    if len(e) < 3: e = np.linspace(x.min() - 1e-6, x.max() + 1e-6, nb + 1)
    e[0], e[-1] = -np.inf, np.inf
    return e


def _bins(x, e):
    return np.clip(np.searchsorted(e, x, side='right') - 1, 0, len(e) - 2)


def _hist(idx, size, w=None):
    h = np.bincount(idx, weights=w, minlength=size) + 1e-3
    return h / h.sum()


def em_multi(s, v, kernels, iters=ITERS):
    es = edges(np.concatenate([s] + [k[0] for k in kernels])); ev = edges(np.concatenate([v] + [k[1] for k in kernels]))
    si, vi = _bins(s, es), _bins(v, ev); ns, nv = len(es) - 1, len(ev) - 1
    a = np.stack([_hist(_bins(ks, es), ns)[si] * _hist(_bins(kv, ev), nv)[vi] for ks, kv in kernels])
    p = np.full(len(s), 0.8); beta = np.full(len(kernels), 1.0 / len(kernels)); e = 0.2
    for _ in range(iters):
        fc = _hist(si, ns, p); gc = _hist(vi, nv, p)
        mix = (beta[:, None] * a).sum(0)
        lc = (1 - e) * fc[si] * gc[vi]
        p = lc / (lc + e * mix)
        resp = (1 - p)[None, :] * beta[:, None] * a / mix[None, :]
        e = float(np.clip(1 - p.mean(), 1e-3, 0.95))
        beta = np.clip(resp.sum(1) / max((1 - p).sum(), 1e-9), 0.01, 0.99); beta /= beta.sum()
    return p, e, beta


def wquantile(a, w, level):
    o = np.argsort(a); a, w = a[o], w[o]
    c = np.cumsum(w) / (w.sum() + w.max())
    k = np.searchsorted(c, level)
    return a[k] if k < len(a) else np.inf


def names(m, rng):
    rows = np.repeat(np.arange(m), NNZ); cols = rng.integers(0, VOCAB, m * NNZ)
    X = sp.csr_matrix((np.ones(m * NNZ, np.float32), (rows, cols)), shape=(m, VOCAB))
    norm = np.sqrt(np.asarray(X.multiply(X).sum(1)).ravel()); norm[norm == 0] = 1
    return sp.diags(1 / norm) @ X


def run(n_seeds, pool, rng):
    t = {}
    CHUNK = rows_per_chunk(pool)
    L = rng.standard_normal((n_seeds, D), dtype=np.float32); R = rng.standard_normal((pool, D), dtype=np.float32)
    L /= np.linalg.norm(L, axis=1, keepdims=True); R /= np.linalg.norm(R, axis=1, keepdims=True)
    NL, NR = names(n_seeds, rng), names(pool, rng); NRt = NR.T.tocsc()
    obs = rng.integers(0, pool, n_seeds)
    t0 = time.perf_counter()   # seed scores in both views
    s_obs = np.einsum('ij,ij->i', L, R[obs]); v_obs = np.asarray(NL.multiply(NR[obs]).sum(1)).ravel()
    t['seed_scores'] = time.perf_counter() - t0
    t0 = time.perf_counter()   # structure-hard kernel: top-(k+1) of every seed source under s
    top_s = np.empty((n_seeds, K + 1), np.int64)
    for c in range(0, n_seeds, CHUNK):
        X = L[c:c + CHUNK] @ R.T
        top_s[c:c + CHUNK] = np.argpartition(-X, K + 1, axis=1)[:, :K + 1]
    t['kernel_structure_hard'] = time.perf_counter() - t0
    t0 = time.perf_counter()   # name-hard kernel: top-(k+1) under v
    top_v = np.empty((n_seeds, K + 1), np.int64)
    for c in range(0, n_seeds, CHUNK):
        X = (NL[c:c + CHUNK] @ NRt).toarray()
        top_v[c:c + CHUNK] = np.argpartition(-X, K + 1, axis=1)[:, :K + 1]
    t['kernel_name_hard'] = time.perf_counter() - t0
    t0 = time.perf_counter()   # random kernel and the scores of all kernel pairs
    ri = rng.integers(0, n_seeds, PAIRS); rj = rng.integers(0, pool, PAIRS)
    hi = np.repeat(np.arange(n_seeds), K); hj = top_s[:, :K].ravel(); vj = top_v[:, :K].ravel()
    kern = []
    for i_, j_ in ((ri, rj), (hi, hj), (hi, vj)):
        kern.append((np.einsum('ij,ij->i', L[i_], R[j_]), np.asarray(NL[i_].multiply(NR[j_]).sum(1)).ravel()))
    t['kernel_scores'] = time.perf_counter() - t0
    t0 = time.perf_counter(); p, e, b = em_multi(s_obs, v_obs, kern); t['em'] = time.perf_counter() - t0
    t0 = time.perf_counter(); tau = -wquantile(-s_obs, p, 0.9); t['weighted_quantile'] = time.perf_counter() - t0
    t0 = time.perf_counter()   # prediction sets of 1,000 test entities (scores against the whole pool)
    Q = rng.standard_normal((1000, D), dtype=np.float32); Q /= np.linalg.norm(Q, axis=1, keepdims=True)
    for c in range(0, 1000, CHUNK):
        sizes = ((Q[c:c + CHUNK] @ R.T) >= tau).sum(1)
    t['sets_per_1000_test'] = time.perf_counter() - t0
    t['calibration_total'] = sum(t[k] for k in ('seed_scores', 'kernel_structure_hard', 'kernel_name_hard',
                                                'kernel_scores', 'em', 'weighted_quantile'))
    return t


rng = np.random.default_rng(20261206)
out = []
for n_seeds, pool in [(3000, 10_000), (3000, 100_000), (3000, 1_000_000), (300, 100_000), (30_000, 100_000)]:
    r = run(n_seeds, pool, rng); r.update(n_seeds=n_seeds, pool=pool, threads=args.threads)
    out.append(r)
    print(f'n={n_seeds:>6} pool={pool:>9}: ' + ', '.join(f'{k} {v:.2f}s' for k, v in r.items() if isinstance(v, float)),
          flush=True)
json.dump(out, open(args.out, 'w', encoding='utf-8'), indent=1)
print('->', args.out)
