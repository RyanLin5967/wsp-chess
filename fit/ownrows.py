"""Loads labelled rows (features + target) into the fitter's window format.
"""
import hashlib
import numpy as np

SPLIT_SEED = 5
HOLD = 0.1
OUTCOMES = (0.0, 0.5, 1.0)


def digest(path):
    with open(path, 'rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def take(rows, ptr, idx):
    """CSR gather for positions idx (any order): (rows, ptr) rebased to 0."""
    lo, hi = ptr[idx], ptr[idx + 1]
    ln = (hi - lo).astype(np.int64)
    p = np.zeros(len(idx) + 1, np.int64); np.cumsum(ln, out=p[1:])
    sel = np.repeat(lo - p[:-1], ln) + np.arange(p[-1])
    return np.asarray(rows[sel]), p


def pav3(means, counts):
    """exact weighted least-squares nondecreasing fit over the class means (pool adjacent violators)."""
    vals, wts, cnt = [], [], []
    for v, w in zip(means, counts):
        vals.append(float(v)); wts.append(float(w)); cnt.append(1)
        while len(vals) > 1 and vals[-2] > vals[-1]:
            v2, w2, c2 = vals.pop(), wts.pop(), cnt.pop()
            vals[-1] = (vals[-1] * wts[-1] + v2 * w2) / (wts[-1] + w2); wts[-1] += w2; cnt[-1] += c2
    return np.repeat(vals, cnt)


class Rows:
    def __init__(self, path, lam=0.0, seed=SPLIT_SEED, hold=HOLD):
        z = np.load(path, allow_pickle=False)
        need = ('ra', 'pa', 'rb', 'pb', 'stack', 'score', 'result', 'fen')
        miss = [k for k in need if k not in z.files]
        if miss:
            raise SystemExit(f'REFUSE: {path} lacks {miss} (needs ts_gen2.py layout)')
        self.path = str(path)
        self.ra = z['ra'].astype(np.int32); self.pa = z['pa'].astype(np.int64)
        self.rb = z['rb'].astype(np.int32); self.pb = z['pb'].astype(np.int64)
        self.stack = z['stack'].astype(np.int64); self.score = z['score'].astype(np.float64)
        self.result = z['result'].astype(np.float64); self.fen = z['fen']
        n = self.n = len(self.score)
        if n == 0:
            raise SystemExit('REFUSE: zero rows')
        if len(self.pa) != n + 1 or len(self.pb) != n + 1 or self.pa[-1] != len(self.ra) or self.pb[-1] != len(self.rb):
            raise SystemExit('REFUSE: CSR pointers do not match the row count')
        if len(self.stack) != n or len(self.result) != n or len(self.fen) != n:
            raise SystemExit('REFUSE: column lengths differ')
        if not np.isfinite(self.score).all():
            raise SystemExit('REFUSE: non-finite score')
        if not np.isin(self.result, (-1.0,) + OUTCOMES).all():
            raise SystemExit('REFUSE: result outside {-1, 0, 0.5, 1}')
        if self.stack.min() < 0 or self.stack.max() >= 192:
            raise SystemExit('REFUSE: stack outside 0..191')
        perm = np.random.default_rng(seed).permutation(n); nh = int(n * hold)
        self.val = np.sort(perm[:nh]); self.train = np.sort(perm[nh:])
        if len(self.val) == 0 or len(self.train) == 0:
            raise SystemExit('REFUSE: empty train or validation split')
        self.lam = float(lam)
        if not 0.0 <= self.lam <= 1.0:
            raise SystemExit('REFUSE: --outcome-lambda must be in [0, 1]')
        # outcome map on TRAIN rows only
        tr_r, tr_s = self.result[self.train], self.score[self.train]
        counts = np.array([(tr_r == o).sum() for o in OUTCOMES], np.float64)
        means = np.array([tr_s[tr_r == o].mean() if c else np.nan for o, c in zip(OUTCOMES, counts)])
        if self.lam > 0 and (counts == 0).any():
            raise SystemExit(f'REFUSE: outcome-lambda > 0 but a result class has no train rows {dict(zip(OUTCOMES, counts))}')
        ok = counts > 0
        v = np.full(3, np.nan); v[ok] = pav3(means[ok], counts[ok])
        self.vmap = v
        self.y = self.score.copy()
        has = self.result >= 0
        if self.lam > 0:
            vr = v[np.searchsorted(np.array(OUTCOMES), self.result[has])]
            self.y[has] = (1 - self.lam) * self.score[has] + self.lam * vr
        self.info = {'rows': int(n), 'train': int(len(self.train)), 'validation': int(len(self.val)), 'split_seed': seed, 'hold': hold,
                     'outcome_lambda': self.lam, 'with_outcome_train': int(counts.sum()),
                     'outcome_map_raw_units': {str(o): (None if np.isnan(x) else float(x)) for o, x in zip(OUTCOMES, v)},
                     'outcome_class_train_counts': {str(o): int(c) for o, c in zip(OUTCOMES, counts)},
                     'outcome_class_train_means': {str(o): (None if np.isnan(m) else float(m)) for o, m in zip(OUTCOMES, means)},
                     'target': 'y = (1-L)*score + L*v(result) where result >= 0, y = score on deviations; v = PAV-monotone class means on TRAIN'}

    def csr(self, idx):
        ra, pa = take(self.ra, self.pa, idx); rb, pb = take(self.rb, self.pb, idx)
        return ra, pa, rb, pb
