#!/usr/bin/env python3
"""Compiles knowledge.json exactly into an NNUE net (the starting net). No input net: every weight is constructed here.
Linear terms go into feature-transformer lanes with gate bias 255; the output is U(side to move) - U(other side); hidden layers start at zero.

    python compile_seed.py --out DIR [--check 400]
"""
import argparse, hashlib, json, os, random, struct, sys, time
from pathlib import Path
import numpy as np
import chess

HERE = Path(__file__).resolve().parent
PURE = HERE.parent
sys.path.insert(0, os.environ.get('NNUE_FMT', str(PURE.parent / 'b2')))      # features.py, nnue_io.py (not included)
import features as F                                                         # noqa: E402  (exact SFNNv20 feature indexing; format code)
import nnue_io                                                               # noqa: E402

KN = json.loads((PURE / 'knowledge.json').read_text())
W = 227                                     # fc_0 skip units per E (w30 - w31)
FULL_HDR = dict(version=0x6a448afa, hash=2588920678, lst_hash=1517990373, raw=192, stored=192, ft_hash=2735082389, fc_hash=1664315670)
PACK_HASH = dict(whole=2588918342, ft=2735080085, fc=1664315702)            # work/engine/base/hashes.json (base_c1, L1=128)
NPAIR = 64
OWN = {'P': 0, 'N': 2, 'B': 4, 'R': 6, 'Q': 8}
ENEMY = {'P': 1, 'N': 3, 'B': 5, 'R': 7, 'Q': 9}
KPL = 10


def row(block, v, plane, os_):
    return F.PSQ_BASE + block * F.PSQ_BLOCK + v * 704 + plane * 64 + os_


def own_king_sq(v):
    return (7 - v // 4) * 8 + (7 - v % 4)


def ctrl(t, s):
    if t == 'N':
        return chess.popcount(chess.BB_KNIGHT_ATTACKS[s])
    d = chess.popcount(chess.BB_DIAG_ATTACKS[s][0]); o = chess.popcount(chess.BB_RANK_ATTACKS[s][0] | chess.BB_FILE_ATTACKS[s][0])
    return {'B': d, 'R': o, 'Q': d + o}[t]


def check_geometry():
    """bucket v's own king sits on oriented square own_king_sq(v), for every king square and perspective (vs features.py)."""
    for persp in (chess.WHITE, chess.BLACK):
        pb = int(persp == chess.BLACK); flip = 56 * pb
        for k in range(64):
            v = F.KING_BUCKETS[k ^ flip] // 704
            assert (k ^ F.ORIENT[k] ^ flip) == own_king_sq(v), (persp, k)


def ip_max(c, kcoef):
    """max over reachable own piece sets of sum(coef): c[t] = coefficients over 64 oriented squares (pawns: ranks 2-7 only), <= 8 pawns,
    base N,B,R = 2, Q = 1, plus (8 - pawns) promoted pieces of any type; squares shared across types allowed (conservative)."""
    s = {t: np.sort(c[t])[::-1] for t in c}
    pre = {t: np.r_[0, np.cumsum(s[t])] for t in c}
    best = -1
    for nP in range(9):
        cnt = {'N': 2, 'B': 2, 'R': 2, 'Q': 1}
        tot = pre['P'][nP] + sum(pre[t][cnt[t]] for t in cnt)
        for _ in range(8 - nP):
            t = max(cnt, key=lambda t: s[t][cnt[t]]); tot += s[t][cnt[t]]; cnt[t] += 1
        best = max(best, tot)
    return int(best + kcoef)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); ap.add_argument('--check', type=int, default=400)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    check_geometry()
    K = KN; MAT = K['material']; MOB = K['mobility']; KS = K['king_safety']; PW = K['pawns']
    koff = -min(min(min(r) for r in K['pst'][t]) for t in ('K_mg', 'K_eg'))
    # ---------------- per-row values in oriented feature space ----------------
    pos = np.zeros((3, 32, 5, 64), np.int64); kval = np.zeros((3, 32), np.int64); pen = np.zeros((3, 32, 5, 64), np.int64)
    types = ['P', 'N', 'B', 'R', 'Q']
    for blk in range(3):
        sh = KS['shield'][str(blk)]; tro = KS['tropism'][str(blk)]; ktab = K['pst'][KS['king_table'][str(blk)]]
        for v in range(32):
            ok = own_king_sq(v); rk, fk = ok // 8, ok % 8
            kval[blk, v] = ktab[rk][fk] + koff
            for s in range(64):
                r, f = s // 8, s % 8
                if s == ok:
                    continue
                if 1 <= r <= 6:
                    val = MAT['P'] + K['pst']['P'][r][f]
                    if abs(f - fk) <= 1 and r - rk in (1, 2):
                        val += sh[r - rk - 1]
                    pos[blk, v, 0, s] = val
                for i, t in enumerate(types[1:], 1):
                    val = MAT[t] + MOB['control_weight'][t] * (ctrl(t, s) - MOB['control_baseline'][t])
                    if t == 'R':
                        val += K['pst']['R'][r][f]
                    pos[blk, v, i, s] = val
                    if max(abs(r - rk), abs(f - fk)) <= KS['tropism_radius']:
                        pen[blk, v, i, s] = tro[t]
    assert pos.min() >= 0 and kval.min() >= 0 and pen.min() >= 0
    # ---------------- penalty lane bound: tropism (enemy pieces) + doubled pawns ----------------
    dbl = -PW['doubled_per_same_file_pair']
    # max over <= 8 own pawns, <= 6 per file (ranks 2-7), of sum_f C(n_f, 2): brute force over all file compositions (= 15 + 1 = 16)
    best_pairs = max(sum(k * (k - 1) // 2 for k in comp) for comp in _compositions(8, 6))
    pen_max = max(ip_max({t: pen[b, v, i] for i, t in enumerate(types)}, 0) for b in range(3) for v in range(32)) + dbl * best_pairs
    B = pen_max + 1
    if B > 127:
        raise SystemExit(f'REFUSE: penalty lane bound {pen_max} does not fit one lane')
    # ---------------- positive lanes: split each feature value over L lanes, prove the bound ----------------
    off = (np.arange(pos.size).reshape(pos.shape) * 7) % 997
    koffs = (np.arange(kval.size).reshape(kval.shape) * 11) % 997
    nslots_other = 1 + 1 + 8 + 8 + 2 + 8
    L = None
    for Lc in range(4, NPAIR - nslots_other + 1):
        lanes = []; ok_all = True
        for l in range(Lc):
            c = pos // Lc + (((l - off) % Lc) < (pos % Lc)); kc = kval // Lc + (((l - koffs) % Lc) < (kval % Lc))
            bnd = max(ip_max({t: c[b, v, i] for i, t in enumerate(types)}, kc[b, v]) for b in range(3) for v in range(32))
            if bnd > 126 or c.max() > 63:
                ok_all = False; break
            lanes.append((c, kc, bnd))
        if ok_all:
            L = Lc; break
    if L is None:
        raise SystemExit('REFUSE: no lane count fits')
    print('positive lanes', L, 'max bound', max(x[2] for x in lanes), 'penalty bound', pen_max, flush=True)
    # ---------------- build the full net ----------------
    n = nnue_io.Net()
    n.version, n.hash, n.lst_hash = FULL_HDR['version'], FULL_HDR['hash'], FULL_HDR['lst_hash']
    n.raw_stacks, n.stored, n.ft_hash = FULL_HDR['raw'], FULL_HDR['stored'], FULL_HDR['ft_hash']
    n.desc = b'seed: written terms (knowledge.json) compiled exactly; no weight, label or row from any other engine'
    n.fallback = np.arange(192, dtype=np.uint16)
    n.ft_b = np.zeros(1024, np.int16); n.ft_w = np.zeros((nnue_io.NIN, 1024), np.int8)
    slots = []                                # (j, kind, fc0 weight in skip units)

    def every(plane, fn, col, val_fn):
        for b in range(3):
            for v in range(32):
                for s in range(64):
                    w = val_fn(b, v, s)
                    if w and fn(b, v, s):
                        n.ft_w[row(b, v, plane, s), col] = w

    j = 0
    for l, (c, kc, bnd) in enumerate(lanes):
        for b in range(3):
            for v in range(32):
                for i, t in enumerate(types):
                    n.ft_w[row(b, v, OWN[t], np.arange(64)), j] = (2 * c[b, v, i]).astype(np.int8)
                n.ft_w[row(b, v, KPL, own_king_sq(v)), j] = 2 * kc[b, v]
        n.ft_b[j] = 2; n.ft_b[512 + j] = 255; slots.append((j, f'linear+{l} bound {bnd}', W)); j += 1
    # penalty lane
    for b in range(3):
        for v in range(32):
            for i, t in enumerate(types):
                if t != 'P':
                    n.ft_w[row(b, v, ENEMY[t], np.arange(64)), j] = (-2 * pen[b, v, i]).astype(np.int8)
    for s1 in range(8, 56):
        for s2 in range(s1 + 8, 56, 8):           # own pawns on the same oriented file
            n.ft_w[F.pp_idx(s1 - 8, s2 - 8), j] = -2 * dbl          # pp_idx includes PAIR_BASE; own pawn id = oriented square - 8
    n.ft_b[j] = 2 * B; n.ft_b[512 + j] = 255; slots.append((j, f'penalty B {B}', W)); j += 1
    # bishop pair ReLU
    bp = K['bishop_pair']['per_bishop_beyond_first']
    every(OWN['B'], lambda b, v, s: True, j, lambda b, v, s: 2 * bp)
    n.ft_b[j] = 2 * (1 - bp); n.ft_b[512 + j] = 255; slots.append((j, 'bishop pair', W)); j += 1
    pawnsq = lambda s: 1 <= s // 8 <= 6
    for g in range(8):                         # isolated pawns, oriented file g
        every(OWN['P'], lambda b, v, s: pawnsq(s) and s % 8 == g, j, lambda b, v, s: 4 * -PW['isolated_per_pawn'])
        every(OWN['P'], lambda b, v, s: pawnsq(s) and abs(s % 8 - g) == 1, 512 + j, lambda b, v, s: -128)
        n.ft_b[512 + j] = 128; slots.append((j, f'isolated file {g}', -W)); j += 1
    for g in range(8):                         # simplified passed pawns, oriented file g
        every(OWN['P'], lambda b, v, s: pawnsq(s) and s % 8 == g, j, lambda b, v, s: 4 * PW['passed_by_rank'][s // 8])
        every(ENEMY['P'], lambda b, v, s: pawnsq(s) and abs(s % 8 - g) <= 1, 512 + j, lambda b, v, s: -128)
        n.ft_b[512 + j] = 128; slots.append((j, f'passed file {g}', W)); j += 1
    bb = -MOB['bad_bishop_per_own_pawn_on_bishop_colour']
    for par in range(2):                       # bad bishop: own bishops x own pawns on the same square colour
        every(OWN['B'], lambda b, v, s: (s // 8 + s % 8) % 2 == par, j, lambda b, v, s: 32)
        every(OWN['P'], lambda b, v, s: pawnsq(s) and (s // 8 + s % 8) % 2 == par, 512 + j, lambda b, v, s: 16)
        slots.append((j, f'bad bishop parity {par}', -W * bb)); j += 1
    ro = MOB['rook_on_file_without_own_pawn']
    for g in range(8):                         # rook on a file without own pawns
        every(OWN['R'], lambda b, v, s: s % 8 == g, j, lambda b, v, s: 4 * ro)
        every(OWN['P'], lambda b, v, s: pawnsq(s) and s % 8 == g, 512 + j, lambda b, v, s: -128)
        n.ft_b[512 + j] = 128; slots.append((j, f'rook file {g}', W)); j += 1
    assert j <= NPAIR, j
    assert not n.ft_w[:, NPAIR:512].any() and not n.ft_w[:, 512 + NPAIR:].any()
    w30 = np.zeros(1024, np.int8); w31 = np.zeros(1024, np.int8)
    for (jj, _, wt) in slots:
        for col, sgn in ((jj, 1), (512 + jj, -1)):
            d = sgn * wt; hi = int(np.clip(d, -127, 127)); lo = hi - d
            assert -128 <= lo <= 127
            w30[col] = hi; w31[col] = lo
    n.stacks = []
    for _ in range(192):
        w0 = np.zeros((32, 1024), np.int8); w0[30] = w30; w0[31] = w31
        n.stacks.append({'hash': FULL_HDR['fc_hash'], 'b0': np.zeros(32, np.int32), 'w0': w0, 'b1': np.zeros(32, np.int32),
                         'w1': np.zeros((32, 64), np.int8), 'b2': np.zeros(1, np.int32), 'w2': np.zeros((1, 128), np.int8)})
    full = out / 'seed.full.nnue'
    sha_full = nnue_io.write(n, full)
    if nnue_io.read(full).ft_w.tobytes() != n.ft_w.tobytes():
        raise SystemExit('REFUSE: full net does not read back')
    packed = out / 'seed.packed.nnue'
    sha_packed = pack(full, packed)
    # ---------------- self-check: integer forward of the net in feature space == 227 * reference T ----------------
    sys.path.insert(0, str(HERE)); import refeval as R
    rng = random.Random(105); bad = []; done = 0
    cols = np.r_[np.arange(NPAIR), np.arange(512, 512 + NPAIR)]
    ftw = n.ft_w[:, cols].astype(np.int64); ftb = n.ft_b[cols].astype(np.int64)
    xin = np.r_[np.arange(NPAIR), np.arange(512, 512 + NPAIR)]
    w30l = w30[xin].astype(np.int64); w31l = w31[xin].astype(np.int64)
    while done < a.check:
        bd = random_position(rng)
        if bd is None or not R.in_envelope(bd):
            continue
        ys = []
        for rows in F.both(bd):
            acc = ftb + ftw[rows].sum(0)
            assert np.abs(acc).max() < 32768
            ys.append((np.clip(acc[:NPAIR], 0, 255) * np.clip(acc[NPAIR:], 0, 255)) >> 9)
        x = np.r_[ys[0], ys[1]]
        fw = int(w30l @ x - w31l @ x)
        if fw != W * R.T(bd):
            bad.append((bd.fen(), fw, W * R.T(bd)))
        done += 1
    rep = {'positive_lanes': L, 'lane_bounds': [x[2] for x in lanes], 'penalty_bound': pen_max, 'penalty_B': B, 'slots_used': j,
           'slots': [{'j': s[0], 'kind': s[1], 'fc0_weight': s[2]} for s in slots], 'king_offset': koff,
           'full': str(full), 'full_sha256': sha_full, 'packed': str(packed), 'packed_sha256': sha_packed,
           'knowledge_sha256': hashlib.sha256((PURE / 'knowledge.json').read_bytes()).hexdigest(),
           'selfcheck': {'positions': done, 'mismatch': len(bad), 'first': bad[:5]},
           'compiler_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
           'finished': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}
    (out / 'compile_report.json').write_text(json.dumps(rep, indent=1))
    print(json.dumps({k: rep[k] for k in ('positive_lanes', 'penalty_B', 'slots_used', 'full_sha256', 'packed_sha256', 'selfcheck')}), flush=True)
    if bad:
        raise SystemExit('REFUSE: self-check mismatch')


def _compositions(total, cap):
    def rec(k, left):
        if k == 0:
            yield ()
            return
        for x in range(min(cap, left) + 1):
            for rest in rec(k - 1, left - x):
                yield (x,) + rest
    return rec(8, total)


def random_position(rng):
    """seeded random legal play from the start (rules only); length 0-200 plies; promotions arise naturally."""
    b = chess.Board(); n = rng.randrange(0, 200)
    for _ in range(n):
        mv = list(b.legal_moves)
        if not mv:
            break
        b.push(rng.choice(mv))
    if b.is_game_over():
        return None
    return chess.Board(b.fen())


def pack(src, dst):
    """packs the wide net: pairs 64, base_c1 hashes; asserts every dropped value is zero."""
    N = NPAIR; mask = np.r_[np.arange(N), np.arange(512, 512 + N)]; dropped = np.delete(np.arange(1024), mask)
    with open(src, 'rb') as f, open(dst, 'wb') as d:
        version, _, dsz = struct.unpack('<III', f.read(12)); d.write(struct.pack('<III', version, PACK_HASH['whole'], dsz)); d.write(f.read(dsz))
        h = f.read(12); _, nraw, nst = struct.unpack('<III', h); d.write(h); d.write(f.read(nraw * 2))
        f.read(4); d.write(struct.pack('<I', PACK_HASH['ft']))
        bias = np.frombuffer(f.read(2048), '<i2'); assert not bias[dropped].any(); d.write(bias[mask].tobytes())
        for i in range(0, nnue_io.NIN, 256):
            cnt = min(256, nnue_io.NIN - i); rows = np.frombuffer(f.read(cnt * 1024), 'i1').reshape(cnt, 1024)
            assert not rows[:, dropped].any(); d.write(np.ascontiguousarray(rows[:, mask]).tobytes())
        for _ in range(nst):
            f.read(4); d.write(struct.pack('<I', PACK_HASH['fc'])); d.write(f.read(128))
            w0 = np.frombuffer(f.read(32 * 1024), 'i1').reshape(32, 1024); assert not w0[:, dropped].any()
            d.write(np.ascontiguousarray(w0[:, mask]).tobytes()); d.write(f.read(128 + 2048 + 4 + 128))
        assert f.read() == b''
    return hashlib.sha256(Path(dst).read_bytes()).hexdigest()


if __name__ == '__main__':
    main()
