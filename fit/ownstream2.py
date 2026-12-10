"""ownstream.py with the block-solver settings as flags (--ridge --prox --maxit --steps; defaults identical).

    python ownstream2.py fit --rows ROWS.npz --seed NET.nnue --out DIR --outcome-lambda 0.3 --passes 1 --window 524288 --freebias
"""
import argparse, hashlib, json, os, re, subprocess, sys, time
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
ORIGINAL = Path.home() / 'sf-wsp/research/stream-all-layers'
ALLFIX = Path.home() / 'sf-wsp/deep2/F/allfix'
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(ORIGINAL))
import stream                                                 # noqa: E402
import ownrows                                                # noqa: E402
STREAM_SHA = 'f3446c19662c44a8d91f28971895d58392600697c122b23093ed242d42ba312a'
fn, nnue_io, simnet, billion = stream.fn, stream.nnue_io, stream.simnet, stream.billion
BLOCKS = stream.base.BLOCKS
H = 64
# stream.base.export opens base.PARENT as its byte template and overwrites only the 64 stream lanes.
# The pinned stream.py points it at research/billion/run/mixed.nnue (a distilled nnue-pytorch net), so its description bytes leaked
# into every exported net. The template is now this track's pinned seed (same header, same zero off-lane regions; only the
# description differs). Refuse if the seed is not the pinned one.
SEED_TEMPLATE = HERE.parent / 's0/seed/seed.full.nnue'
SEED_TEMPLATE_SHA = '8b874c71846d7bf4953b4c3be4efa554794a87942ef7fe0c63360e681866a04f'
stream.base.PARENT = SEED_TEMPLATE


digest = ownrows.digest


# ------------------------------------------------------------------ gatefork's box and update (verbatim logic)
def proj(block, v):
    v = np.array(v, copy=True)
    if block in ('ftA', 'ftB'):
        v[:-1] = np.clip(v[:-1], -128, 127); v[-1] = np.clip(v[-1], -32768, 32767)
    elif block in ('fc0', 'fc1'):
        v[:, :, :-1] = np.clip(v[:, :, :-1], -128, 127)
    elif block == 'fc2':
        v[:, :-1] = np.clip(v[:, :-1], -128, 127)
    else:
        raise ValueError(block)
    return v


def in_box(p):
    return all(np.array_equal(proj(b, p.get(b)), p.get(b)) for b in BLOCKS)


SOLVER = {'ridge': 1e-4, 'prox': 10.0, 'maxit': 32, 'steps': (.25, .125, .0625, .03125, 0)}   # ownstream2: set from flags (defaults = ownstream.py)


def make_update(freebias):
    if freebias:
        sys.path.insert(0, str(ALLFIX))
        import allfix
        sweep, kw = allfix.freebias_module().sweep, {'reg_kind': 'freebias'}
    else:
        sweep, kw = fn.sweep, {}

    def update(be, data, p, order):
        """stream.update + gatefork's projection: the proposal is projected onto the int8/int16 box, so every accepted state is playable."""
        result = []
        for block in order:
            old = p.get(block).copy()
            info = sweep(be, data, p, {block: SOLVER['ridge']}, {block: SOLVER['prox']}, order=(block,), tol=1e-4, maxit=SOLVER['maxit'], **kw)[0]
            proposal = proj(block, p.get(block))
            before = info['obj_before']
            for fraction in SOLVER['steps']:
                p.set(block, proposal.copy() if fraction == 1 else old + fraction * (proposal - old))   # exact proposal at full step (rounding stayed outside the box)
                after = sum(fn.objective(be, data, p))
                if after <= before or fraction == 0:
                    break
            info.update(applied_fraction=fraction, applied_objective=after, projected=True, freebias=freebias)
            result.append(info)
        return result
    return update


def freebias_ok():
    t = ALLFIX / 'smoke_table.json'
    if not t.exists():
        return False, 'no smoke_table.json'
    rows = json.loads(t.read_text()).get('rows', [])
    r = [x for x in rows if set(x.get('switches', [])) == {'int8', 'freebias'}]
    return (bool(r) and bool(r[0].get('ok'))), ('row ok' if r and r[0].get('ok') else 'int8+freebias row missing or not ok')


# ------------------------------------------------------------------ seed
def from_net(path):
    n = nnue_io.read(path)
    if n.stored != 192 or not np.array_equal(n.fallback, np.arange(192)):
        raise SystemExit('REFUSE: needs 192 direct stacks')
    cols = np.r_[0:H, 512:512 + H]; off = np.setdiff1d(np.arange(n.ft_w.shape[1]), cols)
    if np.any(n.ft_w[:, off]):
        raise SystemExit('REFUSE: FT weights outside the 64 stream lanes (would be dropped)')
    for i, s in enumerate(n.stacks):
        if np.any(s['w0'][:, off]):
            raise SystemExit(f'REFUSE: fc_0 weights on columns outside the stream lanes in stack {i} (would be dropped)')
    p = fn.Params(nnue_io.NIN, H, 192)
    p.Wft[:-1] = n.ft_w[:, cols]; p.Wft[-1] = n.ft_b[cols]
    for i, s in enumerate(n.stacks):
        p.W0[i, :, :-1], p.W0[i, :, -1] = s['w0'][:, cols], s['b0']
        p.W1[i, :, :-1], p.W1[i, :, -1] = s['w1'], s['b1']
        p.W2[i, :-1], p.W2[i, -1] = s['w2'][0], s['b2'][0]
    return p


def from_npz(path):
    with np.load(path, allow_pickle=False) as z:
        p = fn.Params(nnue_io.NIN, z['Wft'].shape[1] // 2, z['W0'].shape[0])
        p.Wft, p.W0, p.W1, p.W2 = (np.array(z[k], dtype=np.float64) for k in ('Wft', 'W0', 'W1', 'W2'))
    if p.H != H or p.S != 192:
        raise SystemExit(f'REFUSE: seed has H={p.H} S={p.S}, the stream exports H=64 S=192')
    return p


def build_seed(path, gate, R, work):
    path = Path(path)
    src = from_net(path) if path.suffix == '.nnue' else from_npz(path)
    p = src.copy()
    for blk in BLOCKS:
        p.set(blk, proj(blk, p.get(blk)))
    trapped = []
    if gate:
        Bv = p.get('ftB').copy()
        trapped = [j for j in range(Bv.shape[1]) if not np.any(Bv[:-1, j]) and Bv[-1, j] == 255]
        Bv[-1, trapped] = 254.99; p.set('ftB', Bv)
    work.mkdir(parents=True, exist_ok=True)
    e_seed = work / 'seed-projected.nnue'; stream.base.export(p, e_seed)
    if path.suffix == '.nnue':
        ids = R.val[:4096]; args = (*R.csr(ids), R.stack[ids])
        same = bool(np.array_equal(simnet.Sim(path).raw(*args), simnet.Sim(e_seed).raw(*args)))
        how = 'simnet raw on 4096 validation rows: export(projected seed) == source net'
    else:
        e_src = work / 'seed-source.nnue'; stream.base.export(src, e_src)
        same = digest(e_src) == digest(e_seed); how = 'export(projected) byte-identical to export(source)'
    if not same:
        raise SystemExit('REFUSE: projected seed does not play like the source (' + how + ')')
    return p, {'seed': str(path.resolve()), 'seed_sha256': digest(path), 'gate_trapped_lanes_nudged': trapped, 'seed_same_function': how}


# ------------------------------------------------------------------ own-row windows
def own_data(be, R, idx):
    """the stream's fn.Data for own rows idx: y in eval units -> fwdOut units, weights 1/(1+(y/1200)^2) / their mean."""
    idx = np.sort(np.asarray(idx))
    y = R.y[idx]
    if not np.isfinite(y).all():
        raise ValueError('invalid label')
    w = 1 / (1 + (y / 1200) ** 2); w = w / w.mean()
    return fn.Data.from_csr(be, *R.csr(idx), R.stack[idx], y * fn.OUT_PER_EVAL, w, nnue_io.NIN, 192)


def windows(R, size, passes, seed):
    out = []
    for k in range(passes):
        perm = np.random.default_rng(seed + k).permutation(R.train)
        out += [(k, perm[i:i + size]) for i in range(0, len(perm), size)]
    return out


def val_report(be, dv, p):
    q = p.copy()
    for blk in BLOCKS:
        q.set(blk, np.rint(q.get(blk)))
    of = fn.objective(be, dv, p)[0]; oi = fn.objective(be, dv, q)[0]
    return {'val_obj': of, 'val_obj_rounded': oi, 'val_wrmse_eval': float(np.sqrt(of) / fn.OUT_PER_EVAL),
            'val_wrmse_eval_rounded': float(np.sqrt(oi) / fn.OUT_PER_EVAL)}


def engine_check(path, R, n=96):
    import chess
    ids = [i for i in R.val[:2000] if not chess.Board(str(R.fen[i])).is_check()][:n]
    ids = np.array(ids)
    expected = simnet.Sim(path).raw(*R.csr(ids), R.stack[ids], chunk=n)
    cmd = ['uci', 'setoption name EvalFile value ' + str(path), 'isready']
    for i in ids:
        cmd += ['position fen ' + str(R.fen[i]), 'eval']
    out = subprocess.run([str(billion.ENGINE)], input='\n'.join(cmd + ['quit']) + '\n', capture_output=True, text=True, timeout=300)
    got = [int(v) for v in re.findall(r'NNUE evaluation\s+([+-]?\d+)\s+\(side to move, internal units\)', out.stdout)]
    return {'pass': bool(len(got) == len(ids) and np.array_equal(expected, got)), 'n': int(len(ids)), 'got': len(got)}


def write_json(path, value):
    tmp = path.with_suffix('.tmp'); tmp.write_text(json.dumps(value, indent=1, allow_nan=False) + '\n'); os.replace(tmp, path)


def args():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=('smoke', 'fit'))
    ap.add_argument('--rows', required=True); ap.add_argument('--seed', required=True); ap.add_argument('--out', default=None)
    ap.add_argument('--outcome-lambda', type=float, default=0.0); ap.add_argument('--window', type=int, default=None)
    ap.add_argument('--passes', type=int, default=2); ap.add_argument('--window-seed', type=int, default=29112026)
    ap.add_argument('--split-seed', type=int, default=ownrows.SPLIT_SEED); ap.add_argument('--no-gate', action='store_true')
    ap.add_argument('--freebias', action='store_true'); ap.add_argument('--cpu', action='store_true')
    ap.add_argument('--export-every', type=int, default=0); ap.add_argument('--max-windows', type=int, default=0)
    ap.add_argument('--ridge', type=float, default=1e-4); ap.add_argument('--prox', type=float, default=10.0)
    ap.add_argument('--maxit', type=int, default=32); ap.add_argument('--steps', default='.25,.125,.0625,.03125,0')
    return ap.parse_args()


def main():
    a = args()
    if digest(Path(stream.__file__)) != STREAM_SHA:
        raise SystemExit('REFUSE: pinned stream.py changed')
    if stream.base.PARENT != SEED_TEMPLATE or digest(SEED_TEMPLATE) != SEED_TEMPLATE_SHA:
        raise SystemExit('REFUSE: export template is not the pinned seed')
    if a.freebias:
        ok, why = freebias_ok()
        if not ok:
            raise SystemExit('REFUSE: --freebias needs a verified allfix smoke_table.json (' + why + ')')
    R = ownrows.Rows(a.rows, a.outcome_lambda, a.split_seed)
    if R.ra.max() >= nnue_io.NIN or R.rb.max() >= nnue_io.NIN:
        raise SystemExit('REFUSE: feature index outside the net input')
    SOLVER.update(ridge=a.ridge, prox=a.prox, maxit=a.maxit, steps=tuple(float(x) for x in a.steps.split(',')))
    assert SOLVER['steps'][-1] == 0, 'steps must end with 0 (reject = keep old block)'
    update = make_update(a.freebias)
    if a.cmd == 'smoke':
        out = Path(a.out or HERE / 'smoke').resolve(); out.mkdir(parents=True, exist_ok=True)
        be = fn.CPU(); t = time.time()
        p, seedinfo = build_seed(a.seed, not a.no_gate, R, out)
        idx = windows(R, a.window or 65536, 1, a.window_seed)[0][1]
        data = own_data(be, R, idx); dv = own_data(be, R, R.val)
        before = sum(fn.objective(be, data, p)); v0 = val_report(be, dv, p)
        recs = update(be, data, p, BLOCKS)
        after = sum(fn.objective(be, data, p)); v1 = val_report(be, dv, p)
        res = {'rows': R.info, **seedinfo, 'positions': data.n, 'validation_positions': dv.n, 'obj_before': before, 'obj_after': after,
               'in_box': in_box(p), 'val_before': v0, 'val_after': v1, 'freebias': a.freebias,
               'fractions': {r['block']: r['applied_fraction'] for r in recs}, 'sec': round(time.time() - t)}
        res['ok'] = bool(res['in_box'] and after < before)
        write_json(out / 'smoke.json', res); print(json.dumps(res), flush=True)
        if not res['ok']:
            raise SystemExit('SMOKE FAILED')
        return
    # ---------------------------------------------------------------- fit (resumable)
    if not a.out:
        raise SystemExit('fit needs --out')
    out = Path(a.out).resolve(); out.mkdir(parents=True, exist_ok=True)
    cfg = {'rows': str(Path(a.rows).resolve()), 'rows_sha256': digest(a.rows), 'seed': str(Path(a.seed).resolve()), 'seed_sha256': digest(a.seed),
           'outcome_lambda': a.outcome_lambda, 'window': a.window or 262144, 'passes': a.passes, 'window_seed': a.window_seed,
           'split_seed': a.split_seed, 'gate': not a.no_gate, 'freebias': a.freebias, 'solver': dict(SOLVER), 'stream_sha256': STREAM_SHA,
           'fullnet_sha256': digest(Path(fn.__file__)), 'ownstream_sha256': digest(Path(__file__)),
           'ownrows_sha256': digest(Path(ownrows.__file__)), 'split': R.info}
    if a.freebias:
        cfg['allfix_sha256'] = digest(ALLFIX / 'allfix.py')
    ident = hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()
    cp = out / 'checkpoint.npz'
    if (out / 'config.json').exists():
        old = json.loads((out / 'config.json').read_text())
        if old['identity'] != ident:
            raise SystemExit('REFUSE: config differs from the run in ' + str(out))
    if cp.exists():
        with np.load(cp, allow_pickle=False) as z:
            if str(z['identity']) != ident:
                raise SystemExit('REFUSE: checkpoint identity differs')
            p = fn.Params(nnue_io.NIN, H, 192); p.Wft, p.W0, p.W1, p.W2 = (np.array(z[k]) for k in ('Wft', 'W0', 'W1', 'W2'))
            step, best = int(z['step']), float(z['best'])
    else:
        p, seedinfo = build_seed(a.seed, cfg['gate'], R, out)
        write_json(out / 'config.json', {**cfg, **seedinfo, 'identity': ident})
        step, best = 0, float('inf')
    be = fn.CPU() if a.cpu else fn.GPU()
    if not a.cpu:
        be.mx.set_cache_limit(384 * 2 ** 20)
    plan = windows(R, cfg['window'], a.passes, a.window_seed)
    dv = own_data(be, R, R.val)
    if step == 0:
        write_json(out / 'validation-0000.json', {'step': 0, **val_report(be, dv, p)})
    print(json.dumps({'start_step': step, 'windows': len(plan), 'train': len(R.train), 'validation': dv.n}), flush=True)

    def export_all(tag):
        rep = {}
        stream.base.export(p, out / 'full.nnue'); rep['full'] = engine_check(out / 'full.nnue', R)
        if (out / 'best.npz').exists():
            with np.load(out / 'best.npz') as z:
                q = fn.Params(nnue_io.NIN, H, 192); q.Wft, q.W0, q.W1, q.W2 = (np.array(z[k]) for k in ('Wft', 'W0', 'W1', 'W2'))
            stream.base.export(q, out / 'best.nnue'); rep['best'] = engine_check(out / 'best.nnue', R)
        write_json(out / f'export-{tag}.json', rep); print('export', tag, json.dumps(rep), flush=True)
        if not all(v['pass'] for v in rep.values()):
            raise SystemExit('REFUSE: engine check failed on export ' + tag)
    done = 0
    while step < len(plan):
        t = time.monotonic(); k, idx = plan[step]
        data = own_data(be, R, idx)
        recs = update(be, data, p, BLOCKS)
        if not in_box(p):
            raise SystemExit('REFUSE: left the int8 box')
        step += 1; vr = val_report(be, dv, p)
        if vr['val_obj'] < best:
            best = vr['val_obj']
            np.savez(out / 'best.tmp.npz', Wft=p.Wft, W0=p.W0, W1=p.W1, W2=p.W2, step=step); os.replace(out / 'best.tmp.npz', out / 'best.npz')
        np.savez(out / 'checkpoint.tmp.npz', Wft=p.Wft, W0=p.W0, W1=p.W1, W2=p.W2, step=step, best=best, identity=ident)
        os.replace(out / 'checkpoint.tmp.npz', cp)
        row = {'step': step, 'pass': k, 'window': data.n, 'seconds': round(time.monotonic() - t, 2), **vr,
               'blocks': [{x: r[x] for x in ('block', 'obj_before', 'applied_fraction', 'applied_objective')} for r in recs]}
        write_json(out / f'window-{step:04}.json', row)
        write_json(out / 'progress.json', {'step': step, 'of': len(plan), **vr, 'best_val_obj': best})
        print(json.dumps({x: row[x] for x in ('step', 'pass', 'window', 'seconds', 'val_wrmse_eval', 'val_wrmse_eval_rounded')}), flush=True)
        del data
        if not a.cpu:
            be.mx.clear_cache()
        if a.export_every and step % a.export_every == 0:
            export_all(f'{step:04}')
        done += 1
        if a.max_windows and done >= a.max_windows:
            break
    export_all('final' if step == len(plan) else f'{step:04}')


if __name__ == '__main__':
    main()
