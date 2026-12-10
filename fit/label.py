#!/usr/bin/env python3
"""Labels self-play positions with the net's own search (engine with EvalFile = the same net, fixed nodes per position).
Positions: every position of the games plus one random legal deviation each; each game position keeps its game result.
Refuses games that were not played by the labelling net.

    python label.py --net NET.nnue --games DIR --nodes 5000 --dev 1 --workers 8 --out OUT --generation 0 --blend 0.3
"""
import argparse, glob, hashlib, json, random, sys, time
from multiprocessing import Pool
from pathlib import Path
import numpy as np
import chess, chess.engine
HOME = Path.home()
sys.path.insert(0, str(HOME / 'sf-wsp/b2'))
import features as F                                            # noqa: E402

ENG = str(HOME / 'sf-wsp/screen/eng/c6ae0a58239939f7')
AS = [-142.72052667, 372.35176398, -340.71073572, 415.23490212]
RES = {'1-0': 1.0, '0-1': 0.0, '1/2-1/2': 0.5}


def sha(p):
    with open(p, 'rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def to_internal(cp, b):
    mat = (len(b.pieces(chess.PAWN, 1)) + len(b.pieces(chess.PAWN, 0)) + 3 * (len(b.pieces(chess.KNIGHT, 1)) + len(b.pieces(chess.KNIGHT, 0))
           + len(b.pieces(chess.BISHOP, 1)) + len(b.pieces(chess.BISHOP, 0))) + 5 * (len(b.pieces(chess.ROOK, 1)) + len(b.pieces(chess.ROOK, 0)))
           + 9 * (len(b.pieces(chess.QUEEN, 1)) + len(b.pieces(chess.QUEEN, 0))))
    return cp * np.polyval(AS, min(max(mat, 17), 78) / 58) / 100.0


def eval_scale(b):
    mat = 521 * (len(b.pieces(chess.PAWN, 1)) + len(b.pieces(chess.PAWN, 0)))
    for pt, val in ((chess.KNIGHT, 781), (chess.BISHOP, 825), (chess.ROOK, 1276), (chess.QUEEN, 2538)):
        mat += val * (len(b.pieces(pt, 1)) + len(b.pieces(pt, 0)))
    return (1 + mat / 90649) * (1 - b.halfmove_clock / 189)


def positions(pgns, dev, seed):
    import chess.pgn
    rng = random.Random(seed); out = {}; games = 0
    for p in pgns:
        with open(p) as f:
            while (g := chess.pgn.read_game(f)) is not None:
                r = RES.get(g.headers.get('Result', '*')); b = g.board(); games += 1
                if g.headers.get('Termination', 'normal') != 'normal':      # time forfeit on a loaded host: no chess outcome
                    r = None
                for mv in g.mainline_moves():
                    b.push(mv)
                    if b.is_game_over():
                        break
                    if r is not None:
                        out.setdefault(b.fen(), r if b.turn == chess.WHITE else 1.0 - r)
                    legal = list(b.legal_moves)
                    for m in rng.sample(legal, min(dev, len(legal))):
                        c = b.copy(stack=False); c.push(m)
                        if not c.is_game_over():
                            out.setdefault(c.fen(), -1.0)
    return out, games


G = {}


def init(net, nodes):
    G['e'] = chess.engine.SimpleEngine.popen_uci(['nice', '-n', '10', ENG])
    G['e'].configure({'EvalFile': net, 'Threads': 1, 'Hash': 16, 'WSP Policy Mode': 0})
    G['nodes'] = nodes


def label(fen):
    b = chess.Board(fen)
    try:
        info = G['e'].analyse(b, chess.engine.Limit(nodes=G['nodes']))
    except Exception:
        return None
    sc = info['score'].pov(b.turn)
    if sc.is_mate():
        return None
    v = to_internal(sc.score(), b) / eval_scale(b)
    ra, rb = F.both(b)
    return fen, v, np.asarray(ra, np.int64), np.asarray(rb, np.int64), F.raw_stack(b)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--net', required=True); ap.add_argument('--games', nargs='+', required=True)
    ap.add_argument('--nodes', type=int, required=True); ap.add_argument('--dev', type=int, default=1); ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--max', type=int, default=400000); ap.add_argument('--out', required=True); ap.add_argument('--seed', type=int, default=7)
    ap.add_argument('--generation', type=int, required=True); ap.add_argument('--blend', type=float, required=True, help='outcome share the fitter will use (recorded)')
    a = ap.parse_args()
    net = str(Path(a.net).resolve()); nsha = sha(net)
    srcs = []
    for d in a.games:
        d = Path(d).resolve(); m = json.loads((d / 'manifest.json').read_text())
        if m.get('kind') != 'selfplay' or m.get('net_sha256') != nsha:
            raise SystemExit(f'REFUSE: {d} was not played by this net ({m.get("net_sha256")} != {nsha})')
        srcs.append({'dir': str(d), 'manifest': m, 'games_sha256': sha(d / 'games.pgn')})
    POS, ngames = positions([s['dir'] + '/games.pgn' for s in srcs], a.dev, a.seed)
    fens = sorted(POS); random.Random(a.seed).shuffle(fens); fens = fens[:a.max]
    print(json.dumps({'games': ngames, 'positions': len(fens)}), flush=True)
    if not fens:
        raise SystemExit('REFUSE: zero positions')
    t0 = time.time(); rows = []
    with Pool(a.workers, initializer=init, initargs=(net, a.nodes)) as pool:
        for i, r in enumerate(pool.imap_unordered(label, fens, chunksize=16)):
            if r is not None:
                rows.append(r)
            if i % 10000 == 0:
                print(f'  {i}/{len(fens)} labelled, kept {len(rows)}, {round(time.time() - t0)} s', flush=True)
    if not rows:
        raise SystemExit('REFUSE: zero rows labelled')
    rows.sort(key=lambda r: r[0])
    pa = np.zeros(len(rows) + 1, np.int64); pb = np.zeros(len(rows) + 1, np.int64)
    np.cumsum([len(r[2]) for r in rows], out=pa[1:]); np.cumsum([len(r[3]) for r in rows], out=pb[1:])
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    np.savez(out / 'rows.npz', ra=np.concatenate([r[2] for r in rows]), pa=pa, rb=np.concatenate([r[3] for r in rows]), pb=pb,
             stack=np.array([r[4] for r in rows], np.int16), score=np.array([r[1] for r in rows], np.float32), fen=np.array([r[0] for r in rows]),
             result=np.array([POS[r[0]] for r in rows], np.float32))
    man = {'kind': 'own_search_labels', 'generator': 'pure/s12/label.py', 'generator_sha256': sha(__file__), 'generation': a.generation,
           'label_net': net, 'label_net_sha256': nsha, 'engine': ENG, 'engine_sha16': 'c6ae0a58239939f7', 'nodes': a.nodes, 'dev': a.dev,
           'seed': a.seed, 'outcome_blend_for_fitter': a.blend, 'units': 'raw network (evaluate() scaling removed)',
           'rows': len(rows), 'with_outcome': int(sum(POS[r[0]] >= 0 for r in rows)), 'games': ngames, 'sources': srcs,
           'rows_sha256': sha(out / 'rows.npz'), 'seconds': round(time.time() - t0), 'finished': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}
    (out / 'manifest.json').write_text(json.dumps(man, indent=1))
    print('DONE', len(rows), 'rows in', round(time.time() - t0), 's', flush=True)


if __name__ == '__main__':
    main()
