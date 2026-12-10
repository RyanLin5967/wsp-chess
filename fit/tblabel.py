#!/usr/bin/env python3
"""Replaces game results with exact Syzygy 3-4-5 tablebase outcomes for positions with 5 or fewer pieces (win 1, draw 0.5,
loss 0, cursed win / blessed loss 0.5). The search label is unchanged.

    python tblabel.py --rows ROWS.npz --tables SYZYGY_DIR --out OUT
"""
import argparse, hashlib, json, time
from pathlib import Path
import numpy as np
import chess, chess.syzygy

MAP = {2: 1.0, 1: 0.5, 0: 0.5, -1: 0.5, -2: 0.0}


def sha(p):
    with open(p, 'rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def eligible(b):
    return chess.popcount(b.occupied) <= 5 and not b.castling_rights


def tb_results(fens, tables):
    """{row index: exact result} for every eligible row; any probe failure raises (fail closed)."""
    out = {}
    with chess.syzygy.open_tablebase(str(tables)) as tb:
        for i, f in enumerate(fens):
            b = chess.Board(str(f))
            if eligible(b):
                out[i] = MAP[tb.probe_wdl(b)]
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--rows', required=True); ap.add_argument('--tables', required=True)
    ap.add_argument('--out', required=True); a = ap.parse_args()
    src = Path(a.rows).resolve(); tables = Path(a.tables).expanduser().resolve(); out = Path(a.out).resolve(); out.mkdir(parents=True, exist_ok=True)
    sm = json.loads((src.parent / 'manifest.json').read_text())
    if sm.get('kind') != 'own_search_labels':
        raise SystemExit('REFUSE: source rows are not own_search_labels')
    t0 = time.time()
    z = dict(np.load(src, allow_pickle=False))
    res = z['result'].copy(); tb = tb_results(z['fen'], tables)
    changed = 0
    for i, r in tb.items():
        changed += res[i] != r; res[i] = r
    z['result'] = res.astype(np.float32)
    np.savez(out / 'rows.npz', **z)
    man = {'kind': 'tablebase_labels', 'generator': str(Path(__file__).resolve()), 'generator_sha256': sha(__file__),
           'source_rows': str(src), 'source_rows_sha256': sha(src), 'tables': str(tables),
           'tables_list_sha256': sha(tables / 'SHA256.local'), 'rule': 'result := Syzygy WDL (stm) on <=5-piece, no-castling rows; win 1, draw/cursed/blessed 0.5, loss 0',
           'rows': int(len(res)), 'eligible': len(tb), 'changed': int(changed), 'rows_sha256': sha(out / 'rows.npz'),
           'seconds': round(time.time() - t0), 'finished': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}
    (out / 'manifest.json').write_text(json.dumps(man, indent=1)); print(json.dumps(man))


if __name__ == '__main__':
    main()
