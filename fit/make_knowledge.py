#!/usr/bin/env python3
"""Writes knowledge.json: the starting chess rules (material, piece-square tables, mobility, king safety, pawn structure),
chosen by hand from textbook principles. No inputs: nothing is read from any engine, net or table.

    python make_knowledge.py knowledge.json
"""
import json, sys


def table(fn):
    return [[int(fn(r, f)) for f in range(8)] for r in range(8)]


def edge(f):                      # 0 = a/h file ... 3 = d/e file (every table is left-right symmetric)
    return min(f, 7 - f)


def ring(r, f):                   # 0 = the four centre squares, 1, 2, 3 = edge
    return int(max(abs(f - 3.5), abs(r - 3.5)) - 0.5)


ADV = [0, 0, 1, 2, 3, 5, 8, 0]    # pawn advancement by rank (ranks 1 and 8 impossible for a pawn)


def pawn_pst(r, f):
    if r in (0, 7):
        return 0
    c = 0
    if 2 <= r <= 4:               # ranks 3-5: central pawns control the centre
        c = {3: 2, 2: 1}.get(edge(f), 0)
    return ADV[r] + c


def king_mg(r, f):                # heavy pieces on the board: stay home, prefer the castled corners
    if r == 0:
        return [5, 5, 2, 0, 0, 2, 5, 5][f]
    if r == 1:
        return [0, 0, -2, -2, -2, -2, 0, 0][f]
    return -8


def king_eg(r, f):                # no rooks or queens: the king is a fighting piece, centralise it
    return 2 * (3 - ring(r, f))


K = {
    'schema': 'knowledge-1',
    'unit': {'name': 'E', 'centipawns': 4, 'pawn': 25,
             'net': 'fc_0 skip weight 227 per E: engine raw NNUE value = trunc(T * 227 * 75 / 2048), T = U(side to move) - U(other side) in E'},
    'material': {'P': 25, 'N': 75, 'B': 75, 'R': 125, 'Q': 225},
    'bishop_pair': {'per_bishop_beyond_first': 12},
    'pst': {'P': table(pawn_pst), 'R': table(lambda r, f: 4 if r == 6 else 0),
            'K_mg': table(king_mg), 'K_eg': table(king_eg)},
    'mobility': {
        'control_weight': {'N': 1, 'B': 1, 'R': 0, 'Q': 1},
        'control_baseline': {'N': 2, 'B': 7, 'R': 14, 'Q': 21},
        'bad_bishop_per_own_pawn_on_bishop_colour': -1,
        'rook_on_file_without_own_pawn': 5,
    },
    'king_safety': {
        'phase': 'block 2 = opponent has a queen; block 1 = no enemy queen but a rook or queen on the board; block 0 = neither',
        'shield': {'2': [5, 2], '1': [3, 1], '0': [0, 0]},
        'tropism_radius': 2,
        'tropism': {'2': {'N': 2, 'B': 2, 'R': 3, 'Q': 5}, '1': {'N': 1, 'B': 1, 'R': 2, 'Q': 0}, '0': {'N': 0, 'B': 0, 'R': 0, 'Q': 0}},
        'king_table': {'2': 'K_mg', '1': 'K_mg', '0': 'K_eg'},
    },
    'pawns': {
        'doubled_per_same_file_pair': -4,
        'isolated_per_pawn': -4,
        'passed_by_rank': [0, 2, 3, 5, 9, 15, 25, 0],
    },
}

if __name__ == '__main__':
    for name, t in K['pst'].items():
        assert all(row[f] == row[7 - f] for row in t for f in range(8)), name
    open(sys.argv[1], 'w').write(json.dumps(K, indent=1) + '\n')
    print('wrote', sys.argv[1])
