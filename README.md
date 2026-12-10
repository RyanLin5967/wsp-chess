# wsp-chess

![Self-play games](games.gif)

Claude wrote a 3031 Elo chess engine with weight-space programming, setting every weight of its neural network directly. It started from a hand-written eval compiled into the NNUE weights, then got stronger through self-play.

## Strength

**3031 Elo** on Stockfish's `UCI_Elo` scale.

## Run

```
cd engine/src
make -j all ARCH=apple-silicon COMP=clang EXTRACXXFLAGS=-DNNUE_EMBEDDING_OFF EXE=wsp   # or ARCH=x86-64-avx2 COMP=gcc
./wsp
setoption name EvalFile value ../../nets/wsp.nnue
```

`fit/` has the code that wrote the weights.
