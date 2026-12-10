#pragma once

#include "native_policy.h"
#include "movegen.h"
#include <algorithm>
#include <array>
#include <vector>

namespace Stockfish::WspOrdering {

// Each worker selects its mode at the start of a go. The UCI loader waits for
// all workers before changing the shared read-only model.
inline thread_local int mode = 0;
inline thread_local volatile int shadowSink = 0;

template<typename Roots>
void order_root(const Position& pos, Roots& roots) {
    if (!mode || roots.size() < 2)
        return;
    const auto ctx = WspPolicy::prepare(pos);
    struct Entry { int score; size_t index; };
    std::vector<Entry> order;
    order.reserve(roots.size());
    for (size_t i = 0; i < roots.size(); ++i)
        order.push_back({WspPolicy::logit(ctx, pos, roots[i].pv[0]), i});
    std::stable_sort(order.begin(), order.end(),
                     [](const Entry& a, const Entry& b) { return a.score > b.score; });
    if (mode == 1) {
        shadowSink = int(order.front().index);
        return;
    }
    Roots ordered;
    ordered.reserve(roots.size());
    for (const auto& entry : order)
        ordered.push_back(std::move(roots[entry.index]));
    roots.swap(ordered);
}

inline void adjust_quiets(const Position& pos, ExtMove* begin, ExtMove* end) {
    if (end - begin < 2)
        return;
    const auto ctx = WspPolicy::prepare(pos);
    std::array<int, MAX_MOVES> logits;
    int sum = 0;
    for (auto m = begin; m != end; ++m) {
        int score = WspPolicy::logit(ctx, pos, *m);
        logits[m - begin] = score;
        sum += score;
    }
    const int mean = sum / int(end - begin);
    if (mode == 1) {
        shadowSink = mean;
        return;
    }
    for (auto m = begin; m != end; ++m)
        m->value += std::clamp((logits[m - begin] - mean) * 16, -8192, 8192);
}

}  // namespace Stockfish::WspOrdering
