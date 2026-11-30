"""A-priori from scratch: frequent itemsets with a triangular array for the pairs, join + prune for the rest."""
import time
import tracemalloc
from collections import Counter
from itertools import chain, combinations

import numpy as np

MAX_ITEMSET_SIZE = 3         # items, pairs and triples


BYTES_PER_COUNT = 4          # one int32 counter


class PassMeter:
    """Time of one pass and, if tracemalloc is running, the extra peak memory it used."""

    def __enter__(self):
        self.tracing = tracemalloc.is_tracing()
        if self.tracing:
            tracemalloc.reset_peak()
            self.start_memory = tracemalloc.get_traced_memory()[0]
        self.start = time.perf_counter()
        return self

    def __exit__(self, *exc):
        self.seconds = time.perf_counter() - self.start
        self.peak_bytes = (tracemalloc.get_traced_memory()[1] - self.start_memory) if self.tracing else None
        return False


def pass_stats(k, n_candidates, n_frequent, n_bytes, meter, **extra):
    return {'pass': k, 'n_candidates': int(n_candidates), 'n_frequent': int(n_frequent),
            'bytes': int(n_bytes), 'seconds': meter.seconds, 'peak_bytes': meter.peak_bytes, **extra}


def prepare_baskets(baskets):
    # every basket as a sorted tuple without repeated items (the algorithms rely on i < j)
    return [tuple(sorted(set(int(i) for i in basket))) for basket in baskets]


def count_items(baskets, n_items):
    flat = np.fromiter(chain.from_iterable(baskets), dtype=np.int64)
    counts = np.bincount(flat, minlength=n_items)
    if len(counts) > n_items:
        raise ValueError('an item id is >= n_items')
    return counts.astype(np.int32)


def triangular_index(i, j, m):
    # position of the pair (i, j), 0 <= i < j < m, in an array of m(m-1)/2 counts (row i stored after row i-1)
    return i * (2 * m - i - 1) // 2 + j - i - 1


def triangular_pairs(positions, m):
    # inverse of triangular_index for an array of positions: returns (i, j)
    rows = np.arange(m, dtype=np.int64)
    row_start = rows * (2 * m - rows - 1) // 2
    i = np.searchsorted(row_start, positions, side='right') - 1
    j = positions - row_start[i] + i + 1
    return i, j


def candidate_itemsets(frequent, k):
    # C_k from L_{k-1}. Join: two frequent (k-1)-itemsets sharing their first k-2 items give a k-itemset.
    # Prune: keep it only if all its (k-1)-subsets are frequent (monotonicity).
    by_prefix = {}
    for itemset in sorted(frequent):
        by_prefix.setdefault(itemset[:-1], []).append(itemset[-1])
    candidates = set()
    for prefix, last_items in by_prefix.items():
        for x, y in combinations(last_items, 2):
            candidate = prefix + (x, y)
            if all(subset in frequent for subset in combinations(candidate, k - 1)):
                candidates.add(candidate)
    return candidates


def count_itemsets(baskets, candidates, k):
    # count the candidate k-itemsets in one pass over the baskets
    counts = dict.fromkeys(candidates, 0)
    useful_items = set(chain.from_iterable(candidates))
    for basket in baskets:
        items = [i for i in basket if i in useful_items]
        if len(items) < k:
            continue
        for itemset in combinations(items, k):
            if itemset in counts:
                counts[itemset] += 1
    return counts


def later_passes(baskets, frequent_pairs, min_count, max_k, itemsets, stats):
    # passes 3..max_k, shared by A-priori and PCY (they only differ in passes 1-2)
    frequent = set(frequent_pairs)
    for k in range(3, max_k + 1):
        with PassMeter() as meter:
            candidates = candidate_itemsets(frequent, k)
            counts = count_itemsets(baskets, candidates, k) if candidates else {}
            frequent_k = {s: c for s, c in counts.items() if c >= min_count}
        itemsets[k] = frequent_k
        stats.append(pass_stats(k, len(candidates), len(frequent_k), (k + 1) * BYTES_PER_COUNT * len(candidates), meter))
        if not frequent_k:
            break
        frequent = set(frequent_k)


def apriori(baskets, n_items, min_count, max_k=MAX_ITEMSET_SIZE):
    """All itemsets of size <= max_k in at least min_count baskets: ({k: {itemset: count}}, stats per pass)."""
    baskets = prepare_baskets(baskets)
    itemsets, stats = {}, []

    # Pass 1: count every item
    with PassMeter() as meter:
        item_counts = count_items(baskets, n_items)
        frequent_items = np.flatnonzero(item_counts >= min_count)
    itemsets[1] = {(int(i),): int(item_counts[i]) for i in frequent_items}
    stats.append(pass_stats(1, n_items, len(frequent_items), item_counts.nbytes, meter))

    if max_k >= 2:
        # Pass 2: re-number the m frequent items 0..m-1 and count their pairs in a triangular array
        with PassMeter() as meter:
            m = len(frequent_items)
            new_id = [-1] * n_items              # "frequent-items table" of the book
            for new, old in enumerate(frequent_items):
                new_id[old] = new
            triangle = np.zeros(m * (m - 1) // 2, dtype=np.int32)
            for basket in baskets:
                items = [new_id[i] for i in basket if new_id[i] >= 0]
                for i, j in combinations(items, 2):
                    triangle[i * (2 * m - i - 1) // 2 + j - i - 1] += 1
            positions = np.flatnonzero(triangle >= min_count)
            rows, cols = triangular_pairs(positions, m)
            frequent_pairs = {(int(frequent_items[i]), int(frequent_items[j])): int(triangle[p])
                              for i, j, p in zip(rows, cols, positions)}
        itemsets[2] = frequent_pairs
        stats.append(pass_stats(2, m * (m - 1) // 2, len(frequent_pairs), triangle.nbytes + BYTES_PER_COUNT * n_items,
                                meter, n_pairs_seen=int(np.count_nonzero(triangle))))
        del triangle
        later_passes(baskets, frequent_pairs, min_count, max_k, itemsets, stats)

    for k in range(1, max_k + 1):
        itemsets.setdefault(k, {})
    return itemsets, stats


def brute_force_itemsets(baskets, min_count, max_k=MAX_ITEMSET_SIZE):
    # every combination of every basket, counted: slow but obviously right
    counts = Counter()
    for basket in prepare_baskets(baskets):
        for k in range(1, max_k + 1):
            counts.update(combinations(basket, k))
    return {k: {s: c for s, c in counts.items() if len(s) == k and c >= min_count} for k in range(1, max_k + 1)}
