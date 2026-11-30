"""PCY (Park-Chen-Yu) from scratch: A-priori plus a hash-bucket bitmap that filters the candidate pairs."""
from itertools import combinations

import numpy as np

from .apriori import (BYTES_PER_COUNT, MAX_ITEMSET_SIZE, PassMeter, count_items, later_passes, pass_stats,
                      prepare_baskets)

N_BUCKETS = 10_000
RANDOM_SEED = 42


PRIME = 2_147_483_647        # 2^31 - 1
BYTES_PER_PAIR_ENTRY = 12     # two item ids + one count, in a dict


def hash_parameters(seed=RANDOM_SEED):
    rng = np.random.default_rng(seed)
    a, b = (int(x) for x in rng.integers(1, PRIME, size=2))
    return a, b


def pair_bucket(i, j, n_buckets, a, b):
    return ((a * i + b * j) % PRIME) % n_buckets


def bitmap_candidates(frequent_items, frequent_bucket, a, b, n_buckets):
    # how many of the m(m-1)/2 pairs of frequent items fall in a frequent bucket
    items = np.asarray(frequent_items, dtype=np.int64)
    total = 0
    for position in range(len(items) - 1):
        buckets = ((a * items[position] + b * items[position + 1:]) % PRIME) % n_buckets
        total += int(frequent_bucket[buckets].sum())
    return total


def pcy(baskets, n_items, min_count, n_buckets=N_BUCKETS, seed=RANDOM_SEED, max_k=MAX_ITEMSET_SIZE):
    """Same output as apriori(), plus bucket statistics in the stats of pass 2."""
    baskets = prepare_baskets(baskets)
    a, b = hash_parameters(seed)
    B = n_buckets
    itemsets, stats = {}, []

    # Pass 1: count items AND hash every pair to a bucket
    with PassMeter() as meter:
        item_counts = count_items(baskets, n_items)
        bucket_counts = np.zeros(B, dtype=np.int32)
        n_pairs_hashed = 0
        for basket in baskets:
            for i, j in combinations(basket, 2):
                bucket_counts[((a * i + b * j) % PRIME) % B] += 1
            n_pairs_hashed += len(basket) * (len(basket) - 1) // 2
        frequent_items = np.flatnonzero(item_counts >= min_count)
    itemsets[1] = {(int(i),): int(item_counts[i]) for i in frequent_items}
    stats.append(pass_stats(1, n_items, len(frequent_items), item_counts.nbytes + bucket_counts.nbytes, meter,
                            n_pairs_hashed=n_pairs_hashed))

    if max_k >= 2:
        with PassMeter() as meter:
            # Between passes: replace the bucket counts by a bitmap (1 bit per bucket)
            frequent_bucket = bucket_counts >= min_count
            bitmap = np.packbits(frequent_bucket)
            bits = bitmap.tobytes()
            del bucket_counts
            # Pass 2: count only the pairs that pass both filters
            is_frequent = [False] * n_items
            for i in frequent_items:
                is_frequent[i] = True
            pair_counts = {}
            for basket in baskets:
                items = [i for i in basket if is_frequent[i]]
                for i, j in combinations(items, 2):
                    h = ((a * i + b * j) % PRIME) % B
                    if bits[h >> 3] >> (7 - (h & 7)) & 1:      # bit h of the bitmap
                        pair_counts[(i, j)] = pair_counts.get((i, j), 0) + 1
            frequent_pairs = {pair: c for pair, c in pair_counts.items() if c >= min_count}

        # diagnostics (not timed)
        m = len(frequent_items)
        n_frequent_buckets = int(frequent_bucket.sum())
        buckets_with_frequent_pair = {pair_bucket(i, j, B, a, b) for i, j in frequent_pairs}
        candidates = bitmap_candidates(frequent_items, frequent_bucket, a, b, B)
        itemsets[2] = frequent_pairs
        stats.append(pass_stats(
            2, candidates, len(frequent_pairs),
            bitmap.nbytes + BYTES_PER_PAIR_ENTRY * len(pair_counts) + BYTES_PER_COUNT * n_items, meter,
            n_pairs_seen=len(pair_counts), apriori_candidates=m * (m - 1) // 2, n_buckets=B,
            n_frequent_buckets=n_frequent_buckets,
            false_positive_buckets=n_frequent_buckets - len(buckets_with_frequent_pair), bitmap_bytes=int(bitmap.nbytes)))
        later_passes(baskets, frequent_pairs, min_count, max_k, itemsets, stats)

    for k in range(1, max_k + 1):
        itemsets.setdefault(k, {})
    return itemsets, stats
