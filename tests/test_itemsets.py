import numpy as np
import pytest

from patient_mining.apriori import apriori, brute_force_itemsets, triangular_index, triangular_pairs
from patient_mining.association_rules import generate_rules
from patient_mining.pcy import pcy

N_ITEMS = 15


def random_baskets(seed, n_baskets=300):
    rng = np.random.default_rng(seed)
    weights = 1 / np.arange(1, N_ITEMS + 1)
    return [rng.choice(N_ITEMS, size=rng.integers(0, 7), replace=False, p=weights / weights.sum()).tolist()
            for _ in range(n_baskets)]


@pytest.mark.parametrize('seed', range(5))
@pytest.mark.parametrize('min_count', [5, 20, 60])
def test_apriori_and_pcy_match_brute_force(seed, min_count):
    baskets = random_baskets(seed)
    expected = brute_force_itemsets(baskets, min_count)
    assert apriori(baskets, N_ITEMS, min_count)[0] == expected
    for n_buckets in (7, 10_000):      # few buckets = many collisions, the result must not change
        assert pcy(baskets, N_ITEMS, min_count, n_buckets=n_buckets)[0] == expected


def test_pcy_bitmap_removes_candidates():
    _, stats = pcy(random_baskets(0), N_ITEMS, 20)
    assert stats[1]['n_candidates'] < stats[1]['apriori_candidates']


def test_triangular_index_is_a_bijection():
    m = 9
    pairs = [(i, j) for i in range(m) for j in range(i + 1, m)]
    positions = [triangular_index(i, j, m) for i, j in pairs]
    assert positions == list(range(m * (m - 1) // 2))
    rows, cols = triangular_pairs(np.array(positions), m)
    assert list(zip(rows, cols)) == pairs


def test_rule_measures():
    baskets = [[0, 1], [0, 1], [0], [1], []]
    itemsets, _ = apriori(baskets, 2, 1)
    rule = next(r for r in generate_rules(itemsets, len(baskets)) if r['antecedent'] == (0,))
    assert rule['support'] == pytest.approx(2 / 5)
    assert rule['confidence'] == pytest.approx(2 / 3)
    assert rule['lift'] == pytest.approx((2 / 3) / (3 / 5))
