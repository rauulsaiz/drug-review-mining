import numpy as np
import pytest

from patient_mining.minhash_lsh import (
    build_all_shingle_ids, compute_exact_jaccard, compute_hyperplane_signatures, compute_minhash_signatures,
    cosine_to_bit_agreement, estimate_jaccard_from_signatures, find_lsh_candidate_pairs, lsh_candidate_probability,
    lsh_threshold)


def test_exact_jaccard():
    assert compute_exact_jaccard(np.array([1, 2, 3]), np.array([2, 3, 4])) == pytest.approx(0.5)


@pytest.mark.parametrize('n_shared', [0, 300, 600, 900])
def test_minhash_estimates_jaccard(n_shared):
    ids = np.random.default_rng(0).choice(2 ** 32, 3000, replace=False).astype(np.uint64)
    a, b = np.sort(ids[:1000]), np.sort(ids[1000 - n_shared:2000 - n_shared])
    signatures = compute_minhash_signatures([a, b], n_hash_functions=2048)
    estimate = estimate_jaccard_from_signatures(signatures, np.array([[0, 1]]))[0]
    assert estimate == pytest.approx(compute_exact_jaccard(a, b), abs=0.05)


def test_lsh_finds_the_near_duplicate_only():
    story = 'after two months on this pill i gained weight and my mood was terrible so i stopped taking it'
    texts = [story, story + ' today', 'my skin is finally clear and the cream did not burn at all',
             'the pain in my back went away within an hour and i could walk again']
    pairs, _ = find_lsh_candidate_pairs(compute_minhash_signatures(build_all_shingle_ids(texts)))
    assert pairs.tolist() == [[0, 1]]


def test_s_curve():
    assert lsh_candidate_probability(0, 16, 8) == 0
    assert lsh_candidate_probability(1, 16, 8) == 1
    assert 0.5 < lsh_candidate_probability(lsh_threshold(16, 8), 16, 8) < 0.8


def test_hyperplane_bits_agree_with_the_angle():
    vectors = np.array([[1, 0], [np.cos(1), np.sin(1)]], dtype=np.float32)
    bits = compute_hyperplane_signatures(vectors, 20_000)
    assert (bits[0] == bits[1]).mean() == pytest.approx(cosine_to_bit_agreement(np.cos(1)), abs=0.02)
