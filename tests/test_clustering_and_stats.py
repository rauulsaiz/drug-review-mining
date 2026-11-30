import numpy as np
import pytest
from scipy.stats import false_discovery_control
from sklearn.datasets import make_blobs
from sklearn.metrics import adjusted_rand_score, davies_bouldin_score

from patient_mining.clustering import davies_bouldin_manual, kmeans_manual
from patient_mining.drug_similarity import same_class_gap
from patient_mining.stats import benjamini_hochberg, shuffle_labels_within_groups, wilson_confidence_interval
from patient_mining.text_cleaning import clean_condition_name, clean_review_text
from patient_mining.topics import c_tf_idf


def test_davies_bouldin_matches_sklearn():
    X, labels = make_blobs(400, n_features=6, centers=5, cluster_std=4, random_state=0)
    assert davies_bouldin_manual(X, labels) == pytest.approx(davies_bouldin_score(X, labels))


def test_kmeans_recovers_separated_blobs():
    X, labels = make_blobs(300, centers=[[0, 0], [20, 0], [0, 20]], random_state=1)
    found, centroids, _, _ = kmeans_manual(X, 3, random_state=0)
    assert adjusted_rand_score(labels, found) == 1
    assert centroids.shape == (3, 2)


def test_benjamini_hochberg_matches_scipy():
    p = np.random.default_rng(0).random(200) ** 3
    assert benjamini_hochberg(p) == pytest.approx(false_discovery_control(p))


def test_shuffle_keeps_labels_inside_their_group():
    labels, groups = np.arange(20), np.repeat([0, 1], 10)
    shuffled = shuffle_labels_within_groups(labels, groups, np.random.default_rng(0))
    assert sorted(shuffled[:10]) == list(range(10))
    assert not np.array_equal(shuffled, labels)


def test_wilson_interval_stays_inside_0_1():
    low, high = wilson_confidence_interval(10, 10)
    assert 0.6 < low < 1
    assert high == 1


def test_c_tf_idf_prefers_distinctive_terms():
    scores = c_tf_idf([[10, 10], [0, 10]])      # term 0 only appears in cluster 0
    assert scores[0, 0] > scores[0, 1]


def test_same_class_gap():
    S = np.array([[1, .9, .1], [.9, 1, .1], [.1, .1, 1]])
    assert same_class_gap(S, np.array(['a', 'a', 'b']), np.triu_indices(3, 1)) == pytest.approx(0.8)


@pytest.mark.parametrize('raw, clean', [('ibromyalgia', 'Fibromyalgia'), ('Bipolar Disorde', 'Bipolar Disorder'),
                                        ('3</span> users found this comment helpful.', None), (None, None)])
def test_condition_names(raw, clean):
    assert clean_condition_name(raw) == clean


def test_review_text():
    assert clean_review_text('"It&#039;s   great"') == "It's great"
