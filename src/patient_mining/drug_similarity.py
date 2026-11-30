"""Similarity between drug experience profiles and its agreement with the ATC classes."""
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage
from scipy.spatial.distance import squareform


def centred_cosine(profile):
    X = profile.to_numpy(dtype=float)
    X = X - X.mean(axis=0)
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    X = X / np.where(norms == 0, 1, norms)
    return pd.DataFrame(X @ X.T, index=profile.index, columns=profile.index)


def drug_tree(similarity):
    # average-linkage hierarchical clustering on the distance 1 - similarity
    distance = (1 - similarity.to_numpy()).clip(min=0)
    np.fill_diagonal(distance, 0)
    return linkage(squareform(distance, checks=False), method='average')


def same_class_gap(S, labels, iu):
    same = (labels[:, None] == labels[None, :])[iu]
    values = S[iu]
    return values[same].mean() - values[~same].mean()


def nearest_neighbour_agreement(S, labels, eligible):
    S = S.copy()
    np.fill_diagonal(S, -np.inf)
    nearest = S.argmax(axis=1)
    return (labels[nearest] == labels)[eligible].mean()
