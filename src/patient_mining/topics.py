"""Topic descriptions of a cluster: class-based TF-IDF, KeyBERT-style keyword selection and NPMI coherence."""
import numpy as np


def c_tf_idf(counts):
    """Class-based TF-IDF (the idea of BERTopic), written by hand.
    counts[c, t] = how many times term t appears in ALL reviews of cluster c (a cluster = one big document).
    score[c, t] = tf[c, t] * log(1 + A / f[t])
      tf[c, t] = counts[c, t] / total words of cluster c     (share of the cluster's words that is t)
      f[t]     = counts of t in all clusters together
      A        = mean number of words per cluster
    A term scores high when it is frequent in this cluster and rare in the other clusters."""
    counts = np.asarray(counts, dtype=float)
    tf = counts / np.maximum(counts.sum(axis=1, keepdims=True), 1)
    A = counts.sum(axis=1).mean()
    f = np.maximum(counts.sum(axis=0), 1)
    return tf * np.log(1 + A / f)


# Keyword selection: c-TF-IDF candidates re-ranked with BioLORD, specific to the cluster (centroid minus condition centroid) and diverse (MMR).
def keybert_rank(centroid, cand_vecs, cands, top_n=5, diversity=0.5, baseline=None):
    """Pick top_n candidate terms that are close to the cluster centroid, different from each other (MMR),
    and specific to the cluster: if `baseline` (centroid of the whole condition) is given, its similarity is subtracted.
    score(i) = (1 - diversity) * [cos(cand_i, centroid) - cos(cand_i, baseline)] - diversity * max cos(cand_i, already chosen)"""
    sims = cand_vecs @ centroid
    if baseline is not None:
        sims = sims - cand_vecs @ baseline
    chosen = [int(np.argmax(sims))]
    while len(chosen) < min(top_n, len(cands)):
        rest = [i for i in range(len(cands)) if i not in chosen]
        redundancy = (cand_vecs[rest] @ cand_vecs[chosen].T).max(axis=1)
        score = (1 - diversity) * sims[rest] - diversity * redundancy
        chosen.append(rest[int(np.argmax(score))])
    return [cands[i] for i in chosen]


def npmi_of(X, eps=1e-12):
    # X: sparse binary matrix (reviews x terms). Mean NPMI over all pairs of terms.
    X = X.tocsc(); n = X.shape[0]; dfc = np.asarray(X.sum(axis=0)).ravel(); vals = []
    for i in range(X.shape[1]):
        for j in range(i + 1, X.shape[1]):
            pa, pb = dfc[i] / n, dfc[j] / n
            pab = float(X[:, i].multiply(X[:, j]).sum()) / n
            if pab <= 0 or pa == 0 or pb == 0: vals.append(-1.0)
            elif pab >= 1: vals.append(1.0)
            else: vals.append(np.log(pab / (pa * pb)) / (-np.log(pab)))
    return float(np.mean(vals)) if vals else float("nan")
