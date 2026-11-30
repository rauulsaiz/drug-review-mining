"""k-means with k-means++ initialisation and the Davies-Bouldin index, from scratch."""
import numpy as np


def davies_bouldin_manual(X, labels):
    """
    Davies-Bouldin index computed from first principles.

        DB = (1/k) Σᵢ  max_{j≠i}  (rᵢ + rⱼ) / dᵢⱼ

    sᵢ  = mean distance of cluster i's points to their centroid  (scatter / tightness)
    dᵢⱼ = distance between centroids i and j                     (separation)
    """
    cluster_ids = np.unique(labels)

    # 1. Centroid of each cluster
    centroids = {c: X[labels == c].mean(axis=0) for c in cluster_ids}

    # 2. Scatter sᵢ — mean Euclidean distance from points to their centroid
    scatter = {}
    for c in cluster_ids:
        pts = X[labels == c]
        scatter[c] = np.linalg.norm(pts - centroids[c], axis=1).mean()

    # 3. For each cluster i find the worst ratio Rᵢⱼ = (sᵢ + sⱼ) / dᵢⱼ
    db_per_cluster = []
    for i in cluster_ids:
        worst = max(
            (scatter[i] + scatter[j]) / np.linalg.norm(centroids[i] - centroids[j])
            for j in cluster_ids if j != i
        )
        db_per_cluster.append(worst)

    return float(np.mean(db_per_cluster))


def kmeans_plus_plus_init(X, k, rng):
    """Select k initial centroids using the k-means++ scheme."""
    n = X.shape[0]
    centroids = [X[rng.randint(n)].copy()]   # first centroid: uniform random

    for _ in range(k - 1):
        C        = np.array(centroids)                            # (c, d)
        diff     = X[:, np.newaxis, :] - C[np.newaxis, :, :]     # (n, c, d)
        sq_dists = (diff ** 2).sum(axis=2).min(axis=1)           # (n,) min sq-dist to nearest centroid
        probs    = sq_dists / sq_dists.sum()
        centroids.append(X[rng.choice(n, p=probs)].copy())

    return np.array(centroids)   # (k, d)


def kmeans_manual(X, k, max_iter=100, tol=1e-6, random_state=42):
    """K-means with k-means++ init. Returns (labels, centroids, n_iter, inertia)."""
    rng       = np.random.RandomState(random_state)
    centroids = kmeans_plus_plus_init(X, k, rng)
    labels    = np.zeros(len(X), dtype=int)

    for n_iter in range(1, max_iter + 1):
        # Assignment step — vectorised (n, k) squared-distance matrix
        diff       = X[:, np.newaxis, :] - centroids[np.newaxis, :, :]  # (n, k, d)
        sq_dists   = (diff ** 2).sum(axis=2)                             # (n, k)
        new_labels = sq_dists.argmin(axis=1)

        if np.array_equal(new_labels, labels):
            break
        labels = new_labels

        # Update step — recompute centroids
        new_centroids = np.array([
            X[labels == c].mean(axis=0) if (labels == c).any() else centroids[c]
            for c in range(k)
        ])
        if np.linalg.norm(new_centroids - centroids) < tol:
            centroids = new_centroids
            break
        centroids = new_centroids

    inertia = float(sq_dists[np.arange(len(X)), labels].sum())
    return labels, centroids, n_iter, inertia
