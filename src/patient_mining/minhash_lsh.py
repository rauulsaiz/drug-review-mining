"""Locality-sensitive hashing from scratch: MinHash for Jaccard similarity, random hyperplanes for cosine similarity.

Shingles -> MinHash signatures -> banding -> candidate pairs -> exact verification
(Leskovec, Rajaraman & Ullman, *Mining of Massive Datasets*, ch. 3).
"""
import zlib

import numpy as np

SHINGLE_LENGTH = 5          # characters per shingle
N_HASH_FUNCTIONS = 128      # length of each MinHash signature
N_BANDS = 16                # LSH bands
N_ROWS_PER_BAND = 8         # signature rows per band (N_BANDS * N_ROWS_PER_BAND <= N_HASH_FUNCTIONS)
RANDOM_SEED = 42


def build_character_shingle_ids(text, shingle_length=SHINGLE_LENGTH):
    # set of character shingles of one text, each hashed to a 32-bit int
    if len(text) <= shingle_length:
        shingles = {text}
    else:
        shingles = {text[i:i + shingle_length] for i in range(len(text) - shingle_length + 1)}
    return np.fromiter((zlib.crc32(shingle.encode('utf-8')) for shingle in shingles),
                       dtype=np.uint64, count=len(shingles))


def build_all_shingle_ids(texts, shingle_length=SHINGLE_LENGTH):
    # sorted arrays make the exact Jaccard computation faster later
    return [np.sort(build_character_shingle_ids(text, shingle_length)) for text in texts]


MERSENNE_PRIME = np.uint64((1 << 61) - 1)
MAX_32_BIT_VALUE = np.uint64((1 << 32) - 1)


def make_hash_function_coefficients(n_hash_functions=N_HASH_FUNCTIONS, random_seed=RANDOM_SEED):
    random_generator = np.random.default_rng(random_seed)
    p = int(MERSENNE_PRIME)
    coefficients_a = random_generator.integers(1, p, n_hash_functions, dtype=np.uint64)
    coefficients_b = random_generator.integers(0, p, n_hash_functions, dtype=np.uint64)
    return coefficients_a, coefficients_b


def compute_minhash_signatures(shingle_id_arrays, n_hash_functions=N_HASH_FUNCTIONS, random_seed=RANDOM_SEED):
    # signatures[i, j] = min over the shingles x of review i of h_j(x)
    coefficients_a, coefficients_b = make_hash_function_coefficients(n_hash_functions, random_seed)
    all_shingle_ids = np.concatenate(shingle_id_arrays)
    review_start_offsets = np.cumsum([0] + [len(a) for a in shingle_id_arrays[:-1]])
    signatures = np.empty((len(shingle_id_arrays), n_hash_functions), dtype=np.uint32)
    with np.errstate(over='ignore'):                   # the wrap-around is intended
        for j in range(n_hash_functions):
            hashed = ((coefficients_a[j] * all_shingle_ids + coefficients_b[j])
                      % MERSENNE_PRIME) & MAX_32_BIT_VALUE
            signatures[:, j] = np.minimum.reduceat(hashed, review_start_offsets)
    return signatures


def estimate_jaccard_from_signatures(signatures, index_pairs):
    # share of signature positions where two reviews agree
    return (signatures[index_pairs[:, 0]] == signatures[index_pairs[:, 1]]).mean(axis=1)


def compute_exact_jaccard(shingle_ids_a, shingle_ids_b):
    # |A intersect B| / |A union B| for two sorted arrays of unique ids
    n_shared = len(np.intersect1d(shingle_ids_a, shingle_ids_b, assume_unique=True))
    return n_shared / (len(shingle_ids_a) + len(shingle_ids_b) - n_shared)


def lsh_candidate_probability(jaccard_similarity, n_bands, n_rows_per_band):
    s = np.asarray(jaccard_similarity, dtype=float)
    return 1 - (1 - s ** n_rows_per_band) ** n_bands


def lsh_threshold(n_bands, n_rows_per_band):
    return (1 / n_bands) ** (1 / n_rows_per_band)


def compute_band_keys(signatures, band_index, n_rows_per_band):
    # one 64-bit bucket key per review for one band: reviews with equal keys share that band's bucket
    key_multipliers = np.random.default_rng(0).integers(1, 2**63, n_rows_per_band, dtype=np.uint64) | np.uint64(1)
    band = signatures[:, band_index * n_rows_per_band:(band_index + 1) * n_rows_per_band]
    with np.errstate(over='ignore'):                   # the wrap-around is intended
        return (band.astype(np.uint64) * key_multipliers).sum(axis=1)


def find_lsh_candidate_pairs(signatures, n_bands=N_BANDS, n_rows_per_band=N_ROWS_PER_BAND, max_bucket_size=1000):
    # returns (candidate index pairs with i < j, info dict)
    n_reviews, n_hash_functions = signatures.shape
    assert n_bands * n_rows_per_band <= n_hash_functions, 'bands x rows > signature length'
    pair_chunks, n_skipped_buckets, largest_bucket = [], 0, 0
    for band_index in range(n_bands):
        bucket_keys = compute_band_keys(signatures, band_index, n_rows_per_band)
        order = np.argsort(bucket_keys, kind='stable')
        sorted_keys = bucket_keys[order]
        run_starts = np.flatnonzero(np.r_[True, sorted_keys[1:] != sorted_keys[:-1]])
        run_lengths = np.diff(np.r_[run_starts, n_reviews])
        for start, length in zip(run_starts[run_lengths > 1], run_lengths[run_lengths > 1]):
            largest_bucket = max(largest_bucket, int(length))
            if length > max_bucket_size:               # avoid a quadratic blow-up
                n_skipped_buckets += 1
                continue
            members = np.sort(order[start:start + length])
            i, j = np.triu_indices(length, k=1)
            pair_chunks.append(np.stack([members[i], members[j]], axis=1))

    candidate_pairs = np.unique(np.concatenate(pair_chunks), axis=0) if pair_chunks else np.empty((0, 2), dtype=np.int64)
    return candidate_pairs, {'n_skipped_large_buckets': n_skipped_buckets, 'largest_bucket_size': largest_bucket}


def are_lsh_candidates(signatures_a, signatures_b, n_bands, n_rows_per_band):
    # LSH rule for many pairs at once: pair k is a candidate if all rows of at least one band are equal
    n_used = n_bands * n_rows_per_band
    equal_values = signatures_a[:, :n_used] == signatures_b[:, :n_used]
    return equal_values.reshape(len(equal_values), n_bands, n_rows_per_band).all(axis=2).any(axis=1)


def count_lsh_candidates(signatures, n_bands, n_rows_per_band, max_bucket_size=1000):
    # pairs inside each bucket, summed over bands, WITHOUT building them (cheap). A pair found in two bands is
    # counted twice, so this is an upper bound. Large buckets are counted too: skipping them would hide lost pairs.
    n_candidate_pairs, n_large_buckets = 0, 0
    for band_index in range(n_bands):
        bucket_keys = compute_band_keys(signatures, band_index, n_rows_per_band)
        _, bucket_sizes = np.unique(bucket_keys, return_counts=True)
        bucket_sizes = bucket_sizes[bucket_sizes > 1].astype(np.int64)
        n_large_buckets += int((bucket_sizes > max_bucket_size).sum())
        n_candidate_pairs += int((bucket_sizes * (bucket_sizes - 1) // 2).sum())
    return n_candidate_pairs, n_large_buckets


def find_large_lsh_buckets(signatures, n_bands, n_rows_per_band, max_bucket_size=1000):
    # (band, member rows) of every bucket with more than max_bucket_size reviews: the ones find_lsh_candidate_pairs skips
    large_buckets = []
    for band_index in range(n_bands):
        bucket_keys = compute_band_keys(signatures, band_index, n_rows_per_band)   # same keys as find_lsh_candidate_pairs
        _, bucket_of_review, bucket_sizes = np.unique(bucket_keys, return_inverse=True, return_counts=True)
        bucket_of_review = bucket_of_review.ravel()
        for bucket_index in np.flatnonzero(bucket_sizes > max_bucket_size):
            large_buckets.append((band_index, np.flatnonzero(bucket_of_review == bucket_index)))
    return large_buckets


def cosine_of_pairs(vectors, index_pairs, chunk_size=50_000):
    # exact cosine similarity = dot product, because the vectors have length 1 (in chunks to limit memory)
    if len(index_pairs) == 0:
        return np.empty(0)
    return np.concatenate([np.einsum('ij,ij->i', vectors[index_pairs[start:start + chunk_size, 0]],
                                     vectors[index_pairs[start:start + chunk_size, 1]])
                           for start in range(0, len(index_pairs), chunk_size)])


def cosine_to_bit_agreement(cosine_similarity):
    # chance that a random hyperplane leaves two vectors on the same side: 1 - angle / pi
    return 1 - np.arccos(np.clip(np.asarray(cosine_similarity, dtype=float), -1, 1)) / np.pi


def semantic_lsh_candidate_probability(cosine_similarity, n_bands, n_rows_per_band):
    # §1.4's S-curve with the bit agreement in place of the Jaccard similarity
    return lsh_candidate_probability(cosine_to_bit_agreement(cosine_similarity), n_bands, n_rows_per_band)


def semantic_lsh_threshold(n_bands, n_rows_per_band):
    # §1.4's threshold (1/b)^(1/r) is a bit agreement p; the cosine with that agreement is cos(pi * (1 - p))
    return float(np.cos(np.pi * (1 - lsh_threshold(n_bands, n_rows_per_band))))


def compute_hyperplane_signatures(vectors, n_hyperplanes, random_seed=RANDOM_SEED, chunk_size=10_000):
    # bit k of a review = 1 if its vector lies on the positive side of random hyperplane k (Gaussian normal vector)
    hyperplanes = np.random.default_rng(random_seed).standard_normal((vectors.shape[1], n_hyperplanes)).astype(np.float32)
    bits = np.empty((len(vectors), n_hyperplanes), dtype=np.uint8)
    for start in range(0, len(vectors), chunk_size):
        bits[start:start + chunk_size] = vectors[start:start + chunk_size] @ hyperplanes >= 0
    return bits
