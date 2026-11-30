"""Statistical tests shared by the analyses."""
import numpy as np
from scipy.stats import fisher_exact


def benjamini_hochberg(p_values):
    # q-value of each test: the smallest false discovery rate at which the test would count as significant
    p_values = np.asarray(p_values, dtype=float)
    n_tests = len(p_values)
    if n_tests == 0:
        return p_values
    order = np.argsort(p_values)
    scaled = p_values[order] * n_tests / np.arange(1, n_tests + 1)
    q_sorted = np.minimum.accumulate(scaled[::-1])[::-1]
    q_values = np.empty(n_tests)
    q_values[order] = np.minimum(q_sorted, 1.0)
    return q_values


def fisher_greater(n_xy, n_x, n_y, n):
    # one-sided Fisher test on the 2x2 table X present/absent x Y present/absent
    table = [[n_xy, n_x - n_xy], [n_y - n_xy, n - n_x - n_y + n_xy]]
    return fisher_exact(table, alternative='greater').pvalue


def wilson_confidence_interval(n_found, n_total, z=1.96):
    # 95% confidence interval (Wilson score) for a share measured as n_found out of n_total.
    # Unlike share ± 1.96 x standard error, it stays inside [0, 1] and is not zero-width when the share is 0 or 1.
    if n_total == 0:
        return float('nan'), float('nan')
    share = n_found / n_total
    denominator = 1 + z**2 / n_total
    centre = (share + z**2 / (2 * n_total)) / denominator
    half_width = z * np.sqrt(share * (1 - share) / n_total + z**2 / (4 * n_total**2)) / denominator
    return max(0.0, centre - half_width), min(1.0, centre + half_width)


def shuffle_labels_within_groups(labels, group_codes, random_generator, positions_by_group=None):
    # random permutation of the labels that only moves a label between members of the same group.
    # Both orders list the members group by group (the second in random order inside each group, because
    # group code + a random number in [0, 1) sorts by group first), so position k of each is in the same group.
    if positions_by_group is None:                         # does not change between shuffles: pass it in to save time
        positions_by_group = np.argsort(group_codes, kind='stable')
    shuffled_positions_by_group = np.argsort(group_codes + random_generator.random(len(labels)))
    shuffled_labels = np.empty_like(labels)
    shuffled_labels[positions_by_group] = labels[shuffled_positions_by_group]
    return shuffled_labels
