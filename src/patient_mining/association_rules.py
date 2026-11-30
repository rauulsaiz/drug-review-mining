"""Association rules (support, confidence, lift, interest) from frequent itemsets."""
from itertools import combinations


def generate_rules(itemsets, n_baskets):
    # every rule X -> Y from the frequent itemsets of size >= 2 (the counts of X and Y are in `itemsets` by monotonicity)
    rows = []
    for k in sorted(itemsets):
        if k < 2:
            continue
        for itemset, n_xy in itemsets[k].items():
            for size in range(1, k):
                for antecedent in combinations(itemset, size):
                    consequent = tuple(i for i in itemset if i not in antecedent)
                    n_x, n_y = itemsets[len(antecedent)][antecedent], itemsets[len(consequent)][consequent]
                    confidence, p_y = n_xy / n_x, n_y / n_baskets
                    rows.append({'antecedent': antecedent, 'consequent': consequent, 'k': k, 'count': n_xy,
                                 'n_antecedent': n_x, 'n_consequent': n_y, 'support': n_xy / n_baskets,
                                 'confidence': confidence, 'lift': confidence / p_y, 'interest': confidence - p_y})
    return rows
