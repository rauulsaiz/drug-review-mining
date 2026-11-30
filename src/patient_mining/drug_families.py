"""Drug families: brand and generic names of one medicine."""
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components


def build_drug_families(drug_name_alias_lists):
    # names that appeared on the same review are one medicine: link them and take connected groups
    all_drug_names = sorted({name for aliases in drug_name_alias_lists for name in aliases})
    name_index = {name: index for index, name in enumerate(all_drug_names)}
    links = np.array([(name_index[aliases[0]], name_index[other_name])
                      for aliases in drug_name_alias_lists for other_name in aliases[1:]], dtype=np.int64).reshape(-1, 2)
    name_graph = coo_matrix((np.ones(len(links)), (links[:, 0], links[:, 1])),
                            shape=(len(all_drug_names), len(all_drug_names)))
    _, family_of_name = connected_components(name_graph, directed=False)
    return dict(zip(all_drug_names, family_of_name.tolist()))
