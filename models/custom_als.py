import numpy as np
from scipy import sparse

from .als import ImplicitALS


def build_custom_targets(
    purchase_counts: sparse.csr_matrix,
    quantities: sparse.csr_matrix,
    quantity_weight: float = 0.25,
    repeat_weight: float = 0.15,
) -> sparse.csr_matrix:
    counts = purchase_counts.astype(np.float32).tocsr()
    qty = quantities.astype(np.float32).tocsr()
    targets = counts.copy()
    targets.data = (
        1.0
        + quantity_weight * np.log1p(np.clip(qty.data, 0, 20))
        + repeat_weight * np.log1p(counts.data)
    ).astype(np.float32)
    return targets


class CustomTargetALS(ImplicitALS):

    pass
