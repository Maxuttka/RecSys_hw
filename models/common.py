import numpy as np
from scipy import sparse


def keep_top_k(matrix: sparse.spmatrix, k: int) -> sparse.csr_matrix:
    matrix = matrix.tocsr()
    rows, cols, values = [], [], []
    for row in range(matrix.shape[0]):
        start, end = matrix.indptr[row], matrix.indptr[row + 1]
        row_values = matrix.data[start:end]
        row_cols = matrix.indices[start:end]
        if row_values.size > k:
            chosen = np.argpartition(row_values, -k)[-k:]
            row_values = row_values[chosen]
            row_cols = row_cols[chosen]
        positive = row_values > 0
        rows.extend([row] * int(positive.sum()))
        cols.extend(row_cols[positive])
        values.extend(row_values[positive])
    return sparse.csr_matrix(
        (np.asarray(values, dtype=np.float32), (rows, cols)),
        shape=matrix.shape,
        dtype=np.float32,
    )


def mask_seen(scores: np.ndarray, history: sparse.csr_matrix) -> np.ndarray:
    scores = np.asarray(scores, dtype=np.float32).copy()
    history = history.tocsr()
    for row in range(history.shape[0]):
        seen = history.indices[history.indptr[row] : history.indptr[row + 1]]
        scores[row, seen] = -np.inf
    return scores


def top_k_indices(scores: np.ndarray, k: int = 10) -> np.ndarray:
    k = min(k, scores.shape[1])
    part = np.argpartition(scores, -k, axis=1)[:, -k:]
    part_scores = np.take_along_axis(scores, part, axis=1)
    order = np.argsort(-part_scores, axis=1)
    return np.take_along_axis(part, order, axis=1)


def evaluate_top_k(
    recommendations: np.ndarray,
    ground_truth: list[set[int]],
    k: int = 10,
) -> dict[str, float]:
    recalls, ndcgs = [], []
    discounts = 1.0 / np.log2(np.arange(2, k + 2))
    for recs, relevant in zip(recommendations[:, :k], ground_truth):
        if not relevant:
            continue
        hits = np.fromiter((item in relevant for item in recs), dtype=np.float32)
        recalls.append(float(hits.sum() / len(relevant)))
        ideal = discounts[: min(len(relevant), k)].sum()
        ndcgs.append(float((hits * discounts).sum() / ideal))
    return {
        f"Recall@{k}": float(np.mean(recalls)),
        f"NDCG@{k}": float(np.mean(ndcgs)),
        "users": len(recalls),
    }
