import numpy as np
from scipy import sparse


class EASE:
    def __init__(self, regularization: float = 300.0):
        self.regularization = regularization
        self.weights: np.ndarray | None = None

    def fit(self, interactions: sparse.csr_matrix) -> "EASE":
        x = interactions.astype(np.float64).tocsr().copy()
        x.data[:] = 1.0
        gram = (x.T @ x).toarray()
        diagonal = np.arange(gram.shape[0])
        gram[diagonal, diagonal] += self.regularization
        inverse = np.linalg.inv(gram)
        weights = -inverse / np.diag(inverse)[None, :]
        weights[diagonal, diagonal] = 0.0
        self.weights = weights.astype(np.float32)
        return self

    def score(self, history: sparse.csr_matrix) -> np.ndarray:
        return np.asarray(history.astype(np.float32) @ self.weights)
