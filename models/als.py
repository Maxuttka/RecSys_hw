import numpy as np
from scipy import sparse


class ImplicitALS:

    def __init__(
        self,
        factors: int = 16,
        regularization: float = 0.1,
        alpha: float = 10.0,
        iterations: int = 4,
        random_state: int = 42,
    ):
        self.factors = factors
        self.regularization = regularization
        self.alpha = alpha
        self.iterations = iterations
        self.random_state = random_state
        self.user_factors: np.ndarray | None = None
        self.item_factors: np.ndarray | None = None

    def _least_squares(
        self,
        Cui: sparse.csr_matrix,
        fixed: np.ndarray,
        targets: sparse.csr_matrix | None,
    ) -> np.ndarray:
        n_rows = Cui.shape[0]
        result = np.zeros((n_rows, self.factors), dtype=np.float32)
        gram = fixed.T @ fixed
        eye = np.eye(self.factors, dtype=np.float32)
        for row in range(n_rows):
            start, end = Cui.indptr[row], Cui.indptr[row + 1]
            ids = Cui.indices[start:end]
            strengths = Cui.data[start:end]
            if ids.size == 0:
                continue
            y = fixed[ids]
            confidence = 1.0 + self.alpha * np.log1p(strengths)
            if targets is None:
                target = np.ones(ids.size, dtype=np.float32)
            else:
                t_start, t_end = targets.indptr[row], targets.indptr[row + 1]
                target = targets.data[t_start:t_end]
            a = gram + (y.T * (confidence - 1.0)) @ y + self.regularization * eye
            b = y.T @ (confidence * target)
            result[row] = np.linalg.solve(a, b)
        return result

    def fit(
        self,
        interactions: sparse.csr_matrix,
        targets: sparse.csr_matrix | None = None,
    ) -> "ImplicitALS":
        x = interactions.astype(np.float32).tocsr()
        target_x = None if targets is None else targets.astype(np.float32).tocsr()
        rng = np.random.default_rng(self.random_state)
        self.user_factors = rng.normal(0, 0.01, (x.shape[0], self.factors)).astype(np.float32)
        self.item_factors = rng.normal(0, 0.01, (x.shape[1], self.factors)).astype(np.float32)
        for _ in range(self.iterations):
            self.user_factors = self._least_squares(x, self.item_factors, target_x)
            self.item_factors = self._least_squares(
                x.T.tocsr(),
                self.user_factors,
                None if target_x is None else target_x.T.tocsr(),
            )
        return self

    def score_users(self, user_ids: np.ndarray) -> np.ndarray:
        return self.user_factors[user_ids] @ self.item_factors.T
