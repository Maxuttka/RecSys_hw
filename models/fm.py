import numpy as np
from scipy import sparse


class FactorizationMachine:

    def __init__(
        self,
        n_users: int,
        n_items: int,
        user_country: np.ndarray,
        item_price_bin: np.ndarray,
        item_name_group: np.ndarray,
        factors: int = 12,
        learning_rate: float = 0.02,
        regularization: float = 1e-5,
        epochs: int = 2,
        batch_size: int = 4096,
        random_state: int = 42,
    ):
        self.n_users = n_users
        self.n_items = n_items
        self.user_country = user_country.astype(np.int64)
        self.item_price_bin = item_price_bin.astype(np.int64)
        self.item_name_group = item_name_group.astype(np.int64)
        self.factors = factors
        self.learning_rate = learning_rate
        self.regularization = regularization
        self.epochs = epochs
        self.batch_size = batch_size
        self.random_state = random_state

        self.user_offset = 0
        self.item_offset = n_users
        self.country_offset = self.item_offset + n_items
        self.price_offset = self.country_offset + int(user_country.max()) + 1
        self.name_offset = self.price_offset + int(item_price_bin.max()) + 1
        self.n_features = self.name_offset + int(item_name_group.max()) + 1
        self.bias = 0.0
        self.linear: np.ndarray | None = None
        self.latent: np.ndarray | None = None

    def _features(self, users: np.ndarray, items: np.ndarray) -> np.ndarray:
        return np.column_stack(
            [
                self.user_offset + users,
                self.item_offset + items,
                self.country_offset + self.user_country[users],
                self.price_offset + self.item_price_bin[items],
                self.name_offset + self.item_name_group[items],
            ]
        ).astype(np.int64)

    def _raw_score(self, features: np.ndarray) -> np.ndarray:
        linear_score = self.linear[features].sum(axis=1)
        vectors = self.latent[features]
        vector_sum = vectors.sum(axis=1)
        interaction = 0.5 * (
            (vector_sum * vector_sum) - (vectors * vectors).sum(axis=1)
        ).sum(axis=1)
        return self.bias + linear_score + interaction

    def fit(self, interactions: sparse.csr_matrix) -> "FactorizationMachine":
        x = interactions.tocsr().copy()
        x.data[:] = 1.0
        coo = x.tocoo()
        positive_users = coo.row.astype(np.int64)
        positive_items = coo.col.astype(np.int64)
        rng = np.random.default_rng(self.random_state)
        self.linear = np.zeros(self.n_features, dtype=np.float32)
        self.latent = rng.normal(0, 0.02, (self.n_features, self.factors)).astype(np.float32)

        for _ in range(self.epochs):
            negative_items = rng.integers(0, self.n_items, size=positive_items.size)
            collisions = np.asarray(x[positive_users, negative_items]).ravel() > 0
            while collisions.any():
                negative_items[collisions] = rng.integers(0, self.n_items, size=collisions.sum())
                collisions = np.asarray(x[positive_users, negative_items]).ravel() > 0

            users = np.concatenate([positive_users, positive_users])
            items = np.concatenate([positive_items, negative_items])
            labels = np.concatenate(
                [np.ones(positive_items.size), np.zeros(negative_items.size)]
            ).astype(np.float32)
            order = rng.permutation(labels.size)

            for start in range(0, labels.size, self.batch_size):
                batch = order[start : start + self.batch_size]
                features = self._features(users[batch], items[batch])
                y = labels[batch]
                vectors = self.latent[features].copy()
                vector_sum = vectors.sum(axis=1)
                logits = self.bias + self.linear[features].sum(axis=1)
                logits += 0.5 * (
                    (vector_sum * vector_sum) - (vectors * vectors).sum(axis=1)
                ).sum(axis=1)
                logits = np.clip(logits, -20, 20)
                gradient = (1.0 / (1.0 + np.exp(-logits)) - y).astype(np.float32)
                scale = self.learning_rate / len(batch)

                self.bias -= self.learning_rate * float(gradient.mean())
                linear_grad = np.repeat(gradient[:, None], features.shape[1], axis=1)
                linear_grad += self.regularization * self.linear[features]
                np.add.at(self.linear, features.ravel(), -scale * linear_grad.ravel())

                latent_grad = gradient[:, None, None] * (vector_sum[:, None, :] - vectors)
                latent_grad += self.regularization * vectors
                np.add.at(
                    self.latent,
                    features.ravel(),
                    -scale * latent_grad.reshape(-1, self.factors),
                )
        return self

    def score_users(self, user_ids: np.ndarray, chunk_size: int = 200_000) -> np.ndarray:
        users = np.repeat(user_ids.astype(np.int64), self.n_items)
        items = np.tile(np.arange(self.n_items, dtype=np.int64), len(user_ids))
        result = np.empty(users.size, dtype=np.float32)
        for start in range(0, users.size, chunk_size):
            end = min(start + chunk_size, users.size)
            result[start:end] = self._raw_score(self._features(users[start:end], items[start:end]))
        return result.reshape(len(user_ids), self.n_items)
