import numpy as np
from scipy.sparse import csr_matrix
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_curve
from sklearn.preprocessing import normalize


def update_factors(interactions, fixed, regularization, alpha):
    size = fixed.shape[1]
    normal = fixed.T @ fixed + regularization * np.eye(size, dtype=np.float32)
    factors = np.zeros((interactions.shape[0], size), dtype=np.float32)

    for row in range(interactions.shape[0]):
        start, end = interactions.indptr[row:row + 2]
        if start == end:
            continue
        vectors = fixed[interactions.indices[start:end]]
        lhs = normal + alpha * (vectors.T @ vectors)
        rhs = (1 + alpha) * vectors.sum(axis=0)
        factors[row] = np.linalg.solve(lhs, rhs)

    return factors


def als_items(history, index, seed, size, steps, regularization, alpha):
    rows, columns = [], []
    for row, seen in enumerate(history.values()):
        for item, rating in seen.items():
            if rating == 1 and item in index:
                rows.append(row)
                columns.append(index[item])
    interactions = csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, columns)),
                              shape=(len(history), len(index)))
    transposed = interactions.T.tocsr()
    rng = np.random.default_rng(seed)
    items = rng.normal(0, 0.01, size=(len(index), size)).astype(np.float32)
    for _ in range(steps):
        users = update_factors(interactions, items, regularization, alpha)
        items = update_factors(transposed, users, regularization, alpha)
    return normalize(items)


def text_features(texts, titles, seed, dimensions):
    words = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_df=0.9,
                            sublinear_tf=True, dtype=np.float32).fit_transform(texts)
    encoder = TruncatedSVD(n_components=min(dimensions, words.shape[1] - 1),
                           random_state=seed)
    embeddings = normalize(encoder.fit_transform(words))
    title_words = TfidfVectorizer(min_df=2, dtype=np.float32).fit_transform(titles)
    return words, title_words, embeddings


def pair_cosine(matrix, left, right):
    scores = np.empty(len(left), dtype=np.float32)
    for start in range(0, len(left), 8192):
        batch = slice(start, start + 8192)
        product = matrix[left[batch]].multiply(matrix[right[batch]])
        scores[batch] = np.asarray(product.sum(axis=1)).ravel()
    return scores


def make_lists(factors, embeddings, words, title_words, likes, rates, list_size, als_weight):
    n = len(factors)
    neighbors = np.empty((n, list_size), dtype=np.int32)
    features = np.empty((n, list_size, 8), dtype=np.float32)
    popularity = np.log1p(likes)

    for start in range(0, n, 128):
        anchors = np.arange(start, min(start + 128, n))
        als_similarity = factors[anchors] @ factors.T
        text_similarity = embeddings[anchors] @ embeddings.T
        retrieval = als_weight * als_similarity + (1 - als_weight) * text_similarity
        retrieval[np.arange(len(anchors)), anchors] = -np.inf
        best = np.argpartition(-retrieval, list_size - 1, axis=1)[:, :list_size]
        row = np.arange(len(anchors))[:, None]
        order = np.lexsort((best, -retrieval[row, best]), axis=1)
        best = np.take_along_axis(best, order, axis=1)

        neighbors[anchors] = best
        batch = features[anchors[0]:anchors[-1] + 1]
        batch[:, :, 0] = retrieval[row, best]
        batch[:, :, 1] = als_similarity[row, best]
        batch[:, :, 2] = text_similarity[row, best]
        batch[:, :, 3] = pair_cosine(words, np.repeat(anchors, list_size),
                                     best.ravel()).reshape(best.shape)
        batch[:, :, 4] = popularity[best]
        batch[:, :, 5] = rates[best]
        batch[:, :, 6] = popularity[anchors, None]
        batch[:, :, 7] = pair_cosine(title_words, np.repeat(anchors, list_size),
                                     best.ravel()).reshape(best.shape)

    return neighbors, features


def fit_relevance(texts, neighbors, features, seed, label_limit, min_lexical, min_semantic):
    n, list_size = neighbors.shape
    rng = np.random.default_rng(seed)
    sample = rng.choice(n * list_size, min(label_limit, n * list_size), replace=False)
    left = sample // list_size
    right = neighbors.ravel()[sample]
    has_text = np.array([bool(text.strip()) for text in texts])
    valid = has_text[left] & has_text[right]
    sample, left, right = sample[valid], left[valid], right[valid]

    chars = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 4), min_df=2,
                            max_features=80_000, sublinear_tf=True, dtype=np.float32)
    char_matrix = chars.fit_transform(texts)
    lexical = pair_cosine(char_matrix, left, right)
    flat = features.reshape(-1, features.shape[-1])
    semantic = flat[sample, 2]
    labels = (lexical >= min_lexical) & (semantic >= min_semantic)

    pair_codes = np.minimum(left, right) * n + np.maximum(left, right)
    _, pair_indices = np.unique(pair_codes, return_inverse=True)
    split = rng.random(pair_indices.max() + 1)[pair_indices]
    fit, tune, audit = split < 0.70, (split >= 0.70) & (split < 0.85), split >= 0.85

    columns = [1, 3, 7]
    examples = flat[sample][:, columns]
    model = LogisticRegression(class_weight="balanced", random_state=seed)
    model.fit(examples[fit], labels[fit])
    probabilities = model.predict_proba(examples[tune])[:, 1]
    precision, recall, thresholds = precision_recall_curve(labels[tune], probabilities)
    f2 = 5 * precision[:-1] * recall[:-1] / np.maximum(4 * precision[:-1] + recall[:-1], 1e-9)
    threshold = np.float32(thresholds[np.argmax(f2)])
    scores = model.predict_proba(flat[:, columns])[:, 1].astype(np.float32).reshape(n, list_size)
    audit_indices = sample[audit]
    audit_labels = labels[audit]
    statistics = [
        (int(mask.sum()), int(labels[mask].sum())) for mask in (fit, tune, audit)
    ]
    return scores, threshold, audit_indices, audit_labels, statistics
