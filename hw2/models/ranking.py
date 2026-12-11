import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier


def rated_pairs(history, heldout, index, neighbors, retained, keep_groups=False):
    pair_indices, labels, groups = [], [], []
    list_size = neighbors.shape[1]
    kept = [np.flatnonzero(mask) for mask in retained]

    for user, seen in history.items():
        rated = {index[item]: rating for item, rating in heldout[user].items()
                 if item in index and rating in (0, 1) and item not in seen}
        if not rated:
            continue
        for item, rating in seen.items():
            if rating != 1 or item not in index:
                continue
            anchor = index[item]
            begin = len(labels)
            for position in kept[anchor]:
                candidate = neighbors[anchor, position]
                if candidate in rated:
                    pair_indices.append(anchor * list_size + position)
                    labels.append(rated[candidate])
            if keep_groups and begin < len(labels):
                groups.append(slice(begin, len(labels)))

    return np.asarray(pair_indices, dtype=np.intp), np.asarray(labels, dtype=np.int8), groups


def attractiveness(features, relevance, pair_indices, labels, seed):
    flat = features.reshape(-1, features.shape[-1])
    inputs = np.column_stack((flat, relevance.ravel()))
    model = HistGradientBoostingClassifier(learning_rate=0.08, max_iter=100,
                                          max_leaf_nodes=23, l2_regularization=2,
                                          early_stopping=False, random_state=seed)
    model.fit(inputs[pair_indices], labels)
    probabilities = model.predict_proba(inputs)[:, 1]
    return probabilities.astype(np.float32).reshape(relevance.shape)


def top_scores(ids, scores, limit):
    order = np.lexsort((ids, -scores[ids]))
    return ids[order[:limit]]


def best_by_item(items, scores, n):
    best = np.full(n, -np.inf, dtype=np.float32)
    np.maximum.at(best, items, scores)
    return best


def candidate_pools(seen, index, neighbors, retrieval, retained, limit):
    n = len(index)
    anchors = [index[item] for item, rating in seen.items() if rating == 1 and item in index]
    available = np.ones(n, dtype=bool)
    available[[index[item] for item in seen if item in index]] = False
    candidates = neighbors[anchors].ravel()
    kept = retained[anchors].ravel()
    scores = retrieval[anchors].ravel()
    raw = best_by_item(candidates, scores, n)
    filtered = best_by_item(candidates[kept], scores[kept], n)
    before = top_scores(np.flatnonzero(available & np.isfinite(raw)), raw, limit)
    after = top_scores(np.flatnonzero(available & np.isfinite(filtered)), filtered, limit)
    return anchors, candidates, kept, available, before, after


def recommend(selected, index, neighbors, retrieval, retained, relevance, attractive,
              popularity, candidate_limit, k):
    n = len(index)
    popular_order = top_scores(np.arange(n), popularity, n)
    results = {}
    for user, (train, _) in selected.items():
        anchors, candidates, kept, available, before, after = candidate_pools(
            train, index, neighbors, retrieval, retained, candidate_limit
        )
        popular = popular_order[available[popular_order]][:k]

        rel_scores = relevance[anchors].ravel()
        raw_rel = best_by_item(candidates, rel_scores, n)
        rel = best_by_item(candidates[kept], rel_scores[kept], n)
        attr = best_by_item(candidates[kept], attractive[anchors].ravel()[kept], n)
        results[user] = {
            "before": before,
            "after": after,
            "popular": popular,
            "unfiltered": top_scores(before, raw_rel, k),
            "relevance": top_scores(after, rel, k),
            "attractiveness": top_scores(after, attr, k),
        }

    return results


def test_targets(selected, index):
    targets = {}
    counts = dict(no_positive=0, no_available=0, outside=0, seen=0, valid=0)
    for user, (train, test) in selected.items():
        positives = [item for item, value in test.items() if value == 1]
        if not positives:
            counts["no_positive"] += 1
            continue

        relevant = set()
        for item in positives:
            if item in train:
                counts["seen"] += 1
            elif item not in index:
                counts["outside"] += 1
            else:
                relevant.add(index[item])
        if not relevant:
            counts["no_available"] += 1
            continue
        counts["valid"] += len(relevant)
        targets[user] = relevant

    return targets, counts


def ndcg(hits, relevant, k):
    weights = 1 / np.log2(np.arange(2, k + 2))
    if relevant == 0:
        return 0.0
    return np.dot(hits, weights[:len(hits)]) / weights[:min(relevant, k)].sum()


def group_ndcg(labels, scores, groups, k):
    values = []
    for group in groups:
        grades = labels[group]
        relevant = int(grades.sum())
        if relevant == 0 or relevant == len(grades):
            continue
        order = np.argsort(-scores[group], kind="stable")[:k]
        values.append(ndcg(grades[order], relevant, k))
    return float(np.mean(values)), len(values)


def user_metrics(recommendations, targets, variant, k):
    recall, discounted = [], []
    for user, relevant in targets.items():
        hits = [item in relevant for item in recommendations[user][variant][:k]]
        recall.append(sum(hits) / len(relevant))
        discounted.append(ndcg(hits, len(relevant), k))
    return float(np.mean(recall)), float(np.mean(discounted))
