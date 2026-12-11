import csv
import gzip
import hashlib
import heapq
import json
import re
from collections import Counter

import numpy as np


def user_seed(user, seed):
    key = f"{seed}:{user}".encode()
    return int.from_bytes(hashlib.blake2b(key, digest_size=8).digest(), "big")


def ratings_dict(value):
    return json.loads(value.replace("'", '"'))


def load_ratings(path, limit, seed, min_ratings, min_likes):
    csv.field_size_limit(20_000_000)
    all_train_items = set()
    all_test_items = set()
    all_train = Counter()
    all_test = Counter()
    sample = []
    users = eligible = 0

    with gzip.open(path, "rt", encoding="utf-8", newline="") as source:
        for row in csv.DictReader(source):
            user = row["userId"]
            train = ratings_dict(row["trainRatings"])
            test = ratings_dict(row["testRatings"])
            users += 1
            all_train.update(train.values())
            all_test.update(test.values())
            all_train_items.update(train)
            all_test_items.update(test)

            if len(train) < min_ratings or sum(v == 1 for v in train.values()) < min_likes:
                continue
            eligible += 1
            priority = -user_seed(user, seed)
            if len(sample) < limit:
                heapq.heappush(sample, (priority, user, train, test))
            elif priority > sample[0][0]:
                heapq.heapreplace(sample, (priority, user, train, test))

    selected = {user: (train, test) for _, user, train, test in sorted(sample, reverse=True)}
    train_items = {item for train, _ in selected.values() for item in train}
    test_items = {item for _, test in selected.values() for item in test}
    summary = [
        (users, len(all_train_items), len(all_test_items), len(all_train_items | all_test_items),
         all_train.total(), all_test.total()),
        (len(selected), len(train_items), len(test_items), len(train_items | test_items),
         sum(len(train) for train, _ in selected.values()),
         sum(len(test) for _, test in selected.values())),
    ]
    return selected, summary, eligible, all_train


def split_ratings(selected, seed):
    history, training, validation = {}, {}, {}
    for user, (train, _) in selected.items():
        items = sorted(train)
        order = np.random.default_rng(user_seed(user, seed + 1)).permutation(len(items))
        first = int(0.65 * len(items))
        second = int(0.85 * len(items))
        for part, indices in zip((history, training, validation),
                                 (order[:first], order[first:second], order[second:])):
            part[user] = {items[i]: train[items[i]] for i in indices}
    return history, training, validation


def history_counts(history):
    views = Counter()
    likes = Counter()
    for seen in history.values():
        views.update(seen.keys())
        likes.update(item for item, rating in seen.items() if rating == 1)
    return views, likes


def load_metadata(path, catalog):
    wanted = set(catalog)
    metadata = {}
    with gzip.open(path, "rt", encoding="utf-8", newline="") as source:
        for row in csv.DictReader(source):
            item = row["itemId"]
            if item in wanted:
                title = " ".join(row["title"].split())
                content = re.sub(r"https?://\S+", " ", row["content"][:1600])
                metadata[item] = (title, f"{title} {' '.join(content.split())[:900]}".strip())

    titles, texts = zip(*(metadata.get(item, ("", "")) for item in catalog))
    return titles, texts
