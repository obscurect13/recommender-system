import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import joblib
import scipy.sparse as sp
import numpy as np
import urllib.request

from lightfm import LightFM
from lightfm.datasets import fetch_movielens
from lightfm.evaluation import precision_at_k, auc_score

# =========================
# 1. LOAD DATA
# =========================
data = fetch_movielens()

train = data["train"]
test = data["test"]
item_labels = data['item_labels']
item_features = data['item_features']
MOVIELENS_GENRES = [ 'Unknown', 'Action', 'Adventure', 'Animation', "Children's", 'Comedy',
                    'Crime', 'Documentary', 'Drama', 'Fantasy', 'Film-Noir',
                    'Horror', 'Musical', 'Mystery', 'Romance', 'Sci-Fi',
                    'Thriller', 'War', 'Western' ]

# Download u.item from MovieLens
os.makedirs("data", exist_ok=True)
urllib.request.urlretrieve(
    "https://files.grouplens.org/datasets/movielens/ml-100k/u.item",
    "data/u.item"
)

# Build genre matrix aligned with item_labels order
genre_dict_by_id = {}
title_to_id = {}
with open("data/u.item", encoding="latin-1") as f:
    for line in f:
        fields = line.strip().split("|")
        movie_id = int(fields[0])
        title = fields[1]
        genres = list(map(int, fields[5:24]))
        genre_dict_by_id[movie_id] = genres
        title_to_id[title] = movie_id
# LightFM item indices are 0-based, MovieLens IDs are 1-based
# So item index i = movie_id (i+1)
genre_matrix = []
for i in range(len(item_labels)):
    movie_id = i + 1  # LightFM index 0 → MovieLens ID 1
    genre_matrix.append(genre_dict_by_id.get(movie_id, [0] * 19))
genre_matrix = np.array(genre_matrix)
item_features_genres = sp.csr_matrix(genre_matrix)

# Build user features as a normalized genre affinity vector
# Each user is represented by the weighted average of genres from their rated movies
train_matrix = data['train'].toarray()
user_genre_affinity = train_matrix @ data['item_features'].toarray()

row_sums = user_genre_affinity.sum(axis=1, keepdims=True)
row_sums[row_sums == 0] = 1
user_features = sp.csr_matrix(user_genre_affinity / row_sums)

# =========================
# 2. MODEL
# =========================
model = LightFM(
    no_components=32,
    learning_rate=0.05,
    loss="warp"
)

# =========================
# 3. TRAINING
# =========================
model.fit(
    train,
    user_features=user_features,
    item_features=item_features,
    epochs=20,
    num_threads=1,
    verbose=True
)

# =========================
# 4. EVALUATION
# =========================
# Pass user and item features to get accurate metrics
precision = precision_at_k(
    model, test,
    train_interactions=train,
    user_features=user_features,
    item_features=item_features,
    k=5
).mean()

auc = auc_score(
    model, test,
    train_interactions=train,
    user_features=user_features,
    item_features=item_features
).mean()

print(f"\nPrecision@5: {precision:.4f}")
print(f"AUC: {auc:.4f}")

# =========================
# 5. SAVE ARTIFACTS
# =========================
os.makedirs("../models", exist_ok=True)

joblib.dump(model, "../models/model.pkl")
joblib.dump(item_labels, "../models/item_labels.pkl")
joblib.dump(item_features, "../models/item_features.pkl")
joblib.dump(item_features_genres, "../models/item_features_genres.pkl")
joblib.dump(MOVIELENS_GENRES, "../models/genre_labels.pkl")

print("\nModel saved successfully")
