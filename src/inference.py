import joblib
import numpy as np
from scipy import sparse
from typing import List, Optional


def recommend(selected_movies: List[str], top_k: int = 5, genres_filter: Optional[List[str]] = None):
    # Load model and artifacts
    model = joblib.load("models/model.pkl")
    item_labels = joblib.load("models/item_labels.pkl")
    item_features = joblib.load("models/item_features.pkl")

    n_items = len(item_labels)
    n_genres = item_features.shape[1]

    # Build a fast lookup dictionary for movie titles
    label_to_idx = {label: idx for idx, label in enumerate(item_labels)}

    # Build user feature vector by aggregating genre vectors of selected movies
    user_features_vector = sparse.lil_matrix((1, n_genres))

    for movie in selected_movies:
        if movie in label_to_idx:
            idx = label_to_idx[movie]
            user_features_vector += item_features[idx]
        else:
            print(f"[WARNING] Movie not found: '{movie}'")

    # Normalize the user feature vector
    total = user_features_vector.sum()
    if total > 0:
        user_features_vector = user_features_vector / total

    user_features_vector = user_features_vector.tocsr()

    # Predict scores for all items
    scores = model.predict(
        user_ids=0,
        item_ids=np.arange(n_items),
        user_features=user_features_vector
    )

    # Exclude already selected movies from recommendations
    selected_indices = {label_to_idx[m] for m in selected_movies if m in label_to_idx}
    scores[list(selected_indices)] = -np.inf

    # Apply genre filter if provided
    if genres_filter:
        item_features_genres = joblib.load("models/item_features_genres.pkl")
        genre_list = joblib.load("models/genre_labels.pkl")
        genre_filter_cols = [genre_list.index(g) for g in genres_filter if g in genre_list]

        for i in range(n_items):
            item_genre_vector = item_features_genres[i].toarray().flatten()
            # Exclude items that don't match any of the selected genres
            if not any(item_genre_vector[g] > 0 for g in genre_filter_cols):
                scores[i] = -np.inf

    top_indices = np.argsort(-scores)[:top_k]
    return [item_labels[i] for i in top_indices]
