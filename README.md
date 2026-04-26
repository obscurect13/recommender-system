# 🎬 Movie Recommender System

A content-based movie recommendation system built with **LightFM**, served via a **FastAPI** REST API and a **Streamlit** frontend. Supports genre filtering for personalized recommendations.

---

## 📁 Project Structure

```
project/
├── src/
│   ├── train.py                  # Training pipeline
│   └── inference.py              # Recommendation logic
├── api/
│   └── main.py                   # FastAPI application
├── app/
│   └── streamlit_app.py          # Streamlit frontend
├── data/
│   └── u.item                    # MovieLens raw file (auto-downloaded)
├── models/
│   ├── model.pkl                 # Trained LightFM model
│   ├── item_labels.pkl           # Movie titles
│   ├── item_features.pkl         # LightFM item feature matrix (1682 x 1682)
│   ├── item_features_genres.pkl  # Genre matrix for filtering (1682 x 19)
│   └── genre_labels.pkl          # List of 19 MovieLens genres
├── Dockerfile
├── docker-compose.yml
├── environment.yml
└── README.md
```

---

## ⚙️ Installation

### Option A — Conda (local)

```bash
conda env create -f environment.yml
conda activate app-env
```

### Option B — Docker

```bash
docker build -t movie-recommender .
docker run -p 8000:8000 -p 8501:8501 movie-recommender
```

---

## 🚀 Usage

### Step 1 — Train the model

```bash
python src/train.py
```

This will:
- Load the MovieLens 100K dataset via `fetch_movielens()`
- Download `u.item` to parse the genre matrix (1682 x 19)
- Build user features from genre affinity (normalized weighted average)
- Train a LightFM WARP model using the original item features (1682 x 1682)
- Evaluate with Precision@5 and AUC
- Save all artifacts to `models/`

### Step 2 — Start the API

```bash
uvicorn api.main:app --reload
```

API available at: `http://localhost:8000`

### Step 3 — Launch the Streamlit app

```bash
streamlit run app/streamlit_app.py
```

App available at: `http://localhost:8501`

### Docker Compose

```bash
docker-compose up --build
```

---

## 🔌 API Reference

### `GET /health`

Check that the API is running.

```json
{ "status": "ok" }
```

### `POST /recommend`

Get movie recommendations based on selected movies, with optional genre filter.

**Request body:**
```json
{
  "selected_movies": ["Toy Story (1995)"],
  "genres_filter": ["Sci-Fi"]
}
```

**Response:**
```json
{
  "recommendations": [
    "Star Wars (1977)",
    "Independence Day (ID4) (1996)",
    "Return of the Jedi (1983)",
    "Men in Black (1997)",
    "Star Trek: First Contact (1996)"
  ]
}
```

> `genres_filter` is optional — omit it to get recommendations across all genres.

---

## 🧠 Model Details

| Parameter | Value |
|---|---|
| Algorithm | LightFM (WARP loss) |
| Dataset | MovieLens 100K |
| Components | 32 |
| Learning rate | 0.05 |
| Epochs | 20 |
| User features | Genre affinity vector (19 genres) |
| Item features (training) | LightFM identity matrix (1682 x 1682) |
| Item features (filtering) | Genre matrix parsed from `u.item` (1682 x 19) |

**Two separate item feature matrices are used:**
- `item_features.pkl` — the original LightFM matrix used during training and inference, preserving high Precision@5 and AUC scores
- `item_features_genres.pkl` — a genre matrix built from `u.item`, used exclusively for genre filtering

**User features** are built by aggregating the genre vectors of selected movies and normalizing the result, enabling cold-start recommendations without requiring a user history.

---

## 🎭 Genre Filter

The app supports filtering recommendations by one or more of the 19 MovieLens genres:

`unknown`, `Action`, `Adventure`, `Animation`, `Children's`, `Comedy`, `Crime`, `Documentary`, `Drama`, `Fantasy`, `Film-Noir`, `Horror`, `Musical`, `Mystery`, `Romance`, `Sci-Fi`, `Thriller`, `War`, `Western`

The filter works by masking out items that don't match any selected genre before ranking — so only genre-matching films appear in the top-K results.

---

## 📊 Evaluation

| Metric | Description |
|---|---|
| `Precision@5` | Fraction of top-5 recommendations that are relevant |
| `AUC` | Area under the ROC curve across all users |

Metrics are computed on the test split with both `user_features` and `item_features` passed explicitly.

---

## 🐛 Known Issues & Fixes

- **Kernel crash on Windows** — Set threading env variables before any imports:
  ```python
  import os
  os.environ["OPENBLAS_NUM_THREADS"] = "1"
  os.environ["OMP_NUM_THREADS"] = "1"
  os.environ["MKL_NUM_THREADS"] = "1"
  ```

- **LightFM 1.16 requires Python ≤ 3.9** — Do not use Python 3.10+ in your conda environment.

- **NumPy 2.x incompatibility** — Use `numpy=1.23.5` to avoid deprecated API issues.

- **Genre filter index mismatch** — `genre_labels.pkl` must contain exactly 19 genres (no duplicates). Regenerate by rerunning `train.py` if the filter returns incorrect results.

---

## 📦 Dependencies

| Package | Version |
|---|---|
| Python | 3.9 |
| lightfm | 1.16 |
| numpy | 1.23.5 |
| scipy | 1.9.3 |
| joblib | latest |
| fastapi | latest |
| uvicorn | latest |
| streamlit | latest |
| requests | latest |
