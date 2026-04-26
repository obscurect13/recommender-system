import pytest
import numpy as np
import scipy.sparse as sp
from unittest.mock import patch, MagicMock
from fastapi.testclient import TestClient

# ================================
# FIXTURES
# ================================

MOCK_ITEM_LABELS = np.array([
    "Toy Story (1995)",
    "Star Wars (1977)",
    "Jerry Maguire (1996)",
    "Alien (1979)",
    "GoldenEye (1995)"
])

MOCK_GENRES = np.array([
    'unknown', 'Action', 'Adventure', 'Animation', "Children's",
    'Comedy', 'Crime', 'Documentary', 'Drama', 'Fantasy',
    'Film-Noir', 'Horror', 'Musical', 'Mystery', 'Romance',
    'Sci-Fi', 'Thriller', 'War', 'Western'
])

# Genre matrix (5 movies x 19 genres)
# Toy Story     → Animation, Children's, Comedy
# Star Wars     → Action, Adventure, Sci-Fi
# Jerry Maguire → Drama, Romance
# Alien         → Horror, Sci-Fi, Thriller
# GoldenEye     → Action, Adventure, Thriller
MOCK_GENRE_MATRIX = np.array([
    [0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],  # Toy Story
    [0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0],  # Star Wars
    [0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0],  # Jerry Maguire
    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1, 1, 0, 0],  # Alien
    [0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0],  # GoldenEye
], dtype=np.float32)

MOCK_ITEM_FEATURES = sp.csr_matrix(MOCK_GENRE_MATRIX)
MOCK_ITEM_FEATURES_GENRES = sp.csr_matrix(MOCK_GENRE_MATRIX)

SCIFI_IDX = list(MOCK_GENRES).index('Sci-Fi')  # 15


def make_mock_model(scores=None):
    """Create a mock LightFM model that returns fixed scores."""
    mock_model = MagicMock()
    if scores is None:
        scores = np.array([0.9, 0.8, 0.3, 0.7, 0.5], dtype=np.float32)
    mock_model.predict.return_value = scores.copy()
    return mock_model


def base_side_effect(scores=None):
    """Standard side_effect for recommend() without genre filter (4 joblib.load calls)."""
    return [
        make_mock_model(scores),
        MOCK_ITEM_LABELS,
        MOCK_ITEM_FEATURES,
        MOCK_GENRES,
    ]


def genre_side_effect(scores=None):
    return [
        make_mock_model(scores),    # 1. model
        MOCK_ITEM_LABELS,           # 2. item_labels
        MOCK_ITEM_FEATURES,         # 3. item_features
        MOCK_ITEM_FEATURES_GENRES,  # 4. item_features_genres (inside if genres_filter)
        list(MOCK_GENRES),                # 5. genre_labels (inside if genres_filter)
    ]

# ================================
# INFERENCE TESTS
# ================================

class TestRecommend:

    @patch("src.inference.joblib.load")
    def test_returns_top_k_results(self, mock_load):
        """Recommend returns exactly top_k results."""
        mock_load.side_effect = base_side_effect()
        from src.inference import recommend
        results = recommend(["Toy Story (1995)"], top_k=3)
        assert len(results) == 3

    @patch("src.inference.joblib.load")
    def test_excludes_selected_movies(self, mock_load):
        """Selected movies should not appear in recommendations."""
        # Give Toy Story (index 0) the highest score to ensure it would be recommended
        scores = np.array([0.99, 0.8, 0.3, 0.7, 0.5], dtype=np.float32)
        mock_load.side_effect = base_side_effect(scores)
        from src.inference import recommend
        results = recommend(["Toy Story (1995)"], top_k=4)
        assert "Toy Story (1995)" not in results

    @patch("src.inference.joblib.load")
    def test_returns_list_of_strings(self, mock_load):
        """Recommendations should be a list of movie title strings."""
        mock_load.side_effect = base_side_effect()
        from src.inference import recommend
        results = recommend(["Toy Story (1995)"], top_k=3)
        assert isinstance(results, list)
        assert all(isinstance(r, str) for r in results)

    @patch("src.inference.joblib.load")
    def test_unknown_movie_is_ignored(self, mock_load, capsys):
        """Unknown movie titles should trigger a warning and be ignored."""
        mock_load.side_effect = base_side_effect()
        from src.inference import recommend
        results = recommend(["Unknown Movie (2099)"], top_k=3)
        captured = capsys.readouterr()
        assert "[WARNING]" in captured.out
        assert len(results) == 3

    @patch("src.inference.joblib.load")
    def test_genre_filter_scifi(self, mock_load):
        """Genre filter should return only Sci-Fi movies (Star Wars, Alien)."""
        mock_load.side_effect = genre_side_effect()
        from src.inference import recommend
        results = recommend(["Toy Story (1995)"], top_k=2, genres_filter=["Sci-Fi"])
        scifi_titles = {"Star Wars (1977)", "Alien (1979)"}
        for r in results:
            assert r in scifi_titles, f"'{r}' is not a Sci-Fi movie"

    @patch("src.inference.joblib.load")
    def test_no_genre_filter_returns_all_genres(self, mock_load):
        """Without genre filter, results can be from any genre."""
        mock_load.side_effect = base_side_effect()
        from src.inference import recommend
        results = recommend(["Toy Story (1995)"], top_k=4)
        assert len(results) == 4


# ================================
# API TESTS
# ================================

@pytest.fixture
def client():
    from api.main import app
    return TestClient(app)


class TestHealthEndpoint:

    def test_health_returns_ok(self, client):
        """Health endpoint should return status ok."""
        response = client.get("/health")
        assert response.status_code == 200
        assert response.json() == {"status": "ok"}


class TestRecommendEndpoint:

    @patch("api.main.recommend")
    def test_recommend_returns_200(self, mock_recommend, client):
        """Recommend endpoint should return 200 with valid input."""
        mock_recommend.return_value = ["Star Wars (1977)", "Alien (1979)"]
        response = client.post("/recommend", json={
            "selected_movies": ["Toy Story (1995)"]
        })
        assert response.status_code == 200
        assert "recommendations" in response.json()

    @patch("api.main.recommend")
    def test_recommend_with_genre_filter(self, mock_recommend, client):
        """Recommend endpoint should pass genres_filter to recommend function."""
        mock_recommend.return_value = ["Star Wars (1977)"]
        response = client.post("/recommend", json={
            "selected_movies": ["Toy Story (1995)"],
            "genres_filter": ["Sci-Fi"]
        })
        assert response.status_code == 200
        mock_recommend.assert_called_once_with(
            selected_movies=["Toy Story (1995)"],
            genres_filter=["Sci-Fi"]
        )

    @patch("api.main.recommend")
    def test_recommend_without_genre_filter(self, mock_recommend, client):
        """genres_filter should default to None when not provided."""
        mock_recommend.return_value = ["Star Wars (1977)"]
        response = client.post("/recommend", json={
            "selected_movies": ["Toy Story (1995)"]
        })
        assert response.status_code == 200
        mock_recommend.assert_called_once_with(
            selected_movies=["Toy Story (1995)"],
            genres_filter=None
        )

    @patch("api.main.recommend")
    def test_recommend_returns_list(self, mock_recommend, client):
        """Recommendations should be a list."""
        mock_recommend.return_value = ["Star Wars (1977)", "Alien (1979)"]
        response = client.post("/recommend", json={
            "selected_movies": ["Toy Story (1995)"]
        })
        assert isinstance(response.json()["recommendations"], list)

    @patch("api.main.recommend")
    def test_recommend_handles_exception(self, mock_recommend, client):
        """Endpoint should return 500 when recommend raises an exception."""
        mock_recommend.side_effect = Exception("Model error")
        response = client.post("/recommend", json={
            "selected_movies": ["Toy Story (1995)"]
        })
        assert response.status_code == 500
        assert "Prediction error" in response.json()["detail"]

    def test_recommend_empty_movies_accepted(self, client):
        """Empty selected_movies list should be accepted by the schema."""
        with patch("api.main.recommend", return_value=[]):
            response = client.post("/recommend", json={
                "selected_movies": []
            })
            assert response.status_code == 200

    def test_recommend_missing_body_returns_422(self, client):
        """Missing request body should return 422 Unprocessable Entity."""
        response = client.post("/recommend", json={})
        assert response.status_code == 422
