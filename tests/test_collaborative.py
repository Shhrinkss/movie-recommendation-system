import pytest

from src.collaborative import CollaborativeRecommender, UnknownUserError


@pytest.fixture(scope="module")
def model(movies, ratings):
    return CollaborativeRecommender(movies, ratings)


def test_recommend_for_user_excludes_already_rated(model, ratings):
    results = model.recommend_for_user("user_01", n=5)
    assert len(results) == 5
    rated = set(ratings.loc[ratings["user_id"] == "user_01", "movie_id"])
    assert not ({r["movie_id"] for r in results} & rated)


def test_predicted_ratings_stay_in_range(model):
    for movie_id in range(1, 49):
        assert 1.0 <= model.predict_rating("user_01", movie_id) <= 5.0


def test_predict_returns_actual_rating_when_known(model, ratings):
    row = ratings.iloc[0]
    assert model.predict_rating(row["user_id"], int(row["movie_id"])) == row["rating"]


def test_recommendations_sorted_by_predicted_rating(model):
    scores = [
        r["predicted_rating"] for r in model.recommend_for_user("user_03", n=8)
    ]
    assert scores == sorted(scores, reverse=True)


def test_unknown_user_is_friendly_error(model):
    with pytest.raises(UnknownUserError, match="don't know user"):
        model.recommend_for_user("nobody")


def test_similar_users_excludes_self(model):
    similar = model.similar_users("user_01", n=5)
    assert len(similar) == 5
    assert "user_01" not in [s["user_id"] for s in similar]
