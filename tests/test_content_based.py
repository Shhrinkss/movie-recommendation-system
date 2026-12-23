import pytest

from src.content_based import ContentBasedRecommender, UnknownTitleError


@pytest.fixture(scope="module")
def model(movies):
    return ContentBasedRecommender(movies)


def test_recommend_returns_n_and_excludes_itself(model):
    results = model.recommend("Inception", n=5)
    assert len(results) == 5
    assert "Inception" not in [r["title"] for r in results]


def test_recommendations_are_sorted_by_score(model):
    scores = [r["score"] for r in model.recommend("Inception", n=8)]
    assert scores == sorted(scores, reverse=True)
    assert all(0.0 <= s <= 1.0 for s in scores)


def test_similar_movie_shares_a_genre(model, movies):
    top = model.recommend("Inception", n=1)[0]
    inception_genres = set(
        movies.loc[movies["title"] == "Inception", "genres"].iloc[0].split("|")
    )
    assert inception_genres & set(top["genres"].split("|"))


def test_title_lookup_is_case_insensitive(model):
    assert model.find_title("  inception ") == "Inception"
    assert model.recommend("INCEPTION", n=3)[0]["title"] == model.recommend(
        "Inception", n=3
    )[0]["title"]


def test_unknown_title_gives_suggestions(model):
    with pytest.raises(UnknownTitleError) as excinfo:
        model.recommend("Incepton")
    assert "Inception" in str(excinfo.value)


def test_recommend_rejects_bad_n(model):
    with pytest.raises(ValueError):
        model.recommend("Inception", n=0)
