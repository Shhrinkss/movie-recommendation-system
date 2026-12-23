import pytest

from src.data import load_movies, load_ratings


def test_sample_dataset_shape(movies, ratings):
    assert 40 <= len(movies) <= 60
    assert ratings["user_id"].nunique() >= 20
    assert ratings["rating"].between(1, 5).all()
    # every rating points at a real catalogue movie
    assert set(ratings["movie_id"]) <= set(movies["movie_id"])


def test_load_movies_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_movies(tmp_path / "nope.csv")


def test_load_ratings_rejects_bad_rating(tmp_path, movies):
    bad = tmp_path / "ratings.csv"
    bad.write_text("user_id,movie_id,rating\nuser_01,1,9\n", encoding="utf-8")
    with pytest.raises(ValueError, match="between 1 and 5"):
        load_ratings(bad, movies=movies)


def test_load_ratings_rejects_unknown_movie(tmp_path, movies):
    bad = tmp_path / "ratings.csv"
    bad.write_text("user_id,movie_id,rating\nuser_01,9999,4\n", encoding="utf-8")
    with pytest.raises(ValueError, match="unknown movie_ids"):
        load_ratings(bad, movies=movies)
