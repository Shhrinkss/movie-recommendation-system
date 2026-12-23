"""Loading and validating the sample movie / ratings data.

The CSVs in ``data/`` are a small sample made for learning: the movie
list is hand-written (title, year, genres, a few overview keywords)
and the ratings are synthetic — invented users with invented tastes.
They are not real ratings from any real audience.
"""

from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MOVIES_PATH = PROJECT_ROOT / "data" / "movies.csv"
DEFAULT_RATINGS_PATH = PROJECT_ROOT / "data" / "ratings.csv"

MOVIE_COLUMNS = ["movie_id", "title", "year", "genres", "overview"]
RATING_COLUMNS = ["user_id", "movie_id", "rating"]


def load_movies(path: str | Path = DEFAULT_MOVIES_PATH) -> pd.DataFrame:
    """Load movies.csv and check it has the columns we expect."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Movies file not found: {path}")
    movies = pd.read_csv(path)
    missing = [c for c in MOVIE_COLUMNS if c not in movies.columns]
    if missing:
        raise ValueError(f"Movies file is missing columns: {missing}")
    movies = movies[MOVIE_COLUMNS].copy()
    movies["movie_id"] = movies["movie_id"].astype(int)
    movies["year"] = movies["year"].astype(int)
    for col in ("title", "genres", "overview"):
        movies[col] = movies[col].fillna("").astype(str).str.strip()
    if movies["movie_id"].duplicated().any():
        raise ValueError("Movies file has duplicate movie_id values.")
    if movies["title"].eq("").any():
        raise ValueError("Movies file has a movie with an empty title.")
    return movies.reset_index(drop=True)


def load_ratings(
    path: str | Path = DEFAULT_RATINGS_PATH,
    movies: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Load ratings.csv (synthetic users, 1-5 star scale).

    If ``movies`` is given, ratings pointing at unknown movie_ids are
    rejected so typos in the data don't silently break recommendations.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Ratings file not found: {path}")
    ratings = pd.read_csv(path, dtype={"user_id": str})
    missing = [c for c in RATING_COLUMNS if c not in ratings.columns]
    if missing:
        raise ValueError(f"Ratings file is missing columns: {missing}")
    ratings = ratings[RATING_COLUMNS].copy()
    ratings["movie_id"] = ratings["movie_id"].astype(int)
    ratings["rating"] = ratings["rating"].astype(float)
    if not ratings["rating"].between(1.0, 5.0).all():
        raise ValueError("Ratings must be between 1 and 5.")
    if ratings.duplicated(subset=["user_id", "movie_id"]).any():
        raise ValueError("Ratings file has duplicate user/movie pairs.")
    if movies is not None:
        unknown = sorted(set(ratings["movie_id"]) - set(movies["movie_id"]))
        if unknown:
            raise ValueError(f"Ratings refer to unknown movie_ids: {unknown}")
    return ratings.reset_index(drop=True)


def load_dataset(
    movies_path: str | Path = DEFAULT_MOVIES_PATH,
    ratings_path: str | Path = DEFAULT_RATINGS_PATH,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load both CSVs together, with cross-checks between them."""
    movies = load_movies(movies_path)
    ratings = load_ratings(ratings_path, movies=movies)
    return movies, ratings
