"""User-based collaborative filtering: "people like you also liked...".

We build a user-item matrix (rows = synthetic users, columns = movies,
cells = ratings, mostly empty). Two users are similar if their rating
rows point the same way (cosine similarity). To predict how a user
would rate a movie they haven't seen, we take a similarity-weighted
average of similar users' ratings, adjusted for each user's own
average (some people rate everything high, some rate everything low).

This only works if the user has rated some movies before — a brand-new
user is the classic "cold start" problem (see the README).
"""

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity


class UnknownUserError(ValueError):
    """Raised when a user_id has no ratings in the dataset."""

    def __init__(self, user_id: str, known_users: list[str]):
        self.user_id = user_id
        self.known_users = known_users
        preview = ", ".join(known_users[:5])
        super().__init__(
            f"Sorry, I don't know user '{user_id}'. "
            f"Known users look like: {preview} ... "
            f"({len(known_users)} users in the sample data)."
        )


class CollaborativeRecommender:
    """Predict ratings and recommend unseen movies for known users."""

    def __init__(self, movies: pd.DataFrame, ratings: pd.DataFrame):
        if ratings.empty:
            raise ValueError("Cannot build a recommender from zero ratings.")
        self.movies = movies.reset_index(drop=True)
        self.ratings = ratings.reset_index(drop=True)
        self.global_mean = float(self.ratings["rating"].mean())

        # User-item matrix; NaN = "this user hasn't rated this movie".
        self.user_item = self.ratings.pivot(
            index="user_id", columns="movie_id", values="rating"
        ).reindex(columns=self.movies["movie_id"].astype(int))
        self.user_means = self.user_item.mean(axis=1)
        self.item_means = self.user_item.mean(axis=0)

        # Cosine similarity needs numbers, so blanks become 0 here.
        # (A real system would handle sparsity more carefully — see README.)
        filled = self.user_item.fillna(0.0).to_numpy(dtype=float)
        self._similarity = cosine_similarity(filled)
        self._user_to_row = {u: i for i, u in enumerate(self.user_item.index)}
        self._movie_ids = [int(m) for m in self.user_item.columns]

    # -- helpers ---------------------------------------------------------
    def _check_user(self, user_id: str) -> str:
        user_id = str(user_id).strip()
        if user_id not in self._user_to_row:
            raise UnknownUserError(user_id, sorted(self._user_to_row))
        return user_id

    def rated_movie_ids(self, user_id: str) -> set[int]:
        user_id = self._check_user(user_id)
        row = self.user_item.loc[user_id]
        return {int(m) for m in row.index[row.notna()]}

    def similar_users(self, user_id: str, n: int = 5) -> list[dict]:
        """The ``n`` users whose taste is closest to ``user_id``."""
        user_id = self._check_user(user_id)
        row = self._user_to_row[user_id]
        sims = self._similarity[row]
        ranked = sorted(
            (i for i in range(len(sims)) if i != row),
            key=lambda i: -sims[i],
        )
        return [
            {
                "user_id": str(self.user_item.index[i]),
                "similarity": round(float(sims[i]), 4),
            }
            for i in ranked[:n]
        ]

    # -- prediction & recommendation ------------------------------------
    def predict_rating(self, user_id: str, movie_id: int) -> float:
        """Predict a 1-5 rating; falls back to averages when stuck."""
        user_id = self._check_user(user_id)
        movie_id = int(movie_id)
        if movie_id not in self._movie_ids:
            raise ValueError(f"Unknown movie_id: {movie_id}")

        own = self.user_item.loc[user_id, movie_id]
        if pd.notna(own):
            return float(own)

        row = self._user_to_row[user_id]
        sims = self._similarity[row].copy()
        sims[row] = 0.0  # never be your own neighbour
        neighbour_ratings = self.user_item[movie_id].to_numpy(dtype=float)
        rated = ~np.isnan(neighbour_ratings)
        weights = np.where(rated & (sims > 0), sims, 0.0)

        if weights.sum() == 0:
            # No similar user rated it: best guess is the movie's average,
            # or the overall average if nobody rated it at all.
            item_mean = self.item_means.get(movie_id, np.nan)
            guess = self.global_mean if pd.isna(item_mean) else float(item_mean)
            return float(np.clip(guess, 1.0, 5.0))

        deviations = np.where(
            rated, neighbour_ratings - self.user_means.to_numpy(dtype=float), 0.0
        )
        prediction = float(self.user_means[user_id]) + float(
            np.dot(weights, deviations) / np.abs(weights).sum()
        )
        return float(np.clip(prediction, 1.0, 5.0))

    def recommend_for_user(self, user_id: str, n: int = 5) -> list[dict]:
        """Top-``n`` unseen movies by predicted rating for ``user_id``."""
        if n < 1:
            raise ValueError("n must be at least 1.")
        user_id = self._check_user(user_id)
        already_rated = self.rated_movie_ids(user_id)
        scored = []
        for _, movie in self.movies.iterrows():
            movie_id = int(movie["movie_id"])
            if movie_id in already_rated:
                continue
            scored.append(
                {
                    "movie_id": movie_id,
                    "title": str(movie["title"]),
                    "year": int(movie["year"]),
                    "genres": str(movie["genres"]),
                    "predicted_rating": round(
                        self.predict_rating(user_id, movie_id), 3
                    ),
                }
            )
        scored.sort(key=lambda r: (-r["predicted_rating"], r["title"]))
        return scored[:n]
