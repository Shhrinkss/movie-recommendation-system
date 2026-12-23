"""A simple hybrid: blend collaborative + content-based scores.

For a user, the content score comes from a "taste profile": the
average TF-IDF vector of movies they rated 4 stars or more. A movie
scores well on content if it looks like the movies they already love.
The collaborative score is the predicted rating, rescaled to 0-1.
Final score = 0.6 * collaborative + 0.4 * content (weights are a
guess I picked — tuning them properly would need real data).
"""

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

from src.collaborative import CollaborativeRecommender
from src.content_based import ContentBasedRecommender

COLLAB_WEIGHT = 0.6
CONTENT_WEIGHT = 0.4
LIKED_THRESHOLD = 4.0


class HybridRecommender:
    """Recommend for a user using both signals at once."""

    def __init__(self, movies: pd.DataFrame, ratings: pd.DataFrame):
        self.movies = movies.reset_index(drop=True)
        self.ratings = ratings.reset_index(drop=True)
        self.content = ContentBasedRecommender(self.movies)
        self.collaborative = CollaborativeRecommender(self.movies, self.ratings)
        self._id_to_row = {
            int(m): i for i, m in enumerate(self.movies["movie_id"])
        }

    def _content_scores(self, user_id: str) -> dict[int, float]:
        """Cosine similarity of each movie to the user's taste profile."""
        user_ratings = self.ratings[self.ratings["user_id"] == user_id]
        liked = user_ratings[user_ratings["rating"] >= LIKED_THRESHOLD]
        if liked.empty:  # nothing loved yet: use their best-rated movies
            liked = user_ratings.nlargest(3, "rating")
        rows = [self._id_to_row[int(m)] for m in liked["movie_id"]]
        profile = np.asarray(self.content.tfidf_matrix[rows].mean(axis=0))
        sims = cosine_similarity(profile, self.content.tfidf_matrix)[0]
        return {
            int(movie_id): float(sims[i])
            for i, movie_id in enumerate(self.movies["movie_id"])
        }

    def recommend_for_user(self, user_id: str, n: int = 5) -> list[dict]:
        """Top-``n`` unseen movies by blended score for ``user_id``."""
        if n < 1:
            raise ValueError("n must be at least 1.")
        user_id = self.collaborative._check_user(user_id)
        already_rated = self.collaborative.rated_movie_ids(user_id)
        content_scores = self._content_scores(user_id)

        scored = []
        for _, movie in self.movies.iterrows():
            movie_id = int(movie["movie_id"])
            if movie_id in already_rated:
                continue
            predicted = self.collaborative.predict_rating(user_id, movie_id)
            collab_score = (predicted - 1.0) / 4.0  # rescale 1-5 -> 0-1
            content_score = content_scores[movie_id]
            blended = COLLAB_WEIGHT * collab_score + CONTENT_WEIGHT * content_score
            scored.append(
                {
                    "movie_id": movie_id,
                    "title": str(movie["title"]),
                    "year": int(movie["year"]),
                    "genres": str(movie["genres"]),
                    "score": round(float(blended), 4),
                    "predicted_rating": round(float(predicted), 3),
                    "content_score": round(float(content_score), 4),
                }
            )
        scored.sort(key=lambda r: (-r["score"], r["title"]))
        return scored[:n]
