"""Content-based recommendations: "more movies like this one".

Each movie becomes a TF-IDF vector built from its genres (repeated, so
genre counts for more) plus its overview keywords. Movies whose
vectors point in a similar direction (cosine similarity close to 1)
are recommended. This needs no user data at all, so it works for a
brand-new movie too — as long as we know its genres/overview.
"""

import difflib

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class UnknownTitleError(ValueError):
    """Raised when a title is not in the catalogue (with suggestions)."""

    def __init__(self, title: str, suggestions: list[str]):
        self.title = title
        self.suggestions = suggestions
        message = f"Sorry, I don't know a movie called '{title}'."
        if suggestions:
            message += " Did you mean: " + ", ".join(suggestions) + "?"
        else:
            message += " Try the list-movies command to see what's available."
        super().__init__(message)


def movie_text(row: pd.Series) -> str:
    """Text fed to TF-IDF: genres (weighted by repeating) + overview."""
    genres = row["genres"].replace("|", " ").replace("-", "")
    return f"{genres} {genres} {genres} {row['overview']}"


class ContentBasedRecommender:
    """Recommend movies similar to a given title."""

    def __init__(self, movies: pd.DataFrame):
        if movies.empty:
            raise ValueError("Cannot build a recommender from zero movies.")
        self.movies = movies.reset_index(drop=True)
        self._vectorizer = TfidfVectorizer(stop_words="english")
        self.tfidf_matrix = self._vectorizer.fit_transform(
            self.movies.apply(movie_text, axis=1)
        )
        self._similarity = cosine_similarity(self.tfidf_matrix)
        self._title_to_index = {
            title.strip().lower(): i
            for i, title in enumerate(self.movies["title"])
        }
        self._id_to_index = {
            int(movie_id): i for i, movie_id in enumerate(self.movies["movie_id"])
        }

    def find_title(self, title: str) -> str:
        """Return the catalogue's exact title for user input (any case)."""
        key = title.strip().lower()
        if key in self._title_to_index:
            return str(self.movies.loc[self._title_to_index[key], "title"])
        suggestions = difflib.get_close_matches(
            title, list(self.movies["title"]), n=3, cutoff=0.5
        )
        raise UnknownTitleError(title, suggestions)

    def similarity_scores(self, title: str) -> pd.Series:
        """Cosine similarity of every movie to ``title``, indexed by movie_id."""
        exact = self.find_title(title)
        idx = self._title_to_index[exact.lower()]
        return pd.Series(
            self._similarity[idx], index=self.movies["movie_id"].astype(int)
        )

    def recommend(self, title: str, n: int = 5) -> list[dict]:
        """Top-``n`` movies most similar to ``title`` (excluding itself)."""
        if n < 1:
            raise ValueError("n must be at least 1.")
        exact = self.find_title(title)
        idx = self._title_to_index[exact.lower()]
        scores = self._similarity[idx]
        ranked = sorted(
            (i for i in range(len(self.movies)) if i != idx),
            key=lambda i: (-scores[i], str(self.movies.loc[i, "title"])),
        )
        results = []
        for i in ranked[:n]:
            row = self.movies.loc[i]
            results.append(
                {
                    "movie_id": int(row["movie_id"]),
                    "title": str(row["title"]),
                    "year": int(row["year"]),
                    "genres": str(row["genres"]),
                    "score": round(float(scores[i]), 4),
                }
            )
        return results
