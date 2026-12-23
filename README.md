# Movie Recommendation System

A small recommender-systems project I built while learning Python, data
analytics and machine learning in my second year of BCA. It recommends
movies in three ways — by similarity to a movie you liked
(content-based), by what similar users liked (collaborative filtering),
and a simple blend of both (hybrid) — and it evaluates itself honestly
on held-out ratings instead of just claiming it works.

**Important:** the data here is a small sample made for learning. The
48 movies in `data/movies.csv` are hand-written by me (title, year,
genres, a few overview keywords), and the 480 ratings in
`data/ratings.csv` are **synthetic** — I invented 24 users
(`user_01` … `user_24`), gave each of them genre tastes (one loves
sci-fi, one loves horror, one loves animation…), and generated their
1–5 star ratings from those tastes with some randomness (seed 42).
These are not real ratings from any real audience, so the results
below only describe my little dataset.

## Features

- **Content-based filtering** — "more movies like Inception", using
  TF-IDF over genres + overview keywords and cosine similarity.
- **User-based collaborative filtering** — a user–item ratings matrix,
  cosine similarity between users, and mean-adjusted weighted-average
  rating predictions. Already-rated movies are never recommended back.
- **Hybrid mode** — blends the collaborative predicted rating with a
  content "taste profile" built from the movies a user rated 4+ stars.
- **Evaluation** — 80/20 hold-out split (seeded, so it's repeatable)
  reporting RMSE/MAE against a dumb always-guess-the-average baseline,
  plus precision@k and recall@k for the top-k recommendations.
- **Friendly CLI** — unknown titles get "did you mean…?" suggestions,
  unknown users get told what valid user IDs look like.
- **Tests** — 27 pytest tests covering data loading, both recommenders,
  the hybrid, evaluation and the CLI.

## Tech stack

- Python 3.10+
- pandas and NumPy for the data and the user–item matrix
- scikit-learn for TF-IDF, cosine similarity and the train/test split
- pytest for tests

## Setup

```bash
git clone https://github.com/Shhrinkss/movie-recommendation-system.git
cd movie-recommendation-system
python -m venv .venv
source .venv/bin/activate        # on Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Usage

Recommend by movie title (content-based):

```bash
python -m src.cli recommend --title "Inception" --n 5
```

```text
Because you liked 'Inception', you might also like:
1. The Matrix (1999) [Sci-Fi, Action] — similarity: 0.431
2. Gravity (2013) [Sci-Fi, Thriller, Drama] — similarity: 0.3778
3. Ex Machina (2014) [Sci-Fi, Drama, Thriller] — similarity: 0.3713
4. Deadpool (2016) [Action, Comedy, Sci-Fi] — similarity: 0.3395
5. Mad Max: Fury Road (2015) [Action, Adventure, Sci-Fi] — similarity: 0.3336
```

Recommend for a user (collaborative filtering):

```bash
python -m src.cli recommend-user --user user_01 --n 5
```

```text
Top picks for user_01 (collaborative filtering):
1. Mission: Impossible - Fallout (2018) [Action, Adventure, Thriller] — predicted rating: 4.667
2. Shutter Island (2010) [Mystery, Thriller, Drama] — predicted rating: 4.488
3. The Conjuring (2013) [Horror, Mystery, Thriller] — predicted rating: 4.421
4. Amelie (2001) [Romance, Comedy, Drama] — predicted rating: 4.395
5. Top Gun: Maverick (2022) [Action, Drama] — predicted rating: 4.34
```

Hybrid blend for a user:

```bash
python -m src.cli hybrid --user user_01 --n 5
```

Evaluate on held-out ratings:

```bash
python -m src.cli evaluate --k 5
```

See the whole sample catalogue with `python -m src.cli list-movies`,
and run the tests with `python -m pytest`.

## Project structure

```text
movie-recommendation-system/
├── README.md
├── LICENSE
├── requirements.txt
├── data/
│   ├── movies.csv        # 48 hand-written sample movies
│   └── ratings.csv       # 480 synthetic ratings, 24 invented users
├── src/
│   ├── __init__.py
│   ├── data.py           # loading + validation of the CSVs
│   ├── content_based.py  # TF-IDF + cosine similarity
│   ├── collaborative.py  # user-item matrix + user similarity
│   ├── hybrid.py         # 0.6 collaborative + 0.4 content blend
│   ├── evaluate.py       # hold-out RMSE/MAE, precision@k, recall@k
│   └── cli.py            # recommend / recommend-user / hybrid / evaluate
└── tests/
    ├── conftest.py
    ├── test_data.py
    ├── test_content_based.py
    ├── test_collaborative.py
    ├── test_hybrid_and_evaluate.py
    └── test_cli.py
```

## How it works

**Content-based.** Each movie becomes one text document: its genres
(repeated three times so genre counts for more) plus its overview
keywords. `TfidfVectorizer` turns those documents into vectors where
rare, distinctive words weigh more than common ones, and cosine
similarity measures how close two movies' vectors point. The closest
movies to the one you named are the recommendations. This needs no
user data, so a brand-new movie can be recommended immediately — but
it can only ever suggest more of the same kind of thing.

**Collaborative.** Ratings form a user–item matrix (24 users × 48
movies, mostly empty — that emptiness is called *sparsity*). Cosine
similarity between two users' rating rows says how alike their taste
is. To predict a rating, I take a similarity-weighted average of how
similar users rated that movie, adjusted for each user's own average
(some people rate everything high). Movies the user already rated are
excluded from their recommendations. This can surprise you with
something outside your usual genres, but it knows nothing about a
brand-new user or a movie nobody has rated yet.

**Hybrid.** The collaborative predicted rating is rescaled to 0–1 and
blended with a content score: how similar the movie is to the average
TF-IDF vector of movies that user rated 4+ stars. Final score =
0.6 × collaborative + 0.4 × content. Those weights are a reasonable
guess, not something I tuned on real data.

## Evaluation

`python -m src.cli evaluate --k 5` hides 20% of the ratings, trains on
the other 80%, and checks predictions on the hidden part (seed 42):

```text
Evaluation on held-out synthetic ratings (seed=42, train=384, test=96)
  RMSE (collaborative): 0.6280
  MAE  (collaborative): 0.4891
  RMSE (always guess the average): 0.7725
  Precision@5: 0.1059
  Recall@5:    0.2520 (17 users had a 4+ star movie in the held-out set)
```

What I take from this: the collaborative model does beat guessing the
average (RMSE 0.63 vs 0.77), which makes sense because I generated the
ratings from genre tastes, so there is real structure for it to find.
Precision@5 is low (about 0.11) — with only 48 movies and a handful of
held-out favourites per user, guessing the exact top 5 is hard, and
the model often picks movies the user probably would like but that
weren't in the hidden set. That's a useful lesson: ranking metrics on
tiny data are noisy, and "not in the test set" doesn't always mean
"bad recommendation". These numbers describe my synthetic data only.

## Interview talking points

Things I can explain from building this:

- **Cold start:** a new user has no ratings, so collaborative
  filtering has nothing to compare — content-based (or just asking
  what they like) has to carry the first recommendations. Same problem
  for a new movie nobody has rated.
- **Content vs collaborative:** content-based is explainable ("because
  you liked Inception") and works for new items, but stays in a bubble
  of similar genres. Collaborative can cross genres and find taste
  patterns I didn't hand-code, but needs lots of ratings and can't
  explain itself as easily.
- **Sparsity:** most cells of the user–item matrix are empty (in real
  systems, >99%). I fill blanks with 0 for cosine similarity, which is
  simple but treats "not rated" a bit like "rated zero" — a real
  system would use matrix factorisation (like SVD) or embeddings to
  learn from the pattern of what's present.
- **Metrics:** RMSE/MAE measure rating prediction error (RMSE punishes
  big misses more). Precision@k asks "of my top-k picks, how many were
  actually good?"; recall@k asks "of all the good ones, how many did
  I find?". A model can have decent RMSE and still rank poorly, so
  it's worth measuring both — and always compare against a dumb
  baseline, otherwise the numbers mean nothing.
- **What I'd do next:** try item-based collaborative filtering and
  truncated SVD, tune the hybrid weights with a validation split, and
  repeat this on a real public dataset (like MovieLens) to see how
  different the numbers look with real, messy ratings.

## Author

**Rinku Kumawat** — second-year BCA student at Avantika University,
Ujjain. I'm learning Python, data analytics and machine learning, and
I build small projects like this to practise. GitHub:
[@Shhrinkss](https://github.com/Shhrinkss)

## License

MIT — see [LICENSE](LICENSE).
