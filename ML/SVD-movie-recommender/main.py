"""
P0 case study - SVD (matrix factorization) recommender: "which movies should we suggest to each user?"
Libraries: SciPy (sparse matrices + svds) and pandas. No deep-learning framework needed.
Data: MovieTweetings 100K snapshot (open dataset: movie ratings from public tweets, scale 1-10),
      downloaded once from GitHub and cached.

Business problem: a streaming or e-commerce site has millions of users and items but each user has
rated only a handful (here about 0.5% of the table is filled). Recommend items each user will like.
SVD compresses the sparse ratings table into a few "taste" factors per user and per item; the
factors then fill in the gaps.

Setup:  pip install -r requirements.txt
Run:    python main.py        (needs internet the first time to download about 3 MB)
"""

import os
import urllib.request

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import svds
from sklearn.model_selection import train_test_split

BASE = "https://raw.githubusercontent.com/sidooms/MovieTweetings/master/snapshots/100K/"
SEED = 42
LIKED = 8          # a rating of 8+ out of 10 counts as "liked"
TOP_N = 10
MIN_RATINGS = 20   # only recommend movies with at least this many training ratings (too little evidence otherwise)

# ----------------------------------------------------------------------------- data
for name in ("ratings.dat", "movies.dat"):
    if not os.path.exists(name):
        urllib.request.urlretrieve(BASE + name, name)
ratings = pd.read_csv("ratings.dat", sep="::", engine="python", names=["user", "item", "rating", "ts"])
movies = pd.read_csv("movies.dat", sep="::", engine="python", names=["item", "title", "genres"], encoding="utf-8")
movies["item"] = movies["item"].astype(int)
titles = movies.set_index("item")["title"]

# keep users and movies with at least 5 ratings (a common first step), then index them 0..n-1
users_ok = ratings.user.value_counts()[lambda c: c >= 5].index
items_ok = ratings.item.value_counts()[lambda c: c >= 5].index
ratings = ratings[ratings.user.isin(users_ok) & ratings.item.isin(items_ok)]
user_ids, item_ids = ratings.user.astype("category"), ratings.item.astype("category")
ratings = ratings.assign(u=user_ids.cat.codes, i=item_ids.cat.codes)
item_titles = [titles.get(i, str(i)) for i in item_ids.cat.categories]
n_users, n_items = int(ratings.u.max()) + 1, int(ratings.i.max()) + 1     # plain ints (small int types overflow)
print(f"{n_users} users, {n_items} movies, {len(ratings)} ratings "
      f"({100 * len(ratings) / (n_users * n_items):.2f}% of the table is filled)")

train, test = train_test_split(ratings, test_size=0.2, random_state=SEED)
print(f"train {len(train)} ratings / test {len(test)} ratings\n")
tu, ti, tr = train.u.values, train.i.values, train.rating.values.astype(float)


def rmse(pred, truth):
    return float(np.sqrt(np.mean((np.clip(pred, 1, 10) - truth) ** 2)))


# ------------------------------------------------------------- baseline: averages and biases
mu = tr.mean()
LAMBDA = 10        # shrink biases of users/items with few ratings toward zero
item_bias = np.bincount(ti, tr - mu, n_items) / (np.bincount(ti, minlength=n_items) + LAMBDA)
user_bias = np.bincount(tu, tr - mu - item_bias[ti], n_users) / (np.bincount(tu, minlength=n_users) + LAMBDA)
baseline = lambda u, i: mu + user_bias[u] + item_bias[i]      # works on arrays of user/item indices

print("=== 1) Predicting ratings (RMSE on held-out ratings, lower is better) ===")
print(f"global average only                : {rmse(np.full(len(test), mu), test.rating.values):.3f}")
print(f"+ user and item biases (baseline)  : {rmse(baseline(test.u.values, test.i.values), test.rating.values):.3f}")

# ------------------------------------------------------------- SVD on what the baseline got wrong
# Residual = rating - baseline. Missing entries are 0 here, i.e. "no deviation from the baseline".
residual = csr_matrix((tr - baseline(tu, ti), (tu, ti)), shape=(n_users, n_items))
models = {}
for k in (2, 5, 10, 20, 50):
    U, s, Vt = svds(residual, k=k, random_state=SEED)
    models[k] = (U * s, Vt)                                    # user factors (scaled), item factors
    low_rank = np.einsum("nk,kn->n", models[k][0][test.u.values], models[k][1][:, test.i.values])
    print(f"+ SVD on residuals, k = {k:<2}         : "
          f"{rmse(baseline(test.u.values, test.i.values) + low_rank, test.rating.values):.3f}")
print("k = number of latent 'taste' factors. Watch whether more factors keep helping.\n")

# ------------------------------------------------------------- ranking: what a user actually sees
print(f"=== 2) Top-{TOP_N} recommendations: do users get movies they later rated {LIKED}+? ===")
K = 20                                                        # factors for the rating-prediction model above
UK, VK = models[K]
popularity = np.bincount(ti, minlength=n_items).astype(float)
eligible = popularity >= MIN_RATINGS                          # same rule for every method


def interactions(df):
    """0/1 table of who rated what (the star value is ignored: 'implicit feedback')."""
    return csr_matrix((np.ones(len(df)), (df.u.values, df.i.values)), shape=(n_users, n_items))


def liked_by_user(df):
    return df[(df.rating >= LIKED) & eligible[df.i.values]].groupby("u").i.apply(set)


def hit_rate(scores, seen_mask, liked, users):
    """Share of users with at least one liked held-out movie in their top-N, and precision@N."""
    scores = np.where(seen_mask | ~eligible[None, :], -np.inf, scores)     # skip already-rated and thinly rated movies
    top = np.argpartition(-scores[users], TOP_N, axis=1)[:, :TOP_N]
    hits = np.array([len(set(row) & liked[u]) for row, u in zip(top, users)])
    return (hits > 0).mean(), hits.mean() / TOP_N


# 2a) choose the number of factors for the "who-rated-what" SVD on a VALIDATION split of the training data
fit_df, val_df = train_test_split(train, test_size=0.1, random_state=SEED)
val_liked = liked_by_user(val_df)
seen_fit = interactions(fit_df).toarray().astype(bool)
print("Choosing k for the who-rated-what SVD on a validation split (test set untouched):")
val_scores = {}
for k in (2, 5, 10, 20, 50, 100):
    Uf, sf, Vtf = svds(interactions(fit_df), k=k, random_state=SEED)
    val_scores[k] = hit_rate((Uf * sf) @ Vtf, seen_fit, val_liked, val_liked.index.values)[0]
    print(f"  k = {k:<3} validation hit rate@{TOP_N}: {val_scores[k]:.3f}")
best_k = max(val_scores, key=val_scores.get)
print(f"  -> chosen k = {best_k}. More factors fit noise when users have only ~{len(train) // n_users} ratings each.\n")

# 2b) final comparison on the untouched test set
seen = interactions(train).toarray().astype(bool)
liked_sets = liked_by_user(test)
eval_users = liked_sets.index.values
base_scores = mu + user_bias[:, None] + item_bias[None, :]
Ub, sb, Vtb = svds(interactions(train), k=best_k, random_state=SEED)
score_tables = {
    "most popular (same for everyone)": np.tile(popularity, (n_users, 1)),
    "rating model: biases only": base_scores,
    f"rating model: biases + SVD (k={K})": base_scores + UK @ VK,
    f"SVD on who-rated-what (k={best_k})": (Ub * sb) @ Vtb,
}
print(f"{'method (test set)':<38}{'hit rate@10':>12}{'precision@10':>14}")
for name, scores in score_tables.items():
    hr, prec = hit_rate(scores, seen, liked_sets, eval_users)
    print(f"{name:<38}{hr:>12.3f}{prec:>14.4f}")
print(f"({eligible.sum()} movies are eligible; evaluated on {len(eval_users)} users who liked at least one held-out eligible movie)\n")

# ------------------------------------------------------------- latent factors are embeddings
print("=== 3) The item factors work like embeddings: similar movies are close together ===")
popular = popularity >= 50                                    # compare only well-rated movies (their vectors are less noisy)
V = VK.T / (np.linalg.norm(VK.T, axis=1, keepdims=True) + 1e-9)
for item in np.argsort(-popularity)[:3]:
    sims = np.where(popular, V @ V[item], -np.inf)
    nearest = np.argsort(-sims)[1:6]
    print(f"\nIf you liked: {item_titles[item]}\n  similar: " + "; ".join(item_titles[j] for j in nearest))
