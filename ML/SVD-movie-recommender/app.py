"""
SVD Movie Recommender — Streamlit app
Based on the supplied MovieTweetings 100K case study.
Run locally with: streamlit run app.py
"""

from __future__ import annotations

import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import svds
from sklearn.model_selection import train_test_split

BASE_URL = "https://raw.githubusercontent.com/sidooms/MovieTweetings/master/snapshots/100K/"
DATA_DIR = Path(__file__).parent / "data" / "movietweetings"
SEED = 42
LIKED_THRESHOLD = 8
TOP_N = 10

st.set_page_config(
    page_title="SVD Movie Recommender",
    page_icon="🎬",
    layout="wide",
)

st.title("🎬 SVD Movie Recommendation System")
st.caption("A practical recommender-system case study using collaborative filtering and matrix factorization.")

with st.expander("The business problem", expanded=True):
    st.write(
        "A streaming platform has thousands of movies and users, but each user has rated "
        "only a tiny fraction of the catalogue. The challenge is to predict what each user "
        "may enjoy and generate a personal Top-10 list."
    )
    st.markdown(
        "**What this app demonstrates:** sparse user–movie data, rating baselines, "
        "SVD latent factors, implicit-feedback recommendations, evaluation against popularity, "
        "and similar-movie discovery."
    )


@st.cache_data(show_spinner=False)
def load_data():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    ratings_path = DATA_DIR / "ratings.dat"
    movies_path = DATA_DIR / "movies.dat"

    for filename, destination in (
        ("ratings.dat", ratings_path),
        ("movies.dat", movies_path),
    ):
        if not destination.exists():
            urllib.request.urlretrieve(BASE_URL + filename, destination)

    ratings = pd.read_csv(
        ratings_path, sep="::", engine="python",
        names=["user", "item", "rating", "ts"],
    )
    movies = pd.read_csv(
        movies_path, sep="::", engine="python",
        names=["item", "title", "genres"], encoding="utf-8",
    )
    movies["item"] = movies["item"].astype(int)

    users_ok = ratings.user.value_counts()
    items_ok = ratings.item.value_counts()
    ratings = ratings[
        ratings.user.isin(users_ok[users_ok >= 5].index)
        & ratings.item.isin(items_ok[items_ok >= 5].index)
    ].copy()

    user_categories = ratings.user.astype("category")
    item_categories = ratings.item.astype("category")
    ratings["u"] = user_categories.cat.codes
    ratings["i"] = item_categories.cat.codes

    user_ids = list(user_categories.cat.categories)
    item_ids = list(item_categories.cat.categories)
    titles = movies.set_index("item")["title"]
    item_titles = [titles.get(item_id, str(item_id)) for item_id in item_ids]
    item_genres = [
        movies.loc[movies.item == item_id, "genres"].iloc[0]
        if (movies.item == item_id).any() else "Unknown"
        for item_id in item_ids
    ]

    return ratings, np.asarray(user_ids), np.asarray(item_ids), item_titles, item_genres


@st.cache_data(show_spinner=False)
def build_model(min_ratings: int, factors: int):
    ratings, user_ids, item_ids, item_titles, item_genres = load_data()
    train, test = train_test_split(ratings, test_size=0.2, random_state=SEED)

    n_users = len(user_ids)
    n_items = len(item_ids)
    tu, ti = train.u.to_numpy(), train.i.to_numpy()
    tr = train.rating.to_numpy(dtype=float)

    mu = float(tr.mean())
    item_counts = np.bincount(ti, minlength=n_items)
    item_bias = np.bincount(ti, weights=tr - mu, minlength=n_items) / (item_counts + 10)
    user_counts = np.bincount(tu, minlength=n_users)
    user_bias = np.bincount(
        tu, weights=tr - mu - item_bias[ti], minlength=n_users
    ) / (user_counts + 10)

    residual = csr_matrix(
        (tr - (mu + user_bias[tu] + item_bias[ti]), (tu, ti)),
        shape=(n_users, n_items),
    )
    k_rating = min(factors, max(1, min(n_users, n_items) - 1))
    U_rating, s_rating, Vt_rating = svds(residual, k=k_rating, random_state=SEED)
    user_factors = U_rating * s_rating
    item_factors = Vt_rating.T

    popularity = np.bincount(ti, minlength=n_items).astype(float)
    eligible = popularity >= min_ratings

    def interaction_matrix(frame):
        return csr_matrix(
            (np.ones(len(frame)), (frame.u.to_numpy(), frame.i.to_numpy())),
            shape=(n_users, n_items),
        )

    interactions_train = interaction_matrix(train)
    k_implicit = min(factors, max(1, min(n_users, n_items) - 1))
    U_imp, s_imp, Vt_imp = svds(
        interactions_train, k=k_implicit, random_state=SEED
    )
    implicit_item_factors = Vt_imp.T
    implicit_user_factors = U_imp * s_imp

    # Test-set metrics, matching the case-study definitions.
    test_u = test.u.to_numpy()
    test_i = test.i.to_numpy()
    test_r = test.rating.to_numpy(dtype=float)

    def rmse(pred):
        return float(np.sqrt(np.mean((np.clip(pred, 1, 10) - test_r) ** 2)))

    baseline_pred = mu + user_bias[test_u] + item_bias[test_i]
    rating_pred = baseline_pred + np.sum(
        user_factors[test_u] * item_factors[test_i], axis=1
    )

    seen = interactions_train.toarray().astype(bool)
    liked_test = test[(test.rating >= LIKED_THRESHOLD) & eligible[test.i.to_numpy()]]
    liked_sets = liked_test.groupby("u").i.apply(set)
    eval_users = liked_sets.index.to_numpy()

    def ranking_metrics(scores):
        if len(eval_users) == 0:
            return 0.0, 0.0
        masked = scores.copy()
        masked[seen | ~eligible[None, :]] = -np.inf
        top = np.argpartition(-masked[eval_users], TOP_N, axis=1)[:, :TOP_N]
        hits = np.array([
            len(set(row) & liked_sets[user])
            for row, user in zip(top, eval_users)
        ])
        return float((hits > 0).mean()), float(hits.mean() / TOP_N)

    popularity_scores = np.tile(popularity, (n_users, 1))
    bias_scores = mu + user_bias[:, None] + item_bias[None, :]
    rating_svd_scores = bias_scores + user_factors @ item_factors.T
    implicit_scores = implicit_user_factors @ implicit_item_factors.T

    metrics = {
        "Global average": (rmse(np.full(len(test), mu)), None, None),
        "User + item biases": (rmse(baseline_pred), *ranking_metrics(bias_scores)),
        "Biases + residual SVD": (rmse(rating_pred), *ranking_metrics(rating_svd_scores)),
        "Most popular": (None, *ranking_metrics(popularity_scores)),
        "SVD on interactions": (None, *ranking_metrics(implicit_scores)),
    }

    return {
        "ratings": ratings,
        "train": train,
        "test": test,
        "user_ids": user_ids,
        "item_ids": item_ids,
        "item_titles": item_titles,
        "item_genres": item_genres,
        "mu": mu,
        "user_bias": user_bias,
        "item_bias": item_bias,
        "user_factors": user_factors,
        "item_factors": item_factors,
        "implicit_user_factors": implicit_user_factors,
        "implicit_item_factors": implicit_item_factors,
        "popularity": popularity,
        "eligible": eligible,
        "seen": seen,
        "metrics": metrics,
        "min_ratings": min_ratings,
        "factors": factors,
    }


@st.cache_data(show_spinner=False)
def choose_factor_count(min_ratings: int):
    ratings, user_ids, item_ids, _, _ = load_data()
    train, _ = train_test_split(ratings, test_size=0.2, random_state=SEED)
    fit_df, val_df = train_test_split(train, test_size=0.1, random_state=SEED)
    n_users, n_items = len(user_ids), len(item_ids)

    fit_matrix = csr_matrix(
        (np.ones(len(fit_df)), (fit_df.u.to_numpy(), fit_df.i.to_numpy())),
        shape=(n_users, n_items),
    )
    val_matrix = csr_matrix(
        (np.ones(len(val_df)), (val_df.u.to_numpy(), val_df.i.to_numpy())),
        shape=(n_users, n_items),
    )

    popularity = np.bincount(fit_df.i.to_numpy(), minlength=n_items)
    eligible = popularity >= min_ratings
    val_liked = val_df[
        (val_df.rating >= LIKED_THRESHOLD) & eligible[val_df.i.to_numpy()]
    ].groupby("u").i.apply(set)
    users = val_liked.index.to_numpy()
    seen = fit_matrix.toarray().astype(bool)

    results = {}
    for k in (2, 5, 10, 20, 50, 100):
        if k >= min(n_users, n_items):
            continue
        U, s, Vt = svds(fit_matrix, k=k, random_state=SEED)
        scores = (U * s) @ Vt
        if len(users) == 0:
            results[k] = 0.0
            continue
        scores[seen | ~eligible[None, :]] = -np.inf
        top = np.argpartition(-scores[users], TOP_N, axis=1)[:, :TOP_N]
        hits = [
            len(set(row) & val_liked[user])
            for row, user in zip(top, users)
        ]
        results[k] = float((np.asarray(hits) > 0).mean())

    best_k = max(results, key=results.get) if results else 2
    return results, best_k


def get_top_recommendations(model, user_index: int, method: str, n: int = TOP_N):
    if method == "Implicit SVD":
        scores = model["implicit_user_factors"][user_index] @ model["implicit_item_factors"].T
    elif method == "Rating SVD":
        scores = (
            model["mu"] + model["user_bias"][user_index] + model["item_bias"]
            + model["user_factors"][user_index] @ model["item_factors"].T
        )
    else:
        scores = model["popularity"].copy()

    scores = np.asarray(scores, dtype=float).copy()
    scores[model["seen"][user_index] | ~model["eligible"]] = -np.inf
    top_idx = np.argsort(-scores)[:n]

    rows = []
    for idx in top_idx:
        if not np.isfinite(scores[idx]):
            continue
        rows.append({
            "Movie": model["item_titles"][idx],
            "Genres": model["item_genres"][idx],
            "Model score": round(float(scores[idx]), 4),
            "Training ratings": int(model["popularity"][idx]),
        })
    return pd.DataFrame(rows)


def similar_movies(model, movie_index: int, count: int = 5):
    vectors = model["item_factors"].astype(float)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True) + 1e-9
    normalized = vectors / norms
    similarities = normalized @ normalized[movie_index]
    eligible = model["popularity"] >= 50
    similarities[~eligible] = -np.inf
    similarities[movie_index] = -np.inf
    nearest = np.argsort(-similarities)[:count]
    return pd.DataFrame([
        {
            "Similar movie": model["item_titles"][idx],
            "Cosine similarity": round(float(similarities[idx]), 4),
            "Training ratings": int(model["popularity"][idx]),
        }
        for idx in nearest if np.isfinite(similarities[idx])
    ])


with st.sidebar:
    st.header("Model settings")
    min_ratings = st.slider(
        "Minimum training ratings per movie",
        min_value=5, max_value=50, value=20, step=5,
        help="Movies below this evidence threshold are excluded from Top-10 recommendations.",
    )
    factors = st.select_slider(
        "Number of latent factors",
        options=[2, 5, 10, 20, 50],
        value=20,
        help="Controls the rank of the SVD factorization.",
    )
    st.caption("The data is downloaded once and cached. The first load needs internet access.")

try:
    with st.spinner("Loading MovieTweetings data and building the recommender..."):
        model = build_model(min_ratings, factors)
except Exception as exc:
    st.error(f"Could not prepare the recommender: {exc}")
    st.info("Check your internet connection on first run and confirm that requirements.txt is installed.")
    st.stop()

ratings = model["ratings"]
n_users = len(model["user_ids"])
n_items = len(model["item_ids"])
density = 100 * len(ratings) / (n_users * n_items)

c1, c2, c3, c4 = st.columns(4)
c1.metric("Users", f"{n_users:,}")
c2.metric("Movies", f"{n_items:,}")
c3.metric("Ratings", f"{len(ratings):,}")
c4.metric("Matrix density", f"{density:.2f}%")

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "🎯 Recommend movies",
    "📊 Model evaluation",
    "🧩 Latent factors",
    "🎞️ Similar movies",
    "📘 Learn the concepts",
])

with tab1:
    st.subheader("Personalized Top-10 recommendations")
    user_choice = st.selectbox(
        "Choose a user",
        options=list(range(n_users)),
        format_func=lambda idx: f"User {model['user_ids'][idx]}",
    )
    method = st.radio(
        "Recommendation method",
        ["Implicit SVD", "Rating SVD", "Most popular"],
        horizontal=True,
        help="Implicit SVD learns from who-rated-what, while Rating SVD predicts rating values.",
    )
    recs = get_top_recommendations(model, user_choice, method)
    st.write(f"Recommendations for **User {model['user_ids'][user_choice]}**")
    if recs.empty:
        st.warning("No eligible unseen movies were found for this user under the current settings.")
    else:
        st.dataframe(recs, use_container_width=True, hide_index=True)
        st.download_button(
            "Download recommendations as CSV",
            recs.to_csv(index=False).encode("utf-8"),
            file_name=f"user_{model['user_ids'][user_choice]}_recommendations.csv",
            mime="text/csv",
        )
    seen_count = int(model["seen"][user_choice].sum())
    st.caption(f"This user has {seen_count} movies in the training history. Previously rated movies are excluded.")

with tab2:
    st.subheader("Does rating accuracy translate into better recommendations?")
    st.caption("Metrics below use the held-out test split. RMSE is shown for rating models; ranking metrics are shown for all recommendation methods.")
    rows = []
    for name, (rmse_value, hit_rate, precision) in model["metrics"].items():
        rows.append({
            "Method": name,
            "RMSE ↓": "—" if rmse_value is None else f"{rmse_value:.3f}",
            "Hit rate@10 ↑": "—" if hit_rate is None else f"{hit_rate:.3f}",
            "Precision@10 ↑": "—" if precision is None else f"{precision:.4f}",
        })
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
    st.info(
        "A low RMSE means rating estimates are close to known ratings. Hit rate@10 asks a different "
        "question: did the recommended list contain at least one movie the user later rated 8 or higher?"
    )
    st.markdown("#### Validation search for the number of factors")
    if st.button("Run validation factor search"):
        with st.spinner("Evaluating candidate factor counts on the validation split..."):
            validation_scores, best_k = choose_factor_count(min_ratings)
        validation_df = pd.DataFrame([
            {"Factors (k)": k, "Validation hit rate@10": score}
            for k, score in validation_scores.items()
        ])
        st.dataframe(validation_df, use_container_width=True, hide_index=True)
        st.success(f"Best factor count on this validation split: k = {best_k}")
        st.caption("The test set is not used to choose k.")

with tab3:
    st.subheader("What are latent factors?")
    st.write(
        "SVD represents users and movies using compact vectors. These hidden dimensions are called "
        "latent factors. A user's vector and a movie's vector can be combined to estimate affinity."
    )
    st.latex(r"R \\approx U_k \\Sigma_k V_k^T")
    st.write(
        "In this case study, the rating model applies SVD to residuals after a global/user/item bias "
        "baseline. The implicit model factorizes a binary matrix indicating who rated what."
    )
    st.metric("Latent factors selected in sidebar", factors)
    st.metric("Movies eligible for recommendations", f"{int(model['eligible'].sum()):,}")
    st.metric("Average ratings per user (after filtering)", f"{len(ratings) / n_users:.1f}")

with tab4:
    st.subheader("Discover movies with similar latent-factor vectors")
    popular_indices = np.where(model["popularity"] >= 50)[0]
    if len(popular_indices) == 0:
        st.warning("No movies meet the 50-rating threshold.")
    else:
        selected_idx = st.selectbox(
            "Choose a movie",
            options=popular_indices.tolist(),
            format_func=lambda idx: model["item_titles"][idx],
        )
        neighbors = similar_movies(model, selected_idx)
        st.write(f"Movies near **{model['item_titles'][selected_idx]}** in the learned factor space:")
        st.dataframe(neighbors, use_container_width=True, hide_index=True)
        st.caption("Similarity uses cosine similarity between item-factor vectors. Only movies with at least 50 training ratings are considered.")

with tab5:
    st.subheader("How the recommender works")
    with st.expander("1. Sparse user–movie matrix", expanded=True):
        st.write("Rows represent users, columns represent movies, and observed ratings or interactions fill only a small fraction of cells.")
    with st.expander("2. Bias baseline"):
        st.latex(r"\\hat r_{ui} = \\mu + b_u + b_i")
        st.write("The global average, user bias, and item bias capture broad rating tendencies before SVD models residual patterns.")
    with st.expander("3. Explicit vs implicit feedback"):
        st.write("Explicit feedback uses the 1–10 rating value. Implicit feedback ignores the rating value and records only whether a user rated a movie.")
    with st.expander("4. Evaluation and pitfalls"):
        st.write("RMSE evaluates rating prediction. Hit rate@10 and precision@10 evaluate ranked recommendations. A popularity baseline is essential, and factor count should be selected on validation data rather than the test set.")
    with st.expander("5. Cold start"):
        st.write("New users and new movies have little or no interaction history. Popularity, content features such as genres, or asking users for preferences can help.")

st.divider()
st.caption(
    "Dataset: MovieTweetings 100K snapshot. Educational case study; results depend on the random split "
    "and should not be interpreted as production performance."
)
