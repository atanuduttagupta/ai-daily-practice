# P0 case study — SVD recommender: "which movies should we suggest to each user?"

**Libraries:** SciPy (`svds` on sparse matrices), pandas, scikit-learn (only for splitting). No deep-learning framework needed. Free and open source.
**Data:** MovieTweetings 100K snapshot (an open dataset of movie ratings from public tweets, scale 1 to 10; see its GitHub repository `sidooms/MovieTweetings` for the licence and citation). It downloads once (about 3 MB) and is cached.

## The business problem
A streaming or e-commerce site has far more users and items than any user will ever rate. Here only about **0.55%** of the user x movie table is filled. We must predict what each user will like and show a personal top-10. **SVD** compresses the sparse table into a few hidden "taste" factors per user and per item, and those factors fill in the gaps.

- **Input:** none to provide (the data downloads automatically; internet needed the first time).
- **Output:** rating-prediction error (RMSE), top-10 recommendation quality, a validation search for the number of factors, and "similar movies" lists.

## Run
```bash
pip install -r requirements.txt
python main.py
```
It takes under a minute on a laptop.

## Theory
**The ratings matrix:** rows are users, columns are items, entries are ratings, and most entries are missing.

**SVD (singular value decomposition)** factors a matrix as `R ≈ U · Σ · Vᵀ`. Keeping only the top **k** singular values gives the best rank-k approximation (in squared error). Each user becomes a vector of k numbers, each item becomes a vector of k numbers, and the predicted score is their dot product. The k dimensions are **latent factors**: nobody names them, but they often track things like "action vs drama". Item vectors behave like **embeddings**: similar items sit close together (we show this with cosine similarity).

**Practical complications:**
- SVD wants a complete matrix, but ratings are mostly missing. Two common workarounds appear here: (1) factorize the **residuals** after a simple baseline, where "missing" means "no deviation from the baseline"; (2) factorize the **0/1 table of who interacted with what**. Dedicated methods (ALS, FunkSVD, BPR) fit only the observed entries with regularization.
- **Biases:** some users rate generously, some movies are simply better. A baseline of `global average + user bias + item bias` captures much of this, so SVD models the leftover.
- **Explicit vs implicit feedback:** star ratings are explicit; clicks, views and "has rated" are implicit. Implicit data is far more plentiful and says what people *choose*.
- **Rating prediction vs ranking:** low RMSE does not mean a good top-10. Rankings are judged with **hit rate@k**, **precision@k**, recall or NDCG, and a **popularity baseline** is always worth beating.
- **Choosing k** is a bias-variance trade-off: too few factors underfit, too many fit noise. Choose it on a **validation split**, never on the test set.
- **Cold start:** a brand-new user or item has no history, so use popularity, content features, or ask the user for preferences.

**Connections:** PCA is SVD of centered data. **LoRA**, the popular way to fine-tune LLMs cheaply, uses the same low-rank idea: instead of updating a huge weight matrix W, it learns a small update `B·A` of rank r. Modern recommenders replace the dot product of factors with neural "two-tower" embeddings, but the idea is the same.

## What the output shows (one run, 4,682 users, 2,721 movies, 70,343 ratings)
**1) Predicting ratings (RMSE, lower is better)**
| Model | RMSE |
|---|---|
| global average | 1.795 |
| + user and item biases | 1.462 |
| + SVD on residuals (k = 5 to 10) | 1.460 |
| + SVD on residuals (k = 50) | 1.463 |

The biases did almost all the work. SVD added essentially nothing, because users have only about 12 training ratings on average, which is too little to learn personal taste from the star values.

**2) Top-10 recommendations (hit rate@10 = share of users who get at least one movie they later rated 8+)**
| Method | Hit rate@10 | Precision@10 |
|---|---|---|
| most popular (same for everyone) | 0.343 | 0.0428 |
| rating model: biases only | 0.056 | 0.0068 |
| rating model: biases + SVD | 0.060 | 0.0072 |
| **SVD on who-rated-what (k = 2)** | **0.374** | **0.0477** |

- **Predicting ratings is not the same as predicting choices.** Models trained to predict star values recommended movies users rarely pick, and lost badly to plain popularity.
- Factorizing the "who rated what" table worked best, and a **validation split chose k = 2**. More factors got steadily worse (validation hit rate 0.294 at k = 2 and 0.084 at k = 100), a clear overfitting curve.
- The gain over popularity is modest (about 3 percentage points) and comes from one split.
- Without the **minimum-evidence rule** (only recommend movies with at least 20 training ratings), an earlier version of this script scored 0.048 for the biases-only model against 0.294 for popularity, because it surfaced obscure titles. The rule is applied to all methods.

**3) Similar movies from item factors:** Man of Steel is near The Dark Knight Rises and The Dark Knight; Iron Man 3 is near Men in Black 3 and 21 Jump Street. Only movies with 50 or more ratings are compared, since factors of rarely rated movies are noisy and gave random-looking neighbors in an earlier version.

**Be careful:**
- One random split, not a time-based one (a real system should train on the past and test on the future).
- The data comes from tweets about mostly recent popular films, so popularity is unusually strong here.
- "Hit" means the movie is one the user later chose to rate highly. A movie the user never rated is not necessarily one they would dislike.
- Only 533 movies are eligible for recommendation, and the test uses only users with at least one liked eligible movie.
- Small differences can change with another seed or split.

## Try these
1. Change `MIN_RATINGS` (for example 5 or 50) and see how every method changes.
2. Try ALS from the `implicit` library, a purpose-built implicit-feedback model, and compare.
3. Switch to a time-based split (sort by `ts`, test on the latest ratings).
4. Add NDCG@10 as a metric.
5. Add movie genres to build a hybrid that also works for new movies.
6. Compare `TruncatedSVD`/PCA from scikit-learn with `svds`.

## Likely interview questions
- How does SVD work for recommendations, and what do the latent factors mean?
- Explicit vs implicit feedback? Why can good RMSE still mean poor recommendations?
- How do you handle cold start? What baseline must a recommender beat?
- How is LoRA related to low-rank matrix factorization?

## One thing learned
For recommendations, the question you ask matters more than the model: predicting star ratings barely beat averages and lost to popularity, while factorizing who-interacted-with-what (with k chosen on a validation split) edged past it.
