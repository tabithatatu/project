# Movie-Centric Clustering and Hybrid Recommender

This is the continuation of `movie_recommender_mining.ipynb`. The original
notebook mines MovieLens user behavior with Apriori. The new notebook adds a
movie-content perspective using the TMDB 5000 movies and credits datasets.

## Files

- [`movie_centric_clustering_hybrid.ipynb`](./movie_centric_clustering_hybrid.ipynb):
  the complete, cell-by-cell pipeline.
- `tmdb_5000_movies.csv`: plot, genre, keyword, release, and catalogue fields.
- `tmdb_5000_credits.csv`: cast and crew fields.
- `ratings.csv` and `movies.csv`: MovieLens behavior used by the hybrid example.

## How to run

From this folder:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn jupyter
jupyter notebook
```

Open the new notebook and run every cell in order. The notebook uses relative
paths, so no dataset relocation is needed.

## Cell-by-cell guide

The notebook is intentionally divided into small individual cells:

1. **Introduction (Markdown):** states the objective and the execution order.
2. **Imports and paths (Code):** imports pandas, scikit-learn, plotting tools,
   and sets the random seed and local data folder.
3. **Dataset audit (Markdown + Code):** loads TMDB movies and credits, prints
   their shapes, columns, sample rows, and duplicate counts.
4. **JSON parsing and integration (Markdown + Code):** parses genres, keywords,
   cast, and crew; extracts directors and actors; joins both TMDB files by ID.
5. **Cleaning and feature selection (Markdown + Code):** keeps released movies
   with an overview and valid runtime, removes duplicate IDs, and creates the
   combined `metadata_soup` text field.
6. **TF-IDF transformation (Markdown + Code):** converts narrative text to a
   sparse numeric matrix and checks that every row has L2 norm 1.
7. **K-Means evaluation (Markdown + Code):** tests `k=4` through `k=16`,
   calculates inertia and silhouette, prints the evaluation table, and draws
   the elbow and silhouette plots.
8. **Final clustering (Markdown + Code):** fits the selected `k=8` model,
   counts movies per cluster, and lists the strongest terms for interpretation.
9. **SVD visualization (Markdown + Code):** projects the high-dimensional
   TF-IDF vectors into two dimensions and colors movies by cluster.
10. **Content recommendations (Markdown + Code):** finds a seed title,
    restricts candidates to its cluster, ranks them by cosine similarity, and
    displays shared terms.
11. **Hybrid recommendation (Markdown + Code):** loads MovieLens ratings,
    calculates a normalized positive co-occurrence/lift proxy, and combines it
    with content similarity.
12. **Findings summary (Markdown + Code):** prints the final metrics and the
    main data-mining conclusions.

## What the notebook does

### 1. Integrates and cleans TMDB

The two TMDB files are joined by movie ID. JSON strings are parsed into lists,
then the pipeline extracts:

- plot overview;
- genres and keywords;
- the first five billed cast members;
- the director.

Rows are restricted to released movies with a non-empty overview and a positive
runtime. Duplicate movie IDs are removed. Financial values, popularity, vote
counts, URLs, and other platform fields are intentionally excluded from the
clustering text. This is **feature selection**, a form of data reduction: the
model should discover narrative similarity rather than production budget.

Names such as `Jack Ryan` are fused into `jackryan`. This prevents a tokenizer
from treating the separate words `jack` and `ryan` as if they were the same
character identity in unrelated movies.

### 2. Converts text into comparable vectors

The selected fields are combined into `metadata_soup`. TF-IDF gives a high
weight to terms that distinguish a movie from the rest of the catalogue.
Bigram features help preserve short phrases.

The vectorizer uses **L2 normalization**. Every movie vector has length 1, so a
long synopsis does not automatically dominate a short synopsis. Cosine
similarity can then compare the direction of the narrative vectors.

### 3. Evaluates K-Means

The notebook tests candidate values from `k=4` through `k=16`.

#### Elbow / inertia

**Inertia** is the total squared distance from each movie to its assigned
cluster center. If `C_j` is cluster `j`, `x_i` is a movie vector, and
`mu_j` is its cluster center, the calculation is:

```text
inertia = sum over clusters j and movies i in C_j of ||x_i - mu_j||²
```

In plain English, it adds up how far every movie is from the center of its
assigned group. A lower value means tighter clusters. However, inertia always
decreases when more clusters are added—even if the extra clusters are not
meaningful—so the lowest inertia alone is not the goal.

The **elbow** is the point where the curve changes from steep improvement to
small improvement. For example, if moving from `k=7` to `k=8` reduces inertia
substantially but moving from `k=8` to `k=9` helps only a little, `k=8` is a
reasonable complexity-versus-compactness trade-off. The elbow is a visual
heuristic, not a proof of the correct number of clusters.

#### Silhouette score

For each movie `i`, let:

- `a(i)` be its average distance to movies in its own cluster;
- `b(i)` be the smallest average distance to any other cluster.

The individual silhouette is:

```text
s(i) = (b(i) - a(i)) / max(a(i), b(i))
```

The reported silhouette is the mean of `s(i)` across the evaluated movies.
Therefore, it compares:

- how close a movie is to its own cluster; and
- how far it is from the nearest competing cluster.

Interpretation:

- near `+1`: the movie is much closer to its own cluster than to alternatives;
- near `0`: the movie lies near an overlapping cluster boundary;
- below `0`: another cluster may fit the movie better.

The observed `k=8` silhouette of `0.0024` is therefore **very close to zero**.
It indicates that the full catalogue is not cleanly separated into eight
geometrically distinct groups in this TF-IDF feature space. The clusters can
still be useful as broad recommendation neighborhoods, but this result should
not be described as strong cluster separation. The best tested value,
`k=13` at `0.0028`, is only slightly higher, so increasing `k` does not solve
the weak-separation issue by itself.

The notebook plots both metrics, prints the best silhouette candidate, and
retains `k=8` for continuity with the movie-centric guide and for an
interpretable number of cinematic archetypes. This makes the choice
transparent: `k=8` is not claimed to be universally optimal just because it is
the chosen project configuration.

### 4. Explains the clusters visually

The notebook generates:

- an elbow curve;
- a silhouette-versus-`k` curve;
- a cluster-size bar chart;
- a table of the strongest TF-IDF terms for each cluster;
- a two-dimensional Truncated SVD map of the high-dimensional text space.

The SVD map is an explanation aid, not the evaluation itself. A projection into
two dimensions can hide separation that exists in the original TF-IDF space.
Cluster names should be assigned from the displayed top terms, rather than
treated as ground-truth labels.

### 5. Recommends similar movies

For a selected seed movie, K-Means first narrows the search to the same cluster.
Cosine similarity then ranks the candidates within that cluster. The output
shows shared profile terms so the recommendation is explainable.

This is useful for titles with little or no rating history: their plot,
characters, genres, and keywords can still produce recommendations.

### 6. Demonstrates the hybrid model

The project now has two complementary data-mining signals:

1. **User-centric Apriori/co-occurrence:** viewers who positively rated one
   movie also tended to rate another movie. Lift expresses how much stronger
   that relationship is than chance.
2. **Movie-centric K-Means/content similarity:** movies close in narrative and
   character feature space are likely to be thematically related.

The notebook combines normalized signals as:

```text
hybrid score = 0.5 * content similarity + 0.5 * behavioral score
```

The behavioral component is calculated from positive MovieLens ratings for the
example seed. If a candidate or seed has no MovieLens match, its behavioral
score is zero, but the content component still works. This is the hybrid
model's cold-start benefit.

The 50/50 weighting is a clear baseline, not a proven universal optimum. A
future experiment should tune the weight using a held-out recommendation
evaluation such as precision@K, recall@K, or NDCG@K.

## Final data-mining findings to report

The current run produced these concrete results:

- 4,758 of 4,803 TMDB rows survived cleaning.
- TF-IDF produced 15,000 normalized features.
- The selected `k=8` model has inertia `4673.3616` and mean silhouette
  `0.0024`.
- The highest tested silhouette was at `k=13` (`0.0028`), but the improvement
  over nearby values is small. We retain `k=8` for continuity with the guide
  and clearer presentation.
- The largest `k=8` cluster contains 1,158 movies; the smallest contains 321.
- The top-term profiles expose family/animation, school/youth, drama/comedy,
  romance, action/science fiction, crime/thriller, war/history, and
  horror/mystery themes.
- For the included demonstration, `Toy Story 2` and `Toy Story 3` are the top
  content matches for `Toy Story`; the hybrid score can reorder those matches
  when positive MovieLens co-occurrence is available.

When presenting the work, use the generated summary table and plots to report:

1. how many TMDB rows survived the cleaning rules;
2. the final TF-IDF feature count;
3. the inertia and silhouette for `k=8`;
4. which candidate `k` achieved the highest silhouette;
5. whether the elbow shows diminishing returns around the selected `k`;
6. the sizes and top terms of the discovered clusters;
7. an example recommendation and its shared narrative terms;
8. how the hybrid score changes the ranking when behavior is available.

The most important limitation is that clustering metrics evaluate geometric
structure, not whether users will click or enjoy a recommendation. In this
run, the near-zero silhouette is an important finding: movie themes overlap
heavily, which is realistic for films that can belong to several genres.
Silhouette and elbow support model selection, while held-out user feedback is
needed to evaluate recommendation usefulness.
