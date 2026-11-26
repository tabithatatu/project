# 🎬 Movie-Centric Clustering & Hybrid Recommender
## Plain-English Guide for Group Members (SOEN 400)

> **"Everything our group did to add Movie-Centric Clustering to our Movie Recommender, explained step-by-step with zero fluff."**

---

## 📌 Table of Contents
1. [The Big Picture: Why did we add this?](#1-the-big-picture)
2. [Data Integration: Bringing in TMDB 5000](#2-data-integration)
3. [Data Reduction: Feature Selection (What we removed vs. kept)](#3-data-reduction-feature-selection)
4. [Data Cleaning on the New Dataset](#4-data-cleaning)
5. [Feature Scaling for Text: TF-IDF & L2 Normalization](#5-feature-scaling-for-text)
6. [The Data Mining Technique: K-Means Clustering](#6-the-data-mining-technique-k-means-clustering)
7. [How Character & Plot Matching Works (Live Results)](#7-how-character--plot-matching-works)
8. [The Unified Hybrid Engine (Apriori + K-Means)](#8-the-unified-hybrid-engine)
9. [Lecturer Defense Q&A Cheat Sheet](#9-lecturer-defense-qa-cheat-sheet)

---

## 1. The Big Picture

### Where we started (Progress Check 2):
Our first model was **User-Centric (Association Rule Mining / Apriori)**:
* *Core Logic:* "Users who liked Movie $X$ also frequently liked Movie $Y$."
* *The Problem:* It was blind to the actual movie content! It didn't know if a film was about space battles, CIA detectives, or animated toys. Plus, if a new movie had zero ratings, Apriori couldn't recommend it (**The Cold-Start Problem**).

### What we added (Progress Check 3 / Final):
We added a **Movie-Centric (K-Means Clustering)** dimension:
* *Core Logic:* "If you liked Movie $X$, here are movies that share the **same lead characters, plot themes, narrative tropes, and directors**."
* *The Result:* A **Unified Hybrid Recommendation System** combining the best of both worlds.

---

## 2. Data Integration

We integrated two heterogeneous datasets:
1. **MovieLens 1M:** Behavioral user rating transactions (987k+ cleaned records).
2. **TMDB 5000 Movies & Credits:** Rich narrative catalog metadata (4,803 titles).

When we joined `tmdb_5000_movies.csv` (20 columns) and `tmdb_5000_credits.csv` (4 columns), we got **24 raw features**.

---

## 3. Data Reduction: Feature Selection

In Data Mining, removing unnecessary columns is called **Feature Selection** (a sub-category of **Data Reduction**).

### Why did we drop 17 features?
* If we kept financial numbers like `budget` ($237M) and `revenue` ($2.8B), the algorithm would group movies by **how rich they were**, grouping *Avatar* and *Titanic* together even though one is Sci-Fi and the other is Historical Romance!
* We removed financial numbers, platform stats (`vote_count`, `popularity`), and URLs (`homepage`) to eliminate bias and prevent the **Curse of Dimensionality**.

### The 10 Features We Kept / Engineered:
We preserved only the attributes that describe the **story and characters**:
1. `id`: Unique movie ID.
2. `title`: Movie name.
3. `release_date`: Year released.
4. `overview_clean`: Plot synopsis.
5. `chars_clean`: Lead character names (`JackRyan`, `Woody`, `BruceWayne`).
6. `actors_clean`: Lead actors (`TomHanks`, `ChristianBale`).
7. `director_clean`: Directors (`ChristopherNolan`, `JohnLasseter`).
8. `keywords_clean`: Thematic tropes (`espionage`, `superhero`, `space`).
9. `genres_clean`: High-level categories (`Action`, `Animation`).
10. `metadata_soup`: The unified document combining 4–9 for vectorization.

---

## 4. Data Cleaning on the New Dataset

Just like our first dataset, the new TMDB dataset was rigorously audited and cleaned:
* **Missing Value Treatment:** Listwise deletion of records with missing plot overviews (`overview == NaN`) and invalid/zero runtimes.
* **Domain Constraint Filtering:** Kept only released catalog films (`status == 'Released'`).
* **Deduplication:** Dropped duplicate records by unique ID.
* **JSON Parsing:** Converted stringified JSON fields into clean Python lists.
* **Noise Removal in Cast:** Filtered out uncredited background extras and stripped noise tags like `(voice)`.
* **Entity Token Fusion (Crucial NLP Step):**
  Joined multi-word names into atomic tokens:
  `"Jack Ryan"` $\rightarrow$ `"JackRyan"`  
  `"Tom Hanks"` $\rightarrow$ `"TomHanks"`  
  *Why?* Standard tokenizers split `"Jack Ryan"` into `"Jack"` and `"Ryan"`. A movie about `"Jack Black"` would falsely match `"Jack Ryan"`. Fusing tokens guarantees that character identities are uniquely preserved!

---

## 5. Feature Scaling for Text: TF-IDF & L2 Normalization

### "How do you scale words instead of numbers?"
For numbers (like Age or Salary), you use Min-Max scaling. For text, we use **TF-IDF with $L_2$ Vector Normalization**:
* **The Problem:** Movie A has a 200-word plot summary. Movie B has a 30-word plot summary. If unscaled, Movie A will dominate distances just because it has more words.
* **The Solution ($L_2$ Normalization):** Every movie's vector is scaled so its Euclidean length is **exactly 1.0**:
  $$\|v\|_2 = 1.0$$
  This ensures long and short movie descriptions are compared on the **exact same scale**.

---

## 6. The Data Mining Technique: K-Means Clustering

### How did we choose $k=8$ clusters?
We tested candidate $k$ values ($k \in [4, 16]$) and computed two scientific metrics:
1. **The Elbow Method (Inertia / Within-Cluster Sum of Squares):** Detects where adding more clusters yields diminishing returns.
2. **Silhouette Coefficient:** Measures how well-separated each movie is from neighboring clusters.
* At **$k=8$**, the inertia curve levels off and produces 8 distinct cinematic archetypes without over-segmentation.

### The 8 Cinematic Clusters Discovered:
* **Cluster 0:** *Horror & Paranormal Thrillers*
* **Cluster 1:** *Romance & Independent Comedy*
* **Cluster 2:** *Historical War & Epics*
* **Cluster 3:** *Family Animation & Fantasy*
* **Cluster 4:** *Sci-Fi, Superheroes & Space Dystopia*
* **Cluster 5:** *Action, Crime & Espionage*
* **Cluster 6:** *Musical & Performance Arts*
* **Cluster 7:** *Biographies, Sports & Human Drama*

---

## 7. How Character & Plot Matching Works

When a user watches a movie, the system:
1. Identifies which **cluster** the movie belongs to.
2. Calculates **Cosine Similarity** between the seed movie's character/plot vector and all other movies in that same cluster.
3. Returns the top matches with identical character profiles and storyline tropes!

### Live Results in Our Notebook:
* **Seed Movie: *Patriot Games***
  * Assigned Cluster: *Action, Crime & Espionage*
  * Top Recommendations: **Jack Ryan: Shadow Recruit** & **The Sum of All Fears**
  * *Why:* Exact character match (**`JackRyan`**), CIA analyst tropes, and political thriller storylines.
* **Seed Movie: *Toy Story***
  * Assigned Cluster: *Family Animation & Fantasy*
  * Top Recommendations: **Toy Story 3** & **Toy Story 2**
  * *Why:* Exact character match (**`Woody`**, **`BuzzLightyear`**), talking toys, and childhood themes.
* **Seed Movie: *The Dark Knight***
  * Assigned Cluster: *Sci-Fi, Superheroes & Space Dystopia*
  * Top Recommendations: **The Dark Knight Rises** & **Batman Begins**
  * *Why:* Exact character match (**`BruceWayne/Batman`**), Gotham City, and vigilante superhero tropes.

---

## 8. The Unified Hybrid Engine

Our final engine combines both techniques:
$$\text{Hybrid Score} = 0.5 \times \text{User ARM Score (Apriori Lift)} + 0.5 \times \text{Movie Content Similarity (K-Means)}$$

* **High Co-occurrence + High Content Match:** The absolute best recommendation (e.g., *Patriot Games* $\rightarrow$ *Hunt for Red October*).
* **New Movie with Zero Ratings:** The Movie-Centric Cluster engine immediately recommends it based on character/plot match, completely eliminating the cold-start problem!

---

## 9. Lecturer Defense Q&A Cheat Sheet

### ❓ Q1: "What is removing features called, and why did you do it?"
> **Answer:** "It is called Feature Selection, which is a sub-field of Data Reduction. We removed 17 irrelevant features (financial figures like budget/revenue, URLs, and platform stats) to prevent financial bias and avoid the curse of dimensionality. This ensured our clustering was driven purely by character and narrative DNA."

### ❓ Q2: "Did you perform feature scaling?"
> **Answer:** "Yes, using $L_2$ Vector Normalization within TF-IDF. Because plot descriptions vary in length from 20 words to 200 words, $L_2$ normalization scales each document vector to a unit Euclidean norm of 1.0, ensuring that document length does not distort distance calculations."

### ❓ Q3: "Why did you fuse character tokens (e.g., JackRyan)?"
> **Answer:** "Standard tokenizers split 'Jack Ryan' into 'Jack' and 'Ryan'. This would cause a movie about 'Jack Black' or 'Saving Private Ryan' to falsely match 'Jack Ryan'. Entity token fusion ensures that character identities act as atomic, distinct features in high-dimensional space."

### ❓ Q4: "Why K-Means Clustering instead of Classification?"
> **Answer:** "Classification requires predefined labeled classes with an external target variable $Y$. In movie catalog discovery, cinematic themes are continuous and overlapping. K-Means is an unsupervised technique that naturally partitions the high-dimensional narrative space into coherent thematic archetypes guided by mathematical inertia and silhouette optimization."

---

## 📂 Quick Links
* **Master Jupyter Notebook:** [movie_recommender_mining.ipynb](file:///home/sherry/movie-recommender/movie_recommender_mining.ipynb)
* **Cleaned Movie Features Dataset:** [Dataset/tmdb_cleaned_features.csv](file:///home/sherry/movie-recommender/Dataset/tmdb_cleaned_features.csv)
* **Elbow Curve & Silhouette Plot:** [eda_clustering_elbow_silhouette.png](file:///home/sherry/movie-recommender/eda_clustering_elbow_silhouette.png)
* **2D SVD Cluster Landscape:** [eda_clustering_semantic_map.png](file:///home/sherry/movie-recommender/eda_clustering_semantic_map.png)
