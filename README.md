# Movie-recommendation-program-
```
# Hybrid Movie Recommendation System

An advanced hybrid movie recommendation engine implemented in Python.  
This system combines content-based filtering (via TF-IDF embeddings) and collaborative filtering (via matrix factorization using LightFM).  
It is designed for clarity, scalability, and ease of extension into production environments.

---

## Overview

This project demonstrates a modular, production-grade recommendation architecture that includes:

- Hybrid recommendation approach blending collaborative and content-based signals.
- TF-IDF text vectorization on movie metadata (`title`, `genres`, `overview`).
- Collaborative filtering using the LightFM library.
- Automatic fallback to content-based recommendations for cold-start users.
- Configurable blending parameter (`alpha`) between the two methods.
- Clear separation of data preparation, model training, and inference logic.

---

## Project Structure

```

movie_recommender/
│
├── recommender.py     # Core HybridRecommender class
├── data_loader.py     # (Optional) Utilities for loading and cleaning data
├── model_utils.py     # (Optional) Helper functions for metrics or preprocessing
└── main.py            # Example script for training and generating recommendations

````

---

## Installation

### Requirements

Python 3.9 or higher is recommended.

Install dependencies with:

```bash
pip install -r requirements.txt
````

Example `requirements.txt`:

```text
numpy
pandas
scikit-learn
lightfm
```

---

## Usage

### 1. Prepare Data

You need two datasets:

**Movies dataset:**

```python
import pandas as pd

movies = pd.DataFrame({
    'movie_id': [1, 2, 3, 4, 5],
    'title': ['Inception', 'Interstellar', 'The Matrix', 'Tenet', 'Memento'],
    'genres': ['Sci-Fi', 'Sci-Fi', 'Action', 'Thriller', 'Mystery'],
    'overview': [
        'A thief who steals corporate secrets through dream-sharing technology.',
        'A team travels through a wormhole in space to ensure humanity’s survival.',
        'A computer hacker learns about the true nature of his reality.',
        'A secret agent manipulates time to prevent World War III.',
        'A man with short-term memory loss seeks revenge for his wife’s murder.'
    ]
})
```

**User interactions dataset:**

```python
interactions = pd.DataFrame({
    'user_id': [1, 1, 2, 2, 3, 3],
    'movie_id': [1, 2, 2, 3, 1, 4],
    'rating': [5, 4, 4, 5, 5, 3]
})
```

---

### 2. Train and Generate Recommendations

```python
from recommender import HybridRecommender

recommender = HybridRecommender(alpha=0.6)

# Prepare content and collaborative data
recommender.prepare_content(movies)
recommender.prepare_collaborative(interactions)

# Train collaborative model
recommender.fit(epochs=10)

# Generate top-5 recommendations for a specific user
recommendations = recommender.recommend(user_id=1, top_k=5)
print(recommendations)
```

Example output:

```
   movie_id        title      genres
0          3     The Matrix     Action
1          2   Interstellar     Sci-Fi
2          4          Tenet   Thriller
3          5        Memento    Mystery
4          1      Inception     Sci-Fi
```

---

## Parameters

| Parameter       | Description                                                                 | Default |
| --------------- | --------------------------------------------------------------------------- | ------- |
| `alpha`         | Blend weight between collaborative (1.0) and content-based (0.0) components | 0.5     |
| `no_components` | Number of latent factors for LightFM                                        | 64      |
| `loss`          | Loss function used by LightFM (`warp`, `bpr`, `logistic`, etc.)             | "warp"  |
| `epochs`        | Number of training epochs                                                   | 30      |
| `num_threads`   | Number of threads used for LightFM training                                 | 4       |

---

## Cold Start Handling

If a user has no historical interactions, the recommender automatically falls back to a content-based approach using similarity across movie embeddings.
This ensures reasonable recommendations even for new or infrequent users.

---

## Extensibility

This architecture is modular and can be extended with:

* FastAPI for serving recommendations as an API endpoint.
* Sentence-BERT or OpenAI embeddings for improved text understanding.
* Integration with vector databases (e.g., Faiss, Milvus, Pinecone) for scalable retrieval.
* Implicit feedback or engagement-based weighting to improve personalization.
* Batch or streaming pipelines for online recommendation updates.

---
**Note:**
This implementation focuses on architecture and clarity.
For production deployment, consider adding caching, logging, monitoring, and evaluation metrics (e.g., MAP@K, Recall@K).

Would you like me to also include a **FastAPI deployment README section** (showing how to wrap this recommender as an API service)?
```
