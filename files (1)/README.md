# 🎬 CineMatch — AI Movie Recommendation System

A full Streamlit app implementing your **three-stage ranking pipeline**.

---

## 📁 Project Structure

```
movie_recommender/
├── app.py                      ← Entry point (Login / Register page)
├── config.py                   ← ✅ SET YOUR PATHS HERE
├── auth.py                     ← User auth & watch history
├── data_loader.py              ← CSV loading, BERT encoder
├── recommender.py              ← Rank 1 + 2 + 3 pipeline
├── ui_utils.py                 ← Reusable UI components
├── pages/
│   ├── 1_Home.py               ← 🏠 Rank 1: Popularity by genre
│   ├── 2_Recommendations.py   ← 🎯 Rank 2 + 3: Personalised + Exploration
│   ├── 3_Prompt_Search.py     ← 💬 Natural language movie search
│   └── 4_Watched.py           ← ✅ Watch history + ratings + analytics
└── requirements.txt
```

---

## ⚙️ Setup (2 steps)

### Step 1 — Edit `config.py`

Open `config.py` and set exactly **two lines**:

```python
DATA_PATH             = "/path/to/your/movies.csv"
TWO_TOWER_MODEL_PATH  = "/path/to/your/two_tower_model.pt"
```

#### Expected CSV columns

| Column        | Required | Description                        |
|---------------|----------|------------------------------------|
| `movie_id`    | ✅       | Unique identifier                  |
| `title`       | ✅       | Movie title                        |
| `genre`       | ✅       | Genre(s), comma-separated          |
| `overview`    | ✅       | Plot description                   |
| `watch_count` | ✅       | Popularity proxy (integer)         |
| `release_year`| Optional | Year of release                    |
| `rating`      | Optional | Score out of 10                    |
| `cast`        | Optional | Comma-separated cast names         |
| `director`    | Optional | Director name                      |
| `poster_url`  | Optional | Full URL to poster image           |
| `runtime`     | Optional | Runtime in minutes                 |

#### Two-Tower model

Your model must accept two vectors (user, movie) and return a similarity score.
Supported formats: `.pt` / `.pth` (PyTorch), `.h5` (Keras), `.pkl` (pickle/sklearn).

If the model file is not found, the system automatically falls back to
pure BERT cosine similarity — so the app still works fully.

### Step 2 — Install & Run

```bash
pip install -r requirements.txt
streamlit run app.py
```

---

## 🚀 Features

| Page | What it does |
|------|-------------|
| **Login / Register** | Create account, sign in, session management |
| **Home (Rank 1)** | Genre-filtered popularity rankings, sort by watch count / rating / year |
| **Recommendations (Rank 2 + 3)** | Two-Tower personalised recs + K-Means community discovery. Unlocks after 5 watched movies |
| **Ask for a Movie** | Type anything in English → BERT encodes it → cosine similarity search |
| **Watched List** | Full history, star ratings, genre analytics, timeline chart |

---

## 🧠 Recommendation Pipeline

```
User watches movies
       │
       ▼
  < 5 movies?
       │Yes                   No
       ▼                       ▼
  Rank 1                   Rank 2
  (Popularity)         (Two-Tower Model)
  Genre-based         S_final = S_sim − λ·log(1+P)
  most-watched        λ = 0.2  (configurable)
                               │
                               ▼
                           Rank 3
                     (K-Means Clustering)
                     Select Ssim < 50th percentile
                     Score by cluster frequency
                     Surfaces hidden gems
```

---

## 🎛 Configurable Parameters

All in `config.py`:

| Parameter | Default | Effect |
|-----------|---------|--------|
| `LAMBDA` | `0.2` | Popularity penalty — higher = more diverse |
| `PERCENTILE_THRESHOLD` | `50` | Rank 3 novelty threshold |
| `MIN_WATCHED_FOR_RANK2` | `5` | Movies needed to unlock personalisation |
| `N_CLUSTERS` | `10` | K-Means clusters for community recs |
| `BERT_MODEL_NAME` | `all-MiniLM-L6-v2` | Sentence transformer model |

Users can also adjust λ and the percentile live in the Recommendations page sidebar.
