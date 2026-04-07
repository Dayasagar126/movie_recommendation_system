# ==============================================================================
#  data_loader.py  —  Movie Dataset Loading, Validation & Preprocessing
# ==============================================================================

import os
import warnings
from typing import List, Optional

import numpy as np
import pandas as pd
import streamlit as st

from config import DATA_PATH, BERT_MODEL_NAME, GENRE_COLOURS

warnings.filterwarnings("ignore")

# Required columns in the CSV (others are optional)
REQUIRED_COLUMNS = {"movie_id", "title", "genre", "overview", "watch_count"}
OPTIONAL_COLUMNS = {
    "release_year": 2000,
    "cast":         "Unknown",
    "director":     "Unknown",
    "rating":       0.0,
    "poster_url":   "",
    "language":     "English",
    "runtime":      0,
}


# ──────────────────────────────────────────────────────────────────────────────
#  Core loader (cached so Streamlit won't reload on every interaction)
# ──────────────────────────────────────────────────────────────────────────────

@st.cache_data(show_spinner="📂 Loading movie database …", ttl=3600)
def load_movies(path: str = DATA_PATH) -> pd.DataFrame:
    """
    Load the movie CSV, validate schema, fill defaults, and normalise columns.
    Falls back to a small built-in sample dataset if the file is not found so
    the app can still be demoed without real data.
    """
    if not os.path.exists(path):
        st.warning(
            f"⚠️  Dataset not found at `{path}`.  "
            "Running with a **built-in sample dataset** — set `DATA_PATH` in config.py."
        )
        return _sample_dataset()

    ext = os.path.splitext(path)[1].lower()
    try:
        if ext == ".csv":
            df = pd.read_csv(path)
        elif ext in (".xls", ".xlsx"):
            df = pd.read_excel(path)
        elif ext == ".json":
            df = pd.read_json(path)
        elif ext == ".parquet":
            df = pd.read_parquet(path)
        else:
            st.error(f"Unsupported file format: {ext}.  Use CSV, Excel, JSON or Parquet.")
            return _sample_dataset()
    except Exception as exc:
        st.error(f"Failed to read dataset: {exc}")
        return _sample_dataset()

    return _validate_and_clean(df)


def _validate_and_clean(df: pd.DataFrame) -> pd.DataFrame:
    """Normalise column names, fill missing values, add derived columns."""
    # Lowercase column names for robustness
    df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]

    # Check required columns
    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        st.error(f"Dataset is missing required columns: {missing}")
        return _sample_dataset()

    # Fill optional columns with defaults
    for col, default in OPTIONAL_COLUMNS.items():
        if col not in df.columns:
            df[col] = default
        else:
            df[col] = df[col].fillna(default)

    # Clean up
    df["title"]      = df["title"].astype(str).str.strip()
    df["genre"]      = df["genre"].astype(str).str.strip()
    df["overview"]   = df["overview"].astype(str).fillna("")
    df["movie_id"]   = df["movie_id"].astype(str)
    df["watch_count"] = pd.to_numeric(df["watch_count"], errors="coerce").fillna(0).astype(int)
    df["rating"]     = pd.to_numeric(df["rating"],      errors="coerce").fillna(0.0).clip(0, 10)

    # Normalise log-popularity (used by recommender)
    max_wc = df["watch_count"].max() or 1
    df["log_popularity"] = np.log1p(df["watch_count"]) / np.log1p(max_wc)

    # Primary genre (first listed)
    df["primary_genre"] = df["genre"].str.split(",").str[0].str.strip()

    # Genre colour
    df["genre_colour"] = df["primary_genre"].map(
        lambda g: GENRE_COLOURS.get(g, GENRE_COLOURS["Other"])
    )

    # Text blob for BERT encoding  (title + genre + overview)
    df["text_blob"] = (
        df["title"] + ". Genre: " + df["genre"] + ". " + df["overview"]
    )

    df = df.drop_duplicates(subset=["movie_id"]).reset_index(drop=True)
    return df


# ──────────────────────────────────────────────────────────────────────────────
#  Genre helpers
# ──────────────────────────────────────────────────────────────────────────────

def get_all_genres(df: pd.DataFrame) -> List[str]:
    """Return sorted list of unique primary genres."""
    genres = set()
    for g in df["genre"].dropna():
        for part in str(g).split(","):
            genres.add(part.strip())
    return ["All"] + sorted(genres)


def filter_by_genre(df: pd.DataFrame, genre: str) -> pd.DataFrame:
    if genre == "All":
        return df
    return df[df["genre"].str.contains(genre, case=False, na=False)]


# ──────────────────────────────────────────────────────────────────────────────
#  BERT embeddings (cached per session to avoid re-encoding on every page)
# ──────────────────────────────────────────────────────────────────────────────

@st.cache_resource(show_spinner="🧠 Loading BERT encoder …")
def load_bert_encoder():
    """Load the sentence-transformer model (cached for the full session)."""
    try:
        from sentence_transformers import SentenceTransformer
        return SentenceTransformer(BERT_MODEL_NAME)
    except ImportError:
        st.error("sentence-transformers is not installed.  Run: pip install sentence-transformers")
        return None
    except Exception as exc:
        st.error(f"Failed to load BERT model: {exc}")
        return None


@st.cache_data(show_spinner="🔢 Encoding movie vectors …", ttl=3600)
def get_movie_embeddings(text_blobs: tuple) -> np.ndarray:
    """
    Encode all movie text-blobs into dense vectors.
    Input is a tuple so it is hashable for Streamlit's cache.
    """
    encoder = load_bert_encoder()
    if encoder is None:
        return np.zeros((len(text_blobs), 384))
    return encoder.encode(list(text_blobs), batch_size=64, show_progress_bar=False)


def encode_texts(texts: List[str]) -> np.ndarray:
    """Encode arbitrary list of text strings (e.g., user prompt, watched-movie list)."""
    encoder = load_bert_encoder()
    if encoder is None:
        return np.zeros((len(texts), 384))
    return encoder.encode(texts, show_progress_bar=False)


# ──────────────────────────────────────────────────────────────────────────────
#  Built-in sample dataset (used when DATA_PATH is not set)
# ──────────────────────────────────────────────────────────────────────────────

def _sample_dataset() -> pd.DataFrame:
    """50-row sample dataset so the app is demonstrable out-of-the-box."""
    import random
    random.seed(42)

    movies = [
        # (title, genre, overview, watch_count, release_year, rating)
        ("The Dark Knight", "Action,Thriller", "Batman faces the Joker in Gotham City.", 980000, 2008, 9.0),
        ("Inception", "Sci-Fi,Thriller", "A thief who steals corporate secrets through dream-sharing.", 870000, 2010, 8.8),
        ("Interstellar", "Sci-Fi,Drama", "A team of explorers travels through a wormhole in space.", 820000, 2014, 8.6),
        ("The Godfather", "Drama,Thriller", "The aging patriarch of an organized crime dynasty.", 760000, 1972, 9.2),
        ("Pulp Fiction", "Drama,Thriller", "Lives of two mob hitmen, a boxer, and a pair of bandits intertwine.", 750000, 1994, 8.9),
        ("The Shawshank Redemption", "Drama", "Two imprisoned men bond over years, finding solace.", 740000, 1994, 9.3),
        ("Avengers: Endgame", "Action,Sci-Fi", "The Avengers assemble once more to reverse Thanos's actions.", 960000, 2019, 8.4),
        ("Parasite", "Drama,Thriller", "Greed and class discrimination threaten a symbiotic relationship.", 690000, 2019, 8.5),
        ("Get Out", "Horror,Thriller", "A young African-American visits his white girlfriend's family estate.", 600000, 2017, 7.7),
        ("La La Land", "Romance,Drama", "A jazz musician and an aspiring actress fall in love.", 580000, 2016, 8.0),
        ("Mad Max: Fury Road", "Action,Sci-Fi", "In a post-apocalyptic wasteland, a woman rebels against a warlord.", 540000, 2015, 8.1),
        ("Her", "Sci-Fi,Romance", "A writer falls in love with an AI operating system.", 510000, 2013, 8.0),
        ("The Grand Budapest Hotel", "Comedy,Drama", "The adventures of a legendary hotel concierge.", 480000, 2014, 8.1),
        ("Whiplash", "Drama", "A young drummer pushes his limits at a music conservatory.", 460000, 2014, 8.5),
        ("12 Angry Men", "Drama", "A jury holdout attempts to prevent a miscarriage of justice.", 440000, 1957, 9.0),
        ("Spirited Away", "Animation,Fantasy", "A young girl wanders into a world ruled by gods and spirits.", 490000, 2001, 8.6),
        ("The Lion King", "Animation,Drama", "Lion prince Simba flees his kingdom only to learn the true meaning of responsibility.", 880000, 1994, 8.5),
        ("Toy Story", "Animation,Comedy", "A cowboy doll is threatened when a new toy arrives.", 810000, 1995, 8.3),
        ("Finding Nemo", "Animation,Comedy", "After his son is captured by a diver, a clownfish sets off to find him.", 790000, 2003, 8.1),
        ("WALL-E", "Animation,Sci-Fi", "A small waste-collecting robot inadvertently embarks on a space journey.", 720000, 2008, 8.4),
        ("The Silence of the Lambs", "Thriller,Horror", "A young FBI cadet must receive help from a cannibalistic serial killer.", 670000, 1991, 8.6),
        ("Schindler's List", "Drama,History", "A businessman saves the lives of over a thousand Jewish refugees.", 620000, 1993, 9.0),
        ("Fight Club", "Drama,Thriller", "An insomniac office worker forms an underground fight club.", 750000, 1999, 8.8),
        ("Forrest Gump", "Drama,Comedy", "A man with low IQ accomplishes great things in life.", 850000, 1994, 8.8),
        ("The Matrix", "Sci-Fi,Action", "A computer programmer discovers a dystopian world simulated by machines.", 870000, 1999, 8.7),
        ("Goodfellas", "Drama,Thriller", "The story of Henry Hill and his life in the mob.", 680000, 1990, 8.7),
        ("A Beautiful Mind", "Drama", "A troubled mathematician accepts secret work in cryptography.", 560000, 2001, 8.2),
        ("American Beauty", "Drama", "A bored middle-aged office worker falls in love with his daughter's friend.", 530000, 1999, 8.3),
        ("The Prestige", "Drama,Thriller", "Two stage magicians engage in competitive one-upmanship.", 640000, 2006, 8.5),
        ("Gone Girl", "Thriller,Mystery", "A man becomes the suspect in the disappearance of his wife.", 610000, 2014, 8.1),
        ("Hereditary", "Horror", "After the death of her secretive mother, a woman and her family begin to unravel.", 430000, 2018, 7.3),
        ("Midsommar", "Horror", "A couple travels to Sweden to visit a rural homeland's midsummer festival.", 360000, 2019, 7.1),
        ("The Witch", "Horror", "A Puritan family encounters forces of evil in the woods beyond their farm.", 320000, 2015, 6.8),
        ("Hereditary 2", "Horror", "Sequel thriller following a haunted family.", 290000, 2022, 6.5),
        ("Nope", "Horror,Sci-Fi", "Residents in a rural gulch witness a mysterious event.", 340000, 2022, 6.9),
        ("Everything Everywhere All at Once", "Sci-Fi,Comedy", "An immigrant discovers she must connect with parallel universe versions of herself.", 580000, 2022, 7.8),
        ("The Banshees of Inisherin", "Drama,Comedy", "Two lifelong friends suddenly find themselves at an impasse.", 280000, 2022, 7.9),
        ("Tár", "Drama", "The fictional story of Lydia Tár, a celebrated composer and conductor.", 260000, 2022, 7.5),
        ("All Quiet on the Western Front", "Drama,History", "A young German soldier experiences the horrors of WWI.", 300000, 2022, 7.8),
        ("The Whale", "Drama", "A reclusive English teacher attempts to reconnect with his daughter.", 200000, 2022, 7.7),
        ("Knock at the Cabin", "Thriller,Horror", "A family on vacation is taken hostage by armed strangers.", 270000, 2023, 6.1),
        ("Scream VI", "Horror,Thriller", "Ghostface returns to terrorize survivors in New York City.", 380000, 2023, 6.5),
        ("Ant-Man and the Wasp: Quantumania", "Action,Sci-Fi", "Scott Lang and Hope Van Dyne are brought into the Quantum Realm.", 450000, 2023, 6.1),
        ("Guardians of the Galaxy Vol. 3", "Action,Sci-Fi,Comedy", "The Guardians embark on a mission to protect one of their own.", 520000, 2023, 7.9),
        ("Indiana Jones and the Dial of Destiny", "Action,Adventure", "Archaeologist Indiana Jones races against time to retrieve a legendary artifact.", 400000, 2023, 6.9),
        ("Oppenheimer", "Drama,History", "The story of J. Robert Oppenheimer and the development of the atomic bomb.", 780000, 2023, 8.3),
        ("Barbie", "Comedy,Fantasy", "Barbie and Ken are having the time of their lives in Barbieland.", 890000, 2023, 7.0),
        ("Past Lives", "Romance,Drama", "Two childhood friends are separated and reunited over two decades.", 240000, 2023, 7.9),
        ("The Zone of Interest", "Drama,History", "The commandant of Auschwitz and his wife strive to build a dream life.", 200000, 2023, 7.9),
        ("Poor Things", "Fantasy,Comedy", "The incredible tale of Bella Baxter, brought back to life by a scientist.", 310000, 2023, 7.9),
    ]

    rows = []
    for i, (title, genre, overview, wc, year, rating) in enumerate(movies):
        rows.append({
            "movie_id":    str(i + 1),
            "title":       title,
            "genre":       genre,
            "overview":    overview,
            "watch_count": wc,
            "release_year": year,
            "rating":      rating,
            "cast":        "Cast info not available",
            "director":    "Director info not available",
            "poster_url":  "",
            "language":    "English",
            "runtime":     random.randint(90, 180),
        })

    df = pd.DataFrame(rows)
    return _validate_and_clean(df)
