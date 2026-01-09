"""
Preprocessing utilities.

Includes:
- dropping timestamp
- basic sanity checks
- building a user-item matrix
- filtering sparse users/items
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
import pandas as pd


@dataclass
class FilterConfig:
    """Controls sparsity filtering for user-item matrices."""
    min_ratings_per_user: int = 5
    min_ratings_per_movie: int = 5


def drop_timestamp(ratings: pd.DataFrame) -> pd.DataFrame:
    """Drop the 'timestamp' column if it exists."""
    return ratings.drop(columns=["timestamp"], errors="ignore")


def basic_clean_ratings(ratings: pd.DataFrame) -> pd.DataFrame:
    """
    Clean ratings:
    - drop timestamp
    - ensure required columns exist
    - drop rows with missing values in required columns
    - enforce numeric rating
    """
    ratings = drop_timestamp(ratings).copy()

    required = {"userId", "movieId", "rating"}
    missing = required - set(ratings.columns)
    if missing:
        raise ValueError(f"ratings is missing required columns: {sorted(missing)}")

    ratings = ratings.dropna(subset=["userId", "movieId", "rating"])
    ratings["userId"] = ratings["userId"].astype(int)
    ratings["movieId"] = ratings["movieId"].astype(int)
    ratings["rating"] = pd.to_numeric(ratings["rating"], errors="coerce")
    ratings = ratings.dropna(subset=["rating"])
    return ratings


def filter_sparse(
    ratings: pd.DataFrame,
    config: Optional[FilterConfig] = None,
) -> pd.DataFrame:
    """
    Filter out users and movies with too few ratings.
    """
    if config is None:
        config = FilterConfig()

    r = ratings.copy()
    # Filter users
    user_counts = r.groupby("userId")["rating"].size()
    keep_users = user_counts[user_counts >= config.min_ratings_per_user].index
    r = r[r["userId"].isin(keep_users)]

    # Filter movies
    movie_counts = r.groupby("movieId")["rating"].size()
    keep_movies = movie_counts[movie_counts >= config.min_ratings_per_movie].index
    r = r[r["movieId"].isin(keep_movies)]

    return r


def build_user_item_matrix(
    ratings: pd.DataFrame,
    fill_value: float = 0.0,
) -> pd.DataFrame:
    """
    Create a user-item rating matrix: rows=userId, columns=movieId, values=rating.
    Missing ratings are filled with fill_value (default 0).
    """
    matrix = ratings.pivot_table(index="userId", columns="movieId", values="rating")
    return matrix.fillna(fill_value)


def train_test_split_ratings(
    ratings: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Split ratings rows into train and test sets (random row split).
    For more realistic evaluation you'd do per-user splitting; this keeps things simple.
    """
    if not 0 < test_size < 1:
        raise ValueError("test_size must be between 0 and 1")

    r = ratings.sample(frac=1.0, random_state=random_state).reset_index(drop=True)
    n_test = int(len(r) * test_size)
    test = r.iloc[:n_test].copy()
    train = r.iloc[n_test:].copy()
    return train, test


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Root Mean Squared Error."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
