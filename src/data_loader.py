"""
Data loading utilities for the Movie Recommendation System project.

Assumes MovieLens-style CSVs:
- movies.csv: movieId,title,genres
- ratings.csv: userId,movieId,rating,timestamp (timestamp optional)

Author: you
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple

import pandas as pd


def project_root() -> Path:
    """Return project root path (two levels up from this file)."""
    return Path(__file__).resolve().parents[1]


def data_dir() -> Path:
    return project_root() / "data"


def raw_data_dir() -> Path:
    return data_dir() / "raw"


def processed_data_dir() -> Path:
    return data_dir() / "processed"


def load_movies(path: Optional[str | Path] = None) -> pd.DataFrame:
    """Load movies.csv into a DataFrame."""
    p = Path(path) if path else raw_data_dir() / "movies.csv"
    return pd.read_csv(p)


def load_ratings(path: Optional[str | Path] = None) -> pd.DataFrame:
    """Load ratings.csv into a DataFrame."""
    p = Path(path) if path else raw_data_dir() / "ratings.csv"
    return pd.read_csv(p)


def load_tags(path: Optional[str | Path] = None) -> pd.DataFrame:
    """Load tags.csv into a DataFrame (optional)."""
    p = Path(path) if path else raw_data_dir() / "tags.csv"
    return pd.read_csv(p)


def load_movielens(
    movies_path: Optional[str | Path] = None,
    ratings_path: Optional[str | Path] = None,
    tags_path: Optional[str | Path] = None,
    load_optional_tags: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame, Optional[pd.DataFrame]]:
    """
    Convenience loader. Returns (movies, ratings, tags_or_None).
    """
    movies = load_movies(movies_path)
    ratings = load_ratings(ratings_path)
    tags = None
    if load_optional_tags:
        try:
            tags = load_tags(tags_path)
        except FileNotFoundError:
            tags = None
    return movies, ratings, tags
