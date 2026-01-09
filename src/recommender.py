"""
Simple recommender models.

This module provides:
- Item-based KNN recommender using cosine similarity on the user-item matrix.

Notes:
- For educational / starter purposes. For production, consider more robust approaches.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors


@dataclass
class KNNRecommenderConfig:
    n_neighbors: int = 20
    metric: str = "cosine"
    algorithm: str = "brute"
    min_rating: float = 0.0  # when building matrix, missing ratings are 0


class ItemKNNRecommender:
    """
    Item-based KNN recommender.

    Fit on a user-item matrix (users x movies).
    Recommends movies similar to a given movie OR personalized recommendations for a user.
    """

    def __init__(self, config: Optional[KNNRecommenderConfig] = None):
        self.config = config or KNNRecommenderConfig()
        self.model: Optional[NearestNeighbors] = None
        self.user_item: Optional[pd.DataFrame] = None
        self.item_user: Optional[pd.DataFrame] = None
        self.movie_ids: Optional[np.ndarray] = None
        self.movie_id_to_col: Optional[Dict[int, int]] = None

    def fit(self, user_item_matrix: pd.DataFrame) -> "ItemKNNRecommender":
        """
        Fit KNN on item vectors (movie columns).
        """
        if user_item_matrix.empty:
            raise ValueError("user_item_matrix is empty")

        self.user_item = user_item_matrix.copy()
        self.item_user = self.user_item.T  # movies x users
        self.movie_ids = self.item_user.index.to_numpy()
        self.movie_id_to_col = {int(mid): i for i, mid in enumerate(self.movie_ids)}

        self.model = NearestNeighbors(
            n_neighbors=max(2, self.config.n_neighbors),
            metric=self.config.metric,
            algorithm=self.config.algorithm,
        )
        self.model.fit(self.item_user.values)
        return self

    def similar_movies(self, movie_id: int, top_n: int = 10) -> List[Tuple[int, float]]:
        """
        Return (movieId, similarity) for movies most similar to movie_id.
        Similarity = 1 - distance when metric='cosine'.
        """
        if self.model is None or self.item_user is None or self.movie_id_to_col is None:
            raise RuntimeError("Model is not fit yet. Call fit() first.")

        if int(movie_id) not in self.movie_id_to_col:
            raise ValueError(f"movieId {movie_id} not found in matrix columns")

        idx = self.movie_id_to_col[int(movie_id)]
        vec = self.item_user.values[idx].reshape(1, -1)

        distances, indices = self.model.kneighbors(vec, n_neighbors=top_n + 1)
        distances = distances.flatten()
        indices = indices.flatten()

        results: List[Tuple[int, float]] = []
        for dist, j in zip(distances, indices):
            mid = int(self.movie_ids[j])
            if mid == int(movie_id):
                continue
            sim = float(1.0 - dist)
            results.append((mid, sim))

        return results[:top_n]

    def recommend_for_user(
        self,
        user_id: int,
        top_n: int = 10,
        candidate_pool: int = 200,
    ) -> List[Tuple[int, float]]:
        """
        Recommend movies for a user by:
        1) Taking movies the user has rated highest
        2) Expanding via similar_movies
        3) Scoring candidates by weighted similarity * user's rating

        Returns list of (movieId, score), excluding already-rated movies.
        """
        if self.user_item is None:
            raise RuntimeError("Model is not fit yet. Call fit() first.")

        if int(user_id) not in self.user_item.index:
            raise ValueError(f"userId {user_id} not found in matrix")

        user_row = self.user_item.loc[int(user_id)]
        rated = user_row[user_row > self.config.min_rating].sort_values(ascending=False)

        if rated.empty:
            raise ValueError(f"userId {user_id} has no ratings > {self.config.min_rating}")

        # Use up to top 20 liked items to seed candidates
        seeds = rated.head(20)

        scores: Dict[int, float] = {}
        for mid, r in seeds.items():
            mid_int = int(mid)
            for cand_mid, sim in self.similar_movies(mid_int, top_n=min(50, self.config.n_neighbors)):
                if cand_mid in rated.index:
                    continue
                scores[cand_mid] = scores.get(cand_mid, 0.0) + float(sim) * float(r)

        # If too few, broaden by including more seeds
        if len(scores) < top_n and len(rated) > 20:
            for mid, r in rated.iloc[20:50].items():
                mid_int = int(mid)
                for cand_mid, sim in self.similar_movies(mid_int, top_n=min(50, self.config.n_neighbors)):
                    if cand_mid in rated.index:
                        continue
                    scores[cand_mid] = scores.get(cand_mid, 0.0) + float(sim) * float(r)

        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        return ranked[:top_n]


def attach_movie_titles(
    recommendations: List[Tuple[int, float]],
    movies_df: pd.DataFrame,
    title_col: str = "title",
) -> pd.DataFrame:
    """
    Convert recommendation tuples into a nice DataFrame with titles.
    Expects movies_df to have columns: movieId and title.
    """
    rec_df = pd.DataFrame(recommendations, columns=["movieId", "score"])
    out = rec_df.merge(movies_df[["movieId", title_col]], on="movieId", how="left")
    out = out[["movieId", title_col, "score"]].sort_values("score", ascending=False).reset_index(drop=True)
    return out
