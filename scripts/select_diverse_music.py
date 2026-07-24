#!/usr/bin/env python3
"""Retrieve relevant tracks and diversify them with MMR reranking.

Maximum Marginal Relevance (MMR) greedily balances similarity to the query
against similarity to tracks already selected:

    score = lambda * relevance - (1 - lambda) * redundancy

A larger lambda favors precision; a smaller lambda favors exploration.
"""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd


def normalize(vector: np.ndarray) -> np.ndarray:
    """Return a unit vector, rejecting invalid inputs rather than hiding them."""
    norm = np.linalg.norm(vector)
    if not np.isfinite(norm) or norm <= 0:
        raise ValueError("Cannot normalize a zero or non-finite embedding")
    return vector / norm


def select_diverse_tracks(
    query_embedding: np.ndarray,
    audio_embeddings: np.ndarray,
    metadata: pd.DataFrame,
    *,
    k: int = 5,
    candidate_pool: int = 50,
    mmr_lambda: float = 0.75,
    exclude_track_ids: set[int] | None = None,
    max_per_artist: int | None = 1,
    max_per_genre: int | None = 2,
) -> pd.DataFrame:
    """Return diverse relevant tracks, with one output row per selection.

    ``metadata`` and ``audio_embeddings`` must have identical row order.
    Artist and genre caps are hard constraints; pass ``None`` to disable one.
    """
    if audio_embeddings.ndim != 2:
        raise ValueError("audio_embeddings must have shape (tracks, dimensions)")
    query = np.asarray(query_embedding, dtype=np.float32).squeeze()
    if query.ndim != 1 or query.shape[0] != audio_embeddings.shape[1]:
        raise ValueError("Query dimension does not match audio embeddings")
    if len(metadata) != len(audio_embeddings):
        raise ValueError("metadata and audio_embeddings row counts do not match")
    if not 0 <= mmr_lambda <= 1:
        raise ValueError("mmr_lambda must be between 0 and 1")
    if k < 1 or candidate_pool < k:
        raise ValueError("Require candidate_pool >= k >= 1")
    if "track_id" not in metadata:
        raise ValueError("metadata must contain track_id")

    # Normalize defensively even though the index writer already emits unit
    # vectors. This keeps the function safe for independently created indexes.
    query = normalize(query)
    audio = np.asarray(audio_embeddings, dtype=np.float32)
    norms = np.linalg.norm(audio, axis=1, keepdims=True)
    if np.any(~np.isfinite(norms)) or np.any(norms <= 0):
        raise ValueError("Audio embeddings contain zero or non-finite rows")
    audio = audio / norms
    relevance = audio @ query  # Dot product equals cosine for unit vectors.

    excluded = exclude_track_ids or set()
    eligible = np.array(
        [
            index
            for index, track_id in enumerate(metadata["track_id"])
            if int(track_id) not in excluded
        ],
        dtype=np.int64,
    )
    if len(eligible) < k:
        raise ValueError(f"Only {len(eligible)} eligible tracks remain for k={k}")

    # MMR operates on a relevance-filtered pool rather than all catalog tracks.
    # This prevents diversity pressure from selecting obviously irrelevant music.
    pool_size = min(candidate_pool, len(eligible))
    pool_order = np.argsort(relevance[eligible])[-pool_size:][::-1]
    remaining = eligible[pool_order].tolist()
    selected: list[int] = []
    selection_scores: list[float] = []
    artist_counts: Counter[str] = Counter()
    genre_counts: Counter[str] = Counter()

    while remaining and len(selected) < k:
        best_index: int | None = None
        best_score = -np.inf
        for index in remaining:
            row = metadata.iloc[index]
            artist = str(row.get("artist_name", ""))
            genre = str(row.get("genre_top", ""))
            if max_per_artist is not None and artist_counts[artist] >= max_per_artist:
                continue
            if max_per_genre is not None and genre_counts[genre] >= max_per_genre:
                continue

            # Redundancy is similarity to the most similar item already chosen.
            # Penalizing the maximum avoids near-duplicate recommendations.
            redundancy = (
                max(float(audio[index] @ audio[chosen]) for chosen in selected)
                if selected
                else 0.0
            )
            score = (
                mmr_lambda * float(relevance[index])
                - (1.0 - mmr_lambda) * redundancy
            )
            if score > best_score:
                best_index = index
                best_score = score

        if best_index is None:
            break
        selected.append(best_index)
        selection_scores.append(best_score)
        remaining.remove(best_index)
        chosen_row = metadata.iloc[best_index]
        artist_counts[str(chosen_row.get("artist_name", ""))] += 1
        genre_counts[str(chosen_row.get("genre_top", ""))] += 1

    if len(selected) < k:
        raise ValueError(
            f"Constraints allowed only {len(selected)} of {k} requested results; "
            "increase the candidate pool or relax artist/genre caps"
        )

    result = metadata.iloc[selected].copy().reset_index(drop=True)
    result.insert(0, "rank", np.arange(1, len(result) + 1))
    result["relevance_score"] = relevance[selected]
    result["mmr_score"] = selection_scores
    return result


def load_query(path: Path) -> np.ndarray:
    """Load a query from NPY, or from the ``embedding`` key of an NPZ file."""
    query = np.load(path)
    if isinstance(query, np.lib.npyio.NpzFile):
        if "embedding" not in query:
            raise ValueError("NPZ query must contain an 'embedding' array")
        return query["embedding"]
    return query


def parse_args() -> argparse.Namespace:
    """Define the standalone MMR reranking command-line interface."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--query", type=Path, required=True)
    parser.add_argument("--embeddings", type=Path, required=True)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("selected_tracks.csv"))
    parser.add_argument("-k", type=int, default=5)
    parser.add_argument("--candidate-pool", type=int, default=50)
    parser.add_argument("--mmr-lambda", type=float, default=0.75)
    parser.add_argument("--max-per-artist", type=int, default=1)
    parser.add_argument("--max-per-genre", type=int, default=2)
    parser.add_argument("--exclude-track-ids", type=int, nargs="*", default=[])
    return parser.parse_args()


def main() -> None:
    """Load a saved query and catalog, then write diversified results."""
    args = parse_args()
    result = select_diverse_tracks(
        load_query(args.query),
        np.load(args.embeddings),
        pd.read_csv(args.metadata),
        k=args.k,
        candidate_pool=args.candidate_pool,
        mmr_lambda=args.mmr_lambda,
        exclude_track_ids=set(args.exclude_track_ids),
        max_per_artist=args.max_per_artist or None,
        max_per_genre=args.max_per_genre or None,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.output, index=False)
    print(result.to_string(index=False))
    print(f"\nSaved selections to {args.output.resolve()}")


if __name__ == "__main__":
    main()
