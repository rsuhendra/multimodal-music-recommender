#!/usr/bin/env python3
"""Download a small, balanced FMA catalog without fetching the 7.2 GiB ZIP.

The Hugging Face Dataset Viewer exposes metadata in small JSON pages and audio
as individual, temporary URLs. This script first scans only the metadata,
chooses a reproducible balanced sample, and then downloads only the selected
30-second clips. The output manifest has the same columns consumed by
``embed_fma_clap.py``.

The source dataset is a repack of FMA Small:
https://huggingface.co/datasets/rpmon/fma-genre-classification
"""

from __future__ import annotations

import argparse
import json
import random
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

import pandas as pd
import requests
from tqdm.auto import tqdm


DEFAULT_DATASET = "rpmon/fma-genre-classification"
DEFAULT_CONFIG = "default"
DEFAULT_SPLITS = ("train", "validation")
ROWS_ENDPOINT = "https://datasets-server.huggingface.co/rows"
PAGE_SIZE = 100  # The Dataset Viewer API currently allows at most 100 rows.
EXPECTED_GENRES = (
    "Electronic",
    "Experimental",
    "Folk",
    "Hip-Hop",
    "Instrumental",
    "International",
    "Pop",
    "Rock",
)


def parse_args() -> argparse.Namespace:
    """Define the command-line interface for selective FMA downloading."""
    parser = argparse.ArgumentParser(
        description=(
            "Select a balanced subset of FMA Small through the Hugging Face "
            "Dataset Viewer API, then download only the selected audio."
        )
    )
    parser.add_argument(
        "--per-genre",
        type=int,
        default=3,
        help="Number of tracks to download for each of the eight genres",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/fma_sample"),
        help="Directory in which audio/ and manifest.csv are created",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--max-per-artist",
        type=int,
        default=None,
        help="Optional maximum selected tracks from the same artist",
    )
    parser.add_argument(
        "--dataset",
        default=DEFAULT_DATASET,
        help="Hugging Face dataset repository (advanced option)",
    )
    parser.add_argument(
        "--config",
        default=DEFAULT_CONFIG,
        help="Hugging Face dataset configuration (advanced option)",
    )
    parser.add_argument(
        "--request-timeout",
        type=float,
        default=60.0,
        help="Timeout in seconds for each HTTP request",
    )
    parser.add_argument(
        "--retries",
        type=int,
        default=4,
        help="Number of attempts for transient HTTP failures",
    )
    parser.add_argument(
        "--hf-token",
        default=None,
        help=(
            "Optional Hugging Face token. The default dataset is public, so "
            "this is normally unnecessary."
        ),
    )
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    """Reject invalid values before making network requests."""
    if args.per_genre < 1:
        raise ValueError("--per-genre must be positive")
    if args.max_per_artist is not None and args.max_per_artist < 1:
        raise ValueError("--max-per-artist must be positive")
    if args.request_timeout <= 0:
        raise ValueError("--request-timeout must be positive")
    if args.retries < 1:
        raise ValueError("--retries must be positive")


def request_with_retries(
    session: requests.Session,
    url: str,
    *,
    timeout: float,
    retries: int,
    params: dict[str, Any] | None = None,
    stream: bool = False,
) -> requests.Response:
    """Issue a GET request and retry rate limits and transient server errors."""
    last_error: Exception | None = None
    for attempt in range(retries):
        try:
            response = session.get(
                url, params=params, timeout=timeout, stream=stream
            )
            # Retrying 429 and 5xx responses is useful on shared public APIs.
            if response.status_code == 429 or response.status_code >= 500:
                response.close()
                raise requests.HTTPError(
                    f"temporary HTTP {response.status_code}", response=response
                )
            response.raise_for_status()
            return response
        except (requests.RequestException, TimeoutError) as error:
            last_error = error
            if attempt + 1 == retries:
                break
            time.sleep(min(2**attempt, 8))
    raise RuntimeError(f"Request failed after {retries} attempts: {url}") from last_error


def genre_label_names(features: Iterable[dict[str, Any]]) -> list[str]:
    """Extract the ClassLabel names used to decode integer genre values."""
    for feature in features:
        if feature.get("name") != "genre":
            continue
        feature_type = feature.get("type", {})
        names = feature_type.get("names")
        if isinstance(names, list) and all(isinstance(name, str) for name in names):
            return names
    return []


def decode_genre(value: Any, names: list[str]) -> str:
    """Return a human-readable genre from a Dataset Viewer cell."""
    if isinstance(value, str):
        return value
    if isinstance(value, int) and 0 <= value < len(names):
        return names[value]
    raise ValueError(f"Could not decode genre value {value!r}")


def audio_url(cell: Any) -> str:
    """Extract an audio URL from the Dataset Viewer's JSON representation."""
    if isinstance(cell, dict):
        source = cell.get("src")
        if isinstance(source, str) and source:
            return source
        # Be tolerant of API representations that wrap one or more formats.
        for value in cell.values():
            try:
                return audio_url(value)
            except ValueError:
                pass
    elif isinstance(cell, list):
        for value in cell:
            try:
                return audio_url(value)
            except ValueError:
                pass
    raise ValueError("Dataset row does not contain an audio URL")


def fetch_split_rows(
    session: requests.Session,
    *,
    dataset: str,
    config: str,
    split: str,
    timeout: float,
    retries: int,
) -> list[dict[str, Any]]:
    """Fetch one split as lightweight row metadata and temporary audio URLs."""
    rows: list[dict[str, Any]] = []
    offset = 0
    total: int | None = None
    label_names: list[str] = []

    while total is None or offset < total:
        response = request_with_retries(
            session,
            ROWS_ENDPOINT,
            params={
                "dataset": dataset,
                "config": config,
                "split": split,
                "offset": offset,
                "length": PAGE_SIZE,
            },
            timeout=timeout,
            retries=retries,
        )
        payload = response.json()
        response.close()

        if total is None:
            total = int(payload["num_rows_total"])
            label_names = genre_label_names(payload.get("features", []))

        page_rows = payload.get("rows", [])
        if not page_rows and offset < total:
            raise RuntimeError(
                f"Dataset API returned an empty page for {split} at offset {offset}"
            )

        for item in page_rows:
            row = item["row"]
            rows.append(
                {
                    "track_id": int(row["track_id"]),
                    "genre_top": decode_genre(row["genre"], label_names),
                    "track_title": str(row.get("title") or ""),
                    "artist_name": str(row.get("artist") or ""),
                    "source_split": split,
                    "source_row": int(item["row_idx"]),
                    "source_audio_url": audio_url(row["audio"]),
                }
            )
        offset += len(page_rows)

    return rows


def select_balanced(
    rows: list[dict[str, Any]],
    *,
    per_genre: int,
    seed: int,
    max_per_artist: int | None,
) -> list[dict[str, Any]]:
    """Select an equal, reproducible number of tracks from every FMA genre."""
    by_genre: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        if row["genre_top"] in EXPECTED_GENRES:
            by_genre[row["genre_top"]].append(row)

    missing = [genre for genre in EXPECTED_GENRES if genre not in by_genre]
    if missing:
        raise ValueError(f"Dataset is missing expected genres: {missing}")

    rng = random.Random(seed)
    selected: list[dict[str, Any]] = []
    for genre in EXPECTED_GENRES:
        candidates = list(by_genre[genre])
        rng.shuffle(candidates)
        artist_counts: Counter[str] = Counter()
        genre_selection: list[dict[str, Any]] = []
        for row in candidates:
            artist = row["artist_name"]
            if (
                max_per_artist is not None
                and artist_counts[artist] >= max_per_artist
            ):
                continue
            genre_selection.append(row)
            artist_counts[artist] += 1
            if len(genre_selection) == per_genre:
                break
        if len(genre_selection) != per_genre:
            raise ValueError(
                f"Could select only {len(genre_selection)} of {per_genre} "
                f"tracks for {genre!r}; relax --max-per-artist"
            )
        selected.extend(genre_selection)

    return sorted(selected, key=lambda row: (row["genre_top"], row["track_id"]))


def download_audio(
    session: requests.Session,
    row: dict[str, Any],
    destination: Path,
    *,
    timeout: float,
    retries: int,
) -> None:
    """Stream one selected clip to disk, resuming cleanly across script reruns."""
    if destination.is_file() and destination.stat().st_size > 0:
        return

    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".part")
    response = request_with_retries(
        session,
        row["source_audio_url"],
        timeout=timeout,
        retries=retries,
        stream=True,
    )
    try:
        with temporary.open("wb") as output:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    output.write(chunk)
    finally:
        response.close()

    if not temporary.is_file() or temporary.stat().st_size == 0:
        temporary.unlink(missing_ok=True)
        raise RuntimeError(f"Downloaded empty audio for track {row['track_id']}")
    temporary.replace(destination)


def main() -> None:
    """Select tracks, download their audio, and emit a CLAP-ready manifest."""
    args = parse_args()
    validate_args(args)

    session = requests.Session()
    session.headers["User-Agent"] = "multimodal-music-recommender/1.0"
    if args.hf_token:
        session.headers["Authorization"] = f"Bearer {args.hf_token}"

    print("Reading FMA row metadata (audio is not downloaded during this step)...")
    rows: list[dict[str, Any]] = []
    for split in DEFAULT_SPLITS:
        rows.extend(
            fetch_split_rows(
                session,
                dataset=args.dataset,
                config=args.config,
                split=split,
                timeout=args.request_timeout,
                retries=args.retries,
            )
        )

    selected = select_balanced(
        rows,
        per_genre=args.per_genre,
        seed=args.seed,
        max_per_artist=args.max_per_artist,
    )

    output_dir = args.output_dir.resolve()
    audio_dir = output_dir / "audio"
    manifest_rows: list[dict[str, Any]] = []
    for row in tqdm(selected, desc="Downloading selected tracks", unit="track"):
        # FMA track IDs are globally unique, so a flat audio directory is safe.
        destination = audio_dir / f"{row['track_id']:06d}.mp3"
        download_audio(
            session,
            row,
            destination,
            timeout=args.request_timeout,
            retries=args.retries,
        )
        manifest_rows.append(
            {
                "track_id": row["track_id"],
                "genre_top": row["genre_top"],
                "track_title": row["track_title"],
                "artist_name": row["artist_name"],
                "audio_path": str(destination),
                "source_dataset": args.dataset,
                "source_split": row["source_split"],
                "source_row": row["source_row"],
            }
        )

    manifest = pd.DataFrame(manifest_rows)
    if manifest["track_id"].duplicated().any():
        raise RuntimeError("Selected manifest unexpectedly contains duplicate track IDs")

    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / "manifest.csv"
    manifest.to_csv(manifest_path, index=False)
    config = {
        "dataset": args.dataset,
        "config": args.config,
        "splits": list(DEFAULT_SPLITS),
        "per_genre": args.per_genre,
        "seed": args.seed,
        "max_per_artist": args.max_per_artist,
        "tracks": len(manifest),
    }
    (output_dir / "sample_config.json").write_text(
        json.dumps(config, indent=2) + "\n", encoding="utf-8"
    )

    print(f"Wrote {len(manifest)} tracks to {manifest_path}")
    print(manifest.groupby("genre_top").size().to_string())
    print("\nNext step:")
    print(
        "python scripts/embed_fma_clap.py "
        f"{manifest_path} --output-dir fma_clap_index"
    )


if __name__ == "__main__":
    main()
