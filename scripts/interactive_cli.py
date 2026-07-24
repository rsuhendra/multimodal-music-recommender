#!/usr/bin/env python3
"""Interactive image/text-to-music retrieval CLI.

Session state is intentionally in memory: the current brief summarizes earlier
turns, while ``shown_track_ids`` prevents immediate recommendation repeats.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from embed_text_clap import ClapTextEncoder
from select_diverse_music import select_diverse_tracks
from update_music_brief import update_music_brief


def parse_args() -> argparse.Namespace:
    """Define retrieval and diversity controls exposed by the CLI."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--index-dir",
        type=Path,
        default=Path("fma_clap_index"),
        help="Directory containing embeddings.npy, metadata.csv, and config.json",
    )
    parser.add_argument("--device", help="CLAP device, such as cuda or cpu")
    parser.add_argument("-k", type=int, default=5)
    parser.add_argument("--candidate-pool", type=int, default=50)
    parser.add_argument("--mmr-lambda", type=float, default=0.75)
    parser.add_argument("--max-per-artist", type=int, default=1)
    parser.add_argument("--max-per-genre", type=int, default=2)
    return parser.parse_args()


def prompt(label: str) -> str | None:
    """Read a value and represent a blank line as ``None``."""
    value = input(label).strip()
    return value or None


def load_index(index_dir: Path) -> tuple[np.ndarray, pd.DataFrame, dict]:
    """Load and validate the three files produced by ``embed_fma_clap.py``."""
    embeddings_path = index_dir / "embeddings.npy"
    metadata_path = index_dir / "metadata.csv"
    config_path = index_dir / "config.json"
    missing = [
        path
        for path in (embeddings_path, metadata_path, config_path)
        if not path.is_file()
    ]
    if missing:
        raise FileNotFoundError(
            "Index is incomplete. Missing: " + ", ".join(map(str, missing))
        )

    embeddings = np.load(embeddings_path)
    metadata = pd.read_csv(metadata_path)
    config = json.loads(config_path.read_text(encoding="utf-8"))
    # Retrieval relies on positional alignment: embedding row i describes
    # metadata row i. Never sort only one of these files.
    if embeddings.ndim != 2 or len(embeddings) != len(metadata):
        raise ValueError("Index embeddings and metadata are not aligned")
    if "model" not in config:
        raise ValueError("Index config does not record its CLAP model")
    return embeddings, metadata, config


def print_results(results: pd.DataFrame) -> None:
    """Render selected metadata as compact terminal-friendly recommendations."""
    print("\nRecommendations:")
    for row in results.itertuples(index=False):
        title = getattr(row, "track_title", "Unknown title")
        artist = getattr(row, "artist_name", "Unknown artist")
        genre = getattr(row, "genre_top", "Unknown genre")
        audio_path = getattr(row, "audio_path", "")
        print(
            f"  {row.rank}. {title} — {artist} [{genre}] "
            f"(similarity {row.relevance_score:.3f})"
        )
        if audio_path:
            print(f"     {audio_path}")


def main() -> None:
    """Run a stateful create/refine/retrieve loop until the user exits."""
    args = parse_args()
    audio_embeddings, metadata, config = load_index(args.index_dir)
    # Read the checkpoint from the index rather than a CLI default. This
    # prevents comparing vectors produced by incompatible CLAP checkpoints.
    text_encoder = ClapTextEncoder(model_id=config["model"], device=args.device)

    current_brief: str | None = None
    shown_track_ids: set[int] = set()
    print("Multimodal Music Search")
    print("Enter an image path, text, or both on each turn.")
    print("Commands: /show, /reset, /quit\n")

    while True:
        try:
            image_input = prompt("Image path (optional): ")
            if image_input in {"/quit", "/exit"}:
                break
            if image_input == "/show":
                print(f"\nCurrent brief: {current_brief or '[none]'}\n")
                continue
            if image_input == "/reset":
                current_brief = None
                shown_track_ids.clear()
                print("\nSession cleared.\n")
                continue

            user_text = prompt("Text (optional): ")
            if user_text in {"/quit", "/exit"}:
                break
            if user_text == "/show":
                print(f"\nCurrent brief: {current_brief or '[none]'}\n")
                continue
            if user_text == "/reset":
                current_brief = None
                shown_track_ids.clear()
                print("\nSession cleared.\n")
                continue
            if image_input is None and user_text is None:
                print("\nProvide an image path, text, or both.\n")
                continue

            image_path = (
                Path(image_input).expanduser().resolve()
                if image_input is not None
                else None
            )
            # Qwen resolves the new image/text against the previous semantic
            # state and returns a complete replacement brief.
            update = update_music_brief(
                current_brief=current_brief,
                image_path=image_path,
                user_text=user_text,
            )
            current_brief = update["updated_brief"]
            print(f"\nOperation: {update['operation']}")
            print(f"Music brief: {current_brief}")

            # CLAP maps the natural-language brief into the catalog's audio
            # embedding space; MMR then trades relevance for result variety.
            query_embedding = text_encoder.encode(current_brief)
            results = select_diverse_tracks(
                query_embedding,
                audio_embeddings,
                metadata,
                k=args.k,
                candidate_pool=args.candidate_pool,
                mmr_lambda=args.mmr_lambda,
                exclude_track_ids=shown_track_ids,
                max_per_artist=args.max_per_artist or None,
                max_per_genre=args.max_per_genre or None,
            )
            # Excluding shown IDs makes a refinement visibly produce new
            # options instead of returning the identical top five.
            shown_track_ids.update(int(track_id) for track_id in results["track_id"])
            print_results(results)
            print()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        except Exception as error:
            print(f"\nError: {error}\n")

    print("Goodbye.")


if __name__ == "__main__":
    main()
