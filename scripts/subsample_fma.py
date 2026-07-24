#!/usr/bin/env python3
"""Create a balanced, reproducible manifest from the FMA dataset.

FMA's tracks.csv has a two-row header. This script selects N tracks from each
top-level genre in the requested subset and writes a flat CSV manifest. Audio
can optionally be symlinked or copied into a smaller directory.
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import numpy as np
import pandas as pd


def parse_args() -> argparse.Namespace:
    """Define balanced-sampling and optional audio-materialization arguments."""
    parser = argparse.ArgumentParser(
        description="Sample an equal number of FMA tracks per top-level genre."
    )
    parser.add_argument("tracks_csv", type=Path, help="Path to fma_metadata/tracks.csv")
    parser.add_argument(
        "--audio-dir",
        type=Path,
        help="Root of the audio subset, such as fma_small (needed for --materialize)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("fma_balanced_800.csv"),
        help="Output manifest path (default: fma_balanced_800.csv)",
    )
    parser.add_argument("--subset", default="small", help="FMA subset to use")
    parser.add_argument("--per-genre", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--max-per-artist",
        type=int,
        default=None,
        help="Optional cap on selected tracks from any one artist",
    )
    parser.add_argument(
        "--materialize",
        choices=("none", "symlink", "copy"),
        default="none",
        help="Optionally create a directory containing the selected audio",
    )
    parser.add_argument(
        "--materialized-dir",
        type=Path,
        default=Path("fma_balanced_800_audio"),
        help="Destination used by --materialize",
    )
    return parser.parse_args()


def fma_audio_path(audio_dir: Path, track_id: int) -> Path:
    """Return FMA's standard audio path: ROOT/000/000002.mp3."""
    track_name = f"{track_id:06d}"
    return audio_dir / track_name[:3] / f"{track_name}.mp3"


def select_with_artist_cap(
    group: pd.DataFrame,
    count: int,
    rng: np.random.Generator,
    max_per_artist: int | None,
) -> pd.DataFrame:
    """Randomly select rows while optionally limiting each artist's presence."""
    # A permutation from the seeded generator makes the sample both random and
    # reproducible. We do not use DataFrame.sample's separate RNG state.
    shuffled = group.iloc[rng.permutation(len(group))]
    if max_per_artist is None:
        return shuffled.head(count)

    selected_indices: list[int] = []
    artist_counts: dict[str, int] = {}
    for index, row in shuffled.iterrows():
        artist = str(row["artist_name"])
        if artist_counts.get(artist, 0) >= max_per_artist:
            continue
        selected_indices.append(index)
        artist_counts[artist] = artist_counts.get(artist, 0) + 1
        if len(selected_indices) == count:
            break
    return group.loc[selected_indices]


def main() -> None:
    """Read FMA metadata, sample each genre, and write a flat manifest."""
    args = parse_args()
    if args.per_genre < 1:
        raise ValueError("--per-genre must be positive")
    if args.max_per_artist is not None and args.max_per_artist < 1:
        raise ValueError("--max-per-artist must be positive")
    if args.materialize != "none" and args.audio_dir is None:
        raise ValueError("--audio-dir is required when --materialize is used")

    # FMA uses a two-level CSV header such as ("track", "genre_top").
    tracks = pd.read_csv(args.tracks_csv, index_col=0, header=[0, 1])
    required = [
        ("set", "subset"),
        ("track", "genre_top"),
        ("track", "title"),
        ("artist", "name"),
    ]
    missing = [column for column in required if column not in tracks.columns]
    if missing:
        raise ValueError(f"Missing expected tracks.csv columns: {missing}")

    candidates = pd.DataFrame(
        {
            "track_id": tracks.index.astype(int),
            "genre_top": tracks[("track", "genre_top")],
            "track_title": tracks[("track", "title")],
            "artist_name": tracks[("artist", "name")],
            "subset": tracks[("set", "subset")],
        }
    )
    candidates = candidates[
        (candidates["subset"] == args.subset) & candidates["genre_top"].notna()
    ].copy()

    # FMA Small is expected to expose exactly eight top-level genre groups.
    # Refusing unexpected layouts avoids silently producing an unbalanced set.
    genre_counts = candidates.groupby("genre_top").size().sort_index()
    genres = genre_counts.index.tolist()
    if len(genres) != 8:
        raise ValueError(
            f"Expected 8 top-level genres in subset {args.subset!r}, found "
            f"{len(genres)}: {genres}"
        )

    too_small = genre_counts[genre_counts < args.per_genre]
    if not too_small.empty:
        raise ValueError(
            "Not enough candidates for: "
            + ", ".join(f"{genre} ({count})" for genre, count in too_small.items())
        )

    rng = np.random.default_rng(args.seed)
    selected_groups = []
    for genre in genres:
        group = candidates[candidates["genre_top"] == genre]
        selected = select_with_artist_cap(
            group, args.per_genre, rng, args.max_per_artist
        )
        if len(selected) < args.per_genre:
            raise ValueError(
                f"Artist cap left only {len(selected)} usable tracks for {genre}; "
                "increase --max-per-artist or omit it"
            )
        selected_groups.append(selected)

    # Stable output ordering makes manifests easy to diff even though selection
    # within each genre was randomized.
    result = pd.concat(selected_groups, ignore_index=True)
    result = result.sort_values(["genre_top", "track_id"]).reset_index(drop=True)

    if args.audio_dir is not None:
        result["audio_path"] = [
            str(fma_audio_path(args.audio_dir.resolve(), track_id))
            for track_id in result["track_id"]
        ]
        missing_audio = [
            path for path in map(Path, result["audio_path"]) if not path.is_file()
        ]
        if missing_audio:
            preview = "\n".join(str(path) for path in missing_audio[:10])
            raise FileNotFoundError(
                f"{len(missing_audio)} selected audio files are missing. First files:\n"
                f"{preview}"
            )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.output, index=False)

    # Materialization is optional because the manifest alone is sufficient for
    # embedding. Symlinks avoid duplicating several gigabytes on one machine.
    if args.materialize != "none":
        destination_root = args.materialized_dir.resolve()
        destination_root.mkdir(parents=True, exist_ok=True)
        for row in result.itertuples(index=False):
            source = Path(row.audio_path)
            genre_dir = destination_root / row.genre_top.replace("/", "_")
            genre_dir.mkdir(parents=True, exist_ok=True)
            destination = genre_dir / source.name
            if destination.exists() or destination.is_symlink():
                raise FileExistsError(f"Refusing to overwrite {destination}")
            if args.materialize == "symlink":
                destination.symlink_to(source)
            else:
                shutil.copy2(source, destination)

    print(f"Wrote {len(result)} tracks to {args.output.resolve()}")
    print(result.groupby("genre_top").size().to_string())


if __name__ == "__main__":
    main()
