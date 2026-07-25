"""Unit tests for the selective FMA downloader's schema and sampling logic."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import unittest


SCRIPT_PATH = (
    Path(__file__).resolve().parents[1] / "scripts" / "download_fma_sample.py"
)
SPEC = importlib.util.spec_from_file_location("download_fma_sample", SCRIPT_PATH)
assert SPEC is not None and SPEC.loader is not None
downloader = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(downloader)


class DownloadFmaSampleTests(unittest.TestCase):
    """Exercise the parts that establish downstream manifest compatibility."""

    def test_decode_genre_accepts_label_ids_and_strings(self) -> None:
        names = list(downloader.EXPECTED_GENRES)
        self.assertEqual(downloader.decode_genre(0, names), "Electronic")
        self.assertEqual(downloader.decode_genre("Rock", names), "Rock")

    def test_audio_url_accepts_common_viewer_shapes(self) -> None:
        url = "https://example.test/track.mp3"
        self.assertEqual(downloader.audio_url({"src": url}), url)
        self.assertEqual(
            downloader.audio_url([{"src": url, "type": "audio/mpeg"}]), url
        )

    def test_balanced_selection_is_reproducible_and_artist_capped(self) -> None:
        rows = []
        track_id = 1
        for genre in downloader.EXPECTED_GENRES:
            for index in range(6):
                rows.append(
                    {
                        "track_id": track_id,
                        "genre_top": genre,
                        "track_title": f"Track {track_id}",
                        "artist_name": f"Artist {index // 2}",
                    }
                )
                track_id += 1

        first = downloader.select_balanced(
            rows, per_genre=2, seed=42, max_per_artist=1
        )
        second = downloader.select_balanced(
            rows, per_genre=2, seed=42, max_per_artist=1
        )

        self.assertEqual(
            [row["track_id"] for row in first],
            [row["track_id"] for row in second],
        )
        self.assertEqual(len(first), 2 * len(downloader.EXPECTED_GENRES))
        for genre in downloader.EXPECTED_GENRES:
            genre_rows = [row for row in first if row["genre_top"] == genre]
            self.assertEqual(len(genre_rows), 2)
            self.assertEqual(len({row["artist_name"] for row in genre_rows}), 2)

    def test_balanced_selection_rejects_missing_genre(self) -> None:
        with self.assertRaisesRegex(ValueError, "missing expected genres"):
            downloader.select_balanced(
                [
                    {
                        "track_id": 1,
                        "genre_top": "Rock",
                        "track_title": "Only Track",
                        "artist_name": "Only Artist",
                    }
                ],
                per_genre=1,
                seed=42,
                max_per_artist=None,
            )


if __name__ == "__main__":
    unittest.main()
