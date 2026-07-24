#!/usr/bin/env python3
"""Encode an FMA manifest into one normalized CLAP embedding per track.

The manifest row order is preserved in ``metadata.csv`` and ``embeddings.npy``.
This positional alignment is what lets retrieval code map a vector row back to
its track without maintaining a separate vector database.
"""

from __future__ import annotations

import argparse
import json
from contextlib import nullcontext
from pathlib import Path

import librosa
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from tqdm.auto import tqdm
from transformers import AutoModel, AutoProcessor


def parse_args() -> argparse.Namespace:
    """Define the catalog-encoding command-line interface."""
    parser = argparse.ArgumentParser(
        description=(
            "Create CLAP audio embeddings from the manifest produced by "
            "subsample_fma.py."
        )
    )
    parser.add_argument("manifest", type=Path, help="CSV containing audio_path")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("fma_clap_index"),
        help="Directory for embeddings.npy, metadata.csv, and config.json",
    )
    parser.add_argument(
        "--model",
        default="laion/clap-htsat-fused",
        help="Hugging Face CLAP checkpoint",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Seed controlling CLAP's fusion crop selection",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=16,
        help="Tracks per inference batch",
    )
    parser.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Torch device, for example cuda, cuda:0, or cpu",
    )
    parser.add_argument(
        "--dtype",
        choices=("float32", "float16", "bfloat16"),
        default="float16" if torch.cuda.is_available() else "float32",
        help="Inference dtype; output is always saved as float32",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Encode only the first N tracks, useful for a smoke test",
    )
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    """Fail early for unsupported runtime and numeric configurations."""
    if args.batch_size < 1:
        raise ValueError("--batch-size must be positive")
    if args.limit is not None and args.limit < 1:
        raise ValueError("--limit must be positive")
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but torch.cuda.is_available() is false")
    if args.device == "cpu" and args.dtype == "float16":
        raise ValueError("float16 inference on CPU is unsupported; use float32")


def load_audio(audio_path: str, sampling_rate: int) -> np.ndarray:
    """Decode an audio file as mono float32 at CLAP's expected sample rate."""
    audio, _ = librosa.load(audio_path, sr=sampling_rate, mono=True, dtype=np.float32)
    if audio.size == 0:
        raise ValueError(f"Decoded empty audio file: {audio_path}")
    return audio


def autocast_context(device: torch.device, dtype: torch.dtype):
    """Use mixed precision only where PyTorch supports it reliably."""
    if device.type != "cuda" or dtype == torch.float32:
        return nullcontext()
    return torch.autocast(device_type="cuda", dtype=dtype)


def main() -> None:
    """Validate the manifest, batch-encode tracks, and write the index."""
    args = parse_args()
    validate_args(args)

    metadata = pd.read_csv(args.manifest)
    required = {"track_id", "audio_path"}
    missing = required - set(metadata.columns)
    if missing:
        raise ValueError(f"Manifest is missing columns: {sorted(missing)}")
    if metadata.empty:
        raise ValueError("Manifest contains no tracks")
    if metadata["track_id"].duplicated().any():
        duplicates = metadata.loc[
            metadata["track_id"].duplicated(), "track_id"
        ].tolist()
        raise ValueError(f"Manifest has duplicate track IDs: {duplicates[:10]}")
    if args.limit is not None:
        metadata = metadata.head(args.limit).copy()

    missing_audio = [
        path for path in map(Path, metadata["audio_path"]) if not path.is_file()
    ]
    if missing_audio:
        preview = "\n".join(str(path) for path in missing_audio[:10])
        raise FileNotFoundError(
            f"{len(missing_audio)} audio files are missing. First files:\n{preview}"
        )

    device = torch.device(args.device)
    dtype = {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }[args.dtype]

    # Loading model and processor from the same checkpoint is essential: the
    # feature extractor parameters must match the audio tower weights.
    processor = AutoProcessor.from_pretrained(args.model)
    model = AutoModel.from_pretrained(args.model)
    model.eval().to(device)
    sampling_rate = int(processor.feature_extractor.sampling_rate)
    # CLAP fusion samples crops from audio longer than its native input window.
    # Seeding makes a rebuilt catalog repeatable for experiments.
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    track_embeddings: list[np.ndarray] = []
    total_batches = (len(metadata) + args.batch_size - 1) // args.batch_size
    batches = range(0, len(metadata), args.batch_size)

    with torch.inference_mode():
        for batch_start in tqdm(batches, total=total_batches, desc="Encoding tracks"):
            batch = metadata.iloc[batch_start : batch_start + args.batch_size]
            audio_batch = [
                load_audio(str(audio_path), sampling_rate)
                for audio_path in batch["audio_path"]
            ]

            # "fusion" lets CLAP summarize the full 30-second FMA track through
            # its built-in long-audio strategy instead of manual windowing.
            inputs = processor(
                audio=audio_batch,
                sampling_rate=sampling_rate,
                return_tensors="pt",
                padding=True,
                truncation="fusion",
            )
            inputs = {
                name: tensor.to(device, non_blocking=True)
                for name, tensor in inputs.items()
            }
            with autocast_context(device, dtype):
                batch_embeddings = model.get_audio_features(**inputs)

            # Unit vectors turn the later dot product into cosine similarity.
            batch_embeddings = F.normalize(
                batch_embeddings.float(), p=2, dim=-1
            )
            track_embeddings.append(batch_embeddings.cpu().numpy())

    embeddings = np.concatenate(track_embeddings, axis=0).astype(np.float32)
    if embeddings.shape[0] != len(metadata):
        raise RuntimeError("Embedding and metadata row counts do not match")
    if not np.isfinite(embeddings).all():
        raise RuntimeError("Embeddings contain NaN or infinite values")

    # These three files form one index. Their row order and model identifier
    # must remain unchanged when copied to another machine.
    args.output_dir.mkdir(parents=True, exist_ok=True)
    np.save(args.output_dir / "embeddings.npy", embeddings)
    metadata.to_csv(args.output_dir / "metadata.csv", index=False)
    config = {
        "model": args.model,
        "sampling_rate": sampling_rate,
        "long_audio_strategy": "fusion",
        "seed": args.seed,
        "embedding_shape": list(embeddings.shape),
        "normalized": True,
        "dtype_on_disk": "float32",
    }
    (args.output_dir / "config.json").write_text(
        json.dumps(config, indent=2) + "\n", encoding="utf-8"
    )

    print(f"Saved {embeddings.shape} embeddings to {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
