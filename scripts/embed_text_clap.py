#!/usr/bin/env python3
"""Encode a music brief with the CLAP text encoder.

The checkpoint must match the one used to build the audio index. CLAP's text
and audio towers are comparable only when they come from the same model.
"""

from __future__ import annotations

import argparse
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoProcessor


DEFAULT_MODEL = "laion/clap-htsat-fused"


class ClapTextEncoder:
    """Reusable CLAP text encoder that keeps model weights in memory."""

    def __init__(
        self,
        model_id: str = DEFAULT_MODEL,
        device: str | None = None,
    ) -> None:
        """Load one CLAP checkpoint onto the requested inference device."""
        self.model_id = model_id
        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is not available")

        # Keep the processor beside the model: its tokenizer is checkpoint
        # specific even though the public interface is generic.
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = AutoModel.from_pretrained(model_id)
        self.model.eval().to(self.device)

    def encode(self, text: str) -> np.ndarray:
        """Return one float32, L2-normalized CLAP text embedding."""
        text = text.strip()
        if not text:
            raise ValueError("Cannot embed empty text")

        inputs = self.processor(
            text=[text],
            return_tensors="pt",
            padding=True,
        )
        inputs = {
            name: tensor.to(self.device, non_blocking=True)
            for name, tensor in inputs.items()
        }
        with torch.inference_mode():
            embedding = self.model.get_text_features(**inputs)
        # Store float32 unit vectors even if model inference used lower
        # precision. Retrieval can then use a stable dot product.
        embedding = F.normalize(embedding.float(), p=2, dim=-1)
        return embedding[0].cpu().numpy().astype(np.float32)


@lru_cache(maxsize=4)
def get_text_encoder(
    model_id: str = DEFAULT_MODEL,
    device: str | None = None,
) -> ClapTextEncoder:
    """Return a cached encoder so sequential turns do not reload CLAP."""
    return ClapTextEncoder(model_id=model_id, device=device)


def embed_music_brief(
    brief: str,
    *,
    model_id: str = DEFAULT_MODEL,
    device: str | None = None,
) -> np.ndarray:
    """Convenience function that reuses a cached CLAP text encoder."""
    return get_text_encoder(model_id, device).encode(brief)


def parse_args() -> argparse.Namespace:
    """Define the standalone text-embedding command-line interface."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("text", help="Music brief to encode")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--device")
    parser.add_argument("--output", type=Path, default=Path("query_embedding.npy"))
    return parser.parse_args()


def main() -> None:
    """Encode one command-line brief and save it as a NumPy vector."""
    args = parse_args()
    embedding = embed_music_brief(
        args.text,
        model_id=args.model,
        device=args.device,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.save(args.output, embedding)
    print(f"Saved embedding {embedding.shape} to {args.output.resolve()}")


if __name__ == "__main__":
    main()
