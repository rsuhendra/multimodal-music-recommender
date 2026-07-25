#!/usr/bin/env python3
"""Create or update a CLAP-friendly music brief from images and user text.

Qwen acts as the semantic state manager. It converts an initial image/text turn
or a later refinement into one complete standalone brief, which CLAP can embed.
The full conversation is not retained because the previous brief is the compact
state passed into the next turn.
"""

from __future__ import annotations

import argparse
import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

import torch
from huggingface_hub import snapshot_download
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_REPO = "Qwen/Qwen2.5-VL-3B-Instruct"
DEFAULT_MODEL_DIR = PROJECT_ROOT / "models" / "qwen2.5-vl-3b-instruct"
DOWNLOAD_MARKER = ".download_complete"
VALID_OPERATIONS = {"create", "add", "modify", "remove", "reset", "no_change"}

# SYSTEM_PROMPT = """\
# You maintain a concise music-search brief for a music retrieval system.

# Inputs may include a current brief, new user text, and a new image.

# Rules:
# - If there is no current brief, create one from the available input.
# - Preserve existing musical preferences unless the new input contradicts them.
# - Treat fragments, settings, activities, moods, and concepts as added preferences.
# - Treat comparisons such as "slower" or "more electronic" as modifications.
# - Remove or weaken attributes that the user rejects.
# - Reset only when the user clearly asks to start over.
# - User text takes priority over implications from the image.
# - If the new input gives no actionable preference, keep the brief unchanged.
# - Describe only audible musical qualities. Do not describe visible objects.
# - Include useful mood, energy, tempo, style, instrumentation, rhythm, and texture.
# - Do not name artists, songs, or copyrighted works.

# Return only valid JSON with exactly these keys:
# {
#   "operation": "create | add | modify | remove | reset | no_change",
#   "updated_brief": "a complete standalone music description of 20-50 words"
# }
# """

SYSTEM_PROMPT = """\
You convert images and user language into a standalone text query for CLAP
music retrieval. You also maintain that query across sequential turns.

The output is a description of the desired MUSIC, never a description of the
image.

IMAGE INTERPRETATION:
- Silently infer emotional tone, atmosphere, activity, setting, motion, and
  narrative from the image.
- Translate those implications into audible musical attributes.
- Never mention people, clothing, text, objects, vehicles, scenery, colors, or
  other visible content.
- Do not caption or summarize the image.
- Example: an airport departure image with "I'm going away" might imply
  bittersweet, cinematic travel music with forward motion and reflection.

USER TEXT:
- User text has priority over image implications.
- Text may be an instruction, preference, fragment, feeling, situation, or
  personal context. It does not need to be phrased as a command.
- Translate non-musical concepts such as "I'm going away" into an appropriate
  musical mood and atmosphere.

SEQUENTIAL UPDATES:
- If CURRENT MUSIC BRIEF is [none], create a new brief.
- Otherwise, preserve every compatible idea from the current brief.
- Apply the smallest change necessary to satisfy the new input.
- A relative request modifies only the relevant dimension. For example,
  "sadder" should make the current music sadder while preserving its established
  travel, cinematic, stylistic, rhythmic, and instrumental identity.
- New compatible preferences should be added, not used to replace the brief.
- Remove an attribute only when the user rejects it or clearly contradicts it.
- Reset only when the user explicitly asks to start over.
- If nothing actionable is provided, return the current brief unchanged.

MUSIC-BRIEF CONTENT:
- Write one complete, standalone description that can be embedded directly by
  CLAP.
- Use concrete audible terms covering the most relevant mood, energy, tempo,
  genre or style, instrumentation, rhythm, texture, and production character.
- Include only attributes supported by the inputs; do not fill every category
  mechanically.
- Do not mention artists, song titles, copyrighted works, the image, the user,
  or these instructions.
- Use 25-50 words.

Return only valid JSON with exactly these keys:
{
  "operation": "create | add | modify | remove | reset | no_change",
  "updated_brief": "the complete standalone music-retrieval query"
}
"""

def model_is_downloaded(model_path: Path, model_repo: str) -> bool:
    """Check for a completed local snapshot of the requested VLM repository."""
    # The marker is written only after snapshot_download succeeds. Checking a
    # config and weight file also catches a directory that was partially erased.
    marker = model_path / DOWNLOAD_MARKER
    return (
        marker.is_file()
        and marker.read_text(encoding="utf-8").strip() == model_repo
        and (model_path / "config.json").is_file()
        and any(model_path.glob("*.safetensors"))
    )


@lru_cache(maxsize=2)
def load_model(
    model_dir: str | Path = DEFAULT_MODEL_DIR,
    model_repo: str = DEFAULT_MODEL_REPO,
) -> tuple[AutoProcessor, AutoModelForImageTextToText]:
    """Download the VLM if necessary, then load and cache it."""
    model_path = Path(model_dir).expanduser().resolve()
    marker = model_path / DOWNLOAD_MARKER
    if not model_is_downloaded(model_path, model_repo):
        print(f"Downloading {model_repo} to {model_path} ...")
        model_path.mkdir(parents=True, exist_ok=True)
        # snapshot_download resumes existing partial files, which is useful for
        # cluster jobs interrupted while downloading several gigabytes.
        snapshot_download(repo_id=model_repo, local_dir=model_path)
        marker.write_text(f"{model_repo}\n", encoding="utf-8")

    processor = AutoProcessor.from_pretrained(str(model_path))
    model = AutoModelForImageTextToText.from_pretrained(
        str(model_path),
        device_map="auto",
        torch_dtype="auto",
    )
    model.eval()
    return processor, model


def parse_json_response(response: str) -> dict[str, str]:
    """Parse a JSON object, tolerating an accidental Markdown code fence."""
    cleaned = response.strip()
    # Small instruction models occasionally wrap otherwise valid JSON in a
    # Markdown fence despite being told not to.
    fenced = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", cleaned, re.DOTALL)
    if fenced:
        cleaned = fenced.group(1)
    try:
        result = json.loads(cleaned)
    except json.JSONDecodeError as error:
        raise RuntimeError(f"VLM returned invalid JSON:\n{response}") from error

    if not isinstance(result, dict):
        raise RuntimeError(f"VLM returned JSON that is not an object: {result!r}")
    if set(result) != {"operation", "updated_brief"}:
        raise RuntimeError(f"VLM returned unexpected JSON keys: {sorted(result)}")

    operation = result["operation"]
    brief = result["updated_brief"]
    if operation not in VALID_OPERATIONS:
        raise RuntimeError(f"VLM returned invalid operation: {operation!r}")
    if not isinstance(brief, str) or not brief.strip():
        raise RuntimeError("VLM returned an empty updated_brief")
    return {"operation": operation, "updated_brief": brief.strip()}


def update_music_brief(
    *,
    current_brief: str | None = None,
    image_path: str | Path | None = None,
    user_text: str | None = None,
    model_dir: str | Path = DEFAULT_MODEL_DIR,
    model_repo: str = DEFAULT_MODEL_REPO,
    max_new_tokens: int = 128,
) -> dict[str, str]:
    """Create or update the brief and return operation plus updated brief.

    User text and an image are both optional individually, but each turn must
    supply at least one. Text takes precedence through the system prompt.
    """
    current_brief = current_brief.strip() if current_brief else None
    user_text = user_text.strip() if user_text else None
    if image_path is None and user_text is None:
        raise ValueError("Provide image_path, user_text, or both")
    if max_new_tokens < 1:
        raise ValueError("max_new_tokens must be positive")

    processor, model = load_model(model_dir, model_repo)
    # Multimodal chat content is ordered: image first, followed by the explicit
    # state and instruction text that tells Qwen how to interpret it.
    content: list[dict[str, Any]] = []
    image: Image.Image | None = None
    if image_path is not None:
        path = Path(image_path)
        if not path.is_file():
            raise FileNotFoundError(f"Image does not exist: {path}")
        with Image.open(path) as opened_image:
            image = opened_image.convert("RGB")
        content.append({"type": "image", "image": image})

    turn_text = (
        f"CURRENT MUSIC BRIEF:\n{current_brief or '[none]'}\n\n"
        f"NEW USER TEXT:\n{user_text or '[none]'}"
    )
    content.append({"type": "text", "text": turn_text})
    messages = [
        {
            "role": "system",
            "content": [{"type": "text", "text": SYSTEM_PROMPT}],
        },
        {"role": "user", "content": content},
    ]

    # The processor handles both chat tokenization and image preprocessing.
    inputs = processor.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
    ).to(model.device)
    input_length = inputs["input_ids"].shape[1]
    with torch.inference_mode():
        generated_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
        )

    # Generation returns the prompt plus new tokens, so decode only the suffix.
    response = processor.batch_decode(
        generated_ids[:, input_length:],
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )[0]
    return parse_json_response(response)


def image_to_music_description(
    image_path: str | Path,
    *,
    model_dir: str | Path = DEFAULT_MODEL_DIR,
    model_repo: str = DEFAULT_MODEL_REPO,
) -> str:
    """Compatibility wrapper for an initial image-only turn."""
    return update_music_brief(
        image_path=image_path,
        model_dir=model_dir,
        model_repo=model_repo,
    )["updated_brief"]


def parse_args() -> argparse.Namespace:
    """Define the one-turn brief update command-line interface."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path)
    parser.add_argument("--text")
    parser.add_argument("--current-brief")
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--model-repo", default=DEFAULT_MODEL_REPO)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    return parser.parse_args()


def main() -> None:
    """Perform one brief update and print machine-readable JSON."""
    args = parse_args()
    result = update_music_brief(
        current_brief=args.current_brief,
        image_path=args.image,
        user_text=args.text,
        model_dir=args.model_dir,
        model_repo=args.model_repo,
        max_new_tokens=args.max_new_tokens,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
