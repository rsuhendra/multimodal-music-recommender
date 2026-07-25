# Multimodal Music Retrieval

A prototype that turns images and natural-language refinements into a music
search brief, embeds that brief with CLAP, and retrieves diverse tracks from a
precomputed audio catalog.

## Pipeline

1. Download a small, balanced catalog from FMA Small without fetching its
   complete 7.2 GiB archive.
2. Precompute normalized CLAP embeddings for the catalog.
3. Use Qwen2.5-VL-3B-Instruct to create or update a music brief from an image,
   optional text, and the previous brief.
4. Encode the updated brief with CLAP.
5. Retrieve tracks by cosine similarity and diversify them with MMR.

## Setup

```bash
conda create -n music-retrieval python=3.11 -y
conda activate music-retrieval
pip install -r requirements.txt
```

The Qwen model downloads automatically into `models/` on the first VLM run.
Model weights, datasets, audio files, and generated embeddings are excluded
from Git.

## Scripts

### Download a balanced FMA sample

The default command downloads three tracks from each of FMA Small's eight
genres (24 tracks total). It first reads lightweight metadata through the
Hugging Face Dataset Viewer API and then downloads only the chosen audio.

```bash
python scripts/download_fma_sample.py \
  --per-genre 3 \
  --output-dir data/fma_sample \
  --seed 42 \
  --max-per-artist 1
```

This creates `data/fma_sample/audio/`, `data/fma_sample/manifest.csv`, and a
small reproducibility record in `data/fma_sample/sample_config.json`. Rerunning
the same command skips audio files that were already downloaded.

To build the original 800-track catalog, change `--per-genre 3` to
`--per-genre 100`.

### Build a manifest from an existing FMA download

If `fma_small.zip` and the FMA metadata are already available locally, the
original offline sampling path remains supported:

```bash
python scripts/subsample_fma.py \
  /path/to/fma_metadata/tracks.csv \
  --audio-dir /path/to/fma_small \
  --output fma_balanced_800.csv \
  --per-genre 100 \
  --seed 42 \
  --max-per-artist 5
```

### Encode the audio catalog

```bash
python scripts/embed_fma_clap.py \
  data/fma_sample/manifest.csv \
  --output-dir fma_clap_index \
  --batch-size 16 \
  --device cuda \
  --dtype float16
```

### Create or revise the music brief

For a minimal interactive session:

```bash
python scripts/interactive_cli.py --index-dir fma_clap_index
```

Enter a local image path, optional text, or both. The CLI carries the current
brief into the next turn automatically, embeds it with the same CLAP checkpoint
used for the audio catalog, and prints five diversified recommendations. Use
`/show`, `/reset`, or `/quit` at either prompt.

First turn:

```bash
python scripts/update_music_brief.py \
  --image /path/to/image.jpg \
  --text "something peaceful"
```

Later turn:

```bash
python scripts/update_music_brief.py \
  --current-brief "Warm, relaxed acoustic music..." \
  --image /path/to/new-image.jpg \
  --text "make it darker and more electronic"
```

### Select diverse results

```bash
python scripts/select_diverse_music.py \
  --query query_embedding.npy \
  --embeddings fma_clap_index/embeddings.npy \
  --metadata fma_clap_index/metadata.csv \
  --output selected_tracks.csv \
  -k 5 \
  --candidate-pool 50 \
  --mmr-lambda 0.75
```

To encode a brief separately:

```bash
python scripts/embed_text_clap.py \
  "Warm, relaxed acoustic music with gentle percussion" \
  --output query_embedding.npy
```
