"""Prepare pinned OPT tokenizer files, with an opt-in GPU checkpoint download."""

import argparse
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODEL = "facebook/opt-1.3b"
REVISION = "3f5c25d0bc631cb57ac65913f76e22c2dfb61d62"
TOKENIZER_FILES = ["merges.txt", "vocab.json", "tokenizer_config.json", "special_tokens_map.json", "config.json"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", action="store_true", help="Also download the GPU PyTorch checkpoint.")
    args = parser.parse_args()
    files = TOKENIZER_FILES + (["generation_config.json", "pytorch_model.bin"] if args.weights else [])
    cache = ROOT / "_model_cache"
    os.environ["HF_HOME"] = str(cache)
    os.environ["HF_XET_CACHE"] = str(cache / "xet")
    from huggingface_hub import snapshot_download

    snapshot = snapshot_download(
        repo_id=MODEL, revision=REVISION, allow_patterns=files, cache_dir=cache / "hub",
    )

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(snapshot, use_fast=True, local_files_only=True)
    destination = ROOT / "assets" / "opt_tokenizer"
    tokenizer.save_pretrained(destination)
    print(f"Tokenizer: {destination}")
    if args.weights:
        print(f"GPU checkpoint: {snapshot}")


if __name__ == "__main__":
    main()
