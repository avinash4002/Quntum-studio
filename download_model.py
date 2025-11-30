from __future__ import annotations

import argparse
from pathlib import Path

from huggingface_hub import snapshot_download


def download_model(destination: Path, repo_id: str) -> None:
    destination = destination.expanduser().resolve()
    print(f"Downloading '{repo_id}' into {destination} ...")
    snapshot_download(
        repo_id=repo_id,
        local_dir=str(destination),
        local_dir_use_symlinks=False,
        resume_download=True,
    )
    print("Done.")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download a Hugging Face model snapshot for offline use."
    )
    parser.add_argument(
        "--repo",
        default="distilgpt2",
        help="Model repo id on Hugging Face Hub (default: distilgpt2)",
    )
    parser.add_argument(
        "--dest",
        default="models/distilgpt2",
        help="Destination folder for the snapshot (default: models/distilgpt2)",
    )
    args = parser.parse_args()
    download_model(Path(args.dest), args.repo)


if __name__ == "__main__":
    main()


