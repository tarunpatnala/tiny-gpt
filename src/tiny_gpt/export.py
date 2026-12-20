"""Package the best checkpoint for serving: weights, tokenizer and checksums."""

import hashlib
import json
import shutil

import torch
from safetensors.torch import save_file

from .config import BUNDLE, CHECKPOINT, DATA


def main() -> None:
    state = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
    BUNDLE.mkdir(parents=True, exist_ok=True)
    # safetensors holds numbers only. Unlike a pickle file, loading it cannot run code.
    save_file(
        {name: w.contiguous() for name, w in state["model"].items()}, BUNDLE / "model.safetensors"
    )
    shutil.copy(DATA / "tokenizer.json", BUNDLE / "tokenizer.json")
    sums = {
        name: hashlib.sha256((BUNDLE / name).read_bytes()).hexdigest()
        for name in ("model.safetensors", "tokenizer.json")
    }
    manifest = {"model": state["config"], "sha256": sums}
    (BUNDLE / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"bundle written, version {sums['model.safetensors'][:12]}")


if __name__ == "__main__":
    main()
