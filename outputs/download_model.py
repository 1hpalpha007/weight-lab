"""Fetch the pinned, original, unquantized checkpoint into the local cache."""
from pathlib import Path
import os
ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("HF_HOME", str(ROOT / "work/huggingface"))
from huggingface_hub import snapshot_download
print(snapshot_download("Qwen/Qwen3-0.6B", revision="c1899de289a04d12100db370d81485cdf75e47ca", allow_patterns=["*.json", "*.safetensors", "*.txt", "*.jinja", "*.model"]))
