"""Download google/functiongemma-270m-it into the repo models/ folder."""

from __future__ import annotations

import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LOCAL_DIR = REPO_ROOT / "models" / "functiongemma-270m-it"
MODEL_ID = os.environ.get("FUNCTIONGEMMA_MODEL_ID", "google/functiongemma-270m-it")


def main() -> int:
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if not token:
        print(
            "Missing HF_TOKEN. Steps:\n"
            "  1. Accept the license: https://huggingface.co/google/functiongemma-270m-it\n"
            "  2. Create a token: https://huggingface.co/settings/tokens\n"
            "  3. set HF_TOKEN=hf_...  (PowerShell) then re-run this script\n"
            "     Or: .venv\\Scripts\\python.exe -m huggingface_hub.cli login",
            file=sys.stderr,
        )
        return 1

    os.environ.setdefault("HF_HOME", str(REPO_ROOT / ".cache" / "huggingface"))

    from huggingface_hub import snapshot_download

    local_dir = Path(os.environ.get("FUNCTIONGEMMA_MODEL_PATH", DEFAULT_LOCAL_DIR))
    local_dir.parent.mkdir(parents=True, exist_ok=True)

    print(f"Downloading {MODEL_ID} -> {local_dir}")
    path = snapshot_download(
        repo_id=MODEL_ID,
        local_dir=str(local_dir),
        token=token,
    )
    print(f"Done: {path}")
    print(f"Set FUNCTIONGEMMA_MODEL_PATH={local_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
