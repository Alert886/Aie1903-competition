"""Download only the pinned public v2 regression checkpoint and its attribution."""

import hashlib
import json
from pathlib import Path

from huggingface_hub import hf_hub_download


HERE = Path(__file__).resolve().parent


def main():
    expected = json.loads((HERE/"checkpoint.json").read_text(encoding="utf-8"))
    for item in expected["files"]:
        path = Path(hf_hub_download(expected["repo"], item["file"], revision=expected["revision"],
                                   local_dir=HERE/"weights", token=False))
        assert path.stat().st_size == item["bytes"]
        assert hashlib.sha256(path.read_bytes()).hexdigest() == item["sha256"]
    print("Pinned public v2 weights verified")


if __name__ == "__main__":
    main()
