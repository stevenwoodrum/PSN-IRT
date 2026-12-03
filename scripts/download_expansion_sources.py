"""Download the three added benchmarks' source tables at the pinned revision and check their hashes.

Reads the 18 files listed in reports/data_expansion_20261114/source_scout.json (LiveAoPSBench,
tau2-bench, SWE-bench-Live) from the Hugging Face dataset repository at the recorded revision
into tmp/data_expansion_20261114/<revision>/, which is where expanded_data.py reads them.
Existing files are kept if their SHA-256 matches; any mismatch stops with an error.
Usage: python download_expansion_sources.py
"""

import hashlib
import json
from pathlib import Path

from huggingface_hub import hf_hub_download

ROOT = Path(__file__).resolve().parents[1]
SCOUT = ROOT / "reports/data_expansion_20261114/source_scout.json"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    scout = json.loads(SCOUT.read_text())
    target = ROOT / "tmp/data_expansion_20261114" / scout["revision"]
    for record in scout["source_files"]:
        path = target / record["path"]
        if not path.exists():
            hf_hub_download(scout["repository"], filename=record["path"], repo_type="dataset",
                            revision=scout["revision"], local_dir=target)
        if sha(path) != record["sha256"]:
            raise RuntimeError(f"Hash mismatch for {record['path']}; delete it and download again.")
        print(f"ok  {record['path']}")
    print(f"All {len(scout['source_files'])} source files match the pinned hashes: {target}")


if __name__ == "__main__":
    main()
