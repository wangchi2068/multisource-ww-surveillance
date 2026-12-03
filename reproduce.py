#!/usr/bin/env python3
"""
End-to-end reproducibility entry point for `multisource-ww-surveillance`.

Steps executed:
  1. Verify SHA-256 checksums of all staged datasets against `data/data_manifest.json`.
  2. Run the strict causality, Dual-Bank, and multi-pathogen unit test suite (`tests/test_multisource.py`).
  3. Run the full 4-suite formal experiment pipeline (`experiments/run_all_experiments.py`).
  4. Verify JSON integrity (zero NaN/Inf), figure/table integrity, and manuscript consistency (`code/verify_paper_numbers.py`).
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))


def verify_manifest() -> None:
    manifest_path = os.path.join(ROOT, "data", "data_manifest.json")
    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest = json.load(f)
    datasets = manifest.get("datasets", {})
    if not datasets:
        raise RuntimeError("data_manifest.json contains no datasets.")
    for name, info in datasets.items():
        rel_path = info["file"]
        expected = info["sha256"].lower()
        abs_path = os.path.join(ROOT, rel_path)
        if not os.path.isfile(abs_path):
            raise FileNotFoundError(f"Missing dataset file: {abs_path}")
        h = hashlib.sha256()
        with open(abs_path, "rb") as df:
            while True:
                chunk = df.read(1 << 20)
                if not chunk:
                    break
                h.update(chunk)
        actual = h.hexdigest().lower()
        if actual != expected:
            raise RuntimeError(f"SHA-256 mismatch for {name} ({rel_path}): expected {expected}, got {actual}")
        print(f"  [SHA-256 OK] {name}: {actual}")


def run_step(label: str, cmd: list[str]) -> None:
    print(f"\n=== {label} ===", flush=True)
    res = subprocess.run(cmd, cwd=ROOT)
    if res.returncode != 0:
        raise RuntimeError(f"{label} failed with exit code {res.returncode}")


def main() -> None:
    skip_exp = "--skip-experiments" in sys.argv
    print("=== Step 1: Data Integrity (SHA-256 Manifest Verification) ===", flush=True)
    verify_manifest()
    run_step("Step 2: Causality & Dual-Bank Unit Tests", [sys.executable, "-B", "tests/test_multisource.py"])
    if not skip_exp:
        run_step("Step 3: Full 4-Suite Formal Experiments", [sys.executable, "-B", "experiments/run_all_experiments.py"])
    else:
        print("\n=== Step 3: Skipped experiments (--skip-experiments) ===", flush=True)
    run_step("Step 4: Paper Numbers & Artifact Consistency Audit", [sys.executable, "-B", "code/verify_paper_numbers.py"])
    print("\nALL REPRODUCIBILITY CHECKS PASSED.", flush=True)


if __name__ == "__main__":
    main()
