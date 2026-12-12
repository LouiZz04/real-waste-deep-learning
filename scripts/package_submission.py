#!/usr/bin/env python3
"""Package the ENSTA Bretagne SOIA Group 8 project for Moodle submission (<= 1.0 GB).

Usage:
    uv run python scripts/package_submission.py --dry-run
    uv run python scripts/package_submission.py --output submission_groupe8_soia.zip
    uv run python scripts/package_submission.py --no-include-dataset --output submission_code_only.zip
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
import sys
import zipfile

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Moodle strict upload limit: 1.0 GB (use conservative decimal GB = 1,000,000,000 bytes)
MOODLE_LIMIT_BYTES = 1_000_000_000
MOODLE_WARN_BYTES = 920_000_000

CORE_PATHS: tuple[str, ...] = (
    "README.md",
    "pyproject.toml",
    "uv.lock",
    "main.ipynb",
    "app",
    "experiments",
    "scripts",
    "docs",
)

DATASET_DIR_NAME = "realwaste-main"

EXCLUDED_DIR_NAMES: frozenset[str] = frozenset(
    {
        ".venv",
        ".git",
        "__pycache__",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
        ".ipynb_checkpoints",
    }
)

EXCLUDED_FILE_NAMES: frozenset[str] = frozenset(
    {
        "realwaste.zip",
        ".DS_Store",
        "Thumbs.db",
    }
)

EXCLUDED_SUFFIXES: frozenset[str] = frozenset({".pyc", ".pyo", ".pyd"})

# Already-compressed formats: store without re-deflating for speed & zero overhead
PRECOMPRESSED_SUFFIXES: frozenset[str] = frozenset(
    {".jpg", ".jpeg", ".png", ".zip", ".gz", ".npz", ".webp", ".mp4"}
)


def human_size(num_bytes: int) -> str:
    """Format a byte count into a human-readable string (MB / GB)."""
    if num_bytes >= 1_000_000_000:
        return f"{num_bytes / 1_000_000_000:.3f} GB ({num_bytes / (1024**3):.3f} GiB)"
    if num_bytes >= 1_000_000:
        return f"{num_bytes / 1_000_000:.2f} MB ({num_bytes / (1024**2):.2f} MiB)"
    if num_bytes >= 1_000:
        return f"{num_bytes / 1_000:.2f} KB"
    return f"{num_bytes} B"


def is_excluded(rel_path: Path, output_path: Path | None = None) -> bool:
    """Return True if a project-relative path must be excluded from the archive."""
    for part in rel_path.parts:
        if part in EXCLUDED_DIR_NAMES:
            return True
    if rel_path.name in EXCLUDED_FILE_NAMES:
        return True
    if rel_path.suffix.lower() in EXCLUDED_SUFFIXES:
        return True
    if output_path is not None:
        try:
            if (PROJECT_ROOT / rel_path).resolve() == output_path.resolve():
                return True
        except OSError:
            pass
    return False


def collect_files(include_dataset: bool, output_path: Path) -> tuple[list[Path], list[str]]:
    """Collect all project-relative file paths to include in the archive."""
    targets = list(CORE_PATHS)
    if include_dataset:
        targets.append(DATASET_DIR_NAME)

    collected: list[Path] = []
    missing: list[str] = []

    for rel_str in targets:
        abs_target = PROJECT_ROOT / rel_str
        if not abs_target.exists():
            missing.append(rel_str)
            continue
        if abs_target.is_file():
            rel_path = abs_target.relative_to(PROJECT_ROOT)
            if not is_excluded(rel_path, output_path):
                collected.append(rel_path)
        elif abs_target.is_dir():
            for child in sorted(abs_target.rglob("*")):
                if not child.is_file():
                    continue
                rel_path = child.relative_to(PROJECT_ROOT)
                if not is_excluded(rel_path, output_path):
                    collected.append(rel_path)

    return collected, missing


def estimate_compressed_size(files: list[Path]) -> int:
    """Estimate zip compressed size quickly without writing to disk.

    Pre-compressed media (.jpg, .png, .npz) are stored as-is (ratio ~1.0);
    uncompressed files (.py, .md, .json, .pt, .safetensors, .ipynb) use a
    conservative ratio (0.65 for binary weights, 0.35 for text/JSON).
    """
    est_bytes = 0
    zip_entry_overhead = 96  # local + central directory headers approx per entry
    for rel_path in files:
        size = (PROJECT_ROOT / rel_path).stat().st_size
        suffix = rel_path.suffix.lower()
        if suffix in PRECOMPRESSED_SUFFIXES:
            est_bytes += size + zip_entry_overhead
        elif suffix in {".pt", ".safetensors", ".bin"}:
            est_bytes += int(size * 0.85) + zip_entry_overhead
        else:
            est_bytes += int(size * 0.40) + zip_entry_overhead
    return est_bytes


def build_archive(files: list[Path], output_path: Path) -> int:
    """Write the zip archive and return the exact compressed size in bytes."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output_path, mode="w", allowZip64=True) as zf:
        for rel_path in files:
            abs_path = PROJECT_ROOT / rel_path
            compress_type = (
                zipfile.ZIP_STORED
                if rel_path.suffix.lower() in PRECOMPRESSED_SUFFIXES
                else zipfile.ZIP_DEFLATED
            )
            compresslevel = None if compress_type == zipfile.ZIP_STORED else 6
            zf.write(
                abs_path,
                arcname=rel_path.as_posix(),
                compress_type=compress_type,
                compresslevel=compresslevel,
            )
    return output_path.stat().st_size


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Package ENSTA Bretagne SOIA Group 8 project for Moodle submission "
            "(strictly enforces the <= 1.0 GB limit)."
        )
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Inspect files and compute sizes without writing the archive.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "submission_groupe8_soia.zip",
        help="Destination ZIP path (default: ./submission_groupe8_soia.zip).",
    )
    parser.add_argument(
        "--include-dataset",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Include one clean copy of realwaste-main/ (default: --include-dataset).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    output_path = args.output if args.output.is_absolute() else (PROJECT_ROOT / args.output)

    files, missing = collect_files(
        include_dataset=args.include_dataset,
        output_path=output_path,
    )

    if missing:
        print(f"[WARNING] Missing expected paths (skipped): {', '.join(missing)}")

    by_section_bytes: dict[str, int] = defaultdict(int)
    by_section_count: dict[str, int] = defaultdict(int)
    total_uncompressed = 0

    for rel_path in files:
        size = (PROJECT_ROOT / rel_path).stat().st_size
        section = rel_path.parts[0] if len(rel_path.parts) > 1 else "(root files)"
        if section == "experiments" and len(rel_path.parts) > 2 and rel_path.parts[1] == "outputs":
            section = "experiments/outputs"
        by_section_bytes[section] += size
        by_section_count[section] += 1
        total_uncompressed += size

    print("=" * 72)
    print("ENSTA Bretagne SOIA — Groupe 8 · Moodle Submission Packager")
    print("=" * 72)
    print(f"Project root     : {PROJECT_ROOT}")
    print(f"Mode             : {'DRY-RUN (no archive written)' if args.dry_run else 'BUILD ARCHIVE'}")
    print(f"Include dataset  : {args.include_dataset} ({DATASET_DIR_NAME}/)")
    print(f"Target archive   : {output_path}")
    print("-" * 72)
    print(f"{'Section':<24} {'Files':>8} {'Uncompressed Size':>34}")
    print("-" * 72)
    for section in sorted(by_section_bytes):
        print(
            f"{section:<24} {by_section_count[section]:>8d} "
            f"{human_size(by_section_bytes[section]):>34}"
        )
    print("-" * 72)
    print(f"{'TOTAL UNCOMPRESSED':<24} {len(files):>8d} {human_size(total_uncompressed):>34}")

    if args.dry_run:
        compressed_bytes = estimate_compressed_size(files)
        print(f"{'ESTIMATED ZIP SIZE':<24} {'':>8} {human_size(compressed_bytes):>34}")
    else:
        compressed_bytes = build_archive(files, output_path)
        print(f"{'ACTUAL ZIP SIZE':<24} {'':>8} {human_size(compressed_bytes):>34}")

    print("=" * 72)
    print(
        "Strictly excluded: .venv/, .git/, realwaste.zip, __pycache__/, .pytest_cache/, *.pyc"
    )

    if compressed_bytes > MOODLE_LIMIT_BYTES:
        print(
            f"[ERROR] Archive size ({human_size(compressed_bytes)}) exceeds the Moodle "
            f"1.0 GB limit ({human_size(MOODLE_LIMIT_BYTES)}). "
            "Use --no-include-dataset or prune large artifacts.",
            file=sys.stderr,
        )
        return 1

    if compressed_bytes > MOODLE_WARN_BYTES:
        print(
            f"[WARNING] Archive size ({human_size(compressed_bytes)}) is close to the "
            f"Moodle 1.0 GB limit ({human_size(MOODLE_LIMIT_BYTES)})."
        )
    else:
        margin = MOODLE_LIMIT_BYTES - compressed_bytes
        print(
            f"[OK] Fits safely within Moodle 1.0 GB limit "
            f"(margin: {human_size(margin)})."
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
