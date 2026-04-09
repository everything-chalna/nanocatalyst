"""Pipeline: OC20 S2EF extxyz → canonical text samples → Parquet.

Usage:
    python -m catalyst.data.make_dataset \
        --src /path/to/s2ef_train_200K/s2ef_train_200K \
        --dst /path/to/output \
        --n-bins 5
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from ase import Atoms
from ase.io import read as ase_read

from catalyst.data.serializer import (
    assemble_sample,
    atoms_to_augmented_string,
    atoms_to_canonical_string,
    build_condition_block,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# OC20 extxyz reading
# ---------------------------------------------------------------------------


def _find_extxyz_pairs(src: Path) -> list[tuple[Path, Path]]:
    """Find matching (extxyz, txt) pairs under src.

    OC20 S2EF stores data as numbered extxyz + txt pairs:
        0.extxyz, 0.txt, 1.extxyz, 1.txt, ...
    """
    extxyz_files = sorted(src.glob("*.extxyz"))
    if not extxyz_files:
        raise FileNotFoundError(f"No .extxyz files found in {src}")

    pairs = []
    for ef in extxyz_files:
        tf = ef.with_suffix(".txt")
        if not tf.exists():
            logger.warning("Missing txt for %s, skipping", ef.name)
            continue
        pairs.append((ef, tf))
    return pairs


def _read_txt_metadata(txt_path: Path) -> list[tuple[str, str, float]]:
    """Read OC20 txt metadata: system_id, frame_number, reference_energy."""
    records = []
    with open(txt_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split(",")
            system_id = parts[0]
            frame = parts[1]
            ref_energy = float(parts[2])
            records.append((system_id, frame, ref_energy))
    return records


def _iter_structures(
    pairs: list[tuple[Path, Path]],
) -> list[tuple[Atoms, np.ndarray, float]]:
    """Iterate over all structures from extxyz+txt pairs.

    Returns list of (atoms, tags, energy) tuples.
    The energy used is the DFT total energy from the extxyz (atoms.info['energy']),
    not the reference energy from the txt file.
    """
    results = []
    for extxyz_path, txt_path in pairs:
        logger.info("Reading %s ...", extxyz_path.name)
        frames = ase_read(str(extxyz_path), index=":", format="extxyz")
        metadata = _read_txt_metadata(txt_path)

        if len(frames) != len(metadata):
            logger.warning(
                "%s: frame count %d != txt lines %d, using min",
                extxyz_path.name,
                len(frames),
                len(metadata),
            )

        n = min(len(frames), len(metadata))
        for i in range(n):
            atoms = frames[i]
            tags = atoms.get_tags()
            # Energy is stored in the calculator (SinglePointCalculator)
            # by ASE's extxyz reader, not in atoms.info.
            if atoms.calc is not None and "energy" in atoms.calc.results:
                energy = float(atoms.calc.results["energy"])
            elif atoms.calc is not None and "free_energy" in atoms.calc.results:
                energy = float(atoms.calc.results["free_energy"])
            else:
                energy = atoms.info.get(
                    "energy", atoms.info.get("free_energy", 0.0)
                )
            results.append((atoms, tags, float(energy)))

        logger.info("  → %d structures", n)

    return results


# ---------------------------------------------------------------------------
# Bin edge computation
# ---------------------------------------------------------------------------


def compute_bin_edges(energies: np.ndarray, n_bins: int) -> np.ndarray:
    """Compute bin edges from energy distribution using quantiles.

    Returns array of length (n_bins + 1).
    """
    quantiles = np.linspace(0, 100, n_bins + 1)
    edges = np.percentile(energies, quantiles)
    return edges


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------


def run_pipeline(
    src: Path,
    dst: Path,
    n_bins: int = 5,
    val_frac: float = 0.05,
    test_frac: float = 0.05,
    seed: int = 42,
    max_samples: int | None = None,
    n_augment: int = 0,
) -> None:
    """Full pipeline: read extxyz → serialize → write parquet + manifest.

    Args:
        max_samples: If set, limit the number of structures to process.
        n_augment: Number of augmented copies per sample (slab atom shuffle).
            0 means no augmentation (canonical only).
    """
    dst.mkdir(parents=True, exist_ok=True)

    # 1. Find extxyz+txt pairs
    pairs = _find_extxyz_pairs(src)
    logger.info("Found %d extxyz+txt pair(s) under %s", len(pairs), src)

    # 2. Read all structures
    all_data = _iter_structures(pairs)
    logger.info("Total structures: %d", len(all_data))
    if not all_data:
        raise ValueError("No structures found")

    # Apply max_samples limit
    if max_samples is not None and max_samples < len(all_data):
        logger.info("Limiting to %d samples (from %d)", max_samples, len(all_data))
        all_data = all_data[:max_samples]

    # 3. Compute energy bin edges (from total energies)
    logger.info("Computing energy bin edges (n_bins=%d) ...", n_bins)
    energies = np.array([e for _, _, e in all_data])
    bin_edges = compute_bin_edges(energies, n_bins)
    logger.info("Bin edges: %s", bin_edges)

    # 4. Serialize all structures (canonical + augmented)
    logger.info("Serializing structures (n_augment=%d) ...", n_augment)
    samples: list[str] = []
    char_lengths: list[int] = []
    n_skipped = 0
    aug_rng = np.random.default_rng(seed + 1000)

    for i, (atoms, tags, energy) in enumerate(all_data):
        try:
            condition = build_condition_block(atoms, tags, energy, bin_edges)

            # Canonical sample (always included)
            structure = atoms_to_canonical_string(atoms, tags)
            sample = assemble_sample(condition, structure)
            samples.append(sample)
            char_lengths.append(len(sample))

            # Augmented samples (slab atom shuffle)
            for _ in range(n_augment):
                aug_structure = atoms_to_augmented_string(atoms, tags, rng=aug_rng)
                aug_sample = assemble_sample(condition, aug_structure)
                samples.append(aug_sample)
                char_lengths.append(len(aug_sample))

        except Exception as e:
            logger.warning("Skipping entry %d: %s", i, e)
            n_skipped += 1

        if (i + 1) % 10000 == 0:
            logger.info("  processed %d / %d", i + 1, len(all_data))

    logger.info(
        "Serialized %d samples (%d skipped)", len(samples), n_skipped
    )

    # 5. Train/val/test split
    rng = np.random.default_rng(seed)
    n = len(samples)
    indices = rng.permutation(n)

    n_test = int(n * test_frac)
    n_val = int(n * val_frac)
    n_train = n - n_val - n_test

    splits = {
        "train": indices[:n_train],
        "val": indices[n_train : n_train + n_val],
        "test": indices[n_train + n_val :],
    }

    for split_name, split_idx in splits.items():
        split_samples = [samples[i] for i in split_idx]
        table = pa.table({"text": split_samples})
        out_path = dst / f"{split_name}.parquet"
        pq.write_table(table, out_path)
        logger.info("Wrote %s: %d samples", out_path, len(split_samples))

    # 6. Manifest
    char_lengths_arr = np.array(char_lengths)
    manifest = {
        "n_total": n,
        "n_train": n_train,
        "n_val": n_val,
        "n_test": n_test,
        "n_skipped": n_skipped,
        "n_bins": n_bins,
        "bin_edges": bin_edges.tolist(),
        "char_length_stats": {
            "mean": float(char_lengths_arr.mean()),
            "std": float(char_lengths_arr.std()),
            "min": int(char_lengths_arr.min()),
            "max": int(char_lengths_arr.max()),
            "p50": float(np.percentile(char_lengths_arr, 50)),
            "p95": float(np.percentile(char_lengths_arr, 95)),
            "p99": float(np.percentile(char_lengths_arr, 99)),
        },
        "seed": seed,
    }
    manifest_path = dst / "manifest.json"
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)
    logger.info("Wrote manifest: %s", manifest_path)

    # 7. Print character length histogram
    _print_histogram(char_lengths_arr, dst)


def _print_histogram(lengths: np.ndarray, dst: Path) -> None:
    """Print a simple ASCII histogram of character lengths."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots()
        ax.hist(lengths, bins=50, edgecolor="black")
        ax.set_xlabel("Character length")
        ax.set_ylabel("Count")
        ax.set_title("Sample character length distribution")
        out = dst / "char_length_hist.png"
        fig.savefig(out, dpi=100)
        logger.info("Saved histogram to %s", out)
        plt.close(fig)
    except ImportError:
        pass

    # Always print ASCII summary
    bins = np.linspace(lengths.min(), lengths.max(), 21)
    counts, _ = np.histogram(lengths, bins=bins)
    max_count = counts.max()
    print("\n=== Character Length Distribution ===")
    for i, count in enumerate(counts):
        lo, hi = bins[i], bins[i + 1]
        bar = "#" * int(50 * count / max_count) if max_count > 0 else ""
        print(f"  {lo:7.0f}-{hi:7.0f} | {bar} ({count})")
    print(
        f"  Total: {len(lengths)}, Mean: {lengths.mean():.0f}, "
        f"P95: {np.percentile(lengths, 95):.0f}, "
        f"P99: {np.percentile(lengths, 99):.0f}"
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert OC20 S2EF extxyz to canonical text parquet."
    )
    parser.add_argument(
        "--src",
        type=Path,
        required=True,
        help="Directory containing *.extxyz + *.txt files",
    )
    parser.add_argument(
        "--dst",
        type=Path,
        required=True,
        help="Output directory for parquet files",
    )
    parser.add_argument(
        "--n-bins",
        type=int,
        default=5,
        help="Number of energy bins (default: 5)",
    )
    parser.add_argument(
        "--val-frac",
        type=float,
        default=0.05,
        help="Validation set fraction (default: 0.05)",
    )
    parser.add_argument(
        "--test-frac",
        type=float,
        default=0.05,
        help="Test set fraction (default: 0.05)",
    )
    parser.add_argument(
        "--seed", type=int, default=42, help="Random seed (default: 42)"
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Maximum number of structures to process (default: all)",
    )
    parser.add_argument(
        "--n-augment",
        type=int,
        default=0,
        help="Number of augmented copies per sample via slab shuffle (default: 0)",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )

    run_pipeline(
        src=args.src,
        dst=args.dst,
        n_bins=args.n_bins,
        val_frac=args.val_frac,
        test_frac=args.test_frac,
        seed=args.seed,
        max_samples=args.max_samples,
        n_augment=args.n_augment,
    )


if __name__ == "__main__":
    main()
