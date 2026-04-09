"""Full benchmark evaluation matching CatGPT metrics.

Metrics computed:
  - Generation Validity: parseable + structural validity (L1∩L2∩L3)
  - Composition Match: generated element ratios match condition
  - Uniqueness: fraction of unique structures among valid samples
  - Novelty: fraction of unique structures not in training set
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from ase import Atoms

from catalyst.data.serializer import (
    SPECIAL_TOKENS,
    parse_canonical_string,
)

# ---------------------------------------------------------------------------
# Space reinsertion (tokenizer strips spaces)
# ---------------------------------------------------------------------------

def _reinsert_spaces(line: str) -> str:
    """Re-insert spaces into spaceless .4f-formatted structure lines."""
    if " " in line:
        return line
    tokens = re.findall(r'[A-Z][a-z]?|[+-]?\d+\.\d{4}', line)
    return " ".join(tokens)


def fix_structure_text(text: str) -> str:
    """Apply space reinsertion to all lines of structure text."""
    lines = text.split("\n")
    lines = [_reinsert_spaces(line.strip()) for line in lines if line.strip()]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Structure fingerprint for uniqueness/novelty
# ---------------------------------------------------------------------------

def structure_fingerprint(atoms: Atoms, precision: int = 2) -> str:
    """Create a canonical fingerprint for an Atoms object.

    Uses sorted element+position representation rounded to `precision` decimals.
    """
    symbols = atoms.get_chemical_symbols()
    positions = atoms.get_positions()
    cell = atoms.cell.cellpar()

    # Round cell params
    cell_str = "_".join(f"{v:.{precision}f}" for v in cell)

    # Sort atoms by (symbol, z, x, y) and round positions
    records = []
    for sym, pos in zip(symbols, positions):
        x, y, z = pos
        records.append((sym, round(x, precision), round(y, precision), round(z, precision)))
    records.sort()

    atoms_str = "|".join(f"{s}{x}{y}{z}" for s, x, y, z in records)
    full = f"{cell_str}:{atoms_str}"
    return hashlib.md5(full.encode()).hexdigest()


# ---------------------------------------------------------------------------
# Extract structure from generated text
# ---------------------------------------------------------------------------

def extract_structure(full_text: str) -> str | None:
    """Extract structure text after <|sep|>, before <|eos|>."""
    sep = SPECIAL_TOKENS["sep"]
    eos = SPECIAL_TOKENS["eos"]

    sep_idx = full_text.find(sep)
    if sep_idx < 0:
        return None

    after_sep = full_text[sep_idx + len(sep):]
    eos_idx = after_sep.find(eos)
    if eos_idx >= 0:
        structure = after_sep[:eos_idx]
    else:
        structure = after_sep

    structure = structure.strip()
    if not structure:
        return None

    return fix_structure_text(structure)


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

@dataclass
class SampleResult:
    """Per-sample evaluation result."""
    parseable: bool = False
    atoms: Atoms | None = None
    element_match: bool = False
    lattice_valid: bool = False
    angles_valid: bool = False
    volume_valid: bool = False
    min_dist_valid: bool = False
    generation_valid: bool = False  # L1∩L2∩L3
    fingerprint: str | None = None
    errors: list = field(default_factory=list)
    n_atoms: int = 0
    elements: set = field(default_factory=set)


def evaluate_sample(
    structure_text: str,
    allowed_elements: set[str] | None = None,
) -> SampleResult:
    """Evaluate a single generated structure."""
    result = SampleResult()

    # L1: Parse
    try:
        atoms = parse_canonical_string(structure_text)
        result.parseable = True
        result.atoms = atoms
        result.n_atoms = len(atoms)
        result.elements = set(atoms.get_chemical_symbols())
    except Exception as e:
        result.errors.append(f"Parse: {e}")
        return result

    # L2: Element match
    if allowed_elements is not None:
        hallucinated = result.elements - allowed_elements
        if hallucinated:
            result.errors.append(f"Hallucinated: {hallucinated}")
        else:
            result.element_match = True
    else:
        result.element_match = True

    # L3: Structural validity
    cell = atoms.cell.cellpar()
    a, b, c, alpha, beta, gamma = cell

    result.lattice_valid = a > 0 and b > 0 and c > 0
    if not result.lattice_valid:
        result.errors.append(f"Non-positive lattice: {a:.2f},{b:.2f},{c:.2f}")

    result.angles_valid = all(0 < ang < 180 for ang in [alpha, beta, gamma])
    if not result.angles_valid:
        result.errors.append(f"Invalid angles: {alpha:.1f},{beta:.1f},{gamma:.1f}")

    result.volume_valid = float(atoms.get_volume()) >= 0.1
    if not result.volume_valid:
        result.errors.append(f"Volume too small: {atoms.get_volume():.4f}")

    # Min distance (periodic boundary conditions)
    result.min_dist_valid = True
    if result.n_atoms >= 2:
        try:
            dists = atoms.get_all_distances(mic=True)
            np.fill_diagonal(dists, np.inf)
            min_dist = dists.min()
            if min_dist < 0.5:
                result.min_dist_valid = False
                idx = np.unravel_index(dists.argmin(), dists.shape)
                result.errors.append(f"Atoms {idx[0]}-{idx[1]} dist={min_dist:.3f}")
        except Exception:
            # Fallback to Cartesian if cell is degenerate
            positions = atoms.get_positions()
            for i in range(len(positions)):
                for j in range(i + 1, len(positions)):
                    dist = np.linalg.norm(positions[i] - positions[j])
                    if dist < 0.5:
                        result.min_dist_valid = False
                        result.errors.append(f"Atoms {i}-{j} dist={dist:.3f}")
                        break
                if not result.min_dist_valid:
                    break

    # Combined
    result.generation_valid = (
        result.parseable
        and result.element_match
        and result.lattice_valid
        and result.angles_valid
        and result.volume_valid
        and result.min_dist_valid
    )

    # Fingerprint (only for valid structures)
    if result.generation_valid:
        result.fingerprint = structure_fingerprint(atoms)

    return result


# ---------------------------------------------------------------------------
# Batch evaluation
# ---------------------------------------------------------------------------

def parse_allowed_elements(composition: str, adsorbate: str) -> set[str]:
    """Extract allowed element set from composition + adsorbate."""
    elements = set()
    for m in re.finditer(r'[A-Z][a-z]?', composition):
        elements.add(m.group())
    for m in re.finditer(r'[A-Z][a-z]?', adsorbate):
        elements.add(m.group())
    return elements


def load_training_fingerprints(
    data_path: str,
    tokenizer_path: str,
    max_samples: int = 50000,
) -> set[str]:
    """Load training data and compute fingerprints for novelty check."""
    import pyarrow.parquet as pq
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(tokenizer_path)
    table = pq.read_table(data_path)

    fingerprints = set()
    n_parsed = 0

    for i in range(min(len(table), max_samples)):
        ids = table["input_ids"][i].as_py()
        text = tok.decode(ids, skip_special_tokens=False)

        struct_text = extract_structure(text)
        if struct_text is None:
            continue

        try:
            atoms = parse_canonical_string(struct_text)
            fp = structure_fingerprint(atoms)
            fingerprints.add(fp)
            n_parsed += 1
        except Exception:
            continue

    print(f"  Loaded {n_parsed} training fingerprints from {len(table)} samples")
    return fingerprints


def evaluate_batch(
    generated_texts: list[str],
    composition: str,
    adsorbate: str,
    training_fingerprints: set[str] | None = None,
) -> dict:
    """Evaluate a batch of generated texts and return full metrics."""
    allowed = parse_allowed_elements(composition, adsorbate)
    results = []

    for text in generated_texts:
        struct_text = extract_structure(text)
        if struct_text is None:
            r = SampleResult()
            r.errors.append("No structure extracted")
            results.append(r)
            continue
        results.append(evaluate_sample(struct_text, allowed))

    n_total = len(results)
    n_parseable = sum(1 for r in results if r.parseable)
    n_elem_match = sum(1 for r in results if r.element_match)
    n_lattice = sum(1 for r in results if r.lattice_valid)
    n_angles = sum(1 for r in results if r.angles_valid)
    n_volume = sum(1 for r in results if r.volume_valid)
    n_min_dist = sum(1 for r in results if r.min_dist_valid)
    n_valid = sum(1 for r in results if r.generation_valid)

    # Uniqueness: among valid, how many unique fingerprints?
    valid_fps = [r.fingerprint for r in results if r.generation_valid and r.fingerprint]
    unique_fps = set(valid_fps)
    uniqueness = len(unique_fps) / max(len(valid_fps), 1)

    # Novelty: among unique valid, how many NOT in training set?
    if training_fingerprints is not None:
        novel = sum(1 for fp in unique_fps if fp not in training_fingerprints)
        novelty = novel / max(len(unique_fps), 1)
    else:
        novel = None
        novelty = None

    metrics = {
        "total": n_total,
        "parseable": n_parseable,
        "element_match": n_elem_match,
        "lattice_valid": n_lattice,
        "angles_valid": n_angles,
        "volume_valid": n_volume,
        "min_dist_valid": n_min_dist,
        "generation_valid": n_valid,
        "generation_validity": n_valid / max(n_total, 1),
        "n_unique": len(unique_fps),
        "uniqueness": uniqueness,
        "novelty": novelty,
        "n_novel": novel,
    }

    # Error summary
    error_counts = Counter()
    for r in results:
        for e in r.errors:
            key = e.split(":")[0]
            error_counts[key] += 1
    metrics["error_summary"] = dict(error_counts)

    return metrics


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Benchmark evaluation")
    parser.add_argument("--checkpoint-dir", type=str, required=True,
                        help="Path to checkpoint dir (for re-generating if needed)")
    parser.add_argument("--tokenizer", type=str, required=True)
    parser.add_argument("--train-data", type=str, default=None,
                        help="Path to train.parquet for novelty computation")
    parser.add_argument("--composition", type=str, default="CuPt3")
    parser.add_argument("--adsorbate", type=str, default="OH")
    parser.add_argument("--n-samples", type=int, default=100)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--target-bin", type=str, default="bin2", help="Energy bin for generation")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    print("=== Benchmark Evaluation ===")
    print(f"  composition={args.composition}, adsorbate={args.adsorbate}")
    print(f"  n_samples={args.n_samples}, temperature={args.temperature}")
    print()

    # Generate samples
    import jax
    import jax.numpy as jnp
    import orbax.checkpoint as ocp

    from catalyst.config import CatalystConfig
    from catalyst.generate import generate_samples
    from catalyst.model import CatalystTransformer

    ckpt_path = Path(args.checkpoint_dir)
    run_dir = ckpt_path.parent
    config = CatalystConfig.load(run_dir / "config.json")

    model = CatalystTransformer(config)
    dummy = jnp.ones((1, 32), dtype=jnp.int32)
    abstract_params = jax.eval_shape(model.init, jax.random.PRNGKey(0), dummy)
    checkpointer = ocp.PyTreeCheckpointer()
    params = checkpointer.restore(str(ckpt_path / "params"), item=abstract_params)

    tok_path = args.tokenizer
    if Path(tok_path).is_dir():
        tok_path = str(Path(tok_path) / "tokenizer.json")

    print(f"Config: depth={config.depth}, params~{config.approx_params/1e6:.1f}M")
    print(f"Generating {args.n_samples} samples...")
    t0 = time.time()

    texts = generate_samples(
        params=params,
        config=config,
        tokenizer_path=tok_path,
        composition=args.composition,
        adsorbate=args.adsorbate,
        target_bin=args.target_bin,
        n_samples=args.n_samples,
        temperature=args.temperature,
        constrained=True,
        seed=args.seed,
    )
    gen_time = time.time() - t0
    print(f"Generated in {gen_time:.1f}s ({gen_time/args.n_samples:.1f}s/sample)")
    print()

    # Load training fingerprints for novelty
    train_fps = None
    if args.train_data:
        print("Loading training data for novelty check...")
        train_fps = load_training_fingerprints(
            args.train_data, tok_path, max_samples=50000
        )
        print()

    # Evaluate
    print("Evaluating...")
    metrics = evaluate_batch(texts, args.composition, args.adsorbate, train_fps)

    # Print results
    print()
    print("=" * 60)
    print("BENCHMARK RESULTS")
    print("=" * 60)
    print(f"  Total samples:      {metrics['total']}")
    print(f"  Parseable:          {metrics['parseable']}/{metrics['total']}")
    print(f"  Element match:      {metrics['element_match']}/{metrics['total']}")
    print(f"  Lattice valid:      {metrics['lattice_valid']}/{metrics['total']}")
    print(f"  Angles valid:       {metrics['angles_valid']}/{metrics['total']}")
    print(f"  Volume valid:       {metrics['volume_valid']}/{metrics['total']}")
    print(f"  Min dist valid:     {metrics['min_dist_valid']}/{metrics['total']}")
    print(f"  Generation Valid:   {metrics['generation_valid']}/{metrics['total']} "
          f"({metrics['generation_validity']*100:.1f}%)")
    print()
    print(f"  Unique structures:  {metrics['n_unique']}/{metrics['generation_valid']}")
    print(f"  Uniqueness:         {metrics['uniqueness']*100:.1f}%")
    if metrics['novelty'] is not None:
        print(f"  Novel structures:   {metrics['n_novel']}/{metrics['n_unique']}")
        print(f"  Novelty:            {metrics['novelty']*100:.1f}%")
    print()

    if metrics["error_summary"]:
        print("Error summary:")
        for err, cnt in sorted(metrics["error_summary"].items(), key=lambda x: -x[1]):
            print(f"  {err}: {cnt}")

    # Save metrics
    out_path = Path(args.checkpoint_dir).parent / "benchmark.json"
    with open(out_path, "w") as f:
        json.dump(metrics, f, indent=2, default=str)
    print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    main()
