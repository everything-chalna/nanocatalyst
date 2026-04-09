"""Catalyst structure evaluation protocol.

4-level validation for generated catalyst structures:
  Level 1: Parse success rate
  Level 2: Element match rate
  Level 3: Structural validity
  Level 4: Composition match rate

Usage:
    python -m catalyst.eval.validate \
        --input generated_samples.jsonl \
        --output eval_results.json

Input JSONL format (one per line):
    {"text": "...", "composition": "CuPt3", "adsorbate": "OH", "target_bin": "bin2"}
"""

from __future__ import annotations

import argparse
import json
import logging
import re
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from catalyst.data.serializer import SPECIAL_TOKENS, parse_canonical_string

logger = logging.getLogger(__name__)


@dataclass
class SampleResult:
    """Evaluation result for a single sample."""
    sample_id: int
    # Level 1
    parse_ok: bool = False
    parse_error: str = ""
    n_atoms: int = 0
    # Level 2
    elements_found: list[str] = field(default_factory=list)
    elements_expected: list[str] = field(default_factory=list)
    element_match: bool = False
    hallucinated_elements: list[str] = field(default_factory=list)
    # Level 3
    lattice_valid: bool = False
    angles_valid: bool = False
    min_distance: float = 0.0
    distance_valid: bool = False
    structural_valid: bool = False
    # Level 4
    composition_match: bool = False
    composition_error: str = ""


@dataclass
class EvalSummary:
    """Aggregate evaluation summary."""
    total: int = 0
    # Level 1
    parse_ok: int = 0
    parse_rate: float = 0.0
    # Level 2
    element_match: int = 0
    element_match_rate: float = 0.0
    # Level 3
    structural_valid: int = 0
    structural_valid_rate: float = 0.0
    # Level 4
    composition_match: int = 0
    composition_match_rate: float = 0.0
    # Combined (all 4 levels pass)
    fully_valid: int = 0
    validity_rate: float = 0.0


def extract_structure_text(full_text: str) -> str | None:
    """Extract structure portion from generated text."""
    sep = SPECIAL_TOKENS["sep"]
    eos = SPECIAL_TOKENS["eos"]

    # Strategy 1: explicit <|sep|> token
    sep_idx = full_text.find(sep)
    if sep_idx != -1:
        after_sep = full_text[sep_idx + len(sep):].lstrip("\n")
        eos_idx = after_sep.find(eos)
        if eos_idx != -1:
            return after_sep[:eos_idx].strip()
        return after_sep.strip()

    # Strategy 2: find last condition line
    lines = full_text.split("\n")
    struct_start = None
    for i, line in enumerate(lines):
        stripped = line.strip()
        if stripped.startswith("target_bin=") or stripped.startswith("elements="):
            struct_start = i + 1
    if struct_start is not None:
        while struct_start < len(lines) and not lines[struct_start].strip():
            struct_start += 1
        structure = "\n".join(lines[struct_start:])
        eos_idx = structure.find(eos)
        if eos_idx != -1:
            structure = structure[:eos_idx]
        return structure.strip()

    # Strategy 3: find lattice line (6 floats)
    for i, line in enumerate(lines):
        parts = line.strip().split()
        if len(parts) == 6:
            try:
                [float(p) for p in parts]
                structure = "\n".join(lines[i:])
                eos_idx = structure.find(eos)
                if eos_idx != -1:
                    structure = structure[:eos_idx]
                return structure.strip()
            except ValueError:
                continue

    return None


def parse_formula_elements(formula: str) -> Counter:
    """Parse chemical formula into element counts.

    "CuPt3" → Counter({"Cu": 1, "Pt": 3})
    "OH" → Counter({"O": 1, "H": 1})
    """
    counts: Counter = Counter()
    for m in re.finditer(r"([A-Z][a-z]?)(\d*)", formula):
        elem = m.group(1)
        count = int(m.group(2)) if m.group(2) else 1
        if elem:
            counts[elem] += count
    return counts


def evaluate_sample(
    sample_id: int,
    text: str,
    composition: str,
    adsorbate: str,
) -> SampleResult:
    """Run 4-level evaluation on a single generated sample."""
    result = SampleResult(sample_id=sample_id)

    # Parse expected elements from condition
    cond_elements = set()
    for formula in [composition, adsorbate]:
        if formula:
            for m in re.finditer(r"([A-Z][a-z]?)", formula):
                cond_elements.add(m.group(1))
    result.elements_expected = sorted(cond_elements)

    # Extract structure text
    structure_text = extract_structure_text(text)
    if structure_text is None:
        result.parse_error = "No structure found in text"
        return result

    # --- Level 1: Parse ---
    try:
        atoms = parse_canonical_string(structure_text)
        result.parse_ok = True
        result.n_atoms = len(atoms)
    except ValueError as e:
        result.parse_error = str(e)
        return result

    result.elements_found = sorted(set(atoms.get_chemical_symbols()))

    # --- Level 2: Element match ---
    found_set = set(atoms.get_chemical_symbols())
    extra = found_set - cond_elements
    result.hallucinated_elements = sorted(extra)
    result.element_match = len(extra) == 0

    # --- Level 3: Structural validity ---
    cell_params = atoms.cell.cellpar()
    a, b, c, alpha, beta, gamma = cell_params

    result.lattice_valid = a > 0 and b > 0 and c > 0
    result.angles_valid = all(0 < ang < 180 for ang in [alpha, beta, gamma])

    if len(atoms) >= 2:
        try:
            from ase.geometry import get_distances
            _, dist_matrix = get_distances(
                atoms.get_positions(), cell=atoms.cell, pbc=True
            )
            np.fill_diagonal(dist_matrix, np.inf)
            result.min_distance = float(dist_matrix.min())
            result.distance_valid = result.min_distance >= 0.5
        except Exception:
            result.min_distance = 0.0
            result.distance_valid = False
    else:
        result.distance_valid = True
        result.min_distance = float("inf")

    result.structural_valid = (
        result.lattice_valid and result.angles_valid and result.distance_valid
    )

    # --- Level 4: Composition match ---
    # Check if generated slab composition matches condition
    # (adsorbate elements are allowed but slab composition should match)
    if composition:
        expected_counts = parse_formula_elements(composition)
        # Normalize to ratios
        if expected_counts:
            total_expected = sum(expected_counts.values())
            expected_ratios = {
                e: c / total_expected for e, c in expected_counts.items()
            }
            # Count generated atoms (exclude adsorbate elements for slab composition)
            ads_elements = set()
            if adsorbate:
                for m in re.finditer(r"([A-Z][a-z]?)", adsorbate):
                    ads_elements.add(m.group(1))

            slab_symbols = [
                s for s in atoms.get_chemical_symbols()
                if s not in ads_elements or s in expected_counts
            ]
            if slab_symbols:
                gen_counts = Counter(slab_symbols)
                # Only check elements that are in the expected composition
                comp_elements = set(expected_counts.keys())
                gen_comp = {e: gen_counts.get(e, 0) for e in comp_elements}
                total_gen = sum(gen_comp.values())
                if total_gen > 0:
                    gen_ratios = {
                        e: c / total_gen for e, c in gen_comp.items()
                    }
                    # Check if ratios are close (within 10% tolerance)
                    max_diff = max(
                        abs(gen_ratios.get(e, 0) - expected_ratios.get(e, 0))
                        for e in comp_elements
                    )
                    result.composition_match = max_diff < 0.15
                    if not result.composition_match:
                        result.composition_error = (
                            f"Ratio mismatch: expected {expected_ratios}, "
                            f"got {gen_ratios}"
                        )

    return result


def evaluate_batch(samples: list[dict]) -> tuple[list[SampleResult], EvalSummary]:
    """Evaluate a batch of samples and compute summary statistics."""
    results = []
    for i, sample in enumerate(samples):
        result = evaluate_sample(
            sample_id=i,
            text=sample["text"],
            composition=sample.get("composition", ""),
            adsorbate=sample.get("adsorbate", ""),
        )
        results.append(result)

    summary = EvalSummary(total=len(results))
    summary.parse_ok = sum(1 for r in results if r.parse_ok)
    summary.element_match = sum(1 for r in results if r.element_match)
    summary.structural_valid = sum(1 for r in results if r.structural_valid)
    summary.composition_match = sum(1 for r in results if r.composition_match)
    summary.fully_valid = sum(
        1 for r in results
        if r.parse_ok and r.element_match and r.structural_valid
        and r.composition_match
    )

    n = max(len(results), 1)
    summary.parse_rate = summary.parse_ok / n
    summary.element_match_rate = summary.element_match / n
    summary.structural_valid_rate = summary.structural_valid / n
    summary.composition_match_rate = summary.composition_match / n
    summary.validity_rate = summary.fully_valid / n

    return results, summary


def print_summary(summary: EvalSummary) -> None:
    """Print evaluation summary."""
    n = summary.total
    print("=" * 60)
    print("EVALUATION SUMMARY")
    print("=" * 60)
    print(f"  Total samples:           {n}")
    print(f"  Level 1 (Parse OK):      {summary.parse_ok}/{n} ({summary.parse_rate:.1%})")
    print(f"  Level 2 (Element match): {summary.element_match}/{n} ({summary.element_match_rate:.1%})")
    print(f"  Level 3 (Structure OK):  {summary.structural_valid}/{n} ({summary.structural_valid_rate:.1%})")
    print(f"  Level 4 (Composition):   {summary.composition_match}/{n} ({summary.composition_match_rate:.1%})")
    print("  ---")
    print(f"  Fully valid (L1∩L2∩L3∩L4): {summary.fully_valid}/{n} ({summary.validity_rate:.1%})")
    print("=" * 60)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate generated catalyst structures (4-level protocol)"
    )
    parser.add_argument(
        "--input", type=Path, required=True,
        help="Input JSONL file with generated samples",
    )
    parser.add_argument(
        "--output", type=Path, default=None,
        help="Output JSON file for detailed results (optional)",
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    # Load samples
    samples = []
    with open(args.input) as f:
        for line in f:
            line = line.strip()
            if line:
                samples.append(json.loads(line))
    logger.info("Loaded %d samples from %s", len(samples), args.input)

    # Evaluate
    results, summary = evaluate_batch(samples)

    # Print summary
    print_summary(summary)

    # Print per-sample errors
    for r in results:
        if not r.parse_ok:
            print(f"  Sample {r.sample_id}: PARSE FAIL — {r.parse_error}")
        elif r.hallucinated_elements:
            print(f"  Sample {r.sample_id}: ELEMENT FAIL — hallucinated {r.hallucinated_elements}")
        elif not r.structural_valid:
            issues = []
            if not r.lattice_valid:
                issues.append("lattice")
            if not r.angles_valid:
                issues.append("angles")
            if not r.distance_valid:
                issues.append(f"min_dist={r.min_distance:.3f}")
            print(f"  Sample {r.sample_id}: STRUCTURE FAIL — {', '.join(issues)}")

    # Save detailed results
    if args.output:
        output = {
            "summary": asdict(summary),
            "results": [asdict(r) for r in results],
        }
        with open(args.output, "w") as f:
            json.dump(output, f, indent=2)
        logger.info("Saved detailed results to %s", args.output)


if __name__ == "__main__":
    main()
