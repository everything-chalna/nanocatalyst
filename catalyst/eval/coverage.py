"""Coverage and Property Distribution evaluation matching CatGPT metrics.

Metrics:
  - Coverage Recall: fraction of ground-truth structures with a generated neighbor within cutoff
  - Coverage Precision: fraction of generated structures with a ground-truth neighbor within cutoff
  - EMD(density): Earth Mover's Distance of density distributions
  - EMD(Nel): EMD of number-of-unique-elements distributions

Uses CrystalNN (structure) and Magpie (composition) fingerprints via matminer.

Can run WITHOUT JAX/TPU — only needs CPU for fingerprint computation.
Requires pre-generated sample texts (from benchmark) or generates new ones.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from ase import Atoms
from matminer.featurizers.composition import ElementProperty
from matminer.featurizers.site import CrystalNNFingerprint
from pymatgen.io.ase import AseAtomsAdaptor
from scipy.spatial.distance import cdist
from scipy.stats import wasserstein_distance

from catalyst.data.serializer import parse_canonical_string
from catalyst.eval.benchmark import (
    evaluate_sample,
    extract_structure,
    parse_allowed_elements,
)

# ---------------------------------------------------------------------------
# Fingerprinting
# ---------------------------------------------------------------------------

_CNNF = None
_EP = None

def _get_cnnf():
    global _CNNF
    if _CNNF is None:
        _CNNF = CrystalNNFingerprint.from_preset("ops")
    return _CNNF

def _get_ep():
    global _EP
    if _EP is None:
        _EP = ElementProperty.from_preset("magpie")
    return _EP


def atoms_to_pymatgen(atoms: Atoms):
    """Convert ASE Atoms to pymatgen Structure."""
    return AseAtomsAdaptor.get_structure(atoms)


def structure_fingerprint_crystalnn(structure) -> np.ndarray | None:
    """Compute CrystalNN site fingerprint averaged over all sites."""
    try:
        cnnf = _get_cnnf()
        fps = []
        for i in range(len(structure)):
            fp = cnnf.featurize(structure, i)
            fps.append(fp)
        return np.mean(fps, axis=0)
    except Exception:
        return None


def composition_fingerprint_magpie(structure) -> np.ndarray | None:
    """Compute Magpie composition fingerprint."""
    try:
        ep = _get_ep()
        fp = ep.featurize(structure.composition)
        return np.array(fp)
    except Exception:
        return None


def compute_fingerprints(atoms_list: list[Atoms], label: str = "") -> dict:
    """Compute CrystalNN and Magpie fingerprints for a list of Atoms."""
    struct_fps = []
    comp_fps = []
    densities = []
    n_elements = []
    valid_indices = []

    for i, atoms in enumerate(atoms_list):
        if i % 20 == 0:
            print(f"  {label} fingerprinting {i}/{len(atoms_list)}...", flush=True)
        try:
            pmg = atoms_to_pymatgen(atoms)
            sfp = structure_fingerprint_crystalnn(pmg)
            cfp = composition_fingerprint_magpie(pmg)
            if sfp is not None and cfp is not None:
                struct_fps.append(sfp)
                comp_fps.append(cfp)
                densities.append(pmg.density)
                n_elements.append(len(set(atoms.get_chemical_symbols())))
                valid_indices.append(i)
        except Exception as e:
            if i < 5:
                print(f"    skip {i}: {e}")
            continue

    return {
        "struct_fps": np.array(struct_fps) if struct_fps else np.array([]),
        "comp_fps": np.array(comp_fps) if comp_fps else np.array([]),
        "densities": np.array(densities),
        "n_elements": np.array(n_elements),
        "valid_indices": valid_indices,
    }


# ---------------------------------------------------------------------------
# Coverage computation
# ---------------------------------------------------------------------------

def compute_coverage(
    gen_fps: np.ndarray,
    gt_fps: np.ndarray,
    cutoff: float,
) -> tuple[float, float]:
    """Compute Coverage Recall and Precision.

    Recall: fraction of GT with nearest gen neighbor within cutoff.
    Precision: fraction of gen with nearest GT neighbor within cutoff.
    """
    if len(gen_fps) == 0 or len(gt_fps) == 0:
        return 0.0, 0.0

    dists = cdist(gt_fps, gen_fps, metric="euclidean")

    min_dists_gt = dists.min(axis=1)
    recall = float(np.mean(min_dists_gt <= cutoff))

    min_dists_gen = dists.min(axis=0)
    precision = float(np.mean(min_dists_gen <= cutoff))

    return recall, precision


# ---------------------------------------------------------------------------
# Load atoms from data
# ---------------------------------------------------------------------------

def load_atoms_from_parquet(
    data_path: str,
    tokenizer_path: str,
    max_samples: int = 5000,
    seed: int = 42,
) -> list[Atoms]:
    """Load and parse atoms from tokenized parquet."""
    import pyarrow.parquet as pq
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(tokenizer_path)
    table = pq.read_table(data_path)

    rng = np.random.RandomState(seed)
    indices = rng.permutation(len(table))[:max_samples]

    atoms_list = []
    for idx in indices:
        ids = table["input_ids"][int(idx)].as_py()
        text = tok.decode(ids, skip_special_tokens=False)
        struct_text = extract_structure(text)
        if struct_text is None:
            continue
        try:
            atoms = parse_canonical_string(struct_text)
            atoms_list.append(atoms)
        except Exception:
            continue

    print(f"  Loaded {len(atoms_list)} ground-truth atoms from {len(table)} samples")
    return atoms_list


def generate_and_parse(
    checkpoint_dir: str,
    tokenizer_path: str,
    composition: str,
    adsorbate: str,
    n_samples: int,
    temperature: float,
    seed: int,
    target_bin: str = "bin2",
) -> list[Atoms]:
    """Generate samples and return valid Atoms."""
    import jax
    import jax.numpy as jnp
    import orbax.checkpoint as ocp

    from catalyst.config import CatalystConfig
    from catalyst.generate import generate_samples
    from catalyst.model import CatalystTransformer

    ckpt_path = Path(checkpoint_dir)
    run_dir = ckpt_path.parent
    config = CatalystConfig.load(run_dir / "config.json")

    model = CatalystTransformer(config)
    dummy = jnp.ones((1, 32), dtype=jnp.int32)
    abstract_params = jax.eval_shape(model.init, jax.random.PRNGKey(0), dummy)
    checkpointer = ocp.PyTreeCheckpointer()
    params = checkpointer.restore(str(ckpt_path / "params"), item=abstract_params)

    tok_path = tokenizer_path
    if Path(tok_path).is_dir():
        tok_path = str(Path(tok_path) / "tokenizer.json")

    print(f"  Config: depth={config.depth}, params~{config.approx_params/1e6:.1f}M")
    print(f"  Generating {n_samples} samples...")

    texts = generate_samples(
        params=params,
        config=config,
        tokenizer_path=tok_path,
        composition=composition,
        adsorbate=adsorbate,
        target_bin=target_bin,
        n_samples=n_samples,
        temperature=temperature,
        constrained=True,
        seed=seed,
    )

    allowed = parse_allowed_elements(composition, adsorbate)
    atoms_list = []
    for text in texts:
        struct_text = extract_structure(text)
        if struct_text is None:
            continue
        sr = evaluate_sample(struct_text, allowed)
        if sr.generation_valid and sr.atoms is not None:
            atoms_list.append(sr.atoms)

    print(f"  {len(atoms_list)}/{n_samples} valid structures")
    return atoms_list


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Coverage and EMD evaluation")
    parser.add_argument("--checkpoint-dir", type=str, required=True)
    parser.add_argument("--tokenizer", type=str, required=True)
    parser.add_argument("--train-data", type=str, required=True)
    parser.add_argument("--composition", type=str, default="CuPt3")
    parser.add_argument("--adsorbate", type=str, default="OH")
    parser.add_argument("--n-samples", type=int, default=100)
    parser.add_argument("--n-gt-samples", type=int, default=5000,
                        help="Ground-truth samples for comparison")
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--target-bin", type=str, default="bin2", help="Energy bin for generation")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    print("=== Coverage & Property Distribution Evaluation ===")
    print(f"  composition={args.composition}, adsorbate={args.adsorbate}")
    print(f"  n_gen={args.n_samples}, n_gt={args.n_gt_samples}, T={args.temperature}")
    print()

    tok_path = args.tokenizer
    if Path(tok_path).is_dir():
        tok_path = str(Path(tok_path) / "tokenizer.json")

    # Step 1: Generate samples
    print("Step 1: Generate samples")
    gen_atoms = generate_and_parse(
        args.checkpoint_dir, tok_path,
        args.composition, args.adsorbate,
        args.n_samples, args.temperature, args.seed,
        target_bin=args.target_bin,
    )

    # Step 2: Load ground-truth
    print("\nStep 2: Load ground-truth")
    gt_atoms = load_atoms_from_parquet(
        args.train_data, tok_path,
        max_samples=args.n_gt_samples, seed=args.seed,
    )

    # Step 3: Fingerprints
    print(f"\nStep 3: Compute fingerprints ({len(gen_atoms)} gen, {len(gt_atoms)} gt)")
    t0 = time.time()
    gen_data = compute_fingerprints(gen_atoms, "gen")
    print(f"  Gen done: {len(gen_data['valid_indices'])} fingerprinted in {time.time()-t0:.0f}s")

    t0 = time.time()
    gt_data = compute_fingerprints(gt_atoms, "gt")
    print(f"  GT done: {len(gt_data['valid_indices'])} fingerprinted in {time.time()-t0:.0f}s")

    # Step 4: Coverage
    print("\nStep 4: Coverage")
    struct_recall, struct_prec = compute_coverage(
        gen_data["struct_fps"], gt_data["struct_fps"], cutoff=0.2
    )
    comp_recall, comp_prec = compute_coverage(
        gen_data["comp_fps"], gt_data["comp_fps"], cutoff=8.5
    )

    # Step 5: EMD
    emd_density = wasserstein_distance(gen_data["densities"], gt_data["densities"])
    emd_nel = wasserstein_distance(gen_data["n_elements"], gt_data["n_elements"])

    # Results
    print()
    print("=" * 60)
    print("COVERAGE & PROPERTY DISTRIBUTION RESULTS")
    print("=" * 60)
    print(f"  Generated (fingerprinted):   {len(gen_data['valid_indices'])}")
    print(f"  Ground-truth (fingerprinted): {len(gt_data['valid_indices'])}")
    print()
    print("  Structure Coverage (cutoff=0.2):")
    print(f"    Recall:    {struct_recall:.3f}")
    print(f"    Precision: {struct_prec:.3f}")
    print("  Composition Coverage (cutoff=8.5):")
    print(f"    Recall:    {comp_recall:.3f}")
    print(f"    Precision: {comp_prec:.3f}")
    print()
    print("  Property Distribution:")
    print(f"    EMD(density): {emd_density:.3f}")
    print(f"    EMD(Nel):     {emd_nel:.3f}")

    # Save
    ckpt_path = Path(args.checkpoint_dir)
    run_dir = ckpt_path.parent
    metrics = {
        "n_gen_fingerprinted": len(gen_data["valid_indices"]),
        "n_gt_fingerprinted": len(gt_data["valid_indices"]),
        "struct_coverage_recall": struct_recall,
        "struct_coverage_precision": struct_prec,
        "comp_coverage_recall": comp_recall,
        "comp_coverage_precision": comp_prec,
        "emd_density": emd_density,
        "emd_nel": emd_nel,
        "composition": args.composition,
        "adsorbate": args.adsorbate,
        "temperature": args.temperature,
    }
    out_path = run_dir / "coverage_metrics.json"
    with open(out_path, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    main()
