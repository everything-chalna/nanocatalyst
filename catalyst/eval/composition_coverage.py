"""Composition Coverage evaluation.

Measures the fraction of training-set compositions for which the model
can generate at least one valid structure.

Usage:
    python -m catalyst.eval.composition_coverage \
        --checkpoint-dir /path/to/ckpt_best \
        --tokenizer /path/to/tokenizer_v2 \
        --compositions-json /path/to/data_summary.json \
        --n-compositions 100 \
        --n-samples-per 10 \
        --temperature 0.8
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import orbax.checkpoint as ocp

from catalyst.config import CatalystConfig
from catalyst.eval.benchmark import evaluate_sample
from catalyst.generate import extract_structure_text, generate_samples, parse_allowed_elements
from catalyst.model import CatalystTransformer


def load_compositions(json_path: str, n: int, seed: int = 42) -> list[str]:
    """Load compositions from data_summary.json.

    Selects top-n/2 by frequency + random n/2 from the rest.
    """
    with open(json_path) as f:
        data = json.load(f)

    comps = data["compositions"]  # {comp: count}
    sorted_comps = sorted(comps.items(), key=lambda x: -x[1])

    n_top = n // 2
    n_rand = n - n_top

    top = [c for c, _ in sorted_comps[:n_top]]

    rest = [c for c, _ in sorted_comps[n_top:]]
    rng = random.Random(seed)
    rng.shuffle(rest)
    sampled = rest[:n_rand]

    result = top + sampled
    return result[:n]


def main():
    parser = argparse.ArgumentParser(description="Composition Coverage evaluation")
    parser.add_argument("--checkpoint-dir", type=str, required=True)
    parser.add_argument("--tokenizer", type=str, required=True)
    parser.add_argument("--compositions-json", type=str, required=True,
                        help="Path to data_summary.json with composition counts")
    parser.add_argument("--n-compositions", type=int, default=100,
                        help="Number of compositions to test")
    parser.add_argument("--n-samples-per", type=int, default=10,
                        help="Samples to generate per composition")
    parser.add_argument("--adsorbate", type=str, default="OH",
                        help="Adsorbate to use (default: OH)")
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--target-bin", type=str, default="bin2", help="Energy bin for generation")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    # Load model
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

    print("=== Composition Coverage Evaluation ===")
    print(f"  depth={config.depth}, params~{config.approx_params/1e6:.1f}M")
    print(f"  n_compositions={args.n_compositions}, n_samples_per={args.n_samples_per}")
    print(f"  adsorbate={args.adsorbate}, T={args.temperature}")
    print()

    # Load compositions
    compositions = load_compositions(
        args.compositions_json, args.n_compositions, args.seed
    )
    print(f"Testing {len(compositions)} compositions")
    print()

    # Evaluate each composition
    covered = 0
    failed_comps = []
    results = {}

    t_total = time.time()
    for idx, comp in enumerate(compositions):
        t0 = time.time()
        allowed = parse_allowed_elements(comp, args.adsorbate)

        try:
            texts = generate_samples(
                params=params,
                config=config,
                tokenizer_path=tok_path,
                composition=comp,
                adsorbate=args.adsorbate,
                target_bin=args.target_bin,
                n_samples=args.n_samples_per,
                temperature=args.temperature,
                constrained=True,
                seed=args.seed + idx,
            )
        except Exception as e:
            print(f"  [{idx+1}/{len(compositions)}] {comp}: ERROR generating - {e}")
            failed_comps.append(comp)
            results[comp] = {"valid": 0, "total": 0, "error": str(e)}
            continue

        n_valid = 0
        for text in texts:
            struct = extract_structure_text(text)
            if struct is None:
                continue
            sr = evaluate_sample(struct, allowed)
            if sr.generation_valid:
                n_valid += 1

        is_covered = n_valid > 0
        if is_covered:
            covered += 1
        else:
            failed_comps.append(comp)

        elapsed = time.time() - t0
        status = "COVERED" if is_covered else "FAILED"
        n_total = args.n_samples_per
        print(f"  [{idx+1}/{len(compositions)}] {comp}: {n_valid}/{n_total} valid ({status}) [{elapsed:.0f}s]")

        results[comp] = {
            "valid": n_valid,
            "total": args.n_samples_per,
            "covered": is_covered,
        }

    total_time = time.time() - t_total

    # Summary
    print()
    print("=" * 60)
    print("COMPOSITION COVERAGE RESULTS")
    print("=" * 60)
    print(f"  Compositions tested:  {len(compositions)}")
    print(f"  Covered:              {covered}/{len(compositions)}")
    print(f"  Coverage:             {covered/max(len(compositions),1)*100:.1f}%")
    print(f"  Total time:           {total_time:.0f}s")
    print()

    if failed_comps:
        print(f"  Failed compositions ({len(failed_comps)}):")
        for c in failed_comps[:20]:
            print(f"    - {c}")
        if len(failed_comps) > 20:
            print(f"    ... and {len(failed_comps)-20} more")

    # Save results
    output = {
        "n_compositions": len(compositions),
        "n_covered": covered,
        "coverage": covered / max(len(compositions), 1),
        "n_samples_per": args.n_samples_per,
        "adsorbate": args.adsorbate,
        "temperature": args.temperature,
        "failed_compositions": failed_comps,
        "per_composition": results,
        "total_time_s": total_time,
    }
    out_path = run_dir / "composition_coverage.json"
    with open(out_path, "w") as f:
        json.dump(output, f, indent=2)
    print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    main()
