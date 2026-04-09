"""Autoregressive generation with constrained decoding and validation."""
from __future__ import annotations

import argparse
import re
import time
from dataclasses import dataclass, field
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from tokenizers import Tokenizer

from catalyst.config import CatalystConfig
from catalyst.data.serializer import SPECIAL_TOKENS, parse_canonical_string
from catalyst.model import CatalystTransformer

# ---------------------------------------------------------------------------
# Condition prefix
# ---------------------------------------------------------------------------


def build_condition_prefix(
    composition: str,
    adsorbate: str,
    target_bin: str,
    tokenizer: Tokenizer,
) -> np.ndarray:
    """Build tokenized condition prefix.

    Format: <|bos|><|cond|>\\ntask=relax\\nads={adsorbate}\\ncomposition=
    {composition}\\nelements={sorted}\\ntarget_bin={target_bin}\\n<|sep|>\\n
    """
    elements = sorted(parse_allowed_elements(composition, adsorbate))
    text = (
        f"{SPECIAL_TOKENS['bos']}{SPECIAL_TOKENS['cond']}\n"
        f"task=relax\n"
        f"ads={adsorbate}\n"
        f"composition={composition}\n"
        f"elements={' '.join(elements)}\n"
        f"target_bin={target_bin}\n"
        f"{SPECIAL_TOKENS['sep']}\n"
    )
    encoded = tokenizer.encode(text)
    return np.array(encoded.ids, dtype=np.int32)


# ---------------------------------------------------------------------------
# Element parsing and constrained decoding
# ---------------------------------------------------------------------------

_ELEMENT_RE = re.compile(r"([A-Z][a-z]?)")


def parse_allowed_elements(composition: str, adsorbate: str) -> set[str]:
    """Extract element symbols from composition and adsorbate formulas.

    >>> parse_allowed_elements("CuPt3", "OH")
    {'Cu', 'Pt', 'O', 'H'}
    """
    elements: set[str] = set()
    for formula in (composition, adsorbate):
        if formula:
            elements.update(_ELEMENT_RE.findall(formula))
    return elements


def get_element_token_ids(tokenizer: Tokenizer, allowed_elements: set[str]) -> set[int]:
    """Map element symbols to their token IDs in the WordLevel tokenizer."""
    ids: set[int] = set()
    for elem in allowed_elements:
        tid = tokenizer.token_to_id(elem)
        if tid is not None:
            ids.add(tid)
    return ids


def constrained_logits(
    logits: jnp.ndarray,
    allowed_element_ids: set[int],
    eos_id: int,
) -> jnp.ndarray:
    """Mask logits so only allowed element tokens and EOS are possible."""
    mask = jnp.full_like(logits, -jnp.inf)
    for eid in allowed_element_ids:
        mask = mask.at[eid].set(0.0)
    mask = mask.at[eos_id].set(0.0)
    return logits + mask


# ---------------------------------------------------------------------------
# Generation
# ---------------------------------------------------------------------------


def generate_samples(
    params,
    config: CatalystConfig,
    tokenizer_path: str,
    composition: str,
    adsorbate: str,
    target_bin: str,
    n_samples: int,
    temperature: float = 0.8,
    top_k: int = 40,
    constrained: bool = True,
    seed: int = 42,
    max_gen_len: int = 2048,
) -> list[str]:
    """Generate catalyst structures autoregressively.

    Uses fixed-length padded buffer so JAX compiles only once.
    """
    tokenizer = Tokenizer.from_file(tokenizer_path)
    model = CatalystTransformer(config)

    prefix_ids = build_condition_prefix(composition, adsorbate, target_bin, tokenizer)

    allowed_elements = parse_allowed_elements(composition, adsorbate)
    element_ids = get_element_token_ids(tokenizer, allowed_elements)
    newline_id = tokenizer.token_to_id("\n")
    eos_id = tokenizer.token_to_id(SPECIAL_TOKENS["eos"])

    # JIT-compiled forward: fixed shape [1, max_gen_len] → logits at pos
    @jax.jit
    def _forward_step(params, token_buf, pos):
        """Forward pass on fixed-size buffer, return logits at position pos."""
        logits = model.apply(params, token_buf, train=False)  # [1, max_gen_len, V]
        return logits[0, pos, :]  # [V]

    # Warm up JIT with one compilation
    dummy_buf = jnp.zeros((1, max_gen_len), dtype=jnp.int32)
    print("  Compiling generation function (one-time)...")
    t_compile = time.time()
    _ = _forward_step(params, dummy_buf, 0)
    print(f"  Compiled in {time.time() - t_compile:.1f}s")

    results = []
    for i in range(n_samples):
        t0 = time.time()
        rng = jax.random.PRNGKey(seed + i)

        # Initialize buffer with prefix
        buf = np.zeros(max_gen_len, dtype=np.int32)
        for j, tid in enumerate(prefix_ids):
            buf[j] = tid
        cur_len = len(prefix_ids)
        lines_generated = 0

        for step in range(max_gen_len - len(prefix_ids)):
            token_buf = jnp.array(buf[None, :], dtype=jnp.int32)  # [1, max_gen_len]
            pos = cur_len - 1

            logits = _forward_step(params, token_buf, pos)

            # Constrained decoding
            if constrained and cur_len > 0:
                prev_token = int(buf[cur_len - 1])
                if prev_token == newline_id and lines_generated > 0:
                    logits = constrained_logits(logits, element_ids, eos_id)

            if cur_len > 0 and int(buf[cur_len - 1]) == newline_id:
                lines_generated += 1

            # Temperature + top-k
            if temperature <= 0:
                # Greedy decoding
                next_token = int(jnp.argmax(logits))
                buf[cur_len] = next_token
                cur_len += 1
                if next_token == eos_id or cur_len >= max_gen_len:
                    break
                continue
            logits = logits / temperature
            if top_k > 0:
                top_k_vals, _ = jax.lax.top_k(logits, min(top_k, logits.shape[0]))
                threshold = top_k_vals[-1]
                logits = jnp.where(logits < threshold, -jnp.inf, logits)

            # Sample
            rng, sample_rng = jax.random.split(rng)
            next_token = int(jax.random.categorical(sample_rng, logits))

            buf[cur_len] = next_token
            cur_len += 1
            if next_token == eos_id or cur_len >= max_gen_len:
                break

        text = tokenizer.decode(buf[:cur_len].tolist(), skip_special_tokens=False)
        results.append(text)
        elapsed = time.time() - t0
        print(f"  sample {i+1}/{n_samples}: {cur_len} tokens, {elapsed:.1f}s")

    return results


# ---------------------------------------------------------------------------
# Structure extraction and validation
# ---------------------------------------------------------------------------


def _reinsert_spaces(line: str) -> str:
    """Re-insert spaces into a spaceless structure line.

    The serializer uses .4f format (exactly 4 decimal places), so we can
    reliably split by matching: optional sign + digits + '.' + exactly 4 digits.

    Handles:
    - Lattice: "11.68789.613231.4619..." → "11.6878 9.6132 31.4619..."
    - Atom: "Pt-1.94808.206610.5985" → "Pt -1.9480 8.2066 10.5985"
    """
    if " " in line:
        return line

    # Match element symbols (1-2 letter) or .4f floats (exactly 4 decimal digits)
    tokens = re.findall(r'[A-Z][a-z]?|[+-]?\d+\.\d{4}', line)
    return " ".join(tokens)


def extract_structure_text(full_text: str) -> str | None:
    """Extract structure portion from generated text (after <|sep|>, before <|eos|>)."""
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

    # Re-insert spaces (tokenizer strips them)
    lines = structure.split("\n")
    lines = [_reinsert_spaces(line.strip()) for line in lines if line.strip()]
    return "\n".join(lines) or None


@dataclass
class ValidationResult:
    """Result of structure validation."""
    valid: bool = False
    n_atoms: int = 0
    elements_found: set = field(default_factory=set)
    errors: list = field(default_factory=list)


def validate_structure(
    structure_text: str,
    condition_elements: set[str] | None = None,
) -> ValidationResult:
    """Validate a generated structure string.

    Checks:
    - Parseable by parse_canonical_string
    - Elements match condition (no hallucinated elements)
    - Lattice parameters valid (a, b, c > 0)
    - Angles valid (0 < angle < 180)
    - Minimum interatomic distance >= 0.5 A
    """
    result = ValidationResult()

    # Parse
    try:
        atoms = parse_canonical_string(structure_text)
    except (ValueError, Exception) as e:
        result.errors.append(f"Parse error: {e}")
        return result

    result.n_atoms = len(atoms)
    result.elements_found = set(atoms.get_chemical_symbols())

    # Lattice validity
    cell_params = atoms.cell.cellpar()
    a, b, c = cell_params[0], cell_params[1], cell_params[2]
    alpha, beta, gamma = cell_params[3], cell_params[4], cell_params[5]

    if a <= 0 or b <= 0 or c <= 0:
        result.errors.append(
            f"Non-positive lattice constant: a={a:.4f}, b={b:.4f}, c={c:.4f}"
        )

    for name, angle in [("alpha", alpha), ("beta", beta), ("gamma", gamma)]:
        if angle <= 0 or angle >= 180:
            result.errors.append(f"Invalid angle {name}={angle:.4f}")

    # Element constraint
    if condition_elements is not None:
        hallucinated = result.elements_found - condition_elements
        if hallucinated:
            result.errors.append(
                f"Hallucinated elements: {hallucinated} "
                f"(allowed: {condition_elements})"
            )

    # Minimum distance check (periodic boundary conditions)
    if result.n_atoms >= 2 and not result.errors:
        try:
            dists = atoms.get_all_distances(mic=True)
            np.fill_diagonal(dists, np.inf)
            min_dist = dists.min()
            if min_dist < 0.5:
                idx = np.unravel_index(dists.argmin(), dists.shape)
                result.errors.append(
                    f"Atoms {idx[0]}-{idx[1]} too close: {min_dist:.4f} A"
                )
        except Exception:
            positions = atoms.get_positions()
            for i in range(len(positions)):
                for j in range(i + 1, len(positions)):
                    dist = np.linalg.norm(positions[i] - positions[j])
                    if dist < 0.5:
                        result.errors.append(
                            f"Atoms {i}-{j} too close: {dist:.4f} A"
                        )
                        break
                if result.errors:
                    break

    result.valid = len(result.errors) == 0
    return result


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main():
    """Generate catalyst structures from a trained checkpoint."""
    parser = argparse.ArgumentParser(
        description="Generate catalyst structures with constrained decoding"
    )
    parser.add_argument(
        "--checkpoint", type=str, required=True,
        help="Path to checkpoint directory (e.g. runs/depth8/ckpt_best)",
    )
    parser.add_argument(
        "--tokenizer", type=str, required=True,
        help="Path to tokenizer directory (containing tokenizer.json)",
    )
    parser.add_argument("--composition", type=str, required=True)
    parser.add_argument("--adsorbate", type=str, required=True)
    parser.add_argument("--target-bin", type=str, default="bin2")
    parser.add_argument("--n-samples", type=int, default=100)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--no-constrained", action="store_true", default=False,
                        help="Disable constrained decoding (enabled by default)")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    # Load config from checkpoint parent dir
    ckpt_path = Path(args.checkpoint)
    run_dir = ckpt_path.parent
    config = CatalystConfig.load(run_dir / "config.json")

    # Load params via orbax
    import orbax.checkpoint as ocp

    model = CatalystTransformer(config)
    dummy = jnp.ones((1, 32), dtype=jnp.int32)
    abstract_params = jax.eval_shape(model.init, jax.random.PRNGKey(0), dummy)

    checkpointer = ocp.PyTreeCheckpointer()
    params = checkpointer.restore(str(ckpt_path / "params"), item=abstract_params)

    # Resolve tokenizer path
    tokenizer_path = args.tokenizer
    tok_file = Path(tokenizer_path)
    if tok_file.is_dir():
        tokenizer_path = str(tok_file / "tokenizer.json")

    print(f"Config: depth={config.depth}, params~{config.approx_params/1e6:.1f}M")
    print(f"Generating {args.n_samples} samples for {args.composition}+{args.adsorbate}")
    print(f"  target_bin={args.target_bin}, T={args.temperature}, top_k={args.top_k}")
    print(f"  constrained={not args.no_constrained}")

    samples = generate_samples(
        params=params,
        config=config,
        tokenizer_path=tokenizer_path,
        composition=args.composition,
        adsorbate=args.adsorbate,
        target_bin=args.target_bin,
        n_samples=args.n_samples,
        temperature=args.temperature,
        top_k=args.top_k,
        constrained=not args.no_constrained,
        seed=args.seed,
    )

    # Validate
    allowed = parse_allowed_elements(args.composition, args.adsorbate)
    n_valid = 0
    n_parseable = 0
    for i, sample in enumerate(samples):
        struct = extract_structure_text(sample)
        if struct is None:
            continue
        n_parseable += 1
        vr = validate_structure(struct, allowed)
        if vr.valid:
            n_valid += 1

    print("\nResults:")
    print(f"  Total samples:  {len(samples)}")
    print(f"  Parseable:      {n_parseable}/{len(samples)}")
    print(f"  Valid:          {n_valid}/{len(samples)}")
    print(f"  Validity rate:  {n_valid/max(len(samples),1)*100:.1f}%")


if __name__ == "__main__":
    main()
