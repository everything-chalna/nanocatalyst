"""Canonical serialization of catalyst structures for language-model training.

Converts ASE Atoms (slab+adsorbate) into a deterministic text representation
with z-interleaved atomic ordering, and provides the inverse parse operation
for roundtrip verification.
"""

from __future__ import annotations

import numpy as np
from ase import Atoms
from ase.data import chemical_symbols

# ---------------------------------------------------------------------------
# Special tokens
# ---------------------------------------------------------------------------

SPECIAL_TOKENS = {
    "bos": "<|bos|>",
    "cond": "<|cond|>",
    "sep": "<|sep|>",
    "eos": "<|eos|>",
}

# ---------------------------------------------------------------------------
# Serialization
# ---------------------------------------------------------------------------

_COORD_FMT = ".4f"


def atoms_to_canonical_string(atoms: Atoms, tags: np.ndarray) -> str:
    """Convert ASE Atoms to a canonical structure string.

    Format:
        a b c alpha beta gamma          (lattice parameters, Angstrom / degrees)
        Elem x y z                      (one line per atom, Cartesian Angstrom)

    Atoms are sorted by (z_4f, element, x_4f, y_4f) where *_4f means the value
    formatted to 4 decimal places then compared as a string.  This guarantees
    deterministic ordering across platforms.
    """
    if len(atoms) == 0:
        raise ValueError("Cannot serialize an empty Atoms object")

    # Lattice parameters
    cell_params = atoms.cell.cellpar()  # a,b,c,alpha,beta,gamma
    lattice_line = " ".join(f"{v:{_COORD_FMT}}" for v in cell_params)

    # Build per-atom records: (sort_key, line_string)
    positions = atoms.get_positions()  # Cartesian
    symbols = atoms.get_chemical_symbols()

    records: list[tuple[tuple[float, str, float, float], str]] = []
    for i, (sym, pos) in enumerate(zip(symbols, positions)):
        x, y, z = pos
        # Round to 4 decimals for deterministic ordering, then sort numerically
        sort_key = (round(z, 4), sym, round(x, 4), round(y, 4))
        line = f"{sym} {x:{_COORD_FMT}} {y:{_COORD_FMT}} {z:{_COORD_FMT}}"
        records.append((sort_key, line))

    records.sort(key=lambda r: r[0])
    atom_lines = [r[1] for r in records]

    return "\n".join([lattice_line] + atom_lines)


def parse_canonical_string(text: str) -> Atoms:
    """Parse a canonical structure string back into an ASE Atoms object.

    Raises ValueError on malformed input.
    """
    lines = [line.strip() for line in text.strip().split("\n") if line.strip()]
    if len(lines) < 2:
        raise ValueError(
            f"Expected at least 2 lines (lattice + atoms), got {len(lines)}"
        )

    # Parse lattice line
    lattice_parts = lines[0].split()
    if len(lattice_parts) != 6:
        raise ValueError(
            f"Lattice line must have 6 values (a b c alpha beta gamma), "
            f"got {len(lattice_parts)}: '{lines[0]}'"
        )
    try:
        a, b, c, alpha, beta, gamma = (float(v) for v in lattice_parts)
    except ValueError as e:
        raise ValueError(f"Non-numeric value in lattice line: {e}") from e

    # Parse atom lines
    symbols: list[str] = []
    positions: list[list[float]] = []
    for i, line in enumerate(lines[1:], start=2):
        parts = line.split()
        if len(parts) != 4:
            raise ValueError(
                f"Atom line {i} must have 4 fields (Elem x y z), "
                f"got {len(parts)}: '{line}'"
            )
        sym = parts[0]
        if sym not in chemical_symbols:
            raise ValueError(f"Unknown element symbol on line {i}: '{sym}'")
        try:
            x, y, z = float(parts[1]), float(parts[2]), float(parts[3])
        except ValueError as e:
            raise ValueError(
                f"Non-numeric coordinate on line {i}: {e}"
            ) from e
        symbols.append(sym)
        positions.append([x, y, z])

    atoms = Atoms(
        symbols=symbols,
        positions=positions,
        cell=[a, b, c, alpha, beta, gamma],
        pbc=True,
    )
    return atoms


# ---------------------------------------------------------------------------
# Condition helpers
# ---------------------------------------------------------------------------


def extract_adsorbate_formula(atoms: Atoms, tags: np.ndarray) -> str:
    """Return the Hill-order formula for adsorbate atoms (tag == 2).

    Returns an empty string if no adsorbate atoms are present.
    """
    mask = tags == 2
    if not np.any(mask):
        return ""
    ads_atoms = atoms[mask]
    return ads_atoms.get_chemical_formula(mode="hill")


def extract_slab_composition(atoms: Atoms, tags: np.ndarray) -> str:
    """Return the Hill-order reduced formula for slab atoms (tag 0 or 1)."""
    mask = (tags == 0) | (tags == 1)
    if not np.any(mask):
        return ""
    slab_atoms = atoms[mask]
    return slab_atoms.get_chemical_formula(mode="hill", empirical=True)


def compute_energy_bin(energy: float, bin_edges: np.ndarray) -> str:
    """Map an energy value to a bin label.

    bin_edges has length (n_bins + 1).  Labels are "bin0", "bin1", ...
    Energies outside the range are clipped to the nearest boundary bin.
    """
    if len(bin_edges) < 2:
        raise ValueError("bin_edges must have at least 2 elements")
    idx = int(np.searchsorted(bin_edges[1:-1], energy, side="right"))
    return f"bin{idx}"


def build_condition_block(
    atoms: Atoms,
    tags: np.ndarray,
    energy: float,
    bin_edges: np.ndarray,
    metadata: dict | None = None,
) -> str:
    """Build the full condition block string.

    Returns key=value lines separated by newlines.
    Order: task, ads, composition, target_bin, then any extra metadata keys.
    """
    ads = extract_adsorbate_formula(atoms, tags)
    comp = extract_slab_composition(atoms, tags)
    target_bin = compute_energy_bin(energy, bin_edges)

    all_elements = sorted(set(atoms.get_chemical_symbols()))

    parts = [
        "task=relax",
        f"ads={ads}",
        f"composition={comp}",
        f"elements={' '.join(all_elements)}",
        f"target_bin={target_bin}",
    ]

    if metadata:
        for k, v in sorted(metadata.items()):
            parts.append(f"{k}={v}")

    return "\n".join(parts)


# ---------------------------------------------------------------------------
# Augmented serialization
# ---------------------------------------------------------------------------


def atoms_to_augmented_string(
    atoms: Atoms, tags: np.ndarray, rng: np.random.Generator | None = None
) -> str:
    """Serialize with slab atom permutation augmentation.

    Slab atoms (tag 0 or 1) are randomly shuffled, while adsorbate atoms
    (tag 2) maintain their z-sorted order.  The lattice line is unchanged.

    This produces a valid but non-canonical ordering, teaching the model
    that slab atom order is arbitrary (like CatGPT's shuffle augmentation).
    """
    if len(atoms) == 0:
        raise ValueError("Cannot serialize an empty Atoms object")

    if rng is None:
        rng = np.random.default_rng()

    cell_params = atoms.cell.cellpar()
    lattice_line = " ".join(f"{v:{_COORD_FMT}}" for v in cell_params)

    positions = atoms.get_positions()
    symbols = atoms.get_chemical_symbols()

    # Split atoms by role
    slab_lines: list[str] = []
    ads_records: list[tuple[tuple[float, str, float, float], str]] = []

    for i, (sym, pos) in enumerate(zip(symbols, positions)):
        x, y, z = pos
        line = f"{sym} {x:{_COORD_FMT}} {y:{_COORD_FMT}} {z:{_COORD_FMT}}"
        tag = int(tags[i])
        if tag == 2:
            # Adsorbate: keep z-sorted
            sort_key = (round(z, 4), sym, round(x, 4), round(y, 4))
            ads_records.append((sort_key, line))
        else:
            # Slab: will be shuffled
            slab_lines.append(line)

    # Shuffle slab atoms
    rng.shuffle(slab_lines)

    # Sort adsorbate by z
    ads_records.sort(key=lambda r: r[0])
    ads_lines = [r[1] for r in ads_records]

    # Interleave: slab first (shuffled), then adsorbate (z-sorted)
    # Actually, to match z-interleaved format, we should mix them by z.
    # But for augmentation, the key insight is that slab ORDER doesn't matter.
    # We keep overall z-sorting but shuffle within same-z slab atoms.
    # Simpler approach: concatenate slab (shuffled) + ads (z-sorted),
    # then sort by z with slab order randomized for ties.
    all_records: list[tuple[float, int, str]] = []
    for line in slab_lines:
        z = float(line.split()[-1])
        # Use random tiebreak for slab atoms
        all_records.append((round(z, 4), rng.integers(0, 2**31), line))
    for line in ads_lines:
        z = float(line.split()[-1])
        # Use deterministic tiebreak for ads atoms (preserve z-sort)
        all_records.append((round(z, 4), -1, line))

    all_records.sort(key=lambda r: (r[0], r[1]))
    atom_lines = [r[2] for r in all_records]

    return "\n".join([lattice_line] + atom_lines)


# ---------------------------------------------------------------------------
# Assembly
# ---------------------------------------------------------------------------


def assemble_sample(condition: str, structure: str) -> str:
    """Combine condition and structure into a complete training sample."""
    bos = SPECIAL_TOKENS["bos"]
    cond = SPECIAL_TOKENS["cond"]
    sep = SPECIAL_TOKENS["sep"]
    eos = SPECIAL_TOKENS["eos"]
    return f"{bos}{cond}\n{condition}\n{sep}\n{structure}\n{eos}"
