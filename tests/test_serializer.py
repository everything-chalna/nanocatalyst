"""Tests for catalyst.data.serializer — 14 tests covering all code paths."""

from __future__ import annotations

import numpy as np
import pytest
from ase import Atoms

from catalyst.data.serializer import (
    SPECIAL_TOKENS,
    assemble_sample,
    atoms_to_augmented_string,
    atoms_to_canonical_string,
    build_condition_block,
    compute_energy_bin,
    extract_adsorbate_formula,
    extract_slab_composition,
    parse_canonical_string,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _make_slab_ads() -> tuple[Atoms, np.ndarray]:
    """Pt3Cu slab + OH adsorbate, realistic positions."""
    symbols = ["Pt", "Pt", "Cu", "O", "H"]
    positions = [
        [0.0, 0.0, 3.0],       # Pt slab bottom
        [1.926, 1.926, 4.0],    # Pt slab
        [0.0, 1.926, 5.0],      # Cu slab top
        [0.963, 0.963, 9.5],    # O adsorbate
        [0.963, 0.963, 10.46],  # H adsorbate
    ]
    cell = [3.852, 3.852, 25.0, 90.0, 90.0, 90.0]
    atoms = Atoms(symbols=symbols, positions=positions, cell=cell, pbc=True)
    tags = np.array([0, 1, 1, 2, 2])
    return atoms, tags


# ---------------------------------------------------------------------------
# 1. Determinism
# ---------------------------------------------------------------------------


def test_serialize_determinism():
    atoms, tags = _make_slab_ads()
    s1 = atoms_to_canonical_string(atoms, tags)

    # Reconstruct identical atoms (different object)
    atoms2 = atoms.copy()
    s2 = atoms_to_canonical_string(atoms2, tags)

    assert s1 == s2


# ---------------------------------------------------------------------------
# 2. Roundtrip
# ---------------------------------------------------------------------------


def test_roundtrip():
    atoms, tags = _make_slab_ads()
    s1 = atoms_to_canonical_string(atoms, tags)
    recovered = parse_canonical_string(s1)
    # Re-serialize with dummy tags (all 0) since parse doesn't recover tags,
    # but that's fine — tags only affect condition, not structure serialization.
    s2 = atoms_to_canonical_string(recovered, np.zeros(len(recovered), dtype=int))

    assert s1 == s2
    # Recovered positions are in sorted order; compare sorted sets
    orig_sorted = np.sort(atoms.get_positions(), axis=0)
    recov_sorted = np.sort(recovered.get_positions(), axis=0)
    np.testing.assert_allclose(orig_sorted, recov_sorted, atol=5e-5)


# ---------------------------------------------------------------------------
# 3. Z-ordering
# ---------------------------------------------------------------------------


def test_z_ordering():
    atoms, tags = _make_slab_ads()
    text = atoms_to_canonical_string(atoms, tags)
    lines = text.strip().split("\n")[1:]  # skip lattice line
    z_values = [float(line.split()[-1]) for line in lines]
    assert z_values == sorted(z_values)


# ---------------------------------------------------------------------------
# 4. Z-ordering tiebreak
# ---------------------------------------------------------------------------


def test_z_ordering_tiebreak():
    """Atoms at the same z should be sorted by element alphabetically."""
    symbols = ["Fe", "Cu", "Al"]
    positions = [
        [0.0, 0.0, 5.0],
        [1.0, 0.0, 5.0],
        [2.0, 0.0, 5.0],
    ]
    atoms = Atoms(
        symbols=symbols,
        positions=positions,
        cell=[10, 10, 20, 90, 90, 90],
        pbc=True,
    )
    tags = np.array([0, 0, 0])
    text = atoms_to_canonical_string(atoms, tags)
    lines = text.strip().split("\n")[1:]
    elements = [line.split()[0] for line in lines]
    assert elements == ["Al", "Cu", "Fe"]


# ---------------------------------------------------------------------------
# 5. Lattice format
# ---------------------------------------------------------------------------


def test_lattice_format():
    atoms, tags = _make_slab_ads()
    text = atoms_to_canonical_string(atoms, tags)
    lattice_line = text.split("\n")[0]
    values = [float(v) for v in lattice_line.split()]
    expected = [3.852, 3.852, 25.0, 90.0, 90.0, 90.0]
    np.testing.assert_allclose(values, expected, atol=1e-4)


# ---------------------------------------------------------------------------
# 6. Condition block
# ---------------------------------------------------------------------------


def test_condition_block():
    atoms, tags = _make_slab_ads()
    bin_edges = np.array([-3.0, -2.0, -1.0, 0.0])
    energy = -1.5
    cond = build_condition_block(atoms, tags, energy, bin_edges)
    lines = cond.split("\n")
    assert lines[0] == "task=relax"
    assert lines[1] == "ads=HO"
    assert lines[2].startswith("composition=")
    assert lines[3].startswith("elements=")
    assert lines[4].startswith("target_bin=")


# ---------------------------------------------------------------------------
# 7. Composition (slab only, Hill order reduced)
# ---------------------------------------------------------------------------


def test_composition_slab_only():
    atoms, tags = _make_slab_ads()
    comp = extract_slab_composition(atoms, tags)
    # Pt2Cu slab → Hill order reduced: CuPt2
    # (3 slab atoms: 2 Pt + 1 Cu, empirical reduces to CuPt2)
    assert comp == "CuPt2"


# ---------------------------------------------------------------------------
# 8. Adsorbate formula
# ---------------------------------------------------------------------------


def test_adsorbate_formula():
    atoms, tags = _make_slab_ads()
    ads = extract_adsorbate_formula(atoms, tags)
    # O + H → Hill order: HO
    assert ads == "HO"


# ---------------------------------------------------------------------------
# 9. Energy binning
# ---------------------------------------------------------------------------


def test_energy_binning():
    edges = np.array([-2.0, -1.0, 0.0])  # 2 bins: bin0=[-2,-1), bin1=[-1,0]
    assert compute_energy_bin(-1.5, edges) == "bin0"
    assert compute_energy_bin(-0.5, edges) == "bin1"


# ---------------------------------------------------------------------------
# 10. Assemble sample
# ---------------------------------------------------------------------------


def test_assemble_sample():
    condition = "task=relax\nads=HO"
    structure = "3.8520 3.8520 25.0000 90.0000 90.0000 90.0000\nPt 0.0000 0.0000 3.0000"
    sample = assemble_sample(condition, structure)

    assert sample.startswith(
        SPECIAL_TOKENS["bos"] + SPECIAL_TOKENS["cond"]
    )
    assert SPECIAL_TOKENS["sep"] in sample
    assert sample.endswith(SPECIAL_TOKENS["eos"])
    assert condition in sample
    assert structure in sample


# ---------------------------------------------------------------------------
# 11. Empty adsorbate
# ---------------------------------------------------------------------------


def test_empty_adsorbate():
    """Slab with no adsorbate atoms (no tag==2)."""
    symbols = ["Pt", "Pt", "Cu"]
    positions = [[0, 0, 3], [1.926, 1.926, 4], [0, 1.926, 5]]
    atoms = Atoms(
        symbols=symbols,
        positions=positions,
        cell=[3.852, 3.852, 25, 90, 90, 90],
        pbc=True,
    )
    tags = np.array([0, 1, 1])

    ads = extract_adsorbate_formula(atoms, tags)
    assert ads == ""

    # Serialization should still work
    text = atoms_to_canonical_string(atoms, tags)
    assert len(text.strip().split("\n")) == 4  # lattice + 3 atoms


# ---------------------------------------------------------------------------
# 12. Large structure
# ---------------------------------------------------------------------------


def test_large_structure():
    """200-atom structure should roundtrip correctly."""
    rng = np.random.default_rng(42)
    n = 200
    symbols = [
        "Pt" if i < 160 else ("O" if i < 180 else "H") for i in range(n)
    ]
    positions = rng.uniform(0, 20, size=(n, 3))
    # Make z values span a reasonable range
    positions[:, 2] = np.linspace(0, 30, n) + rng.normal(0, 0.01, n)
    atoms = Atoms(
        symbols=symbols,
        positions=positions,
        cell=[20, 20, 40, 90, 90, 90],
        pbc=True,
    )
    tags = np.array([0] * 160 + [2] * 40)

    s1 = atoms_to_canonical_string(atoms, tags)
    recovered = parse_canonical_string(s1)
    s2 = atoms_to_canonical_string(recovered, tags)

    assert s1 == s2
    assert len(s1.strip().split("\n")) == n + 1  # lattice + n atoms


# ---------------------------------------------------------------------------
# 13. Parse invalid format (critical gap fix)
# ---------------------------------------------------------------------------


def test_parse_invalid_format():
    """Malformed input should raise ValueError, not fail silently."""
    with pytest.raises(ValueError):
        parse_canonical_string("")

    with pytest.raises(ValueError):
        parse_canonical_string("only one line")

    with pytest.raises(ValueError, match="Lattice line must have 6 values"):
        parse_canonical_string("1.0 2.0 3.0\nPt 0.0 0.0 0.0")

    with pytest.raises(ValueError, match="Unknown element"):
        parse_canonical_string(
            "10.0 10.0 10.0 90.0 90.0 90.0\nXx 0.0 0.0 0.0"
        )

    with pytest.raises(ValueError, match="4 fields"):
        parse_canonical_string(
            "10.0 10.0 10.0 90.0 90.0 90.0\nPt 0.0 0.0"
        )


# ---------------------------------------------------------------------------
# 14. Energy bin out of range (edge case fix)
# ---------------------------------------------------------------------------


def test_energy_bin_out_of_range():
    """Energy outside bin_edges range should clip to boundary bins."""
    edges = np.array([-2.0, -1.0, 0.0, 1.0])  # 3 bins

    # Below all edges → bin0
    assert compute_energy_bin(-10.0, edges) == "bin0"
    # Above all edges → last bin
    assert compute_energy_bin(10.0, edges) == "bin2"
    # Exactly on internal edge
    assert compute_energy_bin(-1.0, edges) == "bin1"


# ---------------------------------------------------------------------------
# 15. Elements field in condition block
# ---------------------------------------------------------------------------


def test_elements_field():
    """Condition block should contain sorted elements= field."""
    atoms, tags = _make_slab_ads()
    bin_edges = np.array([-3.0, -2.0, -1.0, 0.0])
    cond = build_condition_block(atoms, tags, -1.5, bin_edges)

    # Find the elements= line
    elem_line = [l for l in cond.split("\n") if l.startswith("elements=")]
    assert len(elem_line) == 1
    elems = elem_line[0].split("=", 1)[1].split()
    # Pt, Cu, O, H → sorted: Cu H O Pt
    assert elems == ["Cu", "H", "O", "Pt"]


def test_elements_field_no_adsorbate():
    """Elements field should work with slab-only (no adsorbate)."""
    symbols = ["Pt", "Pt", "Cu"]
    positions = [[0, 0, 3], [1.926, 1.926, 4], [0, 1.926, 5]]
    atoms = Atoms(
        symbols=symbols,
        positions=positions,
        cell=[3.852, 3.852, 25, 90, 90, 90],
        pbc=True,
    )
    tags = np.array([0, 1, 1])
    bin_edges = np.array([-3.0, -2.0, -1.0, 0.0])
    cond = build_condition_block(atoms, tags, -1.5, bin_edges)

    elem_line = [l for l in cond.split("\n") if l.startswith("elements=")]
    assert len(elem_line) == 1
    elems = elem_line[0].split("=", 1)[1].split()
    assert elems == ["Cu", "Pt"]


# ---------------------------------------------------------------------------
# 16. Augmented serialization
# ---------------------------------------------------------------------------


def test_augmented_produces_valid_structure():
    """Augmented string should be parseable and contain same atoms."""
    atoms, tags = _make_slab_ads()
    rng = np.random.default_rng(123)
    aug = atoms_to_augmented_string(atoms, tags, rng=rng)

    # Should be parseable
    recovered = parse_canonical_string(aug)
    assert len(recovered) == len(atoms)

    # Should contain the same elements (possibly different order)
    orig_syms = sorted(atoms.get_chemical_symbols())
    recov_syms = sorted(recovered.get_chemical_symbols())
    assert orig_syms == recov_syms


def test_augmented_differs_from_canonical():
    """Augmented string should differ from canonical when slab atoms share z."""
    # Need slab atoms at the same z for shuffling to have an effect
    symbols = ["Fe", "Cu", "Al", "O"]
    positions = [
        [0.0, 0.0, 5.0],
        [1.0, 0.0, 5.0],
        [2.0, 0.0, 5.0],
        [1.0, 1.0, 10.0],
    ]
    atoms = Atoms(
        symbols=symbols,
        positions=positions,
        cell=[10, 10, 20, 90, 90, 90],
        pbc=True,
    )
    tags = np.array([0, 0, 0, 2])
    canonical = atoms_to_canonical_string(atoms, tags)

    # Try multiple seeds; at least one should differ
    found_diff = False
    for seed in range(20):
        rng = np.random.default_rng(seed)
        aug = atoms_to_augmented_string(atoms, tags, rng=rng)
        if aug != canonical:
            found_diff = True
            break

    assert found_diff, "Augmented should differ from canonical for at least one seed"


def test_augmented_preserves_lattice():
    """Augmented string should have identical lattice line."""
    atoms, tags = _make_slab_ads()
    canonical = atoms_to_canonical_string(atoms, tags)
    rng = np.random.default_rng(42)
    aug = atoms_to_augmented_string(atoms, tags, rng=rng)

    can_lattice = canonical.split("\n")[0]
    aug_lattice = aug.split("\n")[0]
    assert can_lattice == aug_lattice


def test_augmented_preserves_positions():
    """Augmented string should contain the same set of positions."""
    atoms, tags = _make_slab_ads()
    canonical = atoms_to_canonical_string(atoms, tags)
    rng = np.random.default_rng(99)
    aug = atoms_to_augmented_string(atoms, tags, rng=rng)

    # Extract positions from both, sort, compare
    def get_sorted_positions(text):
        lines = text.strip().split("\n")[1:]
        positions = []
        for line in lines:
            parts = line.split()
            positions.append((parts[0], float(parts[1]), float(parts[2]), float(parts[3])))
        return sorted(positions)

    assert get_sorted_positions(canonical) == get_sorted_positions(aug)
