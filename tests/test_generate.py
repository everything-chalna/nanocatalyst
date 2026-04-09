"""Tests for catalyst.generate -- validation and element constraint logic.

These tests cover the non-JAX parts: validation, element parsing,
structure extraction. The actual generation (which requires JAX + model)
is not tested here.
"""
from __future__ import annotations

import pytest

from catalyst.generate import (
    ValidationResult,
    extract_structure_text,
    parse_allowed_elements,
    validate_structure,
)


# ---------------------------------------------------------------------------
# parse_allowed_elements
# ---------------------------------------------------------------------------


def test_parse_allowed_elements():
    assert parse_allowed_elements("CuPt3", "OH") == {"Cu", "Pt", "O", "H"}
    assert parse_allowed_elements("Fe2O3", "CO") == {"Fe", "O", "C"}
    assert parse_allowed_elements("Ag", "") == {"Ag"}
    assert parse_allowed_elements("Pt", "H") == {"Pt", "H"}


# ---------------------------------------------------------------------------
# extract_structure_text
# ---------------------------------------------------------------------------


def test_extract_structure_text():
    text = "<|bos|><|cond|>\ntask=relax\n<|sep|>\n3.8 3.8 25.0 90 90 90\nPt 0 0 3\n<|eos|>"
    struct = extract_structure_text(text)
    assert struct is not None
    assert struct.startswith("3.8")
    assert "Pt" in struct

    # No separator
    assert extract_structure_text("no separator here") is None


def test_extract_structure_no_eos():
    text = "<|sep|>\n3.8 3.8 25.0 90 90 90\nPt 0 0 3"
    struct = extract_structure_text(text)
    assert struct is not None
    assert "Pt" in struct


# ---------------------------------------------------------------------------
# validate_structure
# ---------------------------------------------------------------------------


def test_validate_valid_structure():
    structure = "3.8520 3.8520 25.0000 90.0000 90.0000 90.0000\nPt 0.0000 0.0000 3.0000\nCu 1.9260 1.9260 4.0000"
    result = validate_structure(structure, {"Pt", "Cu"})
    assert result.valid
    assert result.n_atoms == 2


def test_validate_hallucinated_element():
    structure = "3.8520 3.8520 25.0000 90.0000 90.0000 90.0000\nPt 0.0000 0.0000 3.0000\nFe 1.9260 1.9260 4.0000"
    result = validate_structure(structure, {"Pt", "Cu"})
    assert not result.valid
    assert any("Hallucinated" in e for e in result.errors)


def test_validate_bad_lattice():
    structure = "0.0000 3.8520 25.0000 90.0000 90.0000 90.0000\nPt 0.0000 0.0000 3.0000"
    result = validate_structure(structure)
    assert not result.valid


def test_validate_parse_error():
    result = validate_structure("not valid at all")
    assert not result.valid
    assert any("Parse" in e for e in result.errors)


def test_validate_no_element_constraint():
    structure = "3.8520 3.8520 25.0000 90.0000 90.0000 90.0000\nPt 0.0000 0.0000 3.0000\nFe 1.9260 1.9260 4.0000"
    result = validate_structure(structure, condition_elements=None)
    assert result.valid  # no element constraint applied


def test_validate_bad_angle():
    structure = "3.8520 3.8520 25.0000 0.0000 90.0000 90.0000\nPt 0.0000 0.0000 3.0000"
    result = validate_structure(structure)
    assert not result.valid
    assert any("Invalid angle" in e for e in result.errors)
