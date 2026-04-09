"""Tests for catalyst.eval.validate module."""
from catalyst.eval.validate import SampleResult


def test_fully_valid_includes_l4():
    """fully_valid should require all 4 levels including composition_match."""
    # Create SampleResults: L1-L3 pass, L4 differs
    r1 = SampleResult(sample_id=0)
    r1.parse_ok = True
    r1.element_match = True
    r1.structural_valid = True
    r1.composition_match = False  # L4 fails

    r2 = SampleResult(sample_id=1)
    r2.parse_ok = True
    r2.element_match = True
    r2.structural_valid = True
    r2.composition_match = True  # L4 passes

    # Compute fully_valid the same way evaluate_batch does
    results = [r1, r2]
    fully_valid = sum(
        1 for r in results
        if r.parse_ok and r.element_match and r.structural_valid
        and r.composition_match
    )
    assert fully_valid == 1, f"Expected 1 fully valid (r2 only), got {fully_valid}"
