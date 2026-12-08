"""Every registered dataset declares a complete, well-formed public domain."""
import pytest

from dataloader.domain import is_numeric_declaration
from dataloader.pums_codes import OCCP_CODES, POBP_CODES, ST_CODES
from dataloader.registry import DATASET_SPECS


@pytest.mark.parametrize("name", sorted(DATASET_SPECS))
def test_domain_is_declared_and_well_formed(name):
    spec = DATASET_SPECS[name]
    assert spec.domain, f"{name}: no public domain declared"
    for col, decl in spec.domain.items():
        if is_numeric_declaration(decl):
            kind, lo, hi = decl
            assert kind in ("int", "float") and lo < hi, (col, decl)
        else:
            levels = [str(v) for v in decl]
            assert len(levels) == len(set(levels)) > 0, col


@pytest.mark.parametrize("name", sorted(DATASET_SPECS))
def test_explicit_columns_are_all_declared(name):
    spec = DATASET_SPECS[name]
    explicit = list(spec.categorical or ()) + list(spec.numerical or ())
    missing = [c for c in explicit if c not in spec.domain]
    assert not missing, f"{name}: undeclared {missing}"


def test_pums_lists_come_from_the_dictionary():
    assert len(OCCP_CODES) == 530 and 9920 in OCCP_CODES
    assert len(POBP_CODES) == 224
    assert len(ST_CODES) == 52 and {6, 48, 72} <= set(ST_CODES)
    acs = DATASET_SPECS["acs_income"].domain
    assert len(acs["OCCP"]) == 530 and "9920.0" in acs["OCCP"]
    assert list(acs["POBP"]) == sorted(acs["POBP"])          # string order
    assert len(DATASET_SPECS["acs_pub_coverage"].domain["ST"]) == 52
