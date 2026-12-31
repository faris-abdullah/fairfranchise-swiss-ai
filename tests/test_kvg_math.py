"""Unit tests verifying Swiss KVG/KVV legal math, cost groups, and i18n parity.

These tests inspect pure definitions in app.py via AST (without executing
Streamlit UI calls or downloading remote datasets) and import translations.py
directly so app.py remains completely unmodified.
"""

import ast
import sys
from pathlib import Path
import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from translations import CANTON_LABELS, T

APP_PATH = ROOT / "app.py"


def _load_pure_app_symbols():
    """Extract pure constants and functions from app.py without side effects."""
    source = APP_PATH.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(APP_PATH))

    target_vars = {"SWISS_BY_AGE", "CANTON_BASE_PREMIUM", "SUBSIDY_LINKS", "DISCOUNT"}
    target_funcs = {"cost_group_key", "own_share"}

    selected = []
    for node in tree.body:
        if isinstance(node, ast.Assign):
            names = {t.id for t in node.targets if isinstance(t, ast.Name)}
            if names & target_vars:
                selected.append(node)
        elif isinstance(node, ast.FunctionDef) and node.name in target_funcs:
            selected.append(node)

    module = ast.Module(body=selected, type_ignores=[])
    namespace = {}
    exec(compile(module, str(APP_PATH), "exec"), namespace)
    return namespace


APP = _load_pure_app_symbols()
DISCOUNT = APP["DISCOUNT"]
CANTON_BASE_PREMIUM = APP["CANTON_BASE_PREMIUM"]
SUBSIDY_LINKS = APP["SUBSIDY_LINKS"]
SWISS_BY_AGE = APP["SWISS_BY_AGE"]
own_share = APP["own_share"]
cost_group_key = APP["cost_group_key"]


def test_statutory_max_franchise_discounts_kvv_art_95():
    """Art. 95 para. 2bis KVV caps annual franchise discounts at 70% of (f - 300)."""
    expected = {
        300: 0.0,
        500: 140.0,
        1000: 490.0,
        1500: 840.0,
        2000: 1190.0,
        2500: 1540.0,
    }
    assert DISCOUNT == pytest.approx(expected, abs=1e-6)


@pytest.mark.parametrize(
    "costs,franchise,expected",
    [
        (0, 300, 0.0),
        (200, 300, 200.0),
        (300, 300, 300.0),
        (609, 300, 330.9),          # Lea at CHF 300 franchise
        (609, 2500, 609.0),         # Lea at CHF 2,500 franchise
        (6000, 300, 870.0),         # Marco at CHF 300 franchise (300 + 570)
        (6000, 2500, 2850.0),       # Marco at CHF 2,500 franchise (2500 + 350)
        (10000, 300, 1000.0),       # Capped at 300 + 700 = 1,000
        (20000, 2500, 3200.0),      # Capped at 2,500 + 700 = 3,200
    ],
)
def test_own_share_kvg_art_64_and_kvv_art_103(costs, franchise, expected):
    """Annual cost sharing equals min(costs, f) + min(10% of excess, CHF 700)."""
    assert own_share(costs, franchise) == pytest.approx(expected, abs=1e-6)


def test_break_even_between_300_and_2500_franchise():
    """At CHF 412/month base premium, CHF 300 and CHF 2,500 break even near CHF 2,011."""
    base_annual = CANTON_BASE_PREMIUM["CH_AVG"] * 12

    def total(costs, f):
        return base_annual - DISCOUNT[f] + own_share(costs, f)

    assert total(2000, 2500) < total(2000, 300)
    assert total(2020, 300) < total(2020, 2500)


def test_cost_group_key_covers_all_eight_leaves():
    """Depth-3 decision tree maps inputs into all 8 documented cost groups."""
    samples = [
        (27, 22.0, False, "ns_28"),
        (35, 24.0, False, "ns_42"),
        (50, 26.0, False, "ns_53"),
        (55, 31.0, False, "ns_54"),
        (30, 25.0, True, "s_l30_44"),
        (50, 25.0, True, "s_l30_45"),
        (30, 32.0, True, "s_g30_42"),
        (50, 32.0, True, "s_g30_43"),
    ]
    seen = set()
    for age, bmi, smoker, expected_key in samples:
        key = cost_group_key(age, bmi, smoker)
        assert key == expected_key
        seen.add(key)
    assert len(seen) == 8


def test_swiss_age_brackets_cover_18_to_64_continuously():
    """SWISS_BY_AGE covers every integer adult age from 18 to 64 with no gaps."""
    for age in range(18, 65):
        matches = [v for (lo, hi), v in SWISS_BY_AGE.items() if lo <= age <= hi]
        assert len(matches) == 1, f"Age {age} matched {len(matches)} brackets"


def test_canton_data_and_subsidy_links_aligned():
    """Every canton in CANTON_BASE_PREMIUM has a subsidy URL and 4-language labels."""
    cantons = set(CANTON_BASE_PREMIUM.keys())
    assert set(SUBSIDY_LINKS.keys()) == cantons
    for lang in ("EN", "DE", "FR", "IT"):
        assert set(CANTON_LABELS[lang].keys()) == cantons


def test_translations_have_complete_four_language_parity():
    """EN, DE, FR, and IT translation dictionaries contain identical keys."""
    assert set(T.keys()) == {"EN", "DE", "FR", "IT"}
    en_keys = set(T["EN"].keys())
    en_groups = set(T["EN"]["groups"].keys())
    for lang in ("DE", "FR", "IT"):
        assert set(T[lang].keys()) == en_keys, f"Key mismatch in {lang}"
        assert set(T[lang]["groups"].keys()) == en_groups, f"Group key mismatch in {lang}"
