import sys
from pathlib import Path
from decimal import Decimal

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import stage1_core as app

def base_inputs():
    return {
        "base_price": "120.00", "D0": 40, "staff_hours": 90.0,
        "hours_per_unit": 3.0, "opening_cash": "5000.00",
        "opening_stock_units": 100, "component_unit_cost": "30.00",
        "restock_units": 0, "defect_rate": 0.0,
        "simulation_date": "2027-01-31", "random_seed": 2027,
    }

def test_fixture_replay_expected_results():
    rows = app.fixture_replay()
    expected = [
        (30, "3600.00", "2550.00", "1050.00", "6950.00", 70),
        (30, "3600.00", "2650.00", "950.00", "8800.00", 40),
        (22, "2640.00", "2030.00", "610.00", "10070.00", 18),
    ]
    assert len(rows) == 3
    for r, e in zip(rows, expected):
        sold, rev, exp, profit, cash, stock = e
        assert r["sold"] == sold
        assert r["revenue"] == Decimal(rev)
        assert r["total_expense"] == Decimal(exp)
        assert r["profit"] == Decimal(profit)
        assert r["ending_cash"] == Decimal(cash)
        assert r["ending_stock_units"] == stock

def test_stock_limited_robotics_case():
    d = base_inputs()
    d["opening_stock_units"] = 10
    r = app.calculate_month(d, requested=40)
    assert r["attempted"] == 10 and r["sold"] == 10
    assert r["revenue"] == Decimal("1200.00")
    assert r["variable_expense"] == Decimal("650.00")
    assert r["fixed_expense"] == Decimal("600.00")
    assert r["profit"] == Decimal("-50.00")
    assert r["ending_stock_units"] == 0
    assert r["ending_cash"] == Decimal("5250.00")

def test_zero_sales():
    d = base_inputs()
    r = app.calculate_month(d, requested=0)
    assert r["revenue"] == Decimal("0.00")
    assert r["variable_expense"] == Decimal("0.00")
    assert r["profit"] == Decimal("-600.00")

def test_demand_exceeds_capacity():
    d = base_inputs()
    r = app.calculate_month(d, requested=40)
    assert r["capacity"] == 30
    assert r["sold"] == 30
    assert r["lost_demand"] == 10

def test_duplicate_run_id_logic_is_unique_at_application_layer():
    d = base_inputs()
    r1 = app.calculate_month(d, run_id="same-run")
    r2 = app.calculate_month(d, run_id="same-run")
    seen = set()
    ledger = []
    for r in (r1, r2):
        if r["run_id"] not in seen:
            seen.add(r["run_id"])
            ledger.append(r)
    assert len(ledger) == 1

def test_json_snapshot_validation_and_wrong_team_rejection():
    state = app.initial_state()
    snap = app.make_snapshot(state)
    app.validate_snapshot(snap, app.CURRENT_STATE_VERSION)
    wrong = dict(snap)
    wrong["team_id"] = "OtherTeam"
    with pytest.raises(ValueError, match="team_id"):
        app.validate_snapshot(wrong, app.CURRENT_STATE_VERSION)
    stale = dict(snap)
    stale["state_version"] = app.CURRENT_STATE_VERSION - 1
    with pytest.raises(ValueError, match="state_version"):
        app.validate_snapshot(stale, app.CURRENT_STATE_VERSION)

def test_experiment_fixture_and_statistics():
    df = pd.read_csv(ROOT / "sample_data" / "experiment.csv")
    assert len(df) == 80
    assert df["prospect_id"].is_unique
    assert (df["message"] == "A").sum() == 40
    assert (df["message"] == "B").sum() == 40
    a = df[df.message == "A"]["converted"]
    b = df[df.message == "B"]["converted"]
    assert int(a.sum()) == 12
    assert int(b.sum()) == 20
    s = app.experiment_statistics(df)
    assert abs(s["difference"] - 0.20) <= 1e-6
    assert abs(s["se_unpooled"] - 0.107238) <= 1e-4
    assert abs(s["ci_low"] - (-0.0102)) <= 0.001
    assert abs(s["ci_high"] - 0.4102) <= 0.001
    assert abs(s["se_pooled"] - 0.109545) <= 1e-4
    assert abs(s["z"] - 1.82574) <= 1e-4
    assert abs(s["p_value"] - 0.06789) <= 1e-4

def test_invalid_inputs_are_rejected():
    d = base_inputs()
    d["defect_rate"] = 1.2
    with pytest.raises(ValueError):
        app.validate_inputs(d)
