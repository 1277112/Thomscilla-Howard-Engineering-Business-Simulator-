from __future__ import annotations
import json, math, uuid
from datetime import date, datetime
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
import pandas as pd
from scipy.stats import norm

APP_DIR = Path(__file__).parent
FIXTURE_PATH = APP_DIR / "sample_data" / "monthly_fixture.csv"
TEAM_ID = "Team27"
PATHWAY_ID = "ROB-4"
COURSE = "AP Statistics"
CURRENCY = "USD"
CURRENT_STATE_VERSION = 1
DEFAULTS = {
    "base_price": "120.00", "D0": 40, "staff_hours": 90.0,
    "hours_per_unit": 3.0, "opening_cash": "5000.00",
    "opening_stock_units": 100, "component_unit_cost": "30.00",
    "restock_units": 0, "defect_rate": 0.0,
    "simulation_date": date(2027, 1, 31).isoformat(), "random_seed": 2027,
}
VARIABLE_COSTS = {
    "components_COGS": Decimal("30.00"), "assembly_labor": Decimal("20.00"),
    "packaging": Decimal("10.00"), "warranty_consumables": Decimal("5.00"),
}
FIXED_COSTS = {
    "workspace": Decimal("250.00"), "software": Decimal("100.00"),
    "equipment_maintenance": Decimal("150.00"), "admin": Decimal("100.00"),
}

def money(value):
    return Decimal(str(value)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)

def validate_inputs(data):
    if money(data["base_price"]) <= 0: raise ValueError("Kit price must be greater than $0.")
    for key in ("D0", "opening_stock_units", "restock_units"):
        if int(data[key]) < 0: raise ValueError(f"{key} must be a nonnegative integer.")
    if float(data["staff_hours"]) < 0: raise ValueError("staff_hours must be nonnegative.")
    if float(data["hours_per_unit"]) <= 0: raise ValueError("Hours per unit must be greater than zero.")
    if money(data["opening_cash"]) < 0 or money(data["component_unit_cost"]) < 0:
        raise ValueError("Cash and component unit cost must be nonnegative.")
    if not 0 <= float(data["defect_rate"]) <= 1: raise ValueError("Defect rate must be between 0 and 1.")
    date.fromisoformat(str(data["simulation_date"]))

def calculate_month(data, requested=None, capacity_override=None, ad_cost=0, run_id=None):
    validate_inputs(data)
    requested = int(data["D0"] if requested is None else requested)
    if requested < 0: raise ValueError("Requested units must be nonnegative.")
    capacity = math.floor(float(data["staff_hours"]) / float(data["hours_per_unit"])) if capacity_override is None else int(capacity_override)
    if capacity < 0: raise ValueError("Capacity cannot be negative.")
    stock, restock = int(data["opening_stock_units"]), int(data["restock_units"])
    attempted = min(requested, capacity, stock + restock)
    failed = math.floor(attempted * float(data["defect_rate"]))
    sold, lost_demand = attempted - failed, max(0, requested - attempted)
    price, component_cost = money(data["base_price"]), money(data["component_unit_cost"])
    variable_per_unit = sum(VARIABLE_COSTS.values(), Decimal("0.00"))
    fixed_expense, marketing = sum(FIXED_COSTS.values(), Decimal("0.00")), money(ad_cost)
    revenue = money(price * sold)
    variable_expense = money(variable_per_unit * attempted)
    total_expense = money(variable_expense + fixed_expense + marketing)
    profit = money(revenue - total_expense)
    non_component_cash = money((variable_per_unit - component_cost) * attempted)
    restock_cash = money(component_cost * restock)
    ending_cash = money(money(data["opening_cash"]) + revenue - non_component_cash - restock_cash - fixed_expense - marketing)
    ending_stock = stock + restock - attempted
    return {
        "run_id": run_id or str(uuid.uuid4()), "date": str(data["simulation_date"]),
        "requested": requested, "capacity": capacity, "attempted": attempted,
        "failed": failed, "sold": sold, "lost_demand": lost_demand,
        "revenue": revenue, "variable_expense": variable_expense,
        "fixed_expense": fixed_expense, "marketing": marketing,
        "total_expense": total_expense, "profit": profit, "ending_cash": ending_cash,
        "ending_stock_units": ending_stock, "ending_inventory_value": money(component_cost * ending_stock),
        "restock_units": restock,
    }

def experiment_statistics(df):
    a, b = df[df.message == "A"]["converted"].astype(int), df[df.message == "B"]["converted"].astype(int)
    n_a, n_b, x_a, x_b = len(a), len(b), int(a.sum()), int(b.sum())
    p_a, p_b = x_a/n_a, x_b/n_b
    diff = p_b-p_a
    se_unpooled = math.sqrt(p_a*(1-p_a)/n_a + p_b*(1-p_b)/n_b)
    ci = (diff-1.96*se_unpooled, diff+1.96*se_unpooled)
    pooled = (x_a+x_b)/(n_a+n_b)
    se_pooled = math.sqrt(pooled*(1-pooled)*(1/n_a+1/n_b))
    z = diff/se_pooled
    return {"n_a":n_a,"n_b":n_b,"x_a":x_a,"x_b":x_b,"p_a":p_a,"p_b":p_b,
            "difference":diff,"se_unpooled":se_unpooled,"ci_low":ci[0],"ci_high":ci[1],
            "se_pooled":se_pooled,"z":z,"p_value":2*(1-norm.cdf(abs(z)))}

def make_snapshot(state):
    return {
        "team_id": TEAM_ID, "course": COURSE, "pathway_id": PATHWAY_ID,
        "snapshot_id": state["snapshot_id"], "state_version": state["state_version"],
        "simulation_date": state["inputs"]["simulation_date"], "base_period":"monthly",
        "working_days":20,"currency":CURRENCY,"level_by_skill":state["level_by_skill"],
        "assumptions":["All business values are fictional teaching defaults."],
        "sources":["Career Venture Lab Student Handbook; ROB-4 package."],
        "offerings":[{"offering_id":"ROBOT-KIT-001","name":"Introductory robot kit","unit_price":str(state["inputs"]["base_price"])}],
        "funding":[{"type":"owner_contribution","amount":"12000.00"},{"type":"opening_cash","amount":str(state["inputs"]["opening_cash"])}],
        "cost_lines":{"per_attempted_unit":{k:str(v) for k,v in VARIABLE_COSTS.items()},"monthly_fixed":{k:str(v) for k,v in FIXED_COSTS.items()}},
        "capacity":{"staff_hours":state["inputs"]["staff_hours"],"hours_per_unit":state["inputs"]["hours_per_unit"],
                    "opening_stock_units":state["inputs"]["opening_stock_units"],"restock_units":state["inputs"]["restock_units"],
                    "defect_rate":state["inputs"]["defect_rate"]},
        "inputs":state["inputs"],"ledger":state["ledger"],"campaigns":[],"decisions":state["decisions"],
        "seen_run_ids":state["seen_run_ids"],
    }

def validate_snapshot(snapshot, expected_version):
    required=["team_id","course","pathway_id","snapshot_id","state_version","simulation_date","currency","inputs","ledger","decisions"]
    missing=[k for k in required if k not in snapshot]
    if missing: raise ValueError("Snapshot missing required fields: "+", ".join(missing))
    if snapshot["team_id"] != TEAM_ID: raise ValueError("Import rejected: team_id must equal Team27.")
    if snapshot["pathway_id"] != PATHWAY_ID or snapshot["course"] != COURSE:
        raise ValueError("Import rejected: course or pathway does not match this project.")
    if int(snapshot["state_version"]) != int(expected_version):
        raise ValueError(f"Import rejected: stale or unexpected state_version. Expected {expected_version}; received {snapshot['state_version']}.")
    if not isinstance(snapshot["ledger"],list) or not isinstance(snapshot["decisions"],list):
        raise ValueError("Snapshot ledger and decisions must be lists.")
    validate_inputs(snapshot["inputs"])
    ids=[]
    for row in snapshot["ledger"]:
        for key in ("transaction_id","date","event_type","amount","quantity","state_version"):
            if key not in row: raise ValueError(f"Ledger row missing {key}.")
        date.fromisoformat(row["date"])
        if Decimal(str(row["amount"])) < 0 or int(row["quantity"]) < 0:
            raise ValueError("Ledger amounts and quantities must be nonnegative.")
        ids.append(row["transaction_id"])
    if len(ids)!=len(set(ids)): raise ValueError("Import rejected: duplicate transaction IDs.")
    run_ids=[r.get("run_id") for r in snapshot["ledger"] if r.get("run_id")]
    if len(run_ids)!=len(set(run_ids)): raise ValueError("Import rejected: duplicate run IDs.")

def fixture_replay():
    df=pd.read_csv(FIXTURE_PATH)
    inputs=dict(DEFAULTS)
    inputs.update({"opening_cash":"5000.00","opening_stock_units":100,"restock_units":0,"defect_rate":0.0})
    cash,stock=Decimal("5000.00"),100
    results=[]
    for row in df.to_dict("records"):
        inputs["opening_cash"],inputs["opening_stock_units"]=str(cash),stock
        inputs["simulation_date"]=f"{row['month']}-28"
        result=calculate_month(inputs,requested=int(row["requested"]),capacity_override=int(row["capacity_override"]),ad_cost=money(row["ad_cost"]))
        cash,stock=result["ending_cash"],result["ending_stock_units"]
        results.append(result)
    return results

def initial_state():
    return {"snapshot_id":"Team27-ROB4-v1","state_version":CURRENT_STATE_VERSION,"inputs":dict(DEFAULTS),
            "ledger":[],"decisions":[],"seen_run_ids":[],"level_by_skill":{"AP Statistics":"Advanced"},
            "level_history":[{"course":COURSE,"level":"Advanced","approved":True,"saved_at":datetime.now().isoformat(timespec="seconds")}]}
