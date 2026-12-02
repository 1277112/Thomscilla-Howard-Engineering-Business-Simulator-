from __future__ import annotations

import json
import math
import uuid
from datetime import date, datetime
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from scipy.stats import norm

APP_DIR = Path(__file__).parent
FIXTURE_PATH = APP_DIR / "sample_data" / "monthly_fixture.csv"
EXPERIMENT_PATH = APP_DIR / "sample_data" / "experiment.csv"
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
    "simulation_date": date(2027, 1, 31).isoformat(),
    "random_seed": 2027,
}

VARIABLE_COSTS = {
    "components_COGS": Decimal("30.00"),
    "assembly_labor": Decimal("20.00"),
    "packaging": Decimal("10.00"),
    "warranty_consumables": Decimal("5.00"),
}
FIXED_COSTS = {
    "workspace": Decimal("250.00"),
    "software": Decimal("100.00"),
    "equipment_maintenance": Decimal("150.00"),
    "admin": Decimal("100.00"),
}

def money(value) -> Decimal:
    return Decimal(str(value)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)

def fmt_money(value) -> str:
    return f"${money(value):,.2f}"

def validate_inputs(data: dict) -> None:
    if money(data["base_price"]) <= 0:
        raise ValueError("Kit price must be greater than $0.")
    for key in ("D0", "opening_stock_units", "restock_units"):
        if int(data[key]) < 0:
            raise ValueError(f"{key} must be a nonnegative integer.")
    for key in ("staff_hours",):
        if float(data[key]) < 0:
            raise ValueError(f"{key} must be nonnegative.")
    if float(data["hours_per_unit"]) <= 0:
        raise ValueError("Hours per unit must be greater than zero.")
    if money(data["opening_cash"]) < 0 or money(data["component_unit_cost"]) < 0:
        raise ValueError("Cash and component unit cost must be nonnegative.")
    if not 0 <= float(data["defect_rate"]) <= 1:
        raise ValueError("Defect rate must be between 0 and 1.")
    date.fromisoformat(str(data["simulation_date"]))

def calculate_month(data: dict, requested=None, capacity_override=None,
                    ad_cost=0, run_id=None) -> dict:
    validate_inputs(data)
    requested = int(data["D0"] if requested is None else requested)
    if requested < 0:
        raise ValueError("Requested units must be nonnegative.")
    capacity = (math.floor(float(data["staff_hours"]) / float(data["hours_per_unit"]))
                if capacity_override is None else int(capacity_override))
    if capacity < 0:
        raise ValueError("Capacity cannot be negative.")
    stock = int(data["opening_stock_units"])
    restock = int(data["restock_units"])
    attempted = min(requested, capacity, stock + restock)
    failed = math.floor(attempted * float(data["defect_rate"]))
    sold = attempted - failed
    lost_demand = max(0, requested - attempted)

    price = money(data["base_price"])
    component_cost = money(data["component_unit_cost"])
    variable_per_unit = sum(VARIABLE_COSTS.values(), Decimal("0.00"))
    fixed_expense = sum(FIXED_COSTS.values(), Decimal("0.00"))
    marketing = money(ad_cost)
    revenue = money(price * sold)
    variable_expense = money(variable_per_unit * attempted)
    total_expense = money(variable_expense + fixed_expense + marketing)
    operating_profit = money(revenue - total_expense)

    non_component_cash = money((variable_per_unit - component_cost) * attempted)
    restock_cash = money(component_cost * restock)
    ending_cash = money(
        money(data["opening_cash"]) + revenue - non_component_cash -
        restock_cash - fixed_expense - marketing
    )
    ending_stock = stock + restock - attempted
    ending_inventory_value = money(component_cost * ending_stock)

    return {
        "run_id": run_id or str(uuid.uuid4()),
        "date": str(data["simulation_date"]),
        "requested": requested, "capacity": capacity, "attempted": attempted,
        "failed": failed, "sold": sold, "lost_demand": lost_demand,
        "revenue": revenue, "variable_expense": variable_expense,
        "fixed_expense": fixed_expense, "marketing": marketing,
        "total_expense": total_expense, "profit": operating_profit,
        "ending_cash": ending_cash, "ending_stock_units": ending_stock,
        "ending_inventory_value": ending_inventory_value,
        "restock_units": restock,
    }

def experiment_statistics(df: pd.DataFrame) -> dict:
    a = df[df.message == "A"]["converted"].astype(int)
    b = df[df.message == "B"]["converted"].astype(int)
    n_a, n_b = len(a), len(b)
    x_a, x_b = int(a.sum()), int(b.sum())
    p_a, p_b = x_a / n_a, x_b / n_b
    diff = p_b - p_a
    se_unpooled = math.sqrt(p_a*(1-p_a)/n_a + p_b*(1-p_b)/n_b)
    ci = (diff - 1.96*se_unpooled, diff + 1.96*se_unpooled)
    pooled = (x_a+x_b)/(n_a+n_b)
    se_pooled = math.sqrt(pooled*(1-pooled)*(1/n_a+1/n_b))
    z = diff/se_pooled
    p_value = 2*(1-norm.cdf(abs(z)))
    return {
        "n_a": n_a, "n_b": n_b, "x_a": x_a, "x_b": x_b,
        "p_a": p_a, "p_b": p_b, "difference": diff,
        "se_unpooled": se_unpooled, "ci_low": ci[0], "ci_high": ci[1],
        "se_pooled": se_pooled, "z": z, "p_value": p_value,
    }

def make_snapshot(state: dict) -> dict:
    return {
        "team_id": TEAM_ID, "course": COURSE, "pathway_id": PATHWAY_ID,
        "snapshot_id": state["snapshot_id"],
        "state_version": state["state_version"],
        "simulation_date": state["inputs"]["simulation_date"],
        "base_period": "monthly", "working_days": 20, "currency": CURRENCY,
        "level_by_skill": state["level_by_skill"],
        "assumptions": ["All business values are fictional teaching defaults."],
        "sources": ["Career Venture Lab Student Handbook; ROB-4 package."],
        "offerings": [{"offering_id": "ROBOT-KIT-001",
                       "name": "Introductory robot kit",
                       "unit_price": str(state["inputs"]["base_price"])}],
        "funding": [{"type": "owner_contribution", "amount": "12000.00"},
                    {"type": "opening_cash", "amount": str(state["inputs"]["opening_cash"])}],
        "cost_lines": {
            "per_attempted_unit": {k: str(v) for k, v in VARIABLE_COSTS.items()},
            "monthly_fixed": {k: str(v) for k, v in FIXED_COSTS.items()},
        },
        "capacity": {
            "staff_hours": state["inputs"]["staff_hours"],
            "hours_per_unit": state["inputs"]["hours_per_unit"],
            "opening_stock_units": state["inputs"]["opening_stock_units"],
            "restock_units": state["inputs"]["restock_units"],
            "defect_rate": state["inputs"]["defect_rate"],
        },
        "inputs": state["inputs"],
        "ledger": state["ledger"],
        "campaigns": [], "decisions": state["decisions"],
        "seen_run_ids": state["seen_run_ids"],
    }

def validate_snapshot(snapshot: dict, expected_version: int) -> None:
    required = ["team_id", "course", "pathway_id", "snapshot_id", "state_version",
                "simulation_date", "currency", "inputs", "ledger", "decisions"]
    missing = [k for k in required if k not in snapshot]
    if missing:
        raise ValueError("Snapshot missing required fields: " + ", ".join(missing))
    if snapshot["team_id"] != TEAM_ID:
        raise ValueError("Import rejected: team_id must equal Team27.")
    if snapshot["pathway_id"] != PATHWAY_ID or snapshot["course"] != COURSE:
        raise ValueError("Import rejected: course or pathway does not match this project.")
    if int(snapshot["state_version"]) != int(expected_version):
        raise ValueError(f"Import rejected: stale or unexpected state_version. Expected {expected_version}; received {snapshot['state_version']}.")
    if not isinstance(snapshot["ledger"], list) or not isinstance(snapshot["decisions"], list):
        raise ValueError("Snapshot ledger and decisions must be lists.")
    inputs = snapshot["inputs"]
    validate_inputs(inputs)
    ids = []
    for row in snapshot["ledger"]:
        for key in ("transaction_id", "date", "event_type", "amount", "quantity", "state_version"):
            if key not in row:
                raise ValueError(f"Ledger row missing {key}.")
        date.fromisoformat(row["date"])
        if Decimal(str(row["amount"])) < 0 or int(row["quantity"]) < 0:
            raise ValueError("Ledger amounts and quantities must be nonnegative.")
        ids.append(row["transaction_id"])
    if len(ids) != len(set(ids)):
        raise ValueError("Import rejected: duplicate transaction IDs.")
    run_ids = [r.get("run_id") for r in snapshot["ledger"] if r.get("run_id")]
    if len(run_ids) != len(set(run_ids)):
        raise ValueError("Import rejected: duplicate run IDs.")

def fixture_replay() -> list[dict]:
    df = pd.read_csv(FIXTURE_PATH)
    inputs = dict(DEFAULTS)
    inputs.update({"opening_cash": "5000.00", "opening_stock_units": 100,
                   "restock_units": 0, "defect_rate": 0.0})
    cash = Decimal("5000.00")
    stock = 100
    results = []
    for row in df.to_dict("records"):
        inputs["opening_cash"] = str(cash)
        inputs["opening_stock_units"] = stock
        inputs["simulation_date"] = f"{row['month']}-28"
        result = calculate_month(inputs, requested=int(row["requested"]),
                                 capacity_override=int(row["capacity_override"]),
                                 ad_cost=money(row["ad_cost"]))
        cash, stock = result["ending_cash"], result["ending_stock_units"]
        results.append(result)
    return results

def initial_state():
    return {
        "snapshot_id": "Team27-ROB4-v1",
        "state_version": CURRENT_STATE_VERSION,
        "inputs": dict(DEFAULTS),
        "ledger": [],
        "decisions": [],
        "seen_run_ids": [],
        "level_by_skill": {"AP Statistics": "Advanced"},
        "level_history": [{"course": COURSE, "level": "Advanced",
                           "approved": True, "saved_at": datetime.now().isoformat(timespec="seconds")}],
    }

st.set_page_config(page_title="Team27 ROB-4 Career Venture Lab", layout="wide")
if "state" not in st.session_state:
    st.session_state.state = initial_state()
state = st.session_state.state

st.title("Career Venture Lab")
st.caption("Team27 · AP Statistics · ROB-4 Engineering / Robotics · Stage 1")
st.info("Fictional educational simulation only. No real customers, real money, or real payments.")

with st.sidebar:
    st.header("Project configuration")
    st.write("**Team:** Team27")
    st.write("**Business:** Robotics Kit and Repair Studio")
    st.write("**Course / level:** AP Statistics · Advanced")
    st.write("**Current phase:** Stage 1")
    st.divider()
    st.write("**Stage 2+ placeholders**")
    st.caption("AI role tabs, full report center, costed marketing studio, assessment panel, optional storefront/API are not implemented.")

tabs = st.tabs(["Overview", "Inputs and Funding", "Math Skills and Levels",
                "Customers / Operations / Finance", "Decisions", "Save / Restore", "Fixture Tests"])

with tabs[0]:
    st.subheader("Business overview")
    st.write("Primary offering: **Introductory robot kit — $120.00 per kit**")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Requested units / month", state["inputs"]["D0"])
    cap = math.floor(float(state["inputs"]["staff_hours"]) / float(state["inputs"]["hours_per_unit"]))
    c2.metric("Derived capacity", cap)
    c3.metric("Opening component sets", state["inputs"]["opening_stock_units"])
    c4.metric("Ledger transactions", len(state["ledger"]))
    st.markdown("**Stage 1 status**")
    st.write("Inputs, deterministic calculations, ledger, JSON save/restore, Math Skills panel, and fixture tests are included.")
    st.write("**Not included yet:** AI specialists, marketing campaign launch, full report center, graded assessments, storefront, and API automation.")
    st.markdown("**Advanced AP Statistics business question:** How much evidence does the synthetic A/B experiment provide that message B changes the probability of a prospect purchasing a robotics kit, and how should uncertainty inform planning without changing actual sales records?")

with tabs[1]:
    st.subheader("Inputs and funding")
    inp = state["inputs"]
    with st.form("business_inputs"):
        col1, col2, col3 = st.columns(3)
        with col1:
            base_price = st.number_input("Kit price (USD)", min_value=0.01, value=float(inp["base_price"]), step=1.0)
            requested = st.number_input("Requested units per month (D0)", min_value=0, value=int(inp["D0"]), step=1)
            staff_hours = st.number_input("Productive staff hours / month", min_value=0.0, value=float(inp["staff_hours"]), step=1.0)
        with col2:
            hours_per_unit = st.number_input("Hours per kit", min_value=0.01, value=float(inp["hours_per_unit"]), step=0.25)
            opening_cash = st.number_input("Post-startup opening cash (USD)", min_value=0.0, value=float(inp["opening_cash"]), step=100.0)
            opening_stock = st.number_input("Opening component sets", min_value=0, value=int(inp["opening_stock_units"]), step=1)
        with col3:
            component_cost = st.number_input("Component cost per set (USD)", min_value=0.0, value=float(inp["component_unit_cost"]), step=1.0)
            restock = st.number_input("Paid restock units this month", min_value=0, value=int(inp["restock_units"]), step=1)
            defect_rate = st.number_input("Defect rate", min_value=0.0, max_value=1.0, value=float(inp["defect_rate"]), step=0.01, format="%.2f")
        sim_date = st.date_input("Simulation date", value=date.fromisoformat(inp["simulation_date"]))
        if st.form_submit_button("Save business inputs"):
            candidate = {
                "base_price": str(money(base_price)), "D0": int(requested),
                "staff_hours": float(staff_hours), "hours_per_unit": float(hours_per_unit),
                "opening_cash": str(money(opening_cash)), "opening_stock_units": int(opening_stock),
                "component_unit_cost": str(money(component_cost)), "restock_units": int(restock),
                "defect_rate": float(defect_rate), "simulation_date": sim_date.isoformat(),
                "random_seed": int(inp.get("random_seed", 2027)),
            }
            try:
                validate_inputs(candidate)
                state["inputs"] = candidate
                st.success("Inputs saved. No simulation transaction has been created.")
            except Exception as exc:
                st.error(str(exc))
    st.markdown("**Funding and opening balance context (handbook defaults)**")
    st.write("Owner contribution: $12,000 · Equipment assets: $4,000 · Pre-opening expense: $0 · Opening inventory: $3,000 (100 sets) · Post-startup cash: $5,000 · Retained earnings: $0.")
    st.caption("Startup equipment and startup inventory are not expensed or paid a second time. Opening cash is spendable cash after startup.")

with tabs[2]:
    st.subheader("Math Skills and Levels")
    st.write("**Selected course:** AP Statistics")
    skill = st.selectbox("Named skill", [
        "Comparing two proportions and interpreting uncertainty",
        "Study design, random assignment, and generalizability",
        "Power and sample-size sensitivity",
    ])
    selected_level = st.selectbox("Challenge level", ["Foundation", "Applied", "Advanced"], index=2)
    st.write("**Teacher approval:** Advanced — approved for Team27 ROB-4.")
    st.write("**Business question:** Does message B produce a different kit-purchase conversion proportion than message A in this fictional experiment?")
    st.latex(r"\hat p_A = x_A/n_A,\quad \hat p_B=x_B/n_B,\quad \hat p_B-\hat p_A")
    st.write("Variables: `message` (A/B, categorical); `converted` (0/1, categorical binary); `prospect_id` (synthetic identifier). Units: proportions are unitless; sample sizes are prospects.")
    st.write("Domain: proportions from 0 to 1; difference from -1 to 1. Conditions to discuss: random assignment, independence, and large-counts condition.")
    st.caption("Changing the level changes the task. Advanced adds reproducible power/sample-size sensitivity and conversion-economics scenarios. No statistical result changes the sales ledger.")
    exp_df = pd.read_csv(EXPERIMENT_PATH) if EXPERIMENT_PATH.exists() else None
    if exp_df is not None:
        stats = experiment_statistics(exp_df)
        st.markdown("**Fictional synthetic experiment data — not real market evidence**")
        st.write(f"Group A: {stats['x_a']}/{stats['n_a']} = {stats['p_a']:.3f}; Group B: {stats['x_b']}/{stats['n_b']} = {stats['p_b']:.3f}.")
        st.write(f"Difference (B − A): {stats['difference']:.3f}; 95% unpooled CI: [{stats['ci_low']:.4f}, {stats['ci_high']:.4f}].")
        st.write(f"Pooled two-sided z-test: z = {stats['z']:.5f}; p = {stats['p_value']:.5f}.")
        st.write("Interpretation: this sample shows an estimated 20-percentage-point difference. The interval includes zero and the p-value is about 0.068, so this experiment does not provide strong evidence at the 5% level. Do not interpret failure to reject as proof of equal conversion rates.")
        if selected_level == "Advanced":
            st.markdown("**Advanced: reproducible power / sample-size sensitivity**")
            seed = st.number_input("Simulation seed", min_value=0, value=2027, step=1)
            reps = st.slider("Monte Carlo repetitions", 500, 10000, 2000, 500)
            target_n = st.slider("Prospects per group", 20, 500, 100, 10)
            assumed_pa = st.slider("Scenario conversion rate A", 0.05, 0.80, 0.30, 0.05)
            assumed_pb = st.slider("Scenario conversion rate B", 0.05, 0.90, 0.50, 0.05)
            if st.button("Run reproducible sensitivity simulation"):
                rng = np.random.default_rng(int(seed))
                rejects = 0
                for _ in range(int(reps)):
                    xa = rng.binomial(target_n, assumed_pa)
                    xb = rng.binomial(target_n, assumed_pb)
                    pooled = (xa + xb) / (2 * target_n)
                    se = math.sqrt(max(pooled * (1-pooled) * (2/target_n), 1e-15))
                    zval = (xb/target_n - xa/target_n) / se
                    if 2*(1-norm.cdf(abs(zval))) < 0.05:
                        rejects += 1
                st.metric("Estimated rejection proportion (simulated power)", f"{rejects/reps:.3f}")
                st.caption("This is a Monte Carlo scenario result, not a guarantee and not a sales forecast.")
            st.markdown("**Confidence-bound conversion economics (illustrative only)**")
            price = float(state["inputs"]["base_price"])
            kits = st.number_input("Illustrative eligible prospects", min_value=0, value=100, step=10)
            lower = max(0.0, stats["ci_low"])
            upper = min(1.0, stats["ci_high"])
            st.write(f"At ${price:.2f} per kit, the CI endpoints correspond to approximately ${lower*kits*price:,.2f} to ${upper*kits*price:,.2f} in gross-revenue difference across {kits} hypothetical prospects, assuming one purchase per converted prospect.")
            st.caption("This is a conditional illustration, not profit, a forecast band, or evidence of future sales. It does not alter the ledger.")
    st.markdown("**Individual mastery transfer question**")
    st.info("State whether your data permit a causal conclusion, a population generalization, both, or neither. Defend the answer from the design, not from the p-value.")
    st.markdown("**Cross-course evidence context:** Test a sensor or controller model; explain how defect rates affect cost, safety, and customer experience.")
    st.markdown("**Required disruption for later modeling:** A supplier increases component costs by 15% and delays delivery one week.")

with tabs[3]:
    st.subheader("Customers / Operations / Finance — Stage 1 core")
    st.write("Normal mode derives capacity from staff hours. Fixture mode is separate and uses capacity overrides only for the supplied fixture.")
    col1, col2 = st.columns(2)
    with col1:
        run_id = st.text_input("Unique run ID", value=f"run-{uuid.uuid4().hex[:8]}")
    with col2:
        ad_cost = st.number_input("Own-business marketing expense for this simulated month (USD)", min_value=0.0, value=0.0, step=10.0)
    if st.button("Run one monthly simulation step"):
        if run_id in state["seen_run_ids"]:
            st.error("Duplicate run rejected: this run_id has already been used.")
        else:
            try:
                result = calculate_month(state["inputs"], ad_cost=ad_cost, run_id=run_id)
                row = {
                    "transaction_id": str(uuid.uuid4()),
                    "date": result["date"], "event_type": "monthly_simulation",
                    "category": "robot_kit_sales_and_costs",
                    "amount": str(result["revenue"]), "quantity": int(result["sold"]),
                    "unit_price": str(money(state["inputs"]["base_price"])),
                    "offering_id": "ROBOT-KIT-001", "campaign_id": None,
                    "financing_type": None, "state_version": state["state_version"],
                    "run_id": run_id, "profit": str(result["profit"]),
                    "ending_cash": str(result["ending_cash"]),
                    "ending_stock_units": result["ending_stock_units"],
                    "requested": result["requested"], "attempted": result["attempted"],
                    "failed": result["failed"], "lost_demand": result["lost_demand"],
                }
                state["ledger"].append(row)
                state["seen_run_ids"].append(run_id)
                state["decisions"].append({"date": result["date"], "run_id": run_id,
                                           "note": "Monthly simulation step recorded; student review required."})
                st.success("One simulated month recorded.")
                st.json({k: (str(v) if isinstance(v, Decimal) else v) for k, v in result.items()})
            except Exception as exc:
                st.error(str(exc))
    if state["ledger"]:
        ledger_df = pd.DataFrame(state["ledger"])
        st.dataframe(ledger_df, use_container_width=True)
        st.caption("Ledger entries are simulated records. Forecasts and synthetic experiments are not posted here.")

with tabs[4]:
    st.subheader("Decisions — basic Stage 1 log")
    st.write("This log records a note for student review; it does not approve or automatically advance the simulation.")
    decision_note = st.text_area("Student decision / explanation")
    if st.button("Save decision note"):
        if decision_note.strip():
            state["decisions"].append({"date": date.today().isoformat(),
                                       "note": decision_note.strip(),
                                       "status": "pending_student_review"})
            st.success("Decision note saved.")
    if state["decisions"]:
        st.json(state["decisions"])

with tabs[5]:
    st.subheader("Save / Restore JSON")
    snapshot = make_snapshot(state)
    payload = json.dumps(snapshot, indent=2)
    st.download_button("Download Team27 snapshot JSON", data=payload,
                       file_name=f"Team27_ROB4_{state['snapshot_id']}.json",
                       mime="application/json")
    uploaded = st.file_uploader("Restore a Team27 snapshot JSON", type=["json"])
    if uploaded is not None:
        if st.button("Validate and restore uploaded snapshot"):
            try:
                incoming = json.loads(uploaded.getvalue().decode("utf-8"))
                validate_snapshot(incoming, CURRENT_STATE_VERSION)
                state["snapshot_id"] = incoming["snapshot_id"]
                state["state_version"] = int(incoming["state_version"])
                state["inputs"] = incoming["inputs"]
                state["ledger"] = incoming["ledger"]
                state["decisions"] = incoming["decisions"]
                state["seen_run_ids"] = incoming.get("seen_run_ids", [
                    r["run_id"] for r in incoming["ledger"] if r.get("run_id")])
                state["level_by_skill"] = incoming.get("level_by_skill", {"AP Statistics": "Advanced"})
                st.success("Snapshot validated and restored.")
            except Exception as exc:
                st.error(str(exc))
    st.caption("Import rejects wrong team IDs, wrong course/pathway, stale versions, invalid dates, negative ledger amounts/quantities, and duplicate IDs. It never silently merges ledger entries.")

with tabs[6]:
    st.subheader("Fixture acceptance tests")
    st.warning("Fixture mode deliberately overrides capacity for the supplied test rows. It is separate from normal mode.")
    if st.button("Replay monthly fixture from opening state"):
        results = fixture_replay()
        view = []
        for r in results:
            view.append({
                "Month": r["date"][:7], "Sold": r["sold"],
                "Revenue": fmt_money(r["revenue"]),
                "Total expense": fmt_money(r["total_expense"]),
                "Profit": fmt_money(r["profit"]),
                "Closing cash": fmt_money(r["ending_cash"]),
                "Ending stock": r["ending_stock_units"],
            })
        st.dataframe(pd.DataFrame(view), use_container_width=True)
        st.caption("Fixture replay is a test only and does not post to the live simulation ledger.")
    st.write("Run the full automated suite from the project directory with `pytest -q`.")
    st.write("Expected checks: three-month fixture, stock-limited case, zero sales, demand above capacity, duplicate run ID, JSON validation, and AP Statistics experiment counts/inference.")

st.divider()
st.caption("Career Venture Lab · Stage 1 only · All business data are fictional. Review every result before using it in a class submission.")
