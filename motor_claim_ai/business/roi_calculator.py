"""Business-impact simulator. All inputs are presenter assumptions; outputs are
projections, not validated results. Processing-cost savings and leakage effects are
modelled SEPARATELY (faster is not automatically less leakage)."""
import copy

DEFAULTS = dict(
    monthly_claims=10_000, manual_cost=3_100, ai_cost=180, automation_share=0.45,
    human_review_cost=900, review_rate=0.25, error_rate=0.08, misroute_cost=18_000,
    manual_leakage_per_claim=2_400, ai_leakage_change=-0.15, implementation_cost=2_50_00_000,
    annual_run_cost=60_00_000, manual_cycle_days=12.0, ai_cycle_days=2.0,
)

def compute(a: dict):
    p = copy.deepcopy(DEFAULTS); p.update({k: float(v) for k, v in a.items() if k in DEFAULTS})
    n = p["monthly_claims"]; auto = n * p["automation_share"]
    reviewed = auto * p["review_rate"]
    # processing cost
    before = n * p["manual_cost"]
    after = (n - auto) * p["manual_cost"] + auto * p["ai_cost"] + reviewed * p["human_review_cost"]
    processing_saving = before - after
    # routing errors on automated claims cost money (e.g. supplements, re-inspections)
    error_cost = auto * (1 - p["review_rate"]) * p["error_rate"] * p["misroute_cost"]
    # leakage effect modelled separately - can be negative (worse) if presenter sets it so
    leakage_before = n * p["manual_leakage_per_claim"]
    leakage_after = leakage_before * (1 + p["ai_leakage_change"] * p["automation_share"])
    leakage_saving = leakage_before - leakage_after
    monthly_net = processing_saving - error_cost + leakage_saving - p["annual_run_cost"] / 12
    annual_net = monthly_net * 12
    roi = (annual_net * 3 - p["implementation_cost"]) / p["implementation_cost"] if p["implementation_cost"] else None
    payback = p["implementation_cost"] / monthly_net if monthly_net > 0 else None
    cycle_before = p["manual_cycle_days"]
    cycle_after = (1 - p["automation_share"]) * p["manual_cycle_days"] + p["automation_share"] * (
        (1 - p["review_rate"]) * p["ai_cycle_days"] + p["review_rate"] * (p["ai_cycle_days"] + 3))
    return dict(
        inputs=p,
        monthly=dict(processing_before=before, processing_after=after, processing_saving=processing_saving,
                     error_cost=error_cost, leakage_before=leakage_before, leakage_after=leakage_after,
                     leakage_saving=leakage_saving, run_cost=p["annual_run_cost"] / 12, net=monthly_net),
        annual_net=annual_net, roi_3yr=roi, payback_months=payback,
        stp_rate=p["automation_share"] * (1 - p["review_rate"]),
        manual_review_share=1 - p["automation_share"] * (1 - p["review_rate"]),
        assessor_visits_before=n, assessor_visits_after=n - auto,
        workload_reduction=auto / n, cycle_before=cycle_before, cycle_after=cycle_after,
        cost_per_claim_before=before / n, cost_per_claim_after=(after + error_cost) / n,
        waterfall=[dict(label="Manual processing cost", value=before),
                   dict(label="Automated claims saving", value=-(auto * (p["manual_cost"] - p["ai_cost"]))),
                   dict(label="Human review of AI cases", value=reviewed * p["human_review_cost"]),
                   dict(label="Cost of routing errors", value=error_cost),
                   dict(label="AI platform run cost", value=p["annual_run_cost"] / 12),
                   dict(label="Total with AI", value=after + error_cost + p["annual_run_cost"] / 12)])

SENS_KEYS = ["automation_share", "manual_cost", "ai_cost", "error_rate", "misroute_cost", "review_rate",
             "ai_leakage_change", "human_review_cost"]

def sensitivity(a: dict, swing=0.25):
    base = compute(a)["annual_net"]; out = []
    for k in SENS_KEYS:
        p = dict(DEFAULTS, **a); v = float(p[k])
        lo = compute(dict(p, **{k: v * (1 - swing)}))["annual_net"]
        hi = compute(dict(p, **{k: v * (1 + swing)}))["annual_net"]
        out.append(dict(key=k, low=lo - base, high=hi - base))
    return dict(base=base, swing=swing, items=sorted(out, key=lambda d: -abs(d["high"] - d["low"])))

def scenarios(a: dict):
    p = dict(DEFAULTS, **a)
    sc = {"Conservative": dict(automation_share=p["automation_share"] * 0.6, error_rate=p["error_rate"] * 1.5,
                                review_rate=min(1, p["review_rate"] * 1.4), ai_leakage_change=0),
          "Base case": {},
          "Optimistic": dict(automation_share=min(0.9, p["automation_share"] * 1.3), error_rate=p["error_rate"] * 0.7,
                             review_rate=p["review_rate"] * 0.7)}
    return {k: compute(dict(p, **v)) for k, v in sc.items()}
