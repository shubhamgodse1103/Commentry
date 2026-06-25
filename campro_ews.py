# =============================================================================
# campro_ews.py
# CAMPro+ — Early Warning Signals (EWS) and Supporting Functionalities
# =============================================================================
# Contains:
#   - Financial ratio computation (14 ratios)
#   - RAG threshold table and scoring
#   - Financial EWS rows builder
#   - Operational EWS rows builder
#   - Legal history extraction, feature computation, AI observations
#   - Legal EWS rows builder
#   - Credit rating extraction, feature computation, AI observations
#   - Credit EWS rows builder
#   - Management data extraction, AI observations, EWS rows builder
#   - Master EWS function: run_unified_ews_campro
# =============================================================================

import json
import math
import asyncio
from datetime import datetime
from collections import Counter
from typing import Dict, Any, List

from campro_config import (
    PROMPT_LOG,
    run_model,
    FileCacheManager, OpenAICacheTracker,
    safe,
)


# =============================================================================
# YEAR EXTRACTION
# =============================================================================

def extract_year(fin: dict) -> str | None:
    """Normalize the 'year' field of a financial record to a 4-digit string."""
    raw = str(fin.get("year", "")).strip()
    if "-" in raw:
        return raw.split("-")[0]
    if raw.isdigit() and len(raw) == 4:
        return raw
    if raw.upper().startswith("FY"):
        yr = raw.replace("FY", "").strip()
        if yr.isdigit():
            return "20" + yr[-2:]
    return None


# =============================================================================
# FINANCIAL RATIO COMPUTATION (14 RATIOS)
# =============================================================================

def compute_14_ratios(fin: dict) -> dict:
    """Compute all 14 EWS ratios from a single year's financial record."""
    r    = fin.get("ratios", {}) or {}
    bs   = fin.get("bs", {}) or {}
    pnl  = fin.get("pnl", {}) or {}
    cf   = fin.get("cash_flow", {}) or {}

    pnl_items = pnl.get("lineItems", {}) or {}
    subt      = bs.get("subTotals", {}) or {}

    def _safe(v):
        try:
            return float(v)
        except Exception:
            return None

    revenue  = _safe(pnl_items.get("net_revenue"))
    op       = _safe(pnl_items.get("operating_profit"))
    dep      = _safe(pnl_items.get("depreciation"))
    pat      = _safe(pnl_items.get("profit_after_tax"))
    interest = _safe(pnl_items.get("interest"))

    total_eq   = _safe(subt.get("total_equity"))
    total_debt = _safe(subt.get("total_debt"))
    cfo        = _safe(cf.get("cash_flows_from_used_in_operating_activities"))
    ipaid      = _safe(cf.get("interest_and_dividends_paid"))

    ratios: dict = {}

    # Liquidity
    ratios["Current Ratio"] = _safe(r.get("current_ratio"))
    ratios["Quick Ratio"]   = _safe(r.get("quick_ratio"))

    # Working capital days
    ratios["Debtor Days"]           = _safe(r.get("debtors_by_sales_days"))
    ratios["Inventory Days"]        = _safe(r.get("inventory_by_sales_days"))
    ratios["Payables Days"]         = _safe(r.get("payables_by_sales_days"))
    ratios["Cash Conversion Cycle"] = _safe(r.get("cash_conversion_cycle"))

    # EBITDA Margin
    if op is not None and dep is not None and revenue:
        ratios["EBITDA Margin"] = ((op + dep) / revenue) * 100
    else:
        ratios["EBITDA Margin"] = _safe(r.get("ebitda_margin"))

    # Net Margin
    if pat and revenue:
        ratios["Net Margin"] = pat / revenue * 100
    else:
        ratios["Net Margin"] = _safe(r.get("net_margin"))

    # ROCE
    if op and total_eq and total_debt:
        ratios["ROCE"] = op / (total_eq + total_debt) * 100
    else:
        ratios["ROCE"] = None

    # ROE
    if pat and total_eq:
        ratios["ROE"] = pat / total_eq * 100
    else:
        ratios["ROE"] = None

    # Interest Coverage Ratio
    if op and interest:
        ratios["Interest Coverage"] = op / interest
    else:
        ratios["Interest Coverage"] = _safe(r.get("interest_coverage_ratio"))

    # DSCR
    if op and dep and interest:
        ratios["DSCR"] = (op + dep) / interest
    else:
        ratios["DSCR"] = None

    # Debt/Equity
    if total_debt and total_eq:
        ratios["Debt/Equity"] = total_debt / total_eq
    else:
        ratios["Debt/Equity"] = _safe(r.get("debt_by_equity"))

    # CFO / Interest Paid
    if cfo and ipaid:
        ratios["CFO / Interest Paid"] = cfo / ipaid
    else:
        ratios["CFO / Interest Paid"] = None

    return ratios


# =============================================================================
# RAG THRESHOLDS
# =============================================================================
# Tuple: (red_threshold, amber_threshold, higher_is_better)

THRESHOLDS: dict = {
    "Current Ratio":        (1.3,  1.5,  True),
    "Quick Ratio":          (0.9,  1.2,  True),
    "Debtor Days":          (90,   60,   False),
    "Inventory Days":       (70,   50,   False),
    "Payables Days":        (70,   40,   False),
    "Cash Conversion Cycle":(180,  120,  False),
    "EBITDA Margin":        (8,    12,   True),
    "Net Margin":           (0,    5,    True),
    "ROCE":                 (2,    8,    True),
    "ROE":                  (0,    10,   True),
    "Interest Coverage":    (1,    2,    True),
    "DSCR":                 (1,    1.2,  True),
    "Debt/Equity":          (2,    1,    False),
    "CFO / Interest Paid":  (1,    1.5,  True),
}

DESIRED_ORDER = list(THRESHOLDS.keys())


# =============================================================================
# SCORING FUNCTION
# =============================================================================

def score_value(val, rule: tuple) -> str:
    """Return 'Red', 'Amber', or 'Green' for a ratio value given its threshold rule."""
    if val is None:
        return "Amber"
    red, amber, higher = rule
    v = float(val)
    if higher:
        if v <= red:   return "Red"
        if v <= amber: return "Amber"
        return "Green"
    else:
        if v >= red:   return "Red"
        if v >= amber: return "Amber"
        return "Green"


# =============================================================================
# TREND OBSERVATIONS
# =============================================================================

def generate_observations(year_data: dict) -> dict:
    """
    Compare latest year vs. previous year for all 14 ratios.
    Returns a dict of {ratio: observation_string}.
    """
    years = sorted(year_data.keys(), reverse=True)
    latest = years[0]
    ly   = year_data[latest]
    prev = year_data[years[1]] if len(years) > 1 else {}

    obs = {}
    for ratio in DESIRED_ORDER:
        cur = ly.get(ratio)
        prv = prev.get(ratio)

        if cur is None:
            obs[ratio] = "No data"
            continue
        if prv is None:
            obs[ratio] = f"Latest value: {cur:.2f}"
            continue

        _, _, higher_is_better = THRESHOLDS[ratio]
        if higher_is_better:
            if cur > prv:
                obs[ratio] = f"{ratio} ▲ from {prv:.2f} to {cur:.2f}."
            elif cur < prv:
                obs[ratio] = f"{ratio} ▼ from {prv:.2f} to {cur:.2f}."
            else:
                obs[ratio] = f"{ratio} ► at {cur:.2f}."
        else:
            # For "lower is better" ratios, ▲ means improvement (value went down)
            if cur < prv:
                obs[ratio] = f"{ratio} ▲ from {prv:.2f} to {cur:.2f}."
            elif cur > prv:
                obs[ratio] = f"{ratio} ▼ from {prv:.2f} to {cur:.2f}."
            else:
                obs[ratio] = f"{ratio} ► at {cur:.2f}."

    return obs


# =============================================================================
# FINANCIAL EWS ROWS
# =============================================================================

def build_financial_ews(latest_year: str, ratios: dict, flags: dict, observations: dict) -> list:
    """Build Financial EWS rows: (Category, Indicator, Observation, Flag)."""
    rows = []
    rows.append(("Financial", "Declining liquidity ratios",   observations["Current Ratio"],       flags["Current Ratio"]))
    rows.append(("Financial", "DSCR position",                observations["DSCR"],                 flags["DSCR"]))
    rows.append(("Financial", "Interest coverage trend",      observations["Interest Coverage"],    flags["Interest Coverage"]))
    rows.append(("Financial", "Debtor days trend",            observations["Debtor Days"],          flags["Debtor Days"]))
    rows.append(("Financial", "Inventory days trend",         observations["Inventory Days"],       flags["Inventory Days"]))
    rows.append(("Financial", "Profitability margin trend",   observations["EBITDA Margin"],        flags["EBITDA Margin"]))
    rows.append(("Financial", "Leverage position",            observations["Debt/Equity"],          flags["Debt/Equity"]))
    rows.append(("Financial", "Cash flow coverage",           observations["CFO / Interest Paid"],  flags["CFO / Interest Paid"]))
    return rows


# =============================================================================
# OPERATIONAL EWS ROWS
# =============================================================================

def build_operational_ews(latest_year: str, ratios: dict, flags: dict, observations: dict) -> list:
    """Build Operational EWS rows."""
    rows = []
    rows.append(("Operational", "Asset efficiency decline",
                 observations.get("ROCE", "No data"), flags.get("ROCE")))
    rows.append(("Operational", "Cash flow mismatch",
                 observations.get("CFO / Interest Paid", "No data"), flags.get("CFO / Interest Paid")))
    return rows


# =============================================================================
# LEGAL HISTORY EXTRACTION & FEATURE COMPUTATION
# =============================================================================

def extract_legal_history(data: dict) -> list:
    return data.get("data", {}).get("legal_history", []) or []


def compute_legal_features(cases: list) -> dict:
    courts      = Counter()
    categories  = Counter()
    types       = Counter()
    statuses    = Counter()
    ni138 = 0
    nclt  = 0

    for c in cases:
        courts[c.get("court", "Unknown")] += 1
        categories[c.get("case_category", "Unknown")] += 1
        types[c.get("case_type", "Unknown")] += 1
        statuses[c.get("case_status", "Unknown")] += 1

        num = str(c.get("case_number", "")).lower()
        cat = str(c.get("case_category", "")).lower()
        crt = str(c.get("court", "")).lower()

        if "138" in num or "ni act" in cat:
            ni138 += 1
        if "nclt" in crt:
            nclt += 1

    return {
        "total_cases":   len(cases),
        "top_courts":    courts.most_common(5),
        "status":        dict(statuses),
        "top_types":     types.most_common(5),
        "ni138_count":   ni138,
        "nclt_count":    nclt,
    }


# =============================================================================
# LEGAL AI OBSERVATIONS
# =============================================================================

async def generate_legal_observations(features: dict, model_type: str, model_name: str) -> list:
    """Ask the LLM for 3 short legal risk observations. Returns a list of 3 strings."""
    top_courts = [c[0] for c in features["top_courts"][:3]]
    tc_str     = ", ".join(top_courts) if top_courts else "various courts"
    pending    = features["status"].get("Pending", 0)

    prompt = f"""
Write THREE legal risk observations (25–35 words each).
Context:
Total cases: {features['total_cases']}
Pending: {pending}
NI Act cases: {features['ni138_count']}
Courts involved: {tc_str}

Return JSON ONLY:
{{"legal_observations":["...", "...", "..."]}}
"""
    PROMPT_LOG["legal_ews"] = prompt

    cache_manager = FileCacheManager()
    cache_tracker = OpenAICacheTracker()
    found, cached_resp, cache_info = cache_manager.check_cache(prompt)

    if found and cached_resp:
        cache_tracker.input_tokens  = cache_tracker.count_tokens(prompt)
        cache_tracker.output_tokens = cache_tracker.count_tokens(cached_resp)
        cache_tracker.cache_tokens_input  = cache_tracker.input_tokens
        cache_tracker.cache_tokens_output = cache_tracker.output_tokens
        cache_tracker.cache_hit_rate = 1.0
        cache_tracker.print_openai_exact_report(model_name, prompt, cached_resp, section_name="Legal EWS")
        try:
            return json.loads(cached_resp)["legal_observations"]
        except Exception:
            return ["Legal observation generation failed."] * 3

    if cache_info.get("type") == "system_only":
        st = cache_tracker.count_tokens(cache_manager.extract_system_prompt(prompt))
        dt = cache_tracker.count_tokens(cache_manager.extract_ews_json_data(prompt))
        cache_tracker.input_tokens = st + dt
        cache_tracker.cache_tokens_input = st

    response_text = await run_model(prompt, model_type, model_name, json_mode=True)

    out_tok = cache_tracker.count_tokens(response_text)
    cache_tracker.output_tokens = out_tok
    cache_tracker.total_tokens  = cache_tracker.input_tokens + out_tok

    if cache_info.get("type") != "system_only":
        try:
            cache_manager.save_to_cache(prompt, response_text)
        except Exception:
            pass

    cache_tracker.print_openai_exact_report(model_name, prompt, response_text, section_name="Legal EWS")

    try:
        return json.loads(response_text)["legal_observations"]
    except Exception:
        return ["Legal observation generation failed."] * 3


# =============================================================================
# LEGAL EWS ROWS
# =============================================================================

def build_legal_ews_rows(features: dict, observations: list) -> list:
    """Build 3 legal EWS rows with Green/Amber/Red flags."""
    rows = []
    total   = features["total_cases"]
    pending = features["status"].get("Pending", 0)
    ni      = features["ni138_count"]

    f1 = "Red" if total > 150 else "Amber" if total > 50 else "Green"
    f2 = "Red" if pending > 40 else "Amber" if pending > 10 else "Green"
    f3 = "Red" if ni > 10 else "Amber" if ni > 1 else "Green"

    rows.append(["Overall Litigation Exposure",   observations[0], f1])
    rows.append(["Pending Litigation Risk",        observations[1], f2])
    rows.append(["Adversarial Exposure Pattern",   observations[2], f3])
    return rows


# =============================================================================
# CREDIT RATING EXTRACTION & FEATURE COMPUTATION
# =============================================================================

def extract_credit_ratings(data: dict) -> list:
    return data.get("data", {}).get("credit_ratings", []) or []


def compute_credit_features(ratings: list) -> dict:
    if not ratings:
        return {
            "latest_rating": None,
            "prev_rating":   None,
            "trend":         "No ratings available",
            "outlook":       None,
        }

    try:
        ratings_sorted = sorted(ratings, key=lambda x: x.get("date", ""), reverse=True)
    except Exception:
        ratings_sorted = ratings

    latest = ratings_sorted[0]
    prev   = ratings_sorted[1] if len(ratings_sorted) > 1 else None

    if prev:
        trend = (
            f"Moved from {prev['rating']} to {latest['rating']}"
            if latest.get("rating") != prev.get("rating")
            else "Stable rating"
        )
    else:
        trend = "Single rating available"

    return {
        "latest_rating": latest.get("rating"),
        "prev_rating":   prev.get("rating") if prev else None,
        "trend":         trend,
        "outlook":       latest.get("outlook"),
    }


# =============================================================================
# CREDIT AI OBSERVATIONS
# =============================================================================

async def generate_credit_observations(features: dict, model_type: str, model_name: str) -> list:
    """Ask the LLM for 2 credit rating risk observations. Returns a list of 2 strings."""
    prompt = f"""
Write TWO rating risk observations (25–30 words each).
Latest Rating: {features['latest_rating']}
Previous: {features['prev_rating']}
Trend: {features['trend']}
Outlook: {features['outlook']}

Return JSON ONLY:
{{"credit_observations":["...", "..."]}}
"""
    PROMPT_LOG["credit_ews"] = prompt

    cache_manager = FileCacheManager()
    cache_tracker = OpenAICacheTracker()
    found, cached_resp, cache_info = cache_manager.check_cache(prompt)

    if found and cached_resp:
        cache_tracker.input_tokens  = cache_tracker.count_tokens(prompt)
        cache_tracker.output_tokens = cache_tracker.count_tokens(cached_resp)
        cache_tracker.cache_tokens_input  = cache_tracker.input_tokens
        cache_tracker.cache_tokens_output = cache_tracker.output_tokens
        cache_tracker.cache_hit_rate = 1.0
        cache_tracker.print_openai_exact_report(model_name, prompt, cached_resp, section_name="Credit EWS")
        try:
            return json.loads(cached_resp)["credit_observations"]
        except Exception:
            return ["Credit observation failed.", "Credit observation failed."]

    if cache_info.get("type") == "system_only":
        st = cache_tracker.count_tokens(cache_manager.extract_system_prompt(prompt))
        dt = cache_tracker.count_tokens(cache_manager.extract_ews_json_data(prompt))
        cache_tracker.input_tokens = st + dt
        cache_tracker.cache_tokens_input = st

    response_text = await run_model(prompt, model_type, model_name, json_mode=True)

    out_tok = cache_tracker.count_tokens(response_text)
    cache_tracker.output_tokens = out_tok
    cache_tracker.total_tokens  = cache_tracker.input_tokens + out_tok

    if cache_info.get("type") != "system_only":
        try:
            cache_manager.save_to_cache(prompt, response_text)
        except Exception:
            pass

    cache_tracker.print_openai_exact_report(model_name, prompt, response_text, section_name="Credit EWS")

    try:
        return json.loads(response_text)["credit_observations"]
    except Exception:
        return ["Credit observation failed.", "Credit observation failed."]


# =============================================================================
# CREDIT EWS ROWS
# =============================================================================

def build_credit_ews_rows(features: dict, observations: list) -> list:
    """Build 2 credit EWS rows with Green/Amber/Red flags."""
    rows = []
    rt      = features["latest_rating"] or ""
    outlook = (features["outlook"] or "").lower()

    rf = "Green" if any(s in rt for s in ["AAA", "AA"]) else "Amber" if "A" in rt else "Red"
    of = "Red" if "negative" in outlook else "Green" if "stable" in outlook else "Amber"

    rows.append(["Credit Rating Assessment",  observations[0], rf])
    rows.append(["Rating Outlook Evaluation", observations[1], of])
    return rows


# =============================================================================
# MANAGEMENT DATA EXTRACTION
# =============================================================================

def extract_management_data(data: dict) -> dict:
    """
    Extract board-level management data for EWS:
    independent director count, role overlap, tenure, DIN compliance.
    """
    auth = data.get("data", {}).get("authorized_signatories", []) or []

    directors = []
    for d in auth:
        designation  = (d.get("designation") or "").lower()
        is_independent = "independent" in designation
        appointment  = d.get("date_of_appointment")
        ext          = d.get("external_directorships") or 0

        directors.append({
            "name":                 d.get("name"),
            "designation":          d.get("designation"),
            "appointment":          appointment,
            "is_independent":       is_independent,
            "external_directorships": ext,
        })

    indep = sum(1 for x in directors if x["is_independent"])

    # Tenure in years
    tenures = []
    for d in directors:
        ap = d["appointment"]
        if ap:
            try:
                dt_obj = datetime.strptime(ap, "%Y-%m-%d")
                yrs    = (datetime.now() - dt_obj).days / 365
                tenures.append((d["name"], round(yrs, 1)))
            except Exception:
                pass

    # Role overlap (MD also CFO / Director also MD, etc.)
    overlap = []
    for d in directors:
        role = (d["designation"] or "").lower()
        if "director" in role and ("cfo" in role or "chief" in role or "md" in role):
            overlap.append(d["name"])

    # DIN non-compliance
    nc = [d["name"] for d in auth if d.get("din_status") != "Approved"]

    # Group exposure (associates + JVs)
    assoc = data.get("data", {}).get("associate_entities", {})
    joint = data.get("data", {}).get("joint_ventures", [])
    gc    = 0
    if isinstance(assoc, dict):
        for sec in assoc.values():
            if isinstance(sec, list):
                gc += len(sec)
    if isinstance(joint, list):
        gc += len(joint)

    return {
        "directors":                 directors,
        "independent_directors_count": indep,
        "director_tenure":           tenures,
        "role_overlap":              overlap,
        "non_compliant_directors":   nc,
        "group_entity_count":        gc,
    }


# =============================================================================
# MANAGEMENT AI OBSERVATIONS
# =============================================================================

async def generate_management_ai(mgmt: dict, model_type: str, model_name: str) -> dict:
    """Ask the LLM for 4 management EWS observations (related_party, litigation, succession, governance)."""
    long_tenured = [n for n, y in mgmt["director_tenure"] if y >= 10]

    prompt = f"""
Generate FOUR management EWS observations.
Each 15–20 words.
Facts:
Independent directors: {mgmt['independent_directors_count']}
Role overlap: {', '.join(mgmt['role_overlap']) or 'None'}
Long-tenured (≥10 yrs): {', '.join(long_tenured) or 'None'}
DIN issues: {', '.join(mgmt['non_compliant_directors']) or 'None'}

JSON ONLY:
{{
 "related_party": "...",
 "litigation":    "...",
 "succession":    "...",
 "governance":    "..."
}}
"""
    PROMPT_LOG["management_ews"] = prompt

    cache_manager = FileCacheManager()
    cache_tracker = OpenAICacheTracker()
    found, cached_resp, cache_info = cache_manager.check_cache(prompt)

    if found and cached_resp:
        cache_tracker.input_tokens  = cache_tracker.count_tokens(prompt)
        cache_tracker.output_tokens = cache_tracker.count_tokens(cached_resp)
        cache_tracker.cache_tokens_input  = cache_tracker.input_tokens
        cache_tracker.cache_tokens_output = cache_tracker.output_tokens
        cache_tracker.cache_hit_rate = 1.0
        cache_tracker.print_openai_exact_report(model_name, prompt, cached_resp, section_name="Management EWS")
        try:
            return json.loads(cached_resp)
        except Exception:
            return _default_mgmt_ai()

    if cache_info.get("type") == "system_only":
        st = cache_tracker.count_tokens(cache_manager.extract_system_prompt(prompt))
        dt = cache_tracker.count_tokens(cache_manager.extract_ews_json_data(prompt))
        cache_tracker.input_tokens = st + dt
        cache_tracker.cache_tokens_input = st

    response_text = await run_model(prompt, model_type, model_name, json_mode=True)

    out_tok = cache_tracker.count_tokens(response_text)
    cache_tracker.output_tokens = out_tok
    cache_tracker.total_tokens  = cache_tracker.input_tokens + out_tok

    if cache_info.get("type") != "system_only":
        try:
            cache_manager.save_to_cache(prompt, response_text)
        except Exception:
            pass

    cache_tracker.print_openai_exact_report(model_name, prompt, response_text, section_name="Management EWS")

    try:
        return json.loads(response_text)
    except Exception:
        return _default_mgmt_ai()


def _default_mgmt_ai() -> dict:
    return {
        "related_party": "No material risk identified.",
        "litigation":    "No material risk identified.",
        "succession":    "No material risk identified.",
        "governance":    "No material risk identified.",
    }


# =============================================================================
# MANAGEMENT EWS ROWS
# =============================================================================

def build_management_ews(mgmt: dict, ai: dict) -> list:
    """Build 7 management EWS rows."""
    rows = []

    # 1. Board independence
    ind = mgmt["independent_directors_count"]
    if ind == 0:
        rows.append(["Board Independence",   "No independent directors in board.",              "Amber"])
    elif ind < 2:
        rows.append(["Board Independence",   f"Only {ind} independent director(s).",             "Amber"])
    else:
        rows.append(["Board Independence",   f"{ind} independent directors on board.",           "Green"])

    # 2. Role overlap
    if mgmt["role_overlap"]:
        rows.append(["Role Segregation",     f"Role overlap: {', '.join(mgmt['role_overlap'])}", "Amber"])
    else:
        rows.append(["Role Segregation",     "No MD/CFO/Director overlap observed.",             "Green"])

    # 3. Succession (AI)
    rows.append(["Succession Planning",      ai["succession"],                                   "Amber"])

    # 4. Governance committees (AI)
    rows.append(["Governance & Committees",  ai["governance"],                                   "Green"])

    # 5. DIN compliance
    if mgmt["non_compliant_directors"]:
        rows.append(["Director Compliance",
                     f"DIN/KYC non-compliance: {', '.join(mgmt['non_compliant_directors'])}",    "Amber"])
    else:
        rows.append(["Director Compliance",  "No DIN/KYC non-compliance.",                       "Green"])

    # 6. Litigation exposure (AI)
    rows.append(["Litigation Exposure",      ai["litigation"],                                   "Amber"])

    # 7. Related party exposure (AI)
    rows.append(["Related Party Exposure",   ai["related_party"],                                "Amber"])

    return rows


# =============================================================================
# MASTER UNIFIED EWS FUNCTION
# =============================================================================

async def run_unified_ews_campro(json_data: dict, model_type: str, model_name: str) -> dict:
    """
    Orchestrates all three EWS pillars (Financial/Operational, Legal/Credit, Management)
    and returns a unified dict with three lists:
        - financial_ews:   [{category, indicator, observation, flag}]
        - legal_ews:       [{category, observation, flag}]
        - management_ews:  [{category, observation, flag}]
    """

    # ── FINANCIAL + OPERATIONAL EWS ──────────────────────────────────────────
    fin_list  = json_data.get("data", {}).get("financials", [])
    year_data = {}

    for fin in fin_list:
        yr = extract_year(fin)
        if yr:
            year_data[yr] = compute_14_ratios(fin)

    year_data = dict(sorted(year_data.items(), reverse=True))
    latest    = list(year_data.keys())[0]
    ratios_latest = year_data[latest]

    flags_latest = {r: score_value(ratios_latest[r], THRESHOLDS[r]) for r in DESIRED_ORDER}
    obs_latest   = generate_observations(year_data)

    financial_rows  = build_financial_ews(latest, ratios_latest, flags_latest, obs_latest)
    operational_rows = build_operational_ews(latest, ratios_latest, flags_latest, obs_latest)

    financial_output = [
        {"category": c, "indicator": i, "observation": o, "flag": f}
        for (c, i, o, f) in (financial_rows + operational_rows)
    ]

    # ── LEGAL + CREDIT EWS ───────────────────────────────────────────────────
    legal_cases = extract_legal_history(json_data)
    legal_feat  = compute_legal_features(legal_cases)
    legal_obs   = await generate_legal_observations(legal_feat, model_type, model_name)
    legal_rows  = build_legal_ews_rows(legal_feat, legal_obs)

    ratings      = extract_credit_ratings(json_data)
    credit_feat  = compute_credit_features(ratings)
    credit_obs   = await generate_credit_observations(credit_feat, model_type, model_name)
    credit_rows  = build_credit_ews_rows(credit_feat, credit_obs)

    legal_output = [
        {"category": c, "observation": o, "flag": f}
        for (c, o, f) in (legal_rows + credit_rows)
    ]

    # ── MANAGEMENT EWS ───────────────────────────────────────────────────────
    mgmt        = extract_management_data(json_data)
    mgmt_ai     = await generate_management_ai(mgmt, model_type, model_name)
    mgmt_rows   = build_management_ews(mgmt, mgmt_ai)

    management_output = [
        {"category": c, "observation": o, "flag": f}
        for (c, o, f) in mgmt_rows
    ]

    return {
        "financial_ews":  financial_output,
        "legal_ews":      legal_output,
        "management_ews": management_output,
    }
