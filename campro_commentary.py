# =============================================================================
# campro_commentary.py
# CAMPro+ — Commentary Generation: Prompts and Section Generators
# =============================================================================
# Contains ALL prompt builders and async generators for every CAM section:
#   1. Executive Summary
#   2. Industry Analysis  (LangGraph RAG pipeline)
#   3. Financial Analysis
#   4. Business Analysis
#   5. SWOT — Strengths & Weaknesses
#   6. SWOT — Opportunities & Threats
#   7. Management Analysis
#   8. Financial Profile
#   9. Financial Profile Comparison Table
#  10. Credit Rating Summary
#  11. Master pipeline  (run_full_pipeline_campro)
# =============================================================================

import json
import time
import asyncio
import datetime

from typing import Dict, Any, List, Optional, TypedDict
from langsmith import traceable
from langgraph.graph import StateGraph, END

from campro_config import (
    PROMPT_LOG, logger,
    run_model,
    FileCacheManager, OpenAICacheTracker,
    serper,
    safe, deep_get, fmt_num, fmt_cr,
    _resolve_report_section, _derive_report_status,
    warmup_vertex_auth, ENABLE_DEBUG_ARTIFACTS,
)


# =============================================================================
# SHARED HTML OUTPUT DIRECTIVE
# Used verbatim in every prompt that must return clean HTML.
# =============================================================================

HTML_OUTPUT_DIRECTIVE = """
IMPORTANT UNIVERSAL OUTPUT DIRECTIVE:
You MUST output the entire response in CLEAN, WELL-FORMED HTML.
Under NO circumstances may you use Markdown of ANY kind.

ABSOLUTELY DO NOT USE:
- ** or __ (bold markdown)
- * or - lists
- ##, ###, or any markdown heading
- ``` code fences
- > blockquotes
- Inline markdown formatting of ANY form

YOU MUST USE ONLY STANDARD HTML TAGS:
<h1>, <h2>, <h3>, <p>, <div>, <span>, <b>, <i>, <ul>, <ol>, <li>, <table>,
<thead>, <tbody>, <tr>, <th>, <td>, <br>, <hr>.

ADDITIONAL CRITICAL FORMAT RULE:
You MUST NOT use ANY bullet symbols or Unicode list characters.

FORBIDDEN CHARACTERS:
•  –  —  -  *  ●  ▪  ◦  ○  ►  ≫

If you need a list, you MUST use HTML list tags ONLY:
<ul><li>Item text</li><li>Next item</li></ul>

RULES:
1. Every paragraph MUST be wrapped in <p>.
2. Headings MUST use <h1>, <h2>, or <h3>.
3. Tables MUST use <table> with <tr>, <td>, <th>.
4. DO NOT escape or encode HTML.
5. Return ONLY raw HTML with no surrounding text.
"""


def _run_with_cache(prompt: str, model_type: str, model_name: str,
                    section_name: str, json_mode: bool = False):
    """
    Shared async cache-check → model-call → cache-save pattern.
    Returns (response_text, cache_tracker).
    Must be awaited from an async context.
    """
    # (actual async logic is inline in each generator to allow per-section error handling)
    pass


# =============================================================================
# 1. EXECUTIVE SUMMARY
# =============================================================================

def _compact_summary_source(value, limit=1400):
    if not value:
        return ""
    text = str(value).replace("\r", "\n")
    lines = [line.strip() for line in text.split("\n") if line.strip()]
    collapsed = " ".join(lines)
    return collapsed[:limit].strip()


def _build_executive_summary_prompt(json_data: dict, generated_sections: dict) -> str:
    company = json_data.get("data", {}).get("company", {}) or {}
    company_name = company.get("legal_name", "The company")
    cin = company.get("cin", "")
    status = company.get("status", "")
    classification = company.get("classification", "")

    section_labels = {
        "business_analysis":       "Business Analysis",
        "financial_profile":       "Financial Profile",
        "financial_analysis":      "Financial Analysis",
        "industry_analysis":       "Industry Analysis",
        "management_analysis":     "Management Analysis",
        "credit_rating_summary":   "Credit Rating Summary",
        "strengths_weaknesses":    "SWOT Strengths and Weaknesses",
        "opportunities_threats":   "SWOT Opportunities and Threats",
        "ews_output":              "Early Warning Signals",
    }

    rendered_sections = []
    for key, label in section_labels.items():
        value = _compact_summary_source(generated_sections.get(key))
        if value:
            rendered_sections.append(f"{label}:\n{value}")

    sections_blob = "\n\n".join(rendered_sections)

    return f"""You are a senior banker-level credit analyst preparing the Executive Summary section for a CAM report.

Write a decision-oriented executive summary for credit appraisal using ONLY the information provided below.

Company:
- Name: {company_name}
- CIN: {cin or "Not provided"}
- Status: {status or "Not provided"}
- Classification: {classification or "Not provided"}

Available section outputs:
{sections_blob or "No generated section outputs available."}

Instructions:
1. Write exactly 2 substantial paragraphs, not bullets.
2. Keep it between 180 and 260 words.
3. Use formal banker-style language suitable for a credit committee note.
4. Paragraph 1 should cover business profile, operating scale, product or sector positioning, and industry context.
5. Paragraph 2 should cover financial position, liquidity or leverage, ratings or governance cues, and end with a crisp credit takeaway.
6. The final sentence must read like a credit view around stability, moderation of risk,
   execution dependence, or monitorables.
7. If a section is missing, do not mention that it is missing.
8. Do not invent facts.
9. Avoid generic adjectives unless clearly supported by the provided text.
10. Explicitly reference scale, capacity, rating profile, leverage, liquidity, profitability trend, or key risks wherever available.
11. Do not use headings or bullet points.
12. The tone should read like the opening note of a detailed CAM report, not a short abstract.

Generate the Executive Summary now."""


async def generate_executive_summary(json_data: dict, generated_sections: dict,
                                     model_type: str, model_name: str) -> str:
    prompt = _build_executive_summary_prompt(json_data, generated_sections)
    PROMPT_LOG["executive_summary"] = prompt
    return await run_model(prompt, model_type, model_name)


# =============================================================================
# 2. INDUSTRY ANALYSIS  (LangGraph RAG pipeline)
# =============================================================================

class IndustryState(TypedDict):
    industry: str
    segment: str
    search_queries: List[str]
    search_results: List[str]
    analysis: Optional[str]
    rag_context: str
    model_type: str
    model_name: str


def build_queries(state: IndustryState) -> IndustryState:
    """Node 1 – Build Serper search queries for the given industry/segment."""
    industry = state["industry"]
    segment = state["segment"]
    queries = [
        f"{segment} industry India FY24 FY25 market outlook growth trends",
        f"{segment} India CRISIL ICRA sector report drivers risks analysis",
        f"{segment} automotive components India market size demand forecast",
    ]
    return {**state, "search_queries": queries}


def run_search(state: IndustryState) -> IndustryState:
    """Node 2 – Run Serper searches and collect clean snippets."""
    results: List[str] = []
    for q in state["search_queries"]:
        try:
            data = serper.results(q)
            for item in (data.get("organic", []))[:3]:
                snippet = item.get("snippet", "")
                if snippet:
                    results.append(
                        f"SOURCE: {item.get('title','')}\nDATA: {snippet}\nURL: {item.get('link','')}"
                    )
            ab = data.get("answerBox", {}) or {}
            snip = ab.get("snippet") or ab.get("answer")
            if snip:
                results.append(f"FEATURED SNIPPET: {snip}")
        except Exception:
            continue
    deduped = list(dict.fromkeys(results))
    return {**state, "search_results": deduped}


async def synthesize_industry_analysis(state: IndustryState) -> IndustryState:
    """Node 3 – Generate industry analysis from search extracts."""
    clean = [r.replace("...", "").replace("See more", "") for r in state["search_results"] if len(r) > 60]
    extracts = "\n\n".join(clean)

    prompt = f"""You are a senior credit rating analyst at CRISIL/ICRA with 15+ years of experience in sectoral credit assessment.
Write a comprehensive Industry Analysis report for credit rating purposes.

{HTML_OUTPUT_DIRECTIVE}

INDUSTRY: Indian {state['industry']} – {state['segment']} Sector
FISCAL PERIOD: FY24–25 with Medium-Term Outlook (FY26–28)

EXTERNAL RESEARCH DATA:
{extracts if extracts else "Limited external data available. Rely on standard industry knowledge and analytical frameworks."}

REPORT STRUCTURE (6 paragraphs + closing assessment, 700–850 words total):

PARAGRAPH 1 (150–180 words): Industry Size, Growth Trajectory & Recent Performance
PARAGRAPH 2 (120–150 words): Industry Structure & Segmentation
PARAGRAPH 3 (140–160 words): Key Demand Drivers & Growth Catalysts
PARAGRAPH 4 (130–150 words): Risks, Challenges & Structural Constraints
PARAGRAPH 5 (100–120 words): Competitive Landscape & Market Consolidation
PARAGRAPH 6 (120–140 words): Segment-wise Trends & Sub-sector Outlook
CLOSING (30–40 words): Overall Industry Risk: [Low/Medium-Low/Medium/Medium-High/High].
Note: The above Industry analysis is indicative in nature.

TONE: Professional, institutional investor / credit analyst grade. No bullet points — flowing prose.
Each paragraph must be specific, quantified, and suitable for a credit rating committee.

Generate the Industry Analysis now."""

    PROMPT_LOG["industry_analysis"] = prompt
    analysis_text = await run_model(prompt, state["model_type"], state["model_name"])
    return {**state, "analysis": analysis_text}


# Build the LangGraph workflow once at module load
_industry_workflow = StateGraph(IndustryState)
_industry_workflow.add_node("build_queries", build_queries)
_industry_workflow.add_node("run_search", run_search)
_industry_workflow.add_node("synthesize", synthesize_industry_analysis)
_industry_workflow.set_entry_point("build_queries")
_industry_workflow.add_edge("build_queries", "run_search")
_industry_workflow.add_edge("run_search", "synthesize")
_industry_workflow.add_edge("synthesize", END)
analysis_app = _industry_workflow.compile()


async def get_industry_analysis(json_data: dict, model_type: str, model_name: str) -> str:
    """Public entry point — extracts industry/segment from JSON and runs the RAG pipeline."""
    industry_segments = json_data.get("data", {}).get("industry_segments", [])
    if industry_segments and isinstance(industry_segments, list):
        first_entry = industry_segments[0] or {}
        industry = first_entry.get("industry") or "Automotive Components"
        segs = first_entry.get("segments") or []
        segment = ", ".join(segs) if segs else "Various Components"
    else:
        industry = "Automotive Components"
        segment = "Various Components"

    state = {
        "industry": industry,
        "segment": segment,
        "search_queries": [],
        "search_results": [],
        "analysis": None,
        "rag_context": "",
        "model_type": model_type,
        "model_name": model_name,
    }
    out = await analysis_app.ainvoke(state)
    return out["analysis"]


# =============================================================================
# 3. FINANCIAL ANALYSIS
# =============================================================================

def extract_financial_core_from_json(json_data: dict) -> dict:
    """Extract key financial metrics from the latest 3 years."""
    financials = json_data.get("data", {}).get("financials", [])
    if not financials:
        return {}

    fy_data = {f.get("year"): f for f in financials if isinstance(f, dict) and f.get("year")}

    def get_value(year, *path):
        data = fy_data.get(year, {})
        for p in path:
            if isinstance(data, dict):
                data = data.get(p, {})
            else:
                return "-"
        return data if data not in [None, {}, []] else "-"

    result = {}
    for yr in sorted(fy_data.keys(), reverse=True)[:3]:
        prefix = yr.split("-")[0]
        result[f"{prefix}_revenue"]       = fmt_cr(get_value(yr, "pnl", "lineItems", "net_revenue"))
        result[f"{prefix}_assets"]        = fmt_cr(get_value(yr, "bs", "assets", "given_assets_total"))
        result[f"{prefix}_equity"]        = fmt_cr(get_value(yr, "bs", "subTotals", "total_equity"))
        result[f"{prefix}_pat"]           = fmt_cr(get_value(yr, "pnl", "lineItems", "profit_after_tax"))
        result[f"{prefix}_ccc"]           = safe(get_value(yr, "ratios", "cash_conversion_cycle"))
        result[f"{prefix}_sales_nfa"]     = safe(get_value(yr, "ratios", "sales_by_net_fixed_assets"))
        result[f"{prefix}_payables_days"] = safe(get_value(yr, "ratios", "payables_by_sales_days"))
        result[f"{prefix}_current_ratio"] = safe(get_value(yr, "ratios", "current_ratio"))
        result[f"{prefix}_debt_equity"]   = safe(get_value(yr, "ratios", "debt_by_equity"))
        result[f"{prefix}_ebitda_margin"] = safe(get_value(yr, "ratios", "ebitda_margin"))
    return result


def collect_analysis_inputs(json_data: dict) -> dict:
    data = json_data.get("data", {})
    return {
        "company_name": (
            data.get("company", {}).get("legal_name")
            or data.get("company", {}).get("name")
            or "The Company"
        ),
        "subsidiary_entities":      data.get("subsidiary_entities", {}),
        "associate_entities":       data.get("associate_entities", {}),
        "joint_ventures":           data.get("joint_ventures", {}),
        "financials":               data.get("financials", []),
        "shareholdings_summary":    data.get("shareholdings_summary", {}),
        "authorized_signatories":   data.get("authorized_signatories", {}),
        "business_description":     data.get("description", {}).get("desc_thousand_char", ""),
        "related_party_transactions": data.get("related_party_transactions", {}),
        "industry_segments":        data.get("industry_segments", []),
        "key_metrics":              extract_financial_core_from_json(json_data),
    }


def build_financial_analysis_prompt(payload: dict) -> str:
    company_name = payload.get("company_name", "The Company")
    industry_segments = payload.get("industry_segments", [])
    industry = "Automotive Components"
    segment = "Various Components"
    if industry_segments and isinstance(industry_segments, list):
        fe = industry_segments[0] or {}
        industry = fe.get("industry", industry)
        segs = fe.get("segments", [])
        segment = ", ".join(segs) if segs else segment

    metrics = payload.get("key_metrics", {})
    metrics_text = "".join(f"{k}: {v}\n" for k, v in metrics.items())

    subsidiaries  = json.dumps(payload.get("subsidiary_entities", {}),  indent=2)[:500] + "..."
    associates    = json.dumps(payload.get("associate_entities", {}),    indent=2)[:500] + "..."
    jvs           = json.dumps(payload.get("joint_ventures", {}),        indent=2)[:500] + "..."
    shareholding  = json.dumps(payload.get("shareholdings_summary", {}), indent=2)[:500] + "..."
    rpt           = json.dumps(payload.get("related_party_transactions", {}), indent=2)[:500] + "..."

    return f"""
You are a senior credit rating analyst at CRISIL/ICRA.
Write a highly analytical, number-backed Financial Analysis Report for {company_name} using ONLY figures in FINANCIAL_DATA.

{HTML_OUTPUT_DIRECTIVE}

FINANCIAL_DATA:
{metrics_text}

HIGH-LEVEL REQUIREMENTS:
1. Do NOT generate any tables.
2. Embed all numbers directly into narrative (₹, %, YoY changes, ratios).
3. Use compact but deep insights — 30–40% shorter than standard CRISIL reports.
4. Every paragraph must contain 3–6 quantified insights from FINANCIAL_DATA.
5. If a metric is missing in FINANCIAL_DATA, skip it entirely — do NOT write NA or estimate.
6. Tone: high-end rating agency commentary — precise, evidence-backed, risk-aware.

MANDATORY SECTIONS (in order):
1. Executive Summary (120–150 words) — revenue trajectory, major margin movements, leverage, liquidity; 1 strength + 1 weakness with real figures
2. Liquidity & Working Capital Analysis — current ratio, CCC trend, receivable/inventory/payable days
3. Solvency & Leverage Assessment — debt change, D/E movement, interest coverage vs 3x benchmark, Debt/EBITDA
4. Profitability Performance — EBITDA margin trend, PAT margin trend, ROE/ROCE, operating leverage
5. Revenue Growth Insights — YoY % changes, volatile years, growth nature (volume/pricing/acquisition)
6. Sectoral & Operational Risks — sector dependency, macro events, technology disruption, concentration risks
7. Key Rating Sensitivities — 5–6 crisp numerical triggers (D/E above Xx, ICR below Xx, EBITDA below X%)

MANDATORY TABLES (HTML only, ALWAYS include):
TABLE 1: Financial Performance Summary (Revenue, EBITDA, PAT, margins, ROE, ROCE across 3 years)
TABLE 2: Risk Factor Table (Risk Factor | Probability | Impact | Overall Risk)

Write 1,200–1,500 words. Generate the report now.
"""


@traceable
async def generate_financial_analysis(json_data: dict, model_type: str, model_name: str) -> str:
    payload = collect_analysis_inputs(json_data)
    prompt = build_financial_analysis_prompt(payload)
    PROMPT_LOG["financial_analysis"] = prompt

    cache_manager = FileCacheManager()
    cache_tracker = OpenAICacheTracker() if model_type == "public" else None

    found, cached_response, cache_info = cache_manager.check_cache(prompt)

    if found and cached_response:
        analysis = cached_response
        if cache_tracker:
            cache_tracker.input_tokens = cache_tracker.count_tokens(prompt)
            cache_tracker.output_tokens = cache_tracker.count_tokens(analysis)
            cache_tracker.cache_tokens_input = cache_tracker.input_tokens
            cache_tracker.cache_tokens_output = cache_tracker.output_tokens
            cache_tracker.cache_hit_rate = 1.0
    else:
        if cache_info.get("type") == "system_only" and cache_tracker:
            sys_tokens = cache_tracker.count_tokens(cache_manager.extract_system_prompt(prompt))
            dat_tokens = cache_tracker.count_tokens(cache_manager.extract_financial_data(prompt))
            cache_tracker.input_tokens = sys_tokens + dat_tokens
            cache_tracker.cache_tokens_input = sys_tokens

        analysis = await run_model(prompt, model_type, model_name)

        if cache_tracker:
            out_tokens = cache_tracker.count_tokens(analysis)
            cache_tracker.output_tokens = out_tokens
            cache_tracker.total_tokens = cache_tracker.input_tokens + out_tokens

        if cache_info.get("type") != "system_only" and analysis and not analysis.startswith("["):
            try:
                cache_manager.save_to_cache(prompt, analysis)
            except Exception:
                pass

    if cache_tracker:
        cache_tracker.print_openai_exact_report(model_name, prompt, analysis, section_name="Financial Analysis")

    if ENABLE_DEBUG_ARTIFACTS:
        ts = time.strftime("%Y%m%d_%H%M%S")
        with open(f"financial_analysis_{model_type}_{ts}.txt", "w", encoding="utf-8") as f:
            f.write(f"Company: {payload.get('company_name', 'Company')}\nModel: {model_type} - {model_name}\n\n")
            f.write(analysis)

    return analysis


# =============================================================================
# 4. BUSINESS ANALYSIS
# =============================================================================

def _extract_business_data_local(json_data: dict) -> dict:
    data = json_data.get("data", {}) or {}
    return {
        "subsidiaries":          data.get("subsidiary_entities", []),
        "financials":            data.get("financials", []),
        "desc":                  data.get("description", {}).get("desc_thousand_char", ""),
        "joint_ventures":        data.get("joint_ventures", []),
        "associates":            data.get("associate_entities", []),
        "authorized_signatories": data.get("authorized_signatories", []),
        "shareholders":          data.get("shareholdings_summary", {}),
        "industry_segments":     data.get("industry_segments", []),
        "principal_business_activities": data.get("principal_business_activities", []),
    }


def _build_business_analysis_prompt_local(payload: dict) -> str:
    return f"""
You are a senior credit analyst. Write a detailed BUSINESS ANALYSIS section in the format below.

CRITICAL INDUSTRY LOCK:
The company's industry and business model MUST be derived ONLY from:
- industry_segments
- principal_business_activities
- business description text

You MUST NOT infer industry, value chain, or operating structure from example companies, revenue scale,
balance sheet size, or common manufacturing archetypes.

CRITICAL ANTI-GENERIC RULE:
If the business description contains concrete information on products, facilities, capacities, geographies,
industry role, end-user sectors, or value-chain integration, you MUST use those facts directly and MUST NOT
say that business information is unavailable. Mention limitations only for a specific sub-topic that is truly absent.

{HTML_OUTPUT_DIRECTIVE}

Business Analysis

EXAMPLE (FOR STRUCTURE AND TONE ONLY — NOT INDUSTRY):
Uno Minda Limited (UML) is engaged in the auto components manufacturing business since its incorporation in 1992.

INPUT DATA:
Industry Segments: {payload.get('industry_segments')}
Principal Business Activities: {payload.get('principal_business_activities')}
Subsidiaries: {payload['subsidiaries']}
Financials: {payload['financials']}
Business Description: {payload['desc']}
Joint Ventures: {payload['joint_ventures']}
Associates: {payload['associates']}
Authorized Signatories: {payload['authorized_signatories']}
Shareholding Summary: {payload['shareholders']}

OUTPUT REQUIREMENTS:
1. Start with a 3-paragraph business overview STRICTLY grounded in the INPUT DATA.
2. Then produce three sections EXACTLY with these headers:
<h3>Product Portfolio and Market Position :</h3>
<h3>Customer Base and Geographic Presence :</h3>
<h3>Joint Ventures and Strategic Partnerships :</h3>
3. Each header must contain 4 analytically specific bullet points using <ul><li>.
4. Every bullet MUST reference a concrete business attribute, scale indicator, or structural fact.
5. Avoid generic phrases unless immediately qualified.
6. Maintain CRISIL/ICRA credit-analytical tone.
7. Wherever available, explicitly cover manufacturing footprint, installed capacity, product categories, end-user industries,
   domestic or international presence, value-chain integration, and group structure.
8. If JV or subsidiary data is unavailable, state that briefly but still discuss ownership concentration,
   promoter or management continuity, or structural operating setup using available facts.
9. Target 550-750 words.

Write the business analysis now.
"""


async def generate_business_analysis(json_data: dict, model_type: str, model_name: str) -> str:
    payload = _extract_business_data_local(json_data)
    prompt = _build_business_analysis_prompt_local(payload)
    PROMPT_LOG["business_analysis"] = prompt

    cache_manager = FileCacheManager()
    cache_tracker = OpenAICacheTracker()

    found, cached_resp, cache_info = cache_manager.check_cache(prompt)

    if found and cached_resp:
        cache_tracker.input_tokens = cache_tracker.count_tokens(prompt)
        cache_tracker.output_tokens = cache_tracker.count_tokens(cached_resp)
        cache_tracker.cache_tokens_input = cache_tracker.input_tokens
        cache_tracker.cache_tokens_output = cache_tracker.output_tokens
        cache_tracker.cache_hit_rate = 1.0
        cache_tracker.print_openai_exact_report(model_name, prompt, cached_resp, section_name="Business Analysis")
        return cached_resp

    if cache_info.get("type") == "system_only":
        sys_tok = cache_tracker.count_tokens(cache_manager.extract_system_prompt(prompt))
        dat_tok = cache_tracker.count_tokens(cache_manager.extract_financial_data(prompt))
        cache_tracker.input_tokens = sys_tok + dat_tok
        cache_tracker.cache_tokens_input = sys_tok

    response_text = await run_model(prompt, model_type, model_name)

    out_tokens = cache_tracker.count_tokens(response_text)
    cache_tracker.output_tokens = out_tokens
    cache_tracker.total_tokens = cache_tracker.input_tokens + out_tokens

    if cache_info.get("type") != "system_only":
        try:
            cache_manager.save_to_cache(prompt, response_text)
        except Exception:
            pass

    cache_tracker.print_openai_exact_report(model_name, prompt, response_text, section_name="Business Analysis")
    return response_text


# =============================================================================
# 5. SWOT — STRENGTHS & WEAKNESSES
# =============================================================================

async def build_strengths_weaknesses_prompt(json_data: dict, model_type: str, model_name: str) -> str:
    """
    Forensic SWOT: Strengths & Weaknesses.
    Extracts financial/governance/compliance data, builds a self-checking prompt,
    and returns AI-generated HTML.
    """
    data = json_data.get("data", {}) or {}

    # ── Financial extraction ──────────────────────────────────────────────────
    financials = data.get("financials", [])
    if not financials:
        return "<p>Insufficient financial data to generate Strengths & Weaknesses.</p>"

    latest_fin = financials[0]
    fy_latest = latest_fin.get("year", "Unknown")
    pnl = (latest_fin.get("pnl", {}) or {}).get("lineItems", {}) or {}
    ratios = latest_fin.get("ratios", {}) or {}
    bs = latest_fin.get("bs", {}) or {}
    subtotals = bs.get("subTotals", {}) or {}
    assets = bs.get("assets", {}) or {}

    def norm_pct(x):
        if not x: return 0.0
        return round(x * 100 if abs(x) < 1 else x, 2)

    revenue       = float(pnl.get("net_revenue", 0) or 0)
    pat           = float(pnl.get("profit_after_tax", 0) or 0)
    ebitda        = float(pnl.get("profit_before_interest_and_tax", 0) or 0)
    interest      = float(pnl.get("interest", 0) or 0)
    total_debt    = float(subtotals.get("total_debt", 0) or 0)
    total_equity  = float(subtotals.get("total_equity", 0) or 0)
    total_assets  = float(assets.get("given_assets_total", 0) or 0)
    fixed_assets  = float(subtotals.get("total_fixed_assets", 0) or 0)
    cash_disclosed = float(assets.get("cash_and_bank_balances", 0) or 0)

    ebitda_margin  = norm_pct(ratios.get("ebitda_margin"))
    net_margin     = norm_pct(ratios.get("net_margin"))
    debt_equity    = ratios.get("debt_by_equity", 0) or 0
    current_ratio  = ratios.get("current_ratio", 0) or 0
    interest_coverage = ratios.get("interest_coverage_ratio", 0) or 0
    roe  = norm_pct(ratios.get("return_on_equity"))
    roce = norm_pct(ratios.get("return_on_capital_employed"))

    # YoY
    revenue_prev = 0
    revenue_growth_text = "N/A (Year 1)"
    if len(financials) > 1:
        pnl_prev = (financials[1].get("pnl", {}) or {}).get("lineItems", {}) or {}
        revenue_prev = float(pnl_prev.get("net_revenue", 0) or 0)
        if revenue_prev > 0:
            chg = (revenue - revenue_prev) / revenue_prev * 100
            revenue_growth_text = f"{chg:+.1f}% YoY"

    # Peer data
    peer_data = data.get("peer_comparison", [{}])
    benchmarks = {}
    if peer_data and len(peer_data) > 0:
        benchmarks = (peer_data[0].get("benchMarks") or [{}])[0] or {}
    peer_net_margin    = benchmarks.get("median_net_margin", 0) or 0
    peer_ebitda_margin = benchmarks.get("median_ebitda_margin", 0) or 0
    peer_asset_turnover = benchmarks.get("median_asset_turnover", 0) or 0
    asset_turnover     = ratios.get("asset_turnover_ratio", 0) or 0
    has_peer_data = peer_net_margin > 0 and peer_asset_turnover > 0

    # Governance / compliance
    incorporation_date = (data.get("company", {}) or {}).get("incorporation_date", "Unknown")
    company_age = 0
    if incorporation_date != "Unknown":
        try:
            incorp = datetime.datetime.strptime(incorporation_date, "%Y-%m-%d")
            company_age = round((datetime.datetime.now() - incorp).days / 365.25, 1)
        except Exception:
            pass

    # Compliance / luxury / cessation flags
    epfo = data.get("establishments_registered_with_epfo", []) or []
    compliance_issues = []
    for estab in epfo:
        ps = (estab.get("payment_timeliness") or "")
        if "After Due Date" in ps or "Default" in ps:
            compliance_issues.append("EPFO/PF payment delays detected")
            break

    open_charges = data.get("open_charges", []) or []
    has_hidden_leverage = False
    for charge in open_charges:
        purpose = (charge.get("purpose") or "").lower()
        if any(w in purpose for w in ["vehicle", "car", "luxury", "personal"]):
            has_hidden_leverage = True
            break

    auth_sigs = data.get("authorized_signatories", []) or []
    resigned = [d for d in auth_sigs if d.get("date_of_cessation")]
    from datetime import datetime as dt, timedelta
    has_director_cessation = any(
        dt.strptime(d["date_of_cessation"], "%Y-%m-%d") > dt.now() - timedelta(days=730)
        for d in resigned
        if d.get("date_of_cessation")
    )

    # ── Prompt ────────────────────────────────────────────────────────────────
    prompt = f"""
You are a forensic credit analyst (Moody's/S&P/CRISIL standard). Generate EXACTLY 5 STRENGTHS and 5 WEAKNESSES.

{HTML_OUTPUT_DIRECTIVE.replace('IMPORTANT UNIVERSAL OUTPUT DIRECTIVE:', 'OUTPUT FORMAT:')}

FORENSIC DATA BLOCK (FY{fy_latest}):
Revenue: INR {revenue/1e7:.2f} Cr ({revenue_growth_text})
EBITDA Margin: {ebitda_margin:.1f}%  |  Net Margin: {net_margin:.1f}%
ROE: {roe:.1f}%  |  ROCE: {roce:.1f}%
Debt/Equity: {debt_equity:.2f}x  |  Interest Coverage: {interest_coverage:.2f}x
Current Ratio: {current_ratio:.2f}x  |  Cash: INR {cash_disclosed/1e7:.2f} Cr
Total Debt: INR {total_debt/1e7:.2f} Cr  |  Total Equity: INR {total_equity/1e7:.2f} Cr
Total Assets: INR {total_assets/1e7:.2f} Cr  |  Fixed Assets: INR {fixed_assets/1e7:.2f} Cr
Company Age: {company_age} years

PEER BENCHMARKS ({"available" if has_peer_data else "not available"}):
{'Peer Net Margin: '+str(peer_net_margin)+'%  |  Peer EBITDA Margin: '+str(peer_ebitda_margin)+'%  |  Peer Asset Turnover: '+str(peer_asset_turnover)+'x' if has_peer_data else 'Use absolute thresholds: Current Ratio > 1.5x = strength; D/E > 2x = weakness'}

FLAGS (mandatory inclusions if True):
- has_hidden_leverage = {has_hidden_leverage}
- has_director_cessation = {has_director_cessation}
- compliance_issues = {compliance_issues}

MANDATORY SELF-CHECK (perform silently before output):
1. Exactly 5 strengths and 5 weaknesses
2. IF has_hidden_leverage = True → include "Governance Risk: Lifestyle Asset Financing" as weakness
3. IF has_director_cessation = True → include "Key Man Risk" as weakness
4. IF compliance_issues detected → reframe as "Character Risk" weakness
5. No metric repeated across strengths AND weaknesses
6. At least 1 structural business risk in weaknesses
7. At least 1 balance sheet or liquidity risk in weaknesses
8. All quantified claims match forensic data block above

TONE: Institutional, analytical, rating agency-grade. Separate fact from interpretation.
RETURN ONLY HTML with <strong> and <p> tags. NO MARKDOWN. NO PREAMBLE.
"""
    PROMPT_LOG["strengths_weaknesses"] = prompt

    cache_manager = FileCacheManager()
    cache_tracker = OpenAICacheTracker()
    found, cached_resp, cache_info = cache_manager.check_cache(prompt)

    if found and cached_resp:
        cache_tracker.input_tokens = cache_tracker.count_tokens(prompt)
        cache_tracker.output_tokens = cache_tracker.count_tokens(cached_resp)
        cache_tracker.cache_tokens_input = cache_tracker.input_tokens
        cache_tracker.cache_tokens_output = cache_tracker.output_tokens
        cache_tracker.cache_hit_rate = 1.0
        cache_tracker.print_openai_exact_report(model_name, prompt, cached_resp, section_name="SWOT-SW")
        return cached_resp

    if cache_info.get("type") == "system_only":
        st = cache_tracker.count_tokens(cache_manager.extract_system_prompt(prompt))
        dt_ = cache_tracker.count_tokens(cache_manager.extract_financial_data(prompt))
        cache_tracker.input_tokens = st + dt_
        cache_tracker.cache_tokens_input = st

    response_text = await run_model(prompt, model_type, model_name)

    out_tok = cache_tracker.count_tokens(response_text)
    cache_tracker.output_tokens = out_tok
    cache_tracker.total_tokens = cache_tracker.input_tokens + out_tok

    if cache_info.get("type") != "system_only":
        try:
            cache_manager.save_to_cache(prompt, response_text)
        except Exception:
            pass

    cache_tracker.print_openai_exact_report(model_name, prompt, response_text, section_name="SWOT-SW")
    return response_text


# =============================================================================
# 6. SWOT — OPPORTUNITIES & THREATS
# =============================================================================

async def build_opportunities_threats_prompt(json_data: dict, model_type: str, model_name: str) -> str:
    """
    Forensic SWOT: Opportunities & Threats.
    Stage-aware (pre-revenue / insolvent / distressed / mature).
    """
    data = json_data.get("data", {}) or {}

    # Normalize nulls
    for k in ("subsidiary_entities", "associate_entities", "joint_ventures", "holding_entities"):
        if data.get(k) is None:
            data[k] = []

    company_info = data.get("company", {}) or {}
    company_name = company_info.get("legal_name", "THE COMPANY")
    incorporation_date = company_info.get("incorporation_date", "Unknown")
    description = (data.get("description", {}) or {}).get("desc_thousand_char", "No business description")

    company_age = 0
    maturity_stage = "Mature"
    if incorporation_date != "Unknown":
        try:
            incorp_date = datetime.datetime.strptime(incorporation_date, "%Y-%m-%d")
            company_age = round((datetime.datetime.now() - incorp_date).days / 365.25, 1)
            maturity_stage = "Greenfield" if company_age < 3 else "Growth Stage" if company_age < 10 else "Mature"
        except Exception:
            pass

    financials = data.get("financials", [])
    if not financials:
        return "[ERROR] No financial data available"

    latest_fin = financials[0]
    fy_latest = latest_fin.get("year", "Unknown")
    pnl = (latest_fin.get("pnl", {}) or {}).get("lineItems", {}) or {}
    ratios = latest_fin.get("ratios", {}) or {}
    bs = latest_fin.get("bs", {}) or {}
    subtotals = bs.get("subTotals", {}) or {}
    assets_bs = bs.get("assets", {}) or {}

    def norm_pct(x):
        if not x: return 0.0
        return round(x * 100 if abs(x) < 1 else x, 2)

    revenue       = float(pnl.get("net_revenue", 0) or 0)
    pat           = float(pnl.get("profit_after_tax", 0) or 0)
    ebitda        = float(pnl.get("profit_before_interest_and_tax", 0) or 0)
    interest      = float(pnl.get("interest", 0) or 0)
    total_expenses = float(pnl.get("total_expenses", 0) or 0)
    total_debt    = float(subtotals.get("total_debt", 0) or 0)
    total_equity  = float(subtotals.get("total_equity", 0) or 0)
    total_assets  = float(assets_bs.get("given_assets_total", 0) or 0)
    fixed_assets  = float(subtotals.get("total_fixed_assets", 0) or 0)
    cash_disclosed = float(assets_bs.get("cash_and_bank_balances", 0) or 0)
    investments_in_subsidiaries = float(assets_bs.get("investment_in_subsidiary_companies", 0) or 0)

    ebitda_margin  = norm_pct(ratios.get("ebitda_margin"))
    net_margin     = norm_pct(ratios.get("net_margin"))
    debt_equity    = ratios.get("debt_by_equity", 0) or 0
    current_ratio  = ratios.get("current_ratio", 0) or 0
    interest_coverage = ratios.get("interest_coverage_ratio", 0) or 0
    roe  = norm_pct(ratios.get("return_on_equity"))
    asset_turnover = ratios.get("asset_turnover_ratio", 0) or 0

    # YoY
    revenue_prev = 0
    revenue_growth_text = "N/A (Year 1)"
    revenue_decline_pct = 0
    if len(financials) > 1:
        pnl_prev = (financials[1].get("pnl", {}) or {}).get("lineItems", {}) or {}
        revenue_prev = float(pnl_prev.get("net_revenue", 0) or 0)
        if revenue_prev > 0:
            revenue_decline_pct = (revenue - revenue_prev) / revenue_prev * 100
            revenue_growth_text = f"{revenue_decline_pct:+.1f}% YoY"

    # Peer data
    peer_data = data.get("peer_comparison", [{}])
    benchmarks = {}
    if peer_data and len(peer_data) > 0:
        benchmarks = (peer_data[0].get("benchMarks") or [{}])[0] or {}
    peer_net_margin     = benchmarks.get("median_net_margin", 0) or 0
    peer_ebitda_margin  = benchmarks.get("median_ebitda_margin", 0) or 0
    peer_asset_turnover = benchmarks.get("median_asset_turnover", 0) or 0
    peer_revenue        = benchmarks.get("median_revenue", 0) or 0
    has_peer_data = peer_net_margin > 0 and peer_asset_turnover > 0

    # Status flags
    is_pre_revenue      = revenue < 10e5
    is_negative_equity  = total_equity < 0
    is_distressed       = debt_equity > 10 and total_debt > 1e7
    is_high_leverage    = 3 <= debt_equity <= 10 and total_debt > 1e7
    is_revenue_declining = revenue_decline_pct < -10 and revenue_prev > 1e6
    is_holding_company  = (investments_in_subsidiaries / total_assets > 0.5) if total_assets > 1e6 else False
    total_capital = total_equity + total_debt
    fixed_asset_turnover = (revenue / fixed_assets) if fixed_assets > 1e6 else 0

    # Ownership
    shareholding = data.get("shareholdings_more_than_five_percent", [])
    parent_entity = "Independent"
    parent_holding_pct = 0
    ownership_type = "Public"
    if shareholding:
        for year_data in shareholding[:1]:
            for sh in year_data.get("others", []):
                hp = sh.get("shareholding_percentage", 0)
                if hp > 50:
                    parent_entity = sh.get("name", "Group Entity")
                    parent_holding_pct = hp
                    ownership_type = "Subsidiary" if hp > 90 else "Associate"
                    break

    # Subsidiaries/JVs
    subsidiaries = data.get("subsidiary_entities") or []
    joint_ventures = data.get("joint_ventures") or []
    subsidiary_count = len(subsidiaries) if isinstance(subsidiaries, list) else 0
    jv_count = len(joint_ventures) if isinstance(joint_ventures, list) else 0

    # Compliance
    epfo = data.get("establishments_registered_with_epfo", []) or []
    compliance_issues = []
    for estab in epfo:
        ps = (estab.get("payment_timeliness") or "")
        if "After Due Date" in ps or "Default" in ps:
            compliance_issues.append("EPFO/PF payment delays")
            break

    # Open charges / lenders
    open_charges = data.get("open_charges", []) or []
    total_charges = sum(float(c.get("amount", 0) or 0) for c in open_charges)
    lender_count  = len(set(c.get("holder_name") for c in open_charges if c.get("holder_name")))

    # Sector context
    desc_lower = description.lower()
    sector_context = "General business operations"
    sector_threats, sector_opportunities = [], []
    if "catalytic" in desc_lower or "emission" in desc_lower:
        sector_context = "Automotive emission control (catalytic converters)"
        sector_threats.append("EV Transition risk (30% EV penetration target by 2030)")
    elif "textile" in desc_lower or "garment" in desc_lower:
        sector_context = "Textile manufacturing"
        sector_threats.append("BIS Quality Control Order compliance cost ~2–3% of revenue")
    elif "rice" in desc_lower or "agro" in desc_lower:
        sector_context = "Agro processing"
        sector_threats.append("Export Policy Risk (rice export ban precedent 2022)")
        sector_opportunities.append("Current export policy permits basmati exports")
    elif "software" in desc_lower or "saas" in desc_lower:
        sector_context = "Software/Technology"
        sector_threats.append("IT attrition 20–25% annually (NASSCOM)")
    else:
        sector_context = description[:200] if description else "Diversified operations"

    cash_pct_text = f"({cash_disclosed/revenue*100:.1f}% of revenue)" if revenue > 1e5 else "(N/A)"

    # Stage-aware mandates
    if is_pre_revenue:
        monthly_burn = (total_expenses / 12) if total_expenses > 1e5 else 1e5
        runway = (cash_disclosed / monthly_burn) if monthly_burn > 0 else 999
        opp_mandate = f"PRE-REVENUE MODE: Focus on runway ({runway:.1f} months), parent support, zero-debt advantage, revenue milestone."
        thr_mandate = f"PRE-REVENUE MODE: Focus on burn rate sustainability, revenue validation, funding gap, key-person dependency."
    elif is_negative_equity:
        opp_mandate = f"NEGATIVE EQUITY OVERRIDE: Label these as Restructuring Options. Focus on debt restructuring, asset monetization, strategic recapitalization, operational turnaround."
        thr_mandate = f"TECHNICAL INSOLVENCY: Focus on covenant breach risk, liquidation risk, lender enforcement risk."
    elif is_distressed:
        opp_mandate = "DISTRESSED MODE: Focus on operational stabilization, asset disposals, covenant renegotiation, lender trust restoration."
        thr_mandate = "DISTRESSED MODE: Focus on D/E above 10x risk, debt service sustainability, credit line renewal risk."
    else:
        opp_mandate = "Generate 5 opportunities grounded in forensic data — market expansion, capacity utilization, technology upgrade, export potential, balance sheet optimization."
        thr_mandate = "Generate 5 threats grounded in forensic data — sector risks, raw material, competitive, regulatory, leverage/liquidity threats."

    prompt = f"""
You are a forensic credit analyst. Generate EXACTLY 5 OPPORTUNITIES and 5 THREATS for {company_name}.

{HTML_OUTPUT_DIRECTIVE.replace('IMPORTANT UNIVERSAL OUTPUT DIRECTIVE:', 'OUTPUT FORMAT:')}

FORENSIC DATA (FY{fy_latest}):
Revenue: INR {revenue/1e7:.2f} Cr ({revenue_growth_text})  |  EBITDA Margin: {ebitda_margin:.1f}%  |  Net Margin: {net_margin:.1f}%
D/E: {debt_equity:.2f}x  |  ICR: {interest_coverage:.2f}x  |  Current Ratio: {current_ratio:.2f}x
Cash: INR {cash_disclosed/1e7:.2f} Cr {cash_pct_text}  |  Total Debt: INR {total_debt/1e7:.2f} Cr
Company Age: {company_age} years ({maturity_stage})  |  Sector: {sector_context}
Subsidiaries: {subsidiary_count}  |  JVs: {jv_count}  |  Lenders: {lender_count}
Compliance Issues: {compliance_issues or "None detected"}
Sector Opportunities: {sector_opportunities or ["None identified"]}
Sector Threats: {sector_threats or ["None identified"]}

OPPORTUNITY MANDATE: {opp_mandate}
THREAT MANDATE: {thr_mandate}

Every point must reference a specific data element from the forensic block.
RETURN ONLY HTML. NO MARKDOWN. NO PREAMBLE.
"""
    PROMPT_LOG["opportunities_threats"] = prompt

    cache_manager = FileCacheManager()
    cache_tracker = OpenAICacheTracker()
    found, cached_resp, cache_info = cache_manager.check_cache(prompt)

    if found and cached_resp:
        cache_tracker.input_tokens = cache_tracker.count_tokens(prompt)
        cache_tracker.output_tokens = cache_tracker.count_tokens(cached_resp)
        cache_tracker.cache_tokens_input = cache_tracker.input_tokens
        cache_tracker.cache_tokens_output = cache_tracker.output_tokens
        cache_tracker.cache_hit_rate = 1.0
        cache_tracker.print_openai_exact_report(model_name, prompt, cached_resp, section_name="SWOT-OT")
        return cached_resp

    if cache_info.get("type") == "system_only":
        st = cache_tracker.count_tokens(cache_manager.extract_system_prompt(prompt))
        dt_ = cache_tracker.count_tokens(cache_manager.extract_financial_data(prompt))
        cache_tracker.input_tokens = st + dt_
        cache_tracker.cache_tokens_input = st

    response_text = await run_model(prompt, model_type, model_name)

    out_tok = cache_tracker.count_tokens(response_text)
    cache_tracker.output_tokens = out_tok
    cache_tracker.total_tokens = cache_tracker.input_tokens + out_tok

    if cache_info.get("type") != "system_only":
        try:
            cache_manager.save_to_cache(prompt, response_text)
        except Exception:
            pass

    cache_tracker.print_openai_exact_report(model_name, prompt, response_text, section_name="SWOT-OT")
    return response_text


# =============================================================================
# 7. MANAGEMENT ANALYSIS
# =============================================================================

async def generate_management_analysis(json_data: dict, model_type: str, model_name: str) -> str:
    """
    Generates the Management Analysis section.
    Extracts board composition, governance, compliance, and capital infusion data
    from MCA/authorized_signatories records.
    """
    data = json_data.get("data", {}) or {}
    company_info = data.get("company", {}) or {}
    company_name = company_info.get("legal_name", "THE COMPANY")
    incorporation_date = company_info.get("incorporation_date", "Unknown")

    company_age = 0
    maturity_stage = "Mature"
    if incorporation_date != "Unknown":
        try:
            incorp = datetime.datetime.strptime(incorporation_date, "%Y-%m-%d")
            company_age = round((datetime.datetime.now() - incorp).days / 365.25, 1)
            maturity_stage = "Greenfield" if company_age < 3 else "Growth Stage" if company_age < 10 else "Mature"
        except Exception:
            pass

    paid_up = float(company_info.get("paid_up_capital", 0) or 0)
    paid_up_cr = paid_up / 1e7

    auth_sigs = data.get("authorized_signatories", []) or []
    total_directors = len(auth_sigs)

    managing_director = next((d for d in auth_sigs if "managing" in (d.get("designation") or "").lower()), None)
    executive_directors = [d for d in auth_sigs if "executive" in (d.get("designation") or "").lower()]
    independent_directors = [d for d in auth_sigs if "independent" in (d.get("designation") or "").lower()]

    from datetime import datetime as dt, timedelta
    resigned_directors = [d for d in auth_sigs if d.get("date_of_cessation")]
    director_churn_detected = any(
        dt.strptime(d["date_of_cessation"], "%Y-%m-%d") > dt.now() - timedelta(days=730)
        for d in resigned_directors if d.get("date_of_cessation")
    )

    # GST compliance
    gst_data = data.get("gst_details", []) or []
    gst_delayed_states = []
    for g in gst_data:
        for filing in (g.get("recent_filings", []) or []):
            if (filing.get("filing_status") or "").lower() in ("pending", "late"):
                gst_delayed_states.append(g.get("state", ""))
                break
    gst_compliance_issue = len(gst_delayed_states) > 0

    # Capital infusions
    allotments = data.get("share_allotments", []) or []
    recent_allotments = []
    for a in allotments:
        try:
            allot_date = dt.strptime(a.get("date", ""), "%Y-%m-%d")
            if allot_date > dt.now() - timedelta(days=730):
                amt = float(a.get("amount", 0) or 0) / 1e7
                recent_allotments.append({"date": a["date"], "amount": amt})
        except Exception:
            pass
    capital_infusion_detected = len(recent_allotments) >= 2

    # Network summary (cross-directorships)
    network_summary = []
    for d in auth_sigs[:5]:
        ext = d.get("external_directorships") or 0
        if ext:
            network_summary.append(f"{d.get('name', 'Unknown')} holds {ext} external directorship(s)")

    # Last AGM / filing
    last_agm = company_info.get("last_agm_date", "Not Disclosed")
    last_filing = company_info.get("last_mca_filing_date", "Not Disclosed")
    name_history = data.get("name_change_history", []) or []
    has_name_changes = len(name_history) > 0

    # Ownership
    shareholding = data.get("shareholdings_more_than_five_percent", []) or []
    parent_entity = "Independent"
    parent_holding_pct = 0
    ownership_type = "Independent"
    for year_data in shareholding[:1]:
        for sh in year_data.get("others", []):
            hp = sh.get("shareholding_percentage", 0)
            if hp > 90:
                parent_entity = sh.get("name", "Group Entity")
                parent_holding_pct = hp
                ownership_type = "Wholly Owned Subsidiary"
                break

    prompt = f"""
You are a senior credit analyst writing the Management Analysis section of a Credit Appraisal Memorandum.

{HTML_OUTPUT_DIRECTIVE}

FORENSIC DATA BLOCK:
Company: {company_name}
Incorporation Date: {incorporation_date} ({company_age} years old — {maturity_stage} stage)
Paid-Up Capital: Rs {paid_up_cr:.2f} Cr
MCA Charges (sum): Rs {company_info.get('sum_of_charges', 0)/1e7:.2f} Cr

BOARD COMPOSITION ({total_directors} directors):
- Managing Director: {managing_director.get('name', 'None disclosed') if managing_director else 'Not disclosed'}
- Executive Directors: {len(executive_directors)}
- Independent Directors: {len(independent_directors)}

GOVERNANCE:
- Last AGM: {last_agm}
- Last Filing: {last_filing}
- Name Changes: {len(name_history)} ({"Yes" if has_name_changes else "No"})
- Director Churn (last 24m): {"Yes — " + str(len(resigned_directors)) + " resignations" if director_churn_detected else "None"}
- Cross-Directorships: {", ".join(network_summary[:3]) if network_summary else "None disclosed"}

COMPLIANCE:
- GST Filing Delays: {"Yes — " + str(len(gst_delayed_states)) + " state(s): " + ", ".join(gst_delayed_states[:3]) if gst_compliance_issue else "None detected"}
- Capital Infusions (last 24m): {"Yes — " + str(len(recent_allotments)) + " round(s)" if capital_infusion_detected else "None"}

OWNERSHIP: {ownership_type} {f"({parent_holding_pct:.0f}% by {parent_entity})" if parent_entity != "Independent" else ""}

CONTENT REQUIREMENTS:
1. Company Overview: incorporation date, business activity, operational maturity
2. Ownership Structure: exact ownership type and shareholding %
3. Board Composition: only disclosed directors with DINs
4. Governance: AGM dates, filing status, name change history
5. Track Record: company age, compliance status, parent backing (if WOS)
6. Connect the dots: director cessation → group support risk; GST delays → character risk; capital infusions + debt → leverage assessment

DO NOT:
- Invent promoter families or "flagship" claims
- Assume market cap without listed exchange data
- Invent director experience not in MCA records

TONE: Formal credit analyst. Factual, conservative. Suitable for bank credit committee.
RETURN ONLY HTML. NO MARKDOWN.
"""
    PROMPT_LOG["management_analysis"] = prompt

    cache_manager = FileCacheManager()
    cache_tracker = OpenAICacheTracker()
    found, cached_resp, cache_info = cache_manager.check_cache(prompt)

    if found and cached_resp:
        cache_tracker.input_tokens = cache_tracker.count_tokens(prompt)
        cache_tracker.output_tokens = cache_tracker.count_tokens(cached_resp)
        cache_tracker.cache_tokens_input = cache_tracker.input_tokens
        cache_tracker.cache_tokens_output = cache_tracker.output_tokens
        cache_tracker.cache_hit_rate = 1.0
        cache_tracker.print_openai_exact_report(model_name, prompt, cached_resp, section_name="Management Analysis")
        return cached_resp

    if cache_info.get("type") == "system_only":
        st = cache_tracker.count_tokens(cache_manager.extract_system_prompt(prompt))
        dt_ = cache_tracker.count_tokens(cache_manager.extract_financial_data(prompt))
        cache_tracker.input_tokens = st + dt_
        cache_tracker.cache_tokens_input = st

    response_text = await run_model(prompt, model_type, model_name)
    out_tok = cache_tracker.count_tokens(response_text)
    cache_tracker.output_tokens = out_tok
    cache_tracker.total_tokens = cache_tracker.input_tokens + out_tok

    if cache_info.get("type") != "system_only":
        try:
            cache_manager.save_to_cache(prompt, response_text)
        except Exception:
            pass

    cache_tracker.print_openai_exact_report(model_name, prompt, response_text, section_name="Management Analysis")
    return response_text


# =============================================================================
# 8. FINANCIAL PROFILE
# =============================================================================

def extract_financial_core(financials: list) -> dict:
    """Extract the latest 3 years of working capital and efficiency metrics."""
    all_years = sorted(
        [f.get("year") for f in financials if isinstance(f, dict) and f.get("year")],
        reverse=True,
    )[:3]
    if not all_years:
        return {}

    fy = {f.get("year"): f for f in financials if f.get("year") in all_years}

    def g(year, *path):
        cur = fy.get(year, {})
        for p in path:
            if not isinstance(cur, dict):
                return "-"
            cur = cur.get(p, None)
            if cur is None:
                return "-"
        return safe(cur)

    result = {}
    for i, yr in enumerate(sorted(fy.keys(), reverse=True)):
        label = f"FY{i+1}"
        result[f"{label}_revenue"]      = fmt_cr(g(yr, "pnl", "lineItems", "net_revenue"))
        result[f"{label}_assets"]       = fmt_cr(g(yr, "bs", "assets", "given_assets_total"))
        result[f"{label}_equity"]       = fmt_cr(g(yr, "bs", "subTotals", "total_equity"))
        result[f"{label}_ccc"]          = safe(g(yr, "ratios", "cash_conversion_cycle"))
        result[f"{label}_sales_nfa"]    = safe(g(yr, "ratios", "sales_by_net_fixed_assets"))
        result[f"{label}_payables_days"] = safe(g(yr, "ratios", "payables_by_sales_days"))
    return result


async def generate_financial_profile_analysis(json_data: dict, model_type: str, model_name: str) -> str:
    """
    Generates the Financial Profile section — covers revenue trajectory,
    asset base, working capital CCC, asset efficiency, and leverage.
    Uses pre-calculated templates to avoid direction errors.
    """
    financials = json_data.get("data", {}).get("financials", [])
    metrics = extract_financial_core(financials)
    company_data = json_data.get("data", {}) or {}
    company_name = (company_data.get("company", {}) or {}).get("legal_name", "THE COMPANY")
    incorporation_date = (company_data.get("company", {}) or {}).get("incorporation_date", "Unknown")

    company_age = "Unknown"
    maturity_stage = "Established"
    if incorporation_date != "Unknown":
        try:
            inc_year = int(incorporation_date.split("-")[0])
            company_age_num = 2025 - inc_year
            company_age = company_age_num
            maturity_stage = "Greenfield" if company_age_num < 5 else "Growth Stage" if company_age_num < 10 else "Mature"
        except Exception:
            pass

    def safe_float(val):
        if val in ("-", None, ""): return 0.0
        try:
            return float(str(val).replace(" Cr", "").replace(",", ""))
        except Exception:
            return 0.0

    revenue_fy1 = safe_float(metrics.get("FY1_revenue"))
    revenue_fy2 = safe_float(metrics.get("FY2_revenue"))
    assets_fy1  = safe_float(metrics.get("FY1_assets"))
    equity_fy1  = safe_float(metrics.get("FY1_equity"))
    ccc_fy1     = safe_float(metrics.get("FY1_ccc"))
    ccc_fy2     = safe_float(metrics.get("FY2_ccc"))
    sales_nfa_fy1 = safe_float(metrics.get("FY1_sales_nfa"))
    payables_fy1  = safe_float(metrics.get("FY1_payables_days"))

    revenue_jump_pct = ((revenue_fy1 - revenue_fy2) / revenue_fy2 * 100) if revenue_fy2 > 0 else 0
    debt_implied = assets_fy1 - equity_fy1
    debt_equity_ratio = (debt_implied / equity_fy1) if equity_fy1 > 0 else 0
    wc_improvement = ccc_fy2 - ccc_fy1 if (ccc_fy1 > 0 and ccc_fy2 > 0) else 0

    prompt = f"""
You are a forensic financial analyst. Write the Financial Profile section of a CAM report.

{HTML_OUTPUT_DIRECTIVE}

FINANCIAL METRICS (pre-calculated, use verbatim):
{json.dumps(metrics, indent=2)}

COMPANY: {company_name}  |  Age: {company_age} years ({maturity_stage})

PRE-CALCULATED CONTEXT:
Revenue YoY change: {revenue_jump_pct:+.1f}%
Implied Debt/Equity: {debt_equity_ratio:.2f}x
CCC trend: {"improving" if wc_improvement > 2 else "deteriorating" if wc_improvement < -2 else "stable"} ({wc_improvement:+.0f} days)
Asset model: {"fixed-asset-light" if sales_nfa_fy1 > 5 else "capital-intensive" if sales_nfa_fy1 > 0 else "undetermined"}

LEVERAGE FLAGS:
- D/E > 2x: {"YES — cite in balance sheet analysis" if debt_equity_ratio > 2 else "NO"}
- D/E > 5x: {"YES — ADD CRITICAL FLAG" if debt_equity_ratio > 5 else "NO"}

SECTIONS TO WRITE:
1. Revenue Trajectory (2–3 sentences with FY1/FY2/FY3 values)
2. Balance Sheet Overview (assets, equity, implied leverage)
3. Asset Efficiency (Sales/NFA ratio trend and interpretation)
4. Working Capital Profile (CCC trend with cash impact quantification)
5. Payables Analysis (payables days vs CCC funding gap)

All figures must come from the metrics block above.
RETURN ONLY HTML. NO MARKDOWN.
"""
    PROMPT_LOG["financial_profile"] = prompt

    cache_manager = FileCacheManager()
    cache_tracker = OpenAICacheTracker()
    found, cached_resp, cache_info = cache_manager.check_cache(prompt)

    if found and cached_resp:
        cache_tracker.input_tokens = cache_tracker.count_tokens(prompt)
        cache_tracker.output_tokens = cache_tracker.count_tokens(cached_resp)
        cache_tracker.cache_tokens_input = cache_tracker.input_tokens
        cache_tracker.cache_tokens_output = cache_tracker.output_tokens
        cache_tracker.cache_hit_rate = 1.0
        cache_tracker.print_openai_exact_report(model_name, prompt, cached_resp, section_name="Financial Profile")
        return cached_resp

    if cache_info.get("type") == "system_only":
        st = cache_tracker.count_tokens(cache_manager.extract_system_prompt(prompt))
        dt_ = cache_tracker.count_tokens(cache_manager.extract_financial_data(prompt))
        cache_tracker.input_tokens = st + dt_
        cache_tracker.cache_tokens_input = st

    response_text = await run_model(prompt, model_type, model_name)
    out_tok = cache_tracker.count_tokens(response_text)
    cache_tracker.output_tokens = out_tok
    cache_tracker.total_tokens = cache_tracker.input_tokens + out_tok

    if cache_info.get("type") != "system_only":
        try:
            cache_manager.save_to_cache(prompt, response_text)
        except Exception:
            pass

    cache_tracker.print_openai_exact_report(model_name, prompt, response_text, section_name="Financial Profile")
    return response_text


# =============================================================================
# 9. FINANCIAL PROFILE COMPARISON TABLE  (no LLM — pure data extraction)
# =============================================================================

def build_financial_comparison(financials: list) -> list:
    """
    Returns a list of rows for the Financial Profile comparison table.
    Each row: [Metric, FY1_value, FY2_value, FY3_value, YoY_change]
    """
    def get_metric(year, path):
        for f in financials:
            if f.get("year") == year:
                val = f
                for p in path:
                    if isinstance(val, dict):
                        val = val.get(p)
                    else:
                        return None
                return val
        return None

    years = sorted(
        [f.get("year") for f in financials if isinstance(f, dict) and f.get("year")],
        reverse=True,
    )[:3]
    while len(years) < 3:
        years.append(None)

    def fv(year, path):
        if year is None:
            return "-"
        return fmt_num(get_metric(year, path))

    y1, y2, y3 = years[0], years[1], years[2]

    rows = [
        ["Revenue (Rs Cr)",      fv(y3, ["pnl", "lineItems", "net_revenue"]),
                                  fv(y2, ["pnl", "lineItems", "net_revenue"]),
                                  fv(y1, ["pnl", "lineItems", "net_revenue"]), "-"],
        ["EBITDA Margin (%)",     fv(y3, ["ratios", "ebitda_margin"]),
                                  fv(y2, ["ratios", "ebitda_margin"]),
                                  fv(y1, ["ratios", "ebitda_margin"]), "-"],
        ["Net Margin (%)",        fv(y3, ["ratios", "net_margin"]),
                                  fv(y2, ["ratios", "net_margin"]),
                                  fv(y1, ["ratios", "net_margin"]), "-"],
        ["Operating Cash Flow",   fv(y3, ["cash_flow", "cash_flows_from_used_in_operating_activities"]),
                                  fv(y2, ["cash_flow", "cash_flows_from_used_in_operating_activities"]),
                                  fv(y1, ["cash_flow", "cash_flows_from_used_in_operating_activities"]), "-"],
        ["Capex (Rs Cr)",         fv(y3, ["cash_flow", "cash_outflow_from_purchase_of_assets"]),
                                  fv(y2, ["cash_flow", "cash_outflow_from_purchase_of_assets"]),
                                  fv(y1, ["cash_flow", "cash_outflow_from_purchase_of_assets"]), "-"],
    ]
    return rows


def generate_financial_profile_comparison_table(json_data: dict) -> list:
    financials = json_data.get("data", {}).get("financials", [])
    return build_financial_comparison(financials)


# =============================================================================
# 10. CREDIT RATING SUMMARY
# =============================================================================

def _clean_agency_name(name: str) -> str:
    if not name:
        return "External Agency"
    n = name.lower()
    if "india" in n and "rating" in n: return "India Ratings"
    if "icra" in n: return "ICRA"
    if "crisil" in n: return "CRISIL"
    if "care" in n: return "CARE"
    return name.upper()


def extract_credit_rating_data_local(json_data: dict) -> tuple:
    """Returns (long_term, short_term, outlook, total_facilities, rationale_list, agency, latest_date)."""
    ratings = json_data.get("data", {}).get("credit_ratings", []) or []
    import datetime as dt_mod

    long_term = None
    short_term = None
    outlook = "Stable"
    total_facilities = 0.0
    rationale_list = []
    primary_agency = "ICRA"
    latest_date = None
    long_term_date = None
    short_term_date = None

    for r in ratings:
        r_date = None
        try:
            r_date = dt_mod.datetime.strptime(r.get("rating_date", ""), "%Y-%m-%d").date()
            if latest_date is None or r_date > latest_date:
                latest_date = r_date
                primary_agency = r.get("rating_agency", "ICRA")
        except Exception:
            pass

        try:
            amt = r.get("amount")
            if amt:
                total_facilities += float(amt)
        except Exception:
            pass

        for d in (r.get("rating_details") or []):
            val = (d.get("rating") or "").strip().upper()
            if not val:
                continue
            if val.startswith(("A1", "A2", "A3", "A4")):
                if short_term_date is None or (r_date and r_date >= short_term_date):
                    short_term = val
                    short_term_date = r_date
            else:
                if long_term_date is None or (r_date and r_date >= long_term_date):
                    long_term = val
                    if d.get("outlook"):
                        outlook = d.get("outlook")
                    long_term_date = r_date

        if r.get("rationale"):
            rationale_list.append(r["rationale"])
        if r.get("key_rating_drivers"):
            rationale_list.extend(r["key_rating_drivers"])

    return (
        long_term or "Not Available",
        short_term or "Not Available",
        outlook,
        total_facilities,
        rationale_list[:8],
        primary_agency,
        latest_date,
    )


def build_credit_rating_prompt_local(
    long_term, short_term, outlook, total_facilities, rationale_points, agency, rating_date
) -> str:
    agency_clean = _clean_agency_name(agency)
    total_fmt = f"Rs. {total_facilities/1e7:,.2f} Crore" if total_facilities > 0 else ""
    import datetime as dt_mod
    date_str = rating_date.strftime("%B %d, %Y") if rating_date else "Recent"
    rationale_text = (
        "\n".join(f"- {pt}" for pt in rationale_points)
        if rationale_points
        else f"No specific rationale provided. Generate standard credit strengths for {long_term}-rated companies."
    )

    return f"""
You are a senior credit rating analyst. Produce a summary matching the style below.

{HTML_OUTPUT_DIRECTIVE}

INPUT DATA:
- Agency: {agency_clean}
- Date: {date_str}
- Long-Term Rating: {long_term}
- Short-Term Rating: {short_term}
- Outlook: {outlook}
{f"- Total Rated Facilities: {total_fmt}" if total_fmt else ""}
- Key Rationale Points:
{rationale_text}

OUTPUT INSTRUCTIONS:
1. Header: Start with "Summary of External Ratings:"
2. Summary Section: Write 3 bullet points:
   - Long-Term: facilities rated {long_term} by {agency_clean}, maintaining a {outlook} outlook.
   - Short-Term: facilities rated {short_term}.
   - One sentence on safety/risk level.
3. {f"Total Rated Facilities: {total_fmt}" if total_fmt else "Omit Total Facilities section entirely."}
4. Rating Rationale header "RATING RATIONALE:" with 5–7 crisp bullet points.
   - Use provided rationale if available; otherwise generate standard strengths for {long_term}-rated entities.
   - No sub-headers like "Credit Quality:" — just bullet points.

GENERATE OUTPUT NOW.
"""


async def generate_credit_rating_summary(json_data: dict, model_type: str, model_name: str) -> str:
    lt, st, out, fac, rat, agency, date = extract_credit_rating_data_local(json_data)
    prompt = build_credit_rating_prompt_local(lt, st, out, fac, rat, agency, date)
    PROMPT_LOG["credit_rating_summary"] = prompt

    cache_manager = FileCacheManager()
    cache_tracker = OpenAICacheTracker()
    found, cached_resp, cache_info = cache_manager.check_cache(prompt)

    if found and cached_resp:
        cache_tracker.input_tokens = cache_tracker.count_tokens(prompt)
        cache_tracker.output_tokens = cache_tracker.count_tokens(cached_resp)
        cache_tracker.cache_tokens_input = cache_tracker.input_tokens
        cache_tracker.cache_tokens_output = cache_tracker.output_tokens
        cache_tracker.cache_hit_rate = 1.0
        cache_tracker.print_openai_exact_report(model_name, prompt, cached_resp, section_name="Credit Rating Summary")
        return cached_resp

    if cache_info.get("type") == "system_only":
        st_tok = cache_tracker.count_tokens(cache_manager.extract_system_prompt(prompt))
        dt_tok = cache_tracker.count_tokens(cache_manager.extract_financial_data(prompt))
        cache_tracker.input_tokens = st_tok + dt_tok
        cache_tracker.cache_tokens_input = st_tok

    response_text = await run_model(prompt, model_type, model_name)
    out_tok = cache_tracker.count_tokens(response_text)
    cache_tracker.output_tokens = out_tok
    cache_tracker.total_tokens = cache_tracker.input_tokens + out_tok

    if cache_info.get("type") != "system_only":
        try:
            cache_manager.save_to_cache(prompt, response_text)
        except Exception:
            pass

    cache_tracker.print_openai_exact_report(model_name, prompt, response_text, section_name="Credit Rating Summary")
    return response_text


# =============================================================================
# HELPER: extract_sections  (credit rating data for the sections dict)
# =============================================================================

def extract_sections(json_data: dict) -> dict:
    """Extract and normalize credit rating sections for the pipeline results dict."""
    data = json_data

    def normalize_agency(name: str) -> str:
        if not name: return ""
        n = name.lower().strip()
        for kw, label in [("icra","icra"),("crisil","crisil"),("care","care"),
                          ("brickwork","brickwork"),("acuite","acuite")]:
            if kw in n: return label
        if "india" in n and "rating" in n: return "india ratings"
        return n

    AGENCY_PRIORITY = ["icra","crisil","care","india ratings","brickwork","acuite"]

    credit_full = deep_get(data, "credit_ratings") or []
    for r in credit_full:
        r["agency_norm"] = normalize_agency(r.get("rating_agency"))

    agency_groups: dict = {}
    for r in credit_full:
        agency_groups.setdefault(r["agency_norm"], []).append(r)

    primary_agency = next((ag for ag in AGENCY_PRIORITY if ag in agency_groups), None)
    primary_ratings = agency_groups.get(primary_agency, [])

    return {
        "name":                  deep_get(data, "name"),
        "legal_name":            deep_get(data, "legal_name") or deep_get(data, "legalName"),
        "cin":                   deep_get(data, "cin"),
        "pan":                   deep_get(data, "pan"),
        "full_address":          deep_get(data, "full_address") or deep_get(data, "registered_address"),
        "business_profile":      deep_get(data, "desc_thousand_char"),
        "primary_rating_agency": primary_agency,
        "credit_ratings_primary": primary_ratings,
        "credit_ratings_all":    credit_full,
        "financials":            deep_get(data, "financials") or [],
    }


# =============================================================================
# 11. MASTER PIPELINE
# =============================================================================

async def run_full_pipeline_campro(json_data: dict, model_type: str, model_name: str) -> dict:
    """
    Orchestrates the full CAM report generation.
    Runs all 10 sections sequentially, then generates the executive summary.
    Returns a unified results dict with content, errors, and report_status.
    """
    PROMPT_LOG.clear()

    if model_type == "public":
        try:
            warmup_ok = warmup_vertex_auth(model=model_name)
            logger.info("[CAMPRO] Vertex warmup status for model %s: %s", model_name, warmup_ok)
        except Exception as exc:
            logger.warning("[CAMPRO] Vertex warmup failed: %s", exc)

    results = {
        "sections": extract_sections(json_data),
        "prompt_log": PROMPT_LOG,
    }
    generation_errors = []

    section_specs = [
        ("industry_analysis",                "Industry Analysis",
            lambda: get_industry_analysis(json_data, model_type, model_name)),
        ("financial_analysis",               "Financial Analysis",
            lambda: generate_financial_analysis(json_data, model_type, model_name)),
        ("strengths_weaknesses",             "SWOT Strengths and Weaknesses",
            lambda: build_strengths_weaknesses_prompt(json_data, model_type, model_name)),
        ("opportunities_threats",            "SWOT Opportunities and Threats",
            lambda: build_opportunities_threats_prompt(json_data, model_type, model_name)),
        ("management_analysis",              "Management Analysis",
            lambda: generate_management_analysis(json_data, model_type, model_name)),
        ("financial_profile",                "Financial Profile",
            lambda: generate_financial_profile_analysis(json_data, model_type, model_name)),
        ("financial_profile_comparison_table","Financial Profile Comparison Table",
            lambda: generate_financial_profile_comparison_table(json_data)),
        ("credit_rating_summary",            "Credit Rating Summary",
            lambda: generate_credit_rating_summary(json_data, model_type, model_name)),
        ("business_analysis",                "Business Analysis",
            lambda: generate_business_analysis(json_data, model_type, model_name)),
        ("ews_output",                       "Early Warning Signals",
            lambda: run_unified_ews_campro(json_data, model_type, model_name)),
    ]

    for section_key, section_title, resolver in section_specs:
        value, error = await _resolve_report_section(section_key, section_title, resolver)
        results[section_key] = value
        if error:
            generation_errors.append(error)

    executive_summary, exec_err = await _resolve_report_section(
        "executive_summary",
        "Executive Summary",
        lambda: generate_executive_summary(json_data, results, model_type, model_name),
    )
    results["executive_summary"] = executive_summary
    if exec_err:
        generation_errors.append(exec_err)

    results["generation_errors"] = generation_errors
    results["report_status"] = _derive_report_status(results, generation_errors)

    return results


# Deferred import to avoid circular dependency (EWS is in campro_ews.py)
def run_unified_ews_campro(json_data, model_type, model_name):
    from campro_ews import run_unified_ews_campro as _run_ews
    return _run_ews(json_data, model_type, model_name)
