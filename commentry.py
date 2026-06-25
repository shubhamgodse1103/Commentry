import asyncio
import json
import re
from pathlib import Path
from typing import Any

from bs4 import BeautifulSoup

from campro_commentary import run_full_pipeline_campro
from campro_config import CONFIG


DEFAULT_INPUT_FILE = "Probe_response.txt"
DEFAULT_OUTPUT_FILE = "commentary_output.txt"


def _derive_industry_segments_from_text(text: str) -> list[dict[str, Any]]:
    normalized = (text or "").lower()
    if any(word in normalized for word in ["steel", "iron ore", "blast furnace", "rebars", "wire rods"]):
        return [{"industry": "Metals and Minerals", "segments": ["Mining", "Steel"]}]
    if any(word in normalized for word in ["software", "saas", "data science", "hosting", "consulting"]):
        return [{"industry": "Information Technology", "segments": ["Software Services", "SaaS"]}]
    if any(word in normalized for word in ["pharma", "laborator", "diagnostic", "biotech", "healthcare"]):
        return [{"industry": "Healthcare", "segments": ["Diagnostics", "Life Sciences"]}]
    return []


def _derive_principal_business_activities(text: str) -> list[dict[str, Any]]:
    normalized = (text or "").lower()
    activities: list[dict[str, Any]] = []
    if "steel" in normalized:
        activities.extend([
            {"activity": "Integrated steel manufacturing", "code": "steel_manufacturing"},
            {"activity": "Mining and processing of iron ore and coal", "code": "mining_processing"},
            {"activity": "Manufacture and distribution of finished steel products", "code": "finished_steel_products"},
        ])
    if "software" in normalized or "saas" in normalized:
        activities.extend([
            {"activity": "Software development services", "code": "software_services"},
            {"activity": "Software as a Service offerings", "code": "saas"},
        ])
    if "diagnostic" in normalized or "laborator" in normalized:
        activities.append({"activity": "Diagnostics and life sciences solutions", "code": "diagnostics"})
    return activities


def _normalize_probe_payload(payload: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise ValueError("Probe payload must be a JSON object.")

    if isinstance(payload.get("data"), dict):
        return payload

    if isinstance(payload.get("response"), dict) and isinstance(payload["response"].get("data"), dict):
        return payload["response"]

    if isinstance(payload.get("result"), dict) and isinstance(payload["result"].get("data"), dict):
        return payload["result"]

    report = payload.get("report")
    if isinstance(report, dict) and isinstance(report.get("sections"), dict):
        sections = report["sections"]
        business_profile = sections.get("business_profile") or ""
        industry_segments = _derive_industry_segments_from_text(business_profile)
        principal_activities = _derive_principal_business_activities(business_profile)
        company = {
            "legal_name": sections.get("legal_name") or sections.get("name"),
            "cin": sections.get("cin") or payload.get("cin"),
            "pan": sections.get("pan"),
            "full_address": sections.get("full_address"),
            "registered_address": sections.get("full_address"),
            "status": "Active",
            "classification": "Not provided",
        }
        return {
            "data": {
                "company": company,
                "desc_thousand_char": business_profile,
                "description": {"desc_thousand_char": business_profile},
                "credit_ratings": sections.get("credit_ratings_all") or sections.get("credit_ratings_primary") or [],
                "financials": sections.get("financials") or [],
                "industry_segments": industry_segments,
                "principal_business_activities": principal_activities,
                "joint_ventures": [],
                "associate_entities": [],
                "subsidiary_entities": [],
                "authorized_signatories": [],
                "shareholdings_summary": {},
            }
        }

    raise ValueError(
        "Unsupported probe format. Expected top-level `data`, `response.data`, `result.data`, or the existing `report.sections` structure in Probe_response.txt."
    )


def load_probe_payload(input_path: Path) -> dict[str, Any]:
    text = input_path.read_text(encoding="utf-8")
    payload = json.loads(text)
    return _normalize_probe_payload(payload)


def _stringify_section(value: Any) -> str:
    if value in (None, "", [], {}):
        return ""
    if isinstance(value, str):
        return value.strip()
    return json.dumps(value, indent=2, ensure_ascii=False)


def _html_to_text(value: Any) -> str:
    raw = _stringify_section(value)
    if not raw:
        return ""
    if "<" not in raw or ">" not in raw:
        return raw

    soup = BeautifulSoup(raw, "html.parser")

    for br in soup.find_all("br"):
        br.replace_with("\n")

    blocks: list[str] = []
    for tag in soup.find_all(["h1", "h2", "h3", "p", "li", "tr"]):
        if tag.name in {"h1", "h2", "h3"}:
            text = " ".join(tag.get_text(" ", strip=True).split())
            if text:
                blocks.append(text.upper())
        elif tag.name == "li":
            text = " ".join(tag.get_text(" ", strip=True).split())
            if text:
                blocks.append(f"- {text}")
        elif tag.name == "tr":
            cells = [" ".join(cell.get_text(" ", strip=True).split()) for cell in tag.find_all(["th", "td"])]
            cells = [cell for cell in cells if cell]
            if cells:
                blocks.append(" | ".join(cells))
        else:
            text = " ".join(tag.get_text(" ", strip=True).split())
            if text:
                blocks.append(text)

    if not blocks:
        text = soup.get_text("\n", strip=True)
        text = re.sub(r"\n{3,}", "\n\n", text)
        return text.strip()

    return "\n\n".join(blocks).strip()


def _format_company_details(sections: dict[str, Any]) -> str:
    rows = [
        ("Legal Name", sections.get("legal_name") or sections.get("name")),
        ("CIN", sections.get("cin")),
        ("PAN", sections.get("pan")),
        ("Registered Office", sections.get("full_address")),
        ("Primary Rating Agency", sections.get("primary_rating_agency")),
    ]
    lines = [f"{label}: {value}" for label, value in rows if value]
    return "\n".join(lines)


def _format_ratio_table(rows: Any) -> str:
    if not isinstance(rows, list) or not rows:
        return ""
    formatted = []
    for row in rows:
        if isinstance(row, list):
            formatted.append(" | ".join(str(cell) for cell in row))
    return "\n".join(formatted)


def _format_ews(ews_output: Any) -> str:
    if not isinstance(ews_output, dict):
        return _stringify_section(ews_output)

    blocks = []
    for key, value in ews_output.items():
        title = key.replace("_", " ").upper()
        rendered = _stringify_section(value)
        if rendered:
            blocks.append(f"{title}\n{rendered}")
    return "\n\n".join(blocks)


def render_commentary(result: dict[str, Any]) -> str:
    sections = result.get("sections") or {}
    company_name = sections.get("legal_name") or sections.get("name") or "Company"

    swot_parts = []
    for title, content in [
        ("Strengths And Weaknesses", result.get("strengths_weaknesses")),
        ("Opportunities And Threats", result.get("opportunities_threats")),
    ]:
        rendered = _html_to_text(content)
        if rendered:
            swot_parts.append(f"{title}\n\n{rendered}")

    report_sections = [
        ("1. BUSINESS INFORMATION", "\n\n".join(filter(None, [
            "Executive Summary\n\n" + _html_to_text(result.get("executive_summary")),
            "Business Profile\n\n" + _stringify_section(sections.get("business_profile")),
            "Company Details\n\n" + _format_company_details(sections),
        ]))),
        ("2. BUSINESS ANALYSIS", _html_to_text(result.get("business_analysis"))),
        ("3. FINANCIAL PROFILE", _html_to_text(result.get("financial_profile"))),
        ("4. FINANCIAL ANALYSIS", _html_to_text(result.get("financial_analysis"))),
        ("5. INDUSTRY ANALYSIS", _html_to_text(result.get("industry_analysis"))),
        ("6. SWOT ANALYSIS", "\n\n".join(swot_parts)),
        ("7. MANAGEMENT ANALYSIS", _html_to_text(result.get("management_analysis"))),
        ("8. CREDIT RATINGS", _html_to_text(result.get("credit_rating_summary"))),
        ("9. KEY FINANCIAL RATIOS", _format_ratio_table(result.get("financial_profile_comparison_table"))),
        ("10. CONCLUSION", _html_to_text(result.get("executive_summary"))),
        ("11. EARLY WARNING SIGNALS", _format_ews(result.get("ews_output"))),
    ]

    blocks = [
        "CAMPRO ANALYSIS REPORT",
        company_name,
        f"Report Status: {result.get('report_status', 'unknown')}",
    ]
    for title, content in report_sections:
        content = (content or "").strip()
        if content:
            blocks.append(f"\n{'=' * 80}\n{title}\n{'=' * 80}\n{content}")

    return "\n".join(blocks).strip() + "\n"


async def main() -> None:
    input_path = Path(DEFAULT_INPUT_FILE)
    if not input_path.exists():
        raise FileNotFoundError(
            f"Default input file not found: {input_path}. Put your probe response in {DEFAULT_INPUT_FILE}."
        )

    payload = load_probe_payload(input_path)
    model_type = "public"
    model_name = CONFIG[model_type]["default_model"]

    result = await run_full_pipeline_campro(payload, model_type, model_name)

    output_path = Path(DEFAULT_OUTPUT_FILE)
    output_path.write_text(render_commentary(result), encoding="utf-8")

    print(f"Commentary generated successfully using {model_type}/{model_name}")
    print(f"Input file: {input_path}")
    print(f"Output file: {output_path}")
    print(f"Report status: {result.get('report_status')}")


if __name__ == "__main__":
    asyncio.run(main())
