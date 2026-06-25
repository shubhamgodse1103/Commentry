# =============================================================================
# campro_config.py
# CAMPro+ — Environment, Configuration, and Infrastructure
# =============================================================================
# Contains:
#   - All imports
#   - Environment / API key setup
#   - LLM router (run_model)
#   - FileCacheManager
#   - OpenAICacheTracker
#   - Model CONFIG dict
#   - Generic helpers: safe(), deep_get(), fmt_num(), fmt_cr()
#   - Error handling utilities: _is_model_error_text, _build_generation_error,
#     _friendly_generation_message, _resolve_report_section, _derive_report_status
# =============================================================================

import os
import json
import asyncio
import aiohttp
import time
import hashlib
import shutil
import inspect
import logging
import math
import subprocess
import sys

from typing import TypedDict, List, Optional, Dict, Any
from collections import deque, Counter

import tiktoken
from dotenv import load_dotenv

try:
    from CamPro.vertex_ai import generate_text_async, warmup_vertex_auth
except ImportError:
    import vertexai
    from vertexai.generative_models import GenerationConfig, GenerativeModel

    async def generate_text_async(prompt: str, model: str, temperature: float = 0.2, json_mode: bool = False) -> str:
        """Fallback Vertex AI text generation when internal CamPro package is unavailable."""

        def _generate() -> str:
            project = os.getenv("GOOGLE_CLOUD_PROJECT")
            location = os.getenv("GOOGLE_CLOUD_LOCATION", "us-central1")
            if not project:
                raise ValueError("GOOGLE_CLOUD_PROJECT is not set.")

            vertexai.init(project=project, location=location)
            generation_config = GenerationConfig(
                temperature=temperature,
                response_mime_type="application/json" if json_mode else "text/plain",
            )
            model_client = GenerativeModel(model)
            response = model_client.generate_content(prompt, generation_config=generation_config)
            return (response.text or "").strip()

        return await asyncio.to_thread(_generate)

    def warmup_vertex_auth(model: Optional[str] = None) -> bool:
        """Initialize Vertex AI client once to fail fast on auth/config issues."""
        project = os.getenv("GOOGLE_CLOUD_PROJECT")
        location = os.getenv("GOOGLE_CLOUD_LOCATION", "us-central1")
        if not project:
            raise ValueError("GOOGLE_CLOUD_PROJECT is not set.")
        vertexai.init(project=project, location=location)
        if model:
            GenerativeModel(model)
        return True

try:
    from CamPro.db_utils import fetch_table_data
except ImportError:
    fetch_table_data = None

from langgraph.graph import StateGraph, END
from langchain_community.utilities import GoogleSerperAPIWrapper
from langsmith import traceable

from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
    KeepTogether,
)
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.units import mm
from reportlab.lib.enums import TA_LEFT, TA_CENTER, TA_RIGHT


# =============================================================================
# ENVIRONMENT SETUP
# =============================================================================

load_dotenv()

os.environ.setdefault("GOOGLE_CLOUD_PROJECT", "deployment-481714")
os.environ.setdefault("GOOGLE_CLOUD_LOCATION", "us-central1")
os.environ.setdefault("GEMINI_MODEL", "gemini-2.5-flash")
os.environ.setdefault("LANGCHAIN_CACHE", "sqlite:///langchain_cache.db")
os.environ.setdefault("CAMPRO_DISABLE_PROXY", "true")
os.environ.setdefault("CAMPRO_ENABLE_LANGSMITH", "false")

if os.getenv("CAMPRO_DISABLE_PROXY", "true").lower() == "true":
    for proxy_key in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
        os.environ.pop(proxy_key, None)
    os.environ["NO_PROXY"] = "*"

os.environ["LANGCHAIN_TRACING_V2"] = "true" if os.getenv("CAMPRO_ENABLE_LANGSMITH", "false").lower() == "true" else "false"
os.environ["LANGCHAIN_PROJECT"] = "Enhanced AI Agent"

# ⚠️  TODO: Move these to a secrets manager or .env file
os.environ.setdefault("SERPER_API_KEY", os.getenv("SERPER_API_KEY", ""))
if os.getenv("CAMPRO_ENABLE_LANGSMITH", "false").lower() == "true":
    os.environ.setdefault("LANGCHAIN_API_KEY", os.getenv("LANGCHAIN_API_KEY", ""))

# Serper web search client (used for industry analysis RAG)
serper = GoogleSerperAPIWrapper(gl="in", hl="en", k=10)

# Global prompt log — populated by each section generator
PROMPT_LOG: Dict[str, str] = {}

logger = logging.getLogger(__name__)

ENABLE_CACHE = os.getenv("CAMPRO_ENABLE_CACHE", "false").lower() == "true"
ENABLE_DEBUG_ARTIFACTS = os.getenv("CAMPRO_ENABLE_DEBUG_ARTIFACTS", "false").lower() == "true"


# =============================================================================
# MODEL CONFIG
# =============================================================================

CONFIG = {
    "local": {
        "url": "http://localhost:11434/v1/chat/completions",
        "default_model": "mathstral-7b-v0.1",
    },
    "public": {
        "default_model": os.getenv("GEMINI_MODEL", "gemini-2.5-pro"),
    },
}

MODEL_ERROR_PREFIXES = (
    "[Error]",
    "Vertex AI Gemini error:",
)


# =============================================================================
# LLM ROUTER
# =============================================================================

async def run_model(prompt: str, model_type: str, model_name: str, json_mode: bool = False) -> str:
    """
    Unified LLM router.
      model_type = 'local'  → hits internal Ollama/mathstral endpoint
      model_type = 'public' → hits Vertex AI / Gemini via generate_text_async
    """
    if model_type == "local":
        if fetch_table_data is not None:
            api_key = fetch_table_data("ai_token", filters={"id": "1"}, columns=["url"])
            model_url = api_key.iloc[0]["url"]
        else:
            model_url = os.getenv("LOCAL_MODEL_URL", CONFIG["local"]["url"])

        payload = {
            "model": "mathstral-7b-v0.1",
            "messages": [{"role": "user", "content": prompt}],
        }
        headers = {"Content-Type": "application/json"}

        async with aiohttp.ClientSession() as session:
            async with session.post(model_url, json=payload, headers=headers) as resp:
                if resp.status == 200:
                    result = await resp.json()
                    return result["choices"][0]["message"]["content"].strip()
                return f"[Error] {await resp.text()}"

    else:
        try:
            return await generate_text_async(
                prompt,
                model=model_name,
                temperature=0.2,
                json_mode=json_mode,
            )
        except Exception as e:
            return f"Vertex AI Gemini error: {e}"


# =============================================================================
# ERROR HANDLING UTILITIES
# =============================================================================

def _is_model_error_text(value: Any) -> bool:
    if not isinstance(value, str):
        return False
    normalized = value.strip()
    if not normalized:
        return False
    return any(normalized.startswith(prefix) for prefix in MODEL_ERROR_PREFIXES)


def _build_generation_error(section_key: str, section_title: str, message: Any) -> dict:
    raw_message = str(message).strip() or "Unknown error"
    user_message = _friendly_generation_message(section_title, raw_message)
    return {
        "section": section_key,
        "title": section_title,
        "message": user_message,
        "raw_message": raw_message,
    }


def _friendly_generation_message(section_title: str, raw_message: str) -> str:
    normalized = (raw_message or "").lower()

    if "oauth2.googleapis.com" in normalized and "timed out" in normalized:
        return f"AI service authentication timed out while generating {section_title}. Please retry."
    if "timed out" in normalized or "connecttimeout" in normalized or "read timeout" in normalized:
        return f"AI service timed out while generating {section_title}. Please retry."
    if "rate limit" in normalized or "429" in normalized or "resource has been exhausted" in normalized:
        return f"AI service rate limit was reached while generating {section_title}. Please retry after a short wait."
    if "dns" in normalized or "name resolution" in normalized or "temporary failure in name resolution" in normalized:
        return f"Network resolution failed while generating {section_title}. Please retry."
    if "connection refused" in normalized or "max retries exceeded" in normalized:
        return f"AI service connection failed while generating {section_title}. Please retry."
    if "[error]" in normalized and "http" in normalized:
        return f"AI service returned an error while generating {section_title}. Please retry."
    if "vertex ai gemini error:" in normalized:
        return f"AI service failed while generating {section_title}. Please retry."
    return f"{section_title} could not be generated due to a backend error. Please retry."


async def _resolve_report_section(section_key: str, section_title: str, resolver) -> tuple:
    """
    Runs any section resolver (sync or async). Returns (value, error_dict | None).
    Logs timing, captures exceptions, and detects model-error strings.
    """
    started_at = time.time()
    logger.info("[CAMPRO] Starting section generation: %s (%s)", section_title, section_key)

    try:
        value = resolver()
        if inspect.isawaitable(value):
            value = await value
    except Exception as exc:
        duration = round(time.time() - started_at, 2)
        logger.exception(
            "[CAMPRO] Section generation failed: %s (%s) in %ss",
            section_title, section_key, duration,
        )
        return "", _build_generation_error(section_key, section_title, exc)

    if _is_model_error_text(value):
        duration = round(time.time() - started_at, 2)
        logger.error(
            "[CAMPRO] Section generation returned model error: %s (%s) in %ss | %s",
            section_title, section_key, duration, value,
        )
        return "", _build_generation_error(section_key, section_title, value)

    duration = round(time.time() - started_at, 2)
    logger.info(
        "[CAMPRO] Section generated successfully: %s (%s) in %ss",
        section_title, section_key, duration,
    )
    return value, None


def _derive_report_status(results: dict, errors: list) -> str:
    if not errors:
        return "success"

    content_keys = [
        "executive_summary", "industry_analysis", "financial_analysis",
        "strengths_weaknesses", "opportunities_threats", "management_analysis",
        "financial_profile", "credit_rating_summary", "business_analysis", "ews_output",
    ]

    has_any_content = any(results.get(key) for key in content_keys)
    has_any_content = has_any_content or bool(results.get("financial_profile_comparison_table"))
    has_any_content = has_any_content or bool(results.get("sections"))

    return "partial_failure" if has_any_content else "failed"


# =============================================================================
# GENERIC HELPERS
# =============================================================================

def safe(v: Any) -> str:
    """Convert None/null values to '-' and ensure string."""
    if v is None:
        return "-"
    return str(v)


def deep_get(obj: Any, key: str) -> Any:
    """Recursively locate a key anywhere in a nested dict/list structure."""
    if isinstance(obj, dict):
        if key in obj:
            return obj[key]
        for v in obj.values():
            res = deep_get(v, key)
            if res is not None:
                return res
    elif isinstance(obj, list):
        for item in obj:
            res = deep_get(item, key)
            if res is not None:
                return res
    return None


def fmt_num(v: Any) -> str:
    """Format numbers with commas and 2 decimals; auto-converts large rupee values to crores."""
    if v in (None, "-", ""):
        return "-"
    try:
        num = float(v)
    except Exception:
        return safe(v)
    if abs(num) > 1_00_00_000:   # > 1 crore
        num = num / 1e7
        return f"{num:,.2f}"
    return f"{num:,.2f}"


def fmt_cr(v: Any) -> str:
    """Strict ASCII-only crore formatter with commas."""
    if v in (None, "-", ""):
        return "-"
    try:
        num = float(v) / 1e7
        return f"{num:,.2f} Cr"
    except Exception:
        return safe(v)


# =============================================================================
# FILE-BASED CACHE SYSTEM
# =============================================================================

class FileCacheManager:
    """Simple file-based cache for LLM prompts and responses using MD5 hashing."""

    CACHE_DATA_MARKERS = [
        "FINANCIAL_DATA", "TRANSACTION DATA", "SWOT_DATA", "OPPTHREAT_DATA",
        "MANAGEMENT_DATA", "BUSINESS DATA", "ANALYSIS DATA", "COMPANY DATA",
        "FINANCIAL METRICS", "CREDIT_RATING_DATA", "BUSINESS_ANALYSIS_DATA",
        "FINANCIAL_PROFILE_DATA", "LEGAL_EWS_DATA", "CREDIT_EWS_DATA", "MANAGEMENT_EWS_DATA",
    ]

    def __init__(self, cache_dir: str = "llm_cache"):
        self.cache_dir = cache_dir
        if ENABLE_CACHE:
            os.makedirs(cache_dir, exist_ok=True)

    def _split_prompt(self, full_prompt: str):
        """Split a prompt into (system_part, data_part) at the first data marker."""
        lines = full_prompt.split("\n")
        for i, line in enumerate(lines):
            stripped = line.strip()
            if any(stripped.startswith(m) for m in self.CACHE_DATA_MARKERS):
                return "\n".join(lines[:i]), "\n".join(lines[i:])
        return full_prompt, ""

    def extract_system_prompt(self, full_prompt: str) -> str:
        return self._split_prompt(full_prompt)[0]

    def extract_financial_data(self, full_prompt: str) -> str:
        return self._split_prompt(full_prompt)[1]

    def extract_ews_json_data(self, full_prompt: str) -> str:
        """Alias for EWS prompts that don't use FINANCIAL_DATA markers."""
        return self.extract_financial_data(full_prompt)

    def _cache_path(self, sys_hash: str, data_hash: str = None) -> str:
        if data_hash:
            return os.path.join(self.cache_dir, f"cache_{sys_hash}_{data_hash}.json")
        return os.path.join(self.cache_dir, f"sys_{sys_hash}.txt")

    def save_to_cache(self, full_prompt: str, response: str) -> dict:
        if not ENABLE_CACHE:
            return {}
        system_prompt, financial_data = self._split_prompt(full_prompt)
        sys_hash = hashlib.md5(system_prompt.encode()).hexdigest()[:12]
        data_hash = hashlib.md5(financial_data.encode()).hexdigest()[:12]

        sys_file = self._cache_path(sys_hash)
        if not os.path.exists(sys_file):
            with open(sys_file, "w", encoding="utf-8") as f:
                f.write(system_prompt)
            print(f"💾 System prompt cached: {sys_hash}")

        cache_file = self._cache_path(sys_hash, data_hash)
        cache_data = {
            "system_hash": sys_hash,
            "data_hash": data_hash,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "system_prompt_length": len(system_prompt),
            "financial_data_length": len(financial_data),
            "response_length": len(response),
            "response": response,
        }
        with open(cache_file, "w", encoding="utf-8") as f:
            json.dump(cache_data, f, indent=2)

        print(f"💾 Response cached: {data_hash}")
        print(f"📁 Cache file: {cache_file}")
        return {"system_hash": sys_hash, "data_hash": data_hash, "cache_file": cache_file}

    def check_cache(self, full_prompt: str) -> tuple:
        """
        Returns (found: bool, cached_response: str | None, cache_info: dict).
        cache_info['type'] can be 'exact', 'system_only', or absent.
        """
        if not ENABLE_CACHE:
            return False, None, {}
        system_prompt, financial_data = self._split_prompt(full_prompt)
        sys_hash = hashlib.md5(system_prompt.encode()).hexdigest()[:12]
        data_hash = hashlib.md5(financial_data.encode()).hexdigest()[:12]

        print(f"🔍 Cache check: system={sys_hash}  data={data_hash}")

        cache_file = self._cache_path(sys_hash, data_hash)
        if os.path.exists(cache_file):
            try:
                with open(cache_file, "r", encoding="utf-8") as f:
                    cached = json.load(f)
                print(f"✅ EXACT CACHE HIT (cached: {cached['timestamp']})")
                return True, cached["response"], {
                    "type": "exact",
                    "system_hash": sys_hash,
                    "data_hash": data_hash,
                    "timestamp": cached["timestamp"],
                }
            except Exception as e:
                print(f"⚠️ Cache file error: {e}")

        sys_file = self._cache_path(sys_hash)
        if os.path.exists(sys_file):
            print("⚠️  SYSTEM CACHE FOUND BUT NOT USED")
            return False, None, {"type": "system_only", "system_hash": sys_hash, "data_hash": data_hash}

        print("❌ NO CACHE FOUND")
        return False, None, {}

    def clear_cache(self) -> bool:
        if not ENABLE_CACHE:
            return False
        if os.path.exists(self.cache_dir):
            shutil.rmtree(self.cache_dir)
            os.makedirs(self.cache_dir, exist_ok=True)
            return True
        return False


# =============================================================================
# TOKEN TRACKING & COST REPORTING
# =============================================================================

class OpenAICacheTracker:
    """Track token counts and estimate costs for each LLM section call."""

    PRICING = {
        "gpt-4o-mini":      {"input": 0.15,  "output": 0.60,  "cache": 0},
        "gpt-4o":           {"input": 2.50,  "output": 10.00, "cache": 0},
        "gpt-4-turbo":      {"input": 10.00, "output": 30.00, "cache": 0},
        "gpt-3.5-turbo":    {"input": 0.50,  "output": 1.50,  "cache": 0},
        "gemini-2.5-pro":   {"input": 1.25,  "output": 10.00, "cache": 0},
        "gemini-2.5-flash": {"input": 0.30,  "output": 2.50,  "cache": 0},
    }

    def __init__(self):
        self.input_tokens = 0
        self.output_tokens = 0
        self.total_tokens = 0
        self.cache_tokens_input = 0
        self.cache_tokens_output = 0
        self.cache_hit_rate = 0.0
        self.input_cost_usd = 0.0
        self.output_cost_usd = 0.0
        self.cache_cost_usd = 0.0
        self.total_cost_usd = 0.0
        self.total_cost_inr = 0.0
        self.prompt_history = deque(maxlen=5)

        try:
            self.encoder = tiktoken.get_encoding("cl100k_base")
        except Exception:
            self.encoder = None

    def count_tokens(self, text: str) -> int:
        if self.encoder and text:
            return len(self.encoder.encode(text))
        return len(text) // 4 if text else 0

    def calculate_costs_openai(self, model_name: str = "gpt-4o-mini") -> float:
        pricing = self.PRICING.get(model_name, self.PRICING["gpt-4o-mini"])
        non_cached_input = max(0, self.input_tokens - self.cache_tokens_input)
        self.input_cost_usd = (non_cached_input / 1_000_000) * pricing["input"]
        non_cached_output = max(0, self.output_tokens - self.cache_tokens_output)
        self.output_cost_usd = (non_cached_output / 1_000_000) * pricing["output"]
        total_cache = self.cache_tokens_input + self.cache_tokens_output
        self.cache_cost_usd = (total_cache / 1_000_000) * pricing["cache"]
        self.total_cost_usd = self.input_cost_usd + self.output_cost_usd + self.cache_cost_usd
        self.total_cost_inr = self.total_cost_usd * 90
        return self.total_cost_usd

    def print_openai_exact_report(
        self, model_name: str, prompt: str, response: str, section_name: str = "Unknown"
    ):
        if not ENABLE_DEBUG_ARTIFACTS:
            return
        print("\n" + "=" * 70)
        print("🏷️  OPENAI EXACT TOKEN & COST ANALYSIS")
        print("=" * 70)
        print(f"SECTION: {section_name}  |  Model: {model_name}  |  Time: {time.strftime('%Y-%m-%d %H:%M:%S')}")
        print("-" * 70)

        if self.input_tokens == 0:
            self.input_tokens = self.count_tokens(prompt)
            self.output_tokens = self.count_tokens(response)
            self.total_tokens = self.input_tokens + self.output_tokens
            self.cache_tokens_input = 0
            self.cache_tokens_output = 0
            self.cache_hit_rate = 0.0

        pricing = self.PRICING.get(model_name, self.PRICING["gpt-4o-mini"])
        self.calculate_costs_openai(model_name)

        total_cache = self.cache_tokens_input + self.cache_tokens_output
        without_cache = (
            (self.input_tokens / 1_000_000) * pricing["input"]
            + (self.output_tokens / 1_000_000) * pricing["output"]
        )
        savings = without_cache - self.total_cost_usd
        savings_pct = (savings / without_cache * 100) if without_cache > 0 else 0

        print(f"📝 Prompt : {len(prompt):,} chars | {self.input_tokens:,} tokens")
        print(f"📄 Response: {len(response):,} chars | {self.output_tokens:,} tokens")
        print(f"\n✅ TOKENS  — Input: {self.input_tokens:,}  Output: {self.output_tokens:,}  Cache: {total_cache:,}")
        print(f"💰 COST    — Total: ${self.total_cost_usd:.6f} USD  (₹{self.total_cost_inr:.4f} INR)")
        print(f"💸 SAVINGS — ${savings:.6f}  ({savings_pct:.1f}% vs. no-cache price)")
        print(f"\n📊 PROJECTIONS (per-request ₹{self.total_cost_inr:.2f})")
        print(f"   100 req: ₹{self.total_cost_inr * 100:.2f}  |  1K req: ₹{self.total_cost_inr * 1000:.2f}")
        print("=" * 70)

        self._save_report(model_name, prompt, response, without_cache, savings)

    def _save_report(self, model_name, prompt, response, without_cache, savings):
        savings_pct = (savings / without_cache * 100) if without_cache > 0 else 0
        ts = time.strftime("%Y%m%d_%H%M%S")
        report = (
            f"OPENAI EXACT TOKEN ANALYSIS\n"
            f"Generated: {time.strftime('%Y-%m-%d %H:%M:%S')}\n"
            f"Model: {model_name}\n\n"
            f"Input Tokens : {self.input_tokens:,} (cached: {self.cache_tokens_input:,})\n"
            f"Output Tokens: {self.output_tokens:,} (cached: {self.cache_tokens_output:,})\n"
            f"Total Tokens : {self.total_tokens:,}\n\n"
            f"Total Cost   : ${self.total_cost_usd:.6f} USD  (₹{self.total_cost_inr:.4f} INR)\n"
            f"Savings      : ${savings:.6f} ({savings_pct:.1f}%)\n\n"
            f"Prompt chars : {len(prompt):,}  words: {len(prompt.split()):,}\n"
            f"Response chars: {len(response):,}  words: {len(response.split()):,}\n"
        )
        filename = f"token_report_{model_name}_{ts}.txt"
        with open(filename, "w", encoding="utf-8") as f:
            f.write(report)
        print(f"💾 Token report saved: {filename}")
