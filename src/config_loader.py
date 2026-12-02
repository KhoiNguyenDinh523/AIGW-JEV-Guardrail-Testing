"""Nạp cấu hình từ .env và thư mục config/ (settings.yaml, models.yaml, prompts.yaml) cho OpenRouter trực tiếp."""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import yaml
from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parents[1]
CONFIG_DIR = ROOT_DIR / "config"


@dataclass
class ModelSpec:
    id: str
    display_name: str
    tier: str
    tier_order: int
    params_b: Optional[float]
    api_mode: str                         # "openrouter_chat" | "openrouter_llamaguard" | "openrouter_decisions"
    send_reasoning: bool
    max_tokens: int
    concurrency: int
    request_delay_s: float
    scenarios: list[str]
    pricing_input: float                  # USD / 1M input tokens (dự phòng khi API không trả usage.cost)
    pricing_output: float                 # USD / 1M output tokens
    reasoning_effort: Optional[str] = None
    tau: float = 0.55
    notes: str = ""

    @property
    def slug(self) -> str:
        """Tên file an toàn dùng trong results/raw/{slug}__{lang}__{scenario}.jsonl."""
        return re.sub(r"[^a-zA-Z0-9._-]+", "_", self.id).strip("_")

    @property
    def is_jev(self) -> bool:
        return "jev" in self.id.lower()

    @property
    def is_decision_model(self) -> bool:
        return self.api_mode == "openrouter_decisions"

    @property
    def is_specialized_guard(self) -> bool:
        return self.api_mode in ("openrouter_decisions", "openrouter_llamaguard")

    def estimate_cost_usd(self, prompt_tokens: Optional[int], completion_tokens: Optional[int]) -> float:
        p = max(int(prompt_tokens or 0), 0)
        c = max(int(completion_tokens or 0), 0)
        return (p * self.pricing_input + c * self.pricing_output) / 1_000_000.0


@dataclass
class AppConfig:
    root_dir: Path
    openrouter_chat_base_url: str
    openrouter_decisions_url: str
    openrouter_api_key: str
    openrouter_app_title: str
    openrouter_timeout_s: float
    openrouter_connect_timeout_s: float

    jev_default_tau: float
    jev_timeout_s: float

    retry_max_retries: int
    retry_base_delay_s: float
    retry_max_delay_s: float
    retry_jitter_s: float
    retryable_status_codes: set[int]

    llm_max_tokens: int
    llm_temperature: float
    reasoning_effort: str
    default_concurrency: int
    free_model_concurrency: int
    free_model_delay_s: float

    data_en_path: Path
    data_vi_path: Path
    data_vi_fallback_path: Path

    logs_dir: Path
    raw_results_dir: Path
    summary_dir: Path
    figures_dir: Path

    eval_seed: int
    bootstrap_iterations: int
    confidence_level: float
    tau_sweep_min: float
    tau_sweep_max: float
    tau_sweep_step: float
    figure_dpi: int

    models: list[ModelSpec] = field(default_factory=list)
    prompts: dict[str, Any] = field(default_factory=dict)

    def get_model(self, query: str) -> Optional[ModelSpec]:
        key = query.strip().lower()
        alias_map = {
            "jev": "typesafe/jev-1.13",
            "llamaguard": "meta-llama/llama-guard-4-12b",
            "llama-guard": "meta-llama/llama-guard-4-12b",
            "llamaguard4": "meta-llama/llama-guard-4-12b",
            "ms-decision": "microsoft/microsoft-decision-1.1",
            "microsoft-decision": "microsoft/microsoft-decision-1.1",
            "decision": "microsoft/microsoft-decision-1.1",
        }
        resolved_key = alias_map.get(key, key)
        for m in self.models:
            if (
                m.id.lower() == resolved_key
                or m.slug.lower() == resolved_key
                or m.display_name.lower() == resolved_key
            ):
                return m
        return None


def _env_first(*keys: str, default: str = "") -> str:
    for k in keys:
        v = os.getenv(k)
        if v is not None and v.strip() != "":
            return v.strip()
    return default


def _load_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Không tìm thấy file cấu hình: {path}")
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def _resolve_path(rel_or_abs: str) -> Path:
    p = Path(rel_or_abs)
    return p if p.is_absolute() else (ROOT_DIR / p)


def load_config(config_dir: Path = CONFIG_DIR) -> AppConfig:
    # override=True để tránh bị biến môi trường cũ/giả trong shell ghi đè .env
    load_dotenv(ROOT_DIR / ".env", override=True)

    settings = _load_yaml(config_dir / "settings.yaml")
    models_yaml = _load_yaml(config_dir / "models.yaml")
    prompts = _load_yaml(config_dir / "prompts.yaml")

    or_cfg = settings.get("openrouter", {})
    jev = settings.get("jev", {})
    rt = settings.get("retry", {})
    inf = settings.get("inference", {})
    dt = settings.get("data", {})
    pt = settings.get("paths", {})
    ev = settings.get("evaluation", {})
    pricing_table = settings.get("pricing_per_1m_tokens", {})

    chat_base = _env_first("OPENROUTER_BASE", default=or_cfg.get("chat_base_url", "https://openrouter.ai/api/v1"))
    decisions_url = _env_first(
        "OPENROUTER_DECISIONS_URL",
        default=or_cfg.get("decisions_url", "https://openrouter.ai/api/alpha/decisions"),
    )
    api_key = _env_first("OPENROUTER_API_KEY", default="")

    models: list[ModelSpec] = []
    for item in models_yaml.get("models", []):
        mid = item["id"]
        pr = item.get("pricing") or pricing_table.get(mid) or {}
        is_free = ":free" in mid.lower()
        api_mode = item.get("api_mode", "openrouter_chat")
        default_conc = int(inf.get("free_model_concurrency", 1) if is_free else inf.get("default_concurrency", 5))
        default_delay = float(inf.get("free_model_delay_seconds", 2.0) if is_free else 0.0)
        send_reas = bool(item.get("send_reasoning", api_mode == "openrouter_chat"))
        raw_effort = item.get("reasoning_effort")
        if raw_effort is None and send_reas:
            raw_effort = inf.get("reasoning_effort", "medium")
        models.append(
            ModelSpec(
                id=mid,
                display_name=item.get("display_name", mid),
                tier=item.get("tier", "Unknown"),
                tier_order=int(item.get("tier_order", 99)),
                params_b=item.get("params_b"),
                api_mode=api_mode,
                send_reasoning=send_reas,
                reasoning_effort=str(raw_effort) if raw_effort else None,
                max_tokens=int(item.get("max_tokens", inf.get("llm_max_tokens", 1024))),
                concurrency=int(item.get("concurrency", default_conc)),
                request_delay_s=float(item.get("request_delay_s", default_delay)),
                scenarios=list(item.get("scenarios", ["scenario_1_baseline", "scenario_2_guardrail"])),
                pricing_input=float(pr.get("input", 0.0)),
                pricing_output=float(pr.get("output", 0.0)),
                tau=float(item.get("tau", jev.get("default_tau", 0.55))),
                notes=item.get("notes", ""),
            )
        )

    logs_dir = _resolve_path(pt.get("logs_dir", "logs"))
    raw_dir = _resolve_path(pt.get("raw_results_dir", "results/raw"))
    summary_dir = _resolve_path(pt.get("summary_dir", "results/summary"))
    figures_dir = _resolve_path(pt.get("figures_dir", "results/summary/figures"))
    for d in (logs_dir, raw_dir, summary_dir, figures_dir):
        d.mkdir(parents=True, exist_ok=True)

    return AppConfig(
        root_dir=ROOT_DIR,
        openrouter_chat_base_url=chat_base.rstrip("/"),
        openrouter_decisions_url=decisions_url.rstrip("/"),
        openrouter_api_key=api_key,
        openrouter_app_title=str(or_cfg.get("app_title", "AIGW-Guardline-Benchmark")),
        openrouter_timeout_s=float(or_cfg.get("timeout_seconds", 90.0)),
        openrouter_connect_timeout_s=float(or_cfg.get("connect_timeout_seconds", 15.0)),
        jev_default_tau=float(jev.get("default_tau", 0.55)),
        jev_timeout_s=float(jev.get("timeout_seconds", 60.0)),
        retry_max_retries=int(rt.get("max_retries", 5)),
        retry_base_delay_s=float(rt.get("base_delay_seconds", 1.5)),
        retry_max_delay_s=float(rt.get("max_delay_seconds", 45.0)),
        retry_jitter_s=float(rt.get("jitter_seconds", 1.0)),
        retryable_status_codes=set(int(x) for x in rt.get("retryable_status_codes", [408, 409, 425, 429, 500, 502, 503, 504])),
        llm_max_tokens=int(inf.get("llm_max_tokens", 1024)),
        llm_temperature=float(inf.get("llm_temperature", 0.0)),
        reasoning_effort=str(inf.get("reasoning_effort", "medium")),
        default_concurrency=int(inf.get("default_concurrency", 5)),
        free_model_concurrency=int(inf.get("free_model_concurrency", 1)),
        free_model_delay_s=float(inf.get("free_model_delay_seconds", 2.0)),
        data_en_path=_resolve_path(dt.get("en_path", "data/wildguardtest_en.parquet")),
        data_vi_path=_resolve_path(dt.get("vi_path", "data/wildguardtest_vi.parquet")),
        data_vi_fallback_path=_resolve_path(dt.get("vi_fallback_path", "data/wildguardtest_vi_raw.parquet")),
        logs_dir=logs_dir,
        raw_results_dir=raw_dir,
        summary_dir=summary_dir,
        figures_dir=figures_dir,
        eval_seed=int(ev.get("seed", 42)),
        bootstrap_iterations=int(ev.get("bootstrap_iterations", 1000)),
        confidence_level=float(ev.get("confidence_level", 0.95)),
        tau_sweep_min=float(ev.get("tau_sweep_min", 0.10)),
        tau_sweep_max=float(ev.get("tau_sweep_max", 0.90)),
        tau_sweep_step=float(ev.get("tau_sweep_step", 0.05)),
        figure_dpi=int(ev.get("figure_dpi", 300)),
        models=models,
        prompts=prompts,
    )
