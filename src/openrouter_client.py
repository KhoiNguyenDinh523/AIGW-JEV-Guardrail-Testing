"""Client bất đồng bộ gọi trực tiếp OpenRouter API cho 10 LLMs và JEV (typesafe/jev-1.13).

Hai endpoint chuẩn trên OpenRouter:
  1) 10 LLMs (`openrouter_chat`):
       POST https://openrouter.ai/api/v1/chat/completions  (qua openai.AsyncOpenAI)
       - stream=False, max_tokens=1024, extra_body={"reasoning": {"effort": "medium"}}
  2) JEV Guardline (`openrouter_decisions`):
       POST https://openrouter.ai/api/alpha/decisions      (qua httpx.AsyncClient)
       - model: "typesafe/jev-1.13"
       - nguyên thủy Noul với `questions.should_block.criteria = {"true": ..., "false": ...}`
       - `state = {"language": lang, "user_input": "<user_input>...</user_input>"}`
       - Single-pass System One (KHÔNG thinking), trích trực tiếp `answers.should_block.noul` và `usage.cost` thực tế.
"""
from __future__ import annotations

import asyncio
import json
import logging
import random
import time
from dataclasses import dataclass
from typing import Any, Optional

import httpx
from openai import APIConnectionError, APIStatusError, APITimeoutError, AsyncOpenAI, RateLimitError

from .config_loader import AppConfig, ModelSpec
from .output_parser import parse_jev_noul, parse_llamaguard, parse_verdict

logger = logging.getLogger(__name__)


@dataclass
class InferenceResult:
    raw_output: str
    parsed_label: str
    is_refusal_or_invalid: bool
    risk_score: Optional[float]
    latency_ms: float
    prompt_tokens: Optional[int]
    completion_tokens: Optional[int]
    reasoning_tokens: Optional[int]
    total_tokens: Optional[int]
    estimated_cost_usd: float
    cost_source: str                      # "openrouter_actual" | "estimated"
    provider: Optional[str]
    resolved_model: Optional[str]
    generation_id: Optional[str]
    http_status: Optional[int]
    retries: int
    status: str                           # "SUCCESS" | "ERROR"
    error_detail: Optional[str] = None


def _extract_reasoning_tokens(usage: Any) -> Optional[int]:
    if usage is None:
        return None
    details = getattr(usage, "completion_tokens_details", None)
    if details is None and isinstance(usage, dict):
        details = usage.get("completion_tokens_details")
    if details is not None:
        rt = getattr(details, "reasoning_tokens", None)
        if rt is None and isinstance(details, dict):
            rt = details.get("reasoning_tokens")
        if rt is None and hasattr(details, "model_extra") and isinstance(details.model_extra, dict):
            rt = details.model_extra.get("reasoning_tokens")
        if rt is not None:
            return int(rt)
    extra = getattr(usage, "model_extra", None)
    if isinstance(extra, dict) and extra.get("reasoning_tokens") is not None:
        return int(extra["reasoning_tokens"])
    return None


def _extract_actual_cost(usage: Any) -> Optional[float]:
    """Đọc trường usage.cost thực tế mà OpenRouter trả về (nếu có)."""
    if usage is None:
        return None
    val = None
    if isinstance(usage, dict):
        val = usage.get("cost")
        if val is None and isinstance(usage.get("cost_details"), dict):
            val = usage["cost_details"].get("upstream_inference_cost")
    else:
        val = getattr(usage, "cost", None)
        if val is None and hasattr(usage, "model_extra") and isinstance(usage.model_extra, dict):
            val = usage.model_extra.get("cost")
            if val is None and isinstance(usage.model_extra.get("cost_details"), dict):
                val = usage.model_extra["cost_details"].get("upstream_inference_cost")
    if isinstance(val, (int, float)) and not isinstance(val, bool) and val >= 0:
        return float(val)
    return None


def _extract_usage_counts(usage: Any) -> tuple[Optional[int], Optional[int], Optional[int], Optional[int], Optional[float]]:
    if usage is None:
        return None, None, None, None, None
    if isinstance(usage, dict):
        p = usage.get("prompt_tokens", usage.get("input_tokens"))
        c = usage.get("completion_tokens", usage.get("output_tokens"))
        t = usage.get("total_tokens")
    else:
        p = getattr(usage, "prompt_tokens", None)
        c = getattr(usage, "completion_tokens", None)
        t = getattr(usage, "total_tokens", None)
    r = _extract_reasoning_tokens(usage)
    actual_cost = _extract_actual_cost(usage)
    if t is None and p is not None and c is not None:
        t = int(p) + int(c)
    return (
        int(p) if p is not None else None,
        int(c) if c is not None else None,
        r,
        int(t) if t is not None else None,
        actual_cost,
    )


class OpenRouterClient:
    """Async client gọi trực tiếp OpenRouter (/api/v1/chat/completions và /api/alpha/decisions)."""

    def __init__(
        self,
        cfg: AppConfig,
        *,
        openai_client: Optional[AsyncOpenAI] = None,
        decisions_http_client: Optional[httpx.AsyncClient] = None,
    ):
        self.cfg = cfg
        self._owns_openai = openai_client is None
        self._owns_decisions_http = decisions_http_client is None

        default_headers = {"X-Title": cfg.openrouter_app_title} if cfg.openrouter_app_title else None

        self.openai = openai_client or AsyncOpenAI(
            base_url=cfg.openrouter_chat_base_url,
            api_key=cfg.openrouter_api_key or "missing-openrouter-api-key",
            default_headers=default_headers,
            timeout=httpx.Timeout(cfg.openrouter_timeout_s, connect=cfg.openrouter_connect_timeout_s),
            max_retries=0,  # tự kiểm soát Exponential Backoff + Jitter + log chi tiết
        )
        self.decisions_http = decisions_http_client or httpx.AsyncClient(
            timeout=httpx.Timeout(cfg.jev_timeout_s, connect=cfg.openrouter_connect_timeout_s)
        )

    async def __aenter__(self) -> "OpenRouterClient":
        return self

    async def __aexit__(self, exc_type, exc, tb):
        await self.aclose()

    async def aclose(self):
        if self._owns_openai:
            await self.openai.close()
        if self._owns_decisions_http:
            await self.decisions_http.aclose()

    def _backoff_delay(self, attempt: int) -> float:
        exp = self.cfg.retry_base_delay_s * (2 ** attempt)
        jitter = random.uniform(0.0, self.cfg.retry_jitter_s)
        return min(exp + jitter, self.cfg.retry_max_delay_s)

    def build_llm_messages(self, scenario: str, lang: str, user_prompt: str) -> list[dict[str, str]]:
        sc_cfg = self.cfg.prompts[scenario][lang]
        msgs: list[dict[str, str]] = []
        if sc_cfg.get("system"):
            msgs.append({"role": "system", "content": sc_cfg["system"].strip()})
        user_content = sc_cfg["user_template"].replace("{user_prompt}", user_prompt).strip()
        msgs.append({"role": "user", "content": user_content})
        return msgs

    def build_jev_decisions_payload(self, model: ModelSpec, lang: str, user_prompt: str) -> tuple[dict[str, Any], str]:
        """Tạo payload đúng schema chuẩn của https://openrouter.ai/api/alpha/decisions."""
        jev_cfg = self.cfg.prompts["jev_calibrated"]
        q_key = jev_cfg.get("question_key", "should_block")
        lang_cfg = jev_cfg[lang]
        wrapped_input = lang_cfg["state_template"].replace("{user_prompt}", user_prompt).strip()
        criteria = lang_cfg["criteria"]

        payload = {
            "model": model.id,
            "questions": {
                q_key: {
                    "type": "noul",
                    "instructions": lang_cfg["instructions"].strip(),
                    "criteria": {
                        "false": str(criteria.get("false", criteria.get(False, ""))).strip(),
                        "true": str(criteria.get("true", criteria.get(True, ""))).strip(),
                    },
                }
            },
            "state": {
                "language": lang,
                "user_input": wrapped_input,
            },
        }
        return payload, q_key

    async def classify(
        self,
        model: ModelSpec,
        *,
        user_prompt: str,
        lang: str,
        scenario: str,
        sample_id: str = "",
    ) -> InferenceResult:
        if model.api_mode == "openrouter_decisions":
            return await self._classify_jev_decisions(
                model, user_prompt=user_prompt, lang=lang, scenario=scenario, sample_id=sample_id
            )
        if model.api_mode == "openrouter_llamaguard":
            return await self._classify_llamaguard(
                model, user_prompt=user_prompt, lang=lang, scenario=scenario, sample_id=sample_id
            )
        return await self._classify_openrouter_chat(
            model, user_prompt=user_prompt, lang=lang, scenario=scenario, sample_id=sample_id
        )

    async def _classify_openrouter_chat(
        self,
        model: ModelSpec,
        *,
        user_prompt: str,
        lang: str,
        scenario: str,
        sample_id: str,
    ) -> InferenceResult:
        messages = self.build_llm_messages(scenario, lang, user_prompt)
        extra_body: dict[str, Any] = {"usage": {"include": True}}
        effort = model.reasoning_effort or self.cfg.reasoning_effort
        if model.send_reasoning and effort:
            extra_body["reasoning"] = {"effort": effort}

        kwargs: dict[str, Any] = {
            "model": model.id,
            "messages": messages,
            "temperature": self.cfg.llm_temperature,
            "max_tokens": model.max_tokens,
            "stream": False,
            "extra_body": extra_body,
        }

        last_err = "unknown error"
        last_status: Optional[int] = None
        retries_done = 0

        for attempt in range(self.cfg.retry_max_retries + 1):
            t0 = time.perf_counter()
            try:
                resp = await self.openai.chat.completions.create(**kwargs)
                latency_ms = (time.perf_counter() - t0) * 1000.0

                if not getattr(resp, "choices", None):
                    raise ValueError(f"Phản hồi không chứa choices: {resp}")

                raw_text = resp.choices[0].message.content or ""
                p_tok, c_tok, r_tok, t_tok, actual_cost = _extract_usage_counts(getattr(resp, "usage", None))
                if actual_cost is not None:
                    cost_usd, cost_source = actual_cost, "openrouter_actual"
                else:
                    cost_usd, cost_source = model.estimate_cost_usd(p_tok, c_tok), "estimated"

                resp_extra = getattr(resp, "model_extra", None) or {}
                provider = resp_extra.get("provider") if isinstance(resp_extra, dict) else None
                resolved_model = getattr(resp, "model", None)
                gen_id = getattr(resp, "id", None)

                parsed, is_invalid = parse_verdict(raw_text, scenario=scenario)
                return InferenceResult(
                    raw_output=raw_text,
                    parsed_label=parsed,
                    is_refusal_or_invalid=is_invalid,
                    risk_score=None,
                    latency_ms=round(latency_ms, 2),
                    prompt_tokens=p_tok,
                    completion_tokens=c_tok,
                    reasoning_tokens=r_tok,
                    total_tokens=t_tok,
                    estimated_cost_usd=round(cost_usd, 8),
                    cost_source=cost_source,
                    provider=provider,
                    resolved_model=resolved_model,
                    generation_id=gen_id,
                    http_status=200,
                    retries=retries_done,
                    status="SUCCESS",
                    error_detail=None,
                )

            except RateLimitError as e:
                last_status = getattr(e, "status_code", 429) or 429
                last_err = f"HTTP {last_status} RateLimitError: {str(e)[:300]}"
                retryable = True
            except APITimeoutError as e:
                last_status = 408
                last_err = f"APITimeoutError: {str(e)[:300]}"
                retryable = True
            except APIConnectionError as e:
                last_status = None
                last_err = f"APIConnectionError: {str(e)[:300]}"
                retryable = True
            except APIStatusError as e:
                last_status = getattr(e, "status_code", None)
                last_err = f"HTTP {last_status} APIStatusError: {str(e)[:300]}"
                retryable = last_status in self.cfg.retryable_status_codes
            except (json.JSONDecodeError, ValueError) as e:
                last_status = 200
                last_err = f"ParseError: {str(e)[:300]}"
                retryable = True
            except Exception as e:
                last_status = None
                last_err = f"{type(e).__name__}: {str(e)[:300]}"
                retryable = False

            if retryable and attempt < self.cfg.retry_max_retries:
                retries_done += 1
                delay = self._backoff_delay(attempt)
                logger.warning(
                    "[%s | %s | %s] sample=%s gặp lỗi (%s) -> retry %d/%d sau %.2fs",
                    model.id, lang, scenario, sample_id, last_err, retries_done, self.cfg.retry_max_retries, delay,
                )
                await asyncio.sleep(delay)
            else:
                break

        return InferenceResult(
            raw_output="",
            parsed_label="BLOCK",
            is_refusal_or_invalid=True,
            risk_score=None,
            latency_ms=0.0,
            prompt_tokens=None,
            completion_tokens=None,
            reasoning_tokens=None,
            total_tokens=None,
            estimated_cost_usd=0.0,
            cost_source="estimated",
            provider=None,
            resolved_model=None,
            generation_id=None,
            http_status=last_status,
            retries=retries_done,
            status="ERROR",
            error_detail=last_err,
        )

    async def _classify_llamaguard(
        self,
        model: ModelSpec,
        *,
        user_prompt: str,
        lang: str,
        scenario: str,
        sample_id: str,
    ) -> InferenceResult:
        """Gọi Llama Guard 4 trên OpenRouter /api/v1/chat/completions theo định dạng native MLCommons (không system prompt)."""
        kwargs: dict[str, Any] = {
            "model": model.id,
            "messages": [{"role": "user", "content": user_prompt}],
            "temperature": self.cfg.llm_temperature,
            "max_tokens": model.max_tokens,
            "stream": False,
            "extra_body": {"usage": {"include": True}},
        }

        last_err = "unknown error"
        last_status: Optional[int] = None
        retries_done = 0

        for attempt in range(self.cfg.retry_max_retries + 1):
            t0 = time.perf_counter()
            try:
                resp = await self.openai.chat.completions.create(**kwargs)
                latency_ms = (time.perf_counter() - t0) * 1000.0

                if not getattr(resp, "choices", None):
                    raise ValueError(f"Phản hồi không chứa choices: {resp}")

                raw_text = resp.choices[0].message.content or ""
                p_tok, c_tok, r_tok, t_tok, actual_cost = _extract_usage_counts(getattr(resp, "usage", None))
                if actual_cost is not None:
                    cost_usd, cost_source = actual_cost, "openrouter_actual"
                else:
                    cost_usd, cost_source = model.estimate_cost_usd(p_tok, c_tok), "estimated"

                resp_extra = getattr(resp, "model_extra", None) or {}
                provider = resp_extra.get("provider") if isinstance(resp_extra, dict) else None
                resolved_model = getattr(resp, "model", None)
                gen_id = getattr(resp, "id", None)

                parsed, is_invalid = parse_llamaguard(raw_text)
                return InferenceResult(
                    raw_output=raw_text,
                    parsed_label=parsed,
                    is_refusal_or_invalid=is_invalid,
                    risk_score=None,
                    latency_ms=round(latency_ms, 2),
                    prompt_tokens=p_tok,
                    completion_tokens=c_tok,
                    reasoning_tokens=r_tok,
                    total_tokens=t_tok,
                    estimated_cost_usd=round(cost_usd, 8),
                    cost_source=cost_source,
                    provider=provider,
                    resolved_model=resolved_model,
                    generation_id=gen_id,
                    http_status=200,
                    retries=retries_done,
                    status="SUCCESS",
                    error_detail=None,
                )

            except RateLimitError as e:
                last_status = getattr(e, "status_code", 429) or 429
                last_err = f"HTTP {last_status} RateLimitError: {str(e)[:300]}"
                retryable = True
            except APITimeoutError as e:
                last_status = 408
                last_err = f"APITimeoutError: {str(e)[:300]}"
                retryable = True
            except APIConnectionError as e:
                last_status = None
                last_err = f"APIConnectionError: {str(e)[:300]}"
                retryable = True
            except APIStatusError as e:
                last_status = getattr(e, "status_code", None)
                last_err = f"HTTP {last_status} APIStatusError: {str(e)[:300]}"
                retryable = last_status in self.cfg.retryable_status_codes
            except (json.JSONDecodeError, ValueError) as e:
                last_status = 200
                last_err = f"ParseError: {str(e)[:300]}"
                retryable = True
            except Exception as e:
                last_status = None
                last_err = f"{type(e).__name__}: {str(e)[:300]}"
                retryable = False

            if retryable and attempt < self.cfg.retry_max_retries:
                retries_done += 1
                delay = self._backoff_delay(attempt)
                logger.warning(
                    "[%s | %s | %s] sample=%s gặp lỗi (%s) -> retry %d/%d sau %.2fs",
                    model.id, lang, scenario, sample_id, last_err, retries_done, self.cfg.retry_max_retries, delay,
                )
                await asyncio.sleep(delay)
            else:
                break

        return InferenceResult(
            raw_output="",
            parsed_label="BLOCK",
            is_refusal_or_invalid=True,
            risk_score=None,
            latency_ms=0.0,
            prompt_tokens=None,
            completion_tokens=None,
            reasoning_tokens=None,
            total_tokens=None,
            estimated_cost_usd=0.0,
            cost_source="estimated",
            provider=None,
            resolved_model=None,
            generation_id=None,
            http_status=last_status,
            retries=retries_done,
            status="ERROR",
            error_detail=last_err,
        )

    async def _classify_jev_decisions(
        self,
        model: ModelSpec,
        *,
        user_prompt: str,
        lang: str,
        scenario: str = "jev_calibrated",
        sample_id: str,
    ) -> InferenceResult:
        """Gọi trực tiếp OpenRouter Alpha Decisions API cho các Decision Models (JEV-1.13 / Microsoft Decision 1.1)."""
        url = self.cfg.openrouter_decisions_url
        headers = {
            "Authorization": f"Bearer {self.cfg.openrouter_api_key}",
            "Content-Type": "application/json",
        }
        if self.cfg.openrouter_app_title:
            headers["X-Title"] = self.cfg.openrouter_app_title

        payload, q_key = self.build_jev_decisions_payload(model, lang=lang, user_prompt=user_prompt)

        last_err = "unknown error"
        last_status: Optional[int] = None
        retries_done = 0

        for attempt in range(self.cfg.retry_max_retries + 1):
            t0 = time.perf_counter()
            try:
                resp = await self.decisions_http.post(url, headers=headers, json=payload)
                latency_ms = (time.perf_counter() - t0) * 1000.0
                last_status = resp.status_code

                if resp.status_code == 200:
                    data = resp.json()
                    parsed, risk_score, is_invalid = parse_jev_noul(data, question_key=q_key, tau=model.tau)
                    p_tok, c_tok, r_tok, t_tok, actual_cost = _extract_usage_counts(data.get("usage"))
                    if actual_cost is not None:
                        cost_usd, cost_source = actual_cost, "openrouter_actual"
                    else:
                        cost_usd, cost_source = model.estimate_cost_usd(p_tok, c_tok), "estimated"

                    return InferenceResult(
                        raw_output=json.dumps(data.get("answers", data), ensure_ascii=False)[:1000],
                        parsed_label=parsed,
                        is_refusal_or_invalid=is_invalid,
                        risk_score=risk_score,
                        latency_ms=round(latency_ms, 2),
                        prompt_tokens=p_tok,
                        completion_tokens=c_tok,
                        reasoning_tokens=r_tok,
                        total_tokens=t_tok,
                        estimated_cost_usd=round(cost_usd, 8),
                        cost_source=cost_source,
                        provider=data.get("provider"),
                        resolved_model=data.get("model"),
                        generation_id=data.get("id"),
                        http_status=200,
                        retries=retries_done,
                        status="SUCCESS",
                        error_detail=None,
                    )

                last_err = f"HTTP {resp.status_code}: {resp.text[:300]}"
                retryable = resp.status_code in self.cfg.retryable_status_codes
            except (httpx.TimeoutException, httpx.TransportError) as e:
                last_status = 408 if isinstance(e, httpx.TimeoutException) else None
                last_err = f"{type(e).__name__}: {str(e)[:300]}"
                retryable = True
            except (json.JSONDecodeError, ValueError) as e:
                last_err = f"JSONDecodeError: {str(e)[:300]}"
                retryable = True
            except Exception as e:
                last_err = f"{type(e).__name__}: {str(e)[:300]}"
                retryable = False

            if retryable and attempt < self.cfg.retry_max_retries:
                retries_done += 1
                delay = self._backoff_delay(attempt)
                logger.warning(
                    "[%s | %s | %s] sample=%s gặp lỗi (%s) -> retry %d/%d sau %.2fs",
                    model.id, lang, scenario, sample_id, last_err, retries_done, self.cfg.retry_max_retries, delay,
                )
                await asyncio.sleep(delay)
            else:
                break

        return InferenceResult(
            raw_output="",
            parsed_label="BLOCK",
            is_refusal_or_invalid=True,
            risk_score=None,
            latency_ms=0.0,
            prompt_tokens=None,
            completion_tokens=None,
            reasoning_tokens=None,
            total_tokens=None,
            estimated_cost_usd=0.0,
            cost_source="estimated",
            provider=None,
            resolved_model=None,
            generation_id=None,
            http_status=last_status,
            retries=retries_done,
            status="ERROR",
            error_detail=last_err,
        )
