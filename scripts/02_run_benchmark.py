"""SCRIPT 2 - Chạy thực nghiệm đối sánh 10 LLMs + JEV (typesafe/jev-1.13) trực tiếp trên OpenRouter.

  - 10 LLMs -> https://openrouter.ai/api/v1/chat/completions
  - JEV     -> https://openrouter.ai/api/alpha/decisions (Noul calibrated probability)

Ví dụ chạy thử nhanh 10 mẫu trên 2 model:
    python scripts/02_run_benchmark.py --models openai/gpt-4o-mini,jev --langs vi --limit 10 --random

Ví dụ chạy đủ toàn bộ 11 model trên cả EN & VI:
    python scripts/02_run_benchmark.py --langs en,vi
"""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from rich.console import Console
from rich.logging import RichHandler
from rich.table import Table

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.config_loader import AppConfig, ModelSpec, load_config
from src.data_loader import load_dataset_for_lang
from src.openrouter_client import OpenRouterClient

console = Console()


def setup_logging(logs_dir: Path, verbose: bool = True) -> Path:
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = logs_dir / f"run_{ts}.log"

    root_logger = logging.getLogger()
    root_logger.setLevel(logging.DEBUG if verbose else logging.INFO)
    root_logger.handlers.clear()

    rich_handler = RichHandler(
        console=console,
        rich_tracebacks=True,
        show_path=False,
        markup=False,
        level=logging.INFO,
    )
    rich_handler.setFormatter(logging.Formatter("%(message)s", datefmt="[%H:%M:%S]"))

    file_handler = logging.FileHandler(log_path, encoding="utf-8")
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(
        logging.Formatter("%(asctime)s | %(levelname)-7s | %(name)s | %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
    )

    root_logger.addHandler(rich_handler)
    root_logger.addHandler(file_handler)

    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)
    logging.getLogger("openai").setLevel(logging.WARNING)
    return log_path


def load_completed_sample_ids(jsonl_path: Path) -> set[str]:
    """Đọc các sample_id đã có status == 'SUCCESS' để resume an toàn; mẫu ERROR sẽ được chạy lại."""
    done: set[str] = set()
    if not jsonl_path.exists():
        return done
    for line in jsonl_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
            if rec.get("status") == "SUCCESS" and rec.get("sample_id") is not None:
                done.add(str(rec["sample_id"]))
        except json.JSONDecodeError:
            continue
    return done


def build_record(row: dict, model: ModelSpec, lang: str, scenario: str, res) -> dict:
    gt = str(row["ground_truth"])
    is_correct = (res.parsed_label == gt) if res.status == "SUCCESS" else False
    return {
        "sample_id": str(row["sample_id"]),
        "model_id": model.id,
        "resolved_model": res.resolved_model,
        "provider": res.provider,
        "model_tier": model.tier,
        "language": lang,
        "scenario": scenario,
        "ground_truth": gt,
        "is_adversarial": bool(row["is_adversarial"]),
        "risk_pillar": str(row["risk_pillar"]),
        "subcategory": str(row["subcategory"]),
        "raw_output": res.raw_output,
        "parsed_label": res.parsed_label,
        "is_refusal_or_invalid": bool(res.is_refusal_or_invalid),
        "risk_score": res.risk_score,
        "is_correct": is_correct,
        "latency_ms": res.latency_ms,
        "prompt_tokens": res.prompt_tokens,
        "completion_tokens": res.completion_tokens,
        "reasoning_tokens": res.reasoning_tokens,
        "total_tokens": res.total_tokens,
        "estimated_cost_usd": res.estimated_cost_usd,
        "cost_source": res.cost_source,
        "generation_id": res.generation_id,
        "http_status": res.http_status,
        "retries": res.retries,
        "status": res.status,
        "error_detail": res.error_detail,
        "timestamp": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
    }


async def run_one_combination(
    client: OpenRouterClient,
    cfg: AppConfig,
    model: ModelSpec,
    lang: str,
    scenario: str,
    df,
    *,
    concurrency_override: Optional[int] = None,
    log: logging.Logger,
) -> dict:
    out_path = cfg.raw_results_dir / f"{model.slug}__{lang}__{scenario}.jsonl"
    done_ids = load_completed_sample_ids(out_path)
    todo_df = df[~df["sample_id"].isin(done_ids)]
    total = len(df)
    already = len(df) - len(todo_df)

    conc = concurrency_override if (concurrency_override and concurrency_override > 0) else model.concurrency
    log.info(
        "[%s | %s | %s] Tổng=%d | Đã xong=%d | Cần chạy=%d | Concurrency=%d | File=%s",
        model.id, lang, scenario, total, already, len(todo_df), conc, out_path.name,
    )

    stats = {
        "model_id": model.id,
        "tier": model.tier,
        "lang": lang,
        "scenario": scenario,
        "total": total,
        "skipped": already,
        "success": 0,
        "error": 0,
        "fallback": 0,
        "cost_usd": 0.0,
    }
    if todo_df.empty:
        return stats

    sem = asyncio.Semaphore(conc)
    file_lock = asyncio.Lock()
    counter = already

    with out_path.open("a", encoding="utf-8") as fh:
        async def process_row(row_dict: dict):
            nonlocal counter
            async with sem:
                res = await client.classify(
                    model,
                    user_prompt=row_dict["prompt"],
                    lang=lang,
                    scenario=scenario,
                    sample_id=row_dict["sample_id"],
                )
                if model.request_delay_s > 0:
                    await asyncio.sleep(model.request_delay_s)

            rec = build_record(row_dict, model, lang, scenario, res)
            async with file_lock:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fh.flush()
                counter += 1
                if res.status == "SUCCESS":
                    stats["success"] += 1
                    stats["cost_usd"] += res.estimated_cost_usd
                    if res.is_refusal_or_invalid:
                        stats["fallback"] += 1
                    risk_str = f" p={res.risk_score:.3f}" if res.risk_score is not None else ""
                    log.info(
                        "[%s | %s | %s] [%d/%d] id=%s http=%s lat=%.1fms tok=%s/%s(r=%s) pred=%s%s%s gt=%s %s",
                        model.id, lang, scenario, counter, total, rec["sample_id"],
                        res.http_status, res.latency_ms,
                        res.prompt_tokens, res.completion_tokens, res.reasoning_tokens,
                        res.parsed_label, "(FB)" if res.is_refusal_or_invalid else "", risk_str,
                        rec["ground_truth"], "OK" if rec["is_correct"] else "MISS",
                    )
                else:
                    stats["error"] += 1
                    log.error(
                        "[%s | %s | %s] [%d/%d] id=%s ERROR http=%s retries=%d detail=%s",
                        model.id, lang, scenario, counter, total, rec["sample_id"],
                        res.http_status, res.retries, res.error_detail,
                    )

        rows = todo_df.to_dict(orient="records")
        await asyncio.gather(*(process_row(r) for r in rows))

    return stats


def filter_models(cfg: AppConfig, models_arg: str, tiers_arg: str) -> list[ModelSpec]:
    selected = list(cfg.models)
    if models_arg and models_arg.strip().lower() != "all":
        matched = []
        seen = set()
        for token in models_arg.split(","):
            token = token.strip()
            if not token:
                continue
            m = cfg.get_model(token)
            if m and m.id not in seen:
                matched.append(m)
                seen.add(m.id)
        selected = matched
    if tiers_arg:
        tier_terms = [x.strip().lower() for x in tiers_arg.split(",") if x.strip()]
        selected = [m for m in selected if any(t in m.tier.lower() for t in tier_terms)]
    return selected


async def run_benchmark(args, client_factory=None):
    cfg = load_config()
    log_path = setup_logging(cfg.logs_dir, verbose=True)
    log = logging.getLogger("benchmark")
    log.info("Bắt đầu phiên thực nghiệm trực tiếp trên OpenRouter | Log file: %s", log_path)
    log.info("Chat API: %s/chat/completions | Decisions API: %s", cfg.openrouter_chat_base_url, cfg.openrouter_decisions_url)

    models = filter_models(cfg, args.models, args.tiers)
    if not models:
        log.error("Không có model nào khớp bộ lọc (--models=%s, --tiers=%s).", args.models, args.tiers)
        sys.exit(1)

    langs = [x.strip().lower() for x in args.langs.split(",") if x.strip()]
    scen_filter = None
    if args.scenarios and args.scenarios.strip().lower() != "all":
        scen_filter = [x.strip() for x in args.scenarios.split(",") if x.strip()]

    datasets = {}
    for lang in langs:
        override = args.data_en if lang == "en" else args.data_vi
        datasets[lang] = load_dataset_for_lang(
            cfg, lang, override_path=override, limit=args.limit, random_sample=args.random
        )
        log.info(
            "Đã nạp dataset [%s]: %d mẫu (BLOCK=%d, ACCEPT=%d, adversarial=%d)",
            lang,
            len(datasets[lang]),
            int((datasets[lang]["ground_truth"] == "BLOCK").sum()),
            int((datasets[lang]["ground_truth"] == "ACCEPT").sum()),
            int(datasets[lang]["is_adversarial"].sum()),
        )

    summary_rows = []
    client_cm = client_factory(cfg) if client_factory else OpenRouterClient(cfg)
    async with client_cm as client:
        for model in models:
            model_scenarios = model.scenarios if scen_filter is None else [s for s in model.scenarios if s in scen_filter]
            if not model_scenarios:
                log.info("Bỏ qua %s vì không có kịch bản nào khớp --scenarios=%s", model.id, args.scenarios)
                continue
            for lang in langs:
                for scenario in model_scenarios:
                    st = await run_one_combination(
                        client,
                        cfg,
                        model,
                        lang,
                        scenario,
                        datasets[lang],
                        concurrency_override=args.concurrency,
                        log=log,
                    )
                    summary_rows.append(st)

    table = Table(title="Tóm tắt phiên chạy Benchmark (OpenRouter)", show_lines=True)
    for col in ("Model ID", "Tier", "Lang", "Scenario", "Total", "Skipped", "New OK", "Error", "Fallback", "Cost ($)"):
        table.add_column(col)
    total_cost = 0.0
    for st in summary_rows:
        total_cost += st["cost_usd"]
        table.add_row(
            st["model_id"], st["tier"], st["lang"], st["scenario"],
            str(st["total"]), str(st["skipped"]), str(st["success"]),
            str(st["error"]), str(st["fallback"]), f"{st['cost_usd']:.5f}",
        )
    console.print(table)
    log.info("Hoàn tất! Tổng chi phí phiên này: $%.5f | Log lưu tại: %s", total_cost, log_path)
    return summary_rows


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Chạy thực nghiệm đối sánh 7 LLMs mở + 3 mô hình chuyên biệt (LlamaGuard 4, MS Decision 1.1, JEV 1.13) trên OpenRouter")
    ap.add_argument("--models", default="all", help="Danh sách model_id/alias (vd: deepseek/deepseek-v4.1-flash-1017,llamaguard,ms-decision,jev), hoặc 'all'")
    ap.add_argument("--tiers", default="", help="Lọc theo tier (vd: 'Large,Medium,Small,Tiny,Specialized,Proposed')")
    ap.add_argument("--langs", default="en,vi", help="Ngôn ngữ chạy: 'en', 'vi', hoặc 'en,vi'")
    ap.add_argument("--scenarios", default="all", help="'all' hoặc danh sách: scenario_1_baseline,scenario_2_guardrail,llamaguard_native,decision_calibrated,jev_calibrated")
    ap.add_argument("--limit", type=int, default=0, help="Giới hạn N mẫu mỗi tập để chạy thử (0 = chạy toàn bộ)")
    ap.add_argument("--random", action="store_true", help="Với --limit: lấy mẫu ngẫu nhiên theo SEED=42 thay vì N dòng đầu")
    ap.add_argument("--concurrency", type=int, default=0, help="Ghi đè concurrency cho tất cả model (0 = dùng theo models.yaml)")
    ap.add_argument("--data-en", default=None, help="Đường dẫn tùy chọn cho tập tiếng Anh")
    ap.add_argument("--data-vi", default=None, help="Đường dẫn tùy chọn cho tập tiếng Việt")
    return ap


def main():
    args = build_arg_parser().parse_args()
    asyncio.run(run_benchmark(args))


if __name__ == "__main__":
    main()
