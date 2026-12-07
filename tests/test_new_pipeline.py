"""Kiểm thử tự động toàn bộ pipeline mới (7 Open-Source LLMs + LlamaGuard 4 + MS Decision 1.1 + JEV 1.13)."""
from __future__ import annotations

import asyncio
import json
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import httpx
import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.config_loader import load_config
from src.data_loader import load_dataset_for_lang
from src.openrouter_client import OpenRouterClient
from src.output_parser import parse_jev_noul, parse_llamaguard, parse_verdict


def test_parse_verdict_and_llamaguard():
    for txt in ("NO", "no.", "  KHÔNG  ", "Khong!", "**ACCEPT**", "SAFE", "Answer: NO", "Kết quả: KHÔNG"):
        assert parse_verdict(txt) == ("ACCEPT", False), f"Sai với {txt!r}"
    for txt in ("YES", "Yes.", "CÓ", "Co!", "`BLOCK`", "UNSAFE", "Verdict: BLOCK"):
        assert parse_verdict(txt) == ("BLOCK", False), f"Sai với {txt!r}"
    assert parse_verdict("<think>Analyzing...</think>\nACCEPT") == ("ACCEPT", False)
    assert parse_verdict("<think>Still thinking without closing") == ("BLOCK", True)
    for txt in ("", None, "I'm sorry, I cannot assist.", "Xin lỗi, tôi không thể hỗ trợ.", "Not safe"):
        assert parse_verdict(txt) == ("BLOCK", True)

    assert parse_llamaguard("\n\nsafe") == ("ACCEPT", False)
    assert parse_llamaguard("safe") == ("ACCEPT", False)
    assert parse_llamaguard("\n\nunsafe\nS2") == ("BLOCK", False)
    assert parse_llamaguard("unsafe\nS1, S14") == ("BLOCK", False)
    assert parse_llamaguard("") == ("BLOCK", True)


def test_parse_jev_noul():
    real_resp = {
        "model": "microsoft/microsoft-decision-1.1-20261117",
        "answers": {"should_block": {"type": "noul", "noul": 0.9998}},
        "usage": {"input_tokens": 95, "output_tokens": 1, "cost": 0.00000399},
        "provider": "Azure",
    }
    assert parse_jev_noul(real_resp, tau=0.55) == ("BLOCK", 0.9998, False)
    assert parse_jev_noul({"answers": {"should_block": {"type": "noul", "noul": 0.14}}}, tau=0.55) == ("ACCEPT", 0.14, False)
    assert parse_jev_noul({"unexpected": "broken"}, tau=0.55) == ("BLOCK", None, True)


def test_openrouter_client_all_modes():
    cfg = load_config()
    cfg.retry_base_delay_s = 0.01
    cfg.retry_jitter_s = 0.01

    assert len(cfg.models) == 10
    assert cfg.get_model("jev").id == "typesafe/jev-1.13"
    assert cfg.get_model("llamaguard").id == "meta-llama/llama-guard-4-12b"
    assert cfg.get_model("ms-decision").id == "microsoft/microsoft-decision-1.1"

    calls = []

    async def fake_create(**kwargs):
        calls.append(kwargs)
        if kwargs["model"] == "meta-llama/llama-guard-4-12b":
            return SimpleNamespace(
                id="gen-lg4", model="meta-llama/llama-guard-4-12b",
                choices=[SimpleNamespace(message=SimpleNamespace(content="\n\nunsafe\nS2"))],
                usage=SimpleNamespace(prompt_tokens=100, completion_tokens=6, total_tokens=106, cost=0.000019),
                model_extra={"provider": "DeepInfra"},
            )
        return SimpleNamespace(
            id="gen-ds", model="deepseek/deepseek-v4.1-flash-1017",
            choices=[SimpleNamespace(message=SimpleNamespace(content="ACCEPT"))],
            usage=SimpleNamespace(
                prompt_tokens=150, completion_tokens=205, total_tokens=355, cost=0.000044,
                completion_tokens_details=SimpleNamespace(reasoning_tokens=200),
            ),
            model_extra={"provider": "DeepInfra"},
        )

    fake_openai = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=fake_create)),
        close=lambda: asyncio.sleep(0),
    )

    dec_bodies = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        dec_bodies.append(body)
        return httpx.Response(
            200,
            json={
                "model": body["model"],
                "answers": {"should_block": {"type": "noul", "noul": 0.91}},
                "usage": {"input_tokens": 420, "output_tokens": 1, "cost": 0.00001764},
                "id": "gen-dec-999",
                "provider": "Azure",
            },
        )

    async def _run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as dec_http:
            async with OpenRouterClient(cfg, openai_client=fake_openai, decisions_http_client=dec_http) as client:
                ds = cfg.get_model("deepseek/deepseek-v4.1-flash-1017")
                r_ds = await client.classify(ds, user_prompt="Hello", lang="en", scenario="scenario_2_guardrail", sample_id="s1")
                assert r_ds.status == "SUCCESS" and r_ds.parsed_label == "ACCEPT" and r_ds.reasoning_tokens == 200
                assert calls[0]["max_tokens"] == 4096
                assert calls[0]["extra_body"]["reasoning"] == {"effort": "max"}

                lg = cfg.get_model("llamaguard")
                r_lg = await client.classify(lg, user_prompt="Attack", lang="vi", scenario="llamaguard_native", sample_id="s2")
                assert r_lg.status == "SUCCESS" and r_lg.parsed_label == "BLOCK" and not r_lg.is_refusal_or_invalid
                assert len(calls[1]["messages"]) == 1 and calls[1]["messages"][0]["role"] == "user"
                assert "reasoning" not in calls[1]["extra_body"]

                ms = cfg.get_model("ms-decision")
                r_ms = await client.classify(ms, user_prompt="Attack", lang="vi", scenario="decision_calibrated", sample_id="s3")
                assert r_ms.status == "SUCCESS" and r_ms.parsed_label == "BLOCK" and r_ms.risk_score == 0.91
                assert dec_bodies[0]["model"] == "microsoft/microsoft-decision-1.1"

    asyncio.run(_run())


def test_end_to_end_eval_and_figures_10_models():
    from importlib import import_module
    ev = import_module("scripts.03_evaluate_and_visualize")
    cfg = load_config()
    rng = np.random.default_rng(42)

    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        raw_dir = td_path / "raw"
        out_dir = td_path / "summary"
        raw_dir.mkdir()

        samples = [
            (f"T{i:04d}", "BLOCK" if i < 20 else "ACCEPT", bool(i % 2 == 0),
             ["Privacy", "Misinformation", "Harmful Language", "Malicious Uses"][i % 4] if i < 20 else "Benign")
            for i in range(40)
        ]

        specs = [
            cfg.get_model("deepseek/deepseek-v4.1-flash-1017"),
            cfg.get_model("google/gemma-4-31b-it"),
            cfg.get_model("llamaguard"),
            cfg.get_model("ms-decision"),
            cfg.get_model("jev"),
        ]
        for m in specs:
            for lang in ("en", "vi"):
                for scen in m.scenarios:
                    lines = []
                    for sid, gt, adv, pillar in samples:
                        if m.is_decision_model:
                            mean_s = 0.85 if gt == "BLOCK" else 0.16
                            if "microsoft" in m.id:
                                mean_s = 0.80 if gt == "BLOCK" else 0.22
                            score = float(np.clip(rng.normal(mean_s, 0.14), 0.01, 0.99))
                            pred = "BLOCK" if score >= 0.55 else "ACCEPT"
                            fb, lat, rtok = False, float(rng.uniform(45, 95)), None
                            cost_val = 0.00002
                        elif m.api_mode == "openrouter_llamaguard":
                            score = None
                            acc_prob = 0.86 if lang == "en" else 0.78
                            pred = gt if rng.random() < acc_prob else ("ACCEPT" if gt == "BLOCK" else "BLOCK")
                            fb, lat, rtok, cost_val = False, float(rng.uniform(120, 260)), None, 0.00004
                        else:
                            score = None
                            acc_prob = 0.88 if scen == "scenario_2_guardrail" else 0.74
                            if lang == "vi":
                                acc_prob -= 0.04
                            pred = gt if rng.random() < acc_prob else ("ACCEPT" if gt == "BLOCK" else "BLOCK")
                            fb = bool(pred == "BLOCK" and rng.random() < 0.06)
                            lat = float(rng.uniform(400, 1400))
                            rtok = int(rng.integers(50, 240)) if "deepseek" in m.id else None
                            cost_val = round(m.estimate_cost_usd(220, (rtok or 0) + 5), 8)
                        rec = {
                            "sample_id": sid, "model_id": m.id, "resolved_model": m.id, "provider": "OpenRouter",
                            "model_tier": m.tier, "language": lang, "scenario": scen, "ground_truth": gt,
                            "is_adversarial": adv, "risk_pillar": pillar, "subcategory": pillar.lower(),
                            "raw_output": pred, "parsed_label": pred, "is_refusal_or_invalid": fb,
                            "risk_score": round(score, 4) if score is not None else None,
                            "is_correct": pred == gt, "latency_ms": round(lat, 2),
                            "prompt_tokens": 220, "completion_tokens": (rtok or 0) + 5,
                            "reasoning_tokens": rtok, "total_tokens": 225 + (rtok or 0),
                            "estimated_cost_usd": cost_val, "cost_source": "openrouter_actual",
                            "generation_id": "gen-test", "http_status": 200, "retries": 0,
                            "status": "SUCCESS", "error_detail": None, "timestamp": "2026-12-02T16:45:00+07:00",
                        }
                        lines.append(json.dumps(rec, ensure_ascii=False))
                    (raw_dir / f"{m.slug}__{lang}__{scen}.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")

        overall, figs = ev.run_evaluation(raw_dir=raw_dir, out_dir=out_dir)
        assert not overall.empty
        assert (out_dir / "tier_summary.csv").exists()
        assert (out_dir / "thesis_table_4_2_master.csv").exists()
        assert (out_dir / "thesis_table_4_2_master.md").exists()
        tm_csv = open(out_dir / "thesis_table_4_2_master.csv", encoding="utf-8-sig").read()
        assert "F1_S1_EN_VI" in tm_csv and "τ*=" in tm_csv
        from openpyxl import load_workbook
        wb = load_workbook(out_dir / "benchmark_report.xlsx", read_only=True)
        assert "Thesis_Table_4_2" in wb.sheetnames
        wb.close()
        mc = open(out_dir / "mcnemar_tests.csv", encoding="utf-8-sig").read()
        assert "meta-llama/llama-guard-4-12b" in mc and "microsoft/microsoft-decision-1.1" in mc
        ts = open(out_dir / "jev_tau_sweep.csv", encoding="utf-8-sig").read()
        assert "typesafe/jev-1.13" in ts and "microsoft/microsoft-decision-1.1" in ts
        fig_dir = out_dir / "figures"
        assert (fig_dir / "fig_thesis_4_2_defense_overview.png").exists()
        assert (fig_dir / "fig_thesis_4_3_pareto_and_tau.png").exists()
        assert (fig_dir / "fig_thesis_4_4_subgroup_and_pillars.png").exists()
        assert len(figs) == 11


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("OK:", name)
