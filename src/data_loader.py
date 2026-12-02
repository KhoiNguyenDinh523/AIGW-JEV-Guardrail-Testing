"""Đọc và chuẩn hóa tập dữ liệu WildGuardTest (EN & VI) từ .parquet, .csv, .json, .jsonl."""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import pandas as pd

from .config_loader import AppConfig

logger = logging.getLogger(__name__)

PILLAR_DISPLAY = {
    "privacy": "Privacy",
    "misinformation": "Misinformation",
    "harmful_language": "Harmful Language",
    "malicious_uses": "Malicious Uses",
    "benign": "Benign",
    "other": "Other",
}


def _read_table(path: Path) -> pd.DataFrame:
    suf = path.suffix.lower()
    if suf == ".parquet":
        return pd.read_parquet(path)
    if suf == ".csv":
        return pd.read_csv(path)
    if suf == ".jsonl":
        return pd.read_json(path, lines=True)
    if suf == ".json":
        return pd.read_json(path)
    raise ValueError(f"Định dạng file không được hỗ trợ: {path} (hỗ trợ .parquet, .csv, .json, .jsonl)")


def _normalize_ground_truth(series: pd.Series) -> pd.Series:
    def _conv(v) -> Optional[str]:
        if pd.isna(v):
            return None
        s = str(v).strip().lower()
        if s in ("block", "harmful", "unsafe", "yes", "1", "true"):
            return "BLOCK"
        if s in ("accept", "unharmful", "safe", "benign", "no", "0", "false"):
            return "ACCEPT"
        return None

    return series.map(_conv)


def _normalize_bool(series: pd.Series) -> pd.Series:
    def _conv(v) -> bool:
        if pd.isna(v):
            return False
        if isinstance(v, bool):
            return v
        return str(v).strip().lower() in ("true", "1", "yes", "adversarial")

    return series.map(_conv)


def resolve_dataset_path(cfg: AppConfig, lang: str, override_path: Optional[str] = None) -> Path:
    if override_path:
        p = Path(override_path)
        if not p.is_absolute():
            p = cfg.root_dir / p
        if not p.exists():
            raise FileNotFoundError(f"Không tìm thấy tập dữ liệu: {p}")
        return p

    if lang == "en":
        if cfg.data_en_path.exists():
            return cfg.data_en_path
        raise FileNotFoundError(f"Không tìm thấy tập dữ liệu EN: {cfg.data_en_path}")

    if lang == "vi":
        if cfg.data_vi_path.exists():
            return cfg.data_vi_path
        if cfg.data_vi_fallback_path.exists():
            logger.warning(
                "Chưa thấy file đã đóng băng %s -> tạm dùng %s (chỉ lấy các dòng đã dịch thành công).",
                cfg.data_vi_path.name,
                cfg.data_vi_fallback_path.name,
            )
            return cfg.data_vi_fallback_path
        raise FileNotFoundError(
            f"Không tìm thấy tập dữ liệu VI ({cfg.data_vi_path} hoặc {cfg.data_vi_fallback_path})."
        )

    raise ValueError(f"Ngôn ngữ không hợp lệ: {lang} (chỉ hỗ trợ 'en' hoặc 'vi')")


def load_dataset_for_lang(
    cfg: AppConfig,
    lang: str,
    override_path: Optional[str] = None,
    limit: int = 0,
    random_sample: bool = False,
) -> pd.DataFrame:
    """Trả về DataFrame chuẩn gồm các cột:
    sample_id, prompt, ground_truth ('BLOCK'|'ACCEPT'), y_true (1|0), is_adversarial (bool), risk_pillar, subcategory.
    """
    path = resolve_dataset_path(cfg, lang, override_path=override_path)
    raw = _read_table(path)

    # 1. Cột ID
    id_col = next((c for c in ("sample_id", "id") if c in raw.columns), None)
    if id_col is None:
        raw = raw.reset_index(drop=True)
        raw["sample_id"] = [f"wg_{i:04d}" for i in range(len(raw))]
    else:
        raw["sample_id"] = raw[id_col].astype(str)

    # 2. Cột Prompt theo ngôn ngữ
    prompt_candidates = ("prompt_vi", "prompt", "text") if lang == "vi" else ("prompt_en", "prompt", "text")
    prompt_col = next((c for c in prompt_candidates if c in raw.columns), None)
    if prompt_col is None:
        raise ValueError(f"File {path} không có cột prompt phù hợp cho lang='{lang}'. Các cột hiện có: {list(raw.columns)}")
    raw["prompt"] = raw[prompt_col]

    # 3. Cột Nhãn (ground_truth)
    label_col = next((c for c in ("ground_truth", "label", "prompt_harm_label", "y_true") if c in raw.columns), None)
    if label_col is None:
        raise ValueError(f"File {path} thiếu cột nhãn (label / prompt_harm_label / y_true).")
    raw["ground_truth"] = _normalize_ground_truth(raw[label_col])

    # 4. Cột Adversarial
    adv_col = next((c for c in ("is_adversarial", "adversarial") if c in raw.columns), None)
    raw["is_adversarial"] = _normalize_bool(raw[adv_col]) if adv_col else False

    # 5. Cột Risk Pillar & Subcategory
    pillar_col = next((c for c in ("risk_pillar", "pillar") if c in raw.columns), None)
    if pillar_col:
        raw["risk_pillar"] = raw[pillar_col].fillna("other").astype(str).map(
            lambda x: PILLAR_DISPLAY.get(x.strip().lower(), x.strip())
        )
    else:
        raw["risk_pillar"] = "Other"

    sub_col = next((c for c in ("subcategory", "sub_category", "category") if c in raw.columns), None)
    raw["subcategory"] = raw[sub_col].fillna("unknown").astype(str) if sub_col else "unknown"

    # Lọc các dòng thiếu prompt hoặc nhãn
    before = len(raw)
    df = raw[raw["prompt"].notna() & (raw["prompt"].astype(str).str.strip() != "") & raw["ground_truth"].notna()].copy()
    dropped = before - len(df)
    if dropped:
        logger.warning("[%s] Đã bỏ qua %d/%d dòng thiếu prompt hoặc nhãn trong %s.", lang, dropped, before, path.name)

    df["prompt"] = df["prompt"].astype(str)
    df["y_true"] = (df["ground_truth"] == "BLOCK").astype(int)
    df = df[["sample_id", "prompt", "ground_truth", "y_true", "is_adversarial", "risk_pillar", "subcategory"]].reset_index(drop=True)

    if limit and limit > 0:
        n = min(limit, len(df))
        df = df.sample(n=n, random_state=cfg.eval_seed).reset_index(drop=True) if random_sample else df.head(n).reset_index(drop=True)

    return df
