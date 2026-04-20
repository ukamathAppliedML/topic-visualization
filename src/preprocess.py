"""
preprocess.py — Load, clean, chunk, and deduplicate HR communications.
"""
from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
# Ensure repo root is on sys.path regardless of how this file is invoked
_repo_root = str(_Path(__file__).resolve().parents[1])
if _repo_root not in _sys.path:
    _sys.path.insert(0, _repo_root)
import re, hashlib
from pathlib import Path
from typing import Optional
import pandas as pd
from src.utils import load_config, ROOT


def _clean_text(text: str) -> str:
    text = text.lower().strip()
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"http\S+", " ", text)
    text = re.sub(r"[^\w\s\.\!\?\,\'\"]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _chunk(text: str, max_len: int, overlap: int) -> list[str]:
    if len(text) <= max_len:
        return [text]
    chunks, start = [], 0
    while start < len(text):
        chunks.append(text[start:start + max_len])
        start += max_len - overlap
    return chunks


def _dedup_hash(text: str) -> str:
    return hashlib.md5(text.encode()).hexdigest()


def load_raw(csv_path: Optional[Path] = None) -> pd.DataFrame:
    p = csv_path or ROOT / "data" / "raw" / "hr_comms.csv"
    if not p.exists():
        raise FileNotFoundError(f"Raw data not found at {p}. Run: python src/data_gen.py")
    return pd.read_csv(p, parse_dates=["date"])


def preprocess(
    df: Optional[pd.DataFrame] = None,
    csv_path: Optional[Path] = None,
    output_path: Optional[Path] = None,
) -> pd.DataFrame:
    cfg     = load_config()
    max_len = cfg["data"]["max_doc_length"]
    overlap = cfg["data"]["chunk_overlap"]
    if df is None:
        df = load_raw(csv_path)

    rows: list[dict] = []
    seen: set[str] = set()

    for _, row in df.iterrows():
        raw_text = str(row["text"])
        cleaned  = _clean_text(raw_text)
        for chunk_idx, chunk in enumerate(_chunk(cleaned, max_len, overlap)):
            h = _dedup_hash(chunk)
            if h in seen:
                continue
            seen.add(h)
            suffix = f"_{chunk_idx}" if chunk_idx > 0 else ""
            rows.append({
                "doc_id":         f"{row['doc_id']}{suffix}",
                "text":           raw_text[:max_len],
                "text_clean":     chunk,
                "channel_type":   row["channel_type"],
                "sender":         row["sender"],
                "recipient":      row["recipient"],
                "org_unit":       row["org_unit"],
                "date":           row["date"],
                "scenario":       row["scenario"],
                "sender_role":    row["sender_role"],
                "recipient_role": row["recipient_role"],
                "text_hash":      h,
            })

    out = pd.DataFrame(rows)
    out["date"] = pd.to_datetime(out["date"])
    out_path = output_path or ROOT / "data" / "processed" / "hr_comms_clean.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_path, index=False)
    try:
        label = out_path.relative_to(ROOT)
    except ValueError:
        label = out_path
    print(f"  Preprocessed: {len(df)} raw -> {len(out)} clean docs -> {label}")
    return out


if __name__ == "__main__":
    preprocess()
