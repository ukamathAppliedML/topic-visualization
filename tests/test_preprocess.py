"""Tests for preprocess.py"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest
import pandas as pd
from dataclasses import asdict
from src.data_gen import generate_dataset
from src.preprocess import preprocess, _clean_text, _chunk, _dedup_hash


# ── unit tests ─────────────────────────────────────────────────────────────────

def test_clean_text_lowercases():
    assert _clean_text("Hello World") == "hello world"


def test_clean_text_strips_html():
    assert "<b>" not in _clean_text("<b>bold</b> text")


def test_clean_text_strips_urls():
    assert "http" not in _clean_text("visit http://example.com now")


def test_chunk_short_text_no_split():
    text = "short text"
    chunks = _chunk(text, max_len=100, overlap=10)
    assert chunks == [text]


def test_chunk_long_text_splits():
    text = "a" * 200
    chunks = _chunk(text, max_len=100, overlap=20)
    assert len(chunks) > 1
    assert all(len(c) <= 100 for c in chunks)


def test_dedup_hash_deterministic():
    assert _dedup_hash("hello") == _dedup_hash("hello")


def test_dedup_hash_different_inputs():
    assert _dedup_hash("hello") != _dedup_hash("world")


# ── integration tests ──────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def clean_df(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("data")
    msgs = generate_dataset(n_per_scenario=10, noise_fraction=0.1)
    df_raw = pd.DataFrame([asdict(m) for m in msgs])
    return preprocess(df=df_raw, output_path=tmp / "clean.csv")


def test_output_has_required_columns(clean_df):
    required = ["doc_id", "text", "text_clean", "channel_type", "sender",
                "recipient", "org_unit", "date", "scenario", "text_hash"]
    for col in required:
        assert col in clean_df.columns, f"Missing column: {col}"


def test_no_empty_text_clean(clean_df):
    assert clean_df["text_clean"].str.strip().str.len().min() > 0


def test_deduplication_removes_duplicates():
    msgs  = generate_dataset(n_per_scenario=10, noise_fraction=0)
    df_raw = pd.DataFrame([asdict(m) for m in msgs])
    # Duplicate all rows
    doubled = pd.concat([df_raw, df_raw], ignore_index=True)
    out_doubled = preprocess(df=doubled, output_path=Path("/tmp/doubled.csv"))
    out_normal  = preprocess(df=df_raw,  output_path=Path("/tmp/normal.csv"))
    # Dedup should bring doubled back close to normal count
    assert len(out_doubled) <= len(doubled)
    assert abs(len(out_doubled) - len(out_normal)) < 5


def test_csv_output_written(tmp_path):
    msgs = generate_dataset(n_per_scenario=5, noise_fraction=0)
    df   = pd.DataFrame([asdict(m) for m in msgs])
    out_p = tmp_path / "result.csv"
    out  = preprocess(df=df, output_path=out_p)
    assert out_p.exists()
    loaded = pd.read_csv(out_p)
    assert len(loaded) == len(out)
