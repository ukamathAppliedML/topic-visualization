"""
Integration test: data_gen -> preprocess -> basic topic_model checks.
Does NOT fit BERTopic (requires heavy ML deps); tests the plumbing only.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
from dataclasses import asdict
from src.data_gen import generate_dataset
from src.preprocess import preprocess
from src.utils import seed_list_for_berttopic, topic_names_from_seeds


def test_docs_list_from_pipeline(tmp_path):
    """End-to-end: generate -> preprocess -> get docs list for BERTopic."""
    msgs   = generate_dataset(n_per_scenario=8, noise_fraction=0.1)
    df_raw = pd.DataFrame([asdict(m) for m in msgs])
    df_clean = preprocess(df=df_raw, output_path=tmp_path / "clean.csv")

    docs = df_clean["text_clean"].tolist()
    assert len(docs) > 0
    assert all(isinstance(d, str) and len(d) > 5 for d in docs)


def test_seed_list_matches_expected_topics():
    seeds = seed_list_for_berttopic()
    names = topic_names_from_seeds()
    assert len(seeds) == 10
    assert "harassment" in names
    assert "burnout_attrition" in names
    assert "pay_equity" in names


def test_seed_words_are_strings():
    seeds = seed_list_for_berttopic()
    for group in seeds:
        for word in group:
            assert isinstance(word, str)
            assert len(word.strip()) > 0
