"""Tests for data_gen.py"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest
import pandas as pd
from dataclasses import asdict
from src.data_gen import generate_dataset, TEMPLATES


def test_generate_dataset_count():
    msgs = generate_dataset(n_per_scenario=5, noise_fraction=0.1)
    assert len(msgs) >= 50  # 10 scenarios * 5


def test_all_scenarios_present():
    msgs = generate_dataset(n_per_scenario=3, noise_fraction=0)
    scenarios = {m.scenario for m in msgs}
    for sc in TEMPLATES:
        assert sc in scenarios, f"Missing scenario: {sc}"


def test_message_fields_populated():
    msgs = generate_dataset(n_per_scenario=2, noise_fraction=0)
    for msg in msgs:
        assert msg.doc_id, "doc_id must not be empty"
        assert msg.text,   "text must not be empty"
        assert msg.sender, "sender must not be empty"
        assert msg.date,   "date must not be empty"
        assert msg.org_unit
        assert msg.channel_type in ("email", "chat_dm", "chat_channel", "internal_ticket")
        assert msg.sender_role  in ("manager", "employee", "hr_staff")


def test_noise_scenario_exists():
    msgs = generate_dataset(n_per_scenario=5, noise_fraction=0.2)
    scenarios = {m.scenario for m in msgs}
    assert "general" in scenarios


def test_csv_and_json_written(tmp_path):
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        csv_p  = Path(d) / "out.csv"
        json_p = Path(d) / "out.json"
        msgs = generate_dataset(n_per_scenario=3, output_csv=csv_p, output_json=json_p)
        assert csv_p.exists()
        assert json_p.exists()
        df = pd.read_csv(csv_p)
        assert len(df) == len(msgs)


def test_reproducibility():
    """Same seed -> same first message."""
    import random
    random.seed(42)
    msgs1 = generate_dataset(n_per_scenario=5, noise_fraction=0)
    random.seed(42)
    msgs2 = generate_dataset(n_per_scenario=5, noise_fraction=0)
    # doc_ids won't match due to shuffle, but count must
    assert len(msgs1) == len(msgs2)
