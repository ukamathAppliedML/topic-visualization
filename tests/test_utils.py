"""Tests for utils.py"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.utils import (
    load_seed_topics, seed_list_for_berttopic, topic_names_from_seeds,
    detect_device, seed_metadata, load_config,
)


def test_load_config_keys():
    cfg = load_config()
    for key in ("embedding", "umap", "hdbscan", "vectorizer", "topic_model", "data"):
        assert key in cfg, f"Missing config key: {key}"


def test_load_seed_topics_structure():
    topics = load_seed_topics()
    assert isinstance(topics, dict)
    assert len(topics) == 10
    assert "harassment" in topics
    for name, seeds in topics.items():
        assert isinstance(seeds, list), f"{name}: seeds must be a list"
        assert len(seeds) >= 3, f"{name}: need at least 3 seeds"


def test_seed_list_for_berttopic_format():
    seeds = seed_list_for_berttopic()
    assert isinstance(seeds, list)
    assert all(isinstance(group, list) for group in seeds)
    assert all(isinstance(w, str) for group in seeds for w in group)


def test_names_and_seeds_same_length():
    names = topic_names_from_seeds()
    seeds = seed_list_for_berttopic()
    assert len(names) == len(seeds), "Names and seeds must have same length"


def test_seed_metadata_priority_values():
    meta = seed_metadata()
    valid_priorities = {"high", "medium", "low"}
    for name, info in meta.items():
        p = info.get("priority", "medium")
        assert p in valid_priorities, f"{name}: invalid priority '{p}'"


def test_seed_metadata_alert_thresholds():
    meta = seed_metadata()
    for name, info in meta.items():
        t = info.get("alert_threshold", 0.15)
        assert 0.0 < t <= 1.0, f"{name}: alert_threshold must be in (0, 1]"


def test_detect_device_returns_valid():
    device = detect_device()
    assert device in ("cpu", "cuda", "mps"), f"Unexpected device: {device}"
