"""
run_pipeline.py  —  End-to-end pipeline runner

Runs: data generation → preprocessing → topic modeling (all three modes)

Usage:
    python run_pipeline.py
    python run_pipeline.py --mode seeded
    python run_pipeline.py --skip-datagen --mode guided
"""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))


def banner(msg: str):
    print(f"\n{'='*60}")
    print(f"  {msg}")
    print(f"{'='*60}")


def run(mode: str = "all", skip_datagen: bool = False, skip_preprocess: bool = False):
    t_start = time.time()

    # ── Step 1: Generate synthetic data ──────────────────────────────────────
    if not skip_datagen:
        banner("Step 1/3: Generating synthetic HR communications")
        from src.data_gen import main as datagen_main
        datagen_main(n_emails=400, n_chats=400)
    else:
        print("[pipeline] Skipping data generation (--skip-datagen)")

    # ── Step 2: Preprocess ────────────────────────────────────────────────────
    banner("Step 2/3: Preprocessing documents")
    from src.preprocess import Preprocessor
    pp = Preprocessor()
    docs, meta = pp.run()
    print(f"[pipeline] {len(docs)} document chunks ready")

    # ── Step 3: Topic modeling ────────────────────────────────────────────────
    from src.topic_model import HRTopicModel
    tm = HRTopicModel()

    modes_to_run = ["seeded", "unseeded", "guided"] if mode == "all" else [mode]

    for i, m in enumerate(modes_to_run):
        banner(f"Step 3/{len(modes_to_run)}: BERTopic — mode={m}")
        results = tm.run(docs, meta, mode=m)
        n_topics = results["topic_id"].nunique() - (1 if -1 in results["topic_id"].values else 0)
        print(f"[pipeline] Mode={m}  |  Topics discovered: {n_topics}")
        print(f"[pipeline] Top seed matches: {results['seed_topic_match'].value_counts().head(5).to_dict()}")

    elapsed = time.time() - t_start
    banner(f"Pipeline complete in {elapsed:.1f}s")
    print(f"\nNext steps:")
    print(f"  streamlit run app/dashboard.py")
    print(f"  jupyter lab notebooks/")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the full HR compliance topic modeling pipeline")
    parser.add_argument(
        "--mode",
        choices=["seeded", "unseeded", "guided", "all"],
        default="all",
        help="Which BERTopic mode(s) to run (default: all)",
    )
    parser.add_argument(
        "--skip-datagen",
        action="store_true",
        help="Skip synthetic data generation (use existing data/raw/)",
    )
    parser.add_argument(
        "--skip-preprocess",
        action="store_true",
        help="Skip preprocessing (use existing data/processed/processed.csv)",
    )
    args = parser.parse_args()
    run(mode=args.mode, skip_datagen=args.skip_datagen, skip_preprocess=args.skip_preprocess)
