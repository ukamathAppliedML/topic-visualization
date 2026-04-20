#!/usr/bin/env python3
"""
download_model.py — Download the sentence-transformer model for offline/proxy use.

Run this ONCE on any machine with working internet access (e.g. home laptop,
personal hotspot, external network), then copy the repo to your work machine.
The pipeline will use the local models/ folder with zero network access.

Usage:
    python scripts/download_model.py                     # standard
    python scripts/download_model.py --ssl-disable       # if SSL cert errors
    python scripts/download_model.py --model all-mpnet-base-v2
    python scripts/download_model.py --hf-mirror https://hf-mirror.com

Supported mirrors (useful when huggingface.co is blocked by corporate proxy):
    https://hf-mirror.com          (China / some corporate networks)
    https://huggingface.co         (default)
"""
from __future__ import annotations
import argparse, os, ssl, sys, shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def patch_httpx_ssl() -> None:
    """Monkey-patch httpx to disable SSL verification globally."""
    try:
        import httpx
        _orig_c = httpx.Client.__init__
        def _pc(self, *a, **kw):
            kw["verify"] = False
            _orig_c(self, *a, **kw)
        httpx.Client.__init__ = _pc

        _orig_a = httpx.AsyncClient.__init__
        def _pa(self, *a, **kw):
            kw["verify"] = False
            _orig_a(self, *a, **kw)
        httpx.AsyncClient.__init__ = _pa
        print("  httpx SSL patched")
    except ImportError:
        pass


def disable_ssl() -> None:
    ssl._create_default_https_context = ssl._create_unverified_context  # type: ignore
    os.environ["CURL_CA_BUNDLE"]     = ""
    os.environ["REQUESTS_CA_BUNDLE"] = ""
    os.environ["HF_HUB_DISABLE_SSL_VERIFICATION"] = "1"
    import urllib3
    urllib3.disable_warnings()
    patch_httpx_ssl()
    print("  SSL verification disabled")


def try_sentence_transformers(model_name: str, local_dir: Path, mirror: str) -> bool:
    """Strategy 1: SentenceTransformer direct load + save."""
    try:
        os.environ["HF_ENDPOINT"] = mirror
        from sentence_transformers import SentenceTransformer
        print(f"  Loading via sentence_transformers from {mirror} ...")
        model = SentenceTransformer(model_name)
        local_dir.mkdir(parents=True, exist_ok=True)
        model.save(str(local_dir))
        print(f"  Saved to {local_dir}")
        return True
    except Exception as e:
        print(f"  sentence_transformers failed: {e}")
        return False


def try_snapshot_download(model_name: str, local_dir: Path, mirror: str) -> bool:
    """Strategy 2: huggingface_hub snapshot_download."""
    try:
        os.environ["HF_ENDPOINT"] = mirror
        from huggingface_hub import snapshot_download
        hf_repo = f"sentence-transformers/{model_name}"
        print(f"  snapshot_download {hf_repo} from {mirror} ...")
        path = snapshot_download(
            repo_id=hf_repo,
            local_dir=str(local_dir),
            ignore_patterns=["*.msgpack","*.h5","flax_model*","tf_model*","rust_model*"],
        )
        print(f"  Downloaded to {path}")
        return True
    except Exception as e:
        print(f"  snapshot_download failed: {e}")
        return False


def try_curl_download(model_name: str, local_dir: Path, mirror: str) -> bool:
    """Strategy 3: Download individual files via curl (ignores Python SSL stack)."""
    import subprocess
    base = f"{mirror}/sentence-transformers/{model_name}/resolve/main"
    files = [
        "config.json",
        "tokenizer_config.json",
        "tokenizer.json",
        "vocab.txt",
        "special_tokens_map.json",
        "sentence_bert_config.json",
        "modules.json",
        "1_Pooling/config.json",
    ]
    (local_dir / "1_Pooling").mkdir(parents=True, exist_ok=True)

    # Try model weights (safetensors preferred)
    got_weights = False
    for wf in ["model.safetensors", "pytorch_model.bin"]:
        r = subprocess.run(
            ["curl", "-fsSL", "-k", "--retry", "3", "--retry-delay", "2",
             "-o", str(local_dir / wf), f"{base}/{wf}"],
            capture_output=True
        )
        if r.returncode == 0 and (local_dir / wf).stat().st_size > 1_000_000:
            print(f"  Downloaded {wf} ({(local_dir/wf).stat().st_size//1024//1024}MB)")
            got_weights = True
            break
        (local_dir / wf).unlink(missing_ok=True)

    if not got_weights:
        print("  curl: could not download model weights")
        return False

    for f in files:
        dst = local_dir / f
        dst.parent.mkdir(parents=True, exist_ok=True)
        r = subprocess.run(
            ["curl", "-fsSL", "-k", "--retry", "2",
             "-o", str(dst), f"{base}/{f}"],
            capture_output=True
        )
        if r.returncode != 0:
            print(f"  Warning: could not fetch {f}")

    ok = (local_dir / "config.json").exists() and got_weights
    if ok:
        print(f"  curl download complete")
    return ok


def try_hf_cache_copy(model_name: str, local_dir: Path) -> bool:
    """Strategy 4: Copy from local HuggingFace cache if it exists."""
    hf_home = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface"))
    for pattern in [f"**/{model_name}", f"**/sentence-transformers_{model_name}*"]:
        candidates = list(hf_home.glob(pattern))
        for c in candidates:
            if c.is_dir() and (c / "config.json").exists():
                print(f"  Copying from HF cache: {c}")
                if local_dir.exists():
                    shutil.rmtree(local_dir)
                shutil.copytree(c, local_dir)
                return True
    return False


def main() -> None:
    parser = argparse.ArgumentParser(description="Download model for offline use")
    parser.add_argument("--model",       default="all-MiniLM-L6-v2")
    parser.add_argument("--ssl-disable", action="store_true",
                        help="Disable SSL certificate verification")
    parser.add_argument("--hf-mirror",   default="https://huggingface.co",
                        help="HuggingFace mirror (e.g. https://hf-mirror.com)")
    args = parser.parse_args()

    local_dir = ROOT / "models" / "sentence-transformers" / args.model

    print(f"\nModel target: {local_dir}")

    # Check if already done
    if local_dir.exists() and (local_dir / "config.json").exists():
        weights_ok = (local_dir / "model.safetensors").exists() or                      (local_dir / "pytorch_model.bin").exists()
        if weights_ok:
            print("\nModel already present and complete.")
            print("Delete models/sentence-transformers/ and re-run to force re-download.")
            return

    if args.ssl_disable:
        print("\nDisabling SSL verification ...")
        disable_ssl()

    mirrors = [args.hf_mirror]
    if "hf-mirror.com" not in args.hf_mirror:
        mirrors.append("https://hf-mirror.com")   # fallback mirror

    print()
    for i, mirror in enumerate(mirrors, 1):
        print(f"--- Mirror {i}/{len(mirrors)}: {mirror} ---")

        # Strategy 1
        if args.ssl_disable or mirror != "https://huggingface.co":
            if try_sentence_transformers(args.model, local_dir, mirror):
                break
        else:
            if try_sentence_transformers(args.model, local_dir, mirror):
                break

        # Strategy 2
        if try_snapshot_download(args.model, local_dir, mirror):
            break

        # Strategy 3
        if try_curl_download(args.model, local_dir, mirror):
            break
    else:
        # Strategy 4: HF cache
        print("\n--- Checking local HuggingFace cache ---")
        if not try_hf_cache_copy(args.model, local_dir):
            print("""
╔══════════════════════════════════════════════════════════════╗
║  All download strategies failed.                             ║
║                                                              ║
║  Try on a machine outside the corporate proxy:               ║
║    python scripts/download_model.py                          ║
║                                                              ║
║  Or use personal hotspot, then copy models/ folder here.    ║
║                                                              ║
║  Alternative model source (no account needed):              ║
║    pip install -q huggingface_hub                            ║
║    huggingface-cli download sentence-transformers/           ║
║      all-MiniLM-L6-v2 --local-dir models/sentence-          ║
║      transformers/all-MiniLM-L6-v2                          ║
╚══════════════════════════════════════════════════════════════╝""")
            sys.exit(1)

    # Verify
    weights_ok = (local_dir / "model.safetensors").exists() or                  (local_dir / "pytorch_model.bin").exists()
    config_ok  = (local_dir / "config.json").exists()

    if weights_ok and config_ok:
        size_mb = sum(f.stat().st_size for f in local_dir.rglob("*") if f.is_file()) // 1024 // 1024
        print(f"""
╔══════════════════════════════════════════════════════════════╗
║  Model downloaded successfully!  ({size_mb}MB)                     ║
║                                                              ║
║  Location: models/sentence-transformers/{args.model:<18}║
║                                                              ║
║  The pipeline will now use this local copy.                  ║
║  Zero network access needed for model inference.             ║
╚══════════════════════════════════════════════════════════════╝""")
    else:
        print("Download appears incomplete — check models/ folder.")
        sys.exit(1)


if __name__ == "__main__":
    main()
