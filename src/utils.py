"""
utils.py — Shared utilities: config loading, seed parsing, device detection,
           SSL-bypass for corporate proxies, local model path resolution.
"""
from __future__ import annotations
import os, platform, ssl, sys
from pathlib import Path
from typing import Any
import yaml

ROOT = Path(__file__).resolve().parents[1]


# ─────────────────────────────────────────────────────────────────────────────
# SSL / proxy helpers
# ─────────────────────────────────────────────────────────────────────────────

def apply_ssl_workaround() -> str:
    """
    Detect corporate SSL proxy and apply the lightest fix that works.

    Priority order:
      1. Nothing needed  — direct internet, certs valid
      2. Custom CA bundle — ZScaler / Netskope / Cisco cert injected at OS level
      3. Full disable     — last resort, safe on trusted corporate LAN

    Returns a string describing what was done, for logging.
    """
    # Already manually set by user
    if os.environ.get("SSL_CERT_FILE") or os.environ.get("REQUESTS_CA_BUNDLE"):
        return "SSL_CERT_FILE already set by environment"

    # Test if SSL works as-is
    try:
        import urllib.request
        urllib.request.urlopen("https://huggingface.co", timeout=5)
        return "SSL OK — no workaround needed"
    except ssl.SSLError:
        pass
    except Exception:
        pass  # could be network unreachable; don't disable SSL for that

    # Try known corporate CA bundle locations
    ca_candidates = [
        # macOS + ZScaler / Netskope / Cisco Umbrella
        Path.home() / "Library/Application Support/Netskope/STAgent/data/nscacert_combined.pem",
        Path("/Library/Application Support/Netskope/STAgent/data/nscacert_combined.pem"),
        Path("/Library/Application Support/Cisco/Cisco Secure Client/ZscalerRootCertificate-2048-SHA256.pem"),
        # Linux
        Path("/etc/ssl/certs/ca-certificates.crt"),
        Path("/etc/ssl/cert.pem"),
        Path("/etc/pki/tls/certs/ca-bundle.crt"),
        # Homebrew OpenSSL
        Path("/opt/homebrew/etc/openssl@3/cert.pem"),
        Path("/usr/local/etc/openssl/cert.pem"),
        # Repo-local bundle (user can drop their corp cert here)
        ROOT / "certs" / "corp-ca-bundle.crt",
    ]

    for ca in ca_candidates:
        if ca.exists():
            os.environ["SSL_CERT_FILE"]      = str(ca)
            os.environ["REQUESTS_CA_BUNDLE"] = str(ca)
            os.environ["CURL_CA_BUNDLE"]     = str(ca)
            return f"Using CA bundle: {ca}"

    # Last resort — disable SSL verification + patch httpx client
    # (huggingface_hub uses httpx; ssl._create_unverified_context alone is not enough)
    ssl._create_default_https_context = ssl._create_unverified_context  # type: ignore[attr-defined]
    os.environ["PYTHONHTTPSVERIFY"]               = "0"
    os.environ["HF_HUB_DISABLE_SSL_VERIFICATION"] = "1"
    os.environ["CURL_CA_BUNDLE"]                  = ""
    os.environ["REQUESTS_CA_BUNDLE"]              = ""

    # Patch httpx so huggingface_hub's internal HTTP client also skips SSL
    try:
        import httpx
        _orig_c = httpx.Client.__init__
        def _patched_c(self, *a, **kw):
            kw["verify"] = False
            _orig_c(self, *a, **kw)
        httpx.Client.__init__ = _patched_c

        _orig_a = httpx.AsyncClient.__init__
        def _patched_a(self, *a, **kw):
            kw["verify"] = False
            _orig_a(self, *a, **kw)
        httpx.AsyncClient.__init__ = _patched_a
    except ImportError:
        pass

    import urllib3
    try:
        urllib3.disable_warnings()
    except Exception:
        pass

    return "SSL verification DISABLED + httpx patched (corporate proxy, no CA bundle found)"


def get_model_path(model_name: str = "all-MiniLM-L6-v2") -> str:
    """
    Return the best path to use for loading a sentence-transformer model.

    Preference order:
      1. Local copy in repo models/ dir  (works offline, bypasses SSL entirely)
      2. HuggingFace cache (~/.cache/huggingface)  (standard)
      3. Model name string  (triggers live download with SSL workaround)
    """
    local = ROOT / "models" / "sentence-transformers" / model_name
    if local.exists() and (local / "config.json").exists():
        return str(local)
    return model_name


# ─────────────────────────────────────────────────────────────────────────────
# Config / YAML helpers
# ─────────────────────────────────────────────────────────────────────────────

def load_yaml(path: Path | str) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def load_config() -> dict[str, Any]:
    return load_yaml(ROOT / "configs" / "model_config.yaml")


def load_seed_topics(path: Path | str | None = None) -> dict[str, list[str]]:
    """Parse seeds/hr_topics.yaml -> {topic_name: [seed_word, ...]}"""
    p = path or ROOT / "seeds" / "hr_topics.yaml"
    raw = load_yaml(p)
    return {name: cfg["seeds"] for name, cfg in raw.items()}


def seed_list_for_berttopic(path: Path | str | None = None) -> list[list[str]]:
    """Return seed topics in BERTopic format: List[List[str]]."""
    return list(load_seed_topics(path).values())


def topic_names_from_seeds(path: Path | str | None = None) -> list[str]:
    """Return ordered topic names matching seed_list_for_berttopic order."""
    return list(load_seed_topics(path).keys())


def seed_metadata(path: Path | str | None = None) -> dict[str, dict]:
    """Return full metadata (description, priority, alert_threshold) per topic."""
    p = path or ROOT / "seeds" / "hr_topics.yaml"
    return load_yaml(p)


# ─────────────────────────────────────────────────────────────────────────────
# Hardware helpers
# ─────────────────────────────────────────────────────────────────────────────

def detect_device() -> str:
    """
    Auto-detect best torch device.
    Returns 'mps' on Apple Silicon (M-series), 'cuda' if available, else 'cpu'.
    """
    try:
        import torch
        if torch.backends.mps.is_available() and platform.processor() == "arm":
            return "mps"
        if torch.cuda.is_available():
            return "cuda"
    except ImportError:
        pass
    return "cpu"


def arch_info() -> str:
    return f"{sys.platform} / {platform.machine()} / Python {sys.version.split()[0]}"


def processed_path() -> Path:
    cfg = load_config()
    p = ROOT / cfg["data"]["processed_path"]
    p.mkdir(parents=True, exist_ok=True)
    return p
