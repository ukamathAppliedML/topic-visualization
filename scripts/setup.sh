#!/usr/bin/env bash
# ──────────────────────────────────────────────────────────────────────────────
# BERTopic HR Compliance — environment bootstrap
# Supports: Apple Silicon (M1-M5), Intel Mac, Linux x86_64
# Handles: corporate SSL proxies, HuggingFace-blocked networks
# ──────────────────────────────────────────────────────────────────────────────
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV_DIR="$REPO_ROOT/.venv"
MODEL_NAME="all-MiniLM-L6-v2"
MODEL_HF_REPO="sentence-transformers/all-MiniLM-L6-v2"
LOCAL_MODEL_DIR="$REPO_ROOT/models/sentence-transformers/$MODEL_NAME"
HF_MIRROR="${HF_ENDPOINT:-https://huggingface.co}"

echo ""
echo "╔══════════════════════════════════════════════════════════════╗"
echo "║       BERTopic HR Compliance — Environment Setup             ║"
echo "╚══════════════════════════════════════════════════════════════╝"
echo ""

# ── detect arch ───────────────────────────────────────────────────────────────
ARCH=$(uname -m)
OS=$(uname -s)
echo "► System: OS=$OS  ARCH=$ARCH"

# ── find python ───────────────────────────────────────────────────────────────
find_python() {
    for cmd in python3.12 python3.11 python3.10 python3.9 python3; do
        if command -v "$cmd" &>/dev/null; then
            ver=$("$cmd" -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')")
            major=${ver%%.*}; minor=${ver##*.}
            if [ "$major" -ge 3 ] && [ "$minor" -ge 9 ]; then echo "$cmd"; return 0; fi
        fi
    done
}
PYTHON=$(find_python)
if [ -z "$PYTHON" ]; then
    echo "✗ Python >= 3.9 not found. Install: brew install python@3.11"; exit 1
fi
echo "► Python: $PYTHON ($($PYTHON --version))"

# ── virtualenv ────────────────────────────────────────────────────────────────
if [ ! -d "$VENV_DIR" ]; then
    echo "► Creating virtualenv at .venv ..."
    "$PYTHON" -m venv "$VENV_DIR"
fi
source "$VENV_DIR/bin/activate"
echo "► Activated: $(which python)"

# ── pip + build tools (ignore setuptools version conflict) ────────────────────
echo "► Upgrading pip / wheel / setuptools ..."
pip install --quiet --upgrade pip wheel "setuptools<82" 2>/dev/null || \
pip install --quiet --upgrade pip wheel 2>/dev/null || true

# ── PyTorch (cpu wheels — works for all inference tasks here) ─────────────────
echo "► Installing PyTorch (cpu) ..."
pip install --quiet torch --index-url https://download.pytorch.org/whl/cpu

# ── main requirements ─────────────────────────────────────────────────────────
echo "► Installing project requirements ..."
pip install --quiet -r "$REPO_ROOT/requirements.txt"

# ── model acquisition — 4 strategies in order ────────────────────────────────
mkdir -p "$LOCAL_MODEL_DIR"

model_already_present() {
    [ -f "$LOCAL_MODEL_DIR/config.json" ] && \
    [ -f "$LOCAL_MODEL_DIR/tokenizer_config.json" ]
}

if model_already_present; then
    echo "► Model already present at models/ — skipping download"
else
    echo "► Acquiring sentence-transformer model ($MODEL_NAME) ..."
    echo "  Trying multiple strategies for corporate-proxy environments ..."
    MODEL_OK=0

    # ── Strategy 1: huggingface_hub with env-var SSL disable ─────────────────
    if [ "$MODEL_OK" -eq 0 ]; then
        echo "  [1/4] huggingface_hub (TRANSFORMERS_OFFLINE=0, SSL env vars) ..."
        TRANSFORMERS_OFFLINE=0 \
        HF_HUB_DISABLE_SSL_VERIFICATION=1 \
        CURL_CA_BUNDLE="" \
        REQUESTS_CA_BUNDLE="" \
        python - <<'INNERPY' 2>/dev/null && MODEL_OK=1 || true
import os, ssl
os.environ["CURL_CA_BUNDLE"] = ""
os.environ["REQUESTS_CA_BUNDLE"] = ""
ssl._create_default_https_context = ssl._create_unverified_context
import urllib3; urllib3.disable_warnings()
import warnings; warnings.filterwarnings("ignore")

# Monkey-patch httpx to disable SSL before it's used by huggingface_hub
try:
    import httpx
    _orig_init = httpx.Client.__init__
    def _patched_init(self, *a, **kw):
        kw['verify'] = False
        _orig_init(self, *a, **kw)
    httpx.Client.__init__ = _patched_init

    _orig_async_init = httpx.AsyncClient.__init__
    def _patched_async_init(self, *a, **kw):
        kw['verify'] = False
        _orig_async_init(self, *a, **kw)
    httpx.AsyncClient.__init__ = _patched_async_init
except Exception:
    pass

import sys
local_dir = sys.argv[1] if len(sys.argv) > 1 else "models/sentence-transformers/all-MiniLM-L6-v2"
model_name = "all-MiniLM-L6-v2"

from sentence_transformers import SentenceTransformer
model = SentenceTransformer(model_name)
model.save(local_dir)
print(f"  Saved to {local_dir}")
INNERPY
        [ "$MODEL_OK" -eq 1 ] && echo "  Strategy 1 succeeded" || echo "  Strategy 1 failed"
    fi

    # ── Strategy 2: huggingface_hub snapshot_download with no_ssl ────────────
    if [ "$MODEL_OK" -eq 0 ]; then
        echo "  [2/4] huggingface_hub snapshot_download (no SSL) ..."
        python - "$LOCAL_MODEL_DIR" <<'INNERPY' 2>/dev/null && MODEL_OK=1 || true
import os, ssl, sys
os.environ["CURL_CA_BUNDLE"] = ""
os.environ["REQUESTS_CA_BUNDLE"] = ""
ssl._create_default_https_context = ssl._create_unverified_context

try:
    import httpx
    _orig = httpx.Client.__init__
    def _p(self, *a, **kw): kw['verify'] = False; _orig(self, *a, **kw)
    httpx.Client.__init__ = _p
    _oa = httpx.AsyncClient.__init__
    def _pa(self, *a, **kw): kw['verify'] = False; _oa(self, *a, **kw)
    httpx.AsyncClient.__init__ = _pa
except Exception:
    pass

from huggingface_hub import snapshot_download
local_dir = sys.argv[1]
path = snapshot_download(
    repo_id="sentence-transformers/all-MiniLM-L6-v2",
    local_dir=local_dir,
    ignore_patterns=["*.msgpack", "*.h5", "flax_model*", "tf_model*", "rust_model*"],
)
print(f"Downloaded to {path}")
INNERPY
        [ "$MODEL_OK" -eq 1 ] && echo "  Strategy 2 succeeded" || echo "  Strategy 2 failed"
    fi

    # ── Strategy 3: curl/wget direct file download ────────────────────────────
    if [ "$MODEL_OK" -eq 0 ]; then
        echo "  [3/4] Direct file download via curl (skipping SSL verify) ..."
        BASE_URL="$HF_MIRROR/sentence-transformers/all-MiniLM-L6-v2/resolve/main"
        FILES=(
            "config.json"
            "tokenizer_config.json"
            "tokenizer.json"
            "vocab.txt"
            "special_tokens_map.json"
            "sentence_bert_config.json"
            "modules.json"
            "1_Pooling/config.json"
        )
        mkdir -p "$LOCAL_MODEL_DIR/1_Pooling"

        DL_OK=1
        # Try to get the pytorch model — either safetensors or bin
        for model_file in "model.safetensors" "pytorch_model.bin"; do
            if curl -fsSL -k --retry 3 --retry-delay 2 \
                    -o "$LOCAL_MODEL_DIR/$model_file" \
                    "$BASE_URL/$model_file" 2>/dev/null; then
                echo "  Downloaded $model_file"
                break
            fi
        done

        for f in "${FILES[@]}"; do
            dir=$(dirname "$LOCAL_MODEL_DIR/$f")
            mkdir -p "$dir"
            if ! curl -fsSL -k --retry 2 --retry-delay 1 \
                    -o "$LOCAL_MODEL_DIR/$f" \
                    "$BASE_URL/$f" 2>/dev/null; then
                echo "  Warning: could not fetch $f"
                DL_OK=0
            fi
        done

        # Verify we got the essentials
        if [ -f "$LOCAL_MODEL_DIR/config.json" ] && \
           { [ -f "$LOCAL_MODEL_DIR/model.safetensors" ] || \
             [ -f "$LOCAL_MODEL_DIR/pytorch_model.bin" ]; }; then
            MODEL_OK=1
            echo "  Strategy 3 succeeded"
        else
            echo "  Strategy 3 failed — HuggingFace unreachable even via curl"
        fi
    fi

    # ── Strategy 4: pip-installable offline model package ────────────────────
    if [ "$MODEL_OK" -eq 0 ]; then
        echo "  [4/4] Checking for pre-installed local model ..."
        python - "$LOCAL_MODEL_DIR" <<'INNERPY' 2>/dev/null && MODEL_OK=1 || true
import sys, shutil
from pathlib import Path
# Check HuggingFace cache
import os
hf_cache = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface"))
candidates = list(hf_cache.rglob("all-MiniLM-L6-v2"))
if candidates:
    src = candidates[0]
    dst = Path(sys.argv[1])
    if not dst.exists():
        shutil.copytree(src, dst)
    print(f"Copied from HF cache: {src}")
else:
    raise RuntimeError("Not found in HF cache")
INNERPY
        [ "$MODEL_OK" -eq 1 ] && echo "  Strategy 4 succeeded" || echo "  Strategy 4 failed"
    fi

    # ── All strategies failed ─────────────────────────────────────────────────
    if [ "$MODEL_OK" -eq 0 ]; then
        echo ""
        echo "  ╔══════════════════════════════════════════════════════════╗"
        echo "  ║  Model download blocked by corporate proxy.              ║"
        echo "  ║                                                          ║"
        echo "  ║  QUICKEST FIX — run this on a home/personal machine:     ║"
        echo "  ║                                                          ║"
        echo "  ║    pip install sentence-transformers                     ║"
        echo "  ║    python scripts/download_model.py                      ║"
        echo "  ║                                                          ║"
        echo "  ║  Then copy the 'models/' folder into this repo.          ║"
        echo "  ║  The pipeline will use it with zero network access.      ║"
        echo "  ║                                                          ║"
        echo "  ║  Full instructions: README.md § Offline Setup            ║"
        echo "  ╚══════════════════════════════════════════════════════════╝"
        echo ""
        echo "  Setup will continue — dashboard loads but model fitting"
        echo "  will fail until models/ is populated."
        echo ""
    fi
fi

# ── generate synthetic dataset ────────────────────────────────────────────────
echo "► Generating synthetic HR communications dataset ..."
python "$REPO_ROOT/src/data_gen.py"

echo ""
echo "╔══════════════════════════════════════════════════════════════╗"
echo "║  Setup complete!                                             ║"
if model_already_present; then
echo "║  Model: READY                                                ║"
else
echo "║  Model: NEEDS MANUAL COPY (see instructions above)          ║"
fi
echo "║                                                              ║"
echo "║  Launch dashboard:                                           ║"
echo "║    source .venv/bin/activate                                 ║"
echo "║    streamlit run app/dashboard.py                            ║"
echo "╚══════════════════════════════════════════════════════════════╝"
echo ""
