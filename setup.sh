#!/usr/bin/env bash
# ============================================================
#  berttopic-hr-compliance  —  environment bootstrap
#  Works on: Apple Silicon (M1/M2/M3/M4/M5), Intel Mac, Linux x86_64
# ============================================================
set -euo pipefail

PYTHON_MIN="3.9"
VENV_DIR=".venv"
REQ_FILE="requirements.txt"

# ── colour helpers ───────────────────────────────────────────
RED='\033[0;31m'; GREEN='\033[0;32m'; YELLOW='\033[1;33m'
CYAN='\033[0;36m'; BOLD='\033[1m'; RESET='\033[0m'
info()    { echo -e "${CYAN}[info]${RESET}  $*"; }
success() { echo -e "${GREEN}[ok]${RESET}    $*"; }
warn()    { echo -e "${YELLOW}[warn]${RESET}  $*"; }
die()     { echo -e "${RED}[error]${RESET} $*" >&2; exit 1; }

# ── detect architecture ──────────────────────────────────────
ARCH=$(uname -m)
OS=$(uname -s)
info "Detected OS=${OS}  ARCH=${ARCH}"

# ── find a suitable python ───────────────────────────────────
find_python() {
    for cmd in python3.11 python3.10 python3.9 python3 python; do
        if command -v "$cmd" &>/dev/null; then
            ver=$("$cmd" -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')")
            major=${ver%%.*}; minor=${ver##*.}
            if [ "$major" -ge 3 ] && [ "$minor" -ge 9 ]; then
                echo "$cmd"; return 0
            fi
        fi
    done
    return 1
}

PYTHON=$(find_python) || die "Python >= ${PYTHON_MIN} not found. Install via 'brew install python@3.11' or https://python.org"
success "Using Python: $(command -v $PYTHON)  ($(${PYTHON} --version))"

# ── create / reuse virtualenv ────────────────────────────────
if [ -d "$VENV_DIR" ]; then
    warn "Existing .venv found — skipping creation (delete it to rebuild)"
else
    info "Creating virtualenv in ${VENV_DIR} ..."
    "$PYTHON" -m venv "$VENV_DIR"
    success "Virtualenv created"
fi

# shellcheck disable=SC1091
source "${VENV_DIR}/bin/activate"

# ── upgrade pip / wheel ──────────────────────────────────────
info "Upgrading pip, wheel, setuptools ..."
pip install --quiet --upgrade pip wheel setuptools

# ── Apple Silicon: pre-install numpy/scipy wheels ────────────
if [ "$OS" = "Darwin" ] && [ "$ARCH" = "arm64" ]; then
    info "Apple Silicon detected — installing numpy/scipy with native arm64 wheels ..."
    pip install --quiet numpy scipy
fi

# ── main install ─────────────────────────────────────────────
info "Installing requirements (this takes ~2-3 min first time) ..."
pip install --quiet -r "$REQ_FILE"

# ── download NLTK data ───────────────────────────────────────
info "Downloading NLTK stopwords ..."
python -c "import nltk; nltk.download('stopwords', quiet=True); nltk.download('punkt', quiet=True)"

# ── generate synthetic data ──────────────────────────────────
info "Generating synthetic HR communications dataset ..."
python src/data_gen.py

success "============================================"
success "  Setup complete!"
success "  Activate env:   source .venv/bin/activate"
success "  Run dashboard:  streamlit run app/dashboard.py"
success "  Run notebook:   jupyter lab notebooks/"
success "============================================"
