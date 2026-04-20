# BERTopic HR Compliance

> **Seed-guided topic modeling for HR communications intelligence.**
> Surfaces harassment, retaliation, burnout, pay equity, and other compliance risk categories
> from emails and chat logs — with interactive visualization.

![Python](https://img.shields.io/badge/Python-3.9%2B-blue)
![BERTopic](https://img.shields.io/badge/BERTopic-0.16-orange)
![Streamlit](https://img.shields.io/badge/Streamlit-1.35-red)
![License](https://img.shields.io/badge/License-MIT-green)
![Platform](https://img.shields.io/badge/Platform-macOS%20%7C%20Linux-lightgrey)

---

## What this demonstrates

BERTopic normally discovers topics unsupervised. This repo adds **seed guidance**: a SME edits a YAML file to express what they already know to look for, and BERTopic uses those seeds to anchor known categories while still discovering emergent patterns.

The result is a dashboard that lets investigate:

- See where HR risk topics cluster across a corpus
- Compare seed-guided vs. purely discovered topic structures
- Drill into individual documents by topic, channel, confidence, and date
- Edit seed vocabularies live and re-run the model
- Spot co-occurrence patterns (e.g. harassment + retaliation in the same sender thread)

---

## Quick start

```bash
# 1. Clone
git clone https://github.com/your-org/berttopic-hr-compliance.git
cd berttopic-hr-compliance

# 2. Bootstrap (creates .venv, installs all deps, downloads model)
bash scripts/setup.sh

# 3. Activate environment
source .venv/bin/activate

# 4. Run the full pipeline
make pipeline        # generate data → preprocess → run BERTopic

# 5. Launch dashboard
make dashboard       # opens at http://localhost:8501
```

The `scripts/setup.sh` script auto-detects:
- **Apple Silicon (M1–M5)** → installs MPS-compatible PyTorch, arm64 wheels
- **Intel Mac / Linux** → installs CPU PyTorch
- **CUDA GPU** → BERTopic will automatically use it if available

---

## Requirements

| Requirement | Version |
|-------------|---------|
| Python | 3.9, 3.10, 3.11, or 3.12 |
| macOS | 12+ (Apple Silicon or Intel) |
| Linux | Ubuntu 20.04+ / Debian 11+ |
| RAM | 8 GB minimum, 16 GB recommended |
| Disk | ~3 GB (model + deps) |

No GPU required. An Apple M-series chip will use MPS acceleration automatically.

---

## Project structure

```
berttopic-hr-compliance/
│
├── scripts/
│   └── setup.sh              # cross-platform bootstrap
│
├── seeds/
│   └── hr_topics.yaml        # ← edit this to customize topics
│
├── configs/
│   └── model_config.yaml     # UMAP, HDBSCAN, embedding model params
│
├── src/
│   ├── data_gen.py           # synthetic HR communications generator
│   ├── preprocess.py         # cleaning, deduplication, metadata extraction
│   ├── topic_model.py        # BERTopic pipeline (unseeded / seeded / merged)
│   ├── visualize.py          # Plotly visualization functions
│   └── utils.py              # shared helpers
│
├── app/
│   └── dashboard.py          # Streamlit interactive dashboard
│
├── notebooks/
│   └── 01_explore.ipynb      # end-to-end walkthrough notebook
│
├── tests/
│   ├── test_data_gen.py
│   └── test_pipeline.py
│
├── data/                     # auto-created by pipeline
│   ├── raw/
│   └── processed/
│
├── outputs/                  # auto-created: CSVs + HTML plots
├── models/                   # auto-created: saved BERTopic models
│
├── Makefile
├── requirements.txt
└── .gitignore
```

---

## The seed YAML

`seeds/hr_topics.yaml` is the central configuration. Each topic gets a name, a description, and a list of seed phrases. You can edit this file at any time and re-run the pipeline.

```yaml
harassment:
  description: "Sexual or workplace harassment – unwanted contact, hostile environment"
  seeds:
    - harassment
    - hostile work environment
    - inappropriate comment
    - uncomfortable
    - unwanted advances
    - offensive remark

retaliation:
  description: "Adverse action after a complaint or protected activity"
  seeds:
    - retaliation
    - fired after complaint
    - demoted unfairly
    - punished for reporting
    - whistleblower

# ... 7 more topics
```

**How seeds influence the model:** BERTopic's `seed_topic_list` parameter injects your keywords into the c-TF-IDF scoring step. Documents are still clustered via HDBSCAN on sentence embeddings — the seeds don't override clustering, they *label and anchor* discovered clusters to your vocabulary.

---

## Three model modes

| Mode | Description | When to use |
|------|-------------|-------------|
| `unseeded` | Pure BERTopic discovery, no priors | Baseline; see what the model finds independently |
| `seeded` | Seeds injected via `seed_topic_list` | Production; known categories + emergent discovery |
| `merged` | Seeded + near-duplicate clusters merged | Cleaner output; reduces topic fragmentation |

Switch between modes in the dashboard sidebar or run selectively:

```bash
python src/topic_model.py --mode seeded
python src/topic_model.py --mode unseeded
python src/topic_model.py --mode all
```

---

## Dashboard features

Launch with `streamlit run app/dashboard.py` or `make dashboard`.

| Tab | What you see |
|-----|-------------|
| **Topic Map** | 2D UMAP scatter. Each point = one document. Color = topic. Size = confidence. Hover for full text. |
| **Heatmap** | Topics × months. Spot temporal escalation patterns. |
| **Top Words** | c-TF-IDF term weights per topic. Seed words highlighted in orange. |
| **Document Drill-down** | Filter by topic/channel/confidence. Click any row to read the full document. |
| **Analytics** | Seed coverage gauge, documents-per-topic bar chart, topic co-occurrence matrix. |
| **Seed Editor** | Live YAML editor. Add/edit topics and seeds. Click Save then re-run pipeline. |

---

## Synthetic data

`src/data_gen.py` generates realistic (but entirely fictional) HR emails and chat messages using:

- **9 HR risk categories** with 6–8 message templates each
- **Faker** for names, emails, and dates
- **Realistic framing**: emails have greetings/closings, chats have informal prefixes
- **Metadata**: sender role, org unit, channel type, date, day of week
- Configurable volume, noise fraction, and random seed

All data is synthetic. No real individuals, companies, or incidents are referenced.

---

## Customization guide

### Change embedding model

Edit `configs/model_config.yaml`:

```yaml
embedding:
  model_name: "all-mpnet-base-v2"        # higher quality, slower
  # model_name: "paraphrase-multilingual-MiniLM-L12-v2"  # multilingual
```

### Tune clustering granularity

```yaml
hdbscan:
  min_cluster_size: 3    # smaller = more fine-grained topics
  min_samples: 2
```

### Add a custom topic domain

1. Add a new entry to `seeds/hr_topics.yaml`
2. Add message templates to `TOPIC_TEMPLATES` in `src/data_gen.py`
3. Re-run: `make pipeline`

---

## Running tests

```bash
make test
# or
pytest tests/ -v
```

Tests cover data generation, preprocessing, seed loading, and config validation. They run fast without GPU.

---

## Make targets

```
make setup      # bootstrap .venv and install deps
make data       # generate synthetic data
make preprocess # clean + tokenize
make run        # run BERTopic (all modes)
make pipeline   # data + preprocess + run
make dashboard  # launch Streamlit
make notebook   # open Jupyter Lab
make test       # run pytest
make all        # setup + pipeline + dashboard
make clean      # remove generated data and model artifacts
```

---

## Architecture

```
Raw comms (email + chat)
        │
        ▼
  Preprocessor (clean, chunk, dedup, metadata)
        │
        ▼
  SentenceTransformer embeddings (all-MiniLM-L6-v2)
        │
        ├── UMAP (n_components=5 for HDBSCAN)
        │       │
        │       ▼
        │   HDBSCAN clustering
        │
        └── Seed topics (hr_topics.yaml)
                │
                ▼
            c-TF-IDF + KeyBERT representation
                │
                ▼
        BERTopic (unseeded / seeded / merged)
                │
         ┌──────┼──────┐
         ▼      ▼      ▼
      UMAP   Topic   Document
      2D     words   assignments
      scatter heatmap + metadata
         │      │      │
         └──────┴──────┘
                │
                ▼
       Streamlit dashboard
```


---

## Corporate Proxy / Offline Setup

`setup.sh` runs automatically and tries 4 strategies to get the model.
If all fail (e.g. `huggingface.co` is blocked at the network level), use the options below.

### Option A — FASTEST: use a personal hotspot (5 min)

```bash
# Tether to your phone / personal hotspot, then:
source .venv/bin/activate
python scripts/download_model.py

# Back on corporate wifi — everything works from the local models/ folder.
```

### Option B — Run download_model.py on a personal machine

```bash
# On your personal laptop or home machine:
pip install sentence-transformers huggingface_hub
python scripts/download_model.py

# Zip the models/ folder and copy to your work machine:
zip -r model.zip models/
# Unzip at: berttopic-hr-compliance/models/
```

### Option C — hf-mirror.com (often not blocked by corporate proxies)

```bash
source .venv/bin/activate
python scripts/download_model.py --hf-mirror https://hf-mirror.com
```

### Option D — Automatic fix (try first)

`setup.sh` auto-detects common proxy CA bundle locations and sets `REQUESTS_CA_BUNDLE` / `SSL_CERT_FILE`. Run it and check the output line:

```
SSL: Using CA bundle: /path/to/corp-cert.pem   ← good
SSL: SSL verification DISABLED                  ← fallback, still works
```

### Option B — Point to your corporate CA cert manually

```bash
export SSL_CERT_FILE=/path/to/your-corporate-ca-bundle.crt
export REQUESTS_CA_BUNDLE=$SSL_CERT_FILE
bash scripts/setup.sh
```

To find your corporate cert on macOS:
```bash
# ZScaler
ls ~/Library/Application\ Support/Netskope/STAgent/data/
ls /Library/Application\ Support/Cisco/

# Or export from system keychain:
security export -t certs -f pemseq -k /Library/Keychains/System.keychain \
    -o /tmp/corp-ca.pem
export SSL_CERT_FILE=/tmp/corp-ca.pem
```

### Option C — Pre-download the model outside the proxy

On a machine with clean HTTPS access (e.g. home network):
```bash
pip install sentence-transformers
python -c "
from sentence_transformers import SentenceTransformer
model = SentenceTransformer('all-MiniLM-L6-v2')
model.save('all-MiniLM-L6-v2-local')
"
# Copy the folder into the repo
cp -r all-MiniLM-L6-v2-local /path/to/repo/models/sentence-transformers/all-MiniLM-L6-v2
```

Once `models/sentence-transformers/all-MiniLM-L6-v2/config.json` exists, the pipeline uses it **without any network access at all** — SSL issues become irrelevant.

### Option D — Drop a cert bundle in the repo

Create `certs/corp-ca-bundle.crt` in the repo root.  
`utils.py` checks this path automatically and uses it as the CA bundle.

```bash
mkdir certs
cp /path/to/your-corp-cert.pem certs/corp-ca-bundle.crt
```

---

