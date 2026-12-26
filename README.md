# FinGuard AI — Real-Time Fraud Detection System

An end-to-end fraud detection project built on the **Kaggle IEEE-CIS Fraud Detection** dataset (no synthetic fraud data). Every metric below comes directly from real code runs saved in `artifacts/`.

---

## Architecture

```mermaid
flowchart LR
    subgraph P1["Phase 1: Core ML (Offline)"]
        CSV["IEEE-CIS CSVs<br/>(590,540 rows)"] --> FE["Past-Only Features<br/>(card1_addr1 proxy)"]
        FE --> SPLIT["Time Split<br/>70 / 15 / 15"]
        SPLIT --> LR["Logistic Regression<br/>(Baseline)"]
        SPLIT --> XGB["XGBoost<br/>(994 trees, thr=0.34)"]
        XGB --> SHAP["SHAP TreeExplainer<br/>(anonymised tags)"]
    end

    subgraph P2["Phase 2: Real-Time Pipeline (Docker Compose)"]
        PROD["Producer<br/>(no isFraud)"] --> KAFKA["Kafka (KRaft)<br/>transactions.raw"]
        KAFKA --> CONS["Consumer Worker"]
        CONS -->|"POST /score"| API["FastAPI Scoring API<br/>(OnlineProxyState)"]
        API --> PG["PostgreSQL<br/>(no label column)"]
        API --> UI["Streamlit Dashboard<br/>(Alerts + Feedback)"]
    end

    subgraph P3["Phase 3: Investigator Agent"]
        AGENT["Gemini Tool-Calling Agent<br/>(gemini-3.5-flash-lite)"]
        T1["get_earlier_transactions"]
        T2["get_shap_reasons"]
        T3["search_fraud_rules<br/>(ChromaDB + TF-IDF)"]
        AGENT --> T1
        AGENT --> T2
        AGENT --> T3
        AGENT --> NOTE["Structured Case Note<br/>(decision + evidence)"]
    end

    XGB --> API
    SHAP --> API
    XGB --> AGENT
```

---

## Tech Stack

- **Phase 1 (Core ML):** Python, pandas, NumPy, scikit-learn, XGBoost, SHAP, pytest, Git
- **Phase 2 (Real-time):** Kafka (KRaft), FastAPI, PostgreSQL, Streamlit, Docker Compose
- **Phase 3 (Investigator Agent):** Gemini API (`google-genai` tool calling), ChromaDB (local TF-IDF embeddings)
- **Phase 4 (Monitoring & Drift):** PSI drift checks (`src/drift.py`), Prometheus (`/metrics`), Grafana dashboard (`monitoring/`)

---

## Repository Structure

```text
finguard-ai/
├── data/
│   ├── fraud_rules.json           # 10 curated investigation rules for Phase 3 RAG
│   └── raw/                       # Git-ignored Kaggle CSVs
├── sql/
│   └── init.sql                   # PostgreSQL schema (no isFraud column)
├── src/
│   ├── config.py                  # Paths, split ratios, costs ($200 FN / $10 FP)
│   ├── data.py                    # Loading, EDA, train-only filtering, time split
│   ├── features.py                # Past-only velocity/spend features + FrequencyEncoder
│   ├── explain.py                 # SHAP wrapper with explicit anonymised-feature tags
│   ├── train.py                   # LogReg baseline, XGBoost, threshold sweep, test eval
│   ├── rules_rag.py               # ChromaDB + scikit-learn TF-IDF retriever
│   ├── agent_tools.py             # 3 label-free agent tools + anti-label guards
│   └── investigator.py            # Gemini tool-calling loop, CaseNote schema, 429 retry
├── services/
│   ├── features_online.py         # OnlineProxyState (matches Phase 1 offline math)
│   ├── db.py                      # psycopg2 PostgreSQL repository
│   ├── api/main.py                # FastAPI scoring, alerts, feedback, history, stats
│   ├── producer.py                # Test-split Kafka producer (strips isFraud)
│   ├── consumer.py                # Kafka consumer calling FastAPI /score
│   └── dashboard/app.py           # Streamlit analyst UI
├── scripts/
│   ├── explore.py                 # Real dataset EDA summary
│   ├── benchmark_phase2.py        # Latency & TPS benchmark (inprocess / direct / stats)
│   └── eval_phase3.py             # 50-case Gemini vs. XGBoost evaluation
├── tests/
│   ├── test_pipeline.py           # Phase 1 unit & leakage tests
│   ├── test_phase2.py             # Online parity, label stripping, FastAPI tests
│   └── test_phase3.py             # Label guard, history, SHAP, mock tool-loop tests
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
├── requirements-phase2.txt
└── requirements-phase3.txt
```

---

## Setup & How to Run

### 1. Download the dataset
Download **only** `train_transaction.csv` and `train_identity.csv` from Kaggle's [IEEE-CIS Fraud Detection](https://www.kaggle.com/c/ieee-fraud-detection/data) competition (Kaggle's `test_*.csv` files have no `isFraud` labels) and place them in:

```text
data/raw/train_transaction.csv
data/raw/train_identity.csv
```

### 2. Run unit tests (Phases 1–3)
```powershell
pip install -r requirements.txt -r requirements-phase3.txt
pytest -v
```

### 3. Phase 1: Explore & Train
```powershell
python -m scripts.explore
python -u -m src.train
```
Outputs saved to `artifacts/`: `xgb_model.json`, `freq_encoder.json`, `feature_metadata.json`, `metrics.json`, `threshold_curve.csv`, `pr_curve.csv`, `shap_global.csv`, `shap_examples.json`.

### 4. Phase 2: Real-Time System (Docker Compose)
Requires Docker Desktop running:
```powershell
docker compose up --build -d
docker compose --profile replay run --rm producer --bootstrap-servers kafka:9092 --limit 1000 --rate 0
python -m scripts.benchmark_phase2 --mode stats --api-url http://localhost:8000
```
- Streamlit dashboard: `http://localhost:8501`
- FastAPI docs: `http://localhost:8000/docs`

In-process scoring benchmark (no Docker required):
```powershell
python -m scripts.benchmark_phase2 --mode inprocess --limit 500
```

### 5. Phase 3: Investigator Agent (50-case evaluation)
```powershell
$env:GEMINI_API_KEY="your-key-here"
python -m scripts.eval_phase3 --n-cases 50
```
Results saved to `artifacts/phase3_eval.json`.

---

## Real Results

### Test Suite
- `pytest -v`: **`23 passed, 2 warnings in 26.72s`** (includes Phase 1 future-leakage & tie tests, Phase 2 online-parity & `isFraud`-stripping tests, Phase 3 label-guard & mock Gemini tool-calling tests, and Phase 4 PSI drift & Prometheus `/metrics` tests).

### Phase 1: Core ML (`artifacts/metrics.json`)
- **Dataset:** `590,540` rows, `434` columns, `0` duplicate `TransactionID`s, `182.0` days span, **`3.499%` fraud rate** (`20,663` fraud / `569,877` legit), `24.42%` identity coverage.
- **Features kept:** `430` (`401` numeric, `29` categorical; `13` dropped using train-only rules).
- **Chronological split (`TransactionDT`):**
  - `train`: `413,378` rows (`DT=[86400, 10437996]`), fraud `3.517%`
  - `val`: `88,581` rows (`DT=[10438003, 13151840]`), fraud `3.434%`
  - `test`: `88,581` rows (`DT=[13151880, 15811131]`), fraud `3.480%`
- **Business cost used for threshold tuning (validation only):** Missed fraud (FN) = **\$200**, False alarm (FP) = **\$10** (20:1 ratio).

| Split | Model | Threshold | Precision | Recall | F1 | PR-AUC | TP / FP / FN / TN | Total Cost |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Validation | Logistic Regression | `0.50` | `0.1424` | `0.7035` | `0.2369` | `0.3981` | `2,140 / 12,885 / 902 / 72,654` | \$309,250 |
| Validation | Logistic Regression | `0.51` *(cost-opt)* | `0.1471` | `0.6976` | `0.2430` | `0.3981` | `2,122 / 12,299 / 920 / 73,240` | \$306,990 |
| Validation | XGBoost | `0.50` | `0.3643` | `0.6492` | `0.4667` | `0.5649` | `1,975 / 3,446 / 1,067 / 82,093` | \$247,860 |
| Validation | XGBoost | `0.34` *(cost-opt)* | `0.2326` | `0.7518` | `0.3553` | `0.5649` | `2,287 / 7,544 / 755 / 77,995` | \$226,440 |
| **Test (once)** | **XGBoost** | **`0.34` *(locked)*** | **`0.2088`** | **`0.7233`** | **`0.3241`** | **`0.5187`** | **`2,230 / 8,450 / 853 / 77,048`** | **\$255,100** |

- **Temporal drift observed:** PR-AUC dropped from **`0.5649`** (validation) to **`0.5187`** (test) — `-0.0462`.
- **SHAP top 5 global drivers** (2,000 validation rows): `C13` (`0.3459`, anonymised), `TransactionAmt` (`0.2341`, interpretable), `C1` (`0.2133`, anonymised), `card6` (`0.2070`, anonymised), `card1` (`0.1943`, anonymised). Overall, **17 of the top 20** drivers are anonymised IEEE-CIS columns; the 3 interpretable ones are `TransactionAmt` (#2), `P_emaildomain` (#11), and engineered `tx_count_prior` (#16).

### Phase 2: Real-Time Benchmark (`artifacts/phase2_benchmark_inprocess.json`)
- Measured on `500` real held-out test rows via FastAPI `TestClient` + XGBoost (`994` trees) + online features + SHAP on alerts **without** Kafka/PostgreSQL (Docker Desktop was stopped during verification):
  - Alerts raised: `56` (**`11.2%`** alert rate)
  - Throughput: **`11.76 tx/s`** (`42.51 s` total)
  - Server latency: mean `75.57 ms` · **p50 `68.42 ms`** · **p95 `133.03 ms`** · **p99 `138.55 ms`**
  - Client latency: mean `84.51 ms` · **p50 `77.29 ms`** · **p95 `141.70 ms`** · **p99 `148.80 ms`**
- `docker compose -f docker-compose.yml config --quiet` passed (`Docker Compose v5.5.1`). End-to-end Kafka + PostgreSQL + Streamlit throughput has **not** yet been measured because Docker Desktop was stopped.

### Phase 3: Investigator Agent vs. XGBoost (`artifacts/phase3_eval.json`)
Evaluated on **50 real held-out test cases** (`25` fraud + `25` genuine) using **`gemini-3.5-flash-lite`** with `isFraud` withheld until post-hoc grading:

| Metric | XGBoost Alone (`thr=0.34`) | Gemini Investigator Agent |
| :--- | :---: | :---: |
| **Accuracy** | **`0.84`** | `0.76` |
| **Precision** | `0.9048` | **`1.0000`** |
| **Recall** | **`0.76`** | `0.52` |
| **F1** | **`0.8261`** | `0.6842` |
| **TP / FP / FN / TN** | `19 / 2 / 6 / 23` | `13 / 0 / 12 / 25` |
| **Total Cost (`$200` FN / `$10` FP)** | **`\$1,220.00`** | `\$2,400.00` |

- **Disagreements:** `8` total (all `model = 1 → agent = 0`): **2 fixed** (`3518129`, `3550837`) and **6 broken** (`3518388`, `3538922`, `3535915`, `3537447`, `3544455`, `3563356` — all true fraud).
- **Both missed:** `6` low-scoring fraud cases (`prob = 0.041–0.246`).
- **Speed & tokens:** **`5.298 s`** average API latency per case (`706.44 s` total wall time including `9s` free-tier rate-limit pauses); **`144,889` input tokens** + **`15,325` output tokens**. Dollar cost is recorded as `null` because `gemini-3.5-flash-lite` pricing was not hardcoded.
- **Key lesson:** The agent over-applied `RULE-008` to override borderline XGBoost scores (`0.446–0.619`) whenever top SHAP signals were anonymised and `tx_count_1h = 0`, nearly doubling cost (`$1,220 → $2,400`). In production, **XGBoost should stay the cost-calibrated decision gate**, while the LLM agent acts as an **analyst co-pilot** summarizing history, SHAP drivers, and policy context.

### Phase 4: Drift Checks, Prometheus & Grafana (`artifacts/phase4_drift.json`)
- Checked **18 features** (including `fraud_prob` and top SHAP drivers) with **Population Stability Index (PSI)** across `train → val` and `train → test`:
  - **`tx_count_prior`:** `0.2144` (`moderate_drift`) on val → **`0.2964` (`significant_drift`)** on test (expected because it is an unbounded cumulative count that grows monotonically over time).
  - **17 of 18 features stable (`PSI < 0.10`):** including `tx_count_1h` (`0.00036`), `tx_count_24h` (`0.00037`), `TransactionAmt` (`0.0048`), `C13` (`0.0248`), `D1` (`0.0225`), and `fraud_prob` (`0.0085`).
- Mean predicted fraud probability stayed stable: `train = 0.14532`, `val = 0.13701`, `test = 0.14239`.
- Prometheus (`http://localhost:9090`) scrapes FastAPI `GET /metrics`; Grafana (`http://localhost:3000`, default login `admin`/`admin`) loads a provisioned dashboard with throughput, p50/p95 latency, avg fraud probability, and PSI drift bars. (Live Docker scraping requires starting Docker Desktop.)

---

## Limitations

1. **No customer ID:** `card1_addr1` is a proxy that can falsely merge unrelated customers sharing a large bank BIN and billing area (observed directly in test example `TransactionID = 3526464` with `tx_count_24h = 193`, and on `3537447` where `tx_count_24h = 53` misled the LLM agent) or falsely split one traveling user.
2. **Anonymised features:** 17 of the top 20 SHAP drivers (`V*`, `C*`, `D*`, `M*`, `card*`, `addr*`, `id_*`) have undisclosed real-world meanings, limiting human interpretability.
3. **Fixed FN cost (`$200`):** treats missing a `$15` fraud the same as missing a `$2,000` fraud (an amount-weighted FN cost would be more realistic).
4. **No real calendar date:** `TransactionDT` is relative seconds from an unknown start date, so holidays and paydays are invisible.
5. **Single-row CPU latency (`68.42 ms` p50):** building a 1-row `pandas.DataFrame` and scoring `994` XGBoost trees per request limits single-process throughput to `11.76 tx/s`.
6. **End-to-end Docker benchmark pending:** Kafka/PostgreSQL/Streamlit are built and config-validated, but live containerized TPS/latency requires starting Docker Desktop.
7. **Cold-start online state:** on API restart without replaying prior history, `OnlineProxyState` begins empty (`tx_count_prior = 0`).
8. **ChromaDB embedder:** uses scikit-learn TF-IDF embeddings instead of `ONNXMiniLM_L6_V2` to avoid a `tokenizers` incompatibility (`enable_truncation` removed) on Python 3.13.
9. **LLM over-conservatism:** the Gemini investigator achieved `100%` precision at the expense of recall (`0.52`), making it unsuitable to override the XGBoost alert gate directly without further prompt/rule calibration.
10. **Unbounded `tx_count_prior` drift:** because `tx_count_prior` counts all prior transactions since day 1, its distribution shifts over time (`PSI = 0.2964` train vs. test). Fixed-window counts (`tx_count_1h`, `tx_count_24h`) remained stable (`PSI < 0.0004`).
