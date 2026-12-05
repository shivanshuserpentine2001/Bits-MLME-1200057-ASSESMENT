# Mini Production ML System: Credit-Card Fraud Detection

Repository: https://github.com/shivanshuserpentine2001/Bits-MLME-1200057-ASSESMENT

An end-to-end fraud detection system built as a production service rather than a
notebook. It covers leak-free temporal splitting, a leakage-safe preprocessing
pipeline, a LightGBM model benchmarked against a logistic-regression baseline, a
FastAPI scoring service with schema validation, a batch scoring CLI, empirical
latency and throughput profiling, and a drift-monitoring and fallback plan.

Dataset: the ULB Credit Card Fraud dataset (284,807 transactions, 492 frauds,
0.17 percent prevalence). Features are `Time`, `V1..V28` (anonymised PCA
components) and `Amount`; the target is `Class`.

## Repository layout

```
mini-production-ml-system/
  README.md                 # this file
  requirements.txt          # pinned production and training dependencies
  data/                     # dataset directory (creditcard.csv fetched, not committed)
    unseen_sample.csv       # 2,000-row sample for the batch demo
  artifacts/                # serialized model, preprocessor, drift reference, figures
    model.joblib
    reference_stats.json
    metrics.json
    figures/
  src/
    data_pipeline.py        # ingestion, schema check, cleaning, leak-free temporal split
    train.py                # fit pipeline + models, tune threshold, export bundle
    evaluate.py             # metrics, confusion matrix, PR curve on the test window
  serving/
    app.py                  # FastAPI /health and /predict
    schemas.py              # Pydantic request/response contracts
    scoring.py              # shared scoring core (used by API and batch)
    predict_batch.py        # batch scoring CLI
    benchmark.py            # latency (p50/p95/p99) and throughput profiling
  tests/                    # unit tests for schemas and inference integrity
```

## Quickstart

### 1. Install (Python 3.13)

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Get the data

The raw CSV is not committed (about 144 MB, over GitHub's file limit, and the
dataset carries its own licence). Fetch it into `data/`:

```bash
kaggle datasets download -d mlg-ulb/creditcardfraud
unzip creditcardfraud.zip -d data/
```

### 3. Train and evaluate

```bash
python src/data_pipeline.py   # prints the leak-free split audit
python src/train.py           # fits models, tunes threshold, writes artifacts/model.joblib
python src/evaluate.py        # writes metrics.json and the PR/confusion figures
```

### 4. Run the online service

```bash
uvicorn serving.app:app --host 0.0.0.0 --port 8000
# interactive docs at http://127.0.0.1:8000/docs
```

Health check:

```bash
curl -s http://127.0.0.1:8000/health
```

Score one transaction:

```bash
curl -s -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"Time": 145236.0, "V1": -1.866272, "V2": 3.945574, "V3": -0.921581, "V4": 4.012684, "V5": 1.359584, "V6": -0.271927, "V7": 1.887713, "V8": -1.336214, "V9": 1.49028, "V10": 6.089008, "V11": 0.707218, "V12": -1.188055, "V13": 0.48244, "V14": -4.89878, "V15": 0.934694, "V16": -0.187016, "V17": 1.498607, "V18": 0.379803, "V19": 0.444917, "V20": 2.338296, "V21": -1.086958, "V22": -0.972359, "V23": 0.053142, "V24": -0.356949, "V25": -0.284736, "V26": -0.149689, "V27": -0.150811, "V28": -1.017274, "Amount": 2.72}'
```

A malformed payload (missing field, wrong type, unknown key, or negative Amount)
returns HTTP 422 with a precise reason.

### 5. Batch scoring

```bash
python serving/predict_batch.py \
  --input data/unseen_sample.csv \
  --output predictions.csv \
  --id-col record_id
```

Writes one row per record with `record_id, fraud_probability, is_fraud` and logs
the throughput and the count flagged.

### 6. Tests

```bash
pytest -q
```

### 7. Benchmark

```bash
# with the service running on port 8000:
python serving/benchmark.py --url http://127.0.0.1:8000 --requests 300
```

## Model summary (test window, 56,746 transactions, 74 frauds)

| metric | LightGBM | LogReg baseline |
|---|---|---|
| PR-AUC (primary) | 0.7679 | 0.7443 |
| ROC-AUC | 0.9733 | 0.9819 |
| fraud precision @ threshold 0.51 | 0.8644 | - |
| fraud recall @ threshold 0.51 | 0.6892 | - |

At the deployed threshold the model catches 51 of 74 frauds with 8 false alarms
across 56,672 legitimate transactions.

## Monitoring and fallback

Feature drift is tracked with the Population Stability Index and the
Kolmogorov-Smirnov test against the training reference in
`artifacts/reference_stats.json`. System metrics (latency percentiles, error and
422 rates) are logged per request. If model scoring fails, the service returns a
conservative heuristic result flagged `degraded=true` rather than erroring out.
See the report for thresholds and the retraining trigger.
