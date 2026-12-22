# Cost-Weighted AI Risk Routing & Grounded LLM Evaluation Harness

**Proof-first evaluation framework for asymmetric-risk customer operations triage.**  
Classifies incoming customer messages, retrieves grounded historical resolutions, decides **auto-handle vs. human escalation** using deterministic hard rules + LLM judgment, and audits **every metric** with a 5-rung baseline ladder, bootstrap 95% CIs, exact paired McNemar's tests, selective-prediction curves, and blind human judge calibration.

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=flat-square&logo=python&logoColor=white)](https://python.org)
[![Tests](https://img.shields.io/badge/pytest-32%2F32%20passing-10b981?style=flat-square&logo=pytest&logoColor=white)](tests/)
[![Held-out Eval](https://img.shields.io/badge/Golden%20Set-200%20labelled%20(156%20test)-6366f1?style=flat-square)](data/golden/)
[![Eval Cost](https://img.shields.io/badge/Full%20LLM%20Eval%20Cost-%240.056-0f766e?style=flat-square)](data/cache/cost_log.jsonl)

> **Why this generalizes to FinTech & Payments Risk:** Customer dispute/refund/support triage shares the exact decision structure of payment risk operations — **asymmetric error costs** (missing a risky case costs far more than routing a benign one to a human), **deterministic hard guardrails** for money/PII/safety/legal signals before probabilistic ML/LLM judgment, and **skepticism toward uncalibrated LLM-as-a-Judge scores**.

---

## Key Results (Held-out Test Set, `n = 156`)

All metrics below are reproduced from committed artifacts (`results/model_ladder.json` and `results/results.json`). **Eval cost** reflects reconstructed API spend across `1,067` real Gemini calls (`+ 4,829` cache hits).

| Model | Intent Acc | Macro-F1 | 5-Fold CV F1 (`n=200`) | Esc F1 | False Auto-Handle (FN) | False Escalate (FP) | **5:1 Risk Cost** | Eval Cost |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Trivial (Majority + Always Auto) | `12.2%` | `0.027` | — | `0.000` | `65` | `0` | `325` | `$0.00` |
| TF-IDF + LogReg (Intent Rule) | `36.5%` | `0.343` | `0.495 ± 0.016` | `0.143` | `59` | `13` | `308` | `$0.00` |
| TF-IDF + LinearSVC + Hybrid Rules | `37.2%` | `0.345` | `0.489 ± 0.029` | `0.408` | `45` | `13` | `238` | `$0.00` |
| **BGE-small + LogReg + Hybrid Rules** *(local HF)* | **`55.1%`** | **`0.519`** | **`0.718 ± 0.085`** | **`0.495`** | **`39`** | **`14`** | **`209`** | **`$0.00`** |
| **Few-Shot Gemini LLM + Hybrid Rules** | **`82.1%`** | **`0.833`** | — | **`0.763`** | **`7`** | **`29`** | **`64`** | **`$0.05625`** |

- **95% Bootstrap CI (Intent Accuracy):** Trivial `[7.1%, 17.3%]` · TF-IDF+LR `[28.8%, 43.6%]` · BGE-small+LR `[47.4%, 62.8%]` · Gemini LLM `[75.6%, 87.8%]`
- **Exact Paired McNemar's Tests (`n = 156`):**
  - `BGE-small + LogReg` vs `TF-IDF + LogReg`: **37 vs 8 discordant wins, `p = 1.5e-5`** (significant at `α = 0.05`)
  - `BGE-small + LogReg` vs `TF-IDF + LinearSVC`: **37 vs 9 discordant wins, `p = 4.1e-5`** (significant at `α = 0.05`)
  - `TF-IDF + LinearSVC` vs `TF-IDF + LogReg`: 1 vs 0 discordant, `p = 1.0` (not significant)
- **Biggest engineering win before even calling an LLM:** Adding deterministic `safety`/`financial`/`pii`/`legal`/`vulnerability` hard rules jumped classical escalation F1 from **`0.143` → `0.408`** and dropped `5:1` cost from **`308` → `238`** at `$0` incremental API cost. Moving to the LLM pipeline cut expensive false auto-handles **88% further** (`59` → **`7`**) and total `5:1` cost from `209` → **`64`** (`-69.4%` vs local dense model) for **`$0.05625` total**.

![5-Rung Model Ladder](docs/charts/model_ladder_and_f1.png)

---

## Error Analysis: Where Classical & Dense Baselines Break

![Normalized Confusion Matrices](docs/charts/confusion_matrices.png)

- **`refund_compensation` blind spot (`0/20` → `19/20`):** On the small 44-row dev split, both `TF-IDF+LogReg` and `BGE-small+LogReg` completely miss `refund_compensation` (confusing messages like *"my train was delayed — when will I get compensation?"* with `delay_cancellation` or `ticket_booking`). Few-shot LLM reasoning immediately jumps to **`19/20`**.
- **Sarcasm & safety nuance:** Bag-of-words reads *"foolish optimism"* as `compliment` and misses trapped/overcrowded complaints containing `"delayed"`. Explicit content-level hard rules + LLM judgment separate surface vocabulary from customer risk.

---

## Asymmetric Cost Curve & Selective Prediction (Abstention)

![Asymmetric Cost Curve and Selective Prediction](docs/charts/asymmetric_cost_and_abstention.png)

- **Left (Operational Cost):** As the cost of a missed escalation (`FN`) rises from `1×` to `10×` the cost of a false escalation (`FP`), pure intent rules degrade steeply (`603` at `10:1`), while the hybrid LLM router stays flat (`99` at `10:1`).
- **Right (Abstention Trade-off):** Using calibrated probabilities from the `$0` local `BGE-small + LogReg` classifier, raising the confidence gate from `τ = 0.00` to `τ = 0.25` lifts accuracy on the retained auto-handled slice from **`55.1%` → `80.0%`** (`19.2%` coverage, `n=30`), and `τ = 0.35` reaches **`100.0%`** (`5.1%` coverage, `n=8`) — escalating uncertain cases to humans or an LLM cascade.

---

## Finding: Why Uncalibrated LLM-as-a-Judge Fails (`κ = 0.0`)

![LLM Judge Calibration Collapse](docs/charts/judge_calibration_collapse.png)

On a **40-reply blind calibration audit** (`data/golden/human_scores.csv` vs `results/judge_scores.jsonl`), the `gemini-3.1-flash-lite-preview` judge assigned **`≥ 4` on 40/40 replies across all four rubric dimensions**, while the blind human rater used the full `1–5` scale:
- **Per-dimension Cohen's `κ`:** **`0.00`** across all 4 dimensions (`groundedness`, `factual_correctness`, `tone_match`, `likely_to_resolve`) due to severe ceiling collapse.
- **Total-score Spearman `ρ`:** **`0.325`** (weak positive rank correlation, zero calibration).
- **Action taken:** Added explicit `1 / 3 / 5` rubric anchors and boilerplate `"DM us"` penalties in `eval/judge.py` and documented self-grading bias (same model family grading itself). **Never ship unvalidated LLM-judge scores as ground truth.**

---

## Architecture & Dataset Selection

```text
Incoming Message
   │
   ├─► [1] Intent Classifier (few-shot LLM / BGE-small+LR / TF-IDF) + confidence
   ├─► [2] Precedent Grounder (9,655 clean resolved threads; 43 overlapping golden threads excluded)
   ├─► [3] Grounded Draft Generator (brand voice + retrieved precedent)
   └─► [4] Hybrid Escalation Router
             ├─ Low confidence (< τ)       → escalate (abstention)
             ├─ Hard intent rule (money)   → escalate (deterministic, no LLM)
             ├─ Risk keywords (5 classes)  → escalate (deterministic, no LLM)
             └─ Ambiguous middle           → LLM judgment (fail-safe toward human)
```

**Why VirginTrains (data-driven domain selection over 794k conversations):**

| Brand | Threads | Median Turns | Multi-Turn (`≥2` support) | Resolved |
| :--- | :---: | :---: | :---: | :---: |
| AmazonHelp | 81,092 | 3 | 48% | 79% |
| AppleSupport | 76,639 | 2 | 21% | 90% |
| Tesco | 15,893 | 3 | 59% | 84% |
| Delta | 25,151 | 2 | 32% | 90% |
| **VirginTrains** *(selected)* | **14,410** | **3** | **37%** | **70%** |

Amazon and Apple replies are dominated by `"DM us"` boilerplate; VirginTrains provides bounded, *substantive* resolutions (`Delay Repay`, service status, ticket rules) ideal for grounded retrieval and escalation evaluation.

**Retrieval Ablation (`Grounder`, zero golden leakage):**

| Retriever | Corpus Size | Top-1 Sim Mean / p50 | Avg Latency / Query |
| :--- | :---: | :---: | :---: |
| TF-IDF (1–2 gram cosine) | `9,655` clean threads | `0.620 / 0.466` | `8.67 ms` |
| Dense `BAAI/bge-small-en-v1.5` (384-dim) | `1,200` deterministic subset | `0.836 / 0.836` *(encode: `33.98s`)* | `25.81 ms` |

*(Note: raw cosine scales differ between sparse TF-IDF and dense normalized `bge-small`; metrics compare latency and distribution rather than raw score equality.)*

---

## Quickstart & Reproducibility

```powershell
# Setup
git clone https://github.com/ANSUJKMEHER/risk-router.git
cd risk-router
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"

# Run unit + integration + safety stress test suite (32 tests, offline)
python -m pytest -v

# Reproduce baseline evaluation & failure counts (no API key needed)
python -m eval.run_eval

# Reproduce 5-rung model ladder, McNemar tests, retrieval ablation & charts (no API key needed)
python -m eval.run_model_ladder
python -m eval.generate_charts
```

To regenerate live LLM predictions or run the stricter anchored judge calibration with a distinct stronger model, set `OPENAI_API_KEY` (any OpenAI-compatible endpoint) in `.env` and re-run `python -m eval.run_eval` and `python -m eval.run_calibration judge --n 40`.

---

## Honest Limitations & Audit Trail

- **Dataset provenance:** Built from the public Hugging Face mirror `TNE-AI/customer-support-on-twitter-conversation` (see [`CREDITS.md`](CREDITS.md)); `src/data_prep.py` defaults to reconstructing the raw Kaggle `twcs.csv` reply graph identically.
- **Zero-leakage grounding verified end-to-end:** `build_grounder(exclude_golden=True)` excludes **43 overlapping resolved threads** (`9,655` clean threads, `0` exact-text leakage verified in `tests/test_pipeline_integration.py`). Re-running `eval.run_eval` live regenerated all `156/156` predictions (`cache_misses: 0`), dropping median top-1 retrieval similarity from `0.9482` to `0.4678` while holding intent accuracy at `82.1%` (`macro-F1 0.833`, `esc-F1 0.763`).
- **Single-turn scope & small dev split:** `handle_message(text)` is single-turn, and dev-trained baselines (`n=44`) understate the classical ceiling — hence `5-fold CV` on `n=200` (`0.718` macro-F1 for `BGE-small + LogReg`) is reported alongside the held-out split.
- **Full write-up & engineering rationale:** See [`REPORT.md`](REPORT.md) and [`DECISIONS.md`](DECISIONS.md).
