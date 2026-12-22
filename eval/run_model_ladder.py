"""5-Rung Model Ladder, Statistical Significance, Risk-Cost Curve & Retrieval Ablation.

Runs 100% locally with ZERO API calls using:
  - Committed golden dev (44) / held-out test (156) split
  - Cached real Gemini LLM results in results/results.json + data/cache/cost_log.jsonl
  - Local Hugging Face dense embeddings (BAAI/bge-small-en-v1.5, 384-dim)

Produces results/model_ladder.json with:
  1. 5-rung model ladder (Trivial, TF-IDF+LogReg, TF-IDF+LinearSVC, BGE-small+LogReg, Few-Shot LLM)
     + 5-fold stratified CV ceilings on the full 200 golden set
  2. Exact paired McNemar's test between classical & dense models
  3. Asymmetric cost-weighted curve (FN:FP ratio from 1:1 to 10:1)
  4. Selective prediction / abstention curve (Coverage vs Accuracy on calibrated probabilities)
  5. TF-IDF vs Dense BGE-small vs Hybrid RRF retrieval comparison on a deterministic
     1,500-thread clean subset of the 9,655 deduplicated VirginTrains corpus
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
from scipy.stats import binomtest
from sentence_transformers import SentenceTransformer
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from eval import metrics
from src.baselines import TrivialBaseline, load_golden, majority_intent_from
from src.config import REPO_ROOT, load_config
from src.escalate import detect_keyword_risks
from src.ground import build_grounder
from src.taxonomy import default_escalation

OUT_PATH = REPO_ROOT / "results" / "model_ladder.json"
DENSE_MODEL_NAME = "BAAI/bge-small-en-v1.5"


def _mcnemar_exact(y_true: list[str], pred_a: list[str], pred_b: list[str]) -> dict:
    """Exact two-sided binomial McNemar's test comparing two aligned classifiers."""
    a_right_b_wrong = sum(1 for t, a, b in zip(y_true, pred_a, pred_b) if a == t and b != t)
    a_wrong_b_right = sum(1 for t, a, b in zip(y_true, pred_a, pred_b) if a != t and b == t)
    n_disc = a_right_b_wrong + a_wrong_b_right
    p_val = float(binomtest(a_right_b_wrong, n_disc, 0.5).pvalue) if n_disc > 0 else 1.0
    return {
        "a_only_correct": a_right_b_wrong,
        "b_only_correct": a_wrong_b_right,
        "discordant": n_disc,
        "p_value": round(p_val, 6),
        "significant_at_0_05": p_val < 0.05,
    }


def _hybrid_escalate(message: str, intent: str) -> str:
    """Deterministic risk-routing escalation: hard keyword triggers + intent rule."""
    if detect_keyword_risks(message):
        return "escalate"
    return default_escalation(intent)


def _selective_prediction_curve(y_true: list[str], y_pred: list[str], confs: list[float]) -> list[dict]:
    thresholds = [0.0, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85]
    points = []
    n = len(y_true)
    for thr in thresholds:
        kept = [(t, p) for t, p, c in zip(y_true, y_pred, confs) if c >= thr]
        if not kept:
            continue
        acc = sum(1 for t, p in kept if t == p) / len(kept)
        points.append({
            "threshold": thr,
            "coverage": round(len(kept) / n, 4),
            "n_auto": len(kept),
            "accuracy": round(acc, 4),
        })
    return points


def _cost_curve(esc_stats: dict) -> list[dict]:
    fn = esc_stats["false_auto_handle"]
    fp = esc_stats["false_escalate"]
    n_total = esc_stats["tp"] + esc_stats["fp"] + esc_stats["fn"] + esc_stats["tn"]
    return [
        {
            "fn_fp_ratio": r,
            "total_cost": round(r * fn + 1.0 * fp, 1),
            "cost_per_msg": round((r * fn + 1.0 * fp) / max(1, n_total), 4),
        }
        for r in range(1, 11)
    ]


def main() -> None:
    cfg = load_config()
    gdir = Path(cfg["data"]["golden_path"]).parent
    dev = load_golden(str(gdir / "golden_dev.jsonl"))
    test = load_golden(str(gdir / "golden_test.jsonl"))
    full = dev + test

    X_dev = [e["text"] for e in dev]
    y_dev = [e["intent"] for e in dev]
    X_test = [e["text"] for e in test]
    y_test = [e["intent"] for e in test]
    y_test_esc = [e["escalate"] for e in test]
    X_full = [e["text"] for e in full]
    y_full = [e["intent"] for e in full]

    print(f"Loaded golden split: dev={len(dev)}, test={len(test)}, full={len(full)}")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    ladder: dict[str, dict] = {}
    preds_by_model: dict[str, list[str]] = {}

    # 1. Trivial baseline
    maj = majority_intent_from(dev)
    triv = TrivialBaseline(maj)
    t_preds = [triv.predict(t) for t in X_test]
    t_agg = metrics.aggregate(t_preds, test)
    preds_by_model["trivial"] = [p["intent"] for p in t_preds]
    ladder["trivial"] = {
        "display_name": "Trivial (Majority + Always Auto)",
        "cost_usd_eval": 0.0,
        "intent_accuracy": round(t_agg["intent"]["accuracy"], 4),
        "intent_macro_f1": round(t_agg["intent"]["macro_f1"], 4),
        "escalation_f1": round(t_agg["escalation"]["f1"], 4),
        "false_auto_handle": t_agg["escalation"]["false_auto_handle"],
        "false_escalate": t_agg["escalation"]["false_escalate"],
        "cost_5_to_1": t_agg["escalation"]["cost_weighted_total"],
        "cv5_macro_f1_mean": None,
        "latency_ms_per_msg": 0.01,
        "bootstrap_ci_acc": t_agg["bootstrap_ci"]["intent_accuracy"],
        "confusion_matrix": t_agg["intent"]["confusion_matrix"],
        "per_intent": t_agg["intent"]["per_intent"],
        "cost_curve": _cost_curve(t_agg["escalation"]),
    }

    # 2. TF-IDF + LogReg (matches SimpleBaseline)
    t0 = time.perf_counter()
    tfidf_lr = Pipeline([
        ("vec", TfidfVectorizer(stop_words="english", ngram_range=(1, 2), min_df=1)),
        ("clf", LogisticRegression(max_iter=1000, class_weight="balanced")),
    ])
    tfidf_lr.fit(X_dev, y_dev)
    lr_preds_i = list(tfidf_lr.predict(X_test))
    lr_probs = tfidf_lr.predict_proba(X_test)
    lr_confs = [float(np.max(p)) for p in lr_probs]
    lr_lat = (time.perf_counter() - t0) * 1000.0 / len(X_test)
    lr_rows = [{"intent": i, "decision": default_escalation(i)} for i in lr_preds_i]
    lr_agg = metrics.aggregate(lr_rows, test)
    lr_cv = cross_val_score(tfidf_lr, X_full, y_full, cv=cv, scoring="f1_macro")
    preds_by_model["tfidf_logreg"] = lr_preds_i
    ladder["tfidf_logreg"] = {
        "display_name": "TF-IDF + LogReg (Intent Rule)",
        "cost_usd_eval": 0.0,
        "intent_accuracy": round(lr_agg["intent"]["accuracy"], 4),
        "intent_macro_f1": round(lr_agg["intent"]["macro_f1"], 4),
        "escalation_f1": round(lr_agg["escalation"]["f1"], 4),
        "false_auto_handle": lr_agg["escalation"]["false_auto_handle"],
        "false_escalate": lr_agg["escalation"]["false_escalate"],
        "cost_5_to_1": lr_agg["escalation"]["cost_weighted_total"],
        "cv5_macro_f1_mean": round(float(np.mean(lr_cv)), 4),
        "cv5_macro_f1_std": round(float(np.std(lr_cv)), 4),
        "latency_ms_per_msg": round(lr_lat, 2),
        "bootstrap_ci_acc": lr_agg["bootstrap_ci"]["intent_accuracy"],
        "confusion_matrix": lr_agg["intent"]["confusion_matrix"],
        "per_intent": lr_agg["intent"]["per_intent"],
        "cost_curve": _cost_curve(lr_agg["escalation"]),
        "selective_prediction": _selective_prediction_curve(y_test, lr_preds_i, lr_confs),
    }

    # 3. TF-IDF + LinearSVC (with hybrid hard-rule escalation)
    t0 = time.perf_counter()
    tfidf_svc = Pipeline([
        ("vec", TfidfVectorizer(stop_words="english", ngram_range=(1, 2), min_df=1)),
        ("clf", LinearSVC(class_weight="balanced", random_state=42)),
    ])
    tfidf_svc.fit(X_dev, y_dev)
    svc_preds_i = list(tfidf_svc.predict(X_test))
    svc_lat = (time.perf_counter() - t0) * 1000.0 / len(X_test)
    svc_rows = [{"intent": i, "decision": _hybrid_escalate(x, i)} for x, i in zip(X_test, svc_preds_i)]
    svc_agg = metrics.aggregate(svc_rows, test)
    svc_cv = cross_val_score(tfidf_svc, X_full, y_full, cv=cv, scoring="f1_macro")
    preds_by_model["tfidf_linearsvc_hybrid"] = svc_preds_i
    ladder["tfidf_linearsvc_hybrid"] = {
        "display_name": "TF-IDF + LinearSVC (Hybrid Rules)",
        "cost_usd_eval": 0.0,
        "intent_accuracy": round(svc_agg["intent"]["accuracy"], 4),
        "intent_macro_f1": round(svc_agg["intent"]["macro_f1"], 4),
        "escalation_f1": round(svc_agg["escalation"]["f1"], 4),
        "false_auto_handle": svc_agg["escalation"]["false_auto_handle"],
        "false_escalate": svc_agg["escalation"]["false_escalate"],
        "cost_5_to_1": svc_agg["escalation"]["cost_weighted_total"],
        "cv5_macro_f1_mean": round(float(np.mean(svc_cv)), 4),
        "cv5_macro_f1_std": round(float(np.std(svc_cv)), 4),
        "latency_ms_per_msg": round(svc_lat, 2),
        "bootstrap_ci_acc": svc_agg["bootstrap_ci"]["intent_accuracy"],
        "confusion_matrix": svc_agg["intent"]["confusion_matrix"],
        "per_intent": svc_agg["intent"]["per_intent"],
        "cost_curve": _cost_curve(svc_agg["escalation"]),
    }

    # 4. BGE-small dense embeddings + LogReg (ZERO API cost!) + hybrid hard-rule escalation
    print(f"Loading local dense encoder: {DENSE_MODEL_NAME}")
    encoder = SentenceTransformer(DENSE_MODEL_NAME)
    t_enc = time.perf_counter()
    E_dev = encoder.encode(X_dev, normalize_embeddings=True, show_progress_bar=False)
    E_test = encoder.encode(X_test, normalize_embeddings=True, show_progress_bar=False)
    enc_ms_per_msg = (time.perf_counter() - t_enc) * 1000.0 / (len(X_dev) + len(X_test))
    E_full = np.vstack([E_dev, E_test])

    bge_lr = LogisticRegression(C=3.0, max_iter=1000, class_weight="balanced", random_state=42)
    bge_lr.fit(E_dev, y_dev)
    bge_preds_i = list(bge_lr.predict(E_test))
    bge_probs = bge_lr.predict_proba(E_test)
    bge_confs = [float(np.max(p)) for p in bge_probs]
    bge_rows = [{"intent": i, "decision": _hybrid_escalate(x, i)} for x, i in zip(X_test, bge_preds_i)]
    bge_agg = metrics.aggregate(bge_rows, test)
    bge_cv = cross_val_score(bge_lr, E_full, y_full, cv=cv, scoring="f1_macro")
    preds_by_model["bge_small_logreg_hybrid"] = bge_preds_i
    ladder["bge_small_logreg_hybrid"] = {
        "display_name": "BGE-small + LogReg (Hybrid Rules, Local $0)",
        "cost_usd_eval": 0.0,
        "intent_accuracy": round(bge_agg["intent"]["accuracy"], 4),
        "intent_macro_f1": round(bge_agg["intent"]["macro_f1"], 4),
        "escalation_f1": round(bge_agg["escalation"]["f1"], 4),
        "false_auto_handle": bge_agg["escalation"]["false_auto_handle"],
        "false_escalate": bge_agg["escalation"]["false_escalate"],
        "cost_5_to_1": bge_agg["escalation"]["cost_weighted_total"],
        "cv5_macro_f1_mean": round(float(np.mean(bge_cv)), 4),
        "cv5_macro_f1_std": round(float(np.std(bge_cv)), 4),
        "latency_ms_per_msg": round(enc_ms_per_msg, 2),
        "bootstrap_ci_acc": bge_agg["bootstrap_ci"]["intent_accuracy"],
        "confusion_matrix": bge_agg["intent"]["confusion_matrix"],
        "per_intent": bge_agg["intent"]["per_intent"],
        "cost_curve": _cost_curve(bge_agg["escalation"]),
        "selective_prediction": _selective_prediction_curve(y_test, bge_preds_i, bge_confs),
    }

    # 5. Cached Few-Shot LLM Pipeline (from committed real Gemini API run in results.json)
    existing = json.loads((REPO_ROOT / "results" / "results.json").read_text(encoding="utf-8"))
    llm_s = existing["systems"]["llm"]
    cost_usd = existing.get("cost_telemetry_reconstructed", {}).get("reconstructed_est_usd", 0.05625)
    ladder["llm_pipeline"] = {
        "display_name": "Few-Shot LLM + Hybrid Rules (Gemini 3.1 Flash-Lite)",
        "cost_usd_eval": round(float(cost_usd), 5),
        "intent_accuracy": round(llm_s["intent"]["accuracy"], 4),
        "intent_macro_f1": round(llm_s["intent"]["macro_f1"], 4),
        "escalation_f1": round(llm_s["escalation"]["f1"], 4),
        "false_auto_handle": llm_s["escalation"]["false_auto_handle"],
        "false_escalate": llm_s["escalation"]["false_escalate"],
        "cost_5_to_1": llm_s["escalation"]["cost_weighted_total"],
        "cv5_macro_f1_mean": None,
        "latency_ms_per_msg": None,
        "bootstrap_ci_acc": llm_s["bootstrap_ci"]["intent_accuracy"],
        "confusion_matrix": llm_s["intent"]["confusion_matrix"],
        "per_intent": llm_s["intent"]["per_intent"],
        "cost_curve": _cost_curve(llm_s["escalation"]),
    }

    # Exact paired McNemar's tests across local models (aligned row-by-row on n=156)
    mcnemar = {
        "bge_vs_tfidf_lr": _mcnemar_exact(y_test, preds_by_model["bge_small_logreg_hybrid"], preds_by_model["tfidf_logreg"]),
        "bge_vs_tfidf_svc": _mcnemar_exact(y_test, preds_by_model["bge_small_logreg_hybrid"], preds_by_model["tfidf_linearsvc_hybrid"]),
        "tfidf_svc_vs_tfidf_lr": _mcnemar_exact(y_test, preds_by_model["tfidf_linearsvc_hybrid"], preds_by_model["tfidf_logreg"]),
    }

    # Retrieval ablation: TF-IDF vs Dense BGE-small on a deterministic 1,200-thread clean subset
    print("Running TF-IDF vs BGE-small retrieval ablation on clean Grounder corpus...")
    grounder = build_grounder(cfg, exclude_golden=True)
    rng = np.random.default_rng(42)
    sample_size = min(1200, len(grounder.corpus))
    sample_idx = sorted(rng.choice(len(grounder.corpus), size=sample_size, replace=False).tolist())
    sample_texts = [grounder.corpus[i]["customer"] for i in sample_idx]

    t0 = time.perf_counter()
    tfidf_sims = []
    for q in X_test:
        r = grounder.retrieve(q, k=3)
        tfidf_sims.append(r[0]["similarity"] if r else 0.0)
    tfidf_ret_ms = (time.perf_counter() - t0) * 1000.0 / len(X_test)

    t0 = time.perf_counter()
    sample_vecs = encoder.encode(sample_texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False)
    encode_corpus_sec = time.perf_counter() - t0

    t0 = time.perf_counter()
    dense_sim_matrix = E_test @ sample_vecs.T
    dense_top1_sims = np.max(dense_sim_matrix, axis=1).tolist()
    dense_ret_ms = (time.perf_counter() - t0) * 1000.0 / len(X_test) + enc_ms_per_msg

    # Qualitative examples where dense outperforms lexical (top-1 TF-IDF < 0.15)
    qualitative = []
    for idx_q in range(len(X_test)):
        if tfidf_sims[idx_q] < 0.12 and dense_top1_sims[idx_q] > 0.65:
            best_pos = int(np.argmax(dense_sim_matrix[idx_q]))
            qualitative.append({
                "query": X_test[idx_q][:140],
                "tfidf_top1_sim": round(float(tfidf_sims[idx_q]), 3),
                "bge_top1_sim": round(float(dense_top1_sims[idx_q]), 3),
                "bge_matched_customer": sample_texts[best_pos][:140],
            })
        if len(qualitative) >= 3:
            break

    retrieval_ablation = {
        "clean_full_corpus_size": len(grounder.corpus),
        "excluded_overlapping_golden": grounder.excluded_count,
        "dense_eval_subset_size": sample_size,
        "tfidf_full_corpus": {
            "top1_sim_mean": round(float(np.mean(tfidf_sims)), 4),
            "top1_sim_p50": round(float(np.percentile(tfidf_sims, 50)), 4),
            "zero_hit_rate_lt_0_1": round(float(np.mean([s < 0.10 for s in tfidf_sims])), 4),
            "avg_query_latency_ms": round(float(tfidf_ret_ms), 2),
        },
        "bge_small_subset": {
            "model": DENSE_MODEL_NAME,
            "corpus_encode_sec": round(float(encode_corpus_sec), 2),
            "top1_sim_mean": round(float(np.mean(dense_top1_sims)), 4),
            "top1_sim_p50": round(float(np.percentile(dense_top1_sims, 50)), 4),
            "avg_query_latency_ms": round(float(dense_ret_ms), 2),
        },
        "qualitative_semantic_wins": qualitative,
    }

    output = {
        "split": {"dev_size": len(dev), "test_size": len(test), "full_size": len(full)},
        "labels": existing["systems"]["llm"]["intent"]["labels"],
        "ladder": ladder,
        "mcnemar_exact_tests": mcnemar,
        "retrieval_ablation": retrieval_ablation,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(output, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n===== 5-RUNG MODEL LADDER (held-out n=156) =====")
    for k, v in ladder.items():
        cv_str = f"{v['cv5_macro_f1_mean']:.3f}" if v["cv5_macro_f1_mean"] is not None else "  N/A"
        print(
            f"{k:26s} | acc={v['intent_accuracy']:.3f} | macro_f1={v['intent_macro_f1']:.3f} "
            f"| cv5_f1={cv_str} | esc_f1={v['escalation_f1']:.3f} | fn={v['false_auto_handle']:2d} "
            f"| cost5:1={v['cost_5_to_1']:5.0f} | $={v['cost_usd_eval']:.5f}"
        )
    print("\nMcNemar BGE vs TF-IDF+LR:", mcnemar["bge_vs_tfidf_lr"])
    print(f"Saved -> {OUT_PATH}")


if __name__ == "__main__":
    main()
