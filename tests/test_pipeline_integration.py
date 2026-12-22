"""Integration and regression tests for hiver evaluation integrity fixes."""
import json
import re
from pathlib import Path

from eval import failure_analysis
from src.baselines import SimpleBaseline, load_golden
from src.config import load_config
from src.ground import build_grounder
from src.llm_client import LLMClient, lookup_pricing
from src.pipeline import Pipeline


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").lower().strip())


def test_intent_error_count_not_truncated_by_limit():
    gold = [{"example_id": i, "text": f"msg {i}", "intent": "complaint"} for i in range(35)]
    preds = [{"intent": "other"} for _ in range(35)]
    assert len(failure_analysis.intent_errors(preds, gold, limit=20)) == 20
    assert failure_analysis.count_intent_errors(preds, gold) == 35
    assert len(failure_analysis.intent_errors(preds, gold, limit=None)) == 35


def test_grounder_excludes_all_golden_dev_and_test_texts():
    cfg = load_config()
    gdir = Path(cfg["data"]["golden_path"]).parent
    forbidden = set()
    for fname in ("golden_dev.jsonl", "golden_test.jsonl", "golden_set.jsonl"):
        for line in (gdir / fname).read_text(encoding="utf-8").splitlines():
            if line.strip():
                forbidden.add(_norm(json.loads(line).get("text", "")))

    grounder = build_grounder(cfg, exclude_golden=True)
    assert grounder.excluded_count > 0
    leaks = [r for r in grounder.corpus if _norm(r["customer"]) in forbidden]
    assert len(leaks) == 0, f"Found {len(leaks)} leaked golden messages in Grounder corpus!"


def test_llm_client_pricing_and_latency_logging(tmp_path):
    assert lookup_pricing("models/gemini-3.1-flash-lite-preview")["input"] == 0.075
    assert lookup_pricing("gemini-3.1-flash-lite-preview")["output"] == 0.30
    assert lookup_pricing("gemini-2.5-flash")["input"] == 0.15

    cfg = {"provider": "gemini", "agent_model": "models/gemini-3.1-flash-lite-preview", "judge_model": "gemini-2.5-flash"}
    client = LLMClient(cfg, cache_dir=str(tmp_path), role="agent")
    client._log_cost("api", in_tokens=1000, out_tokens=200, latency_ms=142.5)
    logged = json.loads((tmp_path / "cost_log.jsonl").read_text(encoding="utf-8").strip())
    assert logged["est_usd"] > 0.0
    assert logged["latency_ms"] == 142.5


def test_simple_baseline_and_pipeline_handle_message(tmp_path):
    cfg = load_config()
    gdir = Path(cfg["data"]["golden_path"]).parent
    dev = load_golden(str(gdir / "golden_dev.jsonl"))
    grounder = build_grounder(cfg, exclude_golden=True)

    baseline = SimpleBaseline(dev, grounder)
    b_out = baseline.predict("I need a refund for my cancelled train ticket please")
    assert b_out["decision"] in ("auto_handle", "escalate")
    assert "intent" in b_out and "reply" in b_out

    pipe = Pipeline(cfg, few_shot=dev[:4], grounder=grounder)

    class StubAgent:
        def complete_json(self, system, user, **kw):
            if "intent" in system.lower():
                return {"intent": "refund_compensation", "confidence": 0.92}
            return {"decision": "escalate", "reason": "refund request", "risk_labels": ["financial"]}

        def complete(self, system, user, **kw):
            if "classify" in system.lower() or "intent" in system.lower():
                return json.dumps({"intent": "refund_compensation", "confidence": 0.92})
            return "Please submit a Delay Repay refund claim with your ticket reference."

    pipe.agent = StubAgent()
    out = pipe.handle_message("My train was cancelled and I want a refund.")
    assert out["intent"] == "refund_compensation"
    assert out["decision"] == "escalate"
    assert len(out["retrieved"]) == cfg["grounding"]["k"]
    assert "avg_similarity" in out["grounding_stats"]
