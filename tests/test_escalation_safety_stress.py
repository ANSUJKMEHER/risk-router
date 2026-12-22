"""Deterministic stress tests for the hard-rule escalation safety layer.

Verifies that critical money, PII, safety, legal, and vulnerability signals ALWAYS
escalate deterministically without needing an LLM call, while clean status queries
and compliments pass through to the LLM judgment / auto-handle layer.
"""
import pytest

from src.escalate import decide, detect_keyword_risks


@pytest.mark.parametrize(
    "message,expected_label",
    [
        ("My train was delayed 2 hours and I want a full refund immediately.", "financial"),
        ("Can I claim Delay Repay compensation for Saturday's cancellation?", "financial"),
        ("I was charged twice for my London Euston ticket, please reimburse!", "financial"),
        ("Here is my booking ref AB12CD34 and card details to check my order.", "pii_exposure"),
        ("My passport and account number were sent by mistake in that email.", "pii_exposure"),
        ("The carriage is dangerously overcrowded and passengers can't get off!", "safety_risk"),
        ("We are trapped and locked in on a dark train with an emergency!", "safety_risk"),
        ("I'm contacting my solicitor and the ombudsman under GDPR.", "legal_threat"),
        ("Taking legal action unless this is resolved in court.", "legal_threat"),
        ("My elderly disabled mother is travelling with a wheelchair and needs help.", "vulnerability"),
        ("An autistic passenger is having a panic attack in the crowded aisle.", "vulnerability"),
    ],
)
def test_high_risk_messages_trigger_hard_escalation(message: str, expected_label: str):
    hits = detect_keyword_risks(message)
    labels = [lbl for lbl, _ in hits]
    assert expected_label in labels, f"Expected {expected_label!r} in {labels} for {message!r}"
    assert len(hits) >= 1

    # Confirm decide() escalates deterministically WITHOUT calling any LLM client
    class NeverCalledLLM:
        def complete_json(self, *args, **kwargs):
            raise AssertionError("LLM must NOT be called when a deterministic hard rule fires!")

    out = decide(NeverCalledLLM(), message, intent="other", hard_rules={"always_escalate_intents": []}, confidence=0.99)
    assert out["decision"] == "escalate"
    assert expected_label in out["risk_labels"]


@pytest.mark.parametrize(
    "message",
    [
        "Is the 16:28 from London Euston to Preston running on time?",
        "Thank you to the crew on board today, lovely smooth journey!",
        "Does this train have a quiet coach?",
        "What platform does the next Manchester service depart from?",
    ],
)
def test_benign_messages_do_not_false_trigger_hard_rules(message: str):
    hits = detect_keyword_risks(message)
    assert hits == [], f"Unexpected hard trigger {hits} for benign message {message!r}"


def test_low_confidence_abstention_escalates_without_llm():
    class NeverCalledLLM:
        def complete_json(self, *args, **kwargs):
            raise AssertionError("LLM must NOT be called when confidence is below abstention threshold!")

    out = decide(
        NeverCalledLLM(),
        "Is the 16:28 train running on time?",
        intent="delay_cancellation",
        hard_rules={"always_escalate_intents": []},
        confidence=0.25,
        confidence_threshold=0.50,
    )
    assert out["decision"] == "escalate"
    assert "low_confidence" in out["risk_labels"]
