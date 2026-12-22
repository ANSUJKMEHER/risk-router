"""LLM-as-judge for reply quality.

Scores each reply on a 1–5 rubric across four dimensions, using the model in
`llm.judge_model` with a distinct rubric-scorer prompt. Note: `judge_model`
currently points at the same model as the generator (see DECISIONS #7), which
limits how much it reduces self-grading bias. The judge's own reliability is
checked in `judge_calibration.py` (agreement with a human), not assumed.
"""
from __future__ import annotations

from src.llm_client import LLMClient

DIMENSIONS = ["groundedness", "factual_correctness", "tone_match", "likely_to_resolve"]

_SYSTEM = (
    "You are an independent, STRICT evaluator of customer-support replies for a UK train operator "
    "(VirginTrains). Use the FULL 1–5 scale and avoid defaulting to 4 or 5:\n"
    "Rubric anchors:\n"
    "- groundedness: 1=ignores precedent / invents policy, 3=loosely aligned with generic advice, 5=directly grounded in retrieved precedent resolution.\n"
    "- factual_correctness: 1=hallucinates refunds/deadlines/phones/URLs, 3=minor omission or ambiguity, 5=every factual claim matches precedent.\n"
    "- tone_match: 1=robotic/defensive/rude, 3=acceptable but generic, 5=warm, concise VirginTrains voice.\n"
    "- likely_to_resolve: 1=leaves customer stuck/angry, 3=partial help requiring follow-up, 5=clear actionable resolution.\n"
    "Be critical of boilerplate 'DM us' replies (score <=3 on likely_to_resolve unless private data is required).\n"
    "Respond with ONLY a JSON object: {\"groundedness\": int, \"factual_correctness\": int, "
    "\"tone_match\": int, \"likely_to_resolve\": int}."
)


def judge_reply(client: LLMClient, message: str, intent: str, reply: str, retrieved: list[dict]) -> dict:
    precedent = "\n".join(f"- customer: {r['customer'][:200]} -> resolution: {r['resolution'][:200]}" for r in retrieved)
    user = (
        f"Incoming message: {message}\nClassified intent: {intent}\n"
        f"Retrieved precedent:\n{precedent}\n\nGenerated reply: {reply}\n\nScore it."
    )
    parsed = client.complete_json(_SYSTEM, user)
    scores = {}
    for d in DIMENSIONS:
        try:
            scores[d] = int(parsed.get(d, 0))
        except (TypeError, ValueError):
            scores[d] = 0
    scores["total"] = sum(scores[d] for d in DIMENSIONS)
    return scores
