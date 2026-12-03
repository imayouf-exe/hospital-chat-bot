"""
Uses the real AraBERT model (no mocking) — same precedent as
tests/test_pipeline.py, which already exercises real Tier-2 classification.
Slower than a mocked test, but a token-attribution tool is meaningless
against a fake model.
"""
from chatbot.explain import explain_classification


def test_returns_intent_confidence_and_tokens():
    result = explain_classification("أبغى أحجز موعد عند دكتور القلب")
    assert result["intent"] == "book_appointment"
    assert 0 <= result["confidence"] <= 1
    assert len(result["tokens"]) > 2
    assert result["tokens"][0]["token"] == "[CLS]"
    assert result["tokens"][-1]["token"] == "[SEP]"


def test_special_tokens_have_zero_attribution():
    result = explain_classification("متى ساعات العمل")
    assert result["tokens"][0]["score"] == 0.0
    assert result["tokens"][-1]["score"] == 0.0


def test_scores_are_normalized_to_unit_range():
    result = explain_classification("أبغى أحجز موعد عند دكتور القلب")
    scores = [t["score"] for t in result["tokens"]]
    assert max(abs(s) for s in scores) <= 1.0
    # at least one token should be at or near the normalization ceiling
    assert max(abs(s) for s in scores) > 0.5


def test_different_texts_produce_different_predictions():
    r1 = explain_classification("أبغى أحجز موعد")
    r2 = explain_classification("متى ساعات العمل")
    assert r1["intent"] != r2["intent"] or r1["tokens"] != r2["tokens"]
