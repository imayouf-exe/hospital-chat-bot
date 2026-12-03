import torch
from captum.attr import LayerIntegratedGradients

from chatbot import pipeline as pipeline_module


def explain_classification(text: str) -> dict:
    """Token-level attribution for the AraBERT classifier's prediction on
    `text` (PLAN_PHASE4_FINAL.md's explainable-AI panel, 2026-09-22) — which
    words pushed the prediction toward the predicted intent (positive score)
    vs. against it (negative score). Reuses the exact model/tokenizer
    chatbot/pipeline.py already loads for real classification (no separate
    model instance, no reload) — this explains real production predictions,
    not a copy of them.

    Uses Integrated Gradients at the embedding layer (the standard approach
    for transformers — attributing directly on discrete token ids doesn't
    work) with an all-PAD baseline (CLS/SEP kept as-is, since perturbing
    them isn't meaningful). Scores are normalized to [-1, 1] by the largest
    magnitude in this specific prediction, for easy visual scaling — they
    are relative within this one call, not comparable across calls.
    """
    pipeline_module._load_model()
    tokenizer = pipeline_module._tokenizer
    model = pipeline_module._model
    id2label = pipeline_module._id2label

    inputs = tokenizer(
        text, return_tensors="pt", truncation=True, max_length=pipeline_module.MAX_LEN, padding=True,
    )
    input_ids = inputs["input_ids"]
    attention_mask = inputs["attention_mask"]

    def forward_func(ids, mask):
        return model(input_ids=ids, attention_mask=mask).logits

    with torch.no_grad():
        logits = forward_func(input_ids, attention_mask)
        probs = torch.softmax(logits, dim=-1).squeeze()
        pred_id = int(torch.argmax(probs))
        confidence = round(float(probs[pred_id]), 4)

    baseline_ids = torch.full_like(input_ids, tokenizer.pad_token_id)
    baseline_ids[0, 0] = input_ids[0, 0]    # keep [CLS]
    baseline_ids[0, -1] = input_ids[0, -1]  # keep [SEP]

    lig = LayerIntegratedGradients(forward_func, model.base_model.embeddings)
    attributions = lig.attribute(
        inputs=input_ids,
        baselines=baseline_ids,
        additional_forward_args=(attention_mask,),
        target=pred_id,
        n_steps=32,
    )
    attributions = attributions.sum(dim=-1).squeeze(0)
    max_abs = float(attributions.abs().max()) or 1.0
    attributions = attributions / max_abs

    tokens = tokenizer.convert_ids_to_tokens(input_ids[0])
    token_scores = [
        {"token": tok, "score": round(float(score), 4)}
        for tok, score in zip(tokens, attributions)
    ]

    return {
        "intent": id2label[pred_id],
        "confidence": confidence,
        "tokens": token_scores,
    }
