import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import os

MODEL_DIR = os.path.join(os.path.dirname(__file__), "../model")


def load_model():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)
    model.eval()
    id2label = {int(k): v for k, v in model.config.id2label.items()}
    return tokenizer, model, id2label


def predict(text: str, tokenizer, model, id2label) -> dict:
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=64)
    with torch.no_grad():
        logits = model(**inputs).logits
    probs = torch.softmax(logits, dim=-1).squeeze()
    predicted_id = probs.argmax().item()
    return {
        "intent": id2label[predicted_id],
        "confidence": round(probs[predicted_id].item(), 4),
        "all_scores": {id2label[i]: round(p.item(), 4) for i, p in enumerate(probs)},
    }


if __name__ == "__main__":
    tokenizer, model, id2label = load_model()
    test_inputs = [
        "أبغى أحجز موعد عند طبيب قلب",
        "كم أوقات الانتظار في العيادة",
        "السلام عليكم",
        "أبغى أشوف موعدي",
        "عندي ألم شديد في الصدر",
        "كيف أتبرع بالدم",
        "أبغى رأي طبيب ثاني",
        "أبغى أقدم شكوى",
    ]
    for text in test_inputs:
        result = predict(text, tokenizer, model, id2label)
        print(f"Input     : {text}")
        print(f"Intent    : {result['intent']}  (confidence: {result['confidence']})")
        print()
