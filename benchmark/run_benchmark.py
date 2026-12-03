"""
Benchmark: AraBERT vs Gemini-only vs Gemini+AraBERT (hybrid)
One Gemini call per sample returns both predictions → stays under rate limit.
Stratified sample: 2 per intent = 40 samples total = 40 API calls.
Sleep 13s between samples → ~4.6 RPM, safely under free-tier 5 RPM.
"""
import csv
import json
import os
import random
import sys
import time

import torch
from dotenv import load_dotenv
from google import genai
from transformers import AutoTokenizer, AutoModelForSequenceClassification

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
load_dotenv(os.path.join(os.path.dirname(__file__), "..", ".env"), override=True)

# ── Config ────────────────────────────────────────────────────────────────────
SEED               = 42
SAMPLES_PER_INTENT = 2
MODEL_DIR          = os.path.join(os.path.dirname(__file__), "..", "model")
CSV_PATH           = os.path.join(os.path.dirname(__file__), "..", "data", "intents.csv")
API_KEY            = os.environ.get("BENCHMARK_GEMINI_API_KEY") or os.environ.get("GEMINI_API_KEY")
GEMINI_MODEL       = "gemini-2.5-flash-lite"
SLEEP_BETWEEN      = 13

INTENTS = [
    "book_appointment", "cancel_appointment", "check_booking", "doctor_info",
    "department_info", "lab_results", "prescription_info", "working_hours",
    "insurance_info", "billing_payment", "emergency", "patient_records",
    "visitor_info", "complaint", "blood_donation", "wait_time",
    "home_care", "second_opinion", "greeting", "goodbye",
]
INTENTS_STR = ", ".join(INTENTS)

# ── AraBERT ───────────────────────────────────────────────────────────────────

def load_arabert():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)
    model.eval()
    id2label = {int(k): v for k, v in model.config.id2label.items()}
    return tokenizer, model, id2label


def arabert_predict(text, tokenizer, model, id2label):
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=64)
    with torch.no_grad():
        logits = model(**inputs).logits
    probs = torch.softmax(logits, dim=-1).squeeze()
    idx   = probs.argmax().item()
    return id2label[idx], round(probs[idx].item() * 100, 1)

# ── Gemini — single call, returns both predictions ────────────────────────────

def gemini_classify_both(client, text, ab_intent, ab_conf, max_retries=8):
    prompt = (
        f"أنت مصنِّف نوايا لنظام chatbot طبي.\n"
        f"النوايا الممكنة: {INTENTS_STR}\n\n"
        f"الرسالة: {text}\n\n"
        f"أجب بـ JSON فقط بهذا الشكل بالضبط، بدون أي نص إضافي:\n"
        f'{{"gemini_only": "<النية>", "gemini_with_hint": "<النية>"}}\n\n'
        f'gemini_only: صنِّف الرسالة بدون أي تلميح.\n'
        f'gemini_with_hint: صنِّف الرسالة مع العلم أن نموذجاً عربياً محلياً صنّفها كـ '
        f'"{ab_intent}" بثقة {ab_conf}%.'
    )

    for attempt in range(max_retries):
        try:
            t0       = time.perf_counter()
            response = client.models.generate_content(model=GEMINI_MODEL, contents=prompt)
            latency  = time.perf_counter() - t0

            raw = response.text.strip()
            if raw.startswith("```"):
                raw = raw.split("```")[1]
                if raw.startswith("json"):
                    raw = raw[4:]
            parsed = json.loads(raw.strip())

            gm = parsed.get("gemini_only", "").strip().lower().replace(" ", "_")
            hy = parsed.get("gemini_with_hint", "").strip().lower().replace(" ", "_")

            usage     = response.usage_metadata
            tok_in    = getattr(usage, "prompt_token_count", 0) or 0
            tok_out   = getattr(usage, "candidates_token_count", 0) or 0

            return (
                gm if gm in INTENTS else None,
                hy if hy in INTENTS else None,
                latency, tok_in, tok_out,
            )

        except Exception as e:
            msg = str(e)
            if "429" in msg or "RESOURCE_EXHAUSTED" in msg:
                wait = 30 + attempt * 15
                print(f"  [rate limit] waiting {wait}s...", flush=True)
                time.sleep(wait)
            else:
                print(f"  [error] {msg[:120]}", flush=True)
                return None, None, 0.0, 0, 0

    return None, None, 0.0, 0, 0

# ── Sampling ──────────────────────────────────────────────────────────────────

def stratified_sample(rows, n, seed):
    from collections import defaultdict
    buckets = defaultdict(list)
    for r in rows:
        buckets[r["intent"]].append(r)
    rng = random.Random(seed)
    out = []
    for intent in INTENTS:
        pool = buckets[intent]
        rng.shuffle(pool)
        out.extend(pool[:n])
    return out


def pct(correct, total):
    return f"{correct/total*100:.1f}%" if total else "—"

# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    print("Loading dataset...", flush=True)
    rows   = list(csv.DictReader(open(CSV_PATH, encoding="utf-8")))
    sample = stratified_sample(rows, SAMPLES_PER_INTENT, SEED)
    total  = len(sample)
    print(f"Sampled {total} rows ({SAMPLES_PER_INTENT} per intent) — {total} Gemini calls\n", flush=True)

    print("Loading AraBERT...", flush=True)
    tokenizer, model, id2label = load_arabert()

    print("Initialising Gemini client...", flush=True)
    client = genai.Client(api_key=API_KEY)
    print(f"Sleep {SLEEP_BETWEEN}s between samples (~{60//(SLEEP_BETWEEN+2)} RPM)\n", flush=True)

    results = []

    for i, row in enumerate(sample):
        text       = row["text"]
        true_label = row["intent"]

        # AraBERT (local, instant)
        t0 = time.perf_counter()
        ab_intent, ab_conf = arabert_predict(text, tokenizer, model, id2label)
        ab_lat = time.perf_counter() - t0

        # Single Gemini call → both predictions
        gm_intent, hy_intent, gm_lat, tok_in, tok_out = gemini_classify_both(
            client, text, ab_intent, ab_conf
        )

        results.append({
            "text":    text,
            "true":    true_label,
            "ab":      ab_intent,  "ab_ok": ab_intent == true_label, "ab_lat": ab_lat,
            "gm":      gm_intent,  "gm_ok": gm_intent == true_label, "gm_lat": gm_lat,
            "hy":      hy_intent,  "hy_ok": hy_intent == true_label, "hy_lat": gm_lat,
            "tok_in":  tok_in,     "tok_out": tok_out,
        })

        ab_m = "✓" if ab_intent == true_label else "✗"
        gm_m = "✓" if gm_intent == true_label else "✗"
        hy_m = "✓" if hy_intent == true_label else "✗"
        print(
            f"[{i+1:3d}/{total}] {true_label:<22} "
            f"AB:{ab_m}({ab_conf:5.1f}%)  GM:{gm_m}  HY:{hy_m}  |  {text[:42]}",
            flush=True,
        )

        if i < total - 1:
            time.sleep(SLEEP_BETWEEN)

    # ── Results ───────────────────────────────────────────────────────────────
    n          = len(results)
    ab_correct = sum(r["ab_ok"] for r in results)
    gm_correct = sum(r["gm_ok"] for r in results)
    hy_correct = sum(r["hy_ok"] for r in results)

    ab_avg_lat   = sum(r["ab_lat"] for r in results) / n * 1000
    gm_avg_lat   = sum(r["gm_lat"] for r in results) / n * 1000
    total_tokens = sum(r["tok_in"] + r["tok_out"] for r in results)

    print("\n" + "═" * 66)
    print("OVERALL RESULTS")
    print("═" * 66)
    print(f"{'Model':<28} {'Accuracy':>10} {'Avg latency':>14} {'API calls':>12}")
    print("─" * 66)
    print(f"{'AraBERT (fine-tuned)':<28} {pct(ab_correct,n):>10} {ab_avg_lat:>11.1f}ms {'—':>12}")
    print(f"{'Gemini only':<28} {pct(gm_correct,n):>10} {gm_avg_lat:>11.1f}ms {n:>12}")
    print(f"{'Gemini + AraBERT hint':<28} {pct(hy_correct,n):>10} {gm_avg_lat:>11.1f}ms {'(same call)':>12}")
    print(f"\n  Total tokens used: {total_tokens:,}  ({total} calls × ~{total_tokens//n} avg)")
    print("═" * 66)

    print(f"\nPER-INTENT  (out of {SAMPLES_PER_INTENT} each)")
    print("─" * 66)
    print(f"  {'Intent':<24} {'AraBERT':>8} {'Gemini':>8} {'Hybrid':>8}")
    print("─" * 66)
    for intent in INTENTS:
        sub = [r for r in results if r["true"] == intent]
        if not sub:
            continue
        ab_n = sum(r["ab_ok"] for r in sub)
        gm_n = sum(r["gm_ok"] for r in sub)
        hy_n = sum(r["hy_ok"] for r in sub)
        flag = " ▲" if hy_n > gm_n else (" ▼" if gm_n > hy_n else "")
        print(f"  {intent:<24} {ab_n}/{len(sub)}        {gm_n}/{len(sub)}       {hy_n}/{len(sub)}{flag}")
    print("─" * 66)
    print("▲ hybrid beat Gemini-only   ▼ Gemini-only beat hybrid")

    ab_wrong_gm_right = [r for r in results if not r["ab_ok"] and r["gm_ok"]]
    ab_right_gm_wrong = [r for r in results if r["ab_ok"] and not r["gm_ok"]]
    both_wrong        = [r for r in results if not r["ab_ok"] and not r["gm_ok"]]
    hy_rescued        = [r for r in results if not r["gm_ok"] and r["hy_ok"]]

    print(f"\nCROSS-MODEL ANALYSIS")
    print("─" * 66)
    print(f"  AraBERT wrong, Gemini right : {len(ab_wrong_gm_right)}")
    print(f"  AraBERT right, Gemini wrong : {len(ab_right_gm_wrong)}")
    print(f"  Both wrong                  : {len(both_wrong)}")
    print(f"  Hint rescued Gemini mistake : {len(hy_rescued)}")

    if ab_right_gm_wrong:
        print("\n  [AraBERT right, Gemini wrong]")
        for r in ab_right_gm_wrong[:3]:
            print(f"    true={r['true']}  gm={r['gm']}  \"{r['text'][:52]}\"")
    if ab_wrong_gm_right:
        print("\n  [AraBERT wrong, Gemini right]")
        for r in ab_wrong_gm_right[:3]:
            print(f"    true={r['true']}  ab={r['ab']}  \"{r['text'][:52]}\"")


if __name__ == "__main__":
    main()
