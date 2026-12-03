# مستشفى الرعاية — Arabic Healthcare Chatbot

A full-stack Arabic chatbot for a fictional Saudi hospital. Patients can book, look up and cancel appointments, renew prescriptions, run a guided symptom check, and ask general questions, in Modern Standard Arabic or Saudi (Gulf) dialect, by text or voice.

At its core is a fine-tuned AraBERT intent classifier that sits inside a 4-tier pipeline. Cheap, predictable rules run first, and the language model is only used when nothing else can answer.

> This is a portfolio/demo project. The hospital, doctors, patients and phone numbers are all fictional. Nothing here is medical advice, and it is not built or certified for real clinical use.

---

## Features

- **4-tier NLP pipeline:** regex pre-classifier, then FAQ search, then AraBERT, then a Gemini fallback (see below).
- **21 intents:** booking, cancellation, lab results, prescriptions, insurance, billing, visitor info, complaints, emergencies and more.
- **Multi-turn flows** that survive a server restart (state is stored in SQLite):
  - booking (specialty, then doctor, day, time and phone)
  - booking lookup and cancellation
  - medication refill
  - symptom triage
  - consent
  - disambiguation ("did you mean X or Y?")
- **Bundled answers:** "ابغى احجز عند دكتور قلب يوم الاحد الساعة ١٠" fills specialty, day and time in one message, instead of asking for each one separately.
- **Safety-first emergency handling:**
  - A deterministic regex net catches emergencies before the model runs.
  - The triage flow has an exhaustively tested red-flag path.
  - A guard checks the model's `emergency` predictions that contain minimizer words such as "خفيف" (mild) or "بسيط" (simple).
- **Grounded Gemini fallback:**
  - The prompt is filled with the hospital's real doctors, departments, hours and FAQ entries.
  - Personal information is redacted before anything is sent to Gemini.
  - Any doctor name Gemini mentions is checked against the database. If one doesn't match a real doctor, the whole answer is replaced with a safe message.
- **Voice input**, transcribed on the server with `faster-whisper`, so audio never leaves the machine. Replies are read aloud with the browser's built-in speech synthesis.
- **Patient accounts** (JWT) with booking history, conversation history, a timeline view and right-to-erasure.
- **Staff dashboard** with per-employee logins and an audit log. It covers:
  - tickets
  - analytics
  - doctor and FAQ management
  - conversation review and labelling (to feed the next retrain)
  - a red-team test runner
  - token-level explanations of the classifier's decisions
  - no-show risk scoring
- **Offline mode (PWA):**
  - Emergency detection and symptom triage keep working with no connection.
  - Booking requests made offline are queued and sent once the connection is back.
- **RTL Arabic web UI** with guided card-based booking. Typing an answer works at every step, the same as tapping a card.

---

## Architecture

```
User message
     │
     ▼
 Consent gate / active multi-turn flow? ──► handled by the flow
     │
     ▼
 Language check ── non-Arabic ──────────────────────────────┐
     │                                                      │
     ▼                                                      │
 Tier 0  Pre-classifier   regex + fuzzy match, ~0 ms        │
     │   (emergency, booking, cancel, refill, triage, ...)  │
     ▼                                                      │
 Tier 1  FAQ search       normalized word overlap +         │
     │                    SequenceMatcher, threshold 0.65   │
     ▼                                                      │
 Tier 2  AraBERT          per-intent confidence threshold   │
     │                    + top-1/top-2 margin gate         │
     ▼                                                      ▼
 Tier 3  Gemini fallback  RAG context, PII redaction, doctor-name grounding check
```

Each tier only runs when the one above it can't answer with confidence. Most everyday messages are handled by Tier 0 or Tier 1 without ever reaching a model.

---

## Model

| | |
|---|---|
| Base model | [`aubmindlab/bert-base-arabertv2`](https://huggingface.co/aubmindlab/bert-base-arabertv2) |
| Training data | 1,707 Arabic samples, 21 intents, MSA + Saudi dialect (`data/intents.csv`) |
| Split | Fixed, stratified 85/15 (`data/make_split.py`, seed 42) |
| Current version | v1.14: 88.43% accuracy / 88.70% macro-F1 on the held-out split |
| Emergency class | 1.00 precision / 1.00 recall / 1.00 F1 on the held-out split |

The project went through 14 retraining rounds. Each round changed one thing at a time and was checked against a fixed held-out test set and a 129-phrase regression suite before it could ship. Several rounds were rejected and rolled back. A round is rejected if it makes any emergency message that used to be caught get misclassified, with enough confidence for the bot to act on it, even if overall accuracy goes up. The full history, including the failed attempts, is in [`benchmark/HISTORY.md`](benchmark/HISTORY.md) and the per-version `benchmark/1.X/` writeups.

> **v1.14's lower score is not a worse model.** It's lower than v1.10a's 91.37% because v1.14 fixed a test-set leak. Before v1.14, some regression-suite phrases could end up in the training data, so earlier scores were partly measuring memorization. v1.14 is scored on a harder, cleaner test set.

**Model weights are not included in this repo** because the file is about 540 MB. To run Tier 2, train your own copy:

1. Run `python3 data/make_split.py`.
2. Upload `data/train_split.csv` to Google Colab.
3. Run `notebooks/train_classifier.ipynb`.
4. Copy the resulting `model.safetensors` into `model/`. The config and tokenizer files are already there.

---

## Getting started

### Requirements

- Python 3.11
- A [Gemini API key](https://aistudio.google.com/apikey), used only by the Tier 3 fallback and the lab-report image reader. Tiers 0–2 work without one.

### Setup

```bash
git clone https://github.com/imayouf-exe/hospital-chat-bot.git
cd hospital-chat-bot
pip install -r requirements.txt
```

Create a `.env` file in the project root:

```bash
GEMINI_API_KEY=your-gemini-key
JWT_SECRET=$(python3 -c "import secrets; print(secrets.token_hex(32))")
DB_ENCRYPTION_KEY=$(python3 -c "from cryptography.fernet import Fernet; print(Fernet.generate_key().decode())")
```

The two `$(...)` lines are shell commands, not literal values. Run each one and paste its output into `.env`.

Seed the database and start the server:

```bash
python3 data/seed_db.py       # creates data/hospital.db with demo data
python3 -m api.app            # http://localhost:5000
```

- **Chat UI:** `http://localhost:5000/`
- **Staff dashboard:** `http://localhost:5000/staff_dashboard.html`
- **Booking status page:** `http://localhost:5000/booking_status.html`

### Demo staff logins

| Username | Password |
|---|---|
| `admin` | `Admin@2026` |
| `nursing_manager` | `Nursing@2026` |

These logins are created automatically by the seed data. Change them before deploying anywhere public.

### Production

```bash
gunicorn --workers 1 --threads 4 api.wsgi:app
```

Use a single worker process. The per-session locks and the rate limiter live in the server's memory, so separate worker processes can't see each other's. The app refuses to start if `WEB_CONCURRENCY` is greater than 1.

### Docker

```bash
docker compose up
```

`.env` is passed in when the container starts and is never baked into the image. `data/` and `model/` are mounted from your machine, so rebuilding the image doesn't wipe bookings and doesn't need new model weights.

---

## Example messages

| Message | What happens |
|---|---|
| `ابغى احجز عند دكتور قلب` | Starts booking with cardiology already selected |
| `ابي الساعة ١١ يوم الاحد` | During booking, fills the day and time in one message |
| `الغاء موعد` | Asks for the patient's phone number, finds their bookings and cancels the chosen one |
| `متى تجهز نتائج تحليلي` | Lab test list plus typical turnaround times |
| `فيه موقف سيارات` | Answered directly from the FAQ |
| `ابني ما يتنفس` | Immediate emergency response (call 997) |
| `فحص الأعراض` | Starts the guided symptom triage flow |

---

## Tests

```bash
python3 -m pytest tests/ -v
```

The suite has 600+ tests:
- Most are pure-function tests that don't need the model or the network.
- A few use the seeded demo database.
- Tests that use the classifier need the trained weights in `model/`.

CI runs the suite on every push to `main` (`.github/workflows/ci.yml`).

### Model evaluation

```bash
python3 benchmark/eval.py               # accuracy / F1 on the held-out test split
python3 benchmark/regression_check.py   # 129-phrase regression suite, grouped by severity
python3 benchmark/gate.py               # compares against the last accepted round; exits non-zero if anything regressed
```

---

## Project structure

```
api/            Flask app (all HTTP endpoints) and the gunicorn entrypoint
chatbot/        Pipeline, pre-classifier, handlers, multi-turn flows, Gemini fallback,
                auth, voice, triage, explainability, analytics, follow-up notifications
data/           Training data, fixed train/test split, database seed script
model/          AraBERT config and tokenizer (weights not included)
notebooks/      Colab notebooks for training and cross-validation
benchmark/      Per-version benchmark writeups, eval/regression/gate scripts
eval/           promptfoo end-to-end eval config
ui/             RTL chat UI, staff dashboard, booking status page, service worker
tests/          pytest suite
```

---

## Tech stack

- **Backend:** Python, Flask, SQLite
- **NLP:** Hugging Face Transformers (AraBERT), PyTorch, sentence-transformers, Captum
- **LLM:** Google Gemini (`google-genai`), for the fallback, lab-report reading and analytics questions
- **Speech:** faster-whisper (local transcription)
- **Auth and security:** PyJWT, Werkzeug password hashing, Fernet encryption for stored chat text
- **Frontend:** vanilla HTML/CSS/JS, no build step, installable as a PWA
- **Infrastructure:** Docker, GitHub Actions, APScheduler

---

## Known limitations

- **Arabic-first.** Messages with no Arabic in them go straight to the Gemini fallback. The rules, FAQ matching and classifier are Arabic-only.
- **Small training set.** At about 80 samples per intent, retraining is fragile: fixing one intent boundary often shifts others. `benchmark/1.13/` documents three rejected attempts at one narrow fix.
- **Synthetic no-show data.** The no-show risk model trains on synthetic data to demonstrate the technique. It makes no claim of real predictive accuracy.
- **Phone number as identity.** Anonymous booking lookup and cancellation identify the patient by phone number only. Signing in gives stronger identity, but isn't required.
