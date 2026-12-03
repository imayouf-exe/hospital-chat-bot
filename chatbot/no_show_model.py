import re

import numpy as np
from sklearn.ensemble import RandomForestClassifier

from chatbot.db import get_db
from chatbot.logging_config import get_logger

logger = get_logger("no_show_model")

# PLAN_PHASE4_FINAL.md's no-show risk classifier (2026-09-22). chatbot_booking
# has no real "did the patient show up" history yet (no_show stays NULL until
# staff record an outcome) — there is currently no real labeled data to learn
# from. Rather than pretend otherwise, this trains on a small, explicitly
# synthetic dataset built from a documented, made-up pattern (longer lead
# time, very early slots, and a couple of more-elective specialties skew
# toward higher no-show risk) purely to demonstrate the technique. This is
# NOT derived from this hospital's actual patient behavior — there isn't any
# yet. Once enough real-labeled bookings exist (via PATCH /staff/bookings/
# <id> recording real outcomes), retraining on that real data instead of the
# synthetic set is the obvious next step, not attempted here.

_WEEKDAY_INDEX = {
    "الأحد": 0, "الاثنين": 1, "الثلاثاء": 2, "الأربعاء": 3,
    "الخميس": 4, "الجمعة": 5, "السبت": 6,
}
_SPECIALTIES = [
    "باطنية", "نساء وتوليد", "عظام وعمود فقري", "أطفال", "قلبية وصدرية",
    "جلدية وتجميل", "طوارئ وحوادث", "عيون", "مسالك بولية",
    "أنف وأذن وحنجرة", "أعصاب", "نفسية",
]
_ELECTIVE_SPECIALTIES = {"نفسية", "جلدية وتجميل"}  # synthetic pattern only, see module docstring above

_FEATURE_NAMES = ["weekday", "hour", "lead_time_days", "specialty_idx", "is_elective_specialty"]

_model = None


def _parse_hour(preferred_time: str | None) -> int:
    """Best-effort hour extraction from free text like '7:15 صباحاً' or
    '10:00 م' — falls back to 10 (a generic mid-morning default) if the text
    doesn't parse, rather than raising on real, messy booking data."""
    if not preferred_time:
        return 10
    m = re.search(r"(\d{1,2})", preferred_time)
    if not m:
        return 10
    hour = int(m.group(1))
    is_pm = bool(re.search(r"م|مساء|عصر|ظهر", preferred_time)) and "صباح" not in preferred_time
    if is_pm and hour < 12:
        hour += 12
    return min(hour, 23)


def extract_features(booking: dict) -> list[float]:
    weekday = _WEEKDAY_INDEX.get(booking.get("preferred_day"), 0)
    hour = _parse_hour(booking.get("preferred_time"))

    lead_time_days = 3  # sane default when dates are missing/unparseable
    try:
        from datetime import date
        preferred = date.fromisoformat(booking["preferred_date"])
        created = date.fromisoformat((booking.get("created_at") or "")[:10])
        lead_time_days = max(0, (preferred - created).days)
    except (KeyError, TypeError, ValueError):
        pass

    specialty = booking.get("specialty")
    specialty_idx = _SPECIALTIES.index(specialty) if specialty in _SPECIALTIES else -1
    is_elective = 1.0 if specialty in _ELECTIVE_SPECIALTIES else 0.0

    return [float(weekday), float(hour), float(lead_time_days), float(specialty_idx), is_elective]


def _generate_synthetic_training_data(n: int = 600, seed: int = 42):
    """Documented-fake data — see module docstring. Fixed seed for
    reproducibility, same discipline this project applies to real model
    training (chatbot/db.py's actual retrain history)."""
    rng = np.random.default_rng(seed)
    X, y = [], []
    for _ in range(n):
        weekday = rng.integers(0, 7)
        hour = rng.integers(7, 21)
        lead_time = rng.integers(0, 30)
        specialty_idx = rng.integers(0, len(_SPECIALTIES))
        is_elective = 1.0 if _SPECIALTIES[specialty_idx] in _ELECTIVE_SPECIALTIES else 0.0

        risk = 0.08 + 0.012 * lead_time + (0.15 if hour < 9 else 0) + 0.10 * is_elective
        risk += rng.normal(0, 0.05)
        no_show = 1 if rng.random() < min(max(risk, 0), 0.9) else 0

        X.append([float(weekday), float(hour), float(lead_time), float(specialty_idx), is_elective])
        y.append(no_show)
    return np.array(X), np.array(y)


def _get_model() -> RandomForestClassifier:
    global _model
    if _model is None:
        X, y = _generate_synthetic_training_data()
        _model = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42)
        _model.fit(X, y)
        logger.info("no_show_model_trained", extra={"n_samples": len(y)})
    return _model


def predict_risk(booking: dict) -> float:
    model = _get_model()
    features = np.array([extract_features(booking)])
    return round(float(model.predict_proba(features)[0][1]), 4)


def list_upcoming_with_risk(limit: int = 100) -> list[dict]:
    """Only bookings with no recorded outcome yet (no_show IS NULL) and a
    real preferred_date — a booking whose outcome is already known doesn't
    need a risk prediction."""
    rows = get_db().execute(
        "SELECT id, doctor_name, specialty, preferred_day, preferred_date, preferred_time, "
        "patient_phone, status, created_at, no_show "
        "FROM chatbot_booking WHERE no_show IS NULL AND status != 'ملغي' AND preferred_date IS NOT NULL "
        "ORDER BY preferred_date ASC LIMIT ?",
        (limit,),
    ).fetchall()
    results = []
    for r in rows:
        booking = dict(r)
        booking["no_show_risk"] = predict_risk(booking)
        results.append(booking)
    return results
