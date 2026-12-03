from chatbot.no_show_model import extract_features, predict_risk, _parse_hour, _WEEKDAY_INDEX
from chatbot.db import get_db


def test_parse_hour_am():
    assert _parse_hour("7:15 صباحاً") == 7


def test_parse_hour_pm():
    assert _parse_hour("2:00 م") == 14


def test_parse_hour_falls_back_on_unparseable_text():
    assert _parse_hour("غير واضح") == 10


def test_parse_hour_falls_back_on_none():
    assert _parse_hour(None) == 10


def test_extract_features_known_specialty():
    booking = {
        "preferred_day": "الاثنين", "preferred_time": "9:00 ص",
        "preferred_date": "2026-10-01", "created_at": "2026-09-20", "specialty": "أعصاب",
    }
    features = extract_features(booking)
    assert features[0] == _WEEKDAY_INDEX["الاثنين"]
    assert features[2] == 11  # lead_time_days: Sep 20 -> Oct 1


def test_extract_features_unknown_specialty_does_not_crash():
    booking = {"preferred_day": "الأحد", "preferred_time": "10:00 ص", "preferred_date": "2026-09-25", "created_at": "2026-09-22", "specialty": "تخصص غير معروف"}
    features = extract_features(booking)
    assert features[3] == -1


def test_extract_features_missing_dates_uses_default_lead_time():
    booking = {"preferred_day": "الأحد", "preferred_time": "10:00 ص", "specialty": "باطنية"}
    features = extract_features(booking)
    assert features[2] == 3


def test_predict_risk_returns_probability_in_range():
    booking = {"preferred_day": "الأحد", "preferred_time": "10:00 ص", "preferred_date": "2026-09-25", "created_at": "2026-09-23", "specialty": "باطنية"}
    risk = predict_risk(booking)
    assert 0 <= risk <= 1


def test_long_lead_time_and_elective_specialty_scores_higher_than_short_and_routine():
    low = {"preferred_day": "الأحد", "preferred_time": "10:00 ص", "preferred_date": "2026-09-24", "created_at": "2026-09-23", "specialty": "باطنية"}
    high = {"preferred_day": "الاثنين", "preferred_time": "7:00 ص", "preferred_date": "2026-10-20", "created_at": "2026-09-22", "specialty": "نفسية"}
    assert predict_risk(high) > predict_risk(low)


def test_model_is_cached_across_calls():
    import chatbot.no_show_model as mod
    mod._model = None
    booking = {"preferred_day": "الأحد", "preferred_time": "10:00 ص", "preferred_date": "2026-09-25", "created_at": "2026-09-23", "specialty": "باطنية"}
    predict_risk(booking)
    first_model = mod._model
    predict_risk(booking)
    assert mod._model is first_model
