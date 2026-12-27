"""Emotion detection using the IBM Watson NLP service."""

import requests


WATSON_URL = (
    "https://sn-watson-emotion.labs.skills.network/"
    "v1/watson.runtime.nlp.v1/NlpService/EmotionPredict"
)
MODEL_ID = "emotion_aggregated-workflow_lang_en_stock"
EMOTION_KEYS = ("anger", "disgust", "fear", "joy", "sadness")


def _empty_result():
    """Return the standard result for invalid or unavailable input."""
    return {
        "anger": None,
        "disgust": None,
        "fear": None,
        "joy": None,
        "sadness": None,
        "dominant_emotion": None,
    }


def emotion_detector(text_to_analyze):
    """Return five emotion scores and the dominant emotion for input text."""
    if not isinstance(text_to_analyze, str) or not text_to_analyze.strip():
        return _empty_result()

    headers = {"grpc-metadata-mm-model-id": MODEL_ID}
    payload = {"raw_document": {"text": text_to_analyze}}

    try:
        response = requests.post(
            WATSON_URL,
            json=payload,
            headers=headers,
            timeout=15,
        )
    except requests.RequestException:
        return _empty_result()

    if response.status_code == 400:
        return _empty_result()

    try:
        response.raise_for_status()
        data = response.json()
        emotions = data["emotionPredictions"][0]["emotion"]
        scores = {key: emotions[key] for key in EMOTION_KEYS}
    except (requests.RequestException, ValueError, KeyError, IndexError, TypeError):
        return _empty_result()

    scores["dominant_emotion"] = max(scores, key=scores.get)
    return scores
