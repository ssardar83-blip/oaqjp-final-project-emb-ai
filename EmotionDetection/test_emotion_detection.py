"""Unit tests for the emotion detector."""

import unittest
from unittest.mock import Mock, patch

import requests

from EmotionDetection.emotion_detection import emotion_detector


class TestEmotionDetector(unittest.TestCase):
    """Test successful responses and invalid inputs."""

    @patch("EmotionDetection.emotion_detection.requests.post")
    def test_dominant_joy(self, mock_post):
        response = Mock()
        response.status_code = 200
        response.json.return_value = {
            "emotionPredictions": [{
                "emotion": {
                    "anger": 0.01,
                    "disgust": 0.02,
                    "fear": 0.03,
                    "joy": 0.90,
                    "sadness": 0.04,
                }
            }]
        }
        mock_post.return_value = response
        result = emotion_detector("I love this")
        self.assertEqual(result["dominant_emotion"], "joy")
        self.assertEqual(result["joy"], 0.90)

    @patch("EmotionDetection.emotion_detection.requests.post")
    def test_dominant_anger(self, mock_post):
        response = Mock()
        response.status_code = 200
        response.json.return_value = {
            "emotionPredictions": [{
                "emotion": {
                    "anger": 0.90,
                    "disgust": 0.02,
                    "fear": 0.03,
                    "joy": 0.01,
                    "sadness": 0.04,
                }
            }]
        }
        mock_post.return_value = response
        self.assertEqual(
            emotion_detector("I am angry")["dominant_emotion"], "anger"
        )

    @patch("EmotionDetection.emotion_detection.requests.post")
    def test_dominant_disgust(self, mock_post):
        response = Mock()
        response.status_code = 200
        response.json.return_value = {
            "emotionPredictions": [{
                "emotion": {
                    "anger": 0.01,
                    "disgust": 0.90,
                    "fear": 0.03,
                    "joy": 0.02,
                    "sadness": 0.04,
                }
            }]
        }
        mock_post.return_value = response
        self.assertEqual(
            emotion_detector("That is disgusting")["dominant_emotion"],
            "disgust",
        )

    @patch("EmotionDetection.emotion_detection.requests.post")
    def test_dominant_fear(self, mock_post):
        response = Mock()
        response.status_code = 200
        response.json.return_value = {
            "emotionPredictions": [{
                "emotion": {
                    "anger": 0.01,
                    "disgust": 0.02,
                    "fear": 0.90,
                    "joy": 0.03,
                    "sadness": 0.04,
                }
            }]
        }
        mock_post.return_value = response
        self.assertEqual(
            emotion_detector("I am afraid")["dominant_emotion"], "fear"
        )

    @patch("EmotionDetection.emotion_detection.requests.post")
    def test_dominant_sadness(self, mock_post):
        response = Mock()
        response.status_code = 200
        response.json.return_value = {
            "emotionPredictions": [{
                "emotion": {
                    "anger": 0.01,
                    "disgust": 0.02,
                    "fear": 0.03,
                    "joy": 0.04,
                    "sadness": 0.90,
                }
            }]
        }
        mock_post.return_value = response
        self.assertEqual(
            emotion_detector("I am sad")["dominant_emotion"], "sadness"
        )

    @patch("EmotionDetection.emotion_detection.requests.post")
    def test_http_400(self, mock_post):
        response = Mock()
        response.status_code = 400
        mock_post.return_value = response
        self.assertIsNone(emotion_detector("invalid")["dominant_emotion"])

    def test_blank_input(self):
        self.assertIsNone(emotion_detector(" ")["dominant_emotion"])

    def test_none_input(self):
        self.assertIsNone(emotion_detector(None)["dominant_emotion"])

    @patch("EmotionDetection.emotion_detection.requests.post")
    def test_request_exception(self, mock_post):
        mock_post.side_effect = requests.RequestException("network issue")
        self.assertIsNone(emotion_detector("hello")["dominant_emotion"])


if __name__ == "__main__":
    unittest.main()
