"""Tests for MotorClassifier and MotorAgent."""

import sys
import os
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from motor_detection.classifier import MotorClassifier, Prediction
from motor_detection.feature_extractor import FeatureExtractor
from motor_detection.agent import MotorAgent
from motor_detection.wear_model import WearModel


class TestMotorClassifier:
    def test_train_and_predict(self):
        classifier = MotorClassifier()
        accuracy = classifier.train(n_samples=500)
        assert 0 < accuracy <= 1.0
        assert classifier.is_trained is True

    def test_predict_healthy(self):
        classifier = MotorClassifier()
        classifier.train(n_samples=500)
        extractor = FeatureExtractor()
        from motor_detection.wear_model import WearState
        wear = WearState(
            hours_flown=10,
            bearing_wear=0.05,
            winding_resistance_increase=1,
            vibration_level=2,
            temperature_bias=1,
            brush_wear=0.02,
            commutator_erosion=0.01,
        )
        features = extractor.extract_from_wear_state(wear)
        prediction = classifier.predict(features)
        assert isinstance(prediction, Prediction)
        assert 0 <= prediction.confidence <= 1.0

    def test_predict_returns_error_type(self):
        classifier = MotorClassifier()
        classifier.train(n_samples=500)
        extractor = FeatureExtractor()
        wear_model = WearModel(seed=42)
        wear = wear_model.simulate_wear(200, load_factor=1.5)
        features = extractor.extract_from_wear_state(wear)
        prediction = classifier.predict(features)
        assert prediction.error_type in classifier.ERROR_TYPES

    def test_predict_from_array(self):
        classifier = MotorClassifier()
        classifier.train(n_samples=500)
        features_array = np.random.randn(9)
        prediction = classifier.predict_from_features_array(features_array)
        assert isinstance(prediction, Prediction)

    def test_prediction_to_dict(self):
        classifier = MotorClassifier()
        classifier.train(n_samples=500)
        extractor = FeatureExtractor()
        wear_model = WearModel(seed=42)
        wear = wear_model.simulate_wear(50)
        features = extractor.extract_from_wear_state(wear)
        prediction = classifier.predict(features)
        d = prediction.to_dict()
        assert "error_type" in d
        assert "confidence" in d
        assert "recommended_action" in d
        assert "health_score" in d


class TestMotorAgent:
    def test_analyze_motor(self):
        agent = MotorAgent(motor_id="test_motor")
        report = agent.analyze_motor(hours_flown=100)

        assert report.motor_id == "test_motor"
        assert 0 <= report.health_score <= 1.0
        assert len(report.detected_errors) >= 0
        assert report.prediction is not None
        assert report.maintenance_recommendation != ""

    def test_health_degrades_over_time(self):
        agent = MotorAgent(motor_id="degradation_test")
        report_new = agent.analyze_motor(hours_flown=10)
        report_old = agent.analyze_motor(hours_flown=300)

        assert report_old.health_score < report_new.health_score

    def test_analyze_history(self):
        agent = MotorAgent(motor_id="history_test")
        reports = agent.analyze_history(max_hours=200, step=50)

        assert len(reports) == 5  # 0, 50, 100, 150, 200
        assert reports[0].wear_state.hours_flown == 0
        assert reports[-1].wear_state.hours_flown == 200

    def test_health_trend(self):
        agent = MotorAgent(motor_id="trend_test")
        reports = agent.analyze_history(max_hours=300, step=100)
        trend = agent.get_health_trend(reports)

        assert "initial_health" in trend
        assert "current_health" in trend
        assert "min_health" in trend
        assert "avg_health" in trend
        assert trend["initial_health"] >= trend["current_health"]

    def test_latest_report(self):
        agent = MotorAgent(motor_id="latest_test")
        assert agent.get_latest_report() is None

        agent.analyze_motor(50)
        report = agent.get_latest_report()
        assert report is not None
        assert report.wear_state.hours_flown == 50

    def test_get_all_reports(self):
        agent = MotorAgent(motor_id="all_test")
        agent.analyze_motor(50)
        agent.analyze_motor(100)
        agent.analyze_motor(150)

        reports = agent.get_all_reports()
        assert len(reports) == 3

    def test_report_to_dict(self):
        agent = MotorAgent(motor_id="dict_test")
        report = agent.analyze_motor(100)
        d = report.to_dict()
        assert "motor_id" in d
        assert "health_score" in d
        assert "detected_errors" in d
        assert "maintenance_recommendation" in d
