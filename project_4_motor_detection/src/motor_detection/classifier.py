"""ML classifier for motor error detection."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

from .feature_extractor import FeatureExtractor, FeatureVector
from .wear_model import WearModel, WearState


@dataclass
class Prediction:
    """Result of a motor health prediction."""
    error_type: str  # "healthy", "bearing_wear", "winding_issue", "misalignment", "general_degradation"
    confidence: float  # 0.0 to 1.0
    recommended_action: str  # "continue_operation", "schedule_maintenance", "inspect_immediately", "replace_motor"
    health_score: float  # 0.0 to 1.0

    def to_dict(self) -> dict:
        return {
            "error_type": self.error_type,
            "confidence": round(self.confidence, 4),
            "recommended_action": self.recommended_action,
            "health_score": round(self.health_score, 4),
        }


class MotorClassifier:
    """
    ML-based classifier for motor error detection.

    Uses a Random Forest trained on synthetic wear data
    to classify motor health conditions.
    """

    ERROR_TYPES = ["healthy", "bearing_wear", "winding_issue", "misalignment", "general_degradation"]

    ACTION_MAP = {
        "healthy": "continue_operation",
        "bearing_wear": "schedule_maintenance",
        "winding_issue": "inspect_immediately",
        "misalignment": "schedule_maintenance",
        "general_degradation": "schedule_maintenance",
    }

    def __init__(self) -> None:
        self.classifier = RandomForestClassifier(
            n_estimators=100,
            max_depth=10,
            random_state=42,
            n_jobs=-1,
        )
        self.feature_extractor = FeatureExtractor()
        self.is_trained = False

    def generate_training_data(
        self,
        n_samples: int = 1000,
    ) -> tuple:
        """
        Generate synthetic training data from wear model.

        Returns:
            (X, y) where X is feature matrix and y is labels
        """
        wear_model = WearModel(seed=42)
        X = []
        y = []

        samples_per_class = n_samples // len(self.ERROR_TYPES)

        for error_type in self.ERROR_TYPES:
            for _ in range(samples_per_class):
                if error_type == "healthy":
                    hours = np.random.uniform(0, 50)
                    load = np.random.uniform(0.5, 1.0)
                elif error_type == "bearing_wear":
                    hours = np.random.uniform(100, 300)
                    load = np.random.uniform(1.0, 1.5)
                elif error_type == "winding_issue":
                    hours = np.random.uniform(80, 250)
                    load = np.random.uniform(1.2, 1.8)
                elif error_type == "misalignment":
                    hours = np.random.uniform(50, 200)
                    load = np.random.uniform(0.8, 1.3)
                else:  # general_degradation
                    hours = np.random.uniform(150, 400)
                    load = np.random.uniform(1.0, 1.5)

                wear_state = wear_model.simulate_wear(hours, load)
                features = self.feature_extractor.extract_from_wear_state(wear_state)
                X.append(features.to_array())
                y.append(self.ERROR_TYPES.index(error_type))

        return np.array(X), np.array(y)

    def train(self, n_samples: int = 1000) -> float:
        """
        Train the classifier on synthetic data.

        Args:
            n_samples: Number of training samples

        Returns:
            Training accuracy
        """
        X, y = self.generate_training_data(n_samples)

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y,
        )

        self.classifier.fit(X_train, y_train)
        accuracy = self.classifier.score(X_test, y_test)
        self.is_trained = True

        return accuracy

    def predict(self, features: FeatureVector) -> Prediction:
        """
        Predict motor health from extracted features.

        Args:
            features: FeatureVector from FeatureExtractor

        Returns:
            Prediction with error type, confidence, and recommendation
        """
        if not self.is_trained:
            self.train()

        feature_array = features.to_array().reshape(1, -1)
        prediction = self.classifier.predict(feature_array)[0]
        probabilities = self.classifier.predict_proba(feature_array)[0]
        confidence = float(np.max(probabilities))

        error_type = self.ERROR_TYPES[prediction]

        # Calculate health score
        if error_type == "healthy":
            health_score = 0.8 + confidence * 0.2
        else:
            health_score = max(0.0, 1.0 - confidence - 0.2)

        return Prediction(
            error_type=error_type,
            confidence=round(confidence, 4),
            recommended_action=self.ACTION_MAP.get(error_type, "inspect_immediately"),
            health_score=round(health_score, 4),
        )

    def predict_from_features_array(self, features_array: np.ndarray) -> Prediction:
        """Predict from a raw numpy feature array."""
        feature_names = FeatureExtractor.FEATURE_NAMES
        fv = FeatureVector(
            vibration_fft_mean=float(features_array[0]),
            vibration_fft_std=float(features_array[1]),
            vibration_peak_frequency=float(features_array[2]),
            temperature_trend=float(features_array[3]),
            current_draw_mean=float(features_array[4]),
            current_draw_std=float(features_array[5]),
            rpm_variance=float(features_array[6]),
            kurtosis=float(features_array[7]),
            crest_factor=float(features_array[8]),
            feature_names=feature_names,
        )
        return self.predict(fv)
