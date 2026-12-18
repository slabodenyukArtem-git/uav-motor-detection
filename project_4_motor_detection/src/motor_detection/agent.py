"""AI Agent for motor health monitoring and error detection."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Dict
import numpy as np

from .wear_model import WearModel, WearState
from .feature_extractor import FeatureExtractor, FeatureVector
from .classifier import MotorClassifier, Prediction


@dataclass
class DiagnosticReport:
    """Complete diagnostic report for a motor."""
    motor_id: str
    health_score: float  # 0.0 to 1.0
    detected_errors: List[str] = field(default_factory=list)
    prediction: Optional[Prediction] = None
    wear_state: Optional[WearState] = None
    maintenance_recommendation: str = ""
    estimated_rul_hours: float = 0.0  # Remaining useful life
    analysis_timestamp: float = 0.0

    def to_dict(self) -> dict:
        return {
            "motor_id": self.motor_id,
            "health_score": round(self.health_score, 4),
            "detected_errors": self.detected_errors,
            "prediction": self.prediction.to_dict() if self.prediction else None,
            "wear_state": {
                "hours_flown": self.wear_state.hours_flown if self.wear_state else 0,
                "bearing_wear": self.wear_state.bearing_wear if self.wear_state else 0,
                "vibration_level": self.wear_state.vibration_level if self.wear_state else 0,
            } if self.wear_state else None,
            "maintenance_recommendation": self.maintenance_recommendation,
            "estimated_rul_hours": round(self.estimated_rul_hours, 1),
        }


class MotorAgent:
    """
    AI agent for continuous motor health monitoring.

    Orchestrates wear simulation, feature extraction,
    and ML-based error detection.
    """

    def __init__(
        self,
        motor_id: str = "motor_001",
        classifier: Optional[MotorClassifier] = None,
        wear_model: Optional[WearModel] = None,
    ) -> None:
        self.motor_id = motor_id
        self.classifier = classifier or MotorClassifier()
        self.wear_model = wear_model or WearModel()
        self.feature_extractor = FeatureExtractor()
        self._history: List[DiagnosticReport] = []

    def analyze_motor(
        self,
        hours_flown: float,
        load_factor: float = 1.0,
    ) -> DiagnosticReport:
        """
        Analyze motor health at a given flight hour.

        Args:
            hours_flown: Total flight hours
            load_factor: Operating load multiplier

        Returns:
            DiagnosticReport with full analysis
        """
        # Simulate wear
        wear_state = self.wear_model.simulate_wear(hours_flown, load_factor)

        # Extract features
        features = self.feature_extractor.extract_from_wear_state(wear_state)

        # Classify
        prediction = self.classifier.predict(features)

        # Build detected errors list
        detected_errors = []
        if wear_state.bearing_wear > 0.5:
            detected_errors.append("bearing_wear")
        if wear_state.winding_resistance_increase > 20:
            detected_errors.append("winding_degradation")
        if wear_state.vibration_level > 8:
            detected_errors.append("excessive_vibration")
        if wear_state.temperature_bias > 10:
            detected_errors.append("overheating")
        if self.wear_model.is_critical(wear_state):
            detected_errors.append("critical_condition")

        # Calculate RUL
        rul = self.wear_model.get_remaining_useful_life(wear_state)

        # Maintenance recommendation
        if prediction.error_type == "healthy":
            recommendation = "Continue normal operations. Next inspection in 50 hours."
        elif "critical_condition" in detected_errors:
            recommendation = "IMMEDIATE INSPECTION REQUIRED. Motor may fail within 10 hours."
        elif prediction.recommended_action == "schedule_maintenance":
            recommendation = f"Schedule maintenance within {int(rul)} hours of operation."
        else:
            recommendation = "Monitor closely. Schedule inspection within 25 hours."

        report = DiagnosticReport(
            motor_id=self.motor_id,
            health_score=prediction.health_score,
            detected_errors=detected_errors,
            prediction=prediction,
            wear_state=wear_state,
            maintenance_recommendation=recommendation,
            estimated_rul_hours=rul,
            analysis_timestamp=np.datetime64("now").astype(float),
        )

        self._history.append(report)
        return report

    def analyze_history(
        self,
        max_hours: float = 500,
        step: float = 50,
        load_factor: float = 1.0,
    ) -> List[DiagnosticReport]:
        """
        Analyze motor health over a range of flight hours.

        Args:
            max_hours: Maximum flight hours to analyze
            step: Step size between analyses
            load_factor: Operating load

        Returns:
            List of DiagnosticReports
        """
        reports = []
        for hours in np.arange(0, max_hours + step, step):
            report = self.analyze_motor(hours, load_factor)
            reports.append(report)
        return reports

    def get_health_trend(
        self,
        reports: List[DiagnosticReport],
    ) -> Dict[str, float]:
        """Get health trend statistics from a list of reports."""
        if not reports:
            return {}

        scores = [r.health_score for r in reports]
        return {
            "initial_health": scores[0],
            "current_health": scores[-1],
            "min_health": min(scores),
            "avg_health": round(np.mean(scores), 4),
            "health_degradation_rate": round(
                (scores[0] - scores[-1]) / max(reports[-1].wear_state.hours_flown, 1), 4
            ),
        }

    def get_latest_report(self) -> Optional[DiagnosticReport]:
        """Get the most recent diagnostic report."""
        return self._history[-1] if self._history else None

    def get_all_reports(self) -> List[DiagnosticReport]:
        """Get all diagnostic reports."""
        return list(self._history)
