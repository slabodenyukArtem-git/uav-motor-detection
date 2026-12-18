"""Simulation for motor error detection testing."""

from __future__ import annotations

from typing import Optional, List, Dict
import numpy as np

from .wear_model import WearModel, WearState
from .feature_extractor import FeatureExtractor
from .classifier import MotorClassifier, Prediction
from .agent import MotorAgent, DiagnosticReport


class MotorSimulation:
    """
    Simulates motor sensor data with injected faults.

    Generates realistic sensor streams for testing
    the motor detection pipeline.
    """

    def __init__(self, seed: Optional[int] = None) -> None:
        if seed is not None:
            np.random.seed(seed)
        self.wear_model = WearModel(seed=seed)
        self.feature_extractor = FeatureExtractor()
        self.classifier = MotorClassifier()

    def generate_sensor_stream(
        self,
        hours: float,
        fault_type: Optional[str] = None,
        fault_severity: float = 0.5,
        sample_rate: float = 1000.0,
        duration: float = 1.0,
    ) -> Dict:
        """
        Generate a sensor stream with optional fault injection.

        Args:
            hours: Flight hours at which to simulate
            fault_type: Type of fault ("bearing", "winding", "none")
            fault_severity: Fault severity (0.0 to 1.0)
            sample_rate: Sample rate in Hz
            duration: Duration in seconds

        Returns:
            Dict with sensor data and analysis results
        """
        load_factor = 1.0 + fault_severity * 0.5

        # Get wear state
        wear_state = self.wear_model.simulate_wear(hours, load_factor)

        # Generate synthetic sensor data
        n_samples = int(sample_rate * duration)

        # Vibration data
        base_freq = 50  # Hz
        vibration = np.sin(2 * np.pi * base_freq * np.arange(n_samples) / sample_rate)
        vibration += np.random.normal(0, 0.1 + fault_severity * 0.5, n_samples)
        if fault_type == "bearing":
            # Add bearing fault frequency
            bearing_freq = base_freq * 3
            vibration += 0.5 * fault_severity * np.sin(
                2 * np.pi * bearing_freq * np.arange(n_samples) / sample_rate
            )

        # Temperature data
        base_temp = 40 + wear_state.temperature_bias
        temperature = base_temp + np.random.normal(0, 0.5, n_samples)
        # Add slight upward trend
        temperature += np.linspace(0, fault_severity * 2, n_samples)

        # Current data
        base_current = 5.0 + wear_state.winding_resistance_increase * 0.1
        current = base_current + np.random.normal(0, 0.2, n_samples)
        if fault_type == "winding":
            current += fault_severity * np.random.normal(0, 1, n_samples)

        # RPM data
        base_rpm = 3000 - wear_state.bearing_wear * 200
        rpm = base_rpm + np.random.normal(0, 10 + fault_severity * 50, n_samples)

        # Extract features and classify
        features = self.feature_extractor.extract_features(
            vibration, temperature, current, rpm,
        )
        prediction = self.classifier.predict(features)

        return {
            "hours": hours,
            "fault_type": fault_type or "none",
            "fault_severity": fault_severity,
            "wear_state": wear_state,
            "features": features.to_dict(),
            "prediction": prediction.to_dict(),
            "sensor_data": {
                "vibration_rms": round(float(np.sqrt(np.mean(vibration ** 2))), 4),
                "temperature_mean": round(float(np.mean(temperature)), 2),
                "current_mean": round(float(np.mean(current)), 4),
                "rpm_mean": round(float(np.mean(rpm)), 2),
                "n_samples": n_samples,
            },
        }

    def run_fault_injection_test(
        self,
        hours: float = 200,
        fault_types: Optional[List[str]] = None,
        severities: Optional[List[float]] = None,
    ) -> List[Dict]:
        """
        Run a fault injection test with various fault types and severities.

        Args:
            hours: Flight hours for simulation
            fault_types: List of fault types to test
            severities: List of severity levels

        Returns:
            List of simulation results
        """
        if fault_types is None:
            fault_types = ["none", "bearing", "winding"]
        if severities is None:
            severities = [0.0, 0.3, 0.6, 0.9]

        results = []
        for fault_type in fault_types:
            for severity in severities:
                result = self.generate_sensor_stream(
                    hours=hours,
                    fault_type=fault_type,
                    fault_severity=severity,
                )
                results.append(result)

        return results

    def run_lifecycle_test(
        self,
        max_hours: float = 500,
        step: float = 25,
    ) -> List[Dict]:
        """
        Simulate a motor's entire lifecycle from new to worn.

        Args:
            max_hours: Maximum flight hours
            step: Step size

        Returns:
            List of simulation results at each step
        """
        results = []
        for hours in np.arange(0, max_hours + step, step):
            result = self.generate_sensor_stream(hours=hours, fault_type="none")
            results.append(result)
        return results
