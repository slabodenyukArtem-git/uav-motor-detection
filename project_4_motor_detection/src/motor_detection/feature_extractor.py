"""Feature extractor for motor sensor data."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional
import numpy as np
from scipy import signal
from scipy import stats


@dataclass
class FeatureVector:
    """Extracted features from motor sensor data."""
    vibration_fft_mean: float  # Mean of vibration FFT
    vibration_fft_std: float  # Std of vibration FFT
    vibration_peak_frequency: float  # Dominant frequency in vibration
    temperature_trend: float  # Linear trend of temperature
    current_draw_mean: float  # Mean current draw
    current_draw_std: float  # Std of current draw
    rpm_variance: float  # Variance in RPM readings
    kurtosis: float  # Kurtosis of vibration signal
    crest_factor: float  # Crest factor of vibration signal
    feature_names: List[str] = field(default_factory=list)

    def to_array(self) -> np.ndarray:
        """Convert to numpy array for ML models."""
        return np.array([
            self.vibration_fft_mean,
            self.vibration_fft_std,
            self.vibration_peak_frequency,
            self.temperature_trend,
            self.current_draw_mean,
            self.current_draw_std,
            self.rpm_variance,
            self.kurtosis,
            self.crest_factor,
        ])

    def to_dict(self) -> dict:
        return {
            "vibration_fft_mean": round(self.vibration_fft_mean, 4),
            "vibration_fft_std": round(self.vibration_fft_std, 4),
            "vibration_peak_frequency": round(self.vibration_peak_frequency, 2),
            "temperature_trend": round(self.temperature_trend, 4),
            "current_draw_mean": round(self.current_draw_mean, 4),
            "current_draw_std": round(self.current_draw_std, 4),
            "rpm_variance": round(self.rpm_variance, 4),
            "kurtosis": round(self.kurtosis, 4),
            "crest_factor": round(self.crest_factor, 4),
        }


class FeatureExtractor:
    """
    Extracts diagnostic features from raw motor sensor data.

    Computes time-domain and frequency-domain features
    for motor health assessment.
    """

    FEATURE_NAMES = [
        "vibration_fft_mean",
        "vibration_fft_std",
        "vibration_peak_frequency",
        "temperature_trend",
        "current_draw_mean",
        "current_draw_std",
        "rpm_variance",
        "kurtosis",
        "crest_factor",
    ]

    def __init__(self, sample_rate: float = 1000.0) -> None:
        self.sample_rate = sample_rate

    def extract_features(
        self,
        vibration_data: np.ndarray,
        temperature_data: np.ndarray,
        current_data: np.ndarray,
        rpm_data: np.ndarray,
    ) -> FeatureVector:
        """
        Extract diagnostic features from raw sensor data.

        Args:
            vibration_data: Vibration signal (mm/s)
            temperature_data: Temperature readings (°C)
            current_data: Current draw readings (A)
            rpm_data: RPM readings

        Returns:
            FeatureVector with extracted features
        """
        # Vibration FFT features
        fft_values = np.abs(np.fft.rfft(vibration_data))
        fft_mean = float(np.mean(fft_values))
        fft_std = float(np.std(fft_values))

        # Peak frequency
        peak_idx = np.argmax(fft_values[1:]) + 1  # Skip DC component
        peak_frequency = peak_idx * self.sample_rate / len(vibration_data)

        # Time-domain vibration features
        kurt = float(stats.kurtosis(vibration_data))
        crest = float(np.max(np.abs(vibration_data)) / np.sqrt(np.mean(vibration_data ** 2)))

        # Temperature trend (linear regression slope)
        if len(temperature_data) > 1:
            x = np.arange(len(temperature_data))
            slope, _, _, _, _ = stats.linregress(x, temperature_data)
            temp_trend = float(slope)
        else:
            temp_trend = 0.0

        # Current features
        current_mean = float(np.mean(current_data))
        current_std = float(np.std(current_data))

        # RPM variance
        rpm_var = float(np.var(rpm_data))

        return FeatureVector(
            vibration_fft_mean=round(fft_mean, 4),
            vibration_fft_std=round(fft_std, 4),
            vibration_peak_frequency=round(peak_frequency, 2),
            temperature_trend=round(temp_trend, 4),
            current_draw_mean=round(current_mean, 4),
            current_draw_std=round(current_std, 4),
            rpm_variance=round(rpm_var, 4),
            kurtosis=round(kurt, 4),
            crest_factor=round(crest, 4),
            feature_names=self.FEATURE_NAMES,
        )

    def extract_from_wear_state(
        self,
        wear_state,  # WearState from wear_model
    ) -> FeatureVector:
        """
        Extract features directly from a WearState.

        Generates synthetic sensor data based on wear state
        for testing and simulation purposes.
        """
        np.random.seed(int(wear_state.hours_flown * 100))

        # Generate synthetic sensor data based on wear state
        n_samples = 1000
        base_vibration = 1.5 + wear_state.vibration_level
        vibration = base_vibration + np.random.normal(0, 0.5, n_samples)

        base_temp = 40 + wear_state.temperature_bias
        temperature = base_temp + np.random.normal(0, 1, n_samples)

        base_current = 5.0 + wear_state.winding_resistance_increase * 0.1
        current = base_current + np.random.normal(0, 0.2, n_samples)

        base_rpm = 3000 - wear_state.bearing_wear * 200
        rpm = base_rpm + np.random.normal(0, 50, n_samples)

        return self.extract_features(vibration, temperature, current, rpm)
