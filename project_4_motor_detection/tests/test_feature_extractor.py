"""Tests for FeatureExtractor."""

import sys
import os
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from motor_detection.feature_extractor import FeatureExtractor, FeatureVector


class TestFeatureVector:
    def test_to_array(self):
        fv = FeatureVector(
            vibration_fft_mean=1.0,
            vibration_fft_std=0.5,
            vibration_peak_frequency=50.0,
            temperature_trend=0.01,
            current_draw_mean=5.0,
            current_draw_std=0.2,
            rpm_variance=100,
            kurtosis=3.0,
            crest_factor=2.0,
        )
        arr = fv.to_array()
        assert len(arr) == 9
        assert arr[0] == 1.0

    def test_to_dict(self):
        fv = FeatureVector(
            vibration_fft_mean=1.0,
            vibration_fft_std=0.5,
            vibration_peak_frequency=50.0,
            temperature_trend=0.01,
            current_draw_mean=5.0,
            current_draw_std=0.2,
            rpm_variance=100,
            kurtosis=3.0,
            crest_factor=2.0,
        )
        d = fv.to_dict()
        assert "vibration_fft_mean" in d
        assert d["vibration_peak_frequency"] == 50.0


class TestFeatureExtractor:
    def test_extract_features(self):
        extractor = FeatureExtractor(sample_rate=1000)
        n = 1000
        vibration = np.sin(2 * np.pi * 50 * np.arange(n) / 1000) + np.random.normal(0, 0.1, n)
        temperature = 40 + np.random.normal(0, 1, n)
        current = 5.0 + np.random.normal(0, 0.2, n)
        rpm = 3000 + np.random.normal(0, 20, n)

        features = extractor.extract_features(vibration, temperature, current, rpm)
        assert isinstance(features, FeatureVector)
        assert features.vibration_fft_mean > 0
        assert features.current_draw_mean > 0

    def test_feature_names(self):
        extractor = FeatureExtractor()
        assert len(extractor.FEATURE_NAMES) == 9

    def test_extract_from_wear_state(self):
        extractor = FeatureExtractor()
        from motor_detection.wear_model import WearState
        wear = WearState(
            hours_flown=100,
            bearing_wear=0.3,
            winding_resistance_increase=15,
            vibration_level=5,
            temperature_bias=5,
            brush_wear=0.2,
            commutator_erosion=0.1,
        )
        features = extractor.extract_from_wear_state(wear)
        assert features.vibration_fft_mean > 0
        assert features.temperature_trend is not None

    def test_different_wear_states_produce_different_features(self):
        extractor = FeatureExtractor()
        from motor_detection.wear_model import WearState
        wear_new = WearState(
            hours_flown=10,
            bearing_wear=0.05,
            winding_resistance_increase=1,
            vibration_level=2,
            temperature_bias=1,
            brush_wear=0.02,
            commutator_erosion=0.01,
        )
        wear_old = WearState(
            hours_flown=300,
            bearing_wear=0.7,
            winding_resistance_increase=35,
            vibration_level=10,
            temperature_bias=15,
            brush_wear=0.6,
            commutator_erosion=0.5,
        )
        features_new = extractor.extract_from_wear_state(wear_new)
        features_old = extractor.extract_from_wear_state(wear_old)
        # Features should be different
        assert not np.allclose(features_new.to_array(), features_old.to_array())
