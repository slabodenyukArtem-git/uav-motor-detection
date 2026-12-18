"""Tests for WearModel."""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from motor_detection.wear_model import WearModel, WearState


class TestWearState:
    def test_health_score_new_motor(self):
        wear = WearState(
            hours_flown=0,
            bearing_wear=0,
            winding_resistance_increase=0,
            vibration_level=1.5,
            temperature_bias=0,
            brush_wear=0,
            commutator_erosion=0,
        )
        assert wear.health_score > 0.9

    def test_health_score_worn_motor(self):
        wear = WearState(
            hours_flown=400,
            bearing_wear=0.8,
            winding_resistance_increase=35,
            vibration_level=12,
            temperature_bias=18,
            brush_wear=0.7,
            commutator_erosion=0.6,
        )
        assert wear.health_score < 0.5

    def test_health_score_bounds(self):
        wear = WearState(
            hours_flown=0,
            bearing_wear=0.5,
            winding_resistance_increase=20,
            vibration_level=5,
            temperature_bias=5,
            brush_wear=0.5,
            commutator_erosion=0.5,
        )
        assert 0 <= wear.health_score <= 1


class TestWearModel:
    def test_new_motor(self):
        model = WearModel(seed=42)
        wear = model.simulate_wear(0)
        assert wear.bearing_wear == 0
        assert wear.winding_resistance_increase == 0

    def test_wear_increases_with_hours(self):
        model = WearModel(seed=42)
        wear_100 = model.simulate_wear(100)
        wear_200 = model.simulate_wear(200)
        assert wear_200.bearing_wear > wear_100.bearing_wear
        assert wear_200.vibration_level > wear_100.vibration_level

    def test_heavy_load_increases_wear(self):
        model = WearModel(seed=42)
        normal = model.simulate_wear(100, load_factor=1.0)
        heavy = model.simulate_wear(100, load_factor=2.0)
        assert heavy.bearing_wear > normal.bearing_wear

    def test_exponential_bearing_wear(self):
        """Bearing wear should follow exponential curve."""
        model = WearModel(seed=42)
        w1 = model.simulate_wear(50)
        w2 = model.simulate_wear(100)
        w3 = model.simulate_wear(200)
        # Exponential: each step adds more wear
        assert w2.bearing_wear > w1.bearing_wear
        assert w3.bearing_wear > w2.bearing_wear

    def test_is_critical(self):
        model = WearModel(seed=42)
        # Normal motor
        wear = model.simulate_wear(50)
        assert not model.is_critical(wear)

        # Severely worn motor
        critical_wear = WearState(
            hours_flown=400,
            bearing_wear=0.9,
            winding_resistance_increase=45,
            vibration_level=15,
            temperature_bias=20,
            brush_wear=0.9,
            commutator_erosion=0.8,
        )
        assert model.is_critical(critical_wear) is True

    def test_remaining_useful_life(self):
        model = WearModel(seed=42)
        wear = model.simulate_wear(50)
        rul = model.get_remaining_useful_life(wear)
        assert rul > 0

        worn = model.simulate_wear(350)
        rul_worn = model.get_remaining_useful_life(worn)
        assert rul_worn < rul  # Worn motor has less RUL
