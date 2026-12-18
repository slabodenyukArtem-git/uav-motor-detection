"""Wear model simulating motor part degradation over time."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional
import numpy as np


@dataclass
class WearState:
    """Current wear state of a motor."""
    hours_flown: float
    bearing_wear: float  # 0.0 (new) to 1.0 (failed)
    winding_resistance_increase: float  # percentage increase from baseline
    vibration_level: float  # mm/s RMS
    temperature_bias: float  # degrees C above normal
    brush_wear: float = 0.0  # 0.0 to 1.0
    commutator_erosion: float = 0.0  # 0.0 to 1.0

    @property
    def health_score(self) -> float:
        """Overall health score from 1.0 (perfect) to 0.0 (failed)."""
        components = [
            1.0 - self.bearing_wear,
            1.0 - min(self.winding_resistance_increase / 50, 1.0),
            1.0 - min(self.vibration_level / 15, 1.0),
            1.0 - min(self.temperature_bias / 20, 1.0),
            1.0 - self.brush_wear,
            1.0 - self.commutator_erosion,
        ]
        return round(max(0.0, min(1.0, np.mean(components))), 4)


class WearModel:
    """
    Simulates realistic motor part degradation over flight hours.

    Models exponential wear for bearings, linear increase for windings,
    and various degradation patterns for different parts.
    """

    # Failure thresholds for different parts
    BEARING_FAILURE_THRESHOLD = 0.85
    WINDING_FAILURE_THRESHOLD = 40.0  # % resistance increase
    VIBRATION_FAILURE_THRESHOLD = 11.0  # mm/s
    TEMPERATURE_FAILURE_THRESHOLD = 15.0  # °C above normal

    def __init__(self, seed: Optional[int] = None) -> None:
        if seed is not None:
            np.random.seed(seed)

    def simulate_wear(
        self,
        hours_flown: float,
        load_factor: float = 1.0,  # 1.0 = normal, >1.0 = heavy load
    ) -> WearState:
        """
        Simulate motor wear at a given number of flight hours.

        Args:
            hours_flown: Total flight hours
            load_factor: Operating load multiplier (affects wear rate)

        Returns:
            WearState with current degradation levels
        """
        # Bearing wear: exponential degradation
        bearing_wear = 1.0 - np.exp(-hours_flown / (200 / load_factor))
        bearing_wear = min(1.0, max(0.0, bearing_wear))

        # Winding resistance: linear increase with temperature cycling
        base_increase = hours_flown * 0.15 * load_factor
        # Add some noise
        noise = np.random.normal(0, base_increase * 0.05)
        winding_increase = max(0, base_increase + noise)

        # Vibration: increases with bearing wear and time
        base_vibration = 1.5 + hours_flown * 0.03 * load_factor
        bearing_contribution = bearing_wear * 10
        vibration = base_vibration + bearing_contribution
        vibration += abs(np.random.normal(0, 0.5))

        # Temperature bias: increases with winding resistance and bearing wear
        temp_bias = winding_increase * 0.2 + bearing_wear * 5
        temp_bias += abs(np.random.normal(0, 0.3))

        # Brush wear: linear for brushed motors
        brush_wear = min(1.0, hours_flown / 300 * load_factor)

        # Commutator erosion: accelerates with brush wear
        commutator_erosion = brush_wear ** 1.5 * 0.8

        return WearState(
            hours_flown=hours_flown,
            bearing_wear=round(bearing_wear, 4),
            winding_resistance_increase=round(winding_increase, 2),
            vibration_level=round(vibration, 2),
            temperature_bias=round(temp_bias, 2),
            brush_wear=round(brush_wear, 4),
            commutator_erosion=round(commutator_erosion, 4),
        )

    def get_remaining_useful_life(
        self,
        wear_state: WearState,
    ) -> float:
        """
        Estimate remaining useful life in hours.

        Uses the most critical component to determine RUL.
        """
        # Bearing failure
        if wear_state.bearing_wear > 0:
            bearing_rul = (self.BEARING_FAILURE_THRESHOLD - wear_state.bearing_wear) * 200
        else:
            bearing_rul = float("inf")

        # Winding failure
        if wear_state.winding_resistance_increase > 0:
            winding_rate = 0.15  # % per hour
            winding_rul = (self.WINDING_FAILURE_THRESHOLD - wear_state.winding_resistance_increase) / winding_rate
        else:
            winding_rul = float("inf")

        # Take the minimum (most critical)
        rul = min(bearing_rul, winding_rul, 999)
        return round(max(0, rul), 1)

    def is_critical(
        self,
        wear_state: WearState,
    ) -> bool:
        """Check if any component is in critical condition."""
        return (
            wear_state.bearing_wear >= self.BEARING_FAILURE_THRESHOLD
            or wear_state.winding_resistance_increase >= self.WINDING_FAILURE_THRESHOLD
            or wear_state.vibration_level >= self.VIBRATION_FAILURE_THRESHOLD
            or wear_state.temperature_bias >= self.TEMPERATURE_FAILURE_THRESHOLD
        )
