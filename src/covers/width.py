"""
Helpers for choosing interval-cover widths.

For fixed-cover persistence, the cover should stay fixed across all epsilon
values. A simple default is

    width = width_multiplier * max_epsilon

but this can easily produce only one interval if the projection range is small.

This module adds helpers for choosing a width from a desired target number of
pieces, while enforcing the current 1D path-nerve condition:

    width > 2 * max_epsilon
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class CoverWidthChoice:
    """
    container for choosing cover width
    """
    width: float
    target_num_pieces: int
    estimated_num_pieces: int
    projection_min: float
    projection_max: float
    projection_range: float
    max_epsilon: float
    min_allowed_width: float
    step: float
    feasible: bool
    reason: str

    def as_dict(self, prefix: str = "cover_width"):
        """
        cover width dictionary for tracking
        :param prefix: string to indicate cover_width
        :return: dict
        """
        return {
            f"{prefix}_width": self.width,
            f"{prefix}_target_num_pieces": self.target_num_pieces,
            f"{prefix}_estimated_num_pieces": self.estimated_num_pieces,
            f"{prefix}_projection_min": self.projection_min,
            f"{prefix}_projection_max": self.projection_max,
            f"{prefix}_projection_range": self.projection_range,
            f"{prefix}_max_epsilon": self.max_epsilon,
            f"{prefix}_min_allowed_width": self.min_allowed_width,
            f"{prefix}_step": self.step,
            f"{prefix}_feasible": self.feasible,
            f"{prefix}_reason": self.reason,
        }


def estimate_num_intervals(
    projection_range: float,
    width: float,
    epsilon: float,
) -> int:
    """
    Estimate number of intervals produced by the current interval-cover logic.

    The current cover uses interval step:

        step = width - epsilon

    where epsilon is the overlap parameter.

    For fixed-cover persistence, pass max_epsilon as epsilon.
    """
    projection_range = float(projection_range)
    width = float(width)
    epsilon = float(epsilon)

    if projection_range < 0:
        raise ValueError("projection_range must be nonnegative.")

    if width <= epsilon:
        raise ValueError("width must be larger than epsilon.")

    if projection_range == 0:
        return 1

    step = width - epsilon

    if step <= 0:
        raise ValueError("width - epsilon must be positive.")

    return int(np.ceil(projection_range / step)) + 1


def width_from_target_num_pieces(
    projection_values,
    *,
    max_epsilon: float,
    target_num_pieces: int,
    min_width_multiplier: float = 2.05,
) -> CoverWidthChoice:
    """
    Choose interval width to approximately target a desired number of pieces.

    Args:
        projection_values:
            1D array of scalar projection/filter values.

        max_epsilon:
            Maximum Rips epsilon in the persistence schedule. The fixed cover
            uses this as its overlap parameter.

        target_num_pieces:
            Desired number of intervals/pieces.

        min_width_multiplier:
            Enforces width >= min_width_multiplier * max_epsilon. Use a value
            slightly larger than 2 for the current path-nerve condition.

    Returns:
        CoverWidthChoice.

    Notes:
        This is approximate because the actual number of nonempty pieces also
        depends on data distribution, not just projection range.
    """
    values = np.asarray(projection_values, dtype=float)

    if values.ndim != 1:
        raise ValueError("projection_values must be one-dimensional.")

    if len(values) == 0:
        raise ValueError("projection_values cannot be empty.")

    if np.any(~np.isfinite(values)):
        raise ValueError("projection_values contains non-finite values.")

    max_epsilon = float(max_epsilon)

    if max_epsilon < 0:
        raise ValueError("max_epsilon must be nonnegative.")

    target_num_pieces = int(target_num_pieces)

    if target_num_pieces <= 0:
        raise ValueError("target_num_pieces must be positive.")

    if min_width_multiplier <= 1.0:
        raise ValueError("min_width_multiplier must be larger than 1.")

    projection_min = float(np.min(values))
    projection_max = float(np.max(values))
    projection_range = float(projection_max - projection_min)

    min_allowed_width = float(min_width_multiplier * max_epsilon)

    # Degenerate projection: one piece is unavoidable.
    if projection_range == 0.0:
        width = max(min_allowed_width, max_epsilon + 1e-12)
        return CoverWidthChoice(
            width=width,
            target_num_pieces=target_num_pieces,
            estimated_num_pieces=1,
            projection_min=projection_min,
            projection_max=projection_max,
            projection_range=projection_range,
            max_epsilon=max_epsilon,
            min_allowed_width=min_allowed_width,
            step=width - max_epsilon,
            feasible=target_num_pieces == 1,
            reason="degenerate_projection_range",
        )

    # Current interval count estimate:
    #
    #   num_pieces ≈ ceil(range / step) + 1
    #
    # For target m > 1, use:
    #
    #   step ≈ range / (m - 1)
    #
    # and since step = width - max_epsilon:
    #
    #   width ≈ max_epsilon + range / (m - 1)
    if target_num_pieces == 1:
        # Choose a width wide enough to cover everything in one interval.
        desired_step = projection_range
    else:
        desired_step = projection_range / float(target_num_pieces - 1)

    desired_width = max_epsilon + desired_step

    # Enforce path-nerve-compatible lower bound.
    width = max(desired_width, min_allowed_width)

    estimated_num_pieces = estimate_num_intervals(
        projection_range=projection_range,
        width=width,
        epsilon=max_epsilon,
    )

    feasible = estimated_num_pieces <= target_num_pieces

    if width == desired_width:
        reason = "target_width"
    else:
        reason = "min_width_constraint_active"

    return CoverWidthChoice(
        width=float(width),
        target_num_pieces=target_num_pieces,
        estimated_num_pieces=int(estimated_num_pieces),
        projection_min=projection_min,
        projection_max=projection_max,
        projection_range=projection_range,
        max_epsilon=max_epsilon,
        min_allowed_width=min_allowed_width,
        step=float(width - max_epsilon),
        feasible=bool(feasible),
        reason=reason,
    )


def width_from_multiplier(
    *,
    max_epsilon: float,
    width_multiplier: float = 4.0,
) -> CoverWidthChoice:
    """
    Simple width choice:

        width = width_multiplier * max_epsilon

    This is useful for keeping the previous behavior while returning a common
    CoverWidthChoice object.
    """
    max_epsilon = float(max_epsilon)
    width_multiplier = float(width_multiplier)

    if max_epsilon < 0:
        raise ValueError("max_epsilon must be nonnegative.")

    if width_multiplier <= 2.0:
        raise ValueError("width_multiplier must be > 2.0.")

    width = width_multiplier * max_epsilon

    return CoverWidthChoice(
        width=float(width),
        target_num_pieces=0,
        estimated_num_pieces=0,
        projection_min=0.0,
        projection_max=0.0,
        projection_range=0.0,
        max_epsilon=max_epsilon,
        min_allowed_width=2.0 * max_epsilon,
        step=float(width - max_epsilon),
        feasible=True,
        reason="width_multiplier",
    )
