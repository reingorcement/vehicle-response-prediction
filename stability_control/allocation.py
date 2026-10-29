"""Jointly feasible residual control; final CarSim commands remain five physical channels."""
import math

import numpy as np


def _vector(value, size, name):
    result = np.asarray(value, dtype=np.float64)
    if result.shape != (size,) or not np.isfinite(result).all():
        raise ValueError(f"{name} must be a finite vector with {size} elements")
    return result


def project_zero_sum_box(proposal, low, high):
    """Euclidean projection onto box bounds intersected with sum(x)=0.

    Independent clipping after subtracting the mean does not preserve zero sum.
    The Lagrange multiplier below enforces both constraints at the same time.
    """
    proposal, low, high = (_vector(x, 4, name) for x, name in
                           ((proposal, "proposal"), (low, "lower bounds"), (high, "upper bounds")))
    # Saturated wheel values can differ by one floating-point ulp after adding
    # and subtracting the baseline. Collapse only these numerical inversions.
    if np.any(low > high+1e-9) or low.sum() > 1e-9 or high.sum() < -1e-9:
        raise ValueError("No zero-sum residual allocation satisfies the supplied bounds")
    crossing = low > high
    midpoint = (low+high)/2
    low, high = np.where(crossing, midpoint, low), np.where(crossing, midpoint, high)
    if np.all(proposal >= low) and np.all(proposal <= high) and abs(proposal.sum()) <= 1e-12:
        return proposal.copy()
    left, right = float(np.min(proposal-high)), float(np.max(proposal-low))
    for _ in range(80):
        multiplier = (left+right)/2
        candidate = np.clip(proposal-multiplier, low, high)
        if candidate.sum() > 0:
            left = multiplier
        else:
            right = multiplier
    result = np.clip(proposal-(left+right)/2, low, high)
    if abs(result.sum()) > 1e-8:
        raise ArithmeticError("Failed to satisfy the zero-sum torque constraint")
    return result


class ResidualAllocator:
    """Three independent zero-sum torque coordinates plus steering-wheel correction.

    Coordinates are front left/right difference, rear left/right difference,
    and front/rear redistribution. These produce four physical wheel corrections.
    Torque values refer to the final imported wheel/output-shaft channels, Nm.
    Steering corrections and commands are steering-wheel degrees, not road-wheel degrees.
    """
    action_dim = 4

    def __init__(self, vehicle, residual, dt):
        self.motor_limit = float(vehicle["torque_limit_nm"])
        self.total_steering_limit = float(vehicle["steering_limit_deg"])
        self.torque_limit = float(residual["torque_limit_nm"])
        self.torque_rate = float(residual["torque_rate_nm_s"])
        self.steering_limit = float(residual["steering_limit_deg"])
        self.steering_rate = float(residual["steering_rate_deg_s"])
        self.wheel_radius = float(vehicle["wheel_radius_m"])
        self.dt = float(dt)
        values = (self.motor_limit, self.total_steering_limit, self.torque_limit, self.torque_rate,
                  self.steering_limit, self.steering_rate, self.wheel_radius, self.dt)
        if not all(math.isfinite(v) and v > 0 for v in values):
            raise ValueError("Residual allocation limits, rates, radius and dt must be positive and finite")
        if self.total_steering_limit > 81 or self.steering_limit > self.total_steering_limit:
            raise ValueError("The final steering range must be at most 81 degrees and contain its residual range")
        self.reset()

    def reset(self):
        self.previous_torque_correction = np.zeros(4, dtype=np.float64)
        self.previous_steering_correction_deg = 0.0

    def base_total_bounds(self):
        """Total equal-split base torque bounds preserving the previous correction.

        Giving these bounds to the baseline PI guarantees at least one feasible
        solution for the next allocation without violating residual slew limits.
        """
        previous = self.previous_torque_correction
        low = 4*float(np.max(-self.motor_limit-previous))
        high = 4*float(np.min(self.motor_limit-previous))
        if low > high+1e-9:
            raise ArithmeticError("Previous residual leaves no feasible equal-split base torque")
        if low > high:
            low = high = (low+high)/2
        return low, high

    def _allocate_proposal(self, torque_proposed, steering_proposed, base_torque, driver_deg, commit):
        base = _vector(base_torque, 4, "base_torque")
        proposal = _vector(torque_proposed, 4, "torque_proposed")
        driver = float(driver_deg)
        steering_proposed = float(steering_proposed)
        if not math.isfinite(driver) or not math.isfinite(steering_proposed):
            raise ValueError("Steering inputs must be finite")
        if abs(driver)+self.steering_limit > self.total_steering_limit+1e-9:
            raise ValueError("Driver steering must leave the configured residual steering margin")
        if np.any(np.abs(base) > self.motor_limit+1e-9):
            raise ValueError("Baseline wheel torque exceeds the physical actuator limit")
        previous = self.previous_torque_correction
        delta = self.torque_rate*self.dt
        lower = np.maximum.reduce((np.full(4, -self.torque_limit), previous-delta, -self.motor_limit-base))
        upper = np.minimum.reduce((np.full(4, self.torque_limit), previous+delta, self.motor_limit-base))
        correction = project_zero_sum_box(proposal, lower, upper)
        previous_steer = self.previous_steering_correction_deg
        steer_delta = self.steering_rate*self.dt
        steer_low = max(-self.steering_limit, previous_steer-steer_delta, -self.total_steering_limit-driver)
        steer_high = min(self.steering_limit, previous_steer+steer_delta, self.total_steering_limit-driver)
        if steer_low > steer_high+1e-9:
            raise ValueError("No steering correction satisfies magnitude, total-angle and slew constraints")
        steering = float(np.clip(steering_proposed, min(steer_low, steer_high), steer_high))
        actual = np.concatenate((base+correction, [driver+steering]))
        if np.any(np.abs(actual[:4]) > self.motor_limit+1e-8) or abs(actual[-1]) > self.total_steering_limit+1e-8:
            raise ArithmeticError("Residual allocation exceeded an actuator limit")
        constraints = {
            "torque_sum_error_nm": float(correction.sum()),
            "longitudinal_force_proxy_change_n": float(correction.sum()/self.wheel_radius),
            "max_torque_correction_change_nm": float(np.abs(correction-previous).max()),
            "steering_correction_change_deg": float(abs(steering-previous_steer)),
            "torque_limited": bool(not np.allclose(correction, proposal, rtol=0, atol=1e-9)),
            "steering_limited": bool(not math.isclose(steering, steering_proposed, rel_tol=0, abs_tol=1e-9)),
            "motor_saturated": bool(np.any(np.abs(actual[:4]) >= self.motor_limit-1e-8)),
        }
        result = {
            "torque_proposed": proposal.copy(),
            "torque_correction": correction.copy(),
            "steering_proposed_deg": steering_proposed,
            "steering_correction_deg": steering,
            "action_native": actual,
            "constraints": constraints,
        }
        if commit:
            self.previous_torque_correction = correction.copy()
            self.previous_steering_correction_deg = steering
        return result

    def allocate(self, action, base_torque, driver_deg, commit=True):
        action = _vector(action, self.action_dim, "action")
        if np.any(np.abs(action) > 1.000001):
            raise ValueError("Normalized residual action must be in [-1, 1]")
        front, rear, axle, steering = np.clip(action, -1, 1)
        proposal = self.torque_limit*np.array([axle-front, axle+front, -axle-rear, -axle+rear])
        return self._allocate_proposal(proposal, steering*self.steering_limit, base_torque, driver_deg, commit)

    def preview(self, base_torque, driver_deg):
        """Apply current constraints to a held previous residual without changing state."""
        return self._allocate_proposal(self.previous_torque_correction,
            self.previous_steering_correction_deg, base_torque, driver_deg, commit=False)
