"""Lower-body S0 WBC isolation guard for Unitree G1 (29-DOF)."""

from __future__ import annotations

from typing import Dict, Mapping, Optional

from roboticx_sim_harness.core.g1_specs import (
    G1JointMapper,
    G1SafetyLimits,
    LowerBodyIsolationError,
)


class LowerBodyIsolationGuard:
    """Enforces strict isolation between S0 WBC (leg DOF 0-11) and Harness (upper 17 DOF)."""

    def __init__(
        self,
        mapper: Optional[G1JointMapper] = None,
        max_weight_ramp_rate_per_s: float = G1SafetyLimits.MAX_WEIGHT_RAMP_RATE_PER_S,
    ) -> None:
        self.mapper = mapper or G1JointMapper()
        self.max_weight_ramp_rate_per_s = float(max_weight_ramp_rate_per_s)

    def validate_command(
        self,
        q_target: Mapping[str, float],
        target_weight: float,
        prev_weight: float,
        dt_s: float,
    ) -> Dict[str, float]:
        """Validate upper-body command dict and rt/arm_sdk weight slot 29 ramp."""
        cleaned = self.mapper.validate_upper_body_dict(q_target)
        if not (0.0 <= target_weight <= 1.0):
            raise ValueError(
                f"rt/arm_sdk weight slot 29 must be within [0.0, 1.0], got {target_weight}."
            )
        if dt_s > 0.0:
            rate = abs(target_weight - prev_weight) / dt_s
            if rate > self.max_weight_ramp_rate_per_s + 1e-6:
                raise LowerBodyIsolationError(
                    f"arm_sdk weight ramp rate {rate:.3f}/s exceeds safety limit "
                    f"{self.max_weight_ramp_rate_per_s:.3f}/s."
                )
        return cleaned

    def clamp_weight_step(
        self, target_weight: float, prev_weight: float, dt_s: float
    ) -> float:
        """Rate-limit arm_sdk blending weight changes smoothly."""
        target = max(0.0, min(1.0, float(target_weight)))
        max_delta = self.max_weight_ramp_rate_per_s * max(0.0, float(dt_s))
        delta = max(-max_delta, min(max_delta, target - prev_weight))
        return max(0.0, min(1.0, prev_weight + delta))
