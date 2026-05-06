"""
fusion.py
---------
Rule-based multimodal fusion.
Combines emotion, drowsiness, head pose, and audio into a single
risk level and driver intention label.
"""

from dataclasses import dataclass


@dataclass
class FusionResult:
    risk_level: str        # SAFE | MODERATE | HIGH | CRITICAL
    intention:  str        # FORWARD | LEFT_TURN | RIGHT_TURN | DISTRACTED | UNKNOWN
    alert_msg:  str        # Human-readable alert
    color:      tuple      # BGR colour for OpenCV overlay


def fuse(
    emotion:      str,
    drowsy_status: str,
    head_dir:     str,
    audio_status: str,
) -> FusionResult:
    """
    Apply rule-based logic and return a FusionResult.

    Priority (highest → lowest):
      CRITICAL : drowsy
      HIGH     : angry + stress  |  head down while driving
      MODERATE : looking sideways  |  fear  |  moderate audio
      SAFE     : everything normal
    """

    # ── Intention from head direction ─────────────────────────────
    intention_map = {
        "LEFT":   "LEFT_TURN",
        "RIGHT":  "RIGHT_TURN",
        "DOWN":   "DISTRACTED",
        "CENTER": "FORWARD",
    }
    intention = intention_map.get(head_dir, "UNKNOWN")

    # ── Risk rules (evaluated top-to-bottom; first match wins) ────
    if drowsy_status == "DROWSY":
        return FusionResult(
            risk_level="CRITICAL",
            intention=intention,
            alert_msg="⚠ DROWSY! PULL OVER NOW!",
            color=(0, 0, 255),  # red
        )

    if head_dir == "DOWN":
        return FusionResult(
            risk_level="HIGH",
            intention="DISTRACTED",
            alert_msg="⚠ HEAD DOWN – Eyes on road!",
            color=(0, 60, 255),
        )

    if emotion in ("angry", "disgust") and audio_status == "STRESS":
        return FusionResult(
            risk_level="HIGH",
            intention=intention,
            alert_msg="⚠ AGGRESSIVE STATE detected",
            color=(0, 100, 255),
        )

    if head_dir in ("LEFT", "RIGHT") and emotion not in ("happy", "neutral"):
        return FusionResult(
            risk_level="MODERATE",
            intention=intention,
            alert_msg="! Distracted – head turned",
            color=(0, 200, 255),
        )

    if emotion in ("fear", "sad") or audio_status == "STRESS":
        return FusionResult(
            risk_level="MODERATE",
            intention=intention,
            alert_msg="! Elevated stress detected",
            color=(0, 200, 255),
        )

    if head_dir in ("LEFT", "RIGHT"):
        return FusionResult(
            risk_level="MODERATE",
            intention=intention,
            alert_msg="! Head turned – stay alert",
            color=(0, 200, 255),
        )

    # Default
    return FusionResult(
        risk_level="SAFE",
        intention=intention,
        alert_msg="All clear",
        color=(0, 200, 80),  # green
    )
