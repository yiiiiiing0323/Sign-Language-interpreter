"""Facial expression features and temporal smoothing.

The expression pipeline is deliberately independent from the LSTM tensor.
The existing model contract stays at 218 dimensions; facial expressions are
used as rule/LLM metadata so adding or tuning an expression cannot invalidate
the trained gesture model.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Mapping, Optional, Union

import math


def _distance(a: Any, b: Any) -> float:
    dx = float(a.x) - float(b.x)
    dy = float(a.y) - float(b.y)
    dz = float(getattr(a, "z", 0.0)) - float(getattr(b, "z", 0.0))
    return math.sqrt(dx * dx + dy * dy + dz * dz)


def _clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, float(value)))


def _ramp(value: float, start: float, end: float) -> float:
    if end <= start:
        return 1.0 if value >= end else 0.0
    return _clamp((value - start) / (end - start))


def _inverse_ramp(value: float, start: float, end: float) -> float:
    return 1.0 - _ramp(value, start, end)


def _landmarks_from_result(face_results: Any):
    if face_results is None:
        return None
    faces = getattr(face_results, "multi_face_landmarks", None)
    if not faces:
        return None
    first = faces[0]
    landmarks = getattr(first, "landmark", None)
    if not landmarks or len(landmarks) <= 454:
        return None
    return landmarks


FeatureValue = Union[float, bool]


def extract_facial_geometry_features(face_results: Any) -> Dict[str, FeatureValue]:
    """Extract scale-normalized facial geometry from a Face Mesh result.

    The values are normalized by face width/height, so thresholds are less
    sensitive to camera distance. Missing faces return a complete, safe
    default dictionary rather than raising inside the camera loop.
    """

    defaults: Dict[str, FeatureValue] = {
        "face_detected_FACE": False,
        "face_mouth_width_ratio_FACE": 0.0,
        "face_mouth_open_ratio_FACE": 0.0,
        "face_mouth_corner_lift_FACE": 0.0,
        "face_brow_inner_distance_ratio_FACE": 0.0,
        "face_brow_eye_gap_ratio_FACE": 0.0,
        "is_smiling_FACE": False,
    }
    lms = _landmarks_from_result(face_results)
    if lms is None:
        return defaults

    # MediaPipe Face Mesh indices. The selected points are stable contour,
    # mouth, eyebrow and eye landmarks and do not require refine_landmarks.
    face_width = max(_distance(lms[234], lms[454]), 1e-6)
    face_height = max(_distance(lms[10], lms[152]), 1e-6)

    mouth_width = _distance(lms[61], lms[291]) / face_width
    mouth_open = _distance(lms[13], lms[14]) / face_height
    mouth_center_y = (float(lms[13].y) + float(lms[14].y)) / 2.0
    corners_y = (float(lms[61].y) + float(lms[291].y)) / 2.0
    corner_lift = (mouth_center_y - corners_y) / face_height

    # 55/285 are the inner brow points. 159/386 are upper eye points. Using
    # their average gives a coarse furrow/gap cue for an anger heuristic.
    brow_inner_distance = _distance(lms[55], lms[285]) / face_width
    brow_y = (float(lms[55].y) + float(lms[285].y)) / 2.0
    eye_y = (float(lms[159].y) + float(lms[386].y)) / 2.0
    brow_eye_gap = abs(brow_y - eye_y) / face_height

    defaults.update(
        {
            "face_detected_FACE": True,
            "face_mouth_width_ratio_FACE": round(mouth_width, 5),
            "face_mouth_open_ratio_FACE": round(mouth_open, 5),
            "face_mouth_corner_lift_FACE": round(corner_lift, 5),
            "face_brow_inner_distance_ratio_FACE": round(brow_inner_distance, 5),
            "face_brow_eye_gap_ratio_FACE": round(brow_eye_gap, 5),
            # Keep the original project behavior for existing Excel rules.
            "is_smiling_FACE": mouth_width > 0.42,
        }
    )
    return defaults


@dataclass
class FacialExpressionSnapshot:
    state: str = "unknown"
    confidence: float = 0.0
    face_detected: bool = False
    scores: Dict[str, float] = field(default_factory=dict)
    features: Dict[str, FeatureValue] = field(default_factory=dict)
    stable_frames: int = 0

    def as_dict(self) -> Dict[str, Any]:
        return {
            "state": self.state,
            "confidence": round(_clamp(self.confidence), 3),
            "face_detected": bool(self.face_detected),
            "scores": {key: round(_clamp(value), 3) for key, value in self.scores.items()},
            "stable_frames": int(self.stable_frames),
        }


class FacialExpressionTracker:
    """Smooth simple expressions while exposing stable rule and LLM values.

    This is intentionally conservative: a candidate must remain dominant for
    ``min_stable_frames`` before changing the public state. A single noisy
    frame therefore cannot alter the sentence sent to the LLM.
    """

    VERSION = "facial-expression-v1"

    def __init__(
        self,
        smoothing_alpha: float = 0.35,
        min_stable_frames: int = 3,
        activation_threshold: float = 0.58,
    ) -> None:
        self.smoothing_alpha = _clamp(smoothing_alpha, 0.05, 1.0)
        self.min_stable_frames = max(1, int(min_stable_frames))
        self.activation_threshold = _clamp(activation_threshold, 0.4, 0.95)
        self._smoothed_scores = {"happy": 0.0, "angry": 0.0}
        self._state = "unknown"
        self._pending_state: Optional[str] = None
        self._pending_frames = 0
        self._stable_frames = 0
        self._missing_frames = 0
        self._features: Dict[str, FeatureValue] = {}
        self._snapshot = FacialExpressionSnapshot()

    @staticmethod
    def _scores(features: Mapping[str, FeatureValue]) -> Dict[str, float]:
        if not features.get("face_detected_FACE", False):
            return {"happy": 0.0, "angry": 0.0}

        mouth_width = float(features.get("face_mouth_width_ratio_FACE", 0.0))
        corner_lift = float(features.get("face_mouth_corner_lift_FACE", 0.0))
        brow_distance = float(features.get("face_brow_inner_distance_ratio_FACE", 0.0))
        brow_gap = float(features.get("face_brow_eye_gap_ratio_FACE", 0.0))

        happy = 0.65 * _ramp(mouth_width, 0.39, 0.50) + 0.35 * _ramp(corner_lift, 0.015, 0.065)
        # A furrow is represented by the inner brows moving closer together
        # and down toward the eyes.  Express the inversion explicitly so a
        # normal, wide brow gap does not become an angry score of 1.0.
        brow_furrow = _ramp(0.28 - brow_distance, 0.0, 0.08)
        brow_lowering = _ramp(0.055 - brow_gap, 0.0, 0.035)
        angry = 0.60 * brow_furrow + 0.40 * brow_lowering
        return {"happy": _clamp(happy), "angry": _clamp(angry)}

    def update(self, face_results: Any) -> Dict[str, Any]:
        features = extract_facial_geometry_features(face_results)
        self._features = features
        detected = bool(features.get("face_detected_FACE", False))

        if detected:
            self._missing_frames = 0
            raw_scores = self._scores(features)
            alpha = self.smoothing_alpha
            for name, value in raw_scores.items():
                previous = self._smoothed_scores[name]
                self._smoothed_scores[name] = alpha * value + (1.0 - alpha) * previous
        else:
            self._missing_frames += 1
            decay = 1.0 - self.smoothing_alpha
            for name in self._smoothed_scores:
                self._smoothed_scores[name] *= decay

        happy = self._smoothed_scores["happy"]
        angry = self._smoothed_scores["angry"]
        strongest = max(happy, angry)
        candidate = "neutral"
        if detected and strongest >= self.activation_threshold:
            if happy >= angry + 0.08:
                candidate = "happy"
            elif angry >= happy + 0.08:
                candidate = "angry"

        if not detected and self._missing_frames >= self.min_stable_frames:
            candidate = "unknown"

        if candidate != self._state:
            if candidate == self._pending_state:
                self._pending_frames += 1
            else:
                self._pending_state = candidate
                self._pending_frames = 1
            if self._pending_frames >= self.min_stable_frames:
                self._state = candidate
                self._stable_frames = self._pending_frames
                self._pending_state = None
                self._pending_frames = 0
        else:
            self._pending_state = None
            self._pending_frames = 0
            self._stable_frames += 1

        if self._state == "unknown" and detected and self._stable_frames == 0:
            # The first valid face is usable as neutral context immediately;
            # expression labels still need the normal stability window.
            self._state = "neutral"
            self._stable_frames = 1

        confidence = 0.0 if self._state == "unknown" else (
            strongest if self._state in {"happy", "angry"} else max(0.0, 1.0 - strongest)
        )
        self._snapshot = FacialExpressionSnapshot(
            state=self._state,
            confidence=confidence,
            face_detected=detected,
            scores=dict(self._smoothed_scores),
            features=dict(features),
            stable_frames=self._stable_frames,
        )
        return self._snapshot.as_dict()

    def as_rule_features(self) -> Dict[str, Any]:
        """Return safe scalar values that can be referenced by Excel rules."""
        snapshot = self._snapshot
        visible_state = snapshot.state if snapshot.face_detected else "unknown"
        visible_confidence = snapshot.confidence if snapshot.face_detected else 0.0
        return {
            **self._features,
            "expression_state_FACE": visible_state,
            "expression_confidence_FACE": round(visible_confidence, 3),
            "expression_stable_frames_FACE": snapshot.stable_frames if snapshot.face_detected else 0,
            # Keep scalar score aliases available to the existing translator
            # and Excel rule path; the nested form remains available through
            # as_llm_summary().
            "face_smile_score_FACE": round(snapshot.scores.get("happy", 0.0), 3),
            "face_angry_score_FACE": round(snapshot.scores.get("angry", 0.0), 3),
            # A missing face must not keep an old expression rule alive while
            # the temporal smoother is waiting for the absence to stabilise.
            "is_happy_FACE": snapshot.face_detected and snapshot.state == "happy",
            "is_angry_FACE": snapshot.face_detected and snapshot.state == "angry",
        }

    def as_llm_summary(self) -> Dict[str, Any]:
        """Return a compact, stable, provider-independent LLM payload."""
        snapshot = self._snapshot
        return {
            "version": self.VERSION,
            "state": snapshot.state,
            "confidence": round(snapshot.confidence, 3),
            "face_detected": snapshot.face_detected,
            "stable_frames": snapshot.stable_frames,
            "scores": {
                "happy": round(snapshot.scores.get("happy", 0.0), 3),
                "angry": round(snapshot.scores.get("angry", 0.0), 3),
            },
        }

