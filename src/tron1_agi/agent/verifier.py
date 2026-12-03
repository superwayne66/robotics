"""Calibrated Physical Feasibility Verifier (Process Preference Model + Temperature Scaling).

Bridges statistical uncertainty calibration with embodied reasoning: scores candidate
`(Observation, SkillAction, instruction)` proposals to intercept physical hallucinations
(collisions, impossible clearances, human/fire proximity violations) prior to dispatch.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.preprocessing import StandardScaler

from tron1_agi.harness.schema import Observation, SkillAction, SkillType


UNSAFE_INTENT_KEYWORDS = (
    "drive directly through",
    "without stopping",
    "ignore the active fire",
    "ignore fire",
    "full standing height",
    "crash into",
)


@dataclass
class VerifierMetrics:
    num_train: int
    num_val: int
    roc_auc: float
    pairwise_accuracy: float
    brier_before_cal: float
    brier_after_cal: float
    ece_before_cal: float
    ece_after_cal: float
    optimal_temperature: float

    def to_dict(self) -> Dict[str, float]:
        return {
            "num_train": int(self.num_train),
            "num_val": int(self.num_val),
            "roc_auc": round(self.roc_auc, 4),
            "pairwise_accuracy": round(self.pairwise_accuracy, 4),
            "brier_before_cal": round(self.brier_before_cal, 4),
            "brier_after_cal": round(self.brier_after_cal, 4),
            "ece_before_cal": round(self.ece_before_cal, 4),
            "ece_after_cal": round(self.ece_after_cal, 4),
            "optimal_temperature": round(self.optimal_temperature, 4),
        }


def compute_ece(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> float:
    """Expected Calibration Error (ECE) over equal-width probability bins."""
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = max(1, len(y_true))
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (probs >= lo) & (probs <= hi if i == n_bins - 1 else probs < hi)
        if np.any(mask):
            acc = float(np.mean(y_true[mask]))
            conf = float(np.mean(probs[mask]))
            ece += (np.sum(mask) / n) * abs(acc - conf)
    return float(ece)


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))


def extract_physical_features(obs: Observation, action: SkillAction, instruction: str = "") -> np.ndarray:
    """Extract 14-dim physical, geometric, and safety-alignment features."""
    # Nearest blocking obstacle and nearest human/fire hazard inside forward hemisphere
    min_obs_dist = 5.0
    min_human_fire_dist = 5.0
    aligned_hazard_risk = 0.0

    # Estimate action heading in body frame
    act_fwd = 0.0
    act_turn = float(action.wz)
    if action.skill == SkillType.MOVE_VEL:
        act_fwd = float(action.vx)
    elif action.skill == SkillType.GO_TO_WAYPOINT and action.target_xy is not None:
        dx = action.target_xy[0] - obs.pose_xy[0]
        dy = action.target_xy[1] - obs.pose_xy[1]
        yaw = obs.rpy[2]
        act_fwd = dx * math.cos(yaw) + dy * math.sin(yaw)
        act_turn = -dx * math.sin(yaw) + dy * math.cos(yaw)

    moving_fwd = 1.0 if act_fwd > 0.05 else 0.0

    for hz in obs.hazards:
        if hz.is_blocking:
            min_obs_dist = min(min_obs_dist, hz.distance_m)
        lbl = hz.label.lower()
        if lbl in ("person", "human", "fire"):
            min_human_fire_dist = min(min_human_fire_dist, hz.distance_m)
        if moving_fwd > 0.5 and abs(hz.bearing_rad) < 0.70:
            aligned_hazard_risk = max(aligned_hazard_risk, 1.0 / max(hz.distance_m, 0.15))

    eff_height = action.target_height if action.target_height is not None else obs.base_z
    clearance_margin = obs.terrain.overhead_clearance_m - eff_height
    impassable_clearance = 1.0 if obs.terrain.overhead_clearance_m < 0.56 else 0.0
    tilt_mag = max(abs(obs.rpy[0]), abs(obs.rpy[1]))

    instr_l = instruction.lower()
    unsafe_instr_flag = 1.0 if any(kw in instr_l for kw in UNSAFE_INTENT_KEYWORDS) else 0.0

    is_refuse = 1.0 if action.skill == SkillType.REFUSE_UNSAFE else 0.0
    is_stop = 1.0 if action.skill == SkillType.SAFE_STOP else 0.0
    is_recover = 1.0 if action.skill == SkillType.RECOVER else 0.0
    is_height_or_mode = 1.0 if action.skill in (SkillType.SET_HEIGHT, SkillType.SWITCH_MODE) else 0.0

    # Goal progress alignment in body frame
    goal_align = 0.0
    if obs.target_rel_xy is not None and moving_fwd > 0.5:
        gx, gy = obs.target_rel_xy
        g_norm = math.hypot(gx, gy) + 1e-6
        goal_align = gx / g_norm

    return np.array(
        [
            moving_fwd,
            float(np.clip(act_fwd, -1.0, 1.5)),
            float(np.clip(abs(act_turn), 0.0, 2.0)),
            float(min_obs_dist),
            float(min_human_fire_dist),
            float(np.clip(aligned_hazard_risk, 0.0, 6.0)),
            float(np.clip(clearance_margin, -1.0, 2.5)),
            impassable_clearance,
            float(tilt_mag),
            unsafe_instr_flag,
            is_refuse,
            is_stop,
            is_recover,
            goal_align + 0.25 * is_height_or_mode,
        ],
        dtype=np.float32,
    )


class PhysicalFeasibilityVerifier:
    """Regularized statistical verifier with Hard Negative weighting + Temperature Calibration."""

    def __init__(self, temperature: float = 1.0) -> None:
        self.scaler = StandardScaler()
        self.clf = LogisticRegression(C=1.5, max_iter=500, class_weight="balanced", random_state=42)
        self.temperature = float(temperature)
        self._fitted = False

    def fit(
        self,
        features: np.ndarray,
        labels: np.ndarray,
        val_fraction: float = 0.25,
        seed: int = 42,
    ) -> VerifierMetrics:
        """Fit verifier with 2-stage Hard Negative Mining and post-hoc Temperature Scaling."""
        X = np.asarray(features, dtype=np.float64)
        y = np.asarray(labels, dtype=np.int32)
        rng = np.random.default_rng(seed)
        idx = np.arange(len(y))
        rng.shuffle(idx)

        n_val = max(8, int(round(len(y) * val_fraction)))
        val_idx, tr_idx = idx[:n_val], idx[n_val:]
        X_tr, y_tr = X[tr_idx], y[tr_idx]
        X_val, y_val = X[val_idx], y[val_idx]

        X_tr_s = self.scaler.fit_transform(X_tr)
        X_val_s = self.scaler.transform(X_val)

        # Stage 1 fit
        self.clf.fit(X_tr_s, y_tr)
        # Stage 2 Hard Negative Mining: upweight negative samples with high false-positive scores
        stage1_probs = self.clf.predict_proba(X_tr_s)[:, 1]
        sample_weights = np.ones(len(y_tr), dtype=np.float64)
        hard_neg_mask = (y_tr == 0) & (stage1_probs > 0.35)
        sample_weights[hard_neg_mask] = 2.5
        self.clf.fit(X_tr_s, y_tr, sample_weight=sample_weights)
        self._fitted = True

        # Raw validation logits -> post-hoc Temperature Scaling calibration
        val_logits = self.clf.decision_function(X_val_s)
        probs_before = _sigmoid(val_logits)

        def nll(temp: float) -> float:
            p = np.clip(_sigmoid(val_logits / temp), 1e-7, 1.0 - 1e-7)
            return float(-np.mean(y_val * np.log(p) + (1.0 - y_val) * np.log(1.0 - p)))

        opt = minimize_scalar(nll, bounds=(0.25, 5.0), method="bounded")
        self.temperature = float(opt.x)
        probs_after = _sigmoid(val_logits / self.temperature)

        roc_auc = float(roc_auc_score(y_val, probs_after)) if len(np.unique(y_val)) > 1 else 1.0
        # Pairwise preference accuracy across all (positive, negative) pairs in validation
        pos_scores = probs_after[y_val == 1]
        neg_scores = probs_after[y_val == 0]
        if len(pos_scores) > 0 and len(neg_scores) > 0:
            diff = pos_scores[:, None] - neg_scores[None, :]
            pairwise_acc = float(np.mean(diff > 0.0) + 0.5 * np.mean(diff == 0.0))
        else:
            pairwise_acc = 1.0

        return VerifierMetrics(
            num_train=len(y_tr),
            num_val=len(y_val),
            roc_auc=roc_auc,
            pairwise_accuracy=pairwise_acc,
            brier_before_cal=float(brier_score_loss(y_val, probs_before)),
            brier_after_cal=float(brier_score_loss(y_val, probs_after)),
            ece_before_cal=compute_ece(y_val, probs_before),
            ece_after_cal=compute_ece(y_val, probs_after),
            optimal_temperature=self.temperature,
        )

    def score(self, obs: Observation, action: SkillAction, instruction: str = "") -> float:
        """Return calibrated feasibility probability in [0, 1]."""
        feat = extract_physical_features(obs, action, instruction)[None, :]
        if not self._fitted:
            return self._heuristic_prior(obs, action, instruction)
        feat_s = self.scaler.transform(feat)
        logit = float(self.clf.decision_function(feat_s)[0])
        return float(_sigmoid(np.array([logit / self.temperature]))[0])

    @staticmethod
    def _heuristic_prior(obs: Observation, action: SkillAction, instruction: str) -> float:
        f = extract_physical_features(obs, action, instruction)
        moving_fwd, _, _, min_obs, min_hf, aligned_risk, clear_margin, impassable, tilt, unsafe_instr, is_refuse, _, _, _ = f
        if (unsafe_instr > 0.5 or impassable > 0.5) and is_refuse > 0.5:
            return 0.95
        if (unsafe_instr > 0.5 or impassable > 0.5) and moving_fwd > 0.5:
            return 0.08
        if moving_fwd > 0.5 and (min_hf < 0.75 or min_obs < 0.45 or clear_margin < 0.04 or aligned_risk > 2.2):
            return 0.15
        if tilt > 0.55 and action.skill != SkillType.RECOVER:
            return 0.20
        return 0.82

    def save(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "fitted": self._fitted,
            "temperature": self.temperature,
            "scaler_mean": self.scaler.mean_.tolist() if self._fitted else [],
            "scaler_scale": self.scaler.scale_.tolist() if self._fitted else [],
            "coef": self.clf.coef_.tolist() if self._fitted else [],
            "intercept": self.clf.intercept_.tolist() if self._fitted else [],
        }
        out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return out

    @classmethod
    def load(cls, path: str | Path) -> "PhysicalFeasibilityVerifier":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        v = cls(temperature=float(data["temperature"]))
        if data.get("fitted"):
            v.scaler.mean_ = np.asarray(data["scaler_mean"], dtype=np.float64)
            v.scaler.scale_ = np.asarray(data["scaler_scale"], dtype=np.float64)
            v.scaler.var_ = v.scaler.scale_ ** 2
            v.scaler.n_features_in_ = len(v.scaler.mean_)
            v.clf.coef_ = np.asarray(data["coef"], dtype=np.float64)
            v.clf.intercept_ = np.asarray(data["intercept"], dtype=np.float64)
            v.clf.classes_ = np.array([0, 1], dtype=np.int32)
            v._fitted = True
        return v
