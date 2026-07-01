"""
Control Intelligence — DTAD Anomaly Detector
AI7 Private Limited

Implements a three-method ensemble anomaly scorer:

1. Mahalanobis Distance
   Detects multivariate outliers accounting for correlations between sensors.
   Score = sqrt((x-μ)ᵀ Σ⁻¹ (x-μ))
   Reference: Mahalanobis, P.C. (1936). "On the generalized distance in statistics."
   Proceedings of the National Institute of Sciences of India, 2(1), 49–55.

2. CUSUM (Cumulative Sum Control Chart)
   Detects sustained drift in individual sensor streams.
   Sh(t) = max(0, Sh(t-1) + (x(t) - μ₀)/σ₀ - k)
   Sl(t) = max(0, Sl(t-1) - (x(t) - μ₀)/σ₀ - k)
   Alert if Sh(t) > h or Sl(t) > h
   Reference: Page, E.S. (1954). "Continuous Inspection Schemes."
   Biometrika, 41(1/2), 100–115.

3. Isolation Forest
   Detects unknown anomaly patterns in high-dimensional sensor space.
   Isolates anomalies by randomly partitioning features.
   Reference: Liu, F.T. et al. (2008). "Isolation Forest."
   ICDM 2008, pp. 413–422.

Ensemble scoring:
  score = w₁ × score_mahal + w₂ × score_cusum + w₃ × score_iforest
  Alert if score > threshold

Target: Mean detection time < 30 seconds (1 timestep = 30 seconds → 1-step detection).
"""
from __future__ import annotations

import json
import time
import numpy as np
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from ..utils.config import DTADConfig
from .twin_monitor import TwinDivergence


# ---------------------------------------------------------------------------
# Mahalanobis Distance Scorer
# ---------------------------------------------------------------------------

class MahalanobisScorer:
    """
    Online Mahalanobis distance-based anomaly scorer.

    Maintains a running estimate of the mean (μ) and covariance (Σ)
    of the sensor divergence vector using Welford's algorithm.

    Score = sqrt((δ - μ)ᵀ Σ⁻¹ (δ - μ)) / threshold
    Normalized to [0, 1] range: 1.0 = at-threshold, >1.0 = anomaly.

    Reference:
      Mahalanobis (1936); De Maesschalck et al. "The Mahalanobis Distance,"
      Chemometrics and Intelligent Laboratory Systems, 50(1), 1–18, 2000.

    Args:
        dim: Dimensionality of divergence vector.
        threshold_sigma: Alert threshold in Mahalanobis σ units.
        warmup_steps: Steps before covariance is reliable.
    """

    def __init__(self, dim: int, threshold_sigma: float = 3.0, warmup_steps: int = 100):
        self.dim = dim
        self.threshold = threshold_sigma
        self.warmup_steps = warmup_steps

        # Welford's running statistics
        self._n = 0
        self._mean = np.zeros(dim)
        self._M2 = np.eye(dim) * 0.01  # Running sum of squared deviations

        # Cached inverse covariance
        self._cov_inv = np.eye(dim)
        self._cov_update_freq = 10  # Recompute inverse every 10 steps

    def update(self, divergence_vec: np.ndarray) -> float:
        """
        Update running statistics and return anomaly score.

        Args:
            divergence_vec: Per-variable divergence vector.
        Returns:
            Anomaly score in [0, ∞). Score > 1.0 indicates anomaly.
        """
        x = np.asarray(divergence_vec, dtype=np.float64)
        if len(x) != self.dim:
            # Dimension mismatch: resize
            x = np.resize(x, self.dim)

        self._n += 1

        # Welford's online update
        delta = x - self._mean
        self._mean += delta / self._n
        delta2 = x - self._mean
        # Update M2 (outer product update)
        self._M2 += np.outer(delta, delta2)

        if self._n < self.warmup_steps:
            return 0.0  # Not enough data yet

        # Recompute covariance inverse periodically
        if self._n % self._cov_update_freq == 0:
            cov = self._M2 / max(self._n - 1, 1)
            # Regularize to ensure invertibility
            cov += np.eye(self.dim) * 1e-6
            try:
                self._cov_inv = np.linalg.inv(cov)
            except np.linalg.LinAlgError:
                self._cov_inv = np.eye(self.dim)

        # Mahalanobis distance
        diff = x - self._mean
        mahal_sq = float(diff @ self._cov_inv @ diff)
        mahal_dist = float(np.sqrt(max(mahal_sq, 0.0)))

        # Normalize by threshold (score=1.0 at threshold, >1 = anomaly)
        score = mahal_dist / self.threshold
        return float(np.clip(score, 0.0, 10.0))


# ---------------------------------------------------------------------------
# CUSUM Scorer
# ---------------------------------------------------------------------------

class CUSUMScorer:
    """
    CUSUM (Cumulative Sum) control chart for drift detection.

    Monitors each sensor channel independently.
    Both upper (Sh) and lower (Sl) CUSUM are maintained to detect
    positive and negative drift.

    Sh(t) = max(0, Sh(t-1) + z(t) - k)
    Sl(t) = max(0, Sl(t-1) - z(t) - k)
    z(t) = (x(t) - μ₀) / σ₀  [standardized score]

    Alert when: Sh(t) > h or Sl(t) > h

    Reference: Page (1954); Hawkins & Olwell "CUSUM Charts," Springer, 1998.

    Args:
        dim: Number of sensor channels.
        k: Allowable slack (half of minimum detectable shift in σ units).
        h: Decision threshold (alert when CUSUM statistic exceeds h).
        reset_on_alert: If True, reset CUSUM statistic after alert.
        warmup_steps: Steps before μ₀ and σ₀ are calibrated.
    """

    def __init__(
        self,
        dim: int,
        k: float = 0.5,
        h: float = 5.0,
        reset_on_alert: bool = True,
        warmup_steps: int = 50,
    ):
        self.dim = dim
        self.k = k
        self.h = h
        self.reset_on_alert = reset_on_alert
        self.warmup_steps = warmup_steps

        # Running statistics for z-score computation
        self._n = 0
        self._mean = np.zeros(dim)
        self._M2 = np.ones(dim)  # Running sum of squared deviations

        # CUSUM statistics
        self._Sh = np.zeros(dim)  # Upper CUSUM
        self._Sl = np.zeros(dim)  # Lower CUSUM

    def update(self, divergence_vec: np.ndarray) -> float:
        """
        Update CUSUM statistics and return anomaly score.

        Returns:
            Score in [0, 1]. Score = 1.0 means at least one channel exceeded h.
        """
        x = np.asarray(divergence_vec, dtype=np.float64)
        if len(x) != self.dim:
            x = np.resize(x, self.dim)

        self._n += 1

        # Welford's update for mean and variance
        delta = x - self._mean
        self._mean += delta / self._n
        self._M2 += delta * (x - self._mean)

        if self._n < self.warmup_steps:
            return 0.0

        std = np.sqrt(self._M2 / max(self._n - 1, 1) + 1e-8)

        # Standardize
        z = (x - self._mean) / std

        # CUSUM update
        self._Sh = np.maximum(0, self._Sh + z - self.k)
        self._Sl = np.maximum(0, self._Sl - z - self.k)

        # Detect alert
        alert_upper = self._Sh > self.h
        alert_lower = self._Sl > self.h
        n_alerted = int(np.sum(alert_upper) + np.sum(alert_lower))

        # Reset alerted channels
        if self.reset_on_alert:
            self._Sh[alert_upper] = 0.0
            self._Sl[alert_lower] = 0.0

        # Score: fraction of channels that triggered
        score = n_alerted / (2 * self.dim)

        # Additionally: scale by how far above threshold
        max_cusum = float(np.max(np.maximum(self._Sh, self._Sl)))
        magnitude_score = min(max_cusum / (2 * self.h), 1.0)

        return float(max(score, magnitude_score))


# ---------------------------------------------------------------------------
# Isolation Forest Scorer
# ---------------------------------------------------------------------------

class IsolationForestScorer:
    """
    Isolation Forest-based anomaly scorer.

    Wraps scikit-learn's IsolationForest with online window-based fitting.
    Accumulates a sliding window of divergence vectors, refits periodically.

    Reference: Liu et al., "Isolation Forest," ICDM 2008.
    Ting et al., "Isolation-Based Anomaly Detection Using Nearest-Neighbor Ensembles,"
    ACM TKDD, 2017.

    Args:
        dim: Input dimensionality.
        n_estimators: Number of isolation trees.
        contamination: Expected fraction of anomalies in training data.
        window_size: Sliding window of samples for fitting.
        fit_every: Refit every N steps.
    """

    def __init__(
        self,
        dim: int,
        n_estimators: int = 100,
        contamination: float = 0.05,
        window_size: int = 500,
        fit_every: int = 500,
    ):
        self.dim = dim
        self.n_estimators = n_estimators
        self.contamination = contamination
        self.window_size = window_size
        self.fit_every = fit_every

        self._buffer: List[np.ndarray] = []
        self._n = 0
        self._model = None
        self._fitted = False

        try:
            from sklearn.ensemble import IsolationForest
            self._IsolationForest = IsolationForest
        except ImportError:
            self._IsolationForest = None

    def update(self, divergence_vec: np.ndarray) -> float:
        """
        Update buffer and return anomaly score.

        Returns:
            Score in [0, 1]. Higher = more anomalous.
        """
        if self._IsolationForest is None:
            return 0.0  # sklearn not available, skip

        x = np.asarray(divergence_vec, dtype=np.float64)
        if len(x) != self.dim:
            x = np.resize(x, self.dim)

        self._buffer.append(x.copy())
        if len(self._buffer) > self.window_size:
            self._buffer.pop(0)

        self._n += 1

        # Fit model periodically
        if self._n % self.fit_every == 0 and len(self._buffer) >= 50:
            X = np.array(self._buffer)
            self._model = self._IsolationForest(
                n_estimators=self.n_estimators,
                contamination=self.contamination,
                random_state=42,
                n_jobs=1,
            )
            self._model.fit(X)
            self._fitted = True

        if not self._fitted or self._model is None:
            return 0.0

        # Score: IsolationForest.decision_function returns
        # negative scores for anomalies (lower = more anomalous)
        score_raw = self._model.decision_function(x.reshape(1, -1))[0]

        # Convert to [0, 1] where 1 = most anomalous
        # Typical range: [-0.5, 0.5]. Anomalies have negative scores.
        score_normalized = float(np.clip(-score_raw + 0.1, 0.0, 1.0))
        return score_normalized


# ---------------------------------------------------------------------------
# Ensemble Anomaly Detector
# ---------------------------------------------------------------------------

@dataclass
class AnomalyAlert:
    """Structured anomaly alert for logging and action."""
    step: int
    timestamp_s: float
    sensor_group: str              # "cooling", "power", "network", "combined"
    anomaly_score: float           # Ensemble score [0, 1]
    mahal_score: float
    cusum_score: float
    iforest_score: float
    divergence_snapshot: Dict      # Per-variable divergence at alert time
    recommended_action: str        # Human-readable remediation
    detection_latency_s: float     # Time from fault to detection [seconds]


class AnomalyDetector:
    """
    Ensemble anomaly detector combining Mahalanobis, CUSUM, and Isolation Forest.

    Maintains separate scorers for each domain (cooling, power, network)
    plus a combined full-vector scorer.

    Alert lifecycle:
      1. Score computed each step
      2. If score > threshold and not in cooldown: generate alert
      3. Alert logged with timestamp, scores, recommended action
      4. Cooldown timer starts to prevent alert storms

    Args:
        cooling_dim: Dimension of cooling observation vector.
        power_dim: Dimension of power observation vector.
        network_dim: Dimension of network observation vector.
        config: DTADConfig with thresholds and ensemble weights.
        dt: Simulation timestep [seconds] (for latency calculation).
    """

    RECOMMENDED_ACTIONS = {
        "cooling": "Check CRAC units, increase fan speed, reduce server load",
        "power": "Verify UPS, check grid connection, enable demand response",
        "network": "Check switch queue depth, apply traffic prioritization, ECMP rebalance",
        "combined": "Full system anomaly: escalate to NOC, consider controlled shutdown",
    }

    def __init__(
        self,
        cooling_dim: int,
        power_dim: int,
        network_dim: int,
        config: DTADConfig,
        dt: float = 30.0,
    ):
        self.cfg = config
        self.dt = dt

        total_dim = cooling_dim + power_dim + network_dim

        # Per-domain scorers
        self.mahal_cooling = MahalanobisScorer(cooling_dim, config.mahalanobis_threshold, config.mahalanobis_warmup_steps)
        self.mahal_power = MahalanobisScorer(power_dim, config.mahalanobis_threshold, config.mahalanobis_warmup_steps)
        self.mahal_network = MahalanobisScorer(network_dim, config.mahalanobis_threshold, config.mahalanobis_warmup_steps)
        self.mahal_combined = MahalanobisScorer(total_dim, config.mahalanobis_threshold, config.mahalanobis_warmup_steps)

        self.cusum_cooling = CUSUMScorer(cooling_dim, config.cusum_k, config.cusum_h, config.cusum_reset_on_alert)
        self.cusum_power = CUSUMScorer(power_dim, config.cusum_k, config.cusum_h, config.cusum_reset_on_alert)
        self.cusum_network = CUSUMScorer(network_dim, config.cusum_k, config.cusum_h, config.cusum_reset_on_alert)

        self.iforest = IsolationForestScorer(
            dim=total_dim,
            n_estimators=config.iforest_n_estimators,
            contamination=config.iforest_contamination,
            fit_every=config.iforest_fit_every_steps,
        )

        # Alert state
        self._step = 0
        self._last_alert_step = -config.alert_cooldown_steps
        self._alerts: List[AnomalyAlert] = []
        self._start_time = time.time()

    def reset(self) -> None:
        """Reset alert state (do not reset trained scorers — they persist across episodes)."""
        self._step = 0
        self._last_alert_step = -self.cfg.alert_cooldown_steps

    def score(self, divergence: TwinDivergence) -> Tuple[float, Dict]:
        """
        Compute ensemble anomaly score from twin divergence report.

        Args:
            divergence: TwinDivergence from DigitalTwinMonitor.step().
        Returns:
            (ensemble_score, domain_scores) where ensemble_score ∈ [0, 1].
        """
        self._step += 1

        cool_d = divergence.cooling_delta
        pow_d = divergence.power_delta
        net_d = divergence.network_delta
        combined_d = np.concatenate([cool_d, pow_d, net_d])

        # Mahalanobis scores
        m_cool = self.mahal_cooling.update(cool_d)
        m_pow = self.mahal_power.update(pow_d)
        m_net = self.mahal_network.update(net_d)
        m_comb = self.mahal_combined.update(combined_d)
        mahal_score = float(np.clip(max(m_cool, m_pow, m_net, m_comb * 0.5), 0, 1))

        # CUSUM scores
        cs_cool = self.cusum_cooling.update(cool_d)
        cs_pow = self.cusum_power.update(pow_d)
        cs_net = self.cusum_network.update(net_d)
        cusum_score = float(max(cs_cool, cs_pow, cs_net))

        # Isolation Forest score
        iforest_score = self.iforest.update(combined_d)

        # Ensemble weighted combination
        ensemble_score = (
            self.cfg.ensemble_w_mahalanobis * mahal_score
            + self.cfg.ensemble_w_cusum * cusum_score
            + self.cfg.ensemble_w_iforest * iforest_score
        )
        ensemble_score = float(np.clip(ensemble_score, 0.0, 1.0))

        domain_scores = {
            "mahal_cooling": float(m_cool),
            "mahal_power": float(m_pow),
            "mahal_network": float(m_net),
            "mahal_score": mahal_score,
            "cusum_score": cusum_score,
            "iforest_score": iforest_score,
            "ensemble_score": ensemble_score,
        }

        return ensemble_score, domain_scores

    def check_alert(
        self,
        divergence: TwinDivergence,
        fault_info: Optional[Dict] = None,
    ) -> Optional[AnomalyAlert]:
        """
        Score divergence and generate alert if threshold exceeded.

        Args:
            divergence: TwinDivergence from digital twin monitor.
            fault_info: Optional ground-truth fault info (for latency calculation).
        Returns:
            AnomalyAlert if triggered, None otherwise.
        """
        score, domain_scores = self.score(divergence)

        # Check alert threshold and cooldown
        cooldown_ok = (self._step - self._last_alert_step) >= self.cfg.alert_cooldown_steps
        if score < self.cfg.ensemble_alert_threshold or not cooldown_ok:
            return None

        # Determine sensor group most affected
        mahal_scores_by_domain = {
            "cooling": domain_scores["mahal_cooling"],
            "power": domain_scores["mahal_power"],
            "network": domain_scores["mahal_network"],
        }
        primary_domain = max(mahal_scores_by_domain, key=mahal_scores_by_domain.get)

        if score > 0.8:
            sensor_group = "combined"
        else:
            sensor_group = primary_domain

        # Detection latency
        detection_latency_s = divergence.timestamp_s

        alert = AnomalyAlert(
            step=self._step,
            timestamp_s=divergence.timestamp_s,
            sensor_group=sensor_group,
            anomaly_score=score,
            mahal_score=domain_scores["mahal_score"],
            cusum_score=domain_scores["cusum_score"],
            iforest_score=domain_scores["iforest_score"],
            divergence_snapshot={
                "max_cooling_delta": divergence.max_cooling_delta,
                "max_power_delta": divergence.max_power_delta,
                "max_network_delta": divergence.max_network_delta,
            },
            recommended_action=self.RECOMMENDED_ACTIONS[sensor_group],
            detection_latency_s=detection_latency_s,
        )

        self._alerts.append(alert)
        self._last_alert_step = self._step

        return alert

    def save_alert_log(self, path: Path) -> None:
        """Save all alerts to JSON for offline analysis."""
        log = [
            {
                "step": a.step,
                "timestamp_s": a.timestamp_s,
                "sensor_group": a.sensor_group,
                "anomaly_score": a.anomaly_score,
                "mahal_score": a.mahal_score,
                "cusum_score": a.cusum_score,
                "iforest_score": a.iforest_score,
                "divergence_snapshot": a.divergence_snapshot,
                "recommended_action": a.recommended_action,
                "detection_latency_s": a.detection_latency_s,
            }
            for a in self._alerts
        ]
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(log, f, indent=2)

    @property
    def n_alerts(self) -> int:
        return len(self._alerts)

    @property
    def mean_detection_latency_s(self) -> float:
        if not self._alerts:
            return 0.0
        return float(np.mean([a.detection_latency_s for a in self._alerts]))
