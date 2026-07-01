"""
Control Intelligence — Curriculum Learning Scheduler
AI7 Private Limited

Implements a 4-phase curriculum that progressively increases environment
difficulty as the agent demonstrates competence.

Phase 1 (ep 0–100):   Single rack, cooling only, low variance
Phase 2 (ep 100–300): 5 racks, cooling + power, load spikes
Phase 3 (ep 300–500): 10 racks, all domains, fault injection
Phase 4 (ep 500+):    100 racks (floor), heavy faults, full stress

Design rationale:
  Starting with simple scenarios (1 rack, 1 domain) lets the agent establish
  basic thermal stability before being overwhelmed by the full state space.
  This is analogous to curriculum learning in NLP (Bengio et al., 2009).

Reference:
  Bengio, Y. et al., "Curriculum Learning," ICML 2009.
  https://dl.acm.org/doi/10.1145/1553374.1553380
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

from ..utils.config import Config, CurriculumPhaseConfig


@dataclass
class EnvironmentSpec:
    """
    Specification for the environment configuration at a given curriculum phase.

    Returned by CurriculumScheduler.get_env_spec(episode) and used to
    instantiate or reconfigure the DataCenterEnv.
    """
    n_racks: int
    active_domains: List[str]
    load_variance: float
    fault_injection: bool
    fault_prob: float
    phase: int
    phase_name: str
    episode_start: int
    episode_end: int

    @property
    def is_full_system(self) -> bool:
        return len(self.active_domains) == 3

    @property
    def description(self) -> str:
        return (
            f"Phase {self.phase} ({self.phase_name}): "
            f"{self.n_racks} racks, domains={self.active_domains}, "
            f"variance={self.load_variance:.1f}, "
            f"faults={'on' if self.fault_injection else 'off'}"
        )


class CurriculumScheduler:
    """
    Manages curriculum learning progression over training episodes.

    The scheduler returns the appropriate environment spec for each episode,
    transitioning between phases based on episode number.

    Optionally, adaptive progression can be enabled: the scheduler will
    only advance to the next phase if the agent meets a performance criterion
    (e.g., mean PUE < 1.5 for 20 consecutive evaluation episodes).

    Args:
        config: Full Config object (uses training.curriculum section).
        adaptive: If True, use performance-based phase progression.
        performance_window: Episodes to average for adaptive check.
        pue_threshold: PUE threshold to advance phase (adaptive mode).
    """

    PHASE_NAMES = {1: "Warm-Up", 2: "Expand", 3: "Full System", 4: "Stress Test"}

    def __init__(
        self,
        config: Config,
        adaptive: bool = False,
        performance_window: int = 20,
        pue_threshold: float = 1.5,
    ):
        self.cfg = config.training.curriculum
        self.adaptive = adaptive
        self.performance_window = performance_window
        self.pue_threshold = pue_threshold

        # Phase boundaries from config
        self.phases = {
            1: self.cfg.phase1,
            2: self.cfg.phase2,
            3: self.cfg.phase3,
            4: self.cfg.phase4,
        }

        # Adaptive progression tracking
        self._recent_pues: List[float] = []
        self._forced_phase: Optional[int] = None

    def get_env_spec(self, episode: int) -> EnvironmentSpec:
        """
        Return the environment spec for the given episode number.

        Args:
            episode: Current training episode (0-indexed).
        Returns:
            EnvironmentSpec describing the environment configuration.
        """
        phase_num = self._get_phase(episode)
        phase_cfg: CurriculumPhaseConfig = self.phases[phase_num]

        return EnvironmentSpec(
            n_racks=phase_cfg.n_racks,
            active_domains=list(phase_cfg.active_domains),
            load_variance=phase_cfg.load_variance,
            fault_injection=phase_cfg.fault_injection,
            fault_prob=getattr(phase_cfg, "fault_prob", 0.0),
            phase=phase_num,
            phase_name=self.PHASE_NAMES[phase_num],
            episode_start=phase_cfg.start_episode,
            episode_end=phase_cfg.end_episode,
        )

    def _get_phase(self, episode: int) -> int:
        """Determine current curriculum phase from episode number."""
        if self._forced_phase is not None:
            return self._forced_phase

        for phase_num in [1, 2, 3, 4]:
            phase = self.phases[phase_num]
            if episode < phase.end_episode:
                return phase_num

        return 4  # Beyond all defined phases → remain in phase 4

    def record_evaluation(self, episode: int, mean_pue: float) -> bool:
        """
        Record evaluation result for adaptive phase progression.

        Args:
            episode: Episode of evaluation.
            mean_pue: Mean PUE achieved during evaluation.
        Returns:
            True if the curriculum advanced to the next phase.
        """
        if not self.adaptive:
            return False

        self._recent_pues.append(mean_pue)
        if len(self._recent_pues) > self.performance_window:
            self._recent_pues.pop(0)

        current_phase = self._get_phase(episode)
        if current_phase >= 4:
            return False  # Already at max phase

        # Check if agent has mastered current phase
        if (
            len(self._recent_pues) >= self.performance_window
            and sum(self._recent_pues) / len(self._recent_pues) < self.pue_threshold
        ):
            # Advance phase
            next_phase_cfg = self.phases[current_phase + 1]
            self._forced_phase = current_phase + 1
            self._recent_pues = []
            return True

        return False

    def should_log(self, episode: int) -> bool:
        """Return True if this episode is a phase transition boundary."""
        for phase in self.phases.values():
            if episode == phase.start_episode:
                return True
        return False

    def get_phase_progress(self, episode: int) -> float:
        """Return progress within current phase as fraction [0, 1]."""
        phase_num = self._get_phase(episode)
        phase = self.phases[phase_num]
        duration = phase.end_episode - phase.start_episode
        if duration <= 0:
            return 1.0
        progress = (episode - phase.start_episode) / duration
        return float(min(max(progress, 0.0), 1.0))

    def __repr__(self) -> str:
        lines = ["CurriculumScheduler:"]
        for num, name in self.PHASE_NAMES.items():
            p = self.phases[num]
            lines.append(
                f"  Phase {num} ({name}): ep {p.start_episode}–{p.end_episode}, "
                f"{p.n_racks} racks, {p.active_domains}"
            )
        return "\n".join(lines)
