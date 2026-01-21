"""
TensorBoard Callback for Pokemon Blue RL Training

Logs detailed training metrics to TensorBoard including:
- Episode statistics (reward, level, exploration)
- Battle performance (wins, damage dealt, critical hits)
- KNN exploration metrics (unique frames discovered)
- Event progression (story flags completed)
- Histogram distributions across parallel environments

Based on PokemonRed's tensorboard_callback.py but adapted for Pokemon Blue's
environment structure and metrics.
"""

import os
import json
from typing import Dict, List, Any, Optional

import numpy as np
from stable_baselines3.common.callbacks import BaseCallback

try:
    from torch.utils.tensorboard import SummaryWriter

    HAS_TENSORBOARD = True
except ImportError:
    HAS_TENSORBOARD = False
    print("WARNING: tensorboard not installed. Some logging features disabled.")

try:
    from stable_baselines3.common.logger import Image

    HAS_SB3_IMAGE = True
except ImportError:
    HAS_SB3_IMAGE = False


def merge_dicts(dicts: List[Dict[str, Any]]) -> tuple:
    """
    Merge a list of dictionaries, computing mean and distribution for numeric values.

    Args:
        dicts: List of dictionaries with numeric values

    Returns:
        Tuple of (mean_dict, distribution_dict)
    """
    sum_dict = {}
    count_dict = {}
    distrib_dict = {}

    for d in dicts:
        for k, v in d.items():
            if isinstance(v, (int, float)):
                sum_dict[k] = sum_dict.get(k, 0) + v
                count_dict[k] = count_dict.get(k, 0) + 1
                distrib_dict.setdefault(k, []).append(v)

    mean_dict = {}
    for k in sum_dict:
        mean_dict[k] = sum_dict[k] / count_dict[k]
        distrib_dict[k] = np.array(distrib_dict[k])

    return mean_dict, distrib_dict


class TensorboardCallback(BaseCallback):
    """
    Custom TensorBoard callback for detailed Pokemon Blue training metrics.

    Logs:
    - Mean and max values for all numeric info dict keys
    - Histograms of value distributions across environments
    - Battle statistics (wins, damage, efficiency)
    - Exploration metrics (KNN frames, coords visited)
    - Event progression tracking
    """

    def __init__(
        self,
        log_dir: str,
        log_freq: int = 1000,
        verbose: int = 0,
    ):
        """
        Initialize TensorBoard callback.

        Args:
            log_dir: Directory for TensorBoard logs
            log_freq: How often to log histograms (in steps)
            verbose: Verbosity level
        """
        super().__init__(verbose)
        self.log_dir = log_dir
        self.log_freq = log_freq
        self.writer = None

        # Track episode completions
        self.episode_rewards = []
        self.episode_lengths = []

        # Track best values
        self.best_reward = float("-inf")
        self.best_level = 0
        self.best_knn_frames = 0
        self.best_events = 0

        # Accumulate info for periodic logging
        self.accumulated_infos = []

    def _on_training_start(self):
        """Initialize TensorBoard writer at training start."""
        if HAS_TENSORBOARD and self.writer is None:
            histogram_dir = os.path.join(self.log_dir, "histograms")
            os.makedirs(histogram_dir, exist_ok=True)
            self.writer = SummaryWriter(log_dir=histogram_dir)

    def _on_step(self) -> bool:
        """Log metrics on each step."""
        # Get info dicts from all environments
        infos = self.locals.get("infos", [])

        if not infos:
            return True

        # Accumulate infos for batch logging
        for info in infos:
            if info:
                self.accumulated_infos.append(info)

                # Track episode completions
                if "episode" in info:
                    self.episode_rewards.append(info["episode"]["r"])
                    self.episode_lengths.append(info["episode"]["l"])

        # Log current step metrics (lightweight, every step)
        self._log_current_step_metrics(infos)

        # Log detailed metrics periodically
        if self.n_calls % self.log_freq == 0 and self.accumulated_infos:
            self._log_detailed_metrics()
            self.accumulated_infos = []

        return True

    def _log_current_step_metrics(self, infos: List[Dict]):
        """Log lightweight metrics every step."""
        # Find best values across all environments
        for info in infos:
            if not info:
                continue

            total_reward = info.get("total_reward", 0)
            if total_reward > self.best_reward:
                self.best_reward = total_reward
                self.logger.record("best/reward", self.best_reward)

            max_level = info.get("max_level", 0)
            if max_level > self.best_level:
                self.best_level = max_level
                self.logger.record("best/level", self.best_level)

            knn_frames = info.get("knn_frames", 0)
            if knn_frames > self.best_knn_frames:
                self.best_knn_frames = knn_frames
                self.logger.record("best/knn_frames", self.best_knn_frames)

            events = info.get("events_completed", 0)
            if events > self.best_events:
                self.best_events = events
                self.logger.record("best/events_completed", self.best_events)

            # Log badge achievement immediately
            if info.get("has_boulder_badge", False):
                self.logger.record("goal/boulder_badge", 1)

    def _log_detailed_metrics(self):
        """Log detailed metrics with histograms (periodic)."""
        if not self.accumulated_infos:
            return

        # Compute mean and distribution statistics
        mean_infos, distributions = merge_dicts(self.accumulated_infos)

        # Log mean values
        for key, val in mean_infos.items():
            if key not in ["frame"]:  # Skip non-numeric/large data
                self.logger.record(f"env_stats/{key}", val)

        # Log max values and histograms
        if self.writer and HAS_TENSORBOARD:
            for key, distrib in distributions.items():
                if key not in ["frame"] and len(distrib) > 0:
                    # Log max value
                    self.logger.record(f"env_stats_max/{key}", float(np.max(distrib)))

                    # Log histogram
                    try:
                        self.writer.add_histogram(
                            f"distributions/{key}", distrib, self.n_calls
                        )
                    except Exception:
                        pass  # Skip histogram if data is problematic

        # Log battle statistics aggregates
        battle_keys = [
            "battles_won",
            "enemies_defeated",
            "total_damage_dealt",
            "critical_hits",
        ]
        for key in battle_keys:
            if key in mean_infos:
                self.logger.record(f"battle/{key}", mean_infos[key])

        # Log exploration statistics
        explore_keys = [
            "knn_frames",
            "visited_coords",
            "visited_maps",
            "explore_reward",
        ]
        for key in explore_keys:
            if key in mean_infos:
                self.logger.record(f"exploration/{key}", mean_infos[key])

        # Log progression statistics
        progress_keys = ["events_completed", "event_reward", "levels_sum", "badges"]
        for key in progress_keys:
            if key in mean_infos:
                self.logger.record(f"progression/{key}", mean_infos[key])

    def _on_rollout_end(self):
        """Log metrics at end of each rollout."""
        # Log episode statistics if any episodes completed
        if self.episode_rewards:
            self.logger.record(
                "rollout/ep_rew_mean_custom", np.mean(self.episode_rewards)
            )
            self.logger.record(
                "rollout/ep_len_mean_custom", np.mean(self.episode_lengths)
            )
            self.episode_rewards = []
            self.episode_lengths = []

    def _on_training_end(self):
        """Clean up TensorBoard writer."""
        if self.writer:
            self.writer.close()
            self.writer = None


class DetailedMetricsCallback(BaseCallback):
    """
    Callback that logs detailed training metrics without TensorBoard dependencies.

    Useful for simpler setups or when TensorBoard is not available.
    """

    def __init__(
        self,
        log_freq: int = 1000,
        print_freq: int = 10000,
        verbose: int = 0,
    ):
        """
        Initialize detailed metrics callback.

        Args:
            log_freq: Frequency to log metrics to logger
            print_freq: Frequency to print summary to console
            verbose: Verbosity level
        """
        super().__init__(verbose)
        self.log_freq = log_freq
        self.print_freq = print_freq

        # Track best values
        self.best_reward = float("-inf")
        self.best_level = 0
        self.total_badges = 0

        # Accumulate for averaging
        self.accumulated_rewards = []
        self.accumulated_levels = []
        self.accumulated_knn_frames = []

    def _on_step(self) -> bool:
        """Log metrics on each step."""
        infos = self.locals.get("infos", [])

        for info in infos:
            if not info:
                continue

            # Track values
            reward = info.get("total_reward", 0)
            level = info.get("max_level", 0)
            knn = info.get("knn_frames", 0)

            self.accumulated_rewards.append(reward)
            self.accumulated_levels.append(level)
            self.accumulated_knn_frames.append(knn)

            # Update best values
            if reward > self.best_reward:
                self.best_reward = reward
            if level > self.best_level:
                self.best_level = level

            # Track badge achievements
            if info.get("has_boulder_badge", False):
                self.total_badges += 1

        # Log periodically
        if self.n_calls % self.log_freq == 0 and self.accumulated_rewards:
            self.logger.record("custom/mean_reward", np.mean(self.accumulated_rewards))
            self.logger.record("custom/mean_level", np.mean(self.accumulated_levels))
            self.logger.record(
                "custom/mean_knn_frames", np.mean(self.accumulated_knn_frames)
            )
            self.logger.record("custom/best_reward", self.best_reward)
            self.logger.record("custom/best_level", self.best_level)
            self.logger.record("custom/total_badges", self.total_badges)

            # Clear accumulators
            self.accumulated_rewards = []
            self.accumulated_levels = []
            self.accumulated_knn_frames = []

        # Print summary periodically
        if self.n_calls % self.print_freq == 0:
            print(
                f"\n[Step {self.n_calls:,}] Best Reward: {self.best_reward:.2f} | "
                f"Best Level: {self.best_level} | Badges: {self.total_badges}"
            )

        return True
