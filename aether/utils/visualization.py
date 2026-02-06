"""Training metrics visualization utilities."""

from pathlib import Path
from typing import Dict, List, Optional, Union
import numpy as np


def plot_training_metrics(
    metrics: Dict[str, List[float]],
    output_path: Optional[Union[str, Path]] = None,
    title: str = "Training Metrics",
    figsize: tuple = (12, 8),
    smooth_window: int = 10,
) -> None:
    """Plot training metrics.

    Args:
        metrics: Dictionary mapping metric names to lists of values
        output_path: Optional path to save the figure
        title: Plot title
        figsize: Figure size (width, height)
        smooth_window: Window size for smoothing curves
    """
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        raise ImportError(
            "matplotlib is required for visualization. "
            "Install with: pip install matplotlib"
        )

    num_metrics = len(metrics)
    if num_metrics == 0:
        return

    fig, axes = plt.subplots(
        num_metrics, 1, figsize=figsize, sharex=True, squeeze=False
    )

    for idx, (name, values) in enumerate(metrics.items()):
        ax = axes[idx, 0]
        values = np.array(values)

        # Plot raw values
        ax.plot(values, alpha=0.3, label=f"{name} (raw)")

        # Plot smoothed values
        if len(values) >= smooth_window:
            smoothed = np.convolve(
                values, np.ones(smooth_window) / smooth_window, mode="valid"
            )
            x = np.arange(smooth_window - 1, len(values))
            ax.plot(x, smoothed, label=f"{name} (smoothed)")

        ax.set_ylabel(name)
        ax.legend(loc="upper left")
        ax.grid(True, alpha=0.3)

    axes[-1, 0].set_xlabel("Step")
    fig.suptitle(title)
    plt.tight_layout()

    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches="tight")

    plt.show()


def plot_episode_rewards(
    rewards: List[float],
    output_path: Optional[Union[str, Path]] = None,
    title: str = "Episode Rewards",
    smooth_window: int = 10,
) -> None:
    """Plot episode rewards over training.

    Args:
        rewards: List of episode rewards
        output_path: Optional path to save the figure
        title: Plot title
        smooth_window: Window size for smoothing
    """
    plot_training_metrics(
        {"Episode Reward": rewards},
        output_path=output_path,
        title=title,
        smooth_window=smooth_window,
    )


def plot_learning_curve(
    timesteps: List[int],
    mean_rewards: List[float],
    std_rewards: Optional[List[float]] = None,
    output_path: Optional[Union[str, Path]] = None,
    title: str = "Learning Curve",
) -> None:
    """Plot learning curve with optional standard deviation.

    Args:
        timesteps: List of timestep values
        mean_rewards: Mean rewards at each timestep
        std_rewards: Optional standard deviation of rewards
        output_path: Optional path to save the figure
        title: Plot title
    """
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        raise ImportError("matplotlib is required for visualization")

    fig, ax = plt.subplots(figsize=(10, 6))

    timesteps = np.array(timesteps)
    mean_rewards = np.array(mean_rewards)

    ax.plot(timesteps, mean_rewards, label="Mean Reward")

    if std_rewards is not None:
        std_rewards = np.array(std_rewards)
        ax.fill_between(
            timesteps,
            mean_rewards - std_rewards,
            mean_rewards + std_rewards,
            alpha=0.3,
            label="Std Dev",
        )

    ax.set_xlabel("Timesteps")
    ax.set_ylabel("Reward")
    ax.set_title(title)
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()

    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches="tight")

    plt.show()


class MetricsLogger:
    """Simple logger for tracking training metrics."""

    def __init__(self):
        """Initialize the logger."""
        self._metrics: Dict[str, List[float]] = {}
        self._step = 0

    def log(self, name: str, value: float) -> None:
        """Log a metric value.

        Args:
            name: Metric name
            value: Metric value
        """
        if name not in self._metrics:
            self._metrics[name] = []
        self._metrics[name].append(value)

    def log_dict(self, metrics: Dict[str, float]) -> None:
        """Log multiple metrics at once.

        Args:
            metrics: Dictionary of metric names to values
        """
        for name, value in metrics.items():
            self.log(name, value)

    def get(self, name: str) -> List[float]:
        """Get values for a metric.

        Args:
            name: Metric name

        Returns:
            List of logged values
        """
        return self._metrics.get(name, [])

    def get_all(self) -> Dict[str, List[float]]:
        """Get all logged metrics.

        Returns:
            Dictionary of all metrics
        """
        return self._metrics.copy()

    def plot(
        self,
        output_path: Optional[Union[str, Path]] = None,
        title: str = "Training Metrics",
    ) -> None:
        """Plot all logged metrics.

        Args:
            output_path: Optional path to save the figure
            title: Plot title
        """
        plot_training_metrics(self._metrics, output_path=output_path, title=title)

    def clear(self) -> None:
        """Clear all logged metrics."""
        self._metrics.clear()
