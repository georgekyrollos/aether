"""Video recording utilities for Aether environments."""

from pathlib import Path
from typing import Optional, List, Union
import numpy as np


class VideoRecorder:
    """Records environment frames to video.

    Uses imageio for video encoding.
    """

    def __init__(
        self,
        output_path: Union[str, Path],
        fps: int = 30,
        codec: str = "libx264",
        quality: int = 8,
    ):
        """Initialize video recorder.

        Args:
            output_path: Path for output video file
            fps: Frames per second
            codec: Video codec
            quality: Video quality (0-10, higher is better)
        """
        self.output_path = Path(output_path)
        self.fps = fps
        self.codec = codec
        self.quality = quality

        self._frames: List[np.ndarray] = []
        self._writer = None

    def capture(self, frame: np.ndarray) -> None:
        """Capture a frame.

        Args:
            frame: RGB image array (H, W, 3)
        """
        if frame is not None:
            self._frames.append(frame.copy())

    def save(self) -> Path:
        """Save recorded frames to video file.

        Returns:
            Path to saved video file
        """
        if not self._frames:
            raise ValueError("No frames captured")

        try:
            import imageio
        except ImportError:
            raise ImportError(
                "imageio is required for video recording. "
                "Install with: pip install imageio imageio-ffmpeg"
            )

        # Ensure output directory exists
        self.output_path.parent.mkdir(parents=True, exist_ok=True)

        # Write video
        writer = imageio.get_writer(
            str(self.output_path),
            fps=self.fps,
            codec=self.codec,
            quality=self.quality,
        )

        for frame in self._frames:
            writer.append_data(frame)

        writer.close()

        return self.output_path

    def clear(self) -> None:
        """Clear captured frames."""
        self._frames.clear()

    @property
    def frame_count(self) -> int:
        """Get number of captured frames."""
        return len(self._frames)

    def __enter__(self) -> "VideoRecorder":
        """Context manager entry."""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        """Context manager exit - saves video if frames were captured."""
        if self._frames:
            self.save()


def record_episode(
    env,
    policy=None,
    output_path: Union[str, Path] = "episode.mp4",
    max_steps: int = 1000,
    fps: int = 30,
) -> Path:
    """Record a single episode to video.

    Args:
        env: Gymnasium environment (must support rgb_array render mode)
        policy: Optional policy function (obs -> action). Uses random if None.
        output_path: Output video path
        max_steps: Maximum steps to record
        fps: Video frames per second

    Returns:
        Path to saved video
    """
    recorder = VideoRecorder(output_path, fps=fps)

    # Reset environment
    obs, info = env.reset()

    for step in range(max_steps):
        # Render and capture
        frame = env.render()
        if frame is not None:
            recorder.capture(frame)

        # Get action
        if policy is not None:
            action = policy(obs)
        else:
            action = env.action_space.sample()

        # Step
        obs, reward, terminated, truncated, info = env.step(action)

        if terminated or truncated:
            break

    return recorder.save()


def record_episodes(
    env,
    policy=None,
    output_dir: Union[str, Path] = "videos",
    num_episodes: int = 5,
    max_steps_per_episode: int = 1000,
    fps: int = 30,
) -> List[Path]:
    """Record multiple episodes to separate video files.

    Args:
        env: Gymnasium environment
        policy: Optional policy function
        output_dir: Directory for output videos
        num_episodes: Number of episodes to record
        max_steps_per_episode: Maximum steps per episode
        fps: Video frames per second

    Returns:
        List of paths to saved videos
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    paths = []
    for i in range(num_episodes):
        path = output_dir / f"episode_{i:03d}.mp4"
        saved_path = record_episode(
            env,
            policy=policy,
            output_path=path,
            max_steps=max_steps_per_episode,
            fps=fps,
        )
        paths.append(saved_path)

    return paths
