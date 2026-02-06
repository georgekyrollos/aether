"""Rendering configuration for Aether environments."""

from dataclasses import dataclass
from typing import Tuple, Optional, List
from enum import Enum


class CameraMode(Enum):
    """Camera tracking modes."""

    FIXED = "fixed"
    TRACK = "track"  # Track a body
    TRACKCOM = "trackcom"  # Track center of mass
    FREE = "free"  # Free-flying camera


@dataclass
class CameraConfig:
    """Configuration for a camera view."""

    name: str
    position: Tuple[float, float, float]
    target: Tuple[float, float, float] = (0, 0, 0)
    fovy: float = 45  # Vertical field of view in degrees
    mode: CameraMode = CameraMode.FIXED
    track_body: Optional[str] = None  # Body to track (for TRACK mode)

    def to_xml(self) -> str:
        """Generate MJCF XML for this camera."""
        pos_str = " ".join(f"{v:.2f}" for v in self.position)

        attrs = [f'name="{self.name}"', f'pos="{pos_str}"', f'fovy="{self.fovy}"']

        if self.mode != CameraMode.FIXED:
            attrs.append(f'mode="{self.mode.value}"')

        return f'<camera {" ".join(attrs)}/>'


@dataclass
class RendererConfig:
    """Configuration for the Aether renderer.

    Controls visual quality, camera presets, and rendering options.
    """

    # Window/viewport settings
    width: int = 1920
    height: int = 1080
    max_geom: int = 10000

    # Rendering quality
    shadow_enabled: bool = True
    reflection_enabled: bool = False
    fog_enabled: bool = False

    # Background color (sky/void)
    background_color: Tuple[float, float, float] = (0.95, 0.95, 0.97)

    # Default cameras
    cameras: List[CameraConfig] = None

    def __post_init__(self):
        """Initialize default cameras if not provided."""
        if self.cameras is None:
            self.cameras = self.default_cameras()

    @staticmethod
    def default_cameras() -> List[CameraConfig]:
        """Get default camera presets for Aether environments."""
        return [
            # Overhead view
            CameraConfig(
                name="overhead",
                position=(0, 0, 20),
                target=(0, 0, 0),
                fovy=50,
                mode=CameraMode.FIXED,
            ),
            # Isometric view
            CameraConfig(
                name="isometric",
                position=(15, 15, 12),
                target=(0, 0, 0),
                fovy=45,
                mode=CameraMode.FIXED,
            ),
            # Side view
            CameraConfig(
                name="side",
                position=(20, 0, 5),
                target=(0, 0, 1),
                fovy=45,
                mode=CameraMode.FIXED,
            ),
            # Low angle
            CameraConfig(
                name="low_angle",
                position=(12, 12, 3),
                target=(0, 0, 1),
                fovy=60,
                mode=CameraMode.FIXED,
            ),
        ]

    def get_camera(self, name: str) -> Optional[CameraConfig]:
        """Get a camera configuration by name.

        Args:
            name: Camera name

        Returns:
            CameraConfig or None if not found
        """
        for cam in self.cameras:
            if cam.name == name:
                return cam
        return None

    def add_camera(self, camera: CameraConfig) -> None:
        """Add a camera configuration.

        Args:
            camera: Camera configuration to add
        """
        # Replace if exists, otherwise append
        for i, cam in enumerate(self.cameras):
            if cam.name == camera.name:
                self.cameras[i] = camera
                return
        self.cameras.append(camera)

    def cameras_xml(self) -> str:
        """Generate MJCF XML for all cameras.

        Returns:
            Combined XML string for all cameras
        """
        return "\n        ".join(cam.to_xml() for cam in self.cameras)


class RenderContext:
    """Manages MuJoCo rendering context and viewer state."""

    def __init__(self, model, config: Optional[RendererConfig] = None):
        """Initialize render context.

        Args:
            model: MuJoCo model
            config: Renderer configuration
        """
        import mujoco

        self.model = model
        self.config = config or RendererConfig()

        # Rendering objects (created lazily)
        self._viewer = None
        self._renderer = None
        self._current_camera: int = 0

    def setup_offscreen(self) -> None:
        """Set up offscreen rendering context."""
        import mujoco

        if self._renderer is None:
            self._renderer = mujoco.Renderer(
                self.model,
                width=self.config.width,
                height=self.config.height,
            )

    def render_frame(self, data, camera: Optional[str] = "isometric") -> "np.ndarray":
        """Render a single frame.

        Args:
            data: MuJoCo data
            camera: Camera name to use, defaults to "isometric"

        Returns:
            RGB image array
        """
        import mujoco
        import numpy as np

        self.setup_offscreen()

        # Use specified camera or default to isometric
        cam_id = -1
        if camera is not None:
            cam_id = mujoco.mj_name2id(
                self.model, mujoco.mjtObj.mjOBJ_CAMERA, camera
            )

        # Update scene with camera
        if cam_id >= 0:
            self._renderer.update_scene(data, camera=cam_id)
        else:
            self._renderer.update_scene(data)

        # Render
        return self._renderer.render()

    def close(self) -> None:
        """Clean up rendering resources."""
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None

        if self._viewer is not None:
            self._viewer.close()
            self._viewer = None


def create_follow_camera(
    agent_name: str,
    distance: float = 10.0,
    height: float = 8.0,
    fovy: float = 45,
) -> CameraConfig:
    """Create a camera configuration that follows an agent.

    Args:
        agent_name: Name of agent to follow
        distance: Distance from agent
        height: Camera height
        fovy: Field of view

    Returns:
        CameraConfig for following the agent
    """
    return CameraConfig(
        name=f"follow_{agent_name}",
        position=(distance, 0, height),
        target=(0, 0, 0),
        fovy=fovy,
        mode=CameraMode.TRACK,
        track_body=agent_name,
    )
