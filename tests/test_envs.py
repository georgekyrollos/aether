"""Tests for Aether environments."""

import pytest
import numpy as np


class TestArenaEnv:
    """Tests for the Arena environment."""

    def test_create_env(self):
        """Test environment creation."""
        from aether.envs import ArenaEnv

        env = ArenaEnv(render_mode=None, num_agents=1)
        assert env is not None
        env.close()

    def test_reset(self):
        """Test environment reset."""
        from aether.envs import ArenaEnv

        env = ArenaEnv(render_mode=None, num_agents=1)
        obs, info = env.reset()

        assert obs is not None
        assert isinstance(obs, np.ndarray)
        assert info is not None
        assert isinstance(info, dict)

        env.close()

    def test_step(self):
        """Test environment step."""
        from aether.envs import ArenaEnv

        env = ArenaEnv(render_mode=None, num_agents=1)
        env.reset()

        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)

        assert obs is not None
        assert isinstance(reward, (int, float))
        assert isinstance(terminated, bool)
        assert isinstance(truncated, bool)
        assert isinstance(info, dict)

        env.close()

    def test_action_space(self):
        """Test action space is properly defined."""
        from aether.envs import ArenaEnv
        from gymnasium import spaces

        env = ArenaEnv(render_mode=None, num_agents=1)

        assert env.action_space is not None
        assert isinstance(env.action_space, spaces.Box)

        # Sample action should be valid
        action = env.action_space.sample()
        assert env.action_space.contains(action)

        env.close()

    def test_observation_space(self):
        """Test observation space is properly defined."""
        from aether.envs import ArenaEnv
        from gymnasium import spaces

        env = ArenaEnv(render_mode=None, num_agents=1)

        assert env.observation_space is not None
        assert isinstance(env.observation_space, spaces.Box)

        # Reset observation should be in observation space
        obs, _ = env.reset()
        assert env.observation_space.contains(obs)

        env.close()

    def test_multiple_agents(self):
        """Test environment with multiple agents."""
        from aether.envs import ArenaEnv

        env = ArenaEnv(render_mode=None, num_agents=3)
        obs, info = env.reset()

        # Should have 3 agents
        assert len(env.agents) == 3

        env.close()

    def test_with_boxes(self):
        """Test environment with movable boxes."""
        from aether.envs import ArenaEnv

        env = ArenaEnv(render_mode=None, num_agents=1, num_boxes=3)
        obs, info = env.reset()

        assert obs is not None
        # Observation should include box positions
        # Agent: 6 values (pos + vel), boxes: 3 each
        expected_obs_size = 6 + 3 * 3
        assert obs.shape[0] == expected_obs_size

        env.close()

    def test_episode_truncation(self):
        """Test that episodes are truncated at max steps."""
        from aether.envs import ArenaEnv

        max_steps = 10
        env = ArenaEnv(render_mode=None, num_agents=1, max_episode_steps=max_steps)
        env.reset()

        for i in range(max_steps):
            action = env.action_space.sample()
            obs, reward, terminated, truncated, info = env.step(action)

            if i < max_steps - 1:
                assert not truncated
            else:
                assert truncated

        env.close()


class TestSceneBuilder:
    """Tests for the SceneBuilder."""

    def test_basic_scene(self):
        """Test building a basic scene."""
        from aether.core.scene import SceneBuilder

        scene = SceneBuilder()
        scene.with_floor(size=10)
        scene.with_walls()
        scene.add_agent("agent", position=(0, 0))

        xml = scene.build()
        assert "<mujoco" in xml
        assert "agent" in xml

    def test_fluent_api(self):
        """Test fluent API chaining."""
        from aether.core.scene import SceneBuilder

        xml = (
            SceneBuilder()
            .with_floor(size=10, color="cloud")
            .with_walls(height=2)
            .add_agent("player", position=(0, 0), color="coral")
            .add_box(position=(3, 3, 0.5), color="gold", movable=True)
            .build()
        )

        assert "player" in xml
        assert "floor" in xml

    def test_multiple_agents(self):
        """Test adding multiple agents."""
        from aether.core.scene import SceneBuilder

        scene = (
            SceneBuilder()
            .with_floor()
            .add_agent("agent_a", position=(0, 0), color="coral")
            .add_agent("agent_b", position=(5, 5), color="teal")
        )

        assert len(scene.agents) == 2
        assert "agent_a" in scene.agents
        assert "agent_b" in scene.agents


class TestTheme:
    """Tests for the theme system."""

    def test_colors(self):
        """Test color palette."""
        from aether.theme.colors import get_color, get_rgba, COLORS

        assert "coral" in COLORS
        assert "teal" in COLORS
        assert "gold" in COLORS

        coral = get_color("coral")
        assert len(coral) == 3
        assert all(0 <= v <= 1 for v in coral)

        coral_rgba = get_rgba("coral", alpha=0.5)
        assert len(coral_rgba) == 4
        assert coral_rgba[3] == 0.5

    def test_unknown_color_raises(self):
        """Test that unknown colors raise KeyError."""
        from aether.theme.colors import get_color

        with pytest.raises(KeyError):
            get_color("not_a_color")

    def test_materials(self):
        """Test material definitions."""
        from aether.theme.materials import MATERIALS, get_material

        assert "flat_matte" in MATERIALS
        assert "floor" in MATERIALS

        mat = get_material("flat_matte")
        assert mat.specular < 0.5  # Should be low for matte look

    def test_lighting(self):
        """Test lighting presets."""
        from aether.theme.lighting import LIGHTING_PRESETS, get_lighting_xml

        assert "default" in LIGHTING_PRESETS
        assert "studio" in LIGHTING_PRESETS

        xml = get_lighting_xml("default")
        assert "<light" in xml


class TestXMLBuilder:
    """Tests for the XML builder."""

    def test_basic_build(self):
        """Test building basic XML."""
        from aether.utils.xml_builder import XMLBuilder

        builder = XMLBuilder(model_name="test")
        builder.add_floor()
        builder.set_lighting()

        xml = builder.build()
        assert "<mujoco" in xml
        assert 'model="test"' in xml

    def test_add_shapes(self):
        """Test adding different shapes."""
        from aether.utils.xml_builder import XMLBuilder

        builder = XMLBuilder()
        builder.add_box("box1", pos=(0, 0, 0.5), size=(0.5, 0.5, 0.5))
        builder.add_sphere("sphere1", pos=(2, 0, 0.5), radius=0.3)
        builder.add_capsule("capsule1", pos=(0, 2, 0.5), radius=0.2, length=0.4)

        xml = builder.build()
        assert "box1" in xml
        assert "sphere1" in xml
        assert "capsule1" in xml


class TestGymnasiumCompliance:
    """Test Gymnasium API compliance."""

    def test_check_env(self):
        """Test environment passes Gymnasium's check_env."""
        from gymnasium.utils.env_checker import check_env
        from aether.envs import ArenaEnv

        env = ArenaEnv(render_mode=None, num_agents=1)

        # This will raise an exception if the env is not compliant
        try:
            check_env(env, skip_render_check=True)
        except Exception as e:
            pytest.fail(f"Environment failed Gymnasium compliance check: {e}")
        finally:
            env.close()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
