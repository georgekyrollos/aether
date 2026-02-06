#!/usr/bin/env python3
"""Polished MuJoCo demo - OpenAI-style visuals."""

import mujoco
import numpy as np
from PIL import Image

# Hand-crafted MJCF for maximum visual quality
POLISHED_XML = """
<mujoco model="polished_arena">
    <option timestep="0.002" gravity="0 0 -9.81" integrator="implicit"/>

    <visual>
        <global offwidth="1920" offheight="1080"/>
        <quality shadowsize="8192" offsamples="8"/>
        <map force="0.1" zfar="30"/>
        <rgba haze="0.15 0.25 0.35 1"/>
    </visual>

    <asset>
        <!-- Floor material - subtle warm gray -->
        <material name="floor_mat" rgba="0.95 0.93 0.9 1" specular="0.3" shininess="0.5" reflectance="0.1"/>

        <!-- Wall material - soft blue-gray -->
        <material name="wall_mat" rgba="0.55 0.6 0.7 1" specular="0.1" shininess="0.1"/>

        <!-- Agent materials - vibrant and slightly glossy -->
        <material name="agent_coral" rgba="1.0 0.45 0.4 1" specular="0.6" shininess="0.4"/>
        <material name="agent_teal" rgba="0.2 0.85 0.75 1" specular="0.6" shininess="0.4"/>
        <material name="agent_purple" rgba="0.65 0.45 0.9 1" specular="0.6" shininess="0.4"/>

        <!-- Box materials - warm gold with nice sheen -->
        <material name="box_gold" rgba="1.0 0.82 0.3 1" specular="0.5" shininess="0.3"/>
        <material name="box_orange" rgba="1.0 0.55 0.25 1" specular="0.5" shininess="0.3"/>

        <!-- Accent materials -->
        <material name="mint" rgba="0.4 0.95 0.65 1" specular="0.5" shininess="0.3"/>
    </asset>

    <worldbody>
        <!-- Lighting - key + fill + rim for cinematic look -->
        <light name="key" pos="3 3 8" dir="-0.3 -0.3 -0.9" diffuse="0.9 0.87 0.8" specular="0.5 0.5 0.5" castshadow="true"/>
        <light name="fill" pos="-4 -2 6" dir="0.4 0.2 -0.9" diffuse="0.35 0.4 0.5" specular="0.1 0.1 0.1" castshadow="false"/>
        <light name="rim" pos="0 -6 4" dir="0 0.8 -0.6" diffuse="0.25 0.25 0.3" specular="0.2 0.2 0.2" castshadow="false"/>
        <light name="ambient" pos="0 0 10" diffuse="0.2 0.2 0.25" ambient="0.15 0.15 0.18" castshadow="false"/>

        <!-- Cameras -->
        <camera name="cinematic" pos="7 7 5" xyaxes="-0.707 0.707 0 -0.408 -0.408 0.816" fovy="50"/>
        <camera name="hero" pos="5 0 3" xyaxes="0 1 0 -0.514 0 0.857" fovy="55"/>
        <camera name="top" pos="0 0 12" xyaxes="1 0 0 0 1 0" fovy="60"/>

        <!-- Floor - large and slightly elevated edges for depth -->
        <body name="floor" pos="0 0 0">
            <geom type="box" size="6 6 0.15" material="floor_mat" contype="1" conaffinity="1"/>
        </body>

        <!-- Walls - with slight bevel effect using multiple geoms -->
        <body name="wall_n" pos="0 6 1">
            <geom type="box" size="6.3 0.15 1" material="wall_mat"/>
        </body>
        <body name="wall_s" pos="0 -6 1">
            <geom type="box" size="6.3 0.15 1" material="wall_mat"/>
        </body>
        <body name="wall_e" pos="6 0 1">
            <geom type="box" size="0.15 6.3 1" material="wall_mat"/>
        </body>
        <body name="wall_w" pos="-6 0 1">
            <geom type="box" size="0.15 6.3 1" material="wall_mat"/>
        </body>

        <!-- Agent 1 - Coral (hero agent) -->
        <body name="agent_0" pos="0 0 0.65">
            <freejoint name="agent_0_joint"/>
            <geom name="agent_0_body" type="capsule" size="0.28 0.35" material="agent_coral" mass="8"/>
            <geom name="agent_0_eye1" type="sphere" size="0.08" pos="0.15 0.12 0.25" material="wall_mat"/>
            <geom name="agent_0_eye2" type="sphere" size="0.08" pos="0.15 -0.12 0.25" material="wall_mat"/>
        </body>

        <!-- Agent 2 - Teal -->
        <body name="agent_1" pos="-2.5 -2.5 0.65">
            <freejoint name="agent_1_joint"/>
            <geom name="agent_1_body" type="capsule" size="0.28 0.35" material="agent_teal" mass="8"/>
            <geom name="agent_1_eye1" type="sphere" size="0.08" pos="0.15 0.12 0.25" material="wall_mat"/>
            <geom name="agent_1_eye2" type="sphere" size="0.08" pos="0.15 -0.12 0.25" material="wall_mat"/>
        </body>

        <!-- Agent 3 - Purple -->
        <body name="agent_2" pos="2.5 -2 0.65">
            <freejoint name="agent_2_joint"/>
            <geom name="agent_2_body" type="capsule" size="0.28 0.35" material="agent_purple" mass="8"/>
            <geom name="agent_2_eye1" type="sphere" size="0.08" pos="0.15 0.12 0.25" material="wall_mat"/>
            <geom name="agent_2_eye2" type="sphere" size="0.08" pos="0.15 -0.12 0.25" material="wall_mat"/>
        </body>

        <!-- Boxes - movable obstacles with rounded appearance -->
        <body name="box_0" pos="2 2 0.55">
            <freejoint name="box_0_joint"/>
            <geom type="box" size="0.45 0.45 0.4" material="box_gold" mass="4"/>
        </body>

        <body name="box_1" pos="-2 2.5 0.55">
            <freejoint name="box_1_joint"/>
            <geom type="box" size="0.45 0.45 0.4" material="box_gold" mass="4"/>
        </body>

        <body name="box_2" pos="3 -1 0.55">
            <freejoint name="box_2_joint"/>
            <geom type="box" size="0.45 0.45 0.4" material="box_orange" mass="4"/>
        </body>

        <body name="box_3" pos="-3 0 0.55">
            <freejoint name="box_3_joint"/>
            <geom type="box" size="0.45 0.45 0.4" material="box_orange" mass="4"/>
        </body>

        <!-- Goal marker - glowing mint cylinder -->
        <body name="goal" pos="3.5 3.5 0.05">
            <geom type="cylinder" size="0.5 0.03" material="mint"/>
        </body>
    </worldbody>

    <actuator>
        <motor name="agent_0_x" joint="agent_0_joint" gear="1 0 0 0 0 0" ctrllimited="true" ctrlrange="-1 1"/>
        <motor name="agent_0_y" joint="agent_0_joint" gear="0 1 0 0 0 0" ctrllimited="true" ctrlrange="-1 1"/>
        <motor name="agent_1_x" joint="agent_1_joint" gear="1 0 0 0 0 0" ctrllimited="true" ctrlrange="-1 1"/>
        <motor name="agent_1_y" joint="agent_1_joint" gear="0 1 0 0 0 0" ctrllimited="true" ctrlrange="-1 1"/>
        <motor name="agent_2_x" joint="agent_2_joint" gear="1 0 0 0 0 0" ctrllimited="true" ctrlrange="-1 1"/>
        <motor name="agent_2_y" joint="agent_2_joint" gear="0 1 0 0 0 0" ctrllimited="true" ctrlrange="-1 1"/>
    </actuator>
</mujoco>
"""

def main():
    print("Loading polished MuJoCo scene...")
    model = mujoco.MjModel.from_xml_string(POLISHED_XML)
    data = mujoco.MjData(model)

    # Create renderer
    renderer = mujoco.Renderer(model, width=1920, height=1080)

    print("Rendering cinematic frames...")
    frames = []

    # Get camera ID
    cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "cinematic")

    for step in range(400):
        # Apply forces to agents - semi-random movement
        t = step * 0.02
        data.ctrl[0] = 60 * np.sin(t * 1.5)  # Agent 0 x
        data.ctrl[1] = 60 * np.cos(t * 1.2)  # Agent 0 y
        data.ctrl[2] = 50 * np.cos(t * 1.8)  # Agent 1 x
        data.ctrl[3] = 50 * np.sin(t * 1.4)  # Agent 1 y
        data.ctrl[4] = 45 * np.sin(t * 2.0)  # Agent 2 x
        data.ctrl[5] = 45 * np.cos(t * 1.6)  # Agent 2 y

        # Step physics
        mujoco.mj_step(model, data)

        # Render every 2nd frame
        if step % 2 == 0:
            renderer.update_scene(data, camera=cam_id)
            frame = renderer.render()
            frames.append(frame)

    print(f"Captured {len(frames)} frames")

    # Save high quality image
    Image.fromarray(frames[50]).save("polished_screenshot.png")
    print("Saved polished_screenshot.png")

    # Save smooth GIF
    imgs = [Image.fromarray(f) for f in frames]
    imgs[0].save(
        "polished_demo.gif",
        save_all=True,
        append_images=imgs[1:],
        duration=33,  # ~30fps
        loop=0
    )
    print("Saved polished_demo.gif")

    renderer.close()
    print("Done!")

if __name__ == "__main__":
    main()
