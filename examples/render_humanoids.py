#!/usr/bin/env python3
"""Render the OpenAI-style humanoid agents."""

import mujoco
import numpy as np
from PIL import Image

# Same XML as live_mujoco.py
XML = """
<mujoco model="openai_agents">
    <option timestep="0.002" gravity="0 0 -9.81"/>

    <visual>
        <global offwidth="1920" offheight="1080"/>
        <quality shadowsize="8192" offsamples="8"/>
        <map znear="0.05" zfar="50"/>
        <headlight ambient="0.4 0.4 0.4" diffuse="0.4 0.4 0.4"/>
    </visual>

    <asset>
        <material name="ground" rgba="0.9 0.9 0.9 1" specular="0.1" shininess="0.1" reflectance="0.02"/>
        <material name="wall" rgba="0.6 0.6 0.65 1" specular="0.05" shininess="0.05"/>
        <material name="seeker" rgba="0.95 0.35 0.3 1" specular="0.3" shininess="0.3"/>
        <material name="hider" rgba="0.4 0.75 0.95 1" specular="0.3" shininess="0.3"/>
        <material name="eye" rgba="0.15 0.15 0.15 1" specular="0.1" shininess="0.1"/>
        <material name="box" rgba="0.85 0.7 0.15 1" specular="0.2" shininess="0.2"/>
    </asset>

    <worldbody>
        <light name="key" pos="5 -5 12" dir="-0.3 0.3 -0.9" diffuse="1.0 0.98 0.95" specular="0.3 0.3 0.3" castshadow="true"/>
        <light name="fill" pos="-6 6 8" dir="0.4 -0.4 -0.8" diffuse="0.5 0.52 0.58" castshadow="false"/>
        <light name="back" pos="0 10 5" dir="0 -0.8 -0.5" diffuse="0.25 0.25 0.3" castshadow="false"/>

        <camera name="main" pos="6 -6 5" xyaxes="0.707 0.707 0 -0.408 0.408 0.816" fovy="50"/>
        <camera name="close" pos="2 -2 1.5" xyaxes="0.707 0.707 0 -0.408 0.408 0.816" fovy="60"/>

        <body name="ground" pos="0 0 0">
            <geom type="plane" size="15 15 0.1" material="ground"/>
        </body>

        <body name="wall_n" pos="0 8 1"><geom type="box" size="8.5 0.2 1" material="wall"/></body>
        <body name="wall_s" pos="0 -8 1"><geom type="box" size="8.5 0.2 1" material="wall"/></body>
        <body name="wall_e" pos="8 0 1"><geom type="box" size="0.2 8.5 1" material="wall"/></body>
        <body name="wall_w" pos="-8 0 1"><geom type="box" size="0.2 8.5 1" material="wall"/></body>

        <!-- SEEKER 1 (Red) -->
        <body name="seeker_0" pos="-1 0 0.55">
            <freejoint name="s0"/>
            <geom name="s0_head" type="sphere" size="0.22" pos="0 0 0.45" material="seeker"/>
            <geom name="s0_eye_l" type="capsule" size="0.025 0.04" pos="0.15 0.08 0.48" euler="0 70 0" material="eye"/>
            <geom name="s0_eye_r" type="capsule" size="0.025 0.04" pos="0.15 -0.08 0.48" euler="0 70 0" material="eye"/>
            <geom name="s0_body" type="capsule" size="0.18 0.15" pos="0 0 0.1" material="seeker" mass="5"/>
            <geom name="s0_arm_l" type="capsule" size="0.07 0.12" pos="0 0.28 0.15" euler="0 0 30" material="seeker"/>
            <geom name="s0_arm_r" type="capsule" size="0.07 0.12" pos="0 -0.28 0.15" euler="0 0 -30" material="seeker"/>
            <geom name="s0_leg_l" type="capsule" size="0.08 0.14" pos="0 0.1 -0.25" material="seeker"/>
            <geom name="s0_leg_r" type="capsule" size="0.08 0.14" pos="0 -0.1 -0.25" material="seeker"/>
        </body>

        <!-- SEEKER 2 (Red) -->
        <body name="seeker_1" pos="-2.5 1 0.55">
            <freejoint name="s1"/>
            <geom name="s1_head" type="sphere" size="0.22" pos="0 0 0.45" material="seeker"/>
            <geom name="s1_eye_l" type="capsule" size="0.025 0.04" pos="0.15 0.08 0.48" euler="0 70 0" material="eye"/>
            <geom name="s1_eye_r" type="capsule" size="0.025 0.04" pos="0.15 -0.08 0.48" euler="0 70 0" material="eye"/>
            <geom name="s1_body" type="capsule" size="0.18 0.15" pos="0 0 0.1" material="seeker" mass="5"/>
            <geom name="s1_arm_l" type="capsule" size="0.07 0.12" pos="0 0.28 0.15" euler="0 0 30" material="seeker"/>
            <geom name="s1_arm_r" type="capsule" size="0.07 0.12" pos="0 -0.28 0.15" euler="0 0 -30" material="seeker"/>
            <geom name="s1_leg_l" type="capsule" size="0.08 0.14" pos="0 0.1 -0.25" material="seeker"/>
            <geom name="s1_leg_r" type="capsule" size="0.08 0.14" pos="0 -0.1 -0.25" material="seeker"/>
        </body>

        <!-- HIDER 1 (Blue) -->
        <body name="hider_0" pos="2 1 0.55">
            <freejoint name="h0"/>
            <geom name="h0_head" type="sphere" size="0.22" pos="0 0 0.45" material="hider"/>
            <geom name="h0_eye_l" type="capsule" size="0.025 0.04" pos="0.15 0.08 0.48" euler="0 70 0" material="eye"/>
            <geom name="h0_eye_r" type="capsule" size="0.025 0.04" pos="0.15 -0.08 0.48" euler="0 70 0" material="eye"/>
            <geom name="h0_body" type="capsule" size="0.18 0.15" pos="0 0 0.1" material="hider" mass="5"/>
            <geom name="h0_arm_l" type="capsule" size="0.07 0.12" pos="0 0.28 0.15" euler="0 0 30" material="hider"/>
            <geom name="h0_arm_r" type="capsule" size="0.07 0.12" pos="0 -0.28 0.15" euler="0 0 -30" material="hider"/>
            <geom name="h0_leg_l" type="capsule" size="0.08 0.14" pos="0 0.1 -0.25" material="hider"/>
            <geom name="h0_leg_r" type="capsule" size="0.08 0.14" pos="0 -0.1 -0.25" material="hider"/>
        </body>

        <!-- HIDER 2 (Blue) -->
        <body name="hider_1" pos="3 -0.5 0.55">
            <freejoint name="h1"/>
            <geom name="h1_head" type="sphere" size="0.22" pos="0 0 0.45" material="hider"/>
            <geom name="h1_eye_l" type="capsule" size="0.025 0.04" pos="0.15 0.08 0.48" euler="0 70 0" material="eye"/>
            <geom name="h1_eye_r" type="capsule" size="0.025 0.04" pos="0.15 -0.08 0.48" euler="0 70 0" material="eye"/>
            <geom name="h1_body" type="capsule" size="0.18 0.15" pos="0 0 0.1" material="hider" mass="5"/>
            <geom name="h1_arm_l" type="capsule" size="0.07 0.12" pos="0 0.28 0.15" euler="0 0 30" material="hider"/>
            <geom name="h1_arm_r" type="capsule" size="0.07 0.12" pos="0 -0.28 0.15" euler="0 0 -30" material="hider"/>
            <geom name="h1_leg_l" type="capsule" size="0.08 0.14" pos="0 0.1 -0.25" material="hider"/>
            <geom name="h1_leg_r" type="capsule" size="0.08 0.14" pos="0 -0.1 -0.25" material="hider"/>
        </body>

        <!-- BOX -->
        <body name="box_0" pos="0.5 2.5 0.5">
            <freejoint/>
            <geom type="box" size="0.5 0.5 0.5" material="box" mass="4"/>
        </body>
    </worldbody>

    <actuator>
        <motor joint="s0" gear="1 0 0 0 0 0" ctrlrange="-1 1"/>
        <motor joint="s0" gear="0 1 0 0 0 0" ctrlrange="-1 1"/>
        <motor joint="s1" gear="1 0 0 0 0 0" ctrlrange="-1 1"/>
        <motor joint="s1" gear="0 1 0 0 0 0" ctrlrange="-1 1"/>
        <motor joint="h0" gear="1 0 0 0 0 0" ctrlrange="-1 1"/>
        <motor joint="h0" gear="0 1 0 0 0 0" ctrlrange="-1 1"/>
        <motor joint="h1" gear="1 0 0 0 0 0" ctrlrange="-1 1"/>
        <motor joint="h1" gear="0 1 0 0 0 0" ctrlrange="-1 1"/>
    </actuator>
</mujoco>
"""

print("Rendering OpenAI-style humanoid agents...")
model = mujoco.MjModel.from_xml_string(XML)
data = mujoco.MjData(model)
renderer = mujoco.Renderer(model, width=1920, height=1080)

# Let physics settle
for _ in range(100):
    mujoco.mj_step(model, data)

# Render main view
cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "main")
renderer.update_scene(data, camera=cam_id)
Image.fromarray(renderer.render()).save("humanoids_main.png")
print("Saved humanoids_main.png")

# Render close-up
cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "close")
renderer.update_scene(data, camera=cam_id)
Image.fromarray(renderer.render()).save("humanoids_closeup.png")
print("Saved humanoids_closeup.png")

renderer.close()
print("Done! View with: open humanoids_main.png humanoids_closeup.png")
