#!/usr/bin/env python3
"""Render the polished characters."""

import mujoco
import numpy as np
from PIL import Image

# Same XML as live_mujoco.py
XML = """
<mujoco model="polished_agents">
    <option timestep="0.002" gravity="0 0 -9.81"/>

    <visual>
        <global offwidth="1920" offheight="1080"/>
        <quality shadowsize="8192" offsamples="8"/>
        <map znear="0.05" zfar="50"/>
    </visual>

    <asset>
        <material name="ground" rgba="0.93 0.91 0.88 1" specular="0.15" shininess="0.2" reflectance="0.03"/>
        <material name="wall" rgba="0.55 0.58 0.65 1" specular="0.05" shininess="0.05"/>
        <material name="seeker_body" rgba="1.0 0.42 0.38 1" specular="0.5" shininess="0.4"/>
        <material name="seeker_highlight" rgba="1.0 0.55 0.5 1" specular="0.6" shininess="0.5"/>
        <material name="hider_body" rgba="0.18 0.82 0.72 1" specular="0.5" shininess="0.4"/>
        <material name="hider_highlight" rgba="0.3 0.9 0.8 1" specular="0.6" shininess="0.5"/>
        <material name="eye_white" rgba="1.0 1.0 1.0 1" specular="0.8" shininess="0.9"/>
        <material name="eye_pupil" rgba="0.1 0.1 0.12 1" specular="0.9" shininess="1.0"/>
        <material name="box" rgba="1.0 0.78 0.24 1" specular="0.4" shininess="0.3"/>
        <material name="box_dark" rgba="0.9 0.65 0.15 1" specular="0.3" shininess="0.2"/>
    </asset>

    <worldbody>
        <light name="key" pos="4 -4 10" dir="-0.25 0.25 -0.9" diffuse="1.0 0.95 0.9" specular="0.5 0.5 0.5" castshadow="true"/>
        <light name="fill" pos="-5 5 6" dir="0.4 -0.4 -0.8" diffuse="0.5 0.55 0.65" castshadow="false"/>
        <light name="rim" pos="0 8 3" dir="0 -0.9 -0.4" diffuse="0.3 0.35 0.4" castshadow="false"/>

        <camera name="main" pos="8 8 6" xyaxes="-0.707 0.707 0 -0.408 -0.408 0.816" fovy="50"/>
        <camera name="close" pos="3 3 2.5" xyaxes="-0.707 0.707 0 -0.408 -0.408 0.816" fovy="60"/>

        <body name="ground" pos="0 0 -0.05">
            <geom type="box" size="10 10 0.05" material="ground"/>
        </body>

        <body name="wall_n" pos="0 6 0.8"><geom type="box" size="6.3 0.15 0.8" material="wall"/></body>
        <body name="wall_s" pos="0 -6 0.8"><geom type="box" size="6.3 0.15 0.8" material="wall"/></body>
        <body name="wall_e" pos="6 0 0.8"><geom type="box" size="0.15 6.3 0.8" material="wall"/></body>
        <body name="wall_w" pos="-6 0 0.8"><geom type="box" size="0.15 6.3 0.8" material="wall"/></body>

        <body name="seeker_0" pos="-1 -1 0.42">
            <freejoint name="s0"/>
            <geom name="s0_body" type="capsule" size="0.32 0.22" material="seeker_body" mass="8"/>
            <geom name="s0_head" type="sphere" size="0.28" pos="0 0 0.38" material="seeker_body"/>
            <geom name="s0_belly" type="sphere" size="0.18" pos="0.12 0 -0.05" material="seeker_highlight"/>
            <geom name="s0_eye_l_w" type="sphere" size="0.09" pos="0.2 0.1 0.42" material="eye_white"/>
            <geom name="s0_eye_l_p" type="sphere" size="0.05" pos="0.26 0.1 0.43" material="eye_pupil"/>
            <geom name="s0_eye_r_w" type="sphere" size="0.09" pos="0.2 -0.1 0.42" material="eye_white"/>
            <geom name="s0_eye_r_p" type="sphere" size="0.05" pos="0.26 -0.1 0.43" material="eye_pupil"/>
        </body>

        <body name="seeker_1" pos="-2 0.5 0.42">
            <freejoint name="s1"/>
            <geom name="s1_body" type="capsule" size="0.32 0.22" material="seeker_body" mass="8"/>
            <geom name="s1_head" type="sphere" size="0.28" pos="0 0 0.38" material="seeker_body"/>
            <geom name="s1_belly" type="sphere" size="0.18" pos="0.12 0 -0.05" material="seeker_highlight"/>
            <geom name="s1_eye_l_w" type="sphere" size="0.09" pos="0.2 0.1 0.42" material="eye_white"/>
            <geom name="s1_eye_l_p" type="sphere" size="0.05" pos="0.26 0.1 0.43" material="eye_pupil"/>
            <geom name="s1_eye_r_w" type="sphere" size="0.09" pos="0.2 -0.1 0.42" material="eye_white"/>
            <geom name="s1_eye_r_p" type="sphere" size="0.05" pos="0.26 -0.1 0.43" material="eye_pupil"/>
        </body>

        <body name="hider_0" pos="2 2 0.42">
            <freejoint name="h0"/>
            <geom name="h0_body" type="capsule" size="0.32 0.22" material="hider_body" mass="8"/>
            <geom name="h0_head" type="sphere" size="0.28" pos="0 0 0.38" material="hider_body"/>
            <geom name="h0_belly" type="sphere" size="0.18" pos="0.12 0 -0.05" material="hider_highlight"/>
            <geom name="h0_eye_l_w" type="sphere" size="0.09" pos="0.2 0.1 0.42" material="eye_white"/>
            <geom name="h0_eye_l_p" type="sphere" size="0.05" pos="0.26 0.1 0.43" material="eye_pupil"/>
            <geom name="h0_eye_r_w" type="sphere" size="0.09" pos="0.2 -0.1 0.42" material="eye_white"/>
            <geom name="h0_eye_r_p" type="sphere" size="0.05" pos="0.26 -0.1 0.43" material="eye_pupil"/>
        </body>

        <body name="hider_1" pos="1 3 0.42">
            <freejoint name="h1"/>
            <geom name="h1_body" type="capsule" size="0.32 0.22" material="hider_body" mass="8"/>
            <geom name="h1_head" type="sphere" size="0.28" pos="0 0 0.38" material="hider_body"/>
            <geom name="h1_belly" type="sphere" size="0.18" pos="0.12 0 -0.05" material="hider_highlight"/>
            <geom name="h1_eye_l_w" type="sphere" size="0.09" pos="0.2 0.1 0.42" material="eye_white"/>
            <geom name="h1_eye_l_p" type="sphere" size="0.05" pos="0.26 0.1 0.43" material="eye_pupil"/>
            <geom name="h1_eye_r_w" type="sphere" size="0.09" pos="0.2 -0.1 0.42" material="eye_white"/>
            <geom name="h1_eye_r_p" type="sphere" size="0.05" pos="0.26 -0.1 0.43" material="eye_pupil"/>
        </body>

        <body name="box_0" pos="0 1 0.45">
            <freejoint/>
            <geom type="box" size="0.42 0.42 0.42" material="box" mass="4"/>
            <geom type="box" size="0.35 0.35 0.02" pos="0 0 0.42" material="box_dark"/>
        </body>
        <body name="box_1" pos="-0.5 -2 0.45">
            <freejoint/>
            <geom type="box" size="0.42 0.42 0.42" material="box" mass="4"/>
            <geom type="box" size="0.35 0.35 0.02" pos="0 0 0.42" material="box_dark"/>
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

print("Rendering polished characters...")
model = mujoco.MjModel.from_xml_string(XML)
data = mujoco.MjData(model)
renderer = mujoco.Renderer(model, width=1920, height=1080)

# Step a few times to settle
for _ in range(50):
    mujoco.mj_step(model, data)

# Render main view
cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "main")
renderer.update_scene(data, camera=cam_id)
Image.fromarray(renderer.render()).save("characters_main.png")
print("Saved characters_main.png")

# Render close-up
cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "close")
renderer.update_scene(data, camera=cam_id)
Image.fromarray(renderer.render()).save("characters_closeup.png")
print("Saved characters_closeup.png")

renderer.close()
print("Done! Open with: open characters_main.png characters_closeup.png")
