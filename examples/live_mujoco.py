#!/usr/bin/env python3
"""
OpenAI-style humanoid agents - stable version.

RUN WITH: mjpython examples/live_mujoco.py
"""

import mujoco
import mujoco.viewer
import numpy as np
import time

XML = """
<mujoco model="openai_agents">
    <option timestep="0.002" gravity="0 0 -9.81"/>

    <visual>
        <quality shadowsize="4096"/>
        <map znear="0.05" zfar="50"/>
        <headlight ambient="0.4 0.4 0.4" diffuse="0.4 0.4 0.4"/>
    </visual>

    <asset>
        <material name="ground" rgba="0.92 0.90 0.88 1" specular="0.1" shininess="0.1" reflectance="0.02"/>
        <material name="wall" rgba="0.55 0.58 0.65 1" specular="0.05" shininess="0.05"/>
        <material name="seeker" rgba="0.95 0.38 0.32 1" specular="0.4" shininess="0.4"/>
        <material name="hider" rgba="0.25 0.78 0.85 1" specular="0.4" shininess="0.4"/>
        <material name="eye_white" rgba="1.0 1.0 1.0 1" specular="0.8" shininess="0.9"/>
        <material name="eye_pupil" rgba="0.1 0.1 0.15 1" specular="0.5" shininess="0.8"/>
        <material name="box" rgba="0.95 0.75 0.2 1" specular="0.3" shininess="0.3"/>
    </asset>

    <worldbody>
        <light name="key" pos="5 -5 12" dir="-0.3 0.3 -0.9" diffuse="1.0 0.98 0.95" specular="0.4 0.4 0.4" castshadow="true"/>
        <light name="fill" pos="-6 6 8" dir="0.4 -0.4 -0.8" diffuse="0.5 0.52 0.58" castshadow="false"/>

        <!-- Ground -->
        <geom name="floor" type="plane" size="15 15 0.1" material="ground"/>

        <!-- Walls -->
        <body name="wall_n" pos="0 7 0.8"><geom type="box" size="7.2 0.15 0.8" material="wall"/></body>
        <body name="wall_s" pos="0 -7 0.8"><geom type="box" size="7.2 0.15 0.8" material="wall"/></body>
        <body name="wall_e" pos="7 0 0.8"><geom type="box" size="0.15 7.2 0.8" material="wall"/></body>
        <body name="wall_w" pos="-7 0 0.8"><geom type="box" size="0.15 7.2 0.8" material="wall"/></body>

        <!-- ============== SEEKER 0 ============== -->
        <body name="seeker_0" pos="-3 -3 0">
            <!-- Slide joints only - no rotation, no falling -->
            <joint name="s0_x" type="slide" axis="1 0 0" damping="20"/>
            <joint name="s0_y" type="slide" axis="0 1 0" damping="20"/>

            <!-- Main body - bowling pin / matryoshka shape -->
            <geom name="s0_base" type="sphere" size="0.28" pos="0 0 0.28" material="seeker"/>
            <geom name="s0_torso" type="capsule" size="0.22 0.12" pos="0 0 0.52" material="seeker"/>
            <geom name="s0_head" type="sphere" size="0.18" pos="0 0 0.78" material="seeker"/>

            <!-- Eyes - white with pupil -->
            <geom name="s0_eye_l_w" type="sphere" size="0.055" pos="0.12 0.08 0.80" material="eye_white"/>
            <geom name="s0_eye_l_p" type="sphere" size="0.03" pos="0.155 0.08 0.81" material="eye_pupil"/>
            <geom name="s0_eye_r_w" type="sphere" size="0.055" pos="0.12 -0.08 0.80" material="eye_white"/>
            <geom name="s0_eye_r_p" type="sphere" size="0.03" pos="0.155 -0.08 0.81" material="eye_pupil"/>

            <!-- Arms - small stubs attached to torso -->
            <geom name="s0_arm_l" type="capsule" size="0.06 0.08" pos="0.05 0.28 0.52" euler="0 90 20" material="seeker"/>
            <geom name="s0_arm_r" type="capsule" size="0.06 0.08" pos="0.05 -0.28 0.52" euler="0 90 -20" material="seeker"/>

            <!-- Legs - small stubs at base -->
            <geom name="s0_leg_l" type="capsule" size="0.07 0.06" pos="0 0.12 0.08" material="seeker"/>
            <geom name="s0_leg_r" type="capsule" size="0.07 0.06" pos="0 -0.12 0.08" material="seeker"/>
        </body>

        <!-- ============== SEEKER 1 ============== -->
        <body name="seeker_1" pos="-4 -1 0">
            <joint name="s1_x" type="slide" axis="1 0 0" damping="20"/>
            <joint name="s1_y" type="slide" axis="0 1 0" damping="20"/>

            <geom name="s1_base" type="sphere" size="0.28" pos="0 0 0.28" material="seeker"/>
            <geom name="s1_torso" type="capsule" size="0.22 0.12" pos="0 0 0.52" material="seeker"/>
            <geom name="s1_head" type="sphere" size="0.18" pos="0 0 0.78" material="seeker"/>

            <geom name="s1_eye_l_w" type="sphere" size="0.055" pos="0.12 0.08 0.80" material="eye_white"/>
            <geom name="s1_eye_l_p" type="sphere" size="0.03" pos="0.155 0.08 0.81" material="eye_pupil"/>
            <geom name="s1_eye_r_w" type="sphere" size="0.055" pos="0.12 -0.08 0.80" material="eye_white"/>
            <geom name="s1_eye_r_p" type="sphere" size="0.03" pos="0.155 -0.08 0.81" material="eye_pupil"/>

            <geom name="s1_arm_l" type="capsule" size="0.06 0.08" pos="0.05 0.28 0.52" euler="0 90 20" material="seeker"/>
            <geom name="s1_arm_r" type="capsule" size="0.06 0.08" pos="0.05 -0.28 0.52" euler="0 90 -20" material="seeker"/>

            <geom name="s1_leg_l" type="capsule" size="0.07 0.06" pos="0 0.12 0.08" material="seeker"/>
            <geom name="s1_leg_r" type="capsule" size="0.07 0.06" pos="0 -0.12 0.08" material="seeker"/>
        </body>

        <!-- ============== HIDER 0 ============== -->
        <body name="hider_0" pos="3 3 0">
            <joint name="h0_x" type="slide" axis="1 0 0" damping="20"/>
            <joint name="h0_y" type="slide" axis="0 1 0" damping="20"/>

            <geom name="h0_base" type="sphere" size="0.28" pos="0 0 0.28" material="hider"/>
            <geom name="h0_torso" type="capsule" size="0.22 0.12" pos="0 0 0.52" material="hider"/>
            <geom name="h0_head" type="sphere" size="0.18" pos="0 0 0.78" material="hider"/>

            <geom name="h0_eye_l_w" type="sphere" size="0.055" pos="0.12 0.08 0.80" material="eye_white"/>
            <geom name="h0_eye_l_p" type="sphere" size="0.03" pos="0.155 0.08 0.81" material="eye_pupil"/>
            <geom name="h0_eye_r_w" type="sphere" size="0.055" pos="0.12 -0.08 0.80" material="eye_white"/>
            <geom name="h0_eye_r_p" type="sphere" size="0.03" pos="0.155 -0.08 0.81" material="eye_pupil"/>

            <geom name="h0_arm_l" type="capsule" size="0.06 0.08" pos="0.05 0.28 0.52" euler="0 90 20" material="hider"/>
            <geom name="h0_arm_r" type="capsule" size="0.06 0.08" pos="0.05 -0.28 0.52" euler="0 90 -20" material="hider"/>

            <geom name="h0_leg_l" type="capsule" size="0.07 0.06" pos="0 0.12 0.08" material="hider"/>
            <geom name="h0_leg_r" type="capsule" size="0.07 0.06" pos="0 -0.12 0.08" material="hider"/>
        </body>

        <!-- ============== HIDER 1 ============== -->
        <body name="hider_1" pos="4 1 0">
            <joint name="h1_x" type="slide" axis="1 0 0" damping="20"/>
            <joint name="h1_y" type="slide" axis="0 1 0" damping="20"/>

            <geom name="h1_base" type="sphere" size="0.28" pos="0 0 0.28" material="hider"/>
            <geom name="h1_torso" type="capsule" size="0.22 0.12" pos="0 0 0.52" material="hider"/>
            <geom name="h1_head" type="sphere" size="0.18" pos="0 0 0.78" material="hider"/>

            <geom name="h1_eye_l_w" type="sphere" size="0.055" pos="0.12 0.08 0.80" material="eye_white"/>
            <geom name="h1_eye_l_p" type="sphere" size="0.03" pos="0.155 0.08 0.81" material="eye_pupil"/>
            <geom name="h1_eye_r_w" type="sphere" size="0.055" pos="0.12 -0.08 0.80" material="eye_white"/>
            <geom name="h1_eye_r_p" type="sphere" size="0.03" pos="0.155 -0.08 0.81" material="eye_pupil"/>

            <geom name="h1_arm_l" type="capsule" size="0.06 0.08" pos="0.05 0.28 0.52" euler="0 90 20" material="hider"/>
            <geom name="h1_arm_r" type="capsule" size="0.06 0.08" pos="0.05 -0.28 0.52" euler="0 90 -20" material="hider"/>

            <geom name="h1_leg_l" type="capsule" size="0.07 0.06" pos="0 0.12 0.08" material="hider"/>
            <geom name="h1_leg_r" type="capsule" size="0.07 0.06" pos="0 -0.12 0.08" material="hider"/>
        </body>

        <!-- ============== BOXES ============== -->
        <body name="box_0" pos="0 2 0.45">
            <freejoint/>
            <geom type="box" size="0.45 0.45 0.45" material="box" mass="8"/>
        </body>
        <body name="box_1" pos="1 -2 0.45">
            <freejoint/>
            <geom type="box" size="0.45 0.45 0.45" material="box" mass="8"/>
        </body>
        <body name="box_2" pos="-2 1 0.45">
            <freejoint/>
            <geom type="box" size="0.45 0.45 0.45" material="box" mass="8"/>
        </body>
    </worldbody>

    <actuator>
        <!-- Seeker 0 -->
        <motor joint="s0_x" gear="200" ctrlrange="-1 1"/>
        <motor joint="s0_y" gear="200" ctrlrange="-1 1"/>
        <!-- Seeker 1 -->
        <motor joint="s1_x" gear="200" ctrlrange="-1 1"/>
        <motor joint="s1_y" gear="200" ctrlrange="-1 1"/>
        <!-- Hider 0 -->
        <motor joint="h0_x" gear="200" ctrlrange="-1 1"/>
        <motor joint="h0_y" gear="200" ctrlrange="-1 1"/>
        <!-- Hider 1 -->
        <motor joint="h1_x" gear="200" ctrlrange="-1 1"/>
        <motor joint="h1_y" gear="200" ctrlrange="-1 1"/>
    </actuator>
</mujoco>
"""

print("=" * 50)
print("AETHER - OpenAI-Style Agents")
print("=" * 50)
print("\nControls:")
print("  Mouse drag  - Rotate camera")
print("  Right drag  - Pan")
print("  Scroll      - Zoom")
print("  Space       - Pause")
print("  ESC         - Quit")
print("\nLoading...")

model = mujoco.MjModel.from_xml_string(XML)
data = mujoco.MjData(model)

print("Launching viewer...\n")

with mujoco.viewer.launch_passive(model, data) as viewer:
    step = 0
    while viewer.is_running():
        t = step * 0.01

        # Seekers chase in patterns
        data.ctrl[0] = 0.7 * np.sin(t * 0.8)
        data.ctrl[1] = 0.7 * np.cos(t * 0.6)
        data.ctrl[2] = 0.6 * np.cos(t * 0.9)
        data.ctrl[3] = 0.6 * np.sin(t * 0.7)

        # Hiders evade
        data.ctrl[4] = 0.8 * np.sin(t * 1.1 + 1)
        data.ctrl[5] = 0.8 * np.cos(t * 0.9 + 1)
        data.ctrl[6] = 0.7 * np.sin(t * 1.0 + 2)
        data.ctrl[7] = 0.7 * np.cos(t * 0.8 + 2)

        mujoco.mj_step(model, data)
        viewer.sync()
        step += 1
        time.sleep(0.002)

print("Done.")
