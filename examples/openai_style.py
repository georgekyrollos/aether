#!/usr/bin/env python3
"""OpenAI Hide-and-Seek style visuals."""

import mujoco
import numpy as np
from PIL import Image

XML = """
<mujoco model="openai_style">
    <option timestep="0.002" gravity="0 0 -9.81" integrator="implicit"/>

    <visual>
        <global offwidth="1920" offheight="1080"/>
        <quality shadowsize="8192" offsamples="8"/>
        <map znear="0.05" zfar="50" force="0.1" fogstart="8" fogend="25"/>
        <rgba fog="0.85 0.9 0.95 1" haze="0.7 0.8 0.9 1"/>
        <headlight ambient="0.3 0.3 0.3" diffuse="0.4 0.4 0.4" specular="0.1 0.1 0.1"/>
    </visual>

    <asset>
        <!-- Ground - clean light surface -->
        <material name="ground" rgba="0.92 0.91 0.88 1" specular="0.2" shininess="0.3" reflectance="0.05"/>

        <!-- Walls - muted blue-gray -->
        <material name="wall" rgba="0.6 0.65 0.72 1" specular="0.05" shininess="0.1"/>

        <!-- Seeker agents - warm coral/red -->
        <material name="seeker" rgba="0.95 0.35 0.3 1" specular="0.4" shininess="0.3"/>

        <!-- Hider agents - cool teal -->
        <material name="hider" rgba="0.15 0.8 0.7 1" specular="0.4" shininess="0.3"/>

        <!-- Boxes - golden yellow -->
        <material name="box" rgba="0.95 0.75 0.2 1" specular="0.3" shininess="0.2"/>

        <!-- Ramps - subtle purple -->
        <material name="ramp" rgba="0.55 0.5 0.7 1" specular="0.15" shininess="0.15"/>
    </asset>

    <worldbody>
        <!-- Soft directional sunlight -->
        <light name="sun" pos="5 5 15" dir="-0.3 -0.3 -0.9" diffuse="1.0 0.95 0.85" specular="0.3 0.3 0.3" castshadow="true" directional="true"/>

        <!-- Fill light from opposite side -->
        <light name="fill" pos="-8 -5 8" dir="0.5 0.3 -0.8" diffuse="0.4 0.45 0.55" castshadow="false"/>

        <!-- Soft ambient bounce -->
        <light name="bounce" pos="0 0 0.5" diffuse="0.15 0.15 0.18" ambient="0.2 0.22 0.25" castshadow="false"/>

        <!-- Camera - OpenAI-style elevated isometric -->
        <camera name="main" pos="14 14 10" xyaxes="-0.707 0.707 0 -0.408 -0.408 0.816" fovy="45"/>
        <camera name="closeup" pos="6 6 4" xyaxes="-0.707 0.707 0 -0.408 -0.408 0.816" fovy="55"/>

        <!-- Large ground plane -->
        <body name="ground" pos="0 0 -0.1">
            <geom type="box" size="12 12 0.1" material="ground"/>
        </body>

        <!-- Arena walls -->
        <body name="wall_n" pos="0 8 1.25"><geom type="box" size="8.5 0.25 1.25" material="wall"/></body>
        <body name="wall_s" pos="0 -8 1.25"><geom type="box" size="8.5 0.25 1.25" material="wall"/></body>
        <body name="wall_e" pos="8 0 1.25"><geom type="box" size="0.25 8.5 1.25" material="wall"/></body>
        <body name="wall_w" pos="-8 0 1.25"><geom type="box" size="0.25 8.5 1.25" material="wall"/></body>

        <!-- Seekers (coral) -->
        <body name="seeker_0" pos="-4 -4 0.5">
            <freejoint name="seeker_0_j"/>
            <geom type="capsule" size="0.35 0.4" material="seeker" mass="10"/>
        </body>
        <body name="seeker_1" pos="-4 -2 0.5">
            <freejoint name="seeker_1_j"/>
            <geom type="capsule" size="0.35 0.4" material="seeker" mass="10"/>
        </body>

        <!-- Hiders (teal) -->
        <body name="hider_0" pos="4 4 0.5">
            <freejoint name="hider_0_j"/>
            <geom type="capsule" size="0.35 0.4" material="hider" mass="10"/>
        </body>
        <body name="hider_1" pos="4 2 0.5">
            <freejoint name="hider_1_j"/>
            <geom type="capsule" size="0.35 0.4" material="hider" mass="10"/>
        </body>

        <!-- Movable boxes -->
        <body name="box_0" pos="0 3 0.6">
            <freejoint name="box_0_j"/>
            <geom type="box" size="0.55 0.55 0.55" material="box" mass="5"/>
        </body>
        <body name="box_1" pos="2 0 0.6">
            <freejoint name="box_1_j"/>
            <geom type="box" size="0.55 0.55 0.55" material="box" mass="5"/>
        </body>
        <body name="box_2" pos="-2 1 0.6">
            <freejoint name="box_2_j"/>
            <geom type="box" size="0.55 0.55 0.55" material="box" mass="5"/>
        </body>
        <body name="box_3" pos="0 -2 0.6">
            <freejoint name="box_3_j"/>
            <geom type="box" size="0.55 0.55 0.55" material="box" mass="5"/>
        </body>

        <!-- Ramps for verticality -->
        <body name="ramp_0" pos="-5 3 0.4" euler="0 -15 30">
            <geom type="box" size="1.2 0.6 0.08" material="ramp"/>
        </body>
        <body name="ramp_1" pos="5 -3 0.4" euler="0 -15 -60">
            <geom type="box" size="1.2 0.6 0.08" material="ramp"/>
        </body>
    </worldbody>

    <actuator>
        <motor joint="seeker_0_j" gear="1 0 0 0 0 0" ctrllimited="true" ctrlrange="-1 1"/>
        <motor joint="seeker_0_j" gear="0 1 0 0 0 0" ctrllimited="true" ctrlrange="-1 1"/>
        <motor joint="seeker_1_j" gear="1 0 0 0 0 0" ctrllimited="true" ctrlrange="-1 1"/>
        <motor joint="seeker_1_j" gear="0 1 0 0 0 0" ctrllimited="true" ctrlrange="-1 1"/>
        <motor joint="hider_0_j" gear="1 0 0 0 0 0" ctrllimited="true" ctrlrange="-1 1"/>
        <motor joint="hider_0_j" gear="0 1 0 0 0 0" ctrllimited="true" ctrlrange="-1 1"/>
        <motor joint="hider_1_j" gear="1 0 0 0 0 0" ctrllimited="true" ctrlrange="-1 1"/>
        <motor joint="hider_1_j" gear="0 1 0 0 0 0" ctrllimited="true" ctrlrange="-1 1"/>
    </actuator>
</mujoco>
"""

def main():
    print("Creating OpenAI-style scene...")
    model = mujoco.MjModel.from_xml_string(XML)
    data = mujoco.MjData(model)

    renderer = mujoco.Renderer(model, width=1920, height=1080)
    cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "main")

    print("Simulating hide-and-seek behavior...")
    frames = []

    for step in range(500):
        t = step * 0.016

        # Seekers chase toward center/hiders
        data.ctrl[0] = 80 * (0.5 + 0.5 * np.sin(t * 0.8))
        data.ctrl[1] = 80 * (0.3 + 0.7 * np.cos(t * 0.6))
        data.ctrl[2] = 70 * (0.4 + 0.6 * np.sin(t * 0.9 + 1))
        data.ctrl[3] = 70 * (0.5 + 0.5 * np.cos(t * 0.7 + 1))

        # Hiders evade
        data.ctrl[4] = 75 * np.sin(t * 1.2)
        data.ctrl[5] = 75 * np.cos(t * 1.0)
        data.ctrl[6] = 65 * np.sin(t * 1.1 + 2)
        data.ctrl[7] = 65 * np.cos(t * 0.9 + 2)

        mujoco.mj_step(model, data)

        if step % 2 == 0:
            renderer.update_scene(data, camera=cam_id)
            frames.append(renderer.render())

    print(f"Rendered {len(frames)} frames")

    # Save best frame as screenshot
    best_frame = frames[75]
    Image.fromarray(best_frame).save("openai_style.png")
    print("Saved openai_style.png")

    # Save as smooth GIF
    imgs = [Image.fromarray(f) for f in frames]
    imgs[0].save("openai_style.gif", save_all=True, append_images=imgs[1:], duration=33, loop=0)
    print("Saved openai_style.gif")

    renderer.close()
    print("\nDone! Open with: open openai_style.png && open openai_style.gif")

if __name__ == "__main__":
    main()
