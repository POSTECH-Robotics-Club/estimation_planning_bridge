import math
import pathlib
import random

def generate_xml():
    num_obstacles = 15
    arena_size = 6.0  # -6m ~ +6m (12x12m)

    bodies = []
    actuators = []

    for i in range(num_obstacles):
        # 로봇이 스폰되는 중앙 반경 1.5m는 피해서 장애물 배치
        while True:
            x = random.uniform(-arena_size + 1, arena_size - 1)
            y = random.uniform(-arena_size + 1, arena_size - 1)
            if math.hypot(x, y) > 1.5:
                break
        
        # 원통형 장애물 (반지름 0.15m, 높이 0.6m)
        bodies.append(f'''
        <body name="obs_{i}" pos="{x:.2f} {y:.2f} 0.3">
            <joint name="obs_{i}_x" type="slide" axis="1 0 0" damping="0.5"/>
            <joint name="obs_{i}_y" type="slide" axis="0 1 0" damping="0.5"/>
            <geom type="cylinder" size="0.15 0.3" rgba="0.2 0.6 0.8 1" mass="5.0" condim="3"/>
        </body>''')
        
        # X, Y 이동을 제어할 속도 액추에이터
        actuators.append(f'''
        <velocity name="obs_{i}_vx" joint="obs_{i}_x" kv="50"/>
        <velocity name="obs_{i}_vy" joint="obs_{i}_y" kv="50"/>''')

    xml_content = f"""<mujoco model="dynamic_obstacles_world">
    <option timestep="0.000025" gravity="0 0 -9.81"/>
    <compiler angle="radian"/>

    <asset>
        <texture type="skybox" builtin="gradient" rgb1="0.8 0.8 0.8" rgb2="0.1 0.1 0.1" width="512" height="3072"/>
        <texture type="2d" name="groundplane" builtin="checker" mark="edge" rgb1="0.15 0.2 0.25" rgb2="0.05 0.1 0.15" markrgb="0.8 0.8 0.8" width="600" height="600"/>
        <material name="groundplane" texture="groundplane" texuniform="true" texrepeat="10 10" reflectance="0.1"/>
        <texture type="2d" name="wheel_texture" builtin="checker" mark="edge" rgb1="0.0 0.0 0.0" rgb2="0.2 0.2 0.2" markrgb="0.3 0.3 0.3" width="300" height="300"/>
        <material name="wheel_material" texture="wheel_texture" texuniform="true" texrepeat="5 5"/>
        <texture type="2d" name="wall_texture" builtin="checker" mark="cross" rgb1="0.8 0.3 0.1" rgb2="0.2 0.2 0.2" markrgb="0.9 0.9 0.9" width="400" height="400"/>
        <material name="wall_mat" texture="wall_texture" texuniform="true" texrepeat="2 2" reflectance="0.05"/>
    </asset>

    <include file="robot_cad.xml"/>
    
    <statistic center="0 0 0.5" extent="8.0"/>
    <visual>
        <headlight diffuse="0.7 0.7 0.7" ambient="0.3 0.3 0.3" specular="0.1 0.1 0.1"/>
        <rgba haze="0.15 0.25 0.35 1"/>
        <global azimuth="140" elevation="-30"/>
    </visual>

    <worldbody>
        <light pos="0 0 4.0" dir="0 0 -1" directional="true"/>
        <geom name="floor" size="7 7 0.05" pos="0 0 -0.05" type="plane" material="groundplane"/>

        <!-- 12m x 12m 외곽 벽 -->
        <geom name="wall_n" type="box" size="6.05 0.05 0.5" pos="0 6 0.5" material="wall_mat"/>
        <geom name="wall_s" type="box" size="6.05 0.05 0.5" pos="0 -6 0.5" material="wall_mat"/>
        <geom name="wall_e" type="box" size="0.05 6.05 0.5" pos="6 0 0.5" material="wall_mat"/>
        <geom name="wall_w" type="box" size="0.05 6.05 0.5" pos="-6 0 0.5" material="wall_mat"/>

        {''.join(bodies)}
    </worldbody>
    
    <actuator>
        {''.join(actuators)}
    </actuator>

    <contact>
        <exclude body1="robot_body" body2="l_wheel"/>
        <exclude body1="robot_body" body2="r_wheel"/>
    </contact>
</mujoco>"""

    save_path = pathlib.Path(__file__).parent.joinpath("scene_dynamic_obstacles.xml")
    with open(save_path, "w", encoding="utf-8") as f:
        f.write(xml_content)
    print("동적 장애물 맵(scene_dynamic_obstacles.xml) 생성 완료!")

if __name__ == "__main__":
    generate_xml()