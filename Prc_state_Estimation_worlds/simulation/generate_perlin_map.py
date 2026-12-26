import math
import pathlib
import random


# 1D fBM (Fractal Brownian Motion) 노이즈 구현
def pseudo_noise(x):
    return (
        math.sin(x * 1.5) + math.sin(x * 3.3) * 0.5 + math.sin(x * 7.1) * 0.25
    ) / 1.75


def fbm_noise(x, seed, octaves=3):
    total = 0
    frequency = 1.0
    amplitude = 1.0
    max_value = 0
    for _ in range(octaves):
        total += pseudo_noise((x + seed) * frequency) * amplitude
        max_value += amplitude
        amplitude *= 0.5
        frequency *= 2.0
    norm = (total / max_value + 1) / 2.0
    return max(0.0, min(1.0, norm))


def generate_xml(seed=None):
    if seed is None:
        seed = random.uniform(0, 1000)

    bump_spacing = 0.25  # 턱 간격 (0.25m)
    x_positions = [
        round(-5.0 + i * bump_spacing, 2)
        for i in range(41)
        if abs(-5.0 + i * bump_spacing) >= 0.8
    ]

    geom_elements = []
    for idx, x in enumerate(x_positions):
        # 2cm ~ 8cm (0.02m ~ 0.08m) 목표 높이 H
        n_val = fbm_noise(x, seed)
        target_height = 0.02 + n_val * 0.06

        # 정사각형 단면 half-extent 설정
        box_s = 0.08  # 충분한 크기의 단면 부여 (0.08m)
        top_offset = math.sqrt(2) * box_s  # 중심에서 상단 모서리까지의 수직 거리

        # 💡 [핵심 교정] 중심 Z좌표를 음수로 내려 상단 꼭짓점만 정확히 target_height만큼 지면 위로 노출
        z_pos = target_height - top_offset

        geom_str = f'        <geom name="bump_{idx}" type="box" size="{box_s:.4f} 6.0 {box_s:.4f}" pos="{x:.2f} 0 {z_pos:.4f}" euler="0 0.7854 0" material="bump_mat"/>'
        geom_elements.append(geom_str)

    xml_content = f"""<mujoco model="perlin_triangle_washboard_world">
    <option timestep="0.000025" gravity="0 0 -9.81"/>
    <compiler angle="radian"/>

    <asset>
        <!-- 지면 텍스처 및 재질 -->
        <texture type="skybox" builtin="gradient" rgb1="0.8 0.8 0.8" rgb2="0.1 0.1 0.1" width="512" height="3072"/>
        <texture type="2d" name="groundplane" builtin="checker" mark="edge" rgb1="0.15 0.2 0.25" rgb2="0.05 0.1 0.15" markrgb="0.8 0.8 0.8" width="600" height="600"/>
        <material name="groundplane" texture="groundplane" texuniform="true" texrepeat="10 10" reflectance="0.1"/>

        <!-- robot_cad.xml에서 참조하는 바퀴 재질 -->
        <texture type="2d" name="wheel_texture" builtin="checker" mark="edge" rgb1="0.0 0.0 0.0" rgb2="0.2 0.2 0.2" markrgb="0.3 0.3 0.3" width="300" height="300"/>
        <material name="wheel_material" texture="wheel_texture" texuniform="true" texrepeat="5 5"/>

        <!-- 과속방지턱 및 벽 재질 -->
        <texture type="2d" name="bump_texture" builtin="checker" mark="cross" rgb1="0.8 0.3 0.1" rgb2="0.2 0.2 0.2" markrgb="0.9 0.9 0.9" width="400" height="400"/>
        <material name="bump_mat" texture="bump_texture" texuniform="true" texrepeat="1 10" reflectance="0.1"/>
        <material name="wall_mat" texture="bump_texture" texuniform="true" texrepeat="2 2" reflectance="0.05"/>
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
        <geom name="wall_outer_n" type="box" size="6.05 0.05 0.4" pos="0 6 0.4" material="wall_mat"/>
        <geom name="wall_outer_s" type="box" size="6.05 0.05 0.4" pos="0 -6 0.4" material="wall_mat"/>
        <geom name="wall_outer_e" type="box" size="0.05 6.05 0.4" pos="6 0 0.4" material="wall_mat"/>
        <geom name="wall_outer_w" type="box" size="0.05 6.05 0.4" pos="-6 0 0.4" material="wall_mat"/>

        <!-- ==================================================== -->
        <!-- 📐 음수 Z 매립 적용 삼각형 (^^^^) 연속 과속방지턱 -->
        <!-- ==================================================== -->
{chr(10).join(geom_elements)}
    </worldbody>

    <contact>
        <exclude body1="robot_body" body2="l_wheel"/>
        <exclude body1="robot_body" body2="r_wheel"/>
    </contact>
</mujoco>"""

    save_path = pathlib.Path(__file__).parent.joinpath(
        "scene_perlin_washboard.xml"
    )
    with open(save_path, "w", encoding="utf-8") as f:
        f.write(xml_content)
    print(f"음수 Z 매립 보정 완료! (Seed: {seed:.2f})")


if __name__ == "__main__":
    generate_xml()