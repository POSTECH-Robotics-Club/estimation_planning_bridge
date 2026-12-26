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


def generate_sdf(seed=None):
    if seed is None:
        seed = random.uniform(0, 1000)

    bump_spacing = 0.25  # 턱 간격 (0.25m)
    x_positions = [
        round(-5.0 + i * bump_spacing, 2)
        for i in range(41)
        if abs(-5.0 + i * bump_spacing) >= 0.8
    ]

    # Half-extent (0.08m) -> Full size (0.16m)
    box_s = 0.08
    box_full_x = box_s * 2
    box_full_y = 6.0 * 2
    box_full_z = box_s * 2
    top_offset = math.sqrt(2) * box_s

    bump_links = []
    for idx, x in enumerate(x_positions):
        n_val = fbm_noise(x, seed)
        target_height = 0.02 + n_val * 0.06
        z_pos = target_height - top_offset

        bump_str = f"""      <!-- Bump {idx} -->
      <link name="bump_{idx}">
        <pose>{x:.2f} 0 {z_pos:.4f} 0 0.7854 0</pose>
        <collision name="collision">
          <geometry>
            <box>
              <size>{box_full_x:.4f} {box_full_y:.4f} {box_full_z:.4f}</size>
            </box>
          </geometry>
        </collision>
        <visual name="visual">
          <geometry>
            <box>
              <size>{box_full_x:.4f} {box_full_y:.4f} {box_full_z:.4f}</size>
            </box>
          </geometry>
          <material>
            <ambient>0.8 0.3 0.1 1</ambient>
            <diffuse>0.8 0.3 0.1 1</diffuse>
          </material>
        </visual>
      </link>"""
        bump_links.append(bump_str)

    sdf_content = f"""<?xml version="1.0" ?>
<sdf version="1.6">
  <world name="perlin_triangle_washboard_world">
    <physics type="ode">
      <max_step_size>0.000025</max_step_size>
      <real_time_update_rate>40000</real_time_update_rate>
      <gravity>0 0 -9.81</gravity>
    </physics>

    <include>
      <uri>model://sun</uri>
    </include>

    <model name="ground_plane">
      <static>true</static>
      <link name="link">
        <pose>0 0 -0.05 0 0 0</pose>
        <collision name="collision">
          <geometry>
            <box>
              <size>14.0 14.0 0.1</size>
            </box>
          </geometry>
        </collision>
        <visual name="visual">
          <geometry>
            <box>
              <size>14.0 14.0 0.1</size>
            </box>
          </geometry>
          <material>
            <ambient>0.15 0.2 0.25 1</ambient>
            <diffuse>0.15 0.2 0.25 1</diffuse>
          </material>
        </visual>
      </link>
    </model>

    <model name="outer_walls">
      <static>true</static>
      <link name="walls">
        <visual name="wall_n_vis">
          <pose>0 6 0.4 0 0 0</pose>
          <geometry><box><size>12.1 0.1 0.8</size></box></geometry>
          <material><ambient>0.8 0.3 0.1 1</ambient><diffuse>0.8 0.3 0.1 1</diffuse></material>
        </visual>
        <collision name="wall_n_col">
          <pose>0 6 0.4 0 0 0</pose>
          <geometry><box><size>12.1 0.1 0.8</size></box></geometry>
        </collision>
        <visual name="wall_s_vis">
          <pose>0 -6 0.4 0 0 0</pose>
          <geometry><box><size>12.1 0.1 0.8</size></box></geometry>
          <material><ambient>0.8 0.3 0.1 1</ambient><diffuse>0.8 0.3 0.1 1</diffuse></material>
        </visual>
        <collision name="wall_s_col">
          <pose>0 -6 0.4 0 0 0</pose>
          <geometry><box><size>12.1 0.1 0.8</size></box></geometry>
        </collision>
        <visual name="wall_e_vis">
          <pose>6 0 0.4 0 0 0</pose>
          <geometry><box><size>0.1 12.1 0.8</size></box></geometry>
          <material><ambient>0.8 0.3 0.1 1</ambient><diffuse>0.8 0.3 0.1 1</diffuse></material>
        </visual>
        <collision name="wall_e_col">
          <pose>6 0 0.4 0 0 0</pose>
          <geometry><box><size>0.1 12.1 0.8</size></box></geometry>
        </collision>
        <visual name="wall_w_vis">
          <pose>-6 0 0.4 0 0 0</pose>
          <geometry><box><size>0.1 12.1 0.8</size></box></geometry>
          <material><ambient>0.8 0.3 0.1 1</ambient><diffuse>0.8 0.3 0.1 1</diffuse></material>
        </visual>
        <collision name="wall_w_col">
          <pose>-6 0 0.4 0 0 0</pose>
          <geometry><box><size>0.1 12.1 0.8</size></box></geometry>
        </collision>
      </link>
    </model>

    <model name="washboard_terrain">
      <static>true</static>
{chr(10).join(bump_links)}
    </model>

  </world>
</sdf>"""

    # 💡 scripts/ 폴더에서 실행하더라도 루트 아래 worlds/ 폴더를 정확히 지목하도록 설정
    project_root = pathlib.Path(__file__).resolve().parent.parent
    save_path = project_root / "worlds" / "scene_perlin_washboard.sdf"

    save_path.parent.mkdir(parents=True, exist_ok=True)

    with open(save_path, "w", encoding="utf-8") as f:
        f.write(sdf_content)
    print(f"SDF 펄린 지형 생성 완료! (경로: {save_path})")


if __name__ == "__main__":
    generate_sdf()