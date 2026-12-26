import math
import pathlib
import random

def generate_gazebo_world():
    num_obstacles = 15
    arena_size = 5.3  # 외곽 벽(-6~+6m) 내 이동 반경
    
    models_xml = ""
    for i in range(num_obstacles):
        # 로봇 스폰 지역(중앙 1.5m 반경) 제외하고 시작 위치 선택
        while True:
            start_x = random.uniform(-arena_size, arena_size)
            start_y = random.uniform(-arena_size, arena_size)
            if math.hypot(start_x, start_y) > 1.5:
                break
        
        waypoints_xml = f"        <waypoint>{start_x:.2f} {start_y:.2f} 0.3</waypoint>\n"
        current_x, current_y = start_x, start_y
        
        # 각 장애물마다 무작위 경유지 10개 생성
        for _ in range(10):
            dist = random.uniform(1.5, 3.0)
            angle = random.uniform(0, 2 * math.pi)
            
            next_x = current_x + dist * math.cos(angle)
            next_y = current_y + dist * math.sin(angle)
            
            next_x = max(-arena_size, min(arena_size, next_x))
            next_y = max(-arena_size, min(arena_size, next_y))
            
            waypoints_xml += f"        <waypoint>{next_x:.2f} {next_y:.2f} 0.3</waypoint>\n"
            current_x, current_y = next_x, next_y
            
        # 루프 재생 시 순간이동을 방지하기 위해 시작점으로 복귀
        waypoints_xml += f"        <waypoint>{start_x:.2f} {start_y:.2f} 0.3</waypoint>\n"

        # 장애물별 구분용 RGBA 색상 무작위 생성 (ice_world 스타일)
        r = random.uniform(0.2, 0.9)
        g = random.uniform(0.2, 0.9)
        b = random.uniform(0.2, 0.9)

        models_xml += f'''
    <!-- 동적 장애물 {i} -->
    <model name="obs_{i}">
      <pose>{start_x:.2f} {start_y:.2f} 0.3 0 0 0</pose>
      <link name="link">
        <collision name="collision">
          <geometry>
            <cylinder>
              <radius>0.15</radius>
              <length>0.6</length>
            </cylinder>
          </geometry>
        </collision>
        <visual name="visual">
          <geometry>
            <cylinder>
              <radius>0.15</radius>
              <length>0.6</length>
            </cylinder>
          </geometry>
          <material>
            <ambient>{r:.2f} {g:.2f} {b:.2f} 1.0</ambient>
            <diffuse>{r:.2f} {g:.2f} {b:.2f} 1.0</diffuse>
          </material>
        </visual>
      </link>
      <!-- Ignition Gazebo 전용 동적 이동 플러그인 -->
      <plugin
        filename="ignition-gazebo-trajectory-follower-system"
        name="ignition::gazebo::systems::TrajectoryFollower">
        <link_name>link</link_name>
{waypoints_xml}        <velocity>{random.uniform(0.3, 0.6):.2f}</velocity>
        <loop>true</loop>
      </plugin>
    </model>
'''

    # ice_world 구조와 정확히 일치시킨 SDF 월드 생성
    world_content = f'''<?xml version="1.0" ?>
<sdf version="1.6">
  <world name="dynamic_obstacles_world">
    <!-- 물리 엔진 설정 (ice_world 동일) -->
    <physics name="default_physics" default="true" type="ode">
      <max_step_size>0.001</max_step_size>
      <real_time_factor>1.0</real_time_factor>
      <real_time_update_rate>1000</real_time_update_rate>
    </physics>

    <!-- 조명 설정 (ice_world 동일) -->
    <light name="sun" type="directional">
      <cast_shadows>true</cast_shadows>
      <pose>0 0 10 0 0 0</pose>
      <diffuse>0.8 0.8 0.8 1</diffuse>
      <specular>0.2 0.2 0.2 1</specular>
      <attenuation>
        <range>1000</range>
        <constant>0.9</constant>
        <linear>0.01</linear>
        <quadratic>0.001</quadratic>
      </attenuation>
      <direction>-0.5 0.1 -0.9</direction>
    </light>

    <!-- 바닥 평면 (ice_world material 스타일) -->
    <model name="ground_plane">
      <static>true</static>
      <pose>0 0 0 0 0 0</pose>
      <link name="link">
        <collision name="collision">
          <geometry>
            <plane>
              <normal>0 0 1</normal>
              <size>100 100</size>
            </plane>
          </geometry>
          <surface>
            <friction>
              <ode>
                <mu>100</mu>
                <mu2>50</mu2>
              </ode>
            </friction>
          </surface>
        </collision>
        <visual name="visual">
          <geometry>
            <plane>
              <normal>0 0 1</normal>
              <size>100 100</size>
            </plane>
          </geometry>
          <material>
            <ambient>0.7 0.7 0.7 1.0</ambient>
            <diffuse>0.7 0.7 0.7 1.0</diffuse>
          </material>
        </visual>
      </link>
    </model>
    
    <!-- 12m x 12m 외곽 벽 -->
    <model name="arena_walls">
      <static>true</static>
      <link name="wall_n">
        <pose>0 6 0.5 0 0 0</pose>
        <collision name="col"><geometry><box><size>12 0.1 1</size></box></geometry></collision>
        <visual name="vis"><geometry><box><size>12 0.1 1</size></box></geometry><material><ambient>0.6 0.4 0.2 1.0</ambient><diffuse>0.6 0.4 0.2 1.0</diffuse></material></visual>
      </link>
      <link name="wall_s">
        <pose>0 -6 0.5 0 0 0</pose>
        <collision name="col"><geometry><box><size>12 0.1 1</size></box></geometry></collision>
        <visual name="vis"><geometry><box><size>12 0.1 1</size></box></geometry><material><ambient>0.6 0.4 0.2 1.0</ambient><diffuse>0.6 0.4 0.2 1.0</diffuse></material></visual>
      </link>
      <link name="wall_e">
        <pose>6 0 0.5 0 0 0</pose>
        <collision name="col"><geometry><box><size>0.1 12 1</size></box></geometry></collision>
        <visual name="vis"><geometry><box><size>0.1 12 1</size></box></geometry><material><ambient>0.6 0.4 0.2 1.0</ambient><diffuse>0.6 0.4 0.2 1.0</diffuse></material></visual>
      </link>
      <link name="wall_w">
        <pose>-6 0 0.5 0 0 0</pose>
        <collision name="col"><geometry><box><size>0.1 12 1</size></box></geometry></collision>
        <visual name="vis"><geometry><box><size>0.1 12 1</size></box></geometry><material><ambient>0.6 0.4 0.2 1.0</ambient><diffuse>0.6 0.4 0.2 1.0</diffuse></material></visual>
      </link>
    </model>

{models_xml}
    
  </world>
</sdf>'''

    # --- worlds 폴더 저장 ---
    script_dir = pathlib.Path(__file__).parent.resolve()
    target_worlds_dir = script_dir.parent.parent.joinpath("worlds")
    target_worlds_dir.mkdir(parents=True, exist_ok=True)
    save_path = target_worlds_dir.joinpath("dynamic_obstacles.sdf")
    
    with open(save_path, "w", encoding="utf-8") as f:
        f.write(world_content)
    
    print(f"Ignition Gazebo 규격 SDF 생성 완료: {save_path}")

if __name__ == "__main__":
    generate_gazebo_world()