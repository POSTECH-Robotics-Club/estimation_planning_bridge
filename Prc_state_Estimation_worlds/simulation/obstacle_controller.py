import numpy as np
import random
import math
import mujoco

class DynamicObstacleManager:
    def __init__(self, model, data, num_obstacles=15):
        self.model = model
        self.data = data
        self.num_obstacles = num_obstacles
        
        # [타이머(남은 시간), 이동 속도, 이동 방향(Angle)]
        self.states = np.zeros((num_obstacles, 3))
        
        self.actuator_ids = []
        for i in range(num_obstacles):
            vx_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"obs_{i}_vx")
            vy_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"obs_{i}_vy")
            self.actuator_ids.append((vx_id, vy_id))
            
        self.reset_all()

    def reset_all(self):
        for i in range(self.num_obstacles):
            self._scramble_obstacle(i)

    def _scramble_obstacle(self, i):
        """방향 전환 주기 및 속도, 각도를 무작위로 재설정합니다."""
        self.states[i, 0] = random.uniform(2.0, 5.0)       # 2~5초마다 방향 변경
        self.states[i, 1] = random.uniform(0.3, 0.7)       # 0.3~0.7 m/s 의 보행 속도
        self.states[i, 2] = random.uniform(0, 2 * math.pi) # 0~360도 무작위 방향

    def update(self, dt):
        for i in range(self.num_obstacles):
            self.states[i, 0] -= dt
            
            # 현재 장애물 위치 조회
            body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, f"obs_{i}")
            pos_x = self.data.xpos[body_id][0]
            pos_y = self.data.xpos[body_id][1]
            
            needs_new_heading = False
            
            # 1. 자연스러운 주기가 다 되었을 때
            if self.states[i, 0] <= 0:
                needs_new_heading = True
            # 2. 벽 근처(5.3m)에 도달해 갇힐 위험이 있을 때
            elif abs(pos_x) > 5.3 or abs(pos_y) > 5.3:
                needs_new_heading = True
                
            if needs_new_heading:
                self._scramble_obstacle(i)
                
                # 벽면 바운스 로직: 맵 가장자리면 무조건 중앙을 향하도록 방향 강제 보정
                if abs(pos_x) > 5.3 or abs(pos_y) > 5.3:
                    angle_to_center = math.atan2(-pos_y, -pos_x)
                    # 완전히 중앙만 보지 않도록 약간의 노이즈 추가
                    self.states[i, 2] = angle_to_center + random.uniform(-0.8, 0.8)

            # 계산된 목표 속도를 액추에이터에 인가
            vx = self.states[i, 1] * math.cos(self.states[i, 2])
            vy = self.states[i, 1] * math.sin(self.states[i, 2])
            
            vx_id, vy_id = self.actuator_ids[i]
            self.data.ctrl[vx_id] = vx
            self.data.ctrl[vy_id] = vy