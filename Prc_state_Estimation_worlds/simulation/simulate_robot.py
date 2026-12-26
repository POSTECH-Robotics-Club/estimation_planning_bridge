from collections import deque
import time
import mujoco
import numpy as np
import pathlib
from PySide6.QtWidgets import (
    QApplication, QWidget, QMainWindow, QPushButton, QSizePolicy,
    QVBoxLayout, QGroupBox, QHBoxLayout, QSlider, QLabel
)
from PySide6.QtCore import QTimer, Qt, Signal, Slot, QThread
from PySide6.QtOpenGL import QOpenGLWindow
from PySide6.QtGui import (
    QGuiApplication, QSurfaceFormat
)

from robot_lqr import RobotLqr
from generate_perlin_map import generate_xml
from generate_dynamic_world import generate_xml as generate_dynamic_xml
from obstacle_controller import DynamicObstacleManager

format = QSurfaceFormat()
format.setDepthBufferSize(24)
format.setStencilBufferSize(8)
format.setSamples(4)
format.setSwapInterval(1)
format.setSwapBehavior(QSurfaceFormat.SwapBehavior.DoubleBuffer)
format.setVersion(2,0)
format.setRenderableType(QSurfaceFormat.RenderableType.OpenGL)
format.setProfile(QSurfaceFormat.CompatibilityProfile)
QSurfaceFormat.setDefaultFormat(format)


class Viewport(QOpenGLWindow):
    updateRuntime = Signal(float)

    def __init__(self, model, data, cam, opt, scn) -> None:
        super().__init__()

        self.model = model
        self.data = data
        self.cam = cam
        self.opt = opt
        self.scn = scn

        self.width = 0
        self.height = 0
        self.scale = 1.0
        self.__last_pos = None

        self.runtime = deque(maxlen=1000)
        self.timer = QTimer()
        self.timer.setInterval(1/60*1000)
        self.timer.timeout.connect(self.update)
        self.timer.start()

    def mousePressEvent(self, event):
        self.__last_pos = event.position()

    def mouseMoveEvent(self, event):
        if event.buttons() & Qt.MouseButton.RightButton:
            action = mujoco.mjtMouse.mjMOUSE_MOVE_V
        elif event.buttons() & Qt.MouseButton.LeftButton:
            action = mujoco.mjtMouse.mjMOUSE_ROTATE_V
        elif event.buttons() & Qt.MouseButton.MiddleButton:
            action = mujoco.mjtMouse.mjMOUSE_ZOOM
        else:
            return
        pos = event.position()
        dx = pos.x() - self.__last_pos.x()
        dy = pos.y() - self.__last_pos.y()
        mujoco.mjv_moveCamera(self.model, action, dx / self.height, dy / self.height, self.scn, self.cam)
        self.__last_pos = pos

    def wheelEvent(self, event):
        mujoco.mjv_moveCamera(self.model, mujoco.mjtMouse.mjMOUSE_ZOOM, 0, -0.0005 * event.angleDelta().y(), self.scn, self.cam)

    def initializeGL(self):
        self.con = mujoco.MjrContext(self.model, mujoco.mjtFontScale.mjFONTSCALE_100)

    def resizeGL(self, w, h):
        self.width = w
        self.height = h

    def setScreenScale(self, scaleFactor: float) -> None:
        """ Sets a scale factor that is used to scale the OpenGL window to accommodate
        the high DPI scaling Qt does.
        """
        self.scale = scaleFactor

    def paintGL(self) -> None:
        t = time.time()
        mujoco.mjv_updateScene(self.model, self.data, self.opt, None, self.cam, mujoco.mjtCatBit.mjCAT_ALL, self.scn)
        viewport = mujoco.MjrRect(0, 0, int(self.width * self.scale), int(self.height * self.scale))
        mujoco.mjr_render(viewport, self.scn, self.con)

        self.runtime.append(time.time()-t)
        self.updateRuntime.emit(np.average(self.runtime))


class UpdateSimThread(QThread):

    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData, parent=None) -> None:
        super().__init__(parent)
        self.model = model
        self.data = data
        self.running = True

        self.robot = RobotLqr(model, data)

        # 현재 로드된 맵에 동적 장애물(obs_0)이 존재하는지 확인 후 매니저 활성화
        self.obs_manager = None
        try:
            obs_test_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "obs_0")
            if obs_test_id != -1:
                self.obs_manager = DynamicObstacleManager(model, data, num_obstacles=15)
                print("동적 장애물 모드가 활성화되었습니다.")
            else:
                print("일반 맵 모드로 동작합니다 (장애물 없음).")
        except Exception as e:
            print(f"장애물 매니저 초기화 건너뜀: {e}")

        # robot control parameters
        self.speed = 0.0
        self.yaw = 0.0

        # ---  동적 바람 생성용 상태 변수 초기화 ---
        self.wind_angle = 0.0         # 바람이 불어오는 현재 방향 (라디안)
        self.wind_speed = 0.0         # 바람의 현재 풍속 (m/s)
        self.max_wind_speed = 1.5     # 로봇 전복 방지를 위한 최대 풍속 리밋
        # ----------------------------------------

        # reset the simulation timer
        self.reset()

    @property
    def real_time(self):
        return time.monotonic_ns() - self.real_time_start

    def update_dynamic_wind(self) -> None:
        """
        물리 연산 루프 직전에 호출되며, 시간에 따라 바람의 속도와 각도를 부드럽게 변동시킵니다.
        """
        # 1. 방향 각도의 미세 무작위 워크 (급격하지 않고 완만하게 회전하도록 노이즈 스케일링)
        self.wind_angle += np.random.normal(0, 0.015)
        
        # 2. 오른슈타인-우울렌베크(Ornstein-Uhlenbeck) 스타일의 변동 설계
        # 속도가 너무 날뛰지 않도록 중심값(약 0.7 m/s) 주위에서 머물게 하는 복원력 적용
        speed_noise = np.random.normal(0, 0.04)
        self.wind_speed = 0.985 * self.wind_speed + 0.015 * (0.7 + speed_noise)
        
        # 안전 한계선 클리핑 (로봇 유턴이나 주행 도중 쓰러지는 것을 방지)
        self.wind_speed = np.clip(self.wind_speed, 0.0, self.max_wind_speed)
        
        # 3. 3차원 풍속 성분(X, Y)으로 투영 (Z축 수직풍은 배제)
        wind_x = self.wind_speed * np.cos(self.wind_angle)
        wind_y = self.wind_speed * np.sin(self.wind_angle)
        wind_z = 0.0
        
        # 4. 물리 엔진 내부 모델 설정에 직접 대입
        self.model.opt.wind[0] = wind_x
        self.model.opt.wind[1] = wind_y
        self.model.opt.wind[2] = wind_z

    def run(self) -> None:
        while self.running:
            # don't step the simulation past real time
            # without this the sim usually finishes before it's
            # even visible
            if self.data.time < self.real_time / 1_000_000_000:
                # In the real robot we update the control loop at a 200hz, so do that
                # here too. It's the filters applied to pitch_dot and linear speed error
                # that are not time step independent
                if (time.monotonic_ns() - self.last_robot_update) / 1_000_000_000 >= (1/200):
                    self.last_robot_update = time.monotonic_ns()
                    # update robot with user inputs
                    self.robot.set_velocity_linear_set_point(self.speed)
                    self.robot.set_yaw(self.yaw)
                    # update motor speed with LQR controller
                    self.robot.update_motor_speed()

                    # 장애물 맵일 경우에만 장애물 움직임 업데이트 수행
                    if self.obs_manager:
                        self.obs_manager.update(1/200.0)

                #  [물리 엔진 Step 연산 직전] 바람 환경 실시간 동적 업데이트 실행
                self.update_dynamic_wind()

                # step the simulation
                mujoco.mj_step(self.model, self.data)
            else:
                time.sleep(0.00001)

    def stop(self):
        self.running = False
        self.wait()

    def reset(self):
        self.real_time_start = time.monotonic_ns()
        self.last_robot_update = time.monotonic_ns()
        # 시뮬레이션 리셋 시 가해지던 바람 벡터도 0으로 부드럽게 대기화
        self.wind_speed = 0.0
        self.wind_angle = 0.0
        self.robot.reset()
        if self.obs_manager:
            self.obs_manager.reset_all()

    def set_speed(self, speed: float) -> None:
        self.speed = speed

    def set_yaw(self, yaw: float) -> None:
        self.yaw = yaw


class Window(QMainWindow):

    def __init__(self) -> None:
        super().__init__()
        
        # 각 맵 생성기 호출 
        generate_xml()
        generate_dynamic_xml()

        # 예: 'scene_perlin_washboard.xml' 또는 'scene_dynamic_obstacles.xml'
        map_filename = 'scene_dynamic_obstacles.xml' 

        # --- 추가할 부분: URDF를 MuJoCo XML로 자동 변환 ---
        urdf_path = str(pathlib.Path(__file__).parent.joinpath('balance_cad.urdf'))
        temp_robot_model = mujoco.MjModel.from_xml_path(urdf_path)
        
        xml_path = str(pathlib.Path(__file__).parent.joinpath('robot_cad.xml'))
        mujoco.mj_saveLastXML(xml_path, temp_robot_model)
        # ---------------------------------------------------

        map_filename = 'scene_dynamic_obstacles.xml' 
        self.model = mujoco.MjModel.from_xml_path(
            str(pathlib.Path(__file__).parent.joinpath(map_filename))
        )
        self.data = mujoco.MjData(self.model)

        self.cam = self.create_free_camera()
        self.opt = mujoco.MjvOption()
        self.scn = mujoco.MjvScene(self.model, maxgeom=10000)
        self.scn.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = True
        self.scn.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = True
        self.viewport = Viewport(self.model, self.data, self.cam, self.opt, self.scn)
        self.viewport.setScreenScale(QGuiApplication.instance().primaryScreen().devicePixelRatio())
        self.viewport.updateRuntime.connect(self.show_runtime)

        layout = QVBoxLayout()
        layout_top = QHBoxLayout()
        layout_top.setSpacing(8)
        reset_button = QPushButton("Reset")
        reset_button.setMinimumWidth(90)
        reset_button.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Expanding)
        reset_button.clicked.connect(self.reset_simulation)
        layout_top.addWidget(reset_button)
        layout_robot_controls = QVBoxLayout()
        layout_robot_controls.setContentsMargins(0,0,0,0)
        layout_robot_controls.addWidget(self.create_top())
        layout_top.addLayout(layout_robot_controls)
        layout_top.setContentsMargins(8,0,8,0)
        layout.addLayout(layout_top)
        layout.addWidget(QWidget.createWindowContainer(self.viewport))
        layout.setContentsMargins(0,4,0,0)
        layout.setStretch(1,1)
        w = QWidget()
        w.setLayout(layout)
        self.setCentralWidget(w)
        self.resize(800, 600)

        self.th = UpdateSimThread(self.model, self.data, self)
        self.th.start()

    @Slot(float)
    def show_runtime(self, fps: float):
        # 실시간 인가 중인 바람 속도 정보를 디스플레이
        self.statusBar().showMessage(
            f"Avg Runtime: {fps:.0e}s | "
            f"Sim Time: {self.data.time:.1f}s | "
            f"Wind: {self.th.wind_speed:.2f} m/s ({np.degrees(self.th.wind_angle):.1f}°)"
        )

    def create_top(self):
        layout = QVBoxLayout()
        label_width = 60

        speed_layout = QHBoxLayout()
        self.speed_slider = QSlider(Qt.Horizontal)
        # QSliders only support ints, so scale the values we want by 1000
        # and then remove this scale factor in the valueChanged handler
        self.speed_slider.setMinimum(-4 * 1000)
        self.speed_slider.setMaximum(4 * 1000)
        self.speed_slider.setValue(0)
        self.speed_slider.valueChanged.connect(self._speed_changed)
        speed_label = QLabel("Speed")
        speed_label.setFixedWidth(label_width)
        speed_layout.addWidget(speed_label)
        speed_layout.addWidget(self.speed_slider)

        yaw_layout = QHBoxLayout()
        self.yaw_slider = QSlider(Qt.Horizontal)
        self.yaw_slider.setMinimum(-10 * 1000)
        self.yaw_slider.setMaximum(10 * 1000)
        self.yaw_slider.setValue(0)
        self.yaw_slider.valueChanged.connect(self._yaw_changed)
        yaw_label = QLabel("Yaw")
        yaw_label.setFixedWidth(label_width)
        yaw_layout.addWidget(yaw_label)
        yaw_layout.addWidget(self.yaw_slider)

        layout.addLayout(speed_layout)
        layout.addLayout(yaw_layout)

        w = QGroupBox("Robot Control")
        w.setLayout(layout)
        return w

    def _speed_changed(self, value: int) -> None:
        speed = value / 1000
        self.th.set_speed(speed)

    def _yaw_changed(self, value: int) -> None:
        yaw = value / 1000
        self.th.set_yaw(yaw)

    def create_free_camera(self):
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.fixedcamid = -1
        cam.lookat = np.array([ 0.0 , 0.0 , 0.0 ])
        cam.distance = self.model.stat.extent * 2
        cam.elevation = -25
        cam.azimuth = 45
        return cam

    def reset_simulation(self):
        self.speed_slider.setValue(0)
        self.yaw_slider.setValue(0)
        # Reset state and time.
        mujoco.mj_resetData(self.model, self.data)
        mujoco.mj_forward(self.model, self.data)
        self.th.reset()


if __name__ == "__main__":
    app = QApplication()
    w = Window()
    w.show()
    app.exec()
    w.th.stop()