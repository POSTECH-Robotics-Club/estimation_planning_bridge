import os
import yaml
import json

class UnifiedWorldGenerator:
    def __init__(self, config_path):
        self.config_path = config_path
        self.config = self._load_config()
        
        # 기본 작업 공간 경로 설정 (image_214afd.png 구조 반영)
        self.base_path = "/home/mjlee0524/State_estimation"
        
        # MuJoCo 파일 생성 경로
        self.mujoco_dir = os.path.join(self.base_path, "src", "simulation")
        
        # Gazebo 파일 생성 경로
        self.gazebo_worlds_dir = os.path.join(self.base_path, "worlds")
        self.gazebo_scripts_dir = os.path.join(self.base_path, "scripts")
        
        # 필요한 디렉토리가 없다면 자동 생성
        self._ensure_directories()

    def _ensure_directories(self):
        """지정된 경로의 디렉토리들이 존재하는지 확인하고, 없다면 생성합니다."""
        directories = [self.mujoco_dir, self.gazebo_worlds_dir, self.gazebo_scripts_dir]
        for directory in directories:
            if not os.path.exists(directory):
                os.makedirs(directory)
                print(f"[Info] 디렉토리 생성 완료: {directory}")

    def _load_config(self):
        """YAML 스키마 파일을 읽어옵니다."""
        if not os.path.exists(self.config_path):
            raise FileNotFoundError(f"YAML 설정 파일을 찾을 수 없습니다: {self.config_path}")
            
        with open(self.config_path, 'r', encoding='utf-8') as file:
            return yaml.safe_load(file)

    def generate_mujoco_world(self):
        """MuJoCo용 XML 및 필요 Python 스크립트를 생성합니다."""
        world_name = self.config.get('world_name', 'default_mujoco_world')
        
        # TODO: 스키마 파라미터를 기반으로 실제 XML 텍스트를 구성하는 로직이 추가될 부분
        xml_content = f"<!-- MuJoCo XML for {world_name} generated from YAML -->\n<mujoco>\n</mujoco>"
        
        # src/simulation 폴더에 저장
        xml_path = os.path.join(self.mujoco_dir, f"{world_name}.xml")
        with open(xml_path, 'w', encoding='utf-8') as f:
            f.write(xml_content)
        
        print(f"[Success] MuJoCo 월드 생성 완료: {xml_path}")

    def generate_gazebo_world(self):
        """Gazebo용 SDF 및 필요 Python 스크립트를 생성합니다."""
        world_name = self.config.get('world_name', 'default_gazebo_world')
        
        # TODO: 스키마 파라미터를 기반으로 실제 SDF 텍스트를 구성하는 로직이 추가될 부분
        sdf_content = f"<!-- Gazebo SDF for {world_name} generated from YAML -->\n<sdf version='1.9'>\n</sdf>"
        
        # worlds 폴더에 저장
        sdf_path = os.path.join(self.gazebo_worlds_dir, f"{world_name}.sdf")
        with open(sdf_path, 'w', encoding='utf-8') as f:
            f.write(sdf_content)
            
        print(f"[Success] Gazebo 월드 생성 완료: {sdf_path}")

    def generate_all(self):
        """YAML 설정을 바탕으로 두 시뮬레이터의 월드 파일을 모두 생성합니다."""
        print(f"=== '{self.config.get('world_name', 'Unknown')}' 맵 생성 시작 ===")
        self.generate_mujoco_world()
        self.generate_gazebo_world()
        print("=== 맵 생성 완료 ===\n")


if __name__ == "__main__":
    # 실행 테스트용 임시 YAML 생성 및 로드 로직
    test_yaml_path = "temp_schema.yaml"
    
    # 테스트용 임시 YAML 파일 생성 (실제 사용 시에는 미리 작성된 yaml 파일의 경로를 인자로 넘겨줍니다)
    sample_yaml = """
    world_name: test_dynamic_obstacles
    world_type: dynamic_obstacles
    """
    with open(test_yaml_path, 'w') as f:
        f.write(sample_yaml)

    try:
        # 제너레이터 인스턴스 생성 및 실행
        generator = UnifiedWorldGenerator(config_path=test_yaml_path)
        generator.generate_all()
    finally:
        # 테스트 종료 후 임시 YAML 삭제
        if os.path.exists(test_yaml_path):
            os.remove(test_yaml_path)