Offline replay prototype. Run: python -m pip install -r requirements.txt
python br1_mapping_replay.py PATH_TO_team_data.zip
Slider selects scan. Gray is unknown; red collision; gold inflation. No free-space clearing, no odometry, no live robot commands. Uses host receive timestamps for STM32 and ROS scan stamps; offset not calibrated. IMU complementary filter assumes body axes and near-level ground, approximate roll/pitch only. CAD extrinsics from team reference; yaw zero and positive scan direction assumed. Not suitable for navigation until calibrated and validated. No persistent map.
