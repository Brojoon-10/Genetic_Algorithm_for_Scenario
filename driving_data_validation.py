#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Pose
import pandas as pd
import math
import os
import sys
import time

# --- CARLA API 경로 설정 ---
# 자신의 환경에 맞게 경로를 수정해야 할 수 있습니다.
sys.path.append('/home/hj/carla/PythonAPI/carla/dist/carla-0.9.14-py3.8-linux-x86_64.egg')
import carla

# --- 설정 (Configuration) ---
FILE_PATH = '/home/hj/Carla_HB/script/racing-scenarios/20250923_2305_stopped/driving_data_scenario_00017.xlsx'
SHEET_NAME = 'driving_data' # <-- 반드시 사용할 시트 이름을 지정해주세요.
INTERVAL_SEC = 0.3          # 발행 및 모니터링 간격 (초)
LOOP_AT_END = False         # 파일 끝에 도달했을 때 반복 여부
# -------------------------

# --- Helper Functions ---
def safe_float(x, default=0.0):
    try: return float(x)
    except (ValueError, TypeError): return default

def normalize_quat(x, y, z, w):
    n = math.sqrt(x*x + y*y + z*z + w*w)
    if n == 0.0: return 0.0, 0.0, 0.0, 1.0
    return x/n, y/n, z/n, w/n

def euler_to_quaternion(yaw, pitch, roll):
    """ 오일러 각도(도)를 쿼터니안 딕셔너리로 변환 """
    # CARLA의 .rotation은 도(degree) 단위이므로 라디안으로 변환
    yaw_rad = math.radians(yaw)
    pitch_rad = math.radians(pitch)
    roll_rad = math.radians(roll)

    cy = math.cos(yaw_rad * 0.5)
    sy = math.sin(yaw_rad * 0.5)
    cp = math.cos(pitch_rad * 0.5)
    sp = math.sin(pitch_rad * 0.5)
    cr = math.cos(roll_rad * 0.5)
    sr = math.sin(roll_rad * 0.5)

    return {
        'w': cr * cp * cy + sr * sp * sy,
        'x': sr * cp * cy - cr * sp * sy,
        'y': cr * sp * cy + sr * cp * sy,
        'z': cr * cp * sy - sr * sp * cy
    }
# -------------------------

class ExcelPublisherAndCarlaMonitor(Node):
    def __init__(self, excel_path: str, sheet_name: str, interval_s: float, loop: bool):
        super().__init__('excel_publisher_and_carla_monitor')
        self.pub = self.create_publisher(Pose, '/carla/ego_vehicle/control/set_transform', 10)
        self.interval = interval_s
        self.loop = loop
        
        self.client = None
        self.ego_vehicle = None
        self.sur_vehicle = None # sur_vehicle 추가
        self.setup_carla_client()

        try:
            df = pd.read_excel(excel_path, sheet_name=sheet_name)
        except Exception as e:
            self.get_logger().error(f'엑셀 파일을 읽는 데 실패했습니다: {e}')
            raise
        
        df.columns = [c.strip() for c in df.columns]
        self.df = df.reset_index(drop=True)
        self.N = len(self.df)
        self.idx = 0
        self.start_time = time.time()
        self.get_logger().info(f'{excel_path}에서 {self.N}개의 행을 불러왔습니다.')

        self.pub_timer = self.create_timer(self.interval, self.publish_timer_cb)
        self.monitor_timer = self.create_timer(self.interval, self.monitor_timer_cb)

    def setup_carla_client(self):
        """CARLA 시뮬레이터에 연결하고 ego 및 surr 차량을 찾습니다."""
        try:
            self.client = carla.Client('localhost', 2000)
            self.client.set_timeout(5.0)
            world = self.client.get_world()
            self.get_logger().info("CARLA 시뮬레이터에 연결되었습니다.")
            
            self.get_logger().info("'ego_vehicle'과 'hero1'(sur) 차량을 찾는 중...")
            for _ in range(10):
                actors = world.get_actors().filter('vehicle.*')
                for actor in actors:
                    if actor.attributes.get('role_name') == 'ego_vehicle':
                        self.ego_vehicle = actor
                    elif actor.attributes.get('role_name') == 'hero1': # sur_vehicle의 role_name
                        self.sur_vehicle = actor
                if self.ego_vehicle and self.sur_vehicle:
                    break
                time.sleep(1)

            if self.ego_vehicle:
                self.get_logger().info(f"'ego_vehicle' (ID: {self.ego_vehicle.id})를 찾았습니다.")
            if self.sur_vehicle:
                self.get_logger().info(f"'sur_vehicle' (ID: {self.sur_vehicle.id})를 찾았습니다.")

        except Exception as e:
            self.get_logger().error(f"CARLA 클라이언트 설정 중 오류: {e}")

    def publish_timer_cb(self):
        """타이머 1: 엑셀 데이터를 읽어 ROS2 토픽을 발행합니다."""
        if self.idx >= self.N:
            if self.loop: self.idx = 0
            else:
                self.get_logger().info('파일의 끝에 도달했습니다. 5초 후 노드를 종료합니다.')
                time.sleep(5)
                self.destroy_node()
                return

        row = self.df.loc[self.idx]
        ex, ey, ez = safe_float(row.get('ego_x')), safe_float(row.get('ego_y')), safe_float(row.get('ego_z'))
        qx, qy, qz, qw = safe_float(row.get('ego_ox')), safe_float(row.get('ego_oy')), safe_float(row.get('ego_oz')), safe_float(row.get('ego_ow'), 1.0)
        qx, qy, qz, qw = normalize_quat(qx, qy, qz, qw)
        pose = Pose()
        pose.position.x, pose.position.y, pose.position.z = ex, ey, ez
        pose.orientation.x, pose.orientation.y, pose.orientation.z, pose.orientation.w = qx, qy, qz, qw
        self.pub.publish(pose)
        self.get_logger().info(f"[{self.idx+1}/{self.N}] >> ROS2 Pub (RHS): pos=({ex:.2f}, {ey:.2f})")
        self.idx += 1

    def monitor_timer_cb(self):
        """타이머 2: CARLA에서 실제 차량 상태를 가져와 변환 후 출력합니다."""
        if not (self.ego_vehicle and self.sur_vehicle):
            # 두 차량 중 하나라도 없으면 다시 탐색
            self.setup_carla_client()
            self.get_logger().warn("모니터링 대기 중... (차량을 모두 찾지 못함)")
            return
        
        # --- 1. CARLA에서 실제 상태(LHS) 가져오기 ---
        ego_trans = self.ego_vehicle.get_transform()
        ego_vel = self.ego_vehicle.get_velocity()
        ego_ang_vel = self.ego_vehicle.get_angular_velocity()
        
        sur_trans = self.sur_vehicle.get_transform()
        sur_vel = self.sur_vehicle.get_velocity()
        sur_ang_vel = self.sur_vehicle.get_angular_velocity()
        
        # --- 2. 요청하신 로직 그대로 적용 ---
        ego_loc, ego_rot = ego_trans.location, ego_trans.rotation
        sur_loc, sur_rot = sur_trans.location, sur_trans.rotation
        
        ego_q = euler_to_quaternion(ego_rot.yaw, ego_rot.pitch, ego_rot.roll)
        sur_q = euler_to_quaternion(sur_rot.yaw, sur_rot.pitch, sur_rot.roll)
        
        elapsed_time = time.time() - self.start_time

        # --- 3. 최종 로그 메시지를 log_entry 형식으로 생성 ---
        # log_output = (
        #     f"\n[{self.idx}/{self.N}] << CARLA Monitor (Converted to RHS):\n"
        #     f"  log_entry = {{\n"
        #     f"      'time': {elapsed_time:.3f},\n"
        #     f"      'ego_x': {ego_loc.x:.3f}, 'ego_y': {-ego_loc.y:.3f}, 'ego_z': {ego_loc.z:.3f},\n"
        #     f"      'ego_ox': {ego_q['x']:.4f}, 'ego_oy': {ego_q['y']:.4f}, 'ego_oz': {ego_q['z']:.4f}, 'ego_ow': {ego_q['w']:.4f},\n"
        #     f"      'ego_tlx': {ego_vel.x:.3f}, 'ego_tly': {-ego_vel.y:.3f}, 'ego_tlz': {ego_vel.z:.3f},\n"
        #     f"      'ego_tax': {math.radians(ego_ang_vel.x):.4f}, 'ego_tay': {-math.radians(ego_ang_vel.y):.4f}, 'ego_taz': {-math.radians(ego_ang_vel.z):.4f},\n"
        #     f"      'sur_x': {sur_loc.x:.3f}, 'sur_y': {-sur_loc.y:.3f}, 'sur_z': {sur_loc.z:.3f},\n"
        #     f"      'sur_ox': {sur_q['x']:.4f}, 'sur_oy': {sur_q['y']:.4f}, 'sur_oz': {sur_q['z']:.4f}, 'sur_ow': {sur_q['w']:.4f},\n"
        #     f"      'sur_tlx': {sur_vel.x:.3f}, 'sur_tly': {-sur_vel.y:.3f}, 'sur_tlz': {sur_vel.z:.3f},\n"
        #     f"      'sur_tax': {math.radians(sur_ang_vel.x):.4f}, 'sur_tay': {-math.radians(sur_ang_vel.y):.4f}, 'sur_taz': {-math.radians(sur_ang_vel.z):.4f},\n"
        #     f"      'is_col': {int(False)} # Collision not monitored in this script\n"
        #     f"  }}"
        # )
        
        log_output = (
            f"\n[{self.idx}/{self.N}] << CARLA Monitor (Converted to RHS):\n"
            f"  log_entry = {{\n"
            f"      'time': {elapsed_time:.3f},\n"
            f"      'ego_x': {ego_loc.x:.3f}, 'ego_y': {-ego_loc.y:.3f}, 'ego_z': {ego_loc.z:.3f},\n"
            f"      'ego_ox': {ego_q['x']:.4f}, 'ego_oy': {-ego_q['y']:.4f}, 'ego_oz': {-ego_q['z']:.4f}, 'ego_ow': {ego_q['w']:.4f},\n"
            f"      'ego_tlx': {ego_vel.x:.3f}, 'ego_tly': {-ego_vel.y:.3f}, 'ego_tlz': {ego_vel.z:.3f},\n"
            f"      'ego_tax': {math.radians(ego_ang_vel.x):.4f}, 'ego_tay': {-math.radians(ego_ang_vel.y):.4f}, 'ego_taz': {-math.radians(ego_ang_vel.z):.4f},\n"
            f"  }}"
        )
        self.get_logger().info(log_output)

    def destroy_node(self):
        self.get_logger().info("노드를 종료합니다.")
        super().destroy_node()

def main():
    rclpy.init()
    node = None
    try:
        node = ExcelPublisherAndCarlaMonitor(FILE_PATH, sheet_name=SHEET_NAME, interval_s=INTERVAL_SEC, loop=LOOP_AT_END)
        rclpy.spin(node)
    except (FileNotFoundError, ValueError) as e:
        print(f"노드 시작 실패: {e}")
    except KeyboardInterrupt:
        print("\n사용자에 의해 종료되었습니다.")
    finally:
        if node and rclpy.ok():
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()

if __name__ == '__main__':
    main()