# SurrogateAgent Autopilot 모방 개선 계획

## 1. 핵심 문제: Traffic Manager vs 현재 SurrogateAgent 차이점

### 1.1 Target Waypoint 선정 방식 (가장 중요!)

| 항목 | Traffic Manager | 현재 SurrogateAgent |
|------|-----------------|---------------------|
| **방식** | 거리 기반 look-ahead | 시간 기반 인덱스 |
| **공식** | `max(speed * 0.3, 3.0)` 미터 | `tick_count // ticks_per_wp` |
| **특징** | 고속일수록 더 먼 waypoint 타겟 | 속도 무관, 고정 시간 오프셋 |

**TM 코드 (MotionPlanStage.cpp:158-160):**
```cpp
const float target_point_distance = std::max(vehicle_speed * TARGET_WAYPOINT_TIME_HORIZON, MIN_TARGET_WAYPOINT_DISTANCE);
// TARGET_WAYPOINT_TIME_HORIZON = 0.3f, MIN_TARGET_WAYPOINT_DISTANCE = 3.0f
```

---

### 1.2 Angular Deviation 계산

| 항목 | Traffic Manager | SafeBench PID |
|------|-----------------|---------------|
| **값 범위** | `acos(dot) / PI` → **-1.0 ~ 1.0** | `acos(dot)` → **-π ~ π** |
| **효과** | 정규화됨 | 약 3.14배 더 큰 에러값 |

**TM 코드 (MotionPlanStage.cpp:168-174):**
```cpp
float dot_product = DeviationDotProduct(vehicle_location, vehicle_heading, target_location);
float cross_product = DeviationCrossProduct(vehicle_location, vehicle_heading, target_location);
dot_product = acos(dot_product) / PI;  // 0~1로 정규화
if (cross_product < 0.0f) dot_product *= -1.0f;
```

---

### 1.3 Velocity Deviation 계산

| 항목 | Traffic Manager | SafeBench PID |
|------|-----------------|---------------|
| **공식** | `(target - current) / target` | `target - current` |
| **단위** | 무차원 (정규화) | km/h (절대값) |

---

### 1.4 PID Gains 비교

| 파라미터 | TM Urban | TM Highway | 현재 SurrogateAgent |
|----------|----------|------------|---------------------|
| Lateral K_P | **4.0** | 2.0 | 1.95 |
| Lateral K_I | 0.02 | 0.02 | 0.05 |
| Lateral K_D | **0.08** | 0.04 | 0.2 |
| Long K_P | **12.0** | **20.0** | 1.0 |
| Long K_I | 0.05 | 0.05 | 0.05 |
| Long K_D | 0.02 | 0.01 | 0.01 |

**TM 코드 (Constants.h:156-159):**
```cpp
static const std::vector<float> LONGITUDIAL_PARAM = {12.0f, 0.05f, 0.02f};
static const std::vector<float> LONGITUDIAL_HIGHWAY_PARAM = {20.0f, 0.05f, 0.01f};
static const std::vector<float> LATERAL_PARAM = {4.0f, 0.02f, 0.08f};
static const std::vector<float> LATERAL_HIGHWAY_PARAM = {2.0f, 0.02f, 0.04f};
```

---

### 1.5 기타 차이점

| 항목 | Traffic Manager | SafeBench/현재 |
|------|-----------------|----------------|
| Steering Rate Limit | 0.15/frame | 0.1/frame |
| Time Step (dt) | 0.05초 (50ms) | 0.01초 (10ms) |
| Max Throttle | 0.85 | 0.75 |
| Max Brake | 0.7 | 0.3 |
| Max Steering | 0.8 | 0.8 |
| Highway Speed Threshold | 60 km/h | N/A |

---

## 2. 구현 접근법

### 접근법 A: SafeBench pid_controller.py 수정

**장점:**
- 기존 코드 구조 유지
- 최소한의 코드 변경
- 다른 프로젝트에서도 활용 가능

**단점:**
- 다른 SafeBench 기능에 영향 가능
- 버전 관리 복잡

**수정 파일:**
- `/home/hj/Carla_HB/SafeBench/safebench/util/pid_controller.py`
- `/home/hj/Carla_HB/script/adv_replay_with_pkl_json.py`

---

### 접근법 B: 신규 TM 스타일 컨트롤러 구현 (권장)

**장점:**
- SafeBench 원본 보존
- TM 로직 정확히 재현
- 기존 vs TM 비교 테스트 용이

**단점:**
- 코드 중복
- 유지보수 포인트 증가

**수정 파일:**
- `/home/hj/Carla_HB/script/adv_replay_with_pkl_json.py` (추가만)

---

## 3. 접근법 A 상세 구현

### A-1. PIDLateralController._pid_control() 수정

**파일:** `SafeBench/safebench/util/pid_controller.py` Line 193-233

```python
def _pid_control(self, transform, vehicle_transform, normalize_angular=False):
    """
    Args:
        normalize_angular: True면 TM 방식 (-1~1), False면 기존 방식 (라디안)
    """
    # ... 기존 코드 ...

    if wv_linalg == 0:
        _dot = 0.0  # TM에서는 0
    else:
        _dot = math.acos(np.clip(np.dot(w_vec, v_vec) / (wv_linalg), -1.0, 1.0))
        if normalize_angular:
            _dot = _dot / math.pi  # TM 방식: 정규화

    # ... 나머지 동일 ...
```

### A-2. PIDLongitudinalController._pid_control() 수정

**파일:** `SafeBench/safebench/util/pid_controller.py` Line 129-147

```python
def _pid_control(self, target_speed, current_speed, normalize_velocity=False):
    """
    Args:
        normalize_velocity: True면 TM 방식, False면 기존 방식
    """
    if normalize_velocity and target_speed > 0.1:
        error = (target_speed - current_speed) / target_speed  # TM 방식
    else:
        error = target_speed - current_speed  # 기존 방식
    # ... 나머지 동일 ...
```

### A-3. VehiclePIDController.run_step() - Steering Rate Limit

**파일:** `SafeBench/safebench/util/pid_controller.py` Line 72-75

```python
# 기존: 0.1/frame
# TM: 0.15/frame
MAX_STEERING_DIFF = 0.15
current_steering = max(self.past_steering - MAX_STEERING_DIFF,
                       min(current_steering, self.past_steering + MAX_STEERING_DIFF))
```

### A-4. SurrogateAgent 수정

**파일:** `adv_replay_with_pkl_json.py`

```python
class SurrogateAgent:
    def __init__(self, vehicle, waypoints, dt, wp_dt=INPUT_DATA_INTERVAL):
        # TM Constants
        self.TARGET_WAYPOINT_TIME_HORIZON = 0.3
        self.MIN_TARGET_WAYPOINT_DISTANCE = 3.0
        self.HIGHWAY_SPEED = 60.0 / 3.6  # m/s
        self.TM_DT = 0.05

        # 속도별 PID 게인 (TM 값)
        self.urban_lateral = {'K_P': 4.0, 'K_I': 0.02, 'K_D': 0.08, 'dt': self.TM_DT}
        self.urban_longitudinal = {'K_P': 12.0, 'K_I': 0.05, 'K_D': 0.02, 'dt': self.TM_DT}
        self.highway_lateral = {'K_P': 2.0, 'K_I': 0.02, 'K_D': 0.04, 'dt': self.TM_DT}
        self.highway_longitudinal = {'K_P': 20.0, 'K_I': 0.05, 'K_D': 0.01, 'dt': self.TM_DT}

        self.pid_controller = VehiclePIDController(
            self.vehicle,
            args_lateral=self.urban_lateral,
            args_longitudinal=self.urban_longitudinal,
            max_throttle=0.85,
            max_brake=0.7,
            max_steering=0.8
        )

    def _find_target_waypoint_by_distance(self, current_location, target_distance):
        """TM의 GetTargetWaypoint 방식"""
        target_distance_sq = target_distance ** 2
        for i, wp in enumerate(self.waypoints):
            dist_sq = (wp.x - current_location.x)**2 + (wp.y - current_location.y)**2
            if dist_sq >= target_distance_sq:
                return i, wp
        return len(self.waypoints) - 1, self.waypoints[-1]

    def get_action(self, tick_count: int):
        vehicle_speed = self._get_vehicle_speed()
        current_location = self.vehicle.get_transform().location

        # 1. 속도 적응형 PID 게인
        self._update_pid_gains_by_speed(vehicle_speed)

        # 2. TM 방식 look-ahead
        look_ahead_distance = max(
            vehicle_speed * self.TARGET_WAYPOINT_TIME_HORIZON,
            self.MIN_TARGET_WAYPOINT_DISTANCE
        )

        # 3. 타겟 waypoint
        target_idx, target_wp = self._find_target_waypoint_by_distance(
            current_location, look_ahead_distance
        )

        # 4. 목표 속도
        if target_idx < len(self.waypoints) - 1:
            dist = target_wp.distance(self.waypoints[target_idx + 1])
            target_speed_kmh = (dist / self.wp_dt) * 3.6
        else:
            target_speed_kmh = 0.0

        return self.pid_controller.run_step(target_speed_kmh, carla.Transform(location=target_wp))
```

---

## 4. 접근법 B 상세 구현

### B-1. TMConstants 클래스

```python
class TMConstants:
    """Traffic Manager의 Constants.h 재현"""
    MAX_THROTTLE = 0.85
    MAX_BRAKE = 0.7
    MAX_STEERING = 0.8
    MAX_STEERING_DIFF = 0.15
    DT = 0.05
    INV_DT = 1.0 / DT

    LONGITUDINAL_URBAN = [12.0, 0.05, 0.02]
    LONGITUDINAL_HIGHWAY = [20.0, 0.05, 0.01]
    LATERAL_URBAN = [4.0, 0.02, 0.08]
    LATERAL_HIGHWAY = [2.0, 0.02, 0.04]

    TARGET_WAYPOINT_TIME_HORIZON = 0.3
    MIN_TARGET_WAYPOINT_DISTANCE = 3.0
    HIGHWAY_SPEED = 60.0 / 3.6
    PI = 3.1415927
```

### B-2. StateEntry 클래스

```python
class StateEntry:
    """TM의 StateEntry 구조체"""
    def __init__(self, timestamp=0.0, angular_deviation=0.0, velocity_deviation=0.0, steer=0.0):
        self.timestamp = timestamp
        self.angular_deviation = angular_deviation
        self.velocity_deviation = velocity_deviation
        self.steer = steer
```

### B-3. TMStylePID 클래스

```python
class TMStylePID:
    """TM의 PIDController.h RunStep 완전 재현"""
    @staticmethod
    def run_step(present_state, previous_state, longitudinal_params, lateral_params):
        # Longitudinal PID
        expr_v = (
            longitudinal_params[0] * present_state.velocity_deviation +
            longitudinal_params[1] * (present_state.velocity_deviation + previous_state.velocity_deviation) * TMConstants.DT +
            longitudinal_params[2] * (present_state.velocity_deviation - previous_state.velocity_deviation) * TMConstants.INV_DT
        )

        throttle = min(expr_v, TMConstants.MAX_THROTTLE) if expr_v > 0 else 0.0
        brake = min(abs(expr_v), TMConstants.MAX_BRAKE) if expr_v <= 0 else 0.0

        # Lateral PID
        steer = (
            lateral_params[0] * present_state.angular_deviation +
            lateral_params[1] * (present_state.angular_deviation + previous_state.angular_deviation) * TMConstants.DT +
            lateral_params[2] * (present_state.angular_deviation - previous_state.angular_deviation) * TMConstants.INV_DT
        )

        # Rate limit
        steer = max(previous_state.steer - TMConstants.MAX_STEERING_DIFF,
                    min(steer, previous_state.steer + TMConstants.MAX_STEERING_DIFF))
        steer = max(-TMConstants.MAX_STEERING, min(steer, TMConstants.MAX_STEERING))

        return throttle, brake, steer
```

### B-4. TMStyleController 클래스

```python
class TMStyleController:
    """TM의 MotionPlanStage 제어 로직 재현"""
    def __init__(self, vehicle):
        self.vehicle = vehicle
        self.previous_state = StateEntry()

    def _deviation_dot_product(self, vehicle_loc, heading, target_loc):
        """TM의 DeviationDotProduct (LocalizationUtils.cpp)"""
        dx = target_loc.x - vehicle_loc.x
        dy = target_loc.y - vehicle_loc.y
        length = math.sqrt(dx*dx + dy*dy)
        if length < 1e-6:
            return 1.0
        next_vec = (dx / length, dy / length)
        dot = heading[0] * next_vec[0] + heading[1] * next_vec[1]
        return max(0.0, min(dot, 1.0))

    def _deviation_cross_product(self, vehicle_loc, heading, target_loc):
        """TM의 DeviationCrossProduct"""
        dx = target_loc.x - vehicle_loc.x
        dy = target_loc.y - vehicle_loc.y
        length = math.sqrt(dx*dx + dy*dy)
        if length < 1e-6:
            return 0.0
        next_vec = (dx / length, dy / length)
        return heading[0] * next_vec[1] - heading[1] * next_vec[0]

    def run_step(self, target_location, target_speed_mps, elapsed_time=0.0):
        vehicle_loc = self.vehicle.get_transform().location
        vehicle_speed = self._get_vehicle_speed()
        heading = self._get_vehicle_heading()

        # Angular deviation (TM 방식: acos/PI 정규화)
        dot = self._deviation_dot_product(vehicle_loc, heading, target_location)
        cross = self._deviation_cross_product(vehicle_loc, heading, target_location)
        angular_deviation = math.acos(dot) / TMConstants.PI
        if cross < 0.0:
            angular_deviation *= -1.0

        # Velocity deviation (TM 방식: 정규화)
        velocity_deviation = (target_speed_mps - vehicle_speed) / target_speed_mps if target_speed_mps > 0.01 else 0.0

        current_state = StateEntry(elapsed_time, angular_deviation, velocity_deviation, 0.0)

        # 속도별 게인 선택
        if vehicle_speed > TMConstants.HIGHWAY_SPEED:
            long_params = TMConstants.LONGITUDINAL_HIGHWAY
            lat_params = TMConstants.LATERAL_HIGHWAY
        else:
            long_params = TMConstants.LONGITUDINAL_URBAN
            lat_params = TMConstants.LATERAL_URBAN

        throttle, brake, steer = TMStylePID.run_step(current_state, self.previous_state, long_params, lat_params)

        current_state.steer = steer
        self.previous_state = current_state

        control = carla.VehicleControl()
        control.throttle = throttle
        control.brake = brake
        control.steer = steer
        return control
```

### B-5. TMStyleSurrogateAgent 클래스

```python
class TMStyleSurrogateAgent:
    """Traffic Manager 완전 모방 SurrogateAgent"""
    def __init__(self, vehicle, waypoints, dt, wp_dt=INPUT_DATA_INTERVAL):
        self.vehicle = vehicle
        self.waypoints = waypoints
        self.wp_dt = wp_dt
        self.controller = TMStyleController(vehicle)

    def _find_target_waypoint_by_distance(self, current_location, target_distance):
        target_distance_sq = target_distance ** 2
        for i, wp in enumerate(self.waypoints):
            dist_sq = (wp.x - current_location.x)**2 + (wp.y - current_location.y)**2
            if dist_sq >= target_distance_sq:
                return i, wp
        return len(self.waypoints) - 1, self.waypoints[-1]

    def get_action(self, tick_count, elapsed_time=0.0):
        vehicle_speed = self._get_vehicle_speed()
        current_location = self.vehicle.get_transform().location

        # TM 방식 look-ahead
        look_ahead_distance = max(
            vehicle_speed * TMConstants.TARGET_WAYPOINT_TIME_HORIZON,
            TMConstants.MIN_TARGET_WAYPOINT_DISTANCE
        )

        target_idx, target_wp = self._find_target_waypoint_by_distance(current_location, look_ahead_distance)

        # 목표 속도 (m/s)
        target_speed_mps = 0.0
        if target_idx < len(self.waypoints) - 1:
            dist = target_wp.distance(self.waypoints[target_idx + 1])
            target_speed_mps = dist / self.wp_dt

        return self.controller.run_step(target_wp, target_speed_mps, elapsed_time)
```

---

## 5. 두 접근법 비교

| 항목 | 접근법 A (SafeBench 수정) | 접근법 B (신규 구현) |
|------|---------------------------|---------------------|
| 코드 변경 범위 | pid_controller.py + SurrogateAgent | adv_replay_with_pkl_json.py만 |
| SafeBench 영향 | 있음 | 없음 |
| TM 재현 정확도 | 약간 차이 가능 | 정확한 재현 |
| 유지보수 | SafeBench 업데이트 시 충돌 가능 | 독립적 |
| 테스트/비교 | 기존 vs TM 비교 어려움 | 쉽게 전환 가능 |

---

## 6. 권장 구현 순서

1. **Phase 1:** 접근법 B 먼저 구현 (신규 TM 스타일 컨트롤러)
2. **Phase 2:** 기존 SurrogateAgent와 비교 테스트
3. **Phase 3:** 결과 확인 후 접근법 A 적용 여부 결정

---

## 7. 참조 소스 파일

| 파일 | 내용 |
|------|------|
| `/home/hj/carla/LibCarla/source/carla/trafficmanager/MotionPlanStage.cpp` | 메인 제어 로직, target waypoint 선정 |
| `/home/hj/carla/LibCarla/source/carla/trafficmanager/PIDController.h` | PID 계산 공식 |
| `/home/hj/carla/LibCarla/source/carla/trafficmanager/Constants.h` | 모든 상수값 |
| `/home/hj/carla/LibCarla/source/carla/trafficmanager/LocalizationUtils.cpp` | DeviationDotProduct, DeviationCrossProduct |
| `/home/hj/carla/LibCarla/source/carla/trafficmanager/LocalizationStage.cpp` | waypoint 버퍼 관리 |
