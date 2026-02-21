# #!/usr/bin/env python3
# """
# plot_nuscene_selected_scenes_0p5s_fixed_time.py

# 수정 요약:
# - NuScenes 샘플 선택 시 pose timestamp 대신 sample_data['timestamp'] (LIDAR_TOP 등)를 사용.
# - 샘플 간격(SAMPLE_INTERVAL_SEC) 기준으로 정확히 0.5s 단위로 샘플을 뽑음.
# - 디버그 출력 추가(전체 샘플 수, 선택된 개수, 일부 타임스탬프).
# - 결과: 각 선택된 scene에서 점(x,y)과 고정 길이 화살표(ARROW_LEN)를 표시.
# """

# import os
# import math
# import numpy as np
# import pandas as pd
# import matplotlib.pyplot as plt
# from nuscenes.nuscenes import NuScenes
# from pyquaternion import Quaternion

# # -------------------- USER SETTINGS --------------------
# NUSCENES_DATAROOT = '/home/hj/STRIVE/data/nuscenes/trainval'
# NUSCENES_VERSION = 'v1.0-trainval'
# LOCATION = 'boston-seaport'

# # choose scenes by index among matching LOCATION scenes (0-based)
# SCENE_SELECTION_INDICES = [36,37,38,39,41,42,43]    # <-- edit: pick scenes you want (indices among LOCATION scenes)

# SAMPLE_INTERVAL_SEC = 0.5        # sample every 0.5 seconds
# ARROW_LEN = 3.0                 # fixed arrow length in meters
# OUTPUT_PNG = 'nuscene_selected_scenes_fixed_time.png'

# # Optional Excel overlay (set to None to skip)
# EXCEL_PATH = '/home/hj/Carla_HB/script/racing-scenarios/tick_log_20250924_2346/driving_data_scenario_00015.xlsx'
# # ------------------------------------------------------

# def yaw_from_nuscenes_rotation(rot):
#     """rot is NuScenes pose['rotation'] -> [w,x,y,z]
#        Use pyquaternion rotation_matrix then yaw = atan2(R[1,0], R[0,0])
#     """
#     q = Quaternion(*rot)   # rot is [w,x,y,z]
#     R = q.rotation_matrix
#     yaw = math.atan2(R[1, 0], R[0, 0])
#     return yaw

# def yaw_from_excel_quat(qx,qy,qz,qw):
#     q = Quaternion(qw, qx, qy, qz)  # excel columns assumed (x,y,z,w)
#     R = q.rotation_matrix
#     yaw = math.atan2(R[1, 0], R[0, 0])
#     return yaw

# # -------------------- load NuScenes --------------------
# if not os.path.isdir(NUSCENES_DATAROOT):
#     raise FileNotFoundError(f"NuScenes dataroot not found: {NUSCENES_DATAROOT}")

# print("[INFO] Loading NuScenes...")
# nusc = NuScenes(version=NUSCENES_VERSION, dataroot=NUSCENES_DATAROOT, verbose=False)

# # collect scenes matching LOCATION
# matching_scenes = [s for s in nusc.scene if nusc.get('log', s['log_token']).get('location') == LOCATION]
# if len(matching_scenes) == 0:
#     raise RuntimeError(f"No scenes found for location '{LOCATION}'")

# print(f"[INFO] Found {len(matching_scenes)} scenes for location='{LOCATION}'")
# print("Indices available (0-based):")
# for i,s in enumerate(matching_scenes):
#     print(f"  {i} : token={s['token']} name={s.get('name','')}")

# # validate requested indices
# valid_scene_indices = []
# for idx in SCENE_SELECTION_INDICES:
#     if 0 <= idx < len(matching_scenes):
#         valid_scene_indices.append(idx)
#     else:
#         print(f"[WARN] Requested scene index {idx} out of range; skipping.")
# if len(valid_scene_indices) == 0:
#     raise RuntimeError("No valid scene indices selected. Edit SCENE_SELECTION_INDICES.")

# # -------------------- extract samples every SAMPLE_INTERVAL_SEC using sample_data['timestamp'] --------------------
# scenes_data = []  # list of dicts {'scene_index', 'scene_token', 'xs', 'ys', 'yaws', 'times'}
# for sel_idx in valid_scene_indices:
#     scene = matching_scenes[sel_idx]
#     print(f"[INFO] Processing scene index {sel_idx}, token={scene['token']}")
#     sample_token = scene['first_sample_token']

#     # counters for debug
#     total_samples = 0
#     picked_samples = 0

#     last_picked_t = None
#     xs = []; ys = []; yaws = []; times = []

#     # iterate all samples in scene
#     sample_timestamps = []  # for debug
#     while sample_token:
#         sample = nusc.get('sample', sample_token)
#         total_samples += 1
#         # prefer sample_data timestamp (LIDAR_TOP), fallback to sample['timestamp']
#         sd_token = sample['data'].get('LIDAR_TOP', None)
#         if sd_token is None:
#             # try any sensor timestamp if LIDAR_TOP missing
#             # pick the first available sample_data
#             sd_keys = list(sample['data'].keys())
#             if len(sd_keys) == 0:
#                 sample_token = sample['next']; continue
#             sd_token = sample['data'][sd_keys[0]]
#         sd = nusc.get('sample_data', sd_token)
#         # timestamps in NuScenes are in microseconds -> convert to seconds
#         t_raw = sd.get('timestamp', None)
#         if t_raw is None:
#             # fallback: sample timestamp
#             t_raw = sample.get('timestamp', None)
#         if t_raw is None:
#             # can't get time, skip
#             sample_token = sample['next']; continue
#         t_sec = float(t_raw) / 1e6
#         sample_timestamps.append(t_sec)

#         # pose = ego_pose pointed by sample_data
#         pose = nusc.get('ego_pose', sd['ego_pose_token'])
#         tx = pose['translation'][0]; ty = pose['translation'][1]
#         # pick sample according to interval
#         if last_picked_t is None or (t_sec - last_picked_t) >= (SAMPLE_INTERVAL_SEC - 1e-6):
#             # compute yaw from pose['rotation'] which is [w,x,y,z]
#             yaw = yaw_from_nuscenes_rotation(pose['rotation'])
#             xs.append(float(tx)); ys.append(float(ty)); yaws.append(float(yaw)); times.append(float(t_sec))
#             last_picked_t = t_sec
#             picked_samples += 1

#         sample_token = sample['next']

#     print(f"  total samples in scene: {total_samples}, picked: {picked_samples}")
#     if total_samples > 0:
#         # print a few timestamps for sanity
#         print("  sample timestamps (first 5):", sample_timestamps[:5])
#         print("  picked times (first 5):", times[:5])
#     scenes_data.append({'scene_index': sel_idx, 'scene_token': scene['token'], 'xs': np.array(xs), 'ys': np.array(ys), 'yaws': np.array(yaws), 'times': np.array(times)})

# # -------------------- optional: read Excel and compute yaw similarly --------------------
# excel_xs = np.array([]); excel_ys = np.array([]); excel_yaws = np.array([])
# if EXCEL_PATH is not None and os.path.exists(EXCEL_PATH):
#     print("[INFO] Loading Excel overlay:", EXCEL_PATH)
#     df = pd.read_excel(EXCEL_PATH)
#     df.columns = [c.strip() for c in df.columns]
#     ex_xs=[]; ex_ys=[]; ex_yaws=[]
#     for _, row in df.iterrows():
#         ex = row.get('ego_x', row.get('ego x', np.nan))
#         ey = row.get('ego_y', row.get('ego y', np.nan))
#         if pd.isna(ex) or pd.isna(ey):
#             continue
#         qx = row.get('ego_ox', 0.0); qy = row.get('ego_oy', 0.0); qz = row.get('ego_oz', 0.0); qw = row.get('ego_ow', 1.0)
#         try:
#             yaw = yaw_from_excel_quat(qx,qy,qz,qw)   # excel (x,y,z,w) -> converted inside
#         except Exception:
#             yaw = 0.0
#         ex_xs.append(float(ex)); ex_ys.append(float(ey)); ex_yaws.append(float(yaw))
#     excel_xs = np.array(ex_xs); excel_ys = np.array(ex_ys); excel_yaws = np.array(ex_yaws)
#     print(f"  -> Excel loaded: {len(excel_xs)} points")
# else:
#     if EXCEL_PATH is not None:
#         print(f"[WARN] EXCEL_PATH set but file not found: {EXCEL_PATH}")
#     else:
#         print("[INFO] No Excel overlay requested")

# # -------------------- Plot: points + fixed-length arrows (no connecting lines) --------------------
# fig, ax = plt.subplots(figsize=(12,10))
# colors = ['green','orange','magenta','cyan','brown','olive','purple','teal']
# for i, sd in enumerate(scenes_data):
#     xs = sd['xs']; ys = sd['ys']; yaws = sd['yaws']
#     color = colors[i % len(colors)]
#     # scatter points
#     ax.scatter(xs, ys, s=40, color=color, edgecolors='k', label=f'scene {sd["scene_index"]} pts')
#     # arrows (fixed length)
#     u = np.cos(yaws) * ARROW_LEN
#     v = np.sin(yaws) * ARROW_LEN
#     ax.quiver(xs, ys, u, v, angles='xy', scale_units='xy', scale=1, color=color, width=0.006)

# # excel overlay (if present)
# if excel_xs.size > 0:
#     ax.scatter(excel_xs, excel_ys, s=36, color='red', edgecolors='k', label='excel ego pts')
#     eu = np.cos(excel_yaws) * ARROW_LEN
#     ev = np.sin(excel_yaws) * ARROW_LEN
#     ax.quiver(excel_xs, excel_ys, eu, ev, angles='xy', scale_units='xy', scale=1, color='red', width=0.006)

# ax.set_aspect('equal', 'box')
# ax.set_xlabel('x (m)')
# ax.set_ylabel('y (m)')
# ax.set_title(f'NuScenes scenes {valid_scene_indices} sample every {SAMPLE_INTERVAL_SEC}s (arrows len={ARROW_LEN} m)')
# ax.legend(loc='best')
# ax.grid(True, linestyle=':', alpha=0.6)
# plt.tight_layout()
# plt.savefig(OUTPUT_PNG, dpi=200)
# print(f"[SAVED] {OUTPUT_PNG}")
# plt.show()


# (상단 코드는 모두 동일)

# -------------------- USER SETTINGS --------------------
NUSCENES_DATAROOT = '/home/hj/STRIVE/data/nuscenes/trainval'
NUSCENES_VERSION = 'v1.0-trainval'
LOCATION = 'boston-seaport'
SCENE_SELECTION_INDICES = [36,37,38,39,41,42,43]
SAMPLE_INTERVAL_SEC = 0.5
ARROW_LEN = 3.0
OUTPUT_PNG = 'nuscene_selected_scenes_fixed_time.png'
EXCEL_PATH = '/home/hj/Carla_HB/script/racing-scenarios/tick_log_20250924_2346/driving_data_scenario_00015.xlsx'

########## [수정] 움직이는 차량을 구분하기 위한 속도 임계값 (m/s) ##########
# 1.0 m/s = 3.6 km/h. 이 속도보다 빠른 차량만 '움직이는 차'로 간주합니다.
SPEED_THRESHOLD_MS = 1.0
#########################################################################

# (중략...)

# -------------------- extract samples and calculate speeds --------------------
scenes_data = []
for sel_idx in valid_scene_indices:
    scene = matching_scenes[sel_idx]
    print(f"\n[INFO] Processing scene index {sel_idx}, token={scene['token']}")
    sample_token = scene['first_sample_token']

    last_picked_t = None
    xs, ys, yaws, times = [], [], [], []
    
    last_vehicle_state = {} 
    vehicle_speeds = {}

    while sample_token:
        sample = nusc.get('sample', sample_token)
        sample_timestamp_sec = float(sample['timestamp']) / 1e6

        # (EGO 차량 처리 부분은 동일)
        sd_token = sample['data'].get('LIDAR_TOP')
        if sd_token:
            sd = nusc.get('sample_data', sd_token)
            t_sec = float(sd['timestamp']) / 1e6
            pose = nusc.get('ego_pose', sd['ego_pose_token'])
            tx, ty = pose['translation'][0], pose['translation'][1]

            if last_picked_t is None or (t_sec - last_picked_t) >= (SAMPLE_INTERVAL_SEC - 1e-6):
                yaw = yaw_from_nuscenes_rotation(pose['rotation'])
                xs.append(float(tx)); ys.append(float(ty)); yaws.append(float(yaw)); times.append(float(t_sec))
                last_picked_t = t_sec
        
        # --- OTHER VEHICLES PROCESSING ---
        for ann_token in sample['anns']:
            ann = nusc.get('sample_annotation', ann_token)
            
            if 'vehicle.car' in ann['category_name']:
                instance_token = ann['instance_token']
                current_translation = ann['translation']

                if instance_token in last_vehicle_state:
                    prev_state = last_vehicle_state[instance_token]
                    delta_time = sample_timestamp_sec - prev_state['timestamp']
                    delta_dist = np.linalg.norm(np.array(current_translation) - np.array(prev_state['translation']))
                    
                    if delta_time > 1e-6:
                        speed_ms = delta_dist / delta_time
                        
                        ########## [수정] 계산된 속도가 임계값보다 클 때만 저장 ##########
                        if speed_ms > SPEED_THRESHOLD_MS:
                            vehicle_speeds.setdefault(instance_token, []).append(speed_ms)
                        ################################################################

                last_vehicle_state[instance_token] = {
                    'translation': current_translation,
                    'timestamp': sample_timestamp_sec
                }

        sample_token = sample['next']
    
    print(f"  picked ego samples: {len(xs)}")

    # (EGO 차량 속도 계산 부분은 동일)
    ego_avg_speed_kmh = 0.0
    if len(xs) > 1:
        # ... (생략)
        total_time_sec = times[-1] - times[0]
        if total_time_sec > 0:
            ego_avg_speed_kmh = (np.sum(np.sqrt(np.diff(xs)**2 + np.diff(ys)**2)) / total_time_sec) * 3.6
    print(f"  -> Average speed of EGO vehicle: {ego_avg_speed_kmh:.2f} km/h")

    # --- OTHER vehicles average speed calculation ---
    scene_avg_speeds_ms = []
    for instance_token, speeds in vehicle_speeds.items():
        if speeds:
            avg_speed_for_instance = np.mean(speeds)
            scene_avg_speeds_ms.append(avg_speed_for_instance)
    
    if scene_avg_speeds_ms:
        overall_avg_other_vehicles_ms = np.mean(scene_avg_speeds_ms)
        overall_avg_other_vehicles_kmh = overall_avg_other_vehicles_ms * 3.6
        # [수정] '움직이는' 차량임을 명시
        print(f"  -> Average speed of MOVING other vehicles: {overall_avg_other_vehicles_kmh:.2f} km/h ({len(scene_avg_speeds_ms)} vehicles tracked)")
    else:
        # [수정] 메시지 명확화
        print("  -> No other vehicles moving above the speed threshold were tracked.")

    scenes_data.append({'scene_index': sel_idx, 'scene_token': scene['token'], 'xs': np.array(xs), 'ys': np.array(ys), 'yaws': np.array(yaws), 'times': np.array(times)})

# (이하 플로팅 코드는 모두 동일)