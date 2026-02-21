import os
import glob
import pandas as pd
import matplotlib.pyplot as plt

def plot_scenarios(directory):
    # directory 내의 tracked_traj_*.xlsx 파일들을 이름순으로 정렬하여 읽기
    file_pattern = os.path.join(directory, "tracked_traj_*.xlsx")
    files = sorted(glob.glob(file_pattern))
    
    if not files:
        print("파일을 찾을 수 없습니다:", file_pattern)
        return
    
    # 5가지 시나리오에 사용할 색상 (필요에 따라 색상은 변경)
    colors = ['blue', 'green', 'red', 'cyan', 'magenta']
    
    plt.figure(figsize=(10,8))
    
    # 각 파일(시나리오)마다 플롯
    for i, file in enumerate(files):
        df = pd.read_excel(file, index_col=0)
        # 엑셀 파일의 인덱스는 타임스탭 (예: 0.50, 1.10, ...)로 가정
        ego_x = df['ego_x']
        ego_y = df['ego_y']
        sur_x = df['sur_x']
        sur_y = df['sur_y']
        is_col = df['is_col']
        
        col = colors[i % len(colors)]
        
        # Ego 경로: 네모 마커와 선
        plt.plot(ego_x, ego_y, marker='s', linestyle='-', color=col,
                 label=f"Scenario {i+1} Ego" if i < len(colors) else None)
        # Surrogate 경로: 세모 마커와 선
        plt.plot(sur_x, sur_y, marker='^', linestyle='-', color=col,
                 label=f"Scenario {i+1} Sur" if i < len(colors) else None)
        
        # is_col 값이 처음 1이 되는 시점 찾기 (첫 충돌 발생 시점)
        collision_rows = df[ df['is_col'] == 1 ]
        if not collision_rows.empty:
            # 첫번째 충돌 시점의 ego 좌표를 가져옴
            collision_time = collision_rows.index[0]
            collision_ego_x = df.loc[collision_time, 'ego_x']
            collision_ego_y = df.loc[collision_time, 'ego_y']
            plt.plot(collision_ego_x, collision_ego_y, marker='*', markersize=12, 
                     linestyle='None', color=col,
                     label=f"Scenario {i+1} Collision" if i < len(colors) else None)
    
    plt.xlabel("Ego X")
    plt.ylabel("Ego Y")
    plt.title("Trajectories of Ego and Surrogate (5 Scenarios)")
    plt.legend()
    plt.grid(True)
    plt.show()


# 사용 예시:
directory = "/home/hj/Carla_HB/script/tracked_traj/20250215_0051"
plot_scenarios(directory)
