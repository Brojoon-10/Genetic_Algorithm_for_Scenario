import os
import json
import glob
import re
import math
import pandas as pd

# --- 설정: 사용자의 환경에 맞게 경로를 수정하세요 ---
INIT_DATA_DIR = '/home/hj/Carla_HB/script/racing-scenarios/adv_input_data_for_gen_and_replay_600'
JSON_SCENARIO_DIR = '/home/hj/Carla_HB/script/adv_scenario/trans_500'
DISTANCE_THRESHOLD = 0.2  # ✨ 1단계 후보군을 찾기 위한 거리 임계값 (이 값을 조절하세요)
# ----------------------------------------------------

def get_scenario_number(filename):
    """파일 이름에서 숫자(시나리오 번호)를 추출합니다."""
    numbers = re.findall(r'\d+', os.path.basename(filename))
    return numbers[0] if numbers else None

def calculate_distance(p1, p2):
    """두 점 (x1, y1)과 (x2, y2) 사이의 유클리드 거리를 계산합니다."""
    return math.sqrt((p2[0] - p1[0])**2 + (p2[1] - p1[1])**2)

def load_init_coordinates(directory):
    """
    init_scenario_info_* 파일들을 읽어 ego와 sur 차량의 첫 데이터 좌표를 딕셔너리로 반환합니다.
    """
    init_coords = {}
    file_pattern = os.path.join(directory, 'init_scenario_info_*')
    
    print(f"'{directory}'에서 init 파일들을 로딩 중...")
    
    for filepath in glob.glob(file_pattern):
        scenario_num = get_scenario_number(filepath)
        if not scenario_num:
            continue
            
        try:
            ego_x, ego_y, sur_x, sur_y = None, None, None, None
            if filepath.endswith('.xlsx'):
                df = pd.read_excel(filepath, header=None, engine='openpyxl')
                if df.empty:
                    continue
                
                try:
                    float(df.iloc[0, 0])
                    data_row_index = 0
                except (ValueError, TypeError):
                    data_row_index = 1
                
                if len(df) > data_row_index and len(df.columns) >= 6:
                    ego_x = float(df.iloc[data_row_index, 0])
                    ego_y = float(df.iloc[data_row_index, 1])
                    sur_x = float(df.iloc[data_row_index, 4])
                    sur_y = float(df.iloc[data_row_index, 5])
                    
            else: # 텍스트 파일 처리
                with open(filepath, 'r', encoding='utf-8', errors='ignore') as f:
                    first_line = f.readline().strip()
                    parts = re.split(r'[,\s]+', first_line)
                    try:
                        float(parts[0])
                    except (ValueError, IndexError):
                        second_line = f.readline().strip()
                        if second_line:
                            parts = re.split(r'[,\s]+', second_line)

                    if len(parts) >= 6:
                        ego_x, ego_y = float(parts[0]), float(parts[1])
                        sur_x, sur_y = float(parts[4]), float(parts[5])

            if all(v is not None for v in [ego_x, ego_y, sur_x, sur_y]):
                init_coords[scenario_num] = ((ego_x, ego_y), (sur_x, sur_y))

        except Exception as e:
            print(f"에러: {os.path.basename(filepath)} 파일을 처리하는 중 오류 발생 - {e}")
            
    print(f"총 {len(init_coords)}개의 init 좌표를 로딩했습니다.\n")
    return init_coords

# ✨✨✨ 핵심 로직이 수정된 함수 ✨✨✨
def find_best_match_by_number(json_file_path, init_coordinates, distance_threshold):
    """
    1. 거리 임계값 내의 후보들을 모두 찾고,
    2. 그 후보들 중 JSON 파일 번호와 가장 가까운 번호를 가진 시나리오를 선택합니다.
    """
    try:
        json_scenario_num_str = get_scenario_number(json_file_path)
        if not json_scenario_num_str:
            return None
        json_scenario_num = int(json_scenario_num_str)

        with open(json_file_path, 'r') as f:
            data = json.load(f)
        
        past_data = data.get('past')
        if not past_data or len(past_data) < 2 or not past_data[0][0] or not past_data[1][0]:
            return None
        
        json_point1 = (past_data[0][0][0], past_data[0][0][1])
        json_point2 = (past_data[1][0][0], past_data[1][0][1])
        
        # 1. 거리 임계값(threshold) 내의 모든 후보 찾기
        candidates = []
        for scenario_num_str, init_points in init_coordinates.items():
            init_point1, init_point2 = init_points
            total_dist = calculate_distance(json_point1, init_point1) + calculate_distance(json_point2, init_point2)
            
            if total_dist <= distance_threshold:
                candidates.append((scenario_num_str, total_dist))

        # 후보가 없으면 매칭 실패
        if not candidates:
            return None

        # 2. 후보들 중 JSON 번호와 가장 가까운 번호 찾기
        best_match_num_str = None
        min_number_diff = float('inf')

        for candidate_num_str, _ in candidates:
            candidate_num = int(candidate_num_str)
            number_diff = abs(candidate_num - json_scenario_num)

            if number_diff < min_number_diff:
                min_number_diff = number_diff
                best_match_num_str = candidate_num_str
        
        return best_match_num_str

    except (json.JSONDecodeError, KeyError, IndexError) as e:
        print(f"에러: {os.path.basename(json_file_path)} 파일을 파싱하는 중 오류 발생 - {e}")
        return None


if __name__ == "__main__":
    init_coords_map = load_init_coordinates(INIT_DATA_DIR)
    
    if not init_coords_map:
        print("init 좌표를 하나도 로드하지 못했습니다. 스크립트를 종료합니다.")
        exit()
        
    json_file_pattern = os.path.join(JSON_SCENARIO_DIR, 'scene_*.json')
    json_files = sorted(glob.glob(json_file_pattern))

    if not json_files:
        print(f"'{JSON_SCENARIO_DIR}'에서 scene_*.json 파일을 찾을 수 없습니다.")
        exit()

    print("매칭 작업 진행 중 (임계값 기반 후보 선정 후 번호 비교)...")
    
    matched_scenario_numbers = []

    for json_path in json_files:
        # ✨ 수정된 함수 호출
        best_match_num = find_best_match_by_number(json_path, init_coords_map, DISTANCE_THRESHOLD)
        
        if best_match_num:
            matched_scenario_numbers.append(int(best_match_num))
        else:
            json_filename = os.path.basename(json_path)
            print(f"  -> 경고: {json_filename}에 대한 매칭 후보를 찾지 못했습니다. (임계값: {DISTANCE_THRESHOLD})")

    # 최종 결과 출력
    print("\n" + "="*40)
    print("최종 매칭된 시나리오 번호 리스트 (번호 우선)")
    print("="*40)
    print(matched_scenario_numbers)