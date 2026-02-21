#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import os
import glob
import pickle
import matplotlib.pyplot as plt

# 사용자의 환경에 맞게 실제 데이터가 있는 디렉토리 경로로 수정해주세요.
RESULTS_DIR = "/home/hj/Carla_HB/script/tracked_traj/adv_trans_500_ego_pred_only_fail20251126_1425"

def minmax_norm(vals):
    """주어진 숫자 리스트를 최소-최대 정규화합니다."""
    if not vals:
        return []
    vmin, vmax = min(vals), max(vals)
    if vmax == vmin:
        return [0.5 for _ in vals]
    return [(v - vmin) / (vmax - vmin) for v in vals]

def load_overall_scores():
    """overall_score_*.pkl 파일들을 읽어 (인덱스, 점수) 튜플 리스트로 반환합니다."""
    files = sorted(glob.glob(os.path.join(RESULTS_DIR, "overall_score_*.pkl")))
    if not files:
        print(f"경고: '{RESULTS_DIR}' 디렉토리에서 'overall_score_*.pkl' 파일을 찾을 수 없습니다.")
        return []
    data = []
    for f in files:
        try:
            idx = int(os.path.splitext(os.path.basename(f))[0].split("_")[-1])
            with open(f, "rb") as fh:
                scores = pickle.load(fh)
            final = scores.get("final_score", None)
            if final is not None:
                data.append((idx, float(final)))
        except (ValueError, IndexError) as e:
            print(f"파일 이름 형식이 잘못되었습니다: {f}. 이 파일은 건너뜁니다. 오류: {e}")
    return sorted(data, key=lambda t: t[0])

def plot_overall_scores(data, normalize=False):
    """ Figure 1: 점수 데이터를 시각화합니다. """
    if not data:
        print("시각화할 'overall scores' 데이터가 없습니다.")
        return

    xs = [idx for idx, _ in data]
    ys = [v for _, v in data]

    print("=== Overall Scores (raw) ===")
    for idx, v in zip(xs, ys):
        print(f"Scenario {idx}: final_score = {v}")

    if normalize:
        ys = minmax_norm(ys)
        print("=== Overall Scores (normalized) ===")
        for idx, v in zip(xs, ys):
            print(f"Scenario {idx}: normalized = {v}")

    scores_above_half = [(idx, v) for idx, v in zip(xs, ys) if v >= 0.5]
    scores_below_half = [(idx, v) for idx, v in zip(xs, ys) if v < 0.5]

    count_above = len(scores_above_half)
    mean_above = sum(v for _, v in scores_above_half) / count_above if count_above > 0 else 0
    count_below = len(scores_below_half)
    mean_below = sum(v for _, v in scores_below_half) / count_below if count_below > 0 else 0

    plt.figure(figsize=(10, 6))
    
    if scores_above_half:
        xs_above, ys_above = zip(*scores_above_half)
        label_above = rf"OVER 0.5 ( $\bf{{N :\ {count_above}}}$ || $\bf{{AVG :\ {mean_above:.3f}}}$ )"
        plt.scatter(xs_above, ys_above, color='green', label=label_above)
    
    if scores_below_half:
        xs_below, ys_below = zip(*scores_below_half)
        label_below = rf"UNDER 0.5 ( $\bf{{N :\ {count_below}}}$ || $\bf{{AVG:\ {mean_below:.3f}}}$ )"
        plt.scatter(xs_below, ys_below, color='red', label=label_below)



    plt.xlabel("Scenario Number")
    plt.ylabel("Overall_Score")
    plt.title("Overall Scores by Scenario")
    plt.grid(True, which='both', linestyle='--', linewidth=0.5)
    plt.ylim(0, 1)
    plt.legend(loc='lower left')
    plt.show()

# --- 아래에 새로운 기능 추가 ---

def load_scenario_lengths():
    """log_data_*.pkl 파일들을 읽어 각 시나리오의 최종 시간을 반환합니다."""
    files = sorted(glob.glob(os.path.join(RESULTS_DIR, "log_data_*.pkl")))
    if not files:
        print(f"경고: '{RESULTS_DIR}' 디렉토리에서 'log_data_*.pkl' 파일을 찾을 수 없습니다.")
        return []
    
    data = []
    for f in files:
        try:
            idx = int(os.path.splitext(os.path.basename(f))[0].split("_")[-1])
            with open(f, "rb") as fh:
                log_records = pickle.load(fh)
            
            # 로그 기록이 있고, 리스트 형태이며, 비어있지 않은지 확인
            if log_records and isinstance(log_records, list):
                last_record = log_records[-1] # 마지막 기록을 가져옴
                if 'current_game_time' in last_record:
                    final_time = float(last_record['current_game_time'])
                    data.append((idx, final_time))
    
        except (ValueError, IndexError) as e:
            print(f"파일 이름 형식이 잘못되었습니다: {f}. 이 파일은 건너뜁니다. 오류: {e}")
        except Exception as e:
            print(f"파일 처리 중 오류 발생 {f}: {e}")
            
    return sorted(data, key=lambda t: t[0])

def plot_scenario_lengths(data):
    """ Figure 2: 시나리오별 최종 시간을 점 분포로 시각화합니다. """
    if not data:
        print("시각화할 'scenario length' 데이터가 없습니다.")
        return
        
    xs = [idx for idx, _ in data]
    ys = [length for _, length in data]

    plt.figure(figsize=(10, 6))
    plt.scatter(xs, ys, label='Scenario Length')
    
    plt.xlabel("Scenario Number")
    plt.ylabel("Scenario Length (s)")
    plt.title("Scenario Length Distribution")
    plt.grid(True, which='both', linestyle='--', linewidth=0.5)
    # y축 범위를 0-13으로 설정하여 분포를 더 잘 보이게 합니다.
    plt.ylim(0, 13)
    plt.legend()
    plt.show()


if __name__ == "__main__":
    # Figure 1: Overall Scores 시각화
    overall_data = load_overall_scores()
    plot_overall_scores(overall_data, normalize=False)
    
    # Figure 2: Scenario Lengths 시각화
    length_data = load_scenario_lengths()
    plot_scenario_lengths(length_data)

