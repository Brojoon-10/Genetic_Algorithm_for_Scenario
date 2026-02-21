# # # import pandas as pd
# # # import matplotlib.pyplot as plt
# # # import seaborn as sns
# # # from matplotlib.patches import Patch

# # # # 데이터셋 정의
# # # data = pd.DataFrame({
# # #     "Scenario": [
# # #         "Cut-off from Left", "Cut-off from Right", 
# # #         "Merge from Left", "Merge from Right", 
# # #         "Sudden Braking", 
# # #         "Braking Cut-off from Left", "Braking Cut-off from Right"
# # #     ],
# # #     "Scenario Count": [4, 8, 3, 1, 11, 6, 0.1]
# # # })

# # # # 원하는 순서 지정
# # # desired_order = [
# # #     "Sudden Braking",
# # #     "Braking Cut-off from Left", "Braking Cut-off from Right",
# # #     "Cut-off from Left", "Cut-off from Right",
# # #     "Merge from Left", "Merge from Right"
# # # ]
# # # data["Scenario"] = pd.Categorical(data["Scenario"], categories=desired_order, ordered=True)
# # # data = data.sort_values("Scenario", ascending=False)

# # # # MultiIndex 문제 해결 (Categorical → 일반 문자열 변환)
# # # data["Scenario"] = data["Scenario"].astype(str)

# # # color_mapping = {
# # #     "L": (133/255, 173/255, 63/255),  
# # #     "R": (30/255, 105/255, 167/255) ,
# # #     "Sudden": (65/255, 76/255, 89/255)
# # # }

# # # # Scenario에 맞는 색상을 매핑하는 함수
# # # def assign_color(scenario):
# # #     if "Sudden" in scenario:
# # #         return color_mapping["Sudden"]
# # #     elif "L" in scenario:
# # #         return color_mapping["L"]
# # #     elif "R" in scenario:
# # #         return color_mapping["R"]

# # # # 오류 수정: apply 호출 전 문자열 변환
# # # data["Color"] = data["Scenario"].apply(assign_color)

# # # # 그래프 스타일 설정
# # # sns.set(rc={"figure.figsize": (9, 5)})
# # # plt.rcParams["lines.linewidth"] = 1.5
# # # sns.set_style("white")

# # # # 그래프 생성
# # # fig, ax = plt.subplots()

# # # # 막대 그래프 그리기 (색상 적용)
# # # ax.barh(data["Scenario"], data["Scenario Count"], 
# # #         color=data["Color"], height=0.5)

# # # # X축 레이블 설정
# # # ax.set_xlabel("Count", fontsize=14, fontweight="bold")

# # # # 눈금 설정
# # # ax.tick_params(axis="x", labelsize=14)
# # # ax.tick_params(axis="y", labelsize=14)
# # # # ax.set_yticklabels(ax.get_yticklabels(), fontweight='bold')

# # # # Y축 폰트 스타일 설정
# # # yticklabels = ax.get_yticklabels()
# # # ax.set_yticklabels(yticklabels, fontweight="bold")

# # # # 테두리 색상 설정
# # # for spine in ax.spines.values():
# # #     spine.set_edgecolor("lightgray")
# # #     spine.set_linewidth(1)

# # # # 범례 추가 (위에서 지정한 color_mapping을 사용하여 정확한 색상 반영)
# # # legend_elements = [
# # #     Patch(facecolor=color_mapping["L"], label="Left (L)"),   
# # #     Patch(facecolor=color_mapping["R"], label="Right (R)"), 
# # #     Patch(facecolor=color_mapping["Sudden"], label="Sudden Braking") 
# # # ]
# # # ax.legend(handles=legend_elements, loc="lower right", fontsize="large")

# # # plt.tight_layout()
# # # plt.show()


# # import pandas as pd
# # import matplotlib.pyplot as plt
# # import seaborn as sns
# # from matplotlib.patches import Patch

# # # 데이터셋 정의
# # data = pd.DataFrame({
# #     "Scenario": [
# #         "Cut-off from Left", "Cut-off from Right", 
# #         "Merge from Left", "Merge from Right", 
# #         "Sudden Braking", 
# #         "Braking Cut-off from Left", "Braking Cut-off from Right"
# #     ],
# #     "Scenario Count": [4, 8, 3, 1, 11, 6, 0.1]
# # })

# # # 원하는 순서 지정
# # desired_order = [
# #     "Sudden Braking",
# #     "Braking Cut-off from Left", "Braking Cut-off from Right",
# #     "Cut-off from Left", "Cut-off from Right",
# #     "Merge from Left", "Merge from Right"
# # ]
# # data["Scenario"] = pd.Categorical(data["Scenario"], categories=desired_order, ordered=True)
# # data = data.sort_values("Scenario", ascending=False)

# # # MultiIndex 문제 해결 (Categorical → 일반 문자열 변환)
# # data["Scenario"] = data["Scenario"].astype(str)

# # color_mapping = {
# #     "L": (133/255, 173/255, 63/255),  
# #     "R": (30/255, 105/255, 167/255) ,
# #     "Sudden": (65/255, 76/255, 89/255)
# # }

# # # Scenario에 맞는 색상을 매핑하는 함수
# # def assign_color(scenario):
# #     if "Sudden" in scenario:
# #         return color_mapping["Sudden"]
# #     elif "L" in scenario:
# #         return color_mapping["L"]
# #     elif "R" in scenario:
# #         return color_mapping["R"]

# # # 오류 수정: apply 호출 전 문자열 변환
# # data["Color"] = data["Scenario"].apply(assign_color)

# # # 그래프 스타일 설정
# # sns.set(rc={"figure.figsize": (9, 5)})
# # plt.rcParams["lines.linewidth"] = 1.5
# # sns.set_style("white")

# # # 그래프 생성
# # fig, ax = plt.subplots()

# # # 막대 그래프 그리기 (색상 적용)
# # ax.barh(data["Scenario"], data["Scenario Count"], 
# #         color=data["Color"], height=0.5)

# # # X축 레이블 설정
# # ax.set_xlabel("Count", fontsize=14, fontweight="bold")

# # # 눈금 설정
# # ax.tick_params(axis="x", labelsize=14)
# # ax.tick_params(axis="y", labelsize=14)
# # # ax.set_yticklabels(ax.get_yticklabels(), fontweight='bold')

# # # Y축 폰트 스타일 설정
# # yticklabels = ax.get_yticklabels()
# # ax.set_yticklabels(yticklabels, fontweight="bold")

# # # 테두리 색상 설정
# # for spine in ax.spines.values():
# #     spine.set_edgecolor("lightgray")
# #     spine.set_linewidth(1)

# # # 범례 추가 (위에서 지정한 color_mapping을 사용하여 정확한 색상 반영)
# # legend_elements = [
# #     Patch(facecolor=color_mapping["L"], label="Left (L)"),   
# #     Patch(facecolor=color_mapping["R"], label="Right (R)"), 
# #     Patch(facecolor=color_mapping["Sudden"], label="Sudden Braking") 
# # ]
# # ax.legend(handles=legend_elements, loc="lower right", fontsize="large")

# # plt.tight_layout()
# # plt.show()


# import pandas as pd
# import matplotlib.pyplot as plt
# from matplotlib.patches import Patch

# # ─────────────────────────────────────────────────────
# # 1) 예시 데이터 & 범주/방향 추출
# # ─────────────────────────────────────────────────────
# df = pd.DataFrame({
#     "Scenario": [
#         "Cut-off from Left", "Cut-off from Right", 
#         "Merge from Left", "Merge from Right", 
#         "Sudden Braking", 
#         "Braking Cut-off from Left", "Braking Cut-off from Right"
#     ],
#     "Count": [4, 8, 3, 1, 11, 6, 0.07]
# })

# def parse_scenario(s):
#     if s == "Sudden Braking":
#         return ("Sudden Braking", "Sudden")
#     elif "Braking Cut-off" in s:
#         return ("Braking Cut-off", "Left" if "Left" in s else "Right")
#     elif "Cut-off" in s:
#         return ("Cut-off", "Left" if "Left" in s else "Right")
#     elif "Merge" in s:
#         return ("Merge", "Left" if "Left" in s else "Right")
#     else:
#         return (s, None)

# df[["Category", "Direction"]] = df["Scenario"].apply(lambda x: pd.Series(parse_scenario(x)))

# # ─────────────────────────────────────────────────────
# # 2) 원하는 표시 순서와 y좌표 매핑
# #    (위에서부터 순서대로)
# # ─────────────────────────────────────────────────────
# cat_order = ["Sudden Braking", "Braking Cut-off", "Cut-off", "Merge"]
# # 맨 위부터 3,2,1,0처럼 내려오도록 y좌표 부여
# cat_positions = {
#     "Sudden Braking": 3,
#     "Braking Cut-off": 2,
#     "Cut-off": 1,
#     "Merge": 0
# }

# # ─────────────────────────────────────────────────────
# # 3) 방향별 색상 정의
# # ─────────────────────────────────────────────────────
# color_mapping = {
#     "Left":   (133/255, 173/255, 63/255),   # 연두색
#     "Right":  (30/255, 105/255, 167/255),  # 파란색
#     "Sudden": (65/255, 76/255, 89/255)     # 회색
# }

# # ─────────────────────────────────────────────────────
# # 4) 수동으로 막대 그리기
# #    - Left/Right가 2개면 y_center ± offset
# #    - Sudden처럼 1개면 y_center에 그대로
# # ─────────────────────────────────────────────────────
# fig, ax = plt.subplots(figsize=(8, 5))

# bar_height = 0.28
# offset = 0.15  # Left/Right 막대 간 세로 간격

# for cat in cat_order:
#     # 해당 범주의 데이터만 뽑기
#     subset = df[df["Category"] == cat]
#     y_center = cat_positions[cat]
    
#     # 방향별로 몇 개가 있는지 확인
#     directions = subset["Direction"].unique()
    
#     # 만약 Left/Right 2개라면, 위아래로 나눠 그리기
#     if len(directions) == 2:
#         # Left
#         left_val = subset.loc[subset["Direction"]=="Left", "Count"].values[0]
#         ax.barh(y_center + offset, left_val, height=bar_height, 
#                 color=color_mapping["Left"])
#         # Right
#         right_val = subset.loc[subset["Direction"]=="Right", "Count"].values[0]
#         ax.barh(y_center - offset, right_val, height=bar_height, 
#                 color=color_mapping["Right"])
    
#     # 만약 1개만 있다면(예: Sudden)
#     elif len(directions) == 1:
#         direction = directions[0]
#         count_val = subset["Count"].values[0]
#         ax.barh(y_center, count_val, height=bar_height, 
#                 color=color_mapping[direction])

# # ─────────────────────────────────────────────────────
# # 5) Y축 설정
# #    - y축 틱: [3,2,1,0]
# #    - 라벨: cat_order
# # ─────────────────────────────────────────────────────
# ax.set_yticks([cat_positions[c] for c in cat_order])
# ax.set_yticklabels(cat_order, fontweight="bold", fontsize=13)

# # X축 레이블
# ax.set_xlabel("Count", fontsize=18, fontweight="bold")
# ax.tick_params(axis='x', labelsize=14)

# # 테두리 색상
# for spine in ax.spines.values():
#     spine.set_edgecolor("lightgray")
#     spine.set_linewidth(1)

# # 범례
# legend_elements = [
#     Patch(facecolor=color_mapping["Left"],   label="Left"),
#     Patch(facecolor=color_mapping["Right"],  label="Right"),
#     Patch(facecolor=color_mapping["Sudden"], label="Sudden Braking")
# ]
# ax.legend(handles=legend_elements, loc="lower right", fontsize="large")

# plt.tight_layout()
# plt.show()


import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

# ─────────────────────────────────────────────────────
# 1) 예시 데이터 & 범주/방향 추출
# ─────────────────────────────────────────────────────
df = pd.DataFrame({
    "Scenario": [
        "Cut-off from Left", "Cut-off from Right", 
        "Merge from Left", "Merge from Right", 
        "Sudden Braking", 
        "Braking Cut-off from Left", "Braking Cut-off from Right"
    ],
    "Count": [4, 8, 3, 1, 11, 6, 0.07]
})

def parse_scenario(s):
    if s == "Sudden Braking":
        return ("Sudden Braking", "Sudden")
    elif "Braking Cut-off" in s:
        return ("Braking Cut-off", "Left" if "Left" in s else "Right")
    elif "Cut-off" in s:
        return ("Cut-off", "Left" if "Left" in s else "Right")
    elif "Merge" in s:
        return ("Merge", "Left" if "Left" in s else "Right")
    else:
        return (s, None)

df[["Category", "Direction"]] = df["Scenario"].apply(lambda x: pd.Series(parse_scenario(x)))

# ─────────────────────────────────────────────────────
# 2) 원하는 표시 순서와 y좌표 매핑
# ─────────────────────────────────────────────────────
cat_order = ["Sudden Braking", "Braking Cut-off", "Cut-off", "Merge"]
cat_positions = {
    "Sudden Braking": 3,
    "Braking Cut-off": 2,
    "Cut-off": 1,
    "Merge": 0
}

# ─────────────────────────────────────────────────────
# 3) 방향별 색상 정의
# ─────────────────────────────────────────────────────
color_mapping = {
    "Left":   (133/255, 173/255, 63/255),   # 연두색
    "Right":  (30/255, 105/255, 167/255),  # 파란색
    "Sudden": (65/255, 76/255, 89/255)     # 회색
}

# ─────────────────────────────────────────────────────
# 4) 수동으로 막대 그리기
# ─────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(8, 5))

bar_height = 0.28
offset = 0.15  # Left/Right 막대 간 세로 간격

for cat in cat_order:
    subset = df[df["Category"] == cat]
    y_center = cat_positions[cat]
    directions = subset["Direction"].unique()
    
    if len(directions) == 2:
        # Left 막대
        left_val = subset.loc[subset["Direction"]=="Left", "Count"].values[0]
        ax.barh(y_center + offset, left_val, height=bar_height, color=color_mapping["Left"])
        
        # Right 막대
        right_val = subset.loc[subset["Direction"]=="Right", "Count"].values[0]
        ax.barh(y_center - offset, right_val, height=bar_height, color=color_mapping["Right"])
    
    elif len(directions) == 1:
        direction = directions[0]
        count_val = subset["Count"].values[0]
        ax.barh(y_center, count_val, height=bar_height, color=color_mapping[direction])

# ─────────────────────────────────────────────────────
# 5) Y축 라벨 & 오른쪽 정렬
# ─────────────────────────────────────────────────────
ax.set_yticks([cat_positions[c] for c in cat_order])
custom_labels = ["Sudden\nBraking", "Braking\nCut-off", "Cut-off", "Merge"]
ax.set_yticklabels(custom_labels, fontweight="bold", fontsize=18)

# 레이블 오른쪽 정렬
for label in ax.get_yticklabels():
    label.set_horizontalalignment('center')  # 또는 label.set_ha('right')

# 라벨이 축과 너무 붙으면 pad 조절
ax.tick_params(axis='y', pad=50)

# X축 레이블
ax.set_xlabel("Count", fontsize=18, fontweight="bold")
ax.tick_params(axis='x', labelsize=14)

# 테두리 색상
for spine in ax.spines.values():
    spine.set_edgecolor("lightgray")
    spine.set_linewidth(1)

# 범례
legend_elements = [
    Patch(facecolor=color_mapping["Left"],   label="Left"),
    Patch(facecolor=color_mapping["Right"],  label="Right"),
    Patch(facecolor=color_mapping["Sudden"], label="Sudden Braking")
]
ax.legend(handles=legend_elements, loc="lower right", fontsize="large")

plt.tight_layout()
plt.show()
