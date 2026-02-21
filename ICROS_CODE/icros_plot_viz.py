# import pandas as pd
# import matplotlib.pyplot as plt
# import seaborn as sns
# from matplotlib.patches import Patch

# # RGB 색상 리스트 (0~255 범위를 0~1로 변환)
# custom_palette = {
#     "Predicted Collision": (133/255, 173/255, 63/255),   # 연두색
#     "Unpredicted Collision": (65/255, 76/255, 89/255),  # 회색 계열
#     "Collision Avoidance": (30/255, 105/255, 167/255)  # 파란색
# }

# set_1, set_2, set_3, set_4 = 'SET - 1', 'SET - 2', 'SET - 3', 'SET - 4'
# type_1, type_2, type_3 = 'Predicted Collision', 'Unpredicted Collision', 'Collision Avoidance'

# # 데이터 생성
# data = pd.DataFrame({
#     " " : [set_1, set_1, set_1, set_2, set_2, set_2, set_3, set_3, set_3, set_4, set_4, set_4],
#     "Type" : [type_1, type_2, type_3, type_1, type_2, type_3, type_1, type_2, type_3, type_1, type_2, type_3],
#     "Count" : [22, 3, 45, 6, 2, 32, 0.3, 0.3, 15, 0.3, 0.3, 10]
# })

# # 그래프 스타일 설정
# sns.set(rc={"figure.figsize": (8,5)})
# plt.rcParams['lines.linewidth'] = 4.0
# plt.rcParams['boxplot.flierprops.markersize'] = 10
# sns.set_style("white")

# # 서브플롯 생성
# fig, (ax1, ax2) = plt.subplots(ncols=2, nrows=1, sharey=True, figsize=(8, 5), gridspec_kw={'width_ratios': [5, 3]})

# # RGB 색상 적용 (hue_order를 사용하여 범례와 그래프 색상 순서 일치)
# sns.barplot(x="Count", y=" ", hue="Type", data=data, palette=custom_palette, hue_order=["Predicted Collision", "Unpredicted Collision", "Collision Avoidance"], ax=ax1)
# sns.barplot(x="Count", y=" ", hue="Type", data=data, palette=custom_palette, hue_order=["Predicted Collision", "Unpredicted Collision", "Collision Avoidance"], ax=ax2)

# # 눈금 및 레이블 설정
# ax1.tick_params(axis='x', labelsize=10)
# ax2.tick_params(axis='x', labelsize=10)
# ax1.tick_params(axis='y', labelsize=11)
# ax2.tick_params(axis='y', labelsize=11)

# ax1.set_yticklabels(ax1.get_yticklabels(), fontweight='medium')

# ax1.set_xlim(0, 25) 
# ax2.set_xlim(35, 45)

# ax1.set_xticks([0, 5, 10, 15, 20, 25])
# ax2.set_xticks([35, 45, 55])

# ax1.set_xlabel("")
# ax2.set_xlabel("")

# # 테두리 설정
# for spine in ax1.spines.values():
#     spine.set_edgecolor('lightgray')
#     spine.set_linewidth(1)
# for spine in ax2.spines.values():
#     spine.set_edgecolor('lightgray')
#     spine.set_linewidth(1)

# # 불필요한 축선 제거
# ax1.spines['right'].set_visible(False)
# ax2.spines['left'].set_visible(False)

# # X축 레이블 추가
# fig.text(0.50, 0.02, "Count", ha='center', fontsize=13, fontweight='medium')
# ax1.get_yaxis().set_visible(True)

# # 자동 생성된 범례 제거
# ax1.get_legend().remove()
# ax2.get_legend().remove()

# # 중간 생략 효과 추가
# d = 0.7
# kwargs = dict(marker=[(-d, -1), (d, 1)], markersize=10, linestyle="none", color='lightgray', clip_on=False)
# ax1.plot([1, 1], [0, 1], transform=ax1.transAxes, **kwargs)
# ax2.plot([0, 0], [0, 1], transform=ax2.transAxes, **kwargs)

# # RGB 값을 반영한 범례 추가
# legend_elements = [
#     Patch(facecolor=custom_palette["Predicted Collision"], label="Predicted Collision"),   # 연두색
#     Patch(facecolor=custom_palette["Unpredicted Collision"], label="Unpredicted Collision"),  # 회색 계열
#     Patch(facecolor=custom_palette["Collision Avoidance"], label="Collision Avoidance")    # 파란색
# ]
# # fig.legend(handles=legend_elements, loc="lower center", bbox_to_anchor=(0.78, 0.165), ncol=1, fontsize="small")
# # fig.legend(handles=legend_elements, loc="lower center", bbox_to_anchor=(0.767, 0.112), ncol=1, fontsize="small")
# fig.legend(handles=legend_elements, loc="lower center", bbox_to_anchor=(0.74, 0.112), ncol=1, fontsize="medium")

# plt.show()


import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.patches import Patch
from matplotlib.font_manager import FontProperties


# RGB 색상 리스트 (0~255 범위를 0~1로 변환)
custom_palette = {
    "Predicted Collision": (133/255, 173/255, 63/255),   # 연두색
    "Unpredicted Collision": (65/255, 76/255, 89/255),   # 회색 계열
    "Collision Avoidance": (30/255, 105/255, 167/255)    # 파란색
}

set_1, set_2, set_3, set_4 = 'Set 1', 'Set 2', 'Set 3', 'Set 4'
type_1, type_2, type_3 = 'Predicted Collision', 'Unpredicted Collision', 'Collision Avoidance'

# 데이터 생성
data = pd.DataFrame({
    " " : [set_1, set_1, set_1, set_2, set_2, set_2, set_3, set_3, set_3, set_4, set_4, set_4],
    "Type" : [type_1, type_2, type_3, type_1, type_2, type_3, type_1, type_2, type_3, type_1, type_2, type_3],
    "Count" : [22, 3, 45, 6, 2, 32, 0.3, 0.3, 15, 0.3, 0.3, 10]
})

# 그래프 스타일 설정
sns.set(rc={"figure.figsize": (8,5)})
plt.rcParams['lines.linewidth'] = 4.0
plt.rcParams['boxplot.flierprops.markersize'] = 10
sns.set_style("white")

# 하나의 축으로 그래프 그리기
fig, ax = plt.subplots(figsize=(8, 5))

# 바 그래프 생성
sns.barplot(x="Count", y=" ", hue="Type", data=data,
            palette=custom_palette,
            hue_order=["Predicted Collision", "Unpredicted Collision", "Collision Avoidance"],
            ax=ax)

# 눈금 및 레이블 설정
ax.tick_params(axis='x', labelsize=14)
ax.tick_params(axis='y', labelsize=18)
ax.set_yticklabels(ax.get_yticklabels(), fontweight='bold')
ax.set_xlabel("Count", fontsize=18, fontweight='bold')

# 테두리 색상 설정
for spine in ax.spines.values():
    spine.set_edgecolor('lightgray')
    spine.set_linewidth(1)

# 범례 설정

bold_font = FontProperties(weight='bold', size='large')
legend_elements = [
    Patch(facecolor=custom_palette["Predicted Collision"], label="Predicted Collision"),
    Patch(facecolor=custom_palette["Unpredicted Collision"], label="Unpredicted Collision"),
    Patch(facecolor=custom_palette["Collision Avoidance"], label="Collision Avoidance")
]
# ax.legend(handles=legend_elements, loc="lower right", prop=bold_font)
ax.legend(handles=legend_elements, loc="lower right", fontsize='large')


plt.tight_layout()
plt.show()
