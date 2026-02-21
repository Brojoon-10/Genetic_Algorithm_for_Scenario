

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.patches import Patch
from matplotlib.font_manager import FontProperties

set_names = [
    "SET1 (10-15)",
    "SET2 (15-20)",
    "SET3 (20-25)",
    "SET4 (25-30)",
    "RANDOM"
]
ratios = [
    14 / 100,    # SET1
    8  / 100,    # SET2
    3  / 100,    # SET3
    2  / 100,    # SET4
    36 / 5000    # RANDOM
]

data = pd.DataFrame({
    "Dataset": set_names,
    "Ratio":   ratios
})

set_color    = (30/255, 105/255, 167/255)   
random_color = (133/255, 173/255, 63/255)  
palette = [set_color] * 4 + [random_color]

sns.set(rc={"figure.figsize": (8.5, 5)})
sns.set_style("white")
plt.rcParams["lines.linewidth"] = 4.0

fig, ax = plt.subplots()
sns.barplot(
    x="Ratio", 
    y="Dataset", 
    data=data, 
    palette=palette, 
    ax=ax
)
ax.set_xlim(0, data["Ratio"].max()*1.20)

ax.set_xlabel("Generation Ratio", fontsize=18, fontweight="bold")
ax.set_ylabel("")  
ax.tick_params(axis="x", labelsize=14)
ax.tick_params(axis="y", labelsize=16)
ax.set_yticklabels(ax.get_yticklabels(), fontweight="bold")

for spine in ax.spines.values():
    spine.set_edgecolor("lightgray")
    spine.set_linewidth(1)

for bar in ax.patches:
    width = bar.get_width()
    ax.text(
        width + 0.005,
        bar.get_y() + bar.get_height() * 0.5,
        f"{width:.2%}",
        ha="left",
        va="center",
        fontsize=12,
        fontweight="bold"
    )

plt.tight_layout()
plt.show()
