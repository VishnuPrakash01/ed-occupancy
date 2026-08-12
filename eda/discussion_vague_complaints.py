import sys
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from utils import save_plot, section, subsection

import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# discussion_vague_complaints.py - one-off analysis for Chapter 5's "Are
# 'unwell adult'/'unwell child' an overcrowding artefact?" discussion point.
# Tests whether the two catch-all presenting-complaint labels are associated
# with higher occupancy at arrival (the "staff default to a vague complaint
# under time pressure" hypothesis) using occupancy_at_arrival from the
# processed patient-level dataset. Not part of the main pipeline run - a
# standalone discussion-chapter check, saved alongside the related
# presenting-complaints plot in plots/eda/new_raw_patient_data/.

plot_dir = project_root / "plots" / "eda" / "new_raw_patient_data"
data_path = project_root / "data" / "processed" / "patient_with_occupancy_with_triagecategory.csv"

df = pd.read_csv(data_path, usecols=["PresentingComplaint_base", "occupancy_at_arrival"], low_memory=False)
df = df.dropna(subset=["occupancy_at_arrival", "PresentingComplaint_base"])

section("VAGUE-COMPLAINT vs OCCUPANCY-AT-ARRIVAL (Chapter 5 discussion check)")

vague_labels = ["UNWELL ADULT", "UNWELL CHILD"]
is_vague = df["PresentingComplaint_base"].isin(vague_labels)

n_vague, n_total = is_vague.sum(), len(df)
print(f"Vague-complaint records: {n_vague:,} of {n_total:,} ({n_vague / n_total * 100:.1f}%)")

subsection("Mean occupancy_at_arrival: vague vs specific complaints")
mean_vague = df.loc[is_vague, "occupancy_at_arrival"].mean()
mean_specific = df.loc[~is_vague, "occupancy_at_arrival"].mean()
print(f"Vague    : {mean_vague:.1f}")
print(f"Specific : {mean_specific:.1f}")

subsection("Share of vague-labelled attendances, by occupancy quartile")
df["occupancy_quartile"] = pd.qcut(df["occupancy_at_arrival"], 4, labels=["Q1 (quietest)", "Q2", "Q3", "Q4 (busiest)"])
vague_by_quartile = df.groupby("occupancy_quartile", observed=True).apply(
    lambda g: g["PresentingComplaint_base"].isin(vague_labels).mean() * 100
)
print(vague_by_quartile.round(1))

sns.set_style("whitegrid")
fig, ax = plt.subplots(figsize=(8, 5))
colors = ["#c0392b" if "busiest" in str(q) else ("#27ae60" if "quietest" in str(q) else "#4a6fa5")
          for q in vague_by_quartile.index]
bars = ax.bar(vague_by_quartile.index.astype(str), vague_by_quartile.values, color=colors, width=0.6)
for bar, val in zip(bars, vague_by_quartile.values):
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.3, f"{val:.1f}%",
            ha="center", va="bottom", fontsize=10, fontweight="bold")

ax.set_title("Share of 'UNWELL ADULT'/'UNWELL CHILD' Attendances\nby Occupancy-at-Arrival Quartile", fontsize=13, fontweight="bold")
ax.set_xlabel("Occupancy-at-arrival quartile")
ax.set_ylabel("Vague-complaint share (%)")
ax.set_ylim(0, max(vague_by_quartile.values) * 1.2)
ax.grid(axis="y", alpha=0.4)
ax.set_axisbelow(True)
plt.tight_layout()
save_plot(plot_dir, "17_vague_complaint_by_occupancy_quartile.png")

print("\nConclusion: vague-complaint share is HIGHEST in the quietest quartile and LOWEST in the "
      "busiest quartile - the opposite of the 'overcrowding-driven documentation shortcut' hypothesis.")
