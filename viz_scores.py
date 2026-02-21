#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import os
import glob
import pickle
import matplotlib.pyplot as plt

RESULTS_DIR = "/home/hj/Carla_HB/script/tracked_traj/adv_results_20251015_0359"

def minmax_norm(vals):
    if not vals:
        return []
    vmin, vmax = min(vals), max(vals)
    if vmax == vmin:
        return [0.5 for _ in vals]
    return [(v - vmin) / (vmax - vmin) for v in vals]

def load_overall_scores():
    files = sorted(glob.glob(os.path.join(RESULTS_DIR, "overall_score_*.pkl")))
    data = []
    for f in files:
        idx = int(os.path.splitext(os.path.basename(f))[0].split("_")[-1])
        with open(f, "rb") as fh:
            scores = pickle.load(fh)
        final = scores.get("final_score", None)
        if final is not None:
            data.append((idx, float(final)))
    return sorted(data, key=lambda t: t[0])

def plot_overall_scores(data, normalize=False):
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

    plt.figure()
    plt.plot(xs, ys, marker="o")
    plt.xlabel("Scenario Number")
    plt.ylabel("Overall_Score")
    plt.title("Overall Scores by Scenario")
    plt.grid(True, alpha=0.3)
    plt.ylim(0, 1)
    plt.show()

def load_running_scores():
    files = sorted(glob.glob(os.path.join(RESULTS_DIR, "running_scores_*.pkl")))
    series = []
    for f in files:
        idx = int(os.path.splitext(os.path.basename(f))[0].split("_")[-1])
        with open(f, "rb") as fh:
            entries = pickle.load(fh)
        pairs = []
        for entry in entries if isinstance(entries, list) else []:
            t = entry.get("time", None)
            sc = entry.get("scores", {})
            if t is not None and isinstance(sc, dict) and "final_score" in sc:
                pairs.append((float(t), float(sc["final_score"])))
        pairs.sort(key=lambda x: x[0])
        if pairs:
            series.append((idx, pairs))
    return sorted(series, key=lambda x: x[0])

def plot_running_scores(series, normalize=False):
    all_vals = [v for _, pairs in series for _, v in pairs]
    vmin, vmax = (min(all_vals), max(all_vals)) if all_vals else (0, 1)
    plt.figure()
    for idx, pairs in series:
        ts = [t for t, _ in pairs]
        ys = [v for _, v in pairs]
        print(f"=== Running Scores for Scenario {idx} (raw) ===")
        for t, v in zip(ts, ys):
            print(f"  time={t:.2f}, final_score={v}")
        if normalize and vmax > vmin:
            ys = [(v - vmin) / (vmax - vmin) for v in ys]
            print(f"=== Running Scores for Scenario {idx} (normalized) ===")
            for t, v in zip(ts, ys):
                print(f"  time={t:.2f}, normalized={v}")
        plt.plot(ts, ys, label=f"Scene {idx}")
    plt.xlabel("elapsed_time (s)")
    plt.ylabel("Overall_Score")
    plt.title("Running Scores by Scenario")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.ylim(0, 1)
    plt.show()

if __name__ == "__main__":
    overall = load_overall_scores()
    # plot_overall_scores(overall, normalize=True)
    plot_overall_scores(overall, normalize=False)


    running = load_running_scores()
    # plot_running_scores(running, normalize=True)
    plot_running_scores(running, normalize=False)