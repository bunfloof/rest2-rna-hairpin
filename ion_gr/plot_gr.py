"""Plot sodium-phosphate g(r) and write contacts per frame to results/contacts_summary.csv."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
CONTACT_NM = 0.30 # first minimum of the Na-O distribution

SURFACE, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
BLUE, ORANGE = "#2a78d6", "#eb6834"
RAMP = ["#0d366b", "#1c5cab", "#2a78d6", "#5598e7", "#86b6ef"]
LADDER_SHOWN = [0, 3, 6, 9, 13]


def load(name, tag):
    meta = json.loads((HERE / "data" / f"{name}.json").read_text(encoding="utf-8"))
    hist = np.loadtxt(HERE / "results" / f"{name}_{tag}_hist.txt")
    gr = np.loadtxt(HERE / "results" / f"{name}_{tag}_gr.txt")
    frames = np.array(meta["frames_per_category"], float)
    r = hist[:, 0]
    with np.errstate(invalid="ignore", divide="ignore"):
        contacts = hist[r < CONTACT_NM, 1:].sum(axis=0) / frames
    return meta, r, gr[:, 1:], contacts, frames


def style(ax, title, subtitle):
    ax.set_facecolor(SURFACE)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    ax.grid(axis="y", color=GRID, linewidth=0.7)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, colors=MUTED, labelsize=9)
    ax.set_title(title, loc="left", fontsize=11, color=INK, fontweight="semibold", pad=22)
    ax.text(0, 1.03, subtitle, transform=ax.transAxes, fontsize=9, color=INK2)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tag", default="cpu", help="which result files to plot: cpu or gpu")
    parser.add_argument("--out", type=Path, default=HERE.parent / "figures" / "06_ion_phosphate_gr.png")
    args = parser.parse_args()
    plt.rcParams["font.family"] = ["Segoe UI", "DejaVu Sans"]

    ladder, r, g_ladder, c_ladder, _ = load("ladder_OP_NA", args.tag)
    _, _, _, c_window, _ = load("window_OP_NA", args.tag)
    lam = np.array([float(name.split()[1]) for name in ladder["category_names"]])

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(13, 4.3), facecolor=SURFACE,
                                        gridspec_kw={"width_ratios": [1.25, 1, 1], "wspace": 0.28})

    style(ax1, "Na⁺ around the phosphate oxygens", "pair distribution g(r), five of the 14 ladder levels")
    for colour, level in zip(RAMP, LADDER_SHOWN):
        ax1.plot(r, g_ladder[:, level], color=colour, linewidth=1.8, solid_capstyle="round",
                 label=f"λ = {lam[level]:.2f}" + (" (real system)" if level == 0 else ""))
    peak = int(np.argmax(g_ladder[:, 0]))
    ax1.annotate(f"{g_ladder[peak, 0]:.1f}", (r[peak], g_ladder[peak, 0]), xytext=(7, -3),
                 textcoords="offset points", fontsize=9, color=INK)
    ax1.annotate(f"{g_ladder[peak, -1]:.1f}", (r[peak], g_ladder[peak, -1]), xytext=(-9, -3),
                 textcoords="offset points", fontsize=9, color=INK, ha="right")
    ax1.text(0.262, 10.6, "ion touches\nthe oxygen", fontsize=8.5, color=INK2, ha="left", va="top")
    ax1.text(0.47, 4.4, "one water\nin between", fontsize=8.5, color=INK2, ha="center", va="bottom")
    ax1.set_xlim(0.15, 0.80)
    ax1.set_ylim(0, 15)
    ax1.set_xlabel("Na⁺–O distance r (nm)", fontsize=9.5, color=INK2)
    ax1.legend(frameon=False, fontsize=9, labelcolor=INK2, loc="upper right", handlelength=1.6)

    style(ax2, "Scaling strips ions off the RNA", f"Na⁺–O contacts per frame (closer than {CONTACT_NM:.2f} nm)")
    ax2.plot(lam, c_ladder, color=BLUE, linewidth=1.8, marker="o", markersize=6.5,
             markeredgecolor=SURFACE, markeredgewidth=1.4)
    ax2.annotate(f"{c_ladder[0]:.1f}", (lam[0], c_ladder[0]), xytext=(-4, 8), textcoords="offset points",
                 fontsize=9, color=INK, ha="right")
    ax2.annotate(f"{c_ladder[-1]:.1f}", (lam[-1], c_ladder[-1]), xytext=(4, -14), textcoords="offset points",
                 fontsize=9, color=INK)
    ax2.set_xlim(0.48, 1.03)
    ax2.set_ylim(0, 6.5)
    ax2.set_xlabel("solute scaling factor λ (1.0 = real system)", fontsize=9.5, color=INK2)

    style(ax3, "At λ = 1 the count is still drifting", "Na⁺–O contacts per frame, by 0.5 ns time window")
    x = np.arange(4)
    for k, (colour, name) in enumerate(((BLUE, "network 1"), (ORANGE, "network 2"))):
        y = c_window[4 * k:4 * k + 4]
        ax3.plot(x, y, color=colour, linewidth=1.8, marker="o", markersize=6.5,
                 markeredgecolor=SURFACE, markeredgewidth=1.4, label=name)
        ax3.annotate(f"{y[0]:.1f}", (x[0], y[0]), xytext=(-7, 0), textcoords="offset points",
                     fontsize=9, color=INK, ha="right", va="center")
        ax3.annotate(f"{y[-1]:.1f}", (x[-1], y[-1]), xytext=(7, 3 if k else -9), textcoords="offset points",
                     fontsize=9, color=INK)
    ax3.set_xticks(x, ["0–0.5", "0.5–1.0", "1.0–1.5", "1.5–2.0"])
    ax3.set_xlim(-0.45, 3.45)
    ax3.set_ylim(0, 6.5)
    ax3.set_xlabel("time since exchange started (ns)", fontsize=9.5, color=INK2)
    ax3.legend(frameon=False, fontsize=9, labelcolor=INK2, loc="lower left", handlelength=1.6)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=200, facecolor=SURFACE, bbox_inches="tight", pad_inches=0.25)
    print("wrote", args.out)

    table = HERE / "results" / "contacts_summary.csv"
    with table.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["data_set", "category", "frames", "first_peak_r_nm", "first_peak_g", "contacts_per_frame"])
        for name in ("ladder_OP_NA", "window_OP_NA", "state_OP_NA"):
            meta, rr, g, contacts, frames = load(name, args.tag)
            for c, label in enumerate(meta["category_names"]):
                if frames[c] == 0:
                    writer.writerow([name, label, 0, "", "", ""])
                    continue
                k = int(np.argmax(np.where(rr < CONTACT_NM, g[:, c], -1.0)))
                writer.writerow([name, label, int(frames[c]), f"{rr[k]:.3f}", f"{g[k, c]:.2f}", f"{contacts[c]:.2f}"])
    print("wrote", table)


if __name__ == "__main__":
    main()
