"""Generate publication-quality vector PDF figures for the FoveaYOLO manuscript.

All numerical values are exact verified experimental results from the workspace
and primary-source literature cited in paper_draft/FoveaYOLO_manuscript_v1.md.
"""

from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT_DIR = Path(__file__).resolve().parent.parent / "outputs" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Clean academic typography & publication styling
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "axes.labelweight": "bold",
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

# Colorblind-safe academic palette
C_NAVY = "#1B365D"
C_TEAL = "#008080"
C_BLUE = "#2B6CB0"
C_RED = "#C53030"
C_AMBER = "#D97706"
C_GREEN = "#2F855A"
C_SLATE = "#64748B"
C_LIGHT = "#F1F5F9"


def _box(ax, x, y, w, h, title, subtitle="", fc="#FFFFFF", ec=C_NAVY, lw=1.4, title_color="#0F172A", sub_color="#334155"):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.02,rounding_size=0.08",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=3,
    )
    ax.add_patch(patch)
    if subtitle:
        ax.text(x + w / 2, y + h * 0.65, title, ha="center", va="center",
                fontsize=8.6, fontweight="bold", color=title_color, zorder=4)
        ax.text(x + w / 2, y + h * 0.30, subtitle, ha="center", va="center",
                fontsize=7.3, color=sub_color, zorder=4, linespacing=1.18)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center",
                fontsize=8.6, fontweight="bold", color=title_color, zorder=4)


def _arrow(ax, x1, y1, x2, y2, color=C_NAVY, lw=1.5, rad=0.0, ls="-"):
    arr = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle="-|>,head_length=5.5,head_width=3.2",
        connectionstyle=f"arc3,rad={rad}",
        color=color, linewidth=lw, linestyle=ls, zorder=4,
    )
    ax.add_patch(arr)


def make_fig1_pipeline():
    """Fig. 1: FoveaYOLO end-to-end inference & matched-compute training pipeline."""
    fig, ax = plt.subplots(figsize=(13.2, 4.7))
    ax.set_xlim(0, 13.2)
    ax.set_ylim(0, 4.7)
    ax.axis("off")

    # Background bands
    inf_band = FancyBboxPatch((0.12, 2.05), 12.96, 2.48, boxstyle="round,pad=0.02,rounding_size=0.10",
                              facecolor="#F8FAFC", edgecolor="#CBD5E1", linewidth=1.0, zorder=1)
    trn_band = FancyBboxPatch((0.12, 0.14), 12.96, 1.70, boxstyle="round,pad=0.02,rounding_size=0.10",
                              facecolor="#FFFBEB", edgecolor="#FDE68A", linewidth=1.0, zorder=1)
    ax.add_patch(inf_band)
    ax.add_patch(trn_band)

    ax.text(0.30, 4.33, "A. Deployment Pipeline: Fixed-Budget Single-Backbone Self-Guided Foveated Zoom (Zero Auxiliary Router Parameters)",
            fontsize=9.2, fontweight="bold", color=C_NAVY, va="center", zorder=2)
    ax.text(0.30, 1.66, "B. Training-Time Alignment (Zero Extra Inference FLOPs / 1x 640px Training Compute & VRAM)",
            fontsize=9.2, fontweight="bold", color="#92400E", va="center", zorder=2)

    # Top row boxes
    y0, h0 = 2.45, 1.48
    _box(ax, 0.28, y0, 1.72, h0, "Native-HD Frame",
         "1920x1080 / 2000x1500\nPreserved in RAM\n(zero pre-loss)", fc="#EFF6FF", ec=C_BLUE)
    _box(ax, 2.34, y0, 1.88, h0, "Pass 1: Global Scan",
         "Letterbox 640x640\nSingle Detector M\n-> Detections D_0", fc="#FFFFFF", ec=C_NAVY)
    _box(ax, 4.56, y0, 2.04, h0, "Zero-Param Router",
         "32x32 Small/Uncertain Grid\nO(1) 2D Integral Top-K\nIoU Supp. <= 0.25", fc="#ECFDF5", ec=C_GREEN)
    _box(ax, 6.94, y0, 1.88, h0, "Native-HD Slicing",
         "Exact Budget K in {1,2}\nCrop frac alpha=0.45\nStatic [K, 3, S_c, S_c]", fc="#F0FDFA", ec=C_TEAL)
    _box(ax, 9.16, y0, 1.66, h0, "Pass 2: Packed",
         "Shared Backbone M\n1 Static Batch Call\n-> Crop Dets D_1..K", fc="#FFFFFF", ec=C_NAVY)
    _box(ax, 11.14, y0, 1.80, h0, "Cross-View Fusion",
         "Drop Internal-Edge\n& Oversize (>0.75) Boxes\nBatched NMS (0.55)", fc="#FEF2F2", ec=C_RED)

    # Top row arrows
    _arrow(ax, 2.00, y0 + h0 / 2, 2.34, y0 + h0 / 2, C_NAVY)
    _arrow(ax, 4.22, y0 + h0 / 2, 4.56, y0 + h0 / 2, C_NAVY)
    _arrow(ax, 6.60, y0 + h0 / 2, 6.94, y0 + h0 / 2, C_GREEN)
    _arrow(ax, 8.82, y0 + h0 / 2, 9.16, y0 + h0 / 2, C_TEAL)
    _arrow(ax, 10.82, y0 + h0 / 2, 11.14, y0 + h0 / 2, C_NAVY)

    # Clean orthogonal Native-HD bypass path (top) & Global skip path (bottom)
    # Top bypass: Native-HD Frame -> Native-HD Slicing
    ax.plot([1.14, 1.14, 7.88, 7.88], [y0 + h0, 4.10, 4.10, y0 + h0 + 0.04],
            color=C_BLUE, lw=1.35, ls="--", zorder=4)
    _arrow(ax, 7.88, 4.10, 7.88, y0 + h0, C_BLUE, lw=1.35)
    ax.text(4.52, 4.10, "  Raw un-downsampled pixels sliced directly at K selected windows  ",
            ha="center", va="center", fontsize=7.4, color=C_BLUE, style="italic",
            bbox=dict(boxstyle="round,pad=0.12", fc="#F8FAFC", ec="none"), zorder=5)

    # Bottom skip: Pass 1 Global Scan -> Cross-View Fusion
    ax.plot([3.28, 3.28, 12.04, 12.04], [y0, 2.21, 2.21, y0 - 0.04],
            color=C_SLATE, lw=1.35, ls="--", zorder=4)
    _arrow(ax, 12.04, 2.21, 12.04, y0, C_SLATE, lw=1.35)
    ax.text(7.68, 2.21, "  Global detections D_0 (medium & large context objects)  ",
            ha="center", va="center", fontsize=7.4, color=C_SLATE, style="italic",
            bbox=dict(boxstyle="round,pad=0.12", fc="#F8FAFC", ec="none"), zorder=5)

    # Bottom row boxes (Training)
    y1, h1 = 0.28, 1.18
    _box(ax, 0.28, y1, 6.18, h1, "1. Matched-Compute Dual-View Native-HD Training",
         "Interleave 6,471 global images + 6,471 dense native-HD crops (alpha=0.45, vis>=0.40) = 12,942 samples\n"
         "Train at 640x640 for E/2 epochs -> EXACT 1x views (647,100), 1x steps, 1x VRAM (5.24 GiB Small-P2)\n"
         "Cures scale-distribution shift (+7.99 mAP50 on dense_1280 & +3.57 on fovea_k2_640)",
         fc="#FFFFFF", ec=C_AMBER, title_color="#92400E")
    _box(ax, 6.74, y1, 6.20, h1, "2. Zero-Cost Sub-Stride Non-Uniform DFL (p = 1.8)",
         "Power-spaced bins b_i = 15 * (i/15)^1.8 -> packs 5 bins inside [0, 2] stride units (vs. 2 uniform)\n"
         "Interpolated CE loss during training; compiled directly into fixed dfl.conv.weight at deployment\n"
         "0 extra params, 0 extra FLOPs, 0 ms latency, 100% stock ONNX/TensorRT export (+1.53 <10px R50)",
         fc="#FFFFFF", ec=C_BLUE, title_color=C_NAVY)

    # Connecting training -> shared detector M
    _arrow(ax, 3.28, y1 + h1, 3.28, y0, C_AMBER, lw=1.3, ls=":")
    _arrow(ax, 9.99, y1 + h1, 9.99, y0, C_BLUE, lw=1.3, ls=":")

    fig.tight_layout(pad=0.2)
    fig.savefig(OUT_DIR / "fig1_foveayolo_pipeline.pdf", bbox_inches="tight")
    plt.close(fig)


def make_fig2_p2_illusion_and_tide():
    """Fig. 2: (a) Resolution Ceiling vs FoveaYOLO on VisDrone Small; (b) TIDE IoU 0.50 -> 0.75 error shift + Nyquist wall."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 4.4), gridspec_kw={"width_ratios": [1.18, 1.0]})

    # Panel (a): Absolute VisDrone-val mAP50 comparing 640px plateau vs FoveaYOLO
    labels = [
        "YOLOv8s @ 640 (100ep)",
        "YOLOv8s @ 640 (300ep)",
        "YOLOv8s-P2 @ 640 (100ep)",
        "YOLOv8s-P2 @ 640 (300ep)",
        "Drone-YOLO (s) @ 640",
        "YOLOv8s-P2 @ 1280 (100ep)",
        "FoveaYOLO-P3 (K=2, P2-free)",
        "FoveaYOLO-P2 (Single-pass 1280)",
        "FoveaYOLO-P2 (K=2, 640)",
    ]
    vals = [35.03, 38.85, 40.70, 44.01, 44.30, 42.73, 48.92, 50.72, 51.01]
    colors = ["#94A3B8", "#94A3B8", C_SLATE, C_SLATE, C_AMBER, "#64748B", C_TEAL, C_BLUE, C_NAVY]

    y = np.arange(len(labels))
    bars = ax1.barh(y, vals, color=colors, height=0.64, edgecolor="white", linewidth=0.8, zorder=3)
    ax1.axvline(44.30, color=C_RED, linestyle=":", linewidth=1.3, zorder=3)
    ax1.axvspan(43.8, 44.6, color="#FCA5A5", alpha=0.25, zorder=2, label="640px P2 saturation (~44.0–44.3%)")

    for bar, v in zip(bars, vals):
        ax1.text(v + 0.45, bar.get_y() + bar.get_height() / 2, f"{v:.2f}%",
                 va="center", ha="left", fontsize=8.2, fontweight="bold",
                 color=C_NAVY if v > 48 else "#334155")

    ax1.set_yticks(y)
    ax1.set_yticklabels(labels)
    ax1.set_xlim(28, 56.5)
    ax1.set_xlabel(r"VisDrone2019-DET Validation $\mathrm{mAP}_{50}$ (%)")
    ax1.set_title("(a) Breaking the 640px Resolution Ceiling (Small ~11M)")
    ax1.annotate("640px P2 + neck plug-ins\nplateau near ~44.3%",
                 xy=(44.30, 4.0), xytext=(46.2, 1.3),
                 arrowprops=dict(arrowstyle="->", color=C_RED, lw=1.1),
                 fontsize=7.6, fontweight="bold", color=C_RED,
                 bbox=dict(boxstyle="round,pad=0.25", fc="#FEF2F2", ec="#FECACA"))
    ax1.legend(loc="lower right", frameon=True, framealpha=0.95, fontsize=7.6)

    # Panel (b): TIDE Oracle dAP at IoU 0.50 vs 0.75
    err_types = ["Cls", "Loc", "Miss", "Bkg", "Both", "Dupe"]
    iou50 = [14.68, 4.49, 9.69, 1.75, 0.86, 0.49]
    iou75 = [4.58, 17.72, 6.36, 0.51, 0.64, 0.01]
    x = np.arange(len(err_types))
    w = 0.36
    b1 = ax2.bar(x - w / 2, iou50, w, label="IoU = 0.50 (AP 27.45%)", color=C_BLUE, zorder=3)
    b2 = ax2.bar(x + w / 2, iou75, w, label="IoU = 0.75 (AP 15.00%)", color=C_RED, zorder=3)

    for bar in b1:
        h = bar.get_height()
        if h >= 1.0:
            ax2.text(bar.get_x() + bar.get_width() / 2, h + 0.3, f"{h:.1f}", ha="center", va="bottom", fontsize=7.6, color=C_BLUE, fontweight="bold")
    for bar in b2:
        h = bar.get_height()
        if h >= 1.0:
            ax2.text(bar.get_x() + bar.get_width() / 2, h + 0.3, f"{h:.1f}", ha="center", va="bottom", fontsize=7.6, color=C_RED, fontweight="bold")

    ax2.set_xticks(x)
    ax2.set_xticklabels(err_types)
    ax2.set_ylim(0, 21.5)
    ax2.set_ylabel(r"TIDE Independent Oracle $\Delta\mathrm{AP}$ (pp)")
    ax2.set_title("(b) Error Shift (IoU 0.50 -> 0.75) & Nyquist Wall")
    ax2.legend(loc="upper right", frameon=True, framealpha=0.95)

    # Compact diagnostic inset box inside Panel (b)
    info = (
        "640x640 Nyquist Collapse (38,759 GT):\n"
        "• <4 px min-side: 36.6% (14,170 objs)\n"
        "• 4–8 px min-side: 36.1% (13,997 objs)\n"
        "• Resolvable R50->R75 cliff: -23.3 pp\n"
        "• Cap@300 saturated: 95.6% (524/548)"
    )
    ax2.text(0.97, 0.67, info, transform=ax2.transAxes, ha="right", va="top", fontsize=7.4,
             bbox=dict(boxstyle="round,pad=0.35", fc="#FFFBEB", ec="#F59E0B", lw=0.9), zorder=5)

    fig.tight_layout(w_pad=2.0)
    fig.savefig(OUT_DIR / "fig2_p2_illusion_and_tide.pdf", bbox_inches="tight")
    plt.close(fig)


def make_fig3_dfl_and_recall():
    """Fig. 3: (a) Sub-Stride DFL p=1.8 vs Uniform p=1.0; (b) Small-scale tiny-object recall surge."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.3), gridspec_kw={"width_ratios": [1.0, 1.15]})

    # Panel (a): DFL bin centers
    idx = np.arange(16)
    b_unif = idx.astype(float)
    b_sub = 15.0 * (idx / 15.0) ** 1.8

    ax1.axhspan(0, 2.0, color="#BBF7D0", alpha=0.45, zorder=1, label="Sub-stride tiny-object regime [0, 2]")
    ax1.plot(idx, b_unif, "o--", color=C_SLATE, linewidth=1.6, markersize=5, label="Uniform DFL (p=1.0): 2 bins in [0, 2]", zorder=3)
    ax1.plot(idx, b_sub, "s-", color=C_NAVY, linewidth=2.0, markersize=5.5, label="Sub-Stride DFL (p=1.8): 5 bins in [0, 2]", zorder=4)

    ax1.set_xlabel("DFL Bin Index (i = 0 .. 15)")
    ax1.set_ylabel("Bin Center Distance (stride units)")
    ax1.set_title("(a) Zero-Cost Sub-Stride Non-Uniform DFL Schedule")
    ax1.set_xticks(np.arange(0, 16, 2))
    ax1.set_ylim(-0.5, 16.2)
    ax1.legend(loc="upper left", frameon=True, framealpha=0.95)

    # Zoomed inset showing exact ticks in [0, 2.2]
    axins = ax1.inset_axes([0.50, 0.13, 0.46, 0.34])
    axins.axhspan(0, 2.0, color="#BBF7D0", alpha=0.45)
    axins.plot(idx[:6], b_unif[:6], "o--", color=C_SLATE, lw=1.4, ms=4.5)
    axins.plot(idx[:6], b_sub[:6], "s-", color=C_NAVY, lw=1.8, ms=5.0)
    for k in range(5):
        axins.annotate(f"{b_sub[k]:.2f}", (k, b_sub[k]), textcoords="offset points", xytext=(0, 5),
                       ha="center", fontsize=6.7, color=C_NAVY, fontweight="bold")
    axins.set_xlim(-0.4, 5.4)
    axins.set_ylim(-0.2, 2.55)
    axins.set_title("Zoom: [0, 2] stride (2.5x denser)", fontsize=7.4, fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.88))
    axins.tick_params(labelsize=7.0)
    axins.grid(True, alpha=0.25, ls="--")

    # Panel (b): Size-stratified recall on YOLOv8s (100-eq epochs)
    models = [
        "YOLOv8s\n@640",
        "YOLOv8s-P2\n@640 (Stock)",
        "YOLOv8s-P2\n@1280",
        "Fovea-P3\n(K=2, P2-free)",
        "Fovea-P2\n(1-pass 1280)",
        "Fovea-P2\n(K=2, 640)",
    ]
    r_lt10 = [13.41, 35.59, 59.70, 49.90, 61.19, 63.88]
    r_10_20 = [41.54, 61.53, 75.52, 71.27, 78.94, 77.77]

    x = np.arange(len(models))
    w = 0.36
    b1 = ax2.bar(x - w / 2, r_lt10, w, label="<10 px Native Recall@50 (%)", color=C_NAVY, zorder=3)
    b2 = ax2.bar(x + w / 2, r_10_20, w, label="10–20 px Native Recall@50 (%)", color=C_TEAL, zorder=3)

    for bar in b1:
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, h + 1.0, f"{h:.1f}", ha="center", va="bottom", fontsize=7.3, fontweight="bold", color=C_NAVY)
    for bar in b2:
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, h + 1.0, f"{h:.1f}", ha="center", va="bottom", fontsize=7.3, fontweight="bold", color=C_TEAL)

    ax2.set_xticks(x)
    ax2.set_xticklabels(models, fontsize=7.8)
    ax2.set_ylim(0, 98)
    ax2.set_ylabel("Recall@50 (%) on VisDrone2019-DET Val")
    ax2.set_title("(b) Tiny-Object Recall Surge (YOLOv8s, 100-Eq Epochs)")
    ax2.legend(loc="upper left", frameon=True, framealpha=0.95)
    ax2.annotate("+28.29 pp (<10 px)\nvs. Stock P2@640", xy=(5 - w / 2, 67.2), xytext=(3.15, 86.5),
                 arrowprops=dict(arrowstyle="->", color=C_RED, lw=1.2),
                 fontsize=7.8, fontweight="bold", color=C_RED,
                 bbox=dict(boxstyle="round,pad=0.22", fc="#FEF2F2", ec="#FECACA"))

    fig.tight_layout(w_pad=2.0)
    fig.savefig(OUT_DIR / "fig3_substride_dfl_and_recall.pdf", bbox_inches="tight")
    plt.close(fig)


def make_fig4_hardware_pareto():
    """Fig. 4: (a) 4-Thread ONNX CPU Pareto Frontier (100-Eq Nano, 3-Seed); (b) Small (100-Eq)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.7))

    # Panel (a): 4-Thread ONNX Runtime CPU Latency vs 3-Seed mAP50 (Nano 100-eq ep)
    p3_cpu_ms = [61.24, 113.30, 134.00, 176.16]
    p3_map50 = [30.28, 37.30, 39.36, 41.79]

    p2_cpu_ms = [106.75, 186.03, 232.04, 328.42]
    p2_map50 = [34.15, 40.82, 42.14, 43.86]

    ax1.plot(p3_cpu_ms, p3_map50, "o-", color=C_TEAL, lw=2.2, ms=7, label="FoveaYOLO-P3 (3.0M, P2-free)", zorder=4)
    ax1.plot(p2_cpu_ms, p2_map50, "s-", color=C_NAVY, lw=2.2, ms=7, label="FoveaYOLO-P2 (2.9M, Ours)", zorder=4)

    # Dominated reference points (100-eq ep 3-seed means)
    ax1.scatter([106.75], [33.64], marker="D", s=65, color=C_SLATE, zorder=5, label="Stock P2 @ Single-pass 640 (33.64%)")
    ax1.scatter([258.13, 485.75], [41.35, 43.04], marker="^", s=78, color=C_AMBER, zorder=5, label="FoveaYOLO @ Single-pass 1280 (P3 / P2)")
    ax1.scatter([296.40, 572.54], [41.23, 43.63], marker="X", s=82, color=C_RED, zorder=5, label="FoveaYOLO @ SAHI 2x2 (P3 / P2)")

    # Crisp non-overlapping point annotations (dry, objective)
    ax1.annotate("P3 (K=1, 512)\n113 ms, 37.30%\n(+3.66 vs. P2@640)", xy=(113.30, 37.30), xytext=(14, 35.6),
                 arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=1.1), fontsize=7.2, fontweight="bold", color=C_TEAL)
    ax1.annotate("Stock P2@640\n(107 ms, 33.64%)", xy=(106.75, 33.64), xytext=(158, 31.6),
                 arrowprops=dict(arrowstyle="->", color=C_SLATE, lw=1.0), fontsize=7.3, color="#334155")
    ax1.annotate("P3 (K=2, 640, P2-free)\n176 ms, 41.79%\n2.76x faster vs. P2@1280",
                 xy=(176.16, 41.79), xytext=(18, 43.4),
                 arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=1.2), fontsize=7.4, fontweight="bold", color=C_TEAL,
                 bbox=dict(boxstyle="round,pad=0.22", fc="#F0FDFA", ec=C_TEAL, lw=0.8))
    ax1.annotate("P2 (K=2, 640)\n328 ms, 43.86%\n1.48x vs. P2@1280\n1.74x vs. SAHI",
                 xy=(328.42, 43.86), xytext=(322, 45.25),
                 arrowprops=dict(arrowstyle="->", color=C_NAVY, lw=1.2), fontsize=7.3, fontweight="bold", color=C_NAVY,
                 bbox=dict(boxstyle="round,pad=0.22", fc="#EFF6FF", ec=C_NAVY, lw=0.8))
    ax1.annotate("P2@1280\n(486 ms)", xy=(485.75, 43.04), xytext=(412, 39.2),
                 arrowprops=dict(arrowstyle="->", color=C_AMBER, lw=1.0), fontsize=7.3, fontweight="bold", color="#B45309")
    ax1.annotate("P2@SAHI\n(573 ms)", xy=(572.54, 43.63), xytext=(516, 40.1),
                 arrowprops=dict(arrowstyle="->", color=C_RED, lw=1.0), fontsize=7.3, fontweight="bold", color=C_RED)

    ax1.set_xlim(10, 615)
    ax1.set_ylim(29.0, 48.0)
    ax1.set_xlabel("Measured 4-Thread x86 CPU Latency (ONNX Runtime, ms / image)")
    ax1.set_ylabel("VisDrone2019-DET Val 3-Seed mAP50 (%)")
    ax1.set_title("(a) 4-Thread x86 CPU Proxy Pareto (YOLOv8n Nano, 100-Eq, 3-Seed)")
    ax1.legend(loc="lower right", frameon=True, framealpha=0.95, fontsize=7.2)

    # Panel (b): Full-Scale Small (YOLOv8s, 100-eq ep) REAL 4-Thread ONNX CPU Pareto Frontier!
    sp3_cpu_ms = [148.30, 246.50, 315.41, 453.41]
    sp3_map50 = [36.80, 44.65, 46.19, 48.92]

    sp2_cpu_ms = [214.31, 396.37, 497.54, 687.51]
    sp2_map50 = [41.59, 48.15, 49.61, 51.01]

    ax2.plot(sp3_cpu_ms, sp3_map50, "o-", color=C_TEAL, lw=2.2, ms=7, label="FoveaYOLO-P3 (11.1M, P2-free)", zorder=4)
    ax2.plot(sp2_cpu_ms, sp2_map50, "s-", color=C_NAVY, lw=2.2, ms=7, label="FoveaYOLO-P2 (10.6M, Ours)", zorder=5)

    # Reference baselines on the exact same 4-thread ONNX CPU axis
    ax2.scatter([214.31], [40.70], marker="D", s=65, color=C_SLATE, zorder=5, label="Stock P2 @ Single-pass 640 (40.70%)")
    ax2.scatter([1026.97], [42.62], marker="v", s=82, color="#7C3AED", zorder=5, label="Equal-Hr Native-1280 C1 (42.62%)")
    ax2.scatter([621.70, 1026.97], [48.98, 50.72], marker="^", s=78, color=C_AMBER, zorder=5, label="FoveaYOLO @ Single-pass 1280 (P3 / P2)")
    ax2.scatter([797.88, 1166.43], [48.93, 51.30], marker="X", s=82, color=C_RED, zorder=5, label="FoveaYOLO @ SAHI 2x2 (P3 / P2)")

    ax2.annotate("P3 (K=1, 512)\n247 ms, 44.65%\n(+3.95 vs. P2@640)",
                 xy=(246.50, 44.65), xytext=(28, 45.8),
                 arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=1.1),
                 fontsize=7.3, fontweight="bold", color=C_TEAL)
    ax2.annotate("P3 (K=2, 640, P2-free)\n453 ms, 48.92%\n2.26x faster vs. P2@1280",
                 xy=(453.41, 48.92), xytext=(38, 50.8),
                 arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=1.2),
                 fontsize=7.3, fontweight="bold", color=C_TEAL,
                 bbox=dict(boxstyle="round,pad=0.20", fc="#F0FDFA", ec=C_TEAL, lw=0.8))
    ax2.annotate("P2 (K=2, 640)\n688 ms, 51.01%\n1.49x vs. P2@1280\n(+8.39 vs. C1 Native-1280)",
                 xy=(687.51, 51.01), xytext=(595, 52.35),
                 arrowprops=dict(arrowstyle="->", color=C_NAVY, lw=1.2),
                 fontsize=7.3, fontweight="bold", color=C_NAVY,
                 bbox=dict(boxstyle="round,pad=0.20", fc="#EFF6FF", ec=C_NAVY, lw=0.8))
    ax2.annotate("C1 Eq-Hr Native-1280\n(1027 ms, 42.62%)",
                 xy=(1026.97, 42.62), xytext=(695, 43.0),
                 arrowprops=dict(arrowstyle="->", color="#7C3AED", lw=1.1),
                 fontsize=7.3, fontweight="bold", color="#6D28D9")
    ax2.annotate("P2@1280\n(1027 ms)", xy=(1026.97, 50.72), xytext=(940, 47.4),
                 arrowprops=dict(arrowstyle="->", color=C_AMBER, lw=1.0), fontsize=7.2, fontweight="bold", color="#B45309")
    ax2.annotate("P2@SAHI\n(1166 ms)", xy=(1166.43, 51.30), xytext=(1065, 48.4),
                 arrowprops=dict(arrowstyle="->", color=C_RED, lw=1.0), fontsize=7.2, fontweight="bold", color=C_RED)

    ax2.set_xlim(15, 1245)
    ax2.set_ylim(35.5, 56.2)
    ax2.set_xlabel("Measured 4-Thread x86 CPU Latency (ONNX Runtime, ms / image)")
    ax2.set_ylabel("VisDrone2019-DET Val mAP50 (%)")
    ax2.set_title("(b) 4-Thread x86 CPU Proxy Pareto (YOLOv8s Small, 100-Eq)")
    ax2.legend(loc="lower right", frameon=True, framealpha=0.95, fontsize=7.0)

    fig.tight_layout(w_pad=2.0)
    fig.savefig(OUT_DIR / "fig4_edge_cpu_and_gpu_pareto.pdf", bbox_inches="tight")
    plt.close(fig)


def make_fig5_sota_comparison():
    """Fig. 5: VisDrone2019-DET SOTA positioning (mAP50 vs log Parameters)."""
    fig, ax = plt.subplots(figsize=(11.2, 4.7))

    # Tier I & II published single-stage / transformer (100% peer-reviewed/published)
    lit_single = [
        ("UAV-YOLOv8", 2.81, 37.8, (-18, -14)),
        ("Drone-YOLO (n)", 3.05, 38.1, (7, -2)),
        ("LRDS-YOLO", 4.17, 43.6, (7, 2)),
        ("Drone-YOLO (t)", 5.35, 42.8, (-28, -14)),
        ("EL-YOLO", 6.70, 42.9, (6, -12)),
        ("Drone-YOLO (s)", 10.90, 44.3, (7, -2)),
        ("RT-DETR-R18", 20.0, 41.4, (7, -3)),
        ("GSR-Net (TVC'26)", 22.37, 39.3, (-88, -3)),
        ("YOLO11m@1280", 20.03, 48.03, (-84, -4)),
        ("YOLOv8m@1280", 25.90, 45.47, (7, -3)),
        ("Drone-YOLO (m)", 33.90, 48.6, (-45, 8)),
        ("TPH-YOLOv5", 47.90, 42.8, (7, -3)),
        ("Drone-YOLO (l)", 76.20, 51.3, (-55, 8)),
    ]

    # Tier III CVPR/ICCV coarse-to-fine / sparse
    lit_c2f = [
        ("CEASC (CVPR'23)", 19.0, 50.7, (-32, 8)),
        ("QueryDet (CVPR'22)", 36.0, 48.1, (-82, -16)),
        ("DMNet (CVPRW'20)", 41.0, 47.6, (7, -8)),
        ("ClusDet (ICCV'19)", 41.0, 50.6, (7, -14)),
    ]

    # Ours (FoveaYOLO: Scratch 100-eq epochs + Control C2 YOLO11s-P2 COCO, 0 router params)
    ours_scratch = [
        ("FoveaYOLO-P3 (v8n, P2-free)\n41.79% (3-seed)", 3.01, 41.79, (-136, -24)),
        ("FoveaYOLO-P2 (v8n)\n43.86% (3-seed)", 2.93, 43.86, (-116, 14)),
        ("FoveaYOLO-P3 (v8s, P2-free)\n48.92%", 11.14, 48.92, (-144, -32)),
        ("FoveaYOLO-P2 (v8s, Scratch)\n51.01%", 10.64, 51.01, (-158, 12)),
    ]
    ours_coco = [
        ("FoveaYOLO-YOLO11s-P2 (COCO, 9.56M)\n52.69% (K=2) / 52.80% (1-pass 1280)", 9.56, 52.69, (18, 10)),
    ]

    ax.scatter([p[1] for p in lit_single], [p[2] for p in lit_single],
               s=58, color="#64748B", alpha=0.82, edgecolor="white", lw=0.7,
               label="Published Single-Stage & Transformer Detectors", zorder=3)
    ax.scatter([p[1] for p in lit_c2f], [p[2] for p in lit_c2f],
               s=76, marker="^", color=C_AMBER, edgecolor="#78350F", lw=0.7,
               label="CVPR/ICCV Coarse-to-Fine & Sparse (Aux Net / Custom Ops)", zorder=4)

    # Pareto envelope for ours
    ax.plot([2.93, 9.56], [43.86, 52.69], "--", color=C_RED, lw=1.6, alpha=0.70, zorder=4)
    ax.scatter([p[1] for p in ours_scratch], [p[2] for p in ours_scratch],
               s=185, marker="*", color=C_RED, edgecolor="#7F1D1D", lw=0.8,
               label="FoveaYOLO (Ours: YOLOv8 Scratch 100-eq ep, 0 Router Params)", zorder=6)
    ax.scatter([p[1] for p in ours_coco], [p[2] for p in ours_coco],
               s=235, marker="*", color="#991B1B", edgecolor="#FACC15", lw=1.1,
               label="FoveaYOLO-YOLO11s-P2 (Ours: Control C2 COCO, 9.56M)", zorder=7)

    for name, px, py, (dx, dy) in lit_single:
        ax.annotate(name, (px, py), textcoords="offset points", xytext=(dx, dy),
                    fontsize=7.2, color="#334155")
    for name, px, py, (dx, dy) in lit_c2f:
        ax.annotate(name, (px, py), textcoords="offset points", xytext=(dx, dy),
                    fontsize=7.3, fontweight="bold", color="#92400E")
    for name, px, py, (dx, dy) in ours_scratch:
        ax.annotate(name, (px, py), textcoords="offset points", xytext=(dx, dy),
                    fontsize=7.5, fontweight="bold", color=C_RED,
                    arrowprops=dict(arrowstyle="->", color=C_RED, lw=0.9, alpha=0.85),
                    bbox=dict(boxstyle="round,pad=0.18", fc="#FEF2F2", ec="#FECACA", lw=0.7, alpha=0.96),
                    zorder=8)
    for name, px, py, (dx, dy) in ours_coco:
        ax.annotate(name, (px, py), textcoords="offset points", xytext=(dx, dy),
                    fontsize=7.8, fontweight="bold", color="#991B1B",
                    arrowprops=dict(arrowstyle="->", color="#991B1B", lw=1.1),
                    bbox=dict(boxstyle="round,pad=0.22", fc="#FEF9C3", ec="#DC2626", lw=0.95, alpha=0.98),
                    zorder=9)

    ax.set_xscale("log")
    ax.set_xlim(1.22, 115)
    ax.set_xticks([2, 3, 5, 10, 20, 40, 80])
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.set_ylim(33.2, 56.4)
    ax.set_xlabel("Model Parameters (Millions, log scale)")
    ax.set_ylabel("VisDrone2019-DET Validation mAP50 (%)")
    ax.set_title("VisDrone2019-DET Literature Positioning: Accuracy vs. Parameter Footprint")
    ax.legend(loc="lower right", frameon=True, framealpha=0.96, fontsize=7.3)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig5_sota_bubble_chart.pdf", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    # Note: fig1_foveayolo_pipeline.pdf is generated by build_fig1_visual.py (real VisDrone scene)
    make_fig2_p2_illusion_and_tide()
    make_fig3_dfl_and_recall()
    make_fig4_hardware_pareto()
    make_fig5_sota_comparison()
    for p in sorted(OUT_DIR.glob("*.pdf")):
        print(f"Figure ready: {p.name} ({p.stat().st_size / 1024:.1f} KB)")
