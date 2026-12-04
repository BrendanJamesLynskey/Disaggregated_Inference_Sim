"""Charts of the memory-hierarchy sweep (brief INV-08), drawn from ``examples/memory_hierarchy.json`` only.

    python3 examples/memory_hierarchy_plots.py        # system Python (matplotlib); no simulator import

Rung R4 throughout; the capital cost is an assumed rule (see the JSON ``meta.assumptions``).
"""

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
COLOUR = {"sram-only": "#D55E00", "sram+hbm-kv": "#E69F00", "sram+lpddr-kv": "#CC79A7", "sram-cache+hbm": "#009E73",
          "sram-cache+lpddr": "#56B4E9", "hbm-1": "#7a7a7a", "hbm-4": "#444444", "h100": "#0072B2", "b200": "#000000"}
PRESETS = MODELS = PLACEMENTS = BASELINES = PARAMS_B = STACK = SLO_TARGET = None


def plots(data: dict) -> None:
    global PLACEMENTS, BASELINES, MODELS, PRESETS, PARAMS_B, STACK, SLO_TARGET
    m = data['meta']
    PLACEMENTS, BASELINES, MODELS, PRESETS, PARAMS_B = m['placements'], m['baselines'], m['models'], m['presets'], m['params_b']
    STACK, SLO_TARGET = m['software_stack'], m['slo_target']
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"figure.dpi": 130, "font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.alpha": 0.25})
    sus = [r for r in data["capacity"] if r.get("usd_per_task") is not None]
    order = PLACEMENTS + BASELINES
    # 1. cost per successful task against model size, per placement
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, preset in zip(axes, PRESETS):
        for p in order:
            pts = []
            for m in MODELS:
                c = [r["usd_per_task"] for r in sus if r["model"] == m and r["preset"] == preset and r["placement"] == p and r["stack"] == STACK]
                if c:
                    pts.append((PARAMS_B[m], min(c)))
            pts.sort()
            if pts:
                ax.plot(*zip(*pts), "-o", ms=4, color=COLOUR[p], label=p, lw=2.2 if p in BASELINES else 1.2, ls="--" if p in BASELINES else "-")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("model size (billion parameters, total)")
        ax.set_title(f"{preset}", fontsize=9)
    axes[0].set_ylabel("cost per successful task ($, at the estimated capacity)")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=5, fontsize=7.5, frameon=False)
    fig.suptitle("Cost per successful task against model size, best configuration of each weight placement (rung R4; capital cost is an assumed rule)", fontsize=9)
    fig.tight_layout(rect=(0, 0.1, 1, 0.95))
    fig.savefig(HERE / "memory_hierarchy_cost_vs_size.png")
    plt.close(fig)
    # 2. Pareto per model, per preset
    for preset in PRESETS:
        fig, axes = plt.subplots(1, 3, figsize=(13, 4))
        for ax, m in zip(axes, MODELS):
            for row in data["pareto"].get(f"{m}|{preset}", []):
                if row["stack"] != STACK:
                    continue
                lad = [x for x in row["ladder"] if x["tok_s_user"] and x["slo"] is not None and x["slo"] >= SLO_TARGET]
                if not lad:
                    continue
                ax.plot([x["tok_s_user"] for x in lad], [x["tok_s_device"] for x in lad], "-o", ms=3, color=COLOUR[row["placement"]],
                        lw=2.2 if row["placement"] in BASELINES else 1.1, label=row["placement"])
            ax.set_title(m, fontsize=9)
            ax.set_xlabel("tokens/s/user (median 1/TPOT)")
            ax.set_ylabel("tokens/s/device")
            ax.set_xscale("log")
            ax.set_yscale("log")
        h, lab = {}, []
        hh = {}
        for ax in axes:
            for hnd, l in zip(*ax.get_legend_handles_labels()):
                hh[l] = hnd
        fig.legend(list(hh.values()), list(hh), loc="lower center", ncol=5, fontsize=7.5, frameon=False)
        fig.suptitle(f"{preset}: tokens/s/user against tokens/s/device over offered load, runs that meet the latency target only, up to about 35 sessions in progress (rung R4)", fontsize=9)
        fig.tight_layout(rect=(0, 0.1, 1, 0.95))
        fig.savefig(HERE / f"memory_hierarchy_pareto_{preset}.png")
        plt.close(fig)
    # 3. sensitivity: ratio of the winner's cost to the best baseline, per case, labelled with the winner
    sens = [s for s in data["sensitivity"] if s.get("sram_to_baseline")]
    cases = []
    for s in sens:
        if s["case"] not in cases:
            cases.append(s["case"])
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), sharey=True)
    for ax, preset in zip(axes, PRESETS):
        width = 0.8 / len(MODELS)
        for i, m in enumerate(MODELS):
            xs, ys, labs = [], [], []
            for ci, c in enumerate(cases):
                s = next((x for x in sens if x["case"] == c and x["model"] == m and x["preset"] == preset), None)
                if s:
                    xs.append(ci + i * width - 0.4 + width / 2)
                    ys.append(s["sram_to_baseline"])
                    labs.append(s["best_sram"])
            ax.bar(xs, ys, width * 0.9, label=m, color=["#0072B2", "#E69F00", "#009E73"][i])
        ax.axhline(1.0, color="k", lw=1)
        ax.set_xticks(range(len(cases)))
        ax.set_xticklabels(cases, rotation=35, ha="right", fontsize=7)
        ax.set_yscale("log")
        ax.set_title(preset, fontsize=9)
    axes[0].set_ylabel("best SRAM placement / best GPU (cost per task)")
    axes[0].legend(fontsize=7)
    fig.suptitle("Sensitivity: cost per successful task of the best on-chip-SRAM placement over the best of H100 and B200; above 1 the SRAM system is dearer (rung R4)", fontsize=9)
    fig.tight_layout()
    fig.savefig(HERE / "memory_hierarchy_sensitivity.png")
    plt.close(fig)


if __name__ == "__main__":
    plots(json.loads((HERE / "memory_hierarchy.json").read_text()))
