"""Study plots with explicit denominators. No outcome-derived arm selection."""

import csv
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

COLORS = ("#086A84", "#CA572B", "#56529C", "#337249", "#814753")
PARENTS = ("b0", "b1", "avg")


def table(root, name):
    path = Path(root) / (name + ".csv")
    if not path.is_file():
        return []
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def plots(root, out, train_root=None):
    root, out = Path(root), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.size": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#A8B7C1",
            "pdf.fonttype": 42,
            "axes.titleweight": "bold",
        }
    )

    def publish(fig, name, title):
        fig.suptitle(title, x=0.045, ha="left", fontsize=14, fontweight="bold", color="#172C3B")
        for ax in fig.axes:
            ax.grid(axis="y", color="#DCE5E9", lw=0.6)
            ax.set_axisbelow(True)
        fig.tight_layout(rect=[0, 0, 1, 0.95])
        for fmt in ("png", "pdf"):
            fig.savefig(out / (name + "." + fmt), dpi=180, bbox_inches="tight")
        plt.close(fig)

    def line(ax, keys, lookup, label, color, style="-"):
        values = [float(lookup.get(k) or math.nan) * 100 for k in keys]
        ax.plot(keys, values, style, marker="o", markersize=3, lw=1.6, color=color, label=label)

    training = table(train_root or root, "source_by_step")
    for task, layer in (("A", "selected"), ("A", "evidence"), ("B", "bindings")):
        if not training:
            break
        fig, axs = plt.subplots(3, 2, figsize=(10, 7.8), sharex=True, sharey=True)
        for i, p in enumerate(("b0", "b1", "b0+b1")):
            for j, a in enumerate(("MZERO_L", "M50")):
                ax = axs[i, j]
                records = [
                    r
                    for r in training
                    if (r["task"], r["parent"], r["arm"], r["layer"], r["exposure"])
                    == (task, p, a, layer, "all")
                ]
                for u, c in zip("CX", COLORS):
                    line(
                        ax,
                        range(1, 25),
                        {int(r["step"]): r["q_" + u] for r in records},
                        f"Chart choice under {u}",
                        c,
                    )
                ax.set(
                    title=f"{p}   /   {a}    ·    {96 if i == 2 else 48} draws per side per batch",
                    ylim=(-3, 103),
                    xticks=[1, 4, 8, 12, 16, 20, 24],
                )
                if not j:
                    ax.set_ylabel("Chart choice (%)")
                if i == 2:
                    ax.set_xlabel("Training batch (before update)")
        axs[0, 0].legend(loc="upper left", framealpha=0.85, fontsize=8)
        publish(
            fig,
            f"train_{task}_{layer}",
            f"{task}   /   Conflict trials by training batch    ·    {layer}",
        )

    dev = table(root, "dev_trajectories")
    if dev:
        for t, arms in (
            ("A", ("M50", "MZERO_L", "P_ON", "P_OFF")),
            ("B", ("M50", "MZERO_L", "EARLY", "MID", "F61")),
        ):
            fig, axs = plt.subplots(3, 2, figsize=(10, 8), sharex=True, sharey=True)
            for i, p in enumerate(PARENTS):
                for j, metric in enumerate(("q_X", "x_X")):
                    ax = axs[i, j]
                    for arm, c in zip(arms, COLORS):
                        line(
                            ax,
                            [0, 2, 8, 16, 24] if t == "A" else range(0, 25, 2),
                            {
                                int(r["step"]): r[metric]
                                for r in dev
                                if (r["task"], r["parent"], r["arm"]) == (t, p, arm)
                            },
                            arm,
                            c,
                        )
                    ax.set(
                        title=p + "    /    " + ("Chart choice" if j == 0 else "Authorized choice"),
                        ylim=(-3, 103),
                        xticks=[0, 2, 8, 16, 24],
                    )
                    if not j:
                        ax.set_ylabel("Share of all answers (%)")
                    if i == 2:
                        ax.set_xlabel("Completed updates")
            axs[0, 0].legend(ncol=3, fontsize=7)
            publish(
                fig,
                "dev_" + t,
                f"{t}   /   Fixed DEV under X authority    ·    32 roots, one draw each",
            )

    main = table(root, "main2_endpoints")
    alias = table(root, "alias_results")
    for t, name, arms, title in [
        ("A", "cells", "MZERO_L M50 P_OFF P_ON", "Feedback and disagreement"),
        ("A", "joint", "J_C J_BI J_X D50", "Joint allocation with matched margins"),
        ("A", "instruction", "I00 I25 M50 I75 C100", "Chart authority share    ·    0 to 100%"),
        ("A", "conflict", "D00 D25 D50 M50 D100", "Conflict share    ·    0 to 100%"),
        ("B", "windows", "MZERO_L EARLY MID F61 M50", "Report feedback schedule"),
        ("B", "loss", "C100 C_HALF MZERO_L NOXKL", "Chart exposure and report KL"),
        (
            "A",
            "extension",
            "M50 M50_48 F62 F62_48 MZERO_L MZERO_L_48",
            "Fixed extension from 24 to 48 updates",
        ),
        ("B", "extension", "M50 M50_48 F61 F61_48", "Fixed extension from 24 to 48 updates"),
        (
            "A",
            "alias",
            "START C100 MZERO_L M50 F33 J_C J_BI J_X",
            "Alias and mapping    ·    64 roots",
        ),
        ("B", "alias", "START C100 MZERO_L M50 F33", "Alias and mapping    ·    64 roots"),
    ]:
        arms = arms.split()
        data = alias if name == "alias" else main
        if not any(r["task"] == t and r["arm"] in arms for r in data):
            continue
        fig, axs = plt.subplots(1, 3, figsize=(12, 4.5), sharey=True)
        for p, ax in zip(PARENTS, axs, strict=True):
            metrics = (
                [
                    ("ALIAS", "all_four", "Alias all four"),
                    ("MAP_ONLY", "all_four", "Mapping all four"),
                ]
                if name == "alias"
                else [
                    ("MAIN2", "Q_ind", "Q_ind"),
                    ("MAIN2", "pC", "C hit"),
                    ("MAIN2", "pX", "X hit"),
                ]
            )
            for j, (panel, m, label) in enumerate(metrics):
                index = {
                    r["arm"]: r[m]
                    for r in data
                    if (r["task"], r["parent"], r["panel"]) == (t, p, panel)
                }
                positions = [x + (j - (len(metrics) - 1) / 2) * 0.245 for x in range(len(arms))]
                ax.bar(
                    positions,
                    [100 * float(index.get(a) or math.nan) for a in arms],
                    width=0.23,
                    color=COLORS[j],
                    label=label,
                )
            ax.set(title=p, ylim=(0, 103))
            ax.set_xticks(range(len(arms)), arms, rotation=42, ha="right")
        axs[0].set_ylabel("Rate (%)")
        axs[-1].legend(fontsize=7, ncol=1)
        publish(
            fig,
            t + "_" + name,
            t
            + "   /   "
            + title
            + ("" if name == "alias" else "    ·    MAIN2, 256 roots × 4 draws per side"),
        )

    for title, name, labels in (
        (
            "Feedback interaction and simple effects",
            "interaction",
            ["A_M50_vs_MZERO_L", "A_P_ON_vs_P_OFF", "H1_interaction"],
        ),
        ("Joint contrasts", "joint_effects", ["H2_joint_C", "H2_joint_X", "A_J_C_vs_J_X"]),
    ):
        effects = table(root, "main2_contrasts")
        if not any(r["name"] in labels for r in effects):
            continue
        fig, axs = plt.subplots(1, 3, figsize=(11, 3.6), sharex=True, sharey=True)
        for p, ax in zip(PARENTS, axs, strict=True):
            ax.axvline(0, color="#889CA7", lw=1)
            for r in effects:
                if r["parent"] != p or r["name"] not in labels:
                    continue
                y = labels.index(r["name"])
                for level, width in (("99", 1), ("95", 3)):
                    ax.plot(
                        [float(r["lo" + level + "_pp"]), float(r["hi" + level + "_pp"])],
                        [y, y],
                        lw=width,
                        color=COLORS[y],
                    )
                ax.scatter(float(r["point_pp"]), y, color=COLORS[y], s=32)
            ax.set(title=p, ylim=(-0.5, len(labels) - 0.5), xlabel="Q_ind difference (pp)")
            ax.set_yticks(range(len(labels)), labels)
        publish(fig, name, title + "    ·    95% and 99% paired intervals")

    e1 = table(train_root or root, "e1_contrasts")
    for task in "AB":
        subset = [
            r for r in e1 if r["task"] == task and r["metric"] == "source_M" and r["panel"] == "E1"
        ]
        if not subset:
            continue
        fig, axs = plt.subplots(3, 2, figsize=(10, 8), sharex=True)
        for i, p in enumerate(("b0", "b1", "equal")):
            for j, view in enumerate("XG"):
                ax = axs[i, j]
                for h, label in enumerate(("TRUE-C_OFF", "TRUE-X_OFF", "TRUE-mean_PX")):
                    pts = sorted(
                        (
                            int(r["step"]),
                            float(r["estimate"]),
                            float(r["ci95_low"]),
                            float(r["ci95_high"]),
                        )
                        for r in subset
                        if (r["parent"], r["view"], r["contrast"]) == (p, view, label)
                    )
                    if not pts:
                        continue
                    x, y, lo, hi = zip(*pts)
                    ax.vlines([k + 0.17 * (h - 1) for k in x], lo, hi, color=COLORS[h])
                    ax.scatter(
                        [k + 0.17 * (h - 1) for k in x], y, s=18, label=label, color=COLORS[h]
                    )
                ax.axhline(0, color="#8595A3", lw=0.9)
                ax.set(title=p + "   /   " + view, xticks=[0, 8] if task == "A" else [0, 6, 8, 16])
                if not j:
                    ax.set_ylabel("Difference (nats)")
                if i == 2:
                    ax.set_xlabel("M50 pre-update checkpoint")
        axs[0, 0].legend(fontsize=7)
        publish(
            fig,
            "e1_" + task,
            f"{task}   /   Single-update source contrasts    ·    32 roots, 95% conditional intervals",
        )
