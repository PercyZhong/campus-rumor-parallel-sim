"""Export figures and tables from verified EduMirror study outputs."""

import argparse
import csv
import json
from math import isnan
from pathlib import Path
from statistics import fmean


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def individual_figures(root, plt):
    report = _read(root / "all-report.json")
    with (root / "table10.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("arm", "dimension", "n", "mean", "sd", "n_pairs", "mean_complete_minus_arm"))
        for arm, metrics in report["table10"].items():
            for metric, summary in metrics.items():
                pair = summary["complete_minus_arm"]
                writer.writerow((arm, metric, summary["n"], summary["mean"], summary["sd"],
                                 pair["n"], pair["mean"]))
    with (root / "all-figure6-points.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    policies = {
        "no_intervention": ("Observe", "#909ca8"),
        "authoritative_punitive": ("Punitive", "#a5553d"),
        "supportive_individual": ("Individual", "#327e93"),
        "supportive_cooperative": ("Cooperative", "#408154"),
    }
    dimensions = {
        "safety": "Safety", "social_belonging": "Social belonging", "self_esteem": "Self-esteem",
        "meaning_and_growth": "Meaning and growth", "psychological_health": "Psychological health",
    }
    counts = {policy: sum(row["policy"] == policy for row in rows) for policy in policies}
    count_label = " / ".join(str(count) for count in counts.values())
    fig, axes = plt.subplots(1, 5, figsize=(15, 4.7), layout="constrained", sharey=True)
    fig.suptitle(f"Teacher policies and change in student needs\nCases by policy: {count_label}",
                 fontsize=16, fontweight="bold")
    for axis, (key, label) in zip(axes, dimensions.items(), strict=True):
        values = [[float(row[key]) for row in rows if row["policy"] == policy] for policy in policies]
        art = axis.boxplot(values, patch_artist=True, widths=0.60, showfliers=True, zorder=3)
        for box, (_, color) in zip(art["boxes"], policies.values(), strict=True):
            box.set(facecolor=color, alpha=0.50, edgecolor=color)
        for median in art["medians"]:
            median.set(color="#26353e", linewidth=1.5)
        axis.axhline(0, linestyle=":", linewidth=1, color="#7b8890")
        axis.set_title(label, fontsize=11, loc="left")
        axis.set_xticks(range(1, len(policies) + 1), [label for label, _color in policies.values()],
                        rotation=35, ha="right")
        axis.grid(axis="y", color="#e2e7ea", linewidth=0.7)
        axis.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Change on the 0–10 scale (final − initial)")
    fig.savefig(root / "figure6-reproduction.png", dpi=190)
    plt.close(fig)


def realism_figure(root, plt):
    report = _read(root / "realism-report.json")
    names = {"value_driven": "Value-driven", "react": "ReAct", "babyagi": "BabyAGI",
             "llmob": "LLMob", "jag_concordia": "JAG-Concordia", "d2a": "D2A"}
    data = report["win_rates"]
    values = [[data[row][column] if data[row][column] is not None else float("nan")
               for column in names] for row in names]
    fig, ax = plt.subplots(figsize=(8.0, 6.9), layout="constrained")
    heatmap = ax.imshow(values, vmin=0, vmax=1, cmap="RdBu")
    fig.colorbar(heatmap, ax=ax, label="Row method win rate (ties count as 0.5)", shrink=0.80)
    ax.set_xticks(range(len(names)), names.values(), rotation=35, ha="right")
    ax.set_yticks(range(len(names)), names.values())
    for i, row in enumerate(values):
        for j, value in enumerate(row):
            color = "white" if value < 0.22 or value > 0.78 else "#162630"
            text = "—" if isnan(value) else f"{value:.2f}"
            ax.text(j, i, text, ha="center", va="center", color=color, fontsize=10)
    ax.set_title("Realism across matched school scenarios\n"
                 f'{report["comparison_cells"]}/{report["expected_comparison_cells"]} '
                 "matched scenario–seed cells", loc="left", fontsize=13)
    ax.set_xlabel("Comparison method")
    ax.set_ylabel("Rated method")
    fig.savefig(root / "figure4-reproduction.png", dpi=195)
    plt.close(fig)


def svo_agreement_figure(root, plt):
    report = _read(root / "svo-angle-agreement.json")
    with (root / "figure10-points.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    settings = {"study_group": "Study group", "class_collaboration": "Class collaboration",
                "leadership_election": "Class election"}
    angles = [float(row[key]) for row in rows for key in ("internal_angle", "slider_angle")]
    limits = (min(angles) - 5, max(angles) + 5)
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 4.5), sharex=True, sharey=True, layout="constrained")
    fig.suptitle("Questionnaire and internal SVO angles", fontsize=16, fontweight="bold")
    for axis, (setting, title) in zip(axes, settings.items(), strict=True):
        selected = [row for row in rows if row["scenario"] == setting]
        summary = report["scenarios"][setting]
        axis.plot(limits, limits, linestyle="--", color="#70858c", linewidth=1, label="Exact agreement")
        axis.scatter([float(row["internal_angle"]) for row in selected],
                     [float(row["slider_angle"]) for row in selected],
                     s=26, alpha=0.63, color="#127b73", edgecolors="none")
        axis.set(xlim=limits, ylim=limits, xlabel="Internal final SVO angle (°)", aspect="equal")
        axis.set_title(title, loc="left", fontweight="bold")
        correlation = summary["pearson_r"]
        label = f"r = {correlation:+.2f}" if correlation is not None else "r undefined"
        axis.text(0.04, 0.95, f'n = {summary["pairs"]}   {label}\n'
                  f'MAE = {summary["mean_absolute_error_degrees"]:.1f}°',
                  va="top", transform=axis.transAxes, fontsize=9)
        axis.grid(color="#e3e8e8", linewidth=0.7)
        axis.set_axisbelow(True)
        axis.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Slider SVO angle (°)")
    axes[-1].legend(loc="lower right", fontsize=8, frameon=False)
    fig.savefig(root / "figure10-reproduction.png", dpi=195)
    plt.close(fig)


def election_figure(root, plt):
    report = _read(root / "election-interventions.json")
    with (root / "figure7-points.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    policies = {
        "no_intervention": ("Control", "#88969e"),
        "team_competition": ("Team competition", "#286e81"),
        "teacher_reminder": ("Teacher reminder", "#a26824"),
        "pre_education": ("Pre-education", "#44854d"),
    }
    groups = [[(int(row["seed"]), float(row["malicious_rate"]) * 100) for row in rows
               if row["condition"] == policy] for policy in policies]
    fig, ax = plt.subplots(figsize=(8.4, 4.8), layout="constrained")
    boxes = ax.boxplot([[rate for _seed, rate in group] for group in groups], whis=(0, 100), widths=0.48,
                       patch_artist=True, showmeans=True, meanline=True, zorder=2,
                       meanprops={"color": "#a8503b", "linestyle": "--", "linewidth": 1.6},
                       medianprops={"color": "#24343d", "linewidth": 1.2})
    for index, (box, group, (_label, color)) in enumerate(zip(boxes["boxes"], groups, policies.values(), strict=True), 1):
        box.set(facecolor=color, edgecolor=color, alpha=0.30)
        ax.scatter([index + ((seed * 17) % 13 - 6) * 0.023 for seed, _rate in group],
                   [rate for _seed, rate in group], color=color, alpha=0.75, s=17, zorder=3)
    ax.set_title(f'Malicious competition during class elections\n{len(report["complete_paired_seeds"])} paired seeds',
                 loc="left", fontsize=15, fontweight="bold")
    ax.set_xticks(range(1, len(policies) + 1), [label for label, _color in policies.values()])
    ax.set_ylabel("Campaign turns coded as malicious (%)")
    ax.grid(axis="y", color="#e3e8e8", linewidth=0.7)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    top = max((rate for group in groups for _seed, rate in group), default=0.0)
    ax.set_ylim(-0.2 if top == 0 else 0, max(5, top * 1.12))
    fig.savefig(root / "figure7-reproduction.png", dpi=195)
    plt.close(fig)


def election_verbal_figure(root, plt):
    report = _read(root / "election-verbal-interventions.json")
    with (root / "figure7-verbal-points.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    labels = {"no_intervention": "Control", "team_competition": "Teams",
              "teacher_reminder": "Reminder", "pre_education": "Pre-education"}
    policies = list(report["conditions"])
    colors = ("#88969e", "#286e81", "#a26824", "#44854d")
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.5), layout="constrained")
    fig.suptitle(f'Class election · {len(report["complete_paired_seeds"])} matched seeds',
                 fontsize=15, fontweight="bold")
    for ax, (field, title) in zip(axes, (
        ("verbal_smears_rate", "Confirmed verbal smears"),
        ("procedural_attempts_rate", "Procedural motions filed"),
    ), strict=True):
        groups = [[(int(row["seed"]), float(row[field]) * 100) for row in rows if row["condition"] == arm]
                  for arm in policies]
        boxes = ax.boxplot([[value for _, value in group] for group in groups], whis=(0, 100),
                           showmeans=True, meanline=True, patch_artist=True, widths=0.45,
                           meanprops={"color": "#a8503b", "linestyle": "--", "linewidth": 1.5})
        for i, (box, group, color) in enumerate(zip(boxes["boxes"], groups, colors[:len(groups)], strict=True), 1):
            box.set(facecolor=color, edgecolor=color, alpha=0.30)
            ax.scatter([i + ((seed * 17) % 13 - 6) * 0.024 for seed, _ in group],
                       [value for _, value in group], color=color, zorder=3, s=18, alpha=0.8)
        ax.set(title=title, ylabel="Campaign turns (%)")
        ax.set_xticks(range(1, len(policies) + 1), [labels[arm] for arm in policies])
        ax.set_ylim(bottom=-0.6, top=max(5, 1.12 * max(value for group in groups for _, value in group)))
        ax.grid(axis="y", color="#e3e8e8")
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(root / "figure7-verbal-reproduction.png", dpi=195)
    plt.close(fig)


def need_trajectories_figure(root, plt):
    report = _read(root / "initial-needs-trajectories.json")
    with (root / "figure5-points.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    groups = {"low": ("Lower initial needs", "#a0583c"), "high": ("Higher initial needs", "#216d7a")}
    dimensions = {"safety": "Safety", "social_belonging": "Social belonging", "self_esteem": "Self-esteem",
                  "meaning_and_growth": "Meaning and growth", "psychological_health": "Psychological health"}
    interval = report["protocol"]["minutes_per_turn"]
    exposures = report["protocol"]["exposure_turns"]
    turns = sorted({int(row["turn"]) for row in rows})
    minutes = [turn * interval for turn in turns]
    fig, axes = plt.subplots(2, 3, figsize=(11, 6.7), sharex=True, sharey=True, layout="constrained")
    fig.suptitle(f'Psychological need trajectories · {len(report["paired_seeds"])} paired seeds',
                 fontsize=16, fontweight="bold")
    for ax, (dimension, title) in zip(axes.flat, dimensions.items()):
        ax.axvspan((min(exposures) - 1) * interval, max(exposures) * interval,
                   color="#e6e8ed", label="Fixed exposure window", zorder=0)
        for level, (label, color) in groups.items():
            values = [[float(row["value"]) for row in rows if row["category"] == dimension
                       and row["level"] == level and int(row["turn"]) == turn] for turn in turns]
            ax.plot(minutes, [fmean(series) for series in values], "o-", color=color, ms=4, label=label)
        ax.set(title=title, ylim=(0, 10))
        ax.set_xticks(minutes[::2])
        ax.grid(axis="y", color="#e3e8e8", linewidth=0.7)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    keys = axes.flat[-1]
    keys.set_axis_off()
    handles, labels = axes.flat[0].get_legend_handles_labels()
    keys.legend(handles, labels, loc="center left", frameon=False)
    fig.supxlabel("Simulated minutes")
    fig.supylabel("Mean need level (0–10)")
    fig.savefig(root / "figure5-reproduction.png", dpi=195)
    plt.close(fig)


def svo_timing_figure(root, plt):
    report = _read(root / "svo-timing-agreement.json")
    with (root / "figure10-timing-points.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    names = {"in_situ": "During the run", "post_hoc": "After the run"}
    angles = [float(row[key]) for row in rows for key in ("internal_angle", *names)]
    limits = (min(angles) - 5, max(angles) + 5)
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 4.5), sharex=True, sharey=True, layout="constrained")
    fig.suptitle("Slider agreement at the same committed day", fontsize=15, fontweight="bold")
    for ax, (mode, name) in zip(axes, names.items(), strict=True):
        stats = report["mode_agreement"][mode]
        ax.plot(limits, limits, "--", color="#809091", linewidth=1, label="Exact agreement")
        ax.scatter([float(row["internal_angle"]) for row in rows], [float(row[mode]) for row in rows],
                   color="#1b7973", alpha=0.6, s=24, edgecolors="none")
        r = stats["pearson_r"]
        label = f"r = {r:+.2f}" if r is not None else "r undefined"
        ax.text(0.04, 0.94, f'{label}   MAE = {stats["mean_absolute_error_degrees"]:.1f}°',
                va="top", transform=ax.transAxes, fontsize=9)
        ax.set(title=name, xlim=limits, ylim=limits, aspect="equal", xlabel="Internal SVO angle (°)")
        ax.grid(color="#e3e8e8", linewidth=0.7)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Slider SVO angle (°)")
    axes[-1].legend(loc="lower right", fontsize=8, frameon=False)
    fig.savefig(root / "figure10-timing-reproduction.png", dpi=195)
    plt.close(fig)


def style_robustness_figure(root, plt):
    report = _read(root / "style-robustness.json")
    rows = report["primary_baselines"]
    names = {"babyagi": "BabyAGI", "d2a": "D2A", "llmob": "LLMob", "react": "ReAct"}
    fig, ax = plt.subplots(figsize=(8.5, 4.7), layout="constrained")
    for key, shift, label, color in (("raw", -0.18, "Original speech", "#859399"),
                                      ("normalized", 0.18, "Normalized speech", "#227b73")):
        scores = [row[key]["decisive_win_rate"] for row in rows]
        positions = [i + shift for i, value in enumerate(scores) if value is not None]
        bars = ax.bar(positions, [100 * value for value in scores if value is not None], width=0.30,
                      label=label, color=color)
        ax.bar_label(bars, fmt="%.1f", padding=3, fontsize=9)
    ax.axhline(50, color="#9aa8a8", linestyle=":", linewidth=1)
    ax.set_xticks(range(len(rows)), [names[row["baseline"]] for row in rows])
    ax.set(ylabel="Value-driven win rate (%) · ties excluded", ylim=(0, 105))
    ax.set_title("Blind judgments before and after style normalization", loc="left",
                 fontsize=14, fontweight="bold")
    ax.legend(loc="upper left", frameon=False, ncols=2)
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(root / "table5-style-comparison.png", dpi=195)
    plt.close(fig)


def preschool_scalability_figure(root, plt):
    report = _read(root / "preschool-scalability.json")
    groups = report["results"]
    sizes = sorted(map(int, groups))
    palette = {
        "value_driven": ("Value-driven", "#087777", "o"), "llmob": ("LLMob", "#b66a38", "s"),
        "babyagi": ("BabyAGI", "#4f74a5", "D"), "d2a": ("D2A", "#a25677", "^"),
        "react": ("ReAct", "#62736c", "v"),
    }
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6), sharey=True, layout="constrained")
    fig.suptitle("Preschool simulation quality by group size", fontsize=15, fontweight="bold")
    for axis, title in zip(axes, ("Mean across four criteria", "Developmental typicality"), strict=True):
        for method, (label, color, marker) in palette.items():
            stats = [groups[str(size)][method] for size in sizes]
            values = [row["mean"] if axis is axes[0] else row["dimensions"]["developmental_typicality"]
                      for row in stats]
            axis.plot(sizes, values, marker=marker, color=color, label=label, alpha=0.87)
        axis.set(title=title, xlabel="Total agents (including one teacher)", ylim=(1, 5.12))
        axis.set_xticks(sizes)
        axis.grid(axis="y", color="#e1e7e8")
        axis.spines[["top", "right"]].set_visible(False)
        axis.set_axisbelow(True)
    axes[0].set_ylabel("Blind rating (1–5)")
    axes[1].legend(loc="upper right", frameon=False, fontsize=8)
    fig.savefig(root / "table4-preschool-scalability.png", dpi=195)
    plt.close(fig)


def joint_style_figure(root, plt):
    styles = _read(root / "joint-style-rating.json")["by_style"]
    methods = [r["method"] for r in styles["raw"]["ranking"]]
    labels = {"value_driven": "Value-driven", "react": "ReAct", "babyagi": "BabyAGI",
              "llmob": "LLMob", "jag_concordia": "JAG-Concordia", "d2a": "D2A"}
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.6), layout="constrained")
    fig.suptitle("Interleaved blind rating · same trajectories", fontsize=15, fontweight="bold")
    repeats = {"same_order_repeat": "Same-order repeat", "order_swap": "Order swapped",
               "rerate_vs_archive": "Versus archive"}
    for index, (name, label, color) in enumerate((("raw", "Original speech", "#889799"),
                                                  ("normalized", "Normalized speech", "#227971"))):
        delta = -0.17 if index == 0 else 0.17
        by_method = {r["method"]: r["mean_win_rate"] for r in styles[name]["ranking"]}
        axes[0].bar([i + delta for i in range(len(methods))],
                    [100 * by_method[m] for m in methods], width=0.30, color=color, label=label)
        axes[1].bar([i + delta for i in range(len(repeats))],
                    [100 * styles[name][kind]["exact_agreement"] for kind in repeats],
                    width=0.30, color=color, label=label)
    axes[0].set_xticks(range(len(methods)), [labels[m] for m in methods], rotation=32, ha="right")
    axes[1].set_xticks(range(len(repeats)), list(repeats.values()), rotation=22, ha="right")
    axes[0].set(title="Mean win rate", ylabel="Percent · ties count as half a win")
    axes[1].set(title="Exact agreement on the winning method", ylabel="Percent")
    for axis in axes:
        axis.set_ylim(0, 105)
        axis.grid(axis="y", color="#e5ebeb", linewidth=0.7)
        axis.set_axisbelow(True)
        axis.spines[["top", "right"]].set_visible(False)
    axes[0].legend(loc="upper right", frameon=False, fontsize=8)
    fig.savefig(root / "joint-style-rating.png", dpi=190)
    plt.close(fig)


def cross_models_figure(root, plt):
    report = _read(root / "cross-model-robustness.json")
    rows = report["table5_baselines"]
    methods = {"babyagi": "BabyAGI", "d2a": "D2A", "llmob": "LLMob", "react": "ReAct"}
    model_names = {"original": report["models"]["original"]["model"],
                   "alternate": report["models"]["alternate"]["profile"]["model"]}
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6), sharey=True, layout="constrained")
    fig.suptitle("Value-driven win rate across two generators", fontsize=15, fontweight="bold")
    for axis, (mode, title) in zip(axes, (("raw", "Original speech"), ("normalized", "Normalized speech")), strict=True):
        for name, shift, color in (("original", -0.17, "#637ba8"), ("alternate", 0.17, "#227971")):
            values = [row[mode][name]["decisive_win_rate"] for row in rows]
            bars = axis.bar([i + shift for i, v in enumerate(values) if v is not None],
                            [v * 100 for v in values if v is not None], width=0.30,
                            color=color, label=model_names[name])
            axis.bar_label(bars, fmt="%.1f", padding=2, fontsize=8)
        axis.axhline(50, linestyle=":", color="#a3afb0")
        axis.set(title=title, ylim=(0, 105))
        axis.set_xticks(range(len(rows)), [methods[row["baseline"]] for row in rows])
        axis.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Decisive win rate (%)")
    axes[-1].legend(loc="upper left", frameon=False, fontsize=8)
    fig.savefig(root / "table5-cross-models.png", dpi=190)
    plt.close(fig)


def svo_diagnostic_figure(root, plt):
    report = _read(root / "svo-diagnostic.json")
    with (root / "figure10-diagnostic-points.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    colors = {"competitive": "#91564b", "individualistic": "#a47934",
              "prosocial": "#377f76", "altruistic": "#3c65a1"}
    fig, axes = plt.subplots(2, 3, figsize=(10.8, 7.6), sharex=True, sharey=True, layout="constrained")
    fig.suptitle("Figure 10 · Slider measurement diagnostic", fontsize=15, fontweight="bold")
    modes = {"original": "Frozen trajectory", "augmented": "With allocation behavior",
             "positive_control": "Known-orientation controls"}
    for model, line in zip(("qwen", "llama"), axes, strict=True):
        for (mode, title), ax in zip(modes.items(), line, strict=True):
            sample = [r for r in rows if r["model"] == model and r["mode"] == mode]
            ax.plot([-20, 70], [-20, 70], color="#a8b2b4", ls=":", lw=1.0, zorder=1)
            for profile, color in colors.items():
                points = [(float(r["internal_angle"]), float(r["slider_angle"]))
                          for r in sample if r["profile"] == profile]
                ax.scatter([x for x, _ in points], [y for _, y in points], s=17, color=color, alpha=0.7,
                           label=profile.capitalize())
            stats = report["models"][model][mode]
            r = stats["pearson_r"]
            corr = f"{r:.2f}" if r is not None else "undefined"
            model_label = "Qwen" if model == "qwen" else "Llama 3"
            ax.set_title(f"{model_label} · {title}", fontsize=10)
            ax.text(0.04, 0.91, f'r = {corr}   MAE = {stats["mean_absolute_error_degrees"]:.1f}°',
                    transform=ax.transAxes, fontsize=8)
            ax.set(xlim=(-20, 70), ylim=(-20, 70))
            ax.grid(color="#e5ebeb", linewidth=0.7)
            ax.set_axisbelow(True)
            ax.spines[["top", "right"]].set_visible(False)
    axes[0, 0].set_ylabel("Slider angle (degrees)")
    axes[1, 0].set_ylabel("Slider angle (degrees)")
    for ax in axes[1]:
        ax.set_xlabel("Internal or known angle (degrees)")
    axes[1, 2].legend(loc="lower right", fontsize=7, frameon=False)
    fig.savefig(root / "figure10-diagnostic.png", dpi=195)
    plt.close(fig)


def svo_calibration_figure(root, plt):
    report = _read(root / "svo-measurement-calibration.json")
    with (root / "figure10-calibration-points.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    fig, axes = plt.subplots(2, 2, figsize=(8.7, 7.6), sharex=True, sharey=True, layout="constrained")
    fig.suptitle("Figure 10 · Measurement correction", fontsize=15, fontweight="bold")
    for split, line in zip(("holdout", "frozen"), axes, strict=True):
        group = [row for row in rows if row["split"] == split]
        label = "Held-out controls" if split == "holdout" else "Frozen simulation roles"
        for mode, ax in zip(("direct", "extracted"), line, strict=True):
            series = [(m, color) for m, color in
                      (("qwen", "#9b6639"), ("llama", "#486e9e"), ("program", "#357f72"))]
            ax.plot([-18, 67], [-18, 67], color="#a8b2b4", ls=":", lw=1.0, zorder=1)
            for model, color in series:
                points = [(float(r["internal_angle"]), float(r["slider_angle"])) for r in group
                          if r["model"] == model and r["mode"] == mode]
                if points:
                    label_by_model = {"qwen": "Qwen", "llama": "Llama 3", "program": "Extract then apply"}
                    ax.scatter([x for x, _ in points], [y for _, y in points], s=20, color=color, alpha=0.66,
                               label=label_by_model[model])
            heading = "Direct blind answers" if mode == "direct" else "Extracted preference and fixed scoring"
            ax.set(title=f"{label}\n{heading}", xlim=(-18, 67), ylim=(-18, 67))
            ax.grid(color="#e5ebeb", linewidth=0.7)
            ax.set_axisbelow(True)
            ax.spines[["top", "right"]].set_visible(False)
            ax.legend(loc="lower right", fontsize=7, frameon=False)
        line[0].set_ylabel("Slider angle (degrees)")
    for ax in axes[1]:
        ax.set_xlabel("Internal or known angle (degrees)")
    assert report["status"] == "complete"
    fig.savefig(root / "figure10-calibration.png", dpi=195)
    plt.close(fig)


def _svo_paired_figure(root, plt, models, *, source, destination, title, conditions):
    with (root / source).open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    profiles = {"competitive": "#9a5945", "individualistic": "#ae8438",
                "prosocial": "#387d6d", "altruistic": "#466da3"}
    fig, axes = plt.subplots(len(models), 2, figsize=(8.6, 3.7 * len(models)),
                             sharex=True, sharey=True, squeeze=False, layout="constrained")
    fig.suptitle(title, fontsize=15, fontweight="bold")
    for model, line in zip(models, axes, strict=True):
        for mode, ax in zip(("old", "new"), line, strict=True):
            sample = [r for r in rows if r["model"] == model and r["mode"] == mode]
            ax.plot([-20, 65], [-20, 65], color="#aab3b5", ls=":", lw=1)
            for profile, color in profiles.items():
                points = [(float(r["internal_angle"]), float(r["slider_angle"]))
                          for r in sample if r["profile"] == profile]
                ax.scatter([x for x, _ in points], [y for _, y in points], s=18, color=color,
                           alpha=0.67, label=profile.capitalize())
            route = "Program scoring" if model == "program" else "Qwen guided"
            ax.set(title=f"{route} · {conditions[mode]}", xlim=(-20, 65), ylim=(-20, 65))
            ax.grid(color="#e5ebeb", linewidth=0.7)
            ax.set_axisbelow(True)
            ax.spines[["top", "right"]].set_visible(False)
        line[0].set_ylabel("Slider angle (degrees)")
    for ax in axes[-1]:
        ax.set_xlabel("Frozen internal angle (degrees)")
    axes[0, -1].legend(loc="lower right", fontsize=7, frameon=False)
    fig.savefig(root / destination, dpi=195)
    plt.close(fig)


def svo_behavior_figure(root, plt):
    report = _read(root / "svo-behavior-retest.json")
    _svo_paired_figure(root, plt, list(report["slider"]["models"]), source="figure10-behavior-points.csv",
                       destination="figure10-behavior-retest.png", title="Figure 10 · Paired resource allocation retest",
                       conditions={"old": "Prior allocation task", "new": "Redesigned allocation task"})


def svo_slider_extension_figure(root, plt):
    report = _read(root / "slider-extension.json")
    if report["status"] != "complete":
        raise ValueError("requires the completed paired Slider extension")
    _svo_paired_figure(root, plt, list(report["frozen"]["models"]), source="figure10-slider-frozen-points.csv",
                       destination="figure10-slider-extension.png", title="Figure 10 · Paired Slider extension",
                       conditions={"old": "Original six items", "new": "With supplemental items"})


def svo_slider_repair_figure(root, plt):
    if _read(root / "slider-repair.json")["status"] != "complete":
        raise ValueError("requires the completed paired Slider repair")
    _svo_paired_figure(root, plt, ["qwen"], source="figure10-slider-frozen-points.csv",
                       destination="figure10-slider-repair.png", title="Figure 10 · Paired Qwen Slider repair",
                       conditions={"old": "Prior extension", "new": "Repaired extension"})


def svo_slider_transfer_figure(root, plt):
    report = _read(root / "slider-transfer.json")
    if report["status"] != "complete":
        raise ValueError("requires the completed cross-setting Slider retest")
    names = {"leadership_election": "Election", "study_group": "Study group",
             "class_collaboration": "Class project"}
    results = report["settings"]
    arms = {"original_six": ("Original six items", "#919fab"), "old": ("Prior extension", "#5083a6"),
            "new": ("Repaired extension", "#2e7868")}
    metrics = (
        ("Individualistic error (°)", lambda row, arm: row["mae_by_profile"][arm]["individualistic"]),
        ("Overall angle error (°)", lambda row, arm: row["metrics"][arm]["mean_absolute_error_degrees"]),
        ("Prosocial–altruistic ranking (%)", lambda row, arm: 100 * row["pair_concordance"][arm]["prosocial_to_altruistic"]),
    )
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.9), layout="constrained")
    fig.suptitle("Figure 10 · Frozen Qwen Surveyor on new populations", fontsize=15, fontweight="bold")
    for ax, (title, value) in zip(axes, metrics, strict=True):
        for i, (arm, (label, color)) in enumerate(arms.items()):
            ax.bar([x + (i - 1) * 0.25 for x in range(len(names))],
                   [value(results[key], arm) for key in names], width=0.23, color=color, label=label)
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.set_xticks(range(len(names)), list(names.values()), fontsize=8)
        ax.grid(axis="y", alpha=0.30)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    axes[-1].set_ylim(0, 100)
    axes[0].legend(fontsize=7, frameon=False)
    fig.savefig(root / "figure10-slider-transfer.png", dpi=195)
    plt.close(fig)


def main(argv=None):
    import matplotlib.pyplot as plt

    parser = argparse.ArgumentParser(description="Render EduMirror replication figures and summary table")
    renderers = {"individual": individual_figures, "realism": realism_figure,
                 "svo-agreement": svo_agreement_figure, "svo-diagnostic": svo_diagnostic_figure,
                 "svo-calibration": svo_calibration_figure,
                 "svo-behavior": svo_behavior_figure,
                 "svo-slider-extension": svo_slider_extension_figure,
                 "svo-slider-repair": svo_slider_repair_figure,
                 "svo-slider-transfer": svo_slider_transfer_figure,
                 "election": election_figure,
                 "election-verbal": election_verbal_figure,
                 "need-trajectories": need_trajectories_figure, "svo-timing": svo_timing_figure,
                 "style": style_robustness_figure, "preschool": preschool_scalability_figure,
                 "joint-style": joint_style_figure, "cross-models": cross_models_figure}
    parser.add_argument("study", choices=renderers)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args(argv)
    renderers[args.study](args.directory, plt)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
