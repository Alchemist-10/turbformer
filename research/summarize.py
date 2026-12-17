"""Summarize paired optical recovery results and regenerate the paper figure."""

import argparse
import csv
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt


PANEL_TITLES = {
    "legacy": "Legacy test",
    "distributed_cropped_r0_0.20": "Distributed, 33 mm pupil\nNominal r₀ = 0.20 m",
    "distributed_cropped_r0_0.05": "Distributed, 33 mm pupil\nNominal r₀ = 0.05 m",
}

METHOD_STYLE = {
    "backpropagation": ("Backpropagation", "#686E77", "s"),
    "template_decoder": ("Template decoder", "#087A70", "D"),
    "receiver_matched_filter": ("Receiver matched filter", "#316BA0", "^"),
    "pupil_aware_amplitude_decoder": ("Pupil-aware amplitude decoder", "#A16C07", "P"),
    "swin": ("Swin checkpoint", "#9C3227", "o"),
    "wrong_radial_control": ("Wrong radial control", "#77558C", "x"),
}


def confidence_summary(samples, replicates):
    rng = np.random.default_rng(260218)
    rows = []
    for condition, group in samples.groupby("condition", sort=False):
        pivot = group.pivot(
            index=["realization", "ell", "p"],
            columns="method",
            values=["ring_purity", "field_fidelity"],
        )
        comparisons = (
            ("swin", "backpropagation"),
            ("swin", "template_decoder"),
            ("swin", "receiver_matched_filter"),
            ("swin", "pupil_aware_amplitude_decoder"),
            ("pupil_aware_amplitude_decoder", "receiver_matched_filter"),
        )
        for method, baseline in comparisons:
            if not {method, baseline} <= set(pivot["ring_purity"]):
                continue
            difference = pd.DataFrame(
                {
                    metric: pivot[metric][method] - pivot[metric][baseline]
                    for metric in ("ring_purity", "field_fidelity")
                }
            )
            # Resample mode pairs as blocks, keeping methods paired within each case.
            by_mode = difference.groupby(level=["ell", "p"]).mean().to_numpy()
            resamples = rng.integers(len(by_mode), size=(replicates, len(by_mode)))
            intervals = np.percentile(by_mode[resamples].mean(axis=1), [2.5, 97.5], axis=0)
            disagreement = (
                (np.sign(difference["ring_purity"]) != np.sign(difference["field_fidelity"]))
                & (np.abs(difference["ring_purity"]) >= 0.01)
                & (np.abs(difference["field_fidelity"]) >= 0.01)
            )
            for i, metric in enumerate(difference):
                rows.append(
                    {
                        "condition": condition,
                        "method": method,
                        "baseline": baseline,
                        "metric": metric,
                        "n": len(pivot),
                        "difference_pp": by_mode[:, i].mean() * 100,
                        "lower_95_pp": intervals[0, i] * 100,
                        "upper_95_pp": intervals[1, i] * 100,
                        "opposite_case_order_fraction": disagreement.mean(),
                    }
                )
    return rows


def make_figure(samples, output, conditions):
    plt.rcParams.update(
        {"font.size": 10, "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False}
    )
    figure, grid = plt.subplots(
        1, len(conditions), figsize=(max(6.4, 3.6 * len(conditions)), 4.3),
        sharex=True, sharey=True, squeeze=False,
    )
    axes = grid[0]
    for axis, condition in zip(axes, conditions, strict=True):
        group = samples[samples["condition"] == condition]
        axis.fill_between([95, 100], 0, 90, color="#F4EEE7", zorder=-1)
        axis.axvline(95, color="#B7AA9D", linewidth=0.7, linestyle=":")
        axis.axhline(90, color="#B7AA9D", linewidth=0.7, linestyle=":")
        for method, (label, color, marker) in METHOD_STYLE.items():
            if method == "wrong_radial_control" and condition != "legacy":
                continue
            rows = group[group["method"] == method]
            if rows.empty:
                continue
            axis.scatter(
                100 * rows["ring_purity"],
                100 * rows["field_fidelity"],
                color=color,
                marker=marker,
                s=18,
                alpha=0.66,
                linewidths=0.8,
                label=label,
                clip_on=False,
            )
        axis.set_title(PANEL_TITLES[condition])
        axis.set(xlim=(0, 102), ylim=(0, 102), xlabel="Single-ring purity (%)")
        axis.set_xticks((0, 25, 50, 75, 100))
        axis.set_yticks((0, 25, 50, 75, 100))
    axes[0].set_ylabel("Full-field fidelity (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="lower center", ncol=3, frameon=False)
    figure.tight_layout(rect=(0, 0.15, 1, 1))
    figure.savefig(output / "ring_vs_field.png", dpi=240)
    figure.savefig(output / "ring_vs_field.pdf")
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--physics-run", type=Path, help="Add a matched filter from a companion run")
    parser.add_argument("--bootstrap", type=int, default=5000)
    args = parser.parse_args()
    if args.bootstrap < 1:
        parser.error("Bootstrap replicate count must be positive.")
    if not (args.run / "complete").is_file():
        parser.error("The benchmark must finish before generating summary files.")

    samples = pd.read_csv(args.run / "samples.csv")
    if args.physics_run is not None:
        if not (args.physics_run / "complete").is_file():
            parser.error("The companion run must be complete.")
        companion = pd.read_csv(args.physics_run / "samples.csv")
        keys = ["suite", "condition", "realization", "ell", "p"]
        common = keys + ["r0_m", "captured_power", "ring_purity", "field_fidelity"]
        original = samples[samples["method"] == "received"].sort_values(keys)[common]
        check = companion[companion["method"] == "received"].sort_values(keys)[common]
        pd.testing.assert_frame_equal(
            original.reset_index(drop=True), check.reset_index(drop=True), rtol=1e-5, atol=1e-6
        )
        extra = companion[~companion["method"].isin(samples["method"])]
        for _, group in extra.groupby("method"):
            pd.testing.assert_frame_equal(
                original[keys].reset_index(drop=True),
                group.sort_values(keys)[keys].reset_index(drop=True),
            )
        samples = pd.concat([samples, extra], ignore_index=True)
    samples["ell_correct"] = samples["ell"] == samples["predicted_ell"]
    samples["joint_correct"] = samples["ell_correct"] & (samples["p"] == samples["predicted_p"])
    samples.to_csv(args.run / "scored_samples.csv", index=False)
    rows = []
    for (condition, method), group in samples.groupby(["condition", "method"], sort=False):
        radial_given_ell = group[group["ell_correct"]]
        rows.append(
            {
                "condition": condition,
                "method": method,
                "n": len(group),
                "mean_captured_power": group["captured_power"].mean(),
                "mean_ring_purity": group["ring_purity"].mean(),
                "mean_legacy_ring_purity": group["legacy_ring_purity"].mean(),
                "mean_field_fidelity": group["field_fidelity"].mean(),
                "median_field_fidelity": group["field_fidelity"].median(),
                "ell_accuracy": group["ell_correct"].mean(),
                "joint_accuracy": group["joint_correct"].mean(),
                "radial_accuracy_given_ell": radial_given_ell["joint_correct"].mean(),
                "fraction_ring_ge_95_fidelity_lt_90": (
                    (group["ring_purity"] >= 0.95) & (group["field_fidelity"] < 0.90)
                ).mean(),
            }
        )
    paired = confidence_summary(samples, args.bootstrap)
    for name, records in (("summary.csv", rows), ("paired_comparisons.csv", paired)):
        if records:
            with (args.run / name).open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(records[0]))
                writer.writeheader()
                writer.writerows(records)
    plotted = [condition for condition in PANEL_TITLES if condition in set(samples["condition"])]
    if plotted:
        make_figure(samples, args.run, plotted)


if __name__ == "__main__":
    main()
