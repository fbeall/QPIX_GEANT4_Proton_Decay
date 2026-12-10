#!/usr/bin/env python3

"""Plot held-out Geant4 objects at the nominal PCA rejection working point."""

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from PCA_kaon_track import add_step_geometry, energy_weighted_pca, set_axes_equal
from PCA_other_particles_track import (
    build_electron_shower_membership,
    read_g4_steps,
    read_particle_table,
)
from PCA_rejection_variable import (
    DEFAULT_INPUT_DIR,
    DEFAULT_OUTPUT_DIR,
    KAON_PLUS_PDG,
    calculate_score,
)

import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm


SCENARIO = "nominal_truth"
TARGET_EFFICIENCY = 0.95
MIDPOINT_COLUMNS = ["x_cm", "y_cm", "z_cm"]
START_COLUMNS = ["particle_initial_x", "particle_initial_y", "particle_initial_z"]


@dataclass(frozen=True)
class DisplayObject:
    steps: pd.DataFrame
    score: pd.Series
    start: np.ndarray
    axis_segment: np.ndarray
    pca_points: np.ndarray
    pca_start: np.ndarray


def select_comparisons(results_dir, misclassified=False):
    """Select held-out examples at the saved nominal working point."""
    working_points = pd.read_csv(
        results_dir / "pca_rejection_working_points.csv", float_precision="round_trip"
    )
    working_point = working_points.loc[
        working_points["scenario"].eq(SCENARIO)
        & working_points["target_train_kaon_efficiency"].eq(TARGET_EFFICIENCY)
    ]
    threshold = working_point["R_T_threshold"].item()
    scores = pd.read_csv(
        results_dir / "pca_rejection_scores.csv", float_precision="round_trip"
    )
    validation = scores.loc[
        scores["scenario"].eq(SCENARIO) & scores["split"].eq("validation")
    ].sort_values(["R_T", "event", "object_id"])
    if misclassified:
        return threshold, select_misclassified_pairs(validation, threshold)

    accepted = validation.loc[
        validation["object_type"].eq("primary_k_plus") & validation["R_T"].lt(threshold)
    ]
    rejected = validation.loc[
        validation["object_type"].eq("electron_shower") & validation["R_T"].ge(threshold)
    ]
    if accepted.empty or rejected.empty:
        raise ValueError("Expected held-out accepted kaons and rejected electron showers.")

    # Choose well-sampled showers and keep the same-event kaons well below the cut.
    clear_showers = rejected.loc[
        rejected["R_T"].ge(5 * threshold) & rejected["n_points"].ge(50)
    ]
    clear_kaons = accepted.loc[
        accepted["R_T"].le(threshold / 2) & accepted["event"].isin(clear_showers["event"])
    ].drop_duplicates("event")
    if len(clear_kaons) < 2:
        raise ValueError("Fewer than two events have a clear kaon and shower comparison.")

    pairs = {}
    for index, quantile in enumerate((0.25, 0.75), start=1):
        kaon = clear_kaons.iloc[round(quantile * (len(clear_kaons) - 1))]
        showers = clear_showers.loc[clear_showers["event"].eq(kaon["event"])]
        shower = showers.iloc[(len(showers) - 1) // 2]
        pairs[f"same_event_{index:02d}"] = (kaon, shower)

    pairs["near_cut"] = (accepted.iloc[-1], rejected.iloc[0])
    return threshold, pairs


def select_misclassified_pairs(validation, threshold):
    """Choose three same-event pairs spanning the rejected kaon scores."""
    passing_showers = validation.loc[
        validation["object_type"].eq("electron_shower") & validation["R_T"].lt(threshold)
    ]
    rejected_kaons = validation.loc[
        validation["object_type"].eq("primary_k_plus")
        & validation["R_T"].ge(threshold)
        & validation["event"].isin(passing_showers["event"])
    ].drop_duplicates("event")
    if len(rejected_kaons) < 3:
        raise ValueError("Fewer than three events have both a rejected kaon and a passing shower.")

    ranks = (0, (len(rejected_kaons) - 1) // 2, len(rejected_kaons) - 1)
    pairs = {}
    for rank in ranks:
        kaon = rejected_kaons.iloc[rank]
        event = kaon["event"]
        # Use the passing shower closest to the cut in this event.
        shower = passing_showers.loc[passing_showers["event"].eq(event)].iloc[-1]
        pairs[f"misclassified_event_{event:04d}"] = (kaon, shower)
    return pairs


def load_event(input_dir, event):
    """Recover particle starts, shower ancestry, and deposit steps for an event."""
    particle_path = input_dir / f"particles_E{event}.txt"
    if not particle_path.is_file():
        particle_path = input_dir / f"Particles_E{event}.txt"
    particles, genealogy, _ = read_particle_table(particle_path)
    membership = build_electron_shower_membership(genealogy)
    steps = read_g4_steps(input_dir / f"G4_E{event}.txt", membership)
    starts = particles.set_index(["event", "particle_track_id"])[START_COLUMNS]
    return steps, starts


def scored_steps(event_steps, score):
    """Recover the plotted points and check them against the saved score row."""
    object_id = score["object_id"]
    if score["object_type"] == "primary_k_plus":
        mask = event_steps["ParticleID"].eq(object_id) & event_steps["PDG"].eq(KAON_PLUS_PDG)
    else:
        mask = event_steps["electron_shower_root_track_id"].eq(object_id)
    steps = add_step_geometry(event_steps.loc[mask & event_steps["event"].eq(score["event"])])
    result = calculate_score(steps[MIDPOINT_COLUMNS], steps["E"])
    if (
        result is None
        or len(steps) != score["n_points"]
        or not np.isclose(steps["E"].sum(), score["deposited_energy_MeV"], rtol=1e-9, atol=0)
        or not np.isclose(result["R_T"], score["R_T"], rtol=1e-9, atol=1e-15)
    ):
        raise ValueError(
            f"Truth steps do not match the saved score for event {score['event']}, "
            f"object {object_id}."
        )
    return steps


def prepare_display_object(steps, start, score):
    """Use one energy-weighted PCA frame for the 3D overlay and both projections."""
    center, components, coordinates, _, _ = energy_weighted_pca(
        steps[MIDPOINT_COLUMNS], steps["E"]
    )
    pc1 = coordinates[:, 0]
    axis_segment = center + np.outer([pc1.min(), pc1.max()], components[0])
    return DisplayObject(
        steps=steps, score=score, start=start, axis_segment=axis_segment,
        pca_points=coordinates, pca_start=(start - center) @ components.T,
    )


def plot_start(ax, position):
    ax.plot(
        *position, linestyle="none", marker="*", color="red", markeredgecolor="black",
        markeredgewidth=0.6, markersize=13, zorder=6, label="Particle start",
    )


def set_object_title(ax, score, threshold):
    is_kaon = score["object_type"] == "primary_k_plus"
    accepted = score["R_T"] < threshold
    title = "Primary $K^+$" if is_kaon else "Electron shower"
    decision = "accepted" if accepted else "rejected"
    identifier = "track" if is_kaon else "root track"
    ax.set_title(
        f"{title} {decision}\n"
        f"Event {score['event']}  ·  {identifier} {score['object_id']}\n"
        f"$R_T = {score['R_T']:.6g}$ {'<' if accepted else '≥'} {threshold:.6g}"
    )


def plot_object(ax, obj, threshold, norm, with_pa):
    """Draw the deposits, particle start, and optional first principal axis."""
    steps = obj.steps
    for _, branch in steps.groupby("ParticleID", sort=False):
        xyz = branch.sort_values("ti", kind="stable")[MIDPOINT_COLUMNS].to_numpy()
        ax.plot(*xyz.T, color="0.4", linewidth=0.8, alpha=0.65)
    deposits = ax.scatter(
        steps["x_cm"], steps["y_cm"], steps["z_cm"],
        c=steps["E"], cmap="viridis", norm=norm, s=19, depthshade=False,
    )
    plot_start(ax, obj.start)
    if with_pa:
        ax.plot(
            *obj.axis_segment.T, linestyle="--", color="#193b91", linewidth=2.0,
            zorder=5, label="First principal axis (PC1)",
        )
    set_object_title(ax, obj.score, threshold)
    ax.set(xlabel="x [cm]", ylabel="y [cm]", zlabel="z [cm]")
    # Keep the same spatial view in both versions, including the full PC1 span.
    view_points = np.vstack([steps[MIDPOINT_COLUMNS], obj.start, obj.axis_segment])
    ax.auto_scale_xyz(*view_points.T, had_data=False)
    set_axes_equal(ax)
    ax.set_box_aspect((1, 1, 1))
    return deposits


def save_display(image_path, objects, threshold, norm, same_event, with_pa):
    """Render one paired PNG using the shared panel limits and color scale."""
    fig, axes = plt.subplots(
        1, 2, figsize=(11.5, 6.55), subplot_kw={"projection": "3d"}, layout="constrained"
    )
    fig.get_layout_engine().set(rect=(0, 0.14, 1, 0.86))
    fig.suptitle(
        "Same-event PCA comparison" if same_event else "PCA decisions near the cut"
    )
    for ax, obj in zip(axes, objects):
        deposits = plot_object(ax, obj, threshold, norm, with_pa)
    finish_display(fig, axes, deposits, image_path,
                   "Held-out Geant4 truth · Spatial scale set per panel")


def finish_display(fig, axes, deposits, image_path, footer):
    fig.colorbar(
        deposits, ax=axes, shrink=0.68, pad=0.08, label="Geant4 step energy [MeV]"
    )
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.047),
        ncols=len(handles), frameon=False,
    )
    fig.text(0.5, 0.021, footer, ha="center", fontsize=10)
    fig.savefig(image_path, dpi=220)
    plt.close(fig)
    print(f"Wrote {image_path}")


def pca_plot_limits(objects):
    """Include starts and deposits, with one transverse range for PC2 and PC3."""
    points = np.vstack([np.vstack([obj.pca_points, obj.pca_start]) for obj in objects])
    low, high = points[:, 0].min(), points[:, 0].max()
    padding = 0.05 * (high - low)
    radius = 1.08 * np.max(np.abs(points[:, 1:]))
    return (low - padding, high + padding), (-radius, radius)


def save_pca_projection(image_path, objects, threshold, norm, transverse, shared_limits):
    """Compare projected midpoints using consistent limits across both PCA views."""
    component = f"PC{transverse + 1}"
    fig, axes = plt.subplots(
        1, 2, figsize=(11.5, 5.8), layout="constrained", sharex=shared_limits,
        sharey=shared_limits,
    )
    fig.get_layout_engine().set(rect=(0, 0.16, 1, 0.84))
    fig.suptitle(f"PC1–{component} comparison")
    if shared_limits:
        xlim, ylim = pca_plot_limits(objects)
        axes[1].tick_params(labelleft=True)
    for ax, obj in zip(axes, objects):
        ax.axhline(
            0, linestyle="--", color="#193b91", linewidth=1.1, label="PC1 axis", zorder=1,
        )
        deposits = ax.scatter(
            obj.pca_points[:, 0], obj.pca_points[:, transverse], c=obj.steps["E"],
            cmap="viridis", norm=norm, s=24, zorder=3,
        )
        plot_start(ax, obj.pca_start[[0, transverse]])
        set_object_title(ax, obj.score, threshold)
        if not shared_limits:
            xlim, ylim = pca_plot_limits([obj])
        ax.set(xlim=xlim, ylim=ylim, xlabel="PC1 [cm]", ylabel=f"{component} [cm]")
        ax.grid(alpha=0.2, zorder=0)
    scale_note = "Shared panel limits" if shared_limits else "Scales set per object"
    finish_display(
        fig, axes, deposits, image_path,
        f"Held-out Geant4 truth · Origin at the energy-weighted centroid · {scale_note}",
    )


def write_comparison(
    name, scores, threshold, input_dir, output_dir, *, limit_styles, write_3d, write_selection,
):
    """Write the requested comparison plots and selection table."""
    event_ids = {score["event"] for score in scores}
    events = {event: load_event(input_dir, event) for event in sorted(event_ids)}
    objects = []
    for score in scores:
        event_steps, starts = events[score["event"]]
        steps = scored_steps(event_steps, score)
        start = starts.loc[(score["event"], score["object_id"])].to_numpy(dtype=float)
        objects.append(prepare_display_object(steps, start, score))

    norm = LogNorm(
        vmin=min(obj.steps["E"].min() for obj in objects),
        vmax=max(obj.steps["E"].max() for obj in objects),
    )
    for shared_limits in limit_styles:
        suffix = "_shared_limits" if shared_limits else ""
        for transverse in (1, 2):
            image_path = output_dir / f"{name}_PC1_PC{transverse + 1}{suffix}.png"
            save_pca_projection(image_path, objects, threshold, norm, transverse, shared_limits)
    if write_3d:
        for with_pa, suffix in ((False, ""), (True, "_with_PA")):
            image_path = output_dir / f"{name}{suffix}.png"
            save_display(image_path, objects, threshold, norm, len(events) == 1, with_pa)
    if not write_selection:
        return

    selection = pd.DataFrame(scores).reset_index(drop=True)
    selection.insert(0, "panel", ["left", "right"])
    selection.insert(1, "decision", np.where(selection["R_T"].lt(threshold), "accepted", "rejected"))
    selection["R_T_threshold"] = threshold
    selection["target_train_kaon_efficiency"] = TARGET_EFFICIENCY
    selection["n_depositing_tracks"] = [obj.steps["ParticleID"].nunique() for obj in objects]
    selection.to_csv(output_dir / f"{name}_selection.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT_DIR,
                        help="Directory containing the per-event Geant4 truth files")
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_OUTPUT_DIR,
                        help="Directory containing the saved rejection scores and working points")
    parser.add_argument("--output-dir", type=Path, help="Defaults to event_displays in results-dir")
    plot_options = parser.add_mutually_exclusive_group()
    plot_options.add_argument("--pca-2d-only", action="store_true",
                              help="Write only the PC1–PC2 and PC1–PC3 comparison PNGs")
    plot_options.add_argument("--3d-only", dest="pca_3d_only", action="store_true",
                              help="Write only the 3D PNGs with and without PC1 overlays")
    parser.add_argument("--shared-limits", action="store_true",
                        help="Generate only the shared-limit variant of the 2D PNGs")
    parser.add_argument("--misclassified", action="store_true",
                        help="Select rejected kaons and passing showers, with shared 2D axes")
    args = parser.parse_args()

    threshold, pairs = select_comparisons(args.results_dir, args.misclassified)
    output_dir = args.output_dir or args.results_dir / "event_displays"
    if args.pca_3d_only:
        limit_styles = ()
    elif args.shared_limits or args.misclassified:
        limit_styles = (True,)
    elif args.pca_2d_only:
        limit_styles = (False,)
    else:
        limit_styles = (False, True)

    for name, scores in pairs.items():
        folder = "misclassified" if args.misclassified else name.removeprefix("same_")
        comparison_dir = output_dir / folder
        comparison_dir.mkdir(parents=True, exist_ok=True)
        write_comparison(
            name, scores, threshold, args.input_dir, comparison_dir,
            limit_styles=limit_styles,
            write_3d=not args.pca_2d_only,
            write_selection=not (args.pca_2d_only or args.pca_3d_only or args.misclassified),
        )


if __name__ == "__main__":
    main()
