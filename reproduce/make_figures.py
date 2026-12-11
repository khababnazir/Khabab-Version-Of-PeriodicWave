"""
The result figures and the final-energy table of the presentation, from any of three sets of runs:

    python reproduce/make_figures.py presentation    the evaluations used in the presentation
                                                     (already in this repository; CPU is enough)
    python reproduce/make_figures.py saved_weights   the presentation's final weights, evaluated again
                                                     on your machine by reproduce/evaluate_saved.sh
    python reproduce/make_figures.py new             your own new runs, from reproduce/train.sh

Run from the repository root. Output in reproduce/figures/<source>/:

    final_energies.csv                   final energy of every network found, meV per electron
    ground_state_reimplementation.png    density and pair correlation, reimplementation
    ground_state_authors_code.png        the same for the authors' code
    training_curve_reimplementation.png  energy at every training iteration, reimplementation
    training_curve_authors_code.png      the same for the authors' code

When both networks (self-attention and SlaterNet) of a code are there, they are drawn side by side
(top and bottom for the training curve), as in the presentation. When only one has finished, its
figures are drawn alone and carry the network in the name, e.g. ground_state_reimplementation_slaternet.png
and training_curve_reimplementation_slaternet.png. Missing runs are listed and skipped.
The two-network ground-state figure is drawn by talk_figures/results_figures.py (unchanged); the
other figures copy its style. The colour scales of the ground-state figures are shared by all runs
of one source.

Needs numpy, pandas, matplotlib, pyblock and jax (jax runs on the CPU here).
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "talk_figures"))
import results_figures as rf                                    # noqa: E402  unchanged
import matplotlib.pyplot as plt                                 # noqa: E402  (rf sets the Agg backend)

WALKERS = 1024                         # walkers per iteration in all four runs (released settings)
PARAMETERS = "el18_0_N27_V4.44370908_45.0_U17.70578894"      # the authors' folder name at eps = 3
AUTHORS_NETWORK = {"attention": "CustomPsiformer", "slaternet": "SlaterNet"}
CODES = ("reimplementation", "authors")
NETWORKS = ("attention", "slaternet")
CODE_LABEL = {"reimplementation": "reimplementation", "authors": "authors_code"}

# The training folders of the presentation's runs.
SAVED_RUNS = {
    ("reimplementation", "attention"): REPO / "eps3_seed_screen" / "long" / "ours_seed_36",
    ("reimplementation", "slaternet"): REPO / "eps3_seed_screen" / "long" / "slaternet_seed_36",
    ("authors", "attention"): REPO / "authors_exact_code_runs" / "runs" / "18_electrons_27_sites_eps3_seed42" / "ordinary",
    ("authors", "slaternet"): REPO / "authors_exact_code_runs" / "runs" / "18_electrons_27_sites_eps3_released_settings",
}
NEW_RUNS = {(code, network): REPO / "reproduce" / "runs" / f"{code}_{network}" for code in CODES for network in NETWORKS}


def evaluation_folder(source, code, network):
    if source == "presentation":
        return rf.EVALUATIONS[(code, network)]
    return REPO / "reproduce" / "evaluations" / source / f"{code}_{network}"


def training_file(source, code, network):
    run = (NEW_RUNS if source == "new" else SAVED_RUNS)[(code, network)]
    if code == "reimplementation":
        return run / "train_stats.csv"
    return run / "results" / "2deg-CoulombMoire" / AUTHORS_NETWORK[network] / PARAMETERS / "train_stats.csv"


def training_energies(path, code):
    """Energy per electron at every iteration and its error bar (spread of the local energy over the
    walkers / sqrt(walkers)), in meV.  Our train_stats.csv has the variance of the local energy; the
    authors' has its square root, locstd."""
    if code == "reimplementation":
        stats = pd.read_csv(path, usecols=["step", "energy", "variance"])
        spread = np.sqrt(stats["variance"].to_numpy())
    else:
        stats = pd.read_csv(path, usecols=["step", "energy", "locstd"])
        spread = stats["locstd"].to_numpy()
    return (stats["step"].to_numpy() + 1, stats["energy"].to_numpy() * rf.TO_MEV,
            spread / np.sqrt(WALKERS) * rf.TO_MEV)


def training_curve(curves, path):
    """As training_curve in talk_figures/results_figures.py, for one or both runs of one code."""
    networks = [network for network in NETWORKS if network in curves]
    if len(networks) == 2:
        fig, axes = plt.subplots(2, 1, figsize=(8.3, 5.4), sharex=True)
        fig.subplots_adjust(left=0.13, right=0.95, top=0.95, bottom=0.12, hspace=0.28)
    else:
        fig, ax = plt.subplots(1, 1, figsize=(8.3, 3.0))
        fig.subplots_adjust(left=0.13, right=0.95, top=0.90, bottom=0.21)
        axes = [ax]
    window = {"attention": (-96.4, -95.2), "slaternet": (-95.0, -93.8)}
    for ax, network in zip(axes, networks):
        low, high = window[network]
        iteration, energy, error = curves[network]
        last = energy[int(len(energy) * 0.8):]                 # last 20 % of the iterations
        if not low < last.mean() < high:                       # same 1.2 meV height, moved to the run
            low = np.floor((last.mean() - 0.25) * 10) / 10
            high = low + 1.2
        colour = rf.COLOUR[network]
        ax.errorbar(iteration, energy, yerr=error, fmt="o", ms=0.8, mew=0, elinewidth=0.4,
                    color=colour, ecolor=colour, alpha=0.12, rasterized=True)
        ax.axhline(last.mean(), color=rf.DARK, ls="--", lw=1.2, zorder=5)
        ax.text(198_000, high - 0.08, rf.minus(f"mean of the last {len(last):,} iterations: {last.mean():.3f} meV"),
                ha="right", va="top", fontsize=12, color=rf.DARK)
        ax.set_ylim(low, high)
        ax.set_yticks(np.arange(low, high + 0.01, 0.4))
        ax.set_title(rf.LABEL[network], loc="left", fontsize=15, color=colour, fontweight="bold")
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, p: rf.minus(f"{v:.1f}")))
        ax.tick_params(labelsize=12)
        ax.grid(axis="y", color="#E8E8E8", lw=0.8)
        ax.set_axisbelow(True)
    axes[-1].set_xlim(0, 200_000)
    axes[-1].set_xticks([0, 50_000, 100_000, 150_000, 200_000])
    axes[-1].xaxis.set_major_formatter(plt.FuncFormatter(lambda v, p: f"{v:,.0f}"))
    axes[-1].set_xlabel("Training iteration", fontsize=14)
    fig.supylabel("Energy per electron (meV)", fontsize=14, x=0.015)
    fig.savefig(path, dpi=300, facecolor="white")
    plt.close(fig)


def ground_state_one_network(r, network, path, density_max, pair_max):
    """The ground-state figure of talk_figures/results_figures.py for a single network: density on
    top, pair correlation below, same colours, scales and cell drawing."""
    fig, axes = plt.subplots(2, 1, figsize=(3.4, 5.7), gridspec_kw=dict(hspace=0.10))
    fig.subplots_adjust(left=0.14, right=0.66, top=0.93, bottom=0.02)
    styles = (dict(cmap="magma", vmin=0.0, vmax=density_max),
              dict(cmap="RdBu_r", norm=rf.TwoSlopeNorm(vmin=0.0, vcenter=1.0, vmax=pair_max)))
    for row, (values, centred) in enumerate(((r["density"], False), (r["pairs"], True))):
        ax = axes[row]
        for X, Y in rf.t1.tiled_mesh(r["supercell"], r["bins"], centred):
            image = ax.pcolormesh(X, Y, values, shading="flat", rasterized=True, **styles[row])
        xy = rf.t1.draw_cell(ax, r["supercell"], centred)
        ax.set_xlim(xy[:, 0].min() - 0.6, xy[:, 0].max() + 0.6)
        ax.set_ylim(xy[:, 1].min() - 0.6, xy[:, 1].max() + 0.6)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)
        if centred:                                            # the electron the correlation is measured from
            ax.plot(0, 0, "+", color="k", ms=9, mew=1.4)
        else:                                                  # scale bar: one moire lattice constant
            ax.set_title(rf.LABEL[network], fontsize=16, color=rf.COLOUR[network], fontweight="bold", pad=6)
            x0, y0 = xy[:, 0].min() - 0.35, xy[:, 1].min() - 0.35
            ax.plot([x0, x0 + 1.0], [y0, y0], color="white", lw=2.5, solid_capstyle="butt")
            ax.text(x0 + 0.5, y0 + 0.12, "$a_M$", color="white", ha="center", va="bottom", fontsize=12)
        ax.set_ylabel("Density" if row == 0 else "Pair correlation", fontsize=14, labelpad=6)
        box = ax.get_position()
        cax = fig.add_axes([0.70, box.y0 + 0.02, 0.05, box.height - 0.04])
        bar = fig.colorbar(image, cax=cax)
        bar.set_label(("electrons per $a_M^2$", "g(\u0394r)   (1 = uniform, independent)")[row], fontsize=12)
        bar.ax.tick_params(labelsize=11)
        bar.outline.set_visible(False)
    fig.savefig(path, dpi=300, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("source", choices=["presentation", "saved_weights", "new"])
    source = parser.parse_args().source
    out = REPO / "reproduce" / "figures" / source
    out.mkdir(parents=True, exist_ok=True)

    evaluations, curves, missing = {}, {}, []
    for code in CODES:
        for network in NETWORKS:
            folder = evaluation_folder(source, code, network)
            if (folder / "summary.json").exists():
                evaluations[(code, network)] = rf.load_evaluation(folder, network)
            else:
                missing.append(f"evaluation {folder.relative_to(REPO)}")
            stats = training_file(source, code, network)
            if stats.exists():
                curves[(code, network)] = training_energies(stats, code)
                if len(curves[(code, network)][0]) != 200_000:
                    print(f"note: {stats.relative_to(REPO)} has {len(curves[(code, network)][0]):,} "
                          "iterations, not 200,000")
            else:
                missing.append(f"training data {stats.relative_to(REPO)}")

    rows = [dict(code=code, network=network, energy_meV_per_electron=round(r["final"], 4),
                 error=round(r["error"], 4)) for (code, network), r in evaluations.items()]
    pd.DataFrame(rows, columns=["code", "network", "energy_meV_per_electron", "error"]).to_csv(
        out / "final_energies.csv", index=False)
    for row in rows:
        print(f"{row['code']:16s} {row['network']:9s} final energy {row['energy_meV_per_electron']:.4f} "
              f"+- {row['error']:.4f} meV per electron")

    if evaluations:
        density_max = max(r["density"].max() for r in evaluations.values())
        pair_max = max(r["pairs"].max() for r in evaluations.values())
    for code in CODES:
        found = [network for network in NETWORKS if (code, network) in evaluations]
        if len(found) == 2:                                    # side by side, as in the presentation
            rf.ground_state_figure({network: evaluations[(code, network)] for network in NETWORKS},
                                   out / f"ground_state_{CODE_LABEL[code]}.png", density_max, pair_max)
        for network in found if len(found) == 1 else []:      # one network alone
            ground_state_one_network(evaluations[(code, network)], network,
                                     out / f"ground_state_{CODE_LABEL[code]}_{network}.png", density_max, pair_max)
        found = {network: curves[(code, network)] for network in NETWORKS if (code, network) in curves}
        if found:
            suffix = "" if len(found) == 2 else f"_{next(iter(found))}"
            training_curve(found, out / f"training_curve_{CODE_LABEL[code]}{suffix}.png")
    for item in missing:
        print(f"not found, skipped: {item}")
    print(f"written to {out.relative_to(REPO)}: {', '.join(sorted(p.name for p in out.iterdir()))}")


if __name__ == "__main__":
    main()
