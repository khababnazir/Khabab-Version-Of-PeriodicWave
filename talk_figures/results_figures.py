"""
Figures for the results section of the talk (eps = 3, 18 electrons on 27 sites).

Nothing is trained or evaluated here: the script only reads finished runs that are already in this
repository and draws three pictures.

    training_curve.png                  energy per electron at every training iteration of the
                                        reimplementation, drawn like Fig. 7 of the paper
                                        (linear axis, every iteration as a point with its error bar)
    ground_state_reimplementation.png   density and pair correlation of the reimplementation
    ground_state_authors_code.png       the same for the authors' code

Where the numbers come from (all with the final weights fixed, 20,000 steps x 1,024 walkers =
20,480,000 electron configurations per network):

    reimplementation, self-attention   eps3_seed_screen/long/evaluation/ours_seed_36/
    reimplementation, SlaterNet        eps3_seed_screen/long/evaluation/slaternet_seed_36/
    authors' code, self-attention      authors_exact_code_runs/runs/18_electrons_27_sites_eps3_seed42/ordinary/evaluation/<NAME>/
    authors' code, SlaterNet           authors_exact_code_runs/runs/18_electrons_27_sites_eps3_released_settings/evaluation/SlaterNet_<NAME>/

and the training energies from eps3_seed_screen/long/{ours_seed_36,slaternet_seed_36}/train_stats.csv.

The maps are computed with learn's functions, unchanged: observables.density_map and
observables.pair_correlation_map (learn/stage08_own_code/analysis/observables.py); the periodic
tiling and the dashed cell with table1_results.tiled_mesh and draw_cell; the error bar of the final
energy with analyse_runs.blocked_mean.  Colours as in all our density pictures: magma for the
density, RdBu_r for the pair correlation (white = 1 = what independent electrons spread uniformly
over the cell would give; see observables.pair_correlation_map).  Both ground-state figures
use the same colour scales, so they can be compared directly.

Run from the repository root (CPU, a few seconds; needs numpy, pandas, matplotlib, pyblock, jax):
    python talk_figures/results_figures.py
The pictures are written to talk_figures/figures/.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                      # noqa: E402
from matplotlib.colors import TwoSlopeNorm           # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "learn" / "stage08_own_code" / "analysis" / "18_electrons_27_sites"))
import table1_results as t1                          # noqa: E402  learn's, unchanged
from analyse_runs import ENERGY_UNIT_MEV, blocked_mean   # noqa: E402  learn's, unchanged

N = 18                                               # electrons
TO_MEV = ENERGY_UNIT_MEV / N                         # code units (whole system) -> meV per electron
NAME = "el18_0_N27_V4.44370908_45.0_U17.70578894"    # the authors' folder name for eps = 3
LONG = REPO / "eps3_seed_screen" / "long"
AUTHORS = REPO / "authors_exact_code_runs" / "runs"
EVALUATIONS = {
    ("reimplementation", "attention"): LONG / "evaluation" / "ours_seed_36",
    ("reimplementation", "slaternet"): LONG / "evaluation" / "slaternet_seed_36",
    ("authors", "attention"): AUTHORS / "18_electrons_27_sites_eps3_seed42" / "ordinary" / "evaluation" / NAME,
    ("authors", "slaternet"): AUTHORS / "18_electrons_27_sites_eps3_released_settings" / "evaluation" / f"SlaterNet_{NAME}",
}
TRAINING = {"attention": LONG / "ours_seed_36" / "train_stats.csv",
            "slaternet": LONG / "slaternet_seed_36" / "train_stats.csv"}
OUT = Path(__file__).resolve().parent / "figures"

BLUE, AMBER, DARK = "#1F4E89", "#B8700A", "#1A1A1A"
COLOUR = {"attention": BLUE, "slaternet": AMBER}
LABEL = {"attention": "Self-attention", "slaternet": "SlaterNet"}
plt.rcParams.update({"font.family": "Calibri", "font.size": 13, "axes.edgecolor": "#444444",
                     "axes.spines.top": False, "axes.spines.right": False})


def load_evaluation(folder, network):
    """Density and pair-correlation counts of one frozen-weight evaluation, with the same checks as
    table1_results.load (finished, 18 electrons, eps = 3, sanity check passed, final weights)."""
    summary = json.loads((folder / "summary.json").read_text())
    energies = pd.read_csv(folder / "energies.csv", usecols=["energy"])
    totals = dict(np.load(folder / "observables.npz"))
    steps = int(totals.pop("steps_done"))
    assert steps == summary["steps_done"] == summary["steps_requested"] == len(energies), folder
    assert summary["n_electrons"] == N and summary["eps"] == 3.0 and summary["sanity_check"]["passed"], folder
    assert summary["final_checkpoint"] and summary["network"] == network, folder
    n_configurations = steps * summary["batch_size"]
    assert n_configurations == 20_480_000, folder
    assert totals["density"].sum() == N * n_configurations, "every electron counted once"
    supercell = np.array(summary["supercell"])
    final, error = blocked_mean(energies["energy"].to_numpy() * TO_MEV)
    return dict(network=network, supercell=supercell, bins=summary["density_bins"], final=final, error=error,
                density=t1.observables.density_map(totals["density"], n_configurations, supercell),
                pairs=t1.observables.pair_correlation_map(totals["pairs"], n_configurations, N, supercell))


def minus(text):
    return text.replace("-", "\u2212")


def training_curve(runs, path):
    """Like the paper's Fig. 7: every training iteration is one point (the local energy averaged
    over the 1,024 walkers) with its error bar (spread of the local energy / sqrt(1,024)); the
    dashed line is the mean over the last 20 % of the iterations, as the paper's dashed lines.
    Same height (1.2 meV) in both panels, so the noise of the two networks can be compared by eye."""
    fig, axes = plt.subplots(2, 1, figsize=(8.3, 5.4), sharex=True)
    fig.subplots_adjust(left=0.13, right=0.95, top=0.95, bottom=0.12, hspace=0.28)
    for ax, network, (low, high) in zip(axes, ("attention", "slaternet"), ((-96.4, -95.2), (-95.0, -93.8))):
        stats = pd.read_csv(TRAINING[network], usecols=["step", "energy", "variance"])
        assert len(stats) == 200_000 and stats["step"].iloc[-1] == 199_999, network
        iteration = stats["step"].to_numpy() + 1
        energy = stats["energy"].to_numpy() * TO_MEV
        error = np.sqrt(stats["variance"].to_numpy() / 1024) * TO_MEV
        colour = COLOUR[network]
        ax.errorbar(iteration, energy, yerr=error, fmt="o", ms=0.8, mew=0, elinewidth=0.4,
                    color=colour, ecolor=colour, alpha=0.12, rasterized=True)
        last = energy[int(len(energy) * 0.8):]                 # last 20 % = 40,000 iterations
        ax.axhline(last.mean(), color=DARK, ls="--", lw=1.2, zorder=5)
        ax.text(198_000, high - 0.08, minus(f"mean of the last 40,000 iterations: {last.mean():.3f} meV"),
                ha="right", va="top", fontsize=12, color=DARK)
        ax.set_ylim(low, high)
        ax.set_yticks(np.arange(low, high + 0.01, 0.4))
        ax.set_title(LABEL[network], loc="left", fontsize=15, color=colour, fontweight="bold")
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, p: minus(f"{v:.1f}")))
        ax.tick_params(labelsize=12)
        ax.grid(axis="y", color="#E8E8E8", lw=0.8)
        ax.set_axisbelow(True)
    axes[1].set_xlim(0, 200_000)
    axes[1].set_xticks([0, 50_000, 100_000, 150_000, 200_000])
    axes[1].xaxis.set_major_formatter(plt.FuncFormatter(lambda v, p: f"{v:,.0f}"))
    axes[1].set_xlabel("Training iteration", fontsize=14)
    fig.supylabel("Energy per electron (meV)", fontsize=14, x=0.015)
    fig.savefig(path, dpi=300, facecolor="white")
    plt.close(fig)


def ground_state_figure(runs, path, density_max, pair_max):
    """Density (top row) and pair correlation g(dr) (bottom row); self-attention left, SlaterNet right."""
    fig, axes = plt.subplots(2, 2, figsize=(5.6, 5.7), gridspec_kw=dict(wspace=0.08, hspace=0.10))
    fig.subplots_adjust(left=0.09, right=0.78, top=0.93, bottom=0.02)
    styles = (dict(cmap="magma", vmin=0.0, vmax=density_max),
              dict(cmap="RdBu_r", norm=TwoSlopeNorm(vmin=0.0, vcenter=1.0, vmax=pair_max)))
    images = [None, None]
    for column, network in enumerate(("attention", "slaternet")):
        r = runs[network]
        for row, (values, centred) in enumerate(((r["density"], False), (r["pairs"], True))):
            ax = axes[row, column]
            for X, Y in t1.tiled_mesh(r["supercell"], r["bins"], centred):
                images[row] = ax.pcolormesh(X, Y, values, shading="flat", rasterized=True, **styles[row])
            xy = t1.draw_cell(ax, r["supercell"], centred)
            ax.set_xlim(xy[:, 0].min() - 0.6, xy[:, 0].max() + 0.6)
            ax.set_ylim(xy[:, 1].min() - 0.6, xy[:, 1].max() + 0.6)
            ax.set_aspect("equal")
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
            if centred:                                        # the electron the correlation is measured from
                ax.plot(0, 0, "+", color="k", ms=9, mew=1.4)
            if row == 0:
                ax.set_title(LABEL[network], fontsize=16, color=COLOUR[network], fontweight="bold", pad=6)
            if column == 0:
                ax.set_ylabel("Density" if row == 0 else "Pair correlation", fontsize=14, labelpad=6)
                if row == 0:                                   # scale bar: one moire lattice constant
                    x0, y0 = xy[:, 0].min() - 0.35, xy[:, 1].min() - 0.35
                    ax.plot([x0, x0 + 1.0], [y0, y0], color="white", lw=2.5, solid_capstyle="butt")
                    ax.text(x0 + 0.5, y0 + 0.12, "$a_M$", color="white", ha="center", va="bottom", fontsize=12)
    for row, label in enumerate(("electrons per $a_M^2$", "g(\u0394r)   (1 = uniform, independent)")):
        box = axes[row, 1].get_position()
        cax = fig.add_axes([0.81, box.y0 + 0.02, 0.028, box.height - 0.04])
        bar = fig.colorbar(images[row], cax=cax)
        bar.set_label(label, fontsize=12)
        bar.ax.tick_params(labelsize=11)
        bar.outline.set_visible(False)
    fig.savefig(path, dpi=300, facecolor="white")
    plt.close(fig)


def main():
    OUT.mkdir(exist_ok=True)
    runs = {key: load_evaluation(folder, key[1]) for key, folder in EVALUATIONS.items()}
    density_max = max(r["density"].max() for r in runs.values())
    pair_max = max(r["pairs"].max() for r in runs.values())
    reimplementation = {network: runs[("reimplementation", network)] for network in ("attention", "slaternet")}
    authors = {network: runs[("authors", network)] for network in ("attention", "slaternet")}
    training_curve(reimplementation, OUT / "training_curve.png")
    ground_state_figure(reimplementation, OUT / "ground_state_reimplementation.png", density_max, pair_max)
    ground_state_figure(authors, OUT / "ground_state_authors_code.png", density_max, pair_max)
    for (code, network), r in runs.items():
        print(f"{code:16s} {network:9s} final-weight energy {r['final']:.4f} +- {r['error']:.4f} meV per electron")
    print(f"colour scales: density 0 to {density_max:.2f} per a_M^2, g(dr) 0 to {pair_max:.2f}")


if __name__ == "__main__":
    main()
