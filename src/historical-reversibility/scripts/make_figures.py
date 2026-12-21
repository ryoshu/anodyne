"""Plot reversibility, mechanism contrasts, or horizon scaling from result JSON."""

import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path

from src.eval import summarize_subset


def mean_sd(values):
    return statistics.mean(values), statistics.stdev(values) if len(values) > 1 else 0.0


def fixed_paraphrase_summary(checkpoint, panel):
    if "B_fixed_paraphrase" in checkpoint:
        return checkpoint["B_fixed_paraphrase"]
    return summarize_subset(checkpoint.get("B_paraphrase", {"rows": []}), panel)


def plot_horizon(plt, results):
    points = defaultdict(lambda: defaultdict(list))
    for result in results:
        name = result["design"]["condition"]
        panel = result.get("retained_panel_ids")
        if panel is None:
            panel_size = min(100, min(map(int, result["horizons"])))
            panel = result["design"]["retained_ids"][:panel_size]
        for n, endpoint in result["horizons"].items():
            post = endpoint["post_deletion"]
            fixed_post = fixed_paraphrase_summary(post, panel)
            fixed_ref = fixed_paraphrase_summary(endpoint["retain"], panel)
            recall_gap, turnover = None, None
            if fixed_post["items"]:
                recall_gap = 100 * (fixed_post["accuracy"] - fixed_ref["accuracy"])
                turnover = 100 * (fixed_post["lost"] + fixed_post["gained"]) / fixed_post["items"]
            points[name][int(n)].append((post["A_paraphrase"]["kl"], recall_gap, turnover))
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), layout="constrained")
    for name, horizon in sorted(points.items()):
        x = sorted(horizon)
        for i, ax in enumerate(axes):
            values = [[point[i] for point in horizon[n] if point[i] is not None] for n in x]
            means, sd = zip(*(mean_sd(v) if v else (float("nan"), 0) for v in values))
            ax.errorbar(x, means, yerr=sd, marker="o", capsize=3, label=name.replace("_", " "))
            ax.set_xlabel("Retained edits")
    axes[0].set_ylabel("Expired paraphrase KL (nats)")
    axes[1].set_ylabel("Fixed B paraphrase recall gap (pp)")
    axes[2].set_ylabel("Fixed B paraphrase probes flipped (%)")
    axes[0].legend(frameon=False)
    return fig


def plot_conditions(plt, results, kind):
    groups = defaultdict(list)
    for result in results:
        n = str(max(map(int, result["horizons"])))
        groups[result["design"]["condition"]].append(result["horizons"][n])
    if kind == "levels":
        metrics = [
            ("Rollback error / expired write norm", lambda ep: ep["weights"]["relative_deletion_error"]),
            ("Expired recall change after deletion", lambda ep: ep["post_deletion"]["A_canonical"]["accuracy"]
             - ep["pre_deletion"]["A_canonical"]["accuracy"]),
            ("Expired paraphrase KL (nats)", lambda ep: ep["post_deletion"]["A_paraphrase"]["kl"]),
        ]
    else:
        metrics = [
            ("Wake residual norm", lambda ep: ep["weights"]["norms"]["wake"]),
            ("Sleep residual norm", lambda ep: ep["weights"]["norms"]["sleep"]),
            ("Expired paraphrase KL (nats)", lambda ep: ep["post_deletion"]["A_paraphrase"]["kl"]),
        ]
    fig, axes = plt.subplots(1, len(metrics), figsize=(13, 4), layout="constrained", sharey=True)
    labels = [name.replace("_", " ") for name in sorted(groups)]
    for ax, (title, metric) in zip(axes, metrics):
        summaries = []
        for name in sorted(groups):
            values = [value for ep in groups[name] if (value := metric(ep)) is not None]
            summaries.append(mean_sd(values) if values else (float("nan"), 0))
        means, sd = zip(*summaries)
        ax.barh(labels, means, xerr=sd, capsize=3)
        ax.set_xlabel(title)
    return fig


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--kind", choices=("horizon", "levels", "mechanism"), default="horizon")
    p.add_argument("--results", type=Path)
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    import matplotlib.pyplot as plt

    default_dir = "factorial" if args.kind == "levels" else args.kind
    result_dir = args.results or Path("results") / default_dir
    output = args.output or Path("figures") / f"{args.kind}.png"
    results = []
    for path in sorted(result_dir.glob("*.json")):
        result = json.loads(path.read_text())
        if "horizons" in result:
            results.append(result)
    if not results:
        p.error(f"no experiment results in {result_dir}")
    fig = plot_horizon(plt, results) if args.kind == "horizon" else plot_conditions(plt, results, args.kind)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180)


if __name__ == "__main__":
    main()
