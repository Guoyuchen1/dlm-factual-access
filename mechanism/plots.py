"""Figures for the mechanism analyses (matplotlib imported lazily)."""

import numpy as np

PANELS = [("block", "Hidden state (full block)"), ("attn", "Attention only"),
          ("mlp", "FF/MLP only")]
COLORS = {"subject": "tab:red", "relation": "tab:green", "other": "tab:blue",
          "prefix": "tab:blue", "mask": "tab:cyan", "object": "tab:cyan"}


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def role_curves(curves, path, title, xlabel="Layer"):
    """curves: {kind: {role: [n_layers]}} -> three panels (block / attn / mlp)."""
    plt = _plt()
    fig, axes = plt.subplots(1, 3, figsize=(18, 5), sharey=True)
    for ax, (kind, name) in zip(axes, PANELS):
        for role, ys in curves[kind].items():
            ax.plot(np.arange(len(ys)), ys, "o-", ms=3, label=role, color=COLORS.get(role))
        ax.axhline(0, color="gray", ls="--", alpha=0.5)
        ax.set(title=name, xlabel=xlabel, ylabel="Average indirect effect")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def layer_curves(series, path, title):
    """series: {label: (mean[n_layers], sem[n_layers])}."""
    plt = _plt()
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for label, (m, s) in series.items():
        x = np.arange(len(m))
        ax.plot(x, m, "o-", ms=3, label=label)
        ax.fill_between(x, m - s, m + s, alpha=0.2)
    ax.axhline(0, color="gray", ls="--", alpha=0.5)
    ax.set(xlabel="Layer", ylabel="Indirect effect", title=title)
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def grouped_bars(groups, path, title, ylabel="Indirect effect"):
    """groups: {group: {bar: (mean, sem)}} -> grouped bar chart."""
    plt = _plt()
    names = list(groups)
    bars = list(dict.fromkeys(b for g in groups.values() for b in g))
    w = 0.8 / len(bars)
    fig, ax = plt.subplots(figsize=(max(6, 1.6 * len(names)), 4.5))
    for i, b in enumerate(bars):
        ms = [groups[g].get(b, (np.nan, 0))[0] for g in names]
        ss = [groups[g].get(b, (np.nan, 0))[1] for g in names]
        xs = np.arange(len(names)) + i * w
        ax.bar(xs, ms, w, yerr=ss, capsize=3, label=b)
        for x, m in zip(xs, ms):
            if np.isfinite(m):
                ax.text(x, m, f"{m:.3f}", ha="center", va="bottom", fontsize=7)
    ax.set_xticks(np.arange(len(names)) + w * (len(bars) - 1) / 2)
    ax.set_xticklabels(names, rotation=15)
    ax.set(ylabel=ylabel, title=title)
    ax.grid(axis="y", alpha=0.3)
    if len(bars) > 1:
        ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def heatmaps(grids, labels, path, title):
    """grids: {kind: [n_layers, n_cols]} on the role-aligned grid."""
    plt = _plt()
    fig, axes = plt.subplots(1, 3, figsize=(21, 7))
    for ax, (kind, name), cmap in zip(axes, PANELS, ["Purples", "Greens", "Reds"]):
        m = grids[kind]
        pos = m[m > 0]
        vmax = max(0.03, float(np.percentile(pos, 99))) if len(pos) else 0.03
        im = ax.imshow(m, aspect="auto", origin="lower", cmap=cmap, vmin=0, vmax=vmax,
                       interpolation="nearest")
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels, rotation=55, ha="right", fontsize=7)
        ax.set(title=name, xlabel="Token position (role-aligned)", ylabel="Layer")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="AIE")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
