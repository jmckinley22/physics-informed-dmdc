"""Publication-style experiment figures."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def eigenvalue_comparison(reference, dmd, dmdc, path):
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.add_patch(plt.Circle((0, 0), 1, fill=False, color="0.5", linestyle="--"))
    for values, label, marker in [(reference, "Open-loop A", "o"), (dmd, "Standard DMD", "x"), (dmdc, "Known-B DMDc", "s")]:
        ax.scatter(np.real(values), np.imag(values), label=label, marker=marker, s=55)
    ax.set(xlabel="Real part", ylabel="Imaginary part", title="Eigenvalues of identified dynamics")
    ax.axhline(0, color="0.8", lw=.7); ax.axvline(0, color="0.8", lw=.7); ax.legend(); ax.set_aspect("equal")
    fig.tight_layout(); Path(path).parent.mkdir(parents=True, exist_ok=True); fig.savefig(path, dpi=180); plt.close(fig)

def timeseries(time, series, labels, ylabel, path, title):
    fig, ax = plt.subplots(figsize=(8, 4))
    for y, label in zip(series, labels): ax.plot(time, y, label=label)
    ax.set(xlabel="Time step", ylabel=ylabel, title=title); ax.grid(alpha=.25); ax.legend()
    fig.tight_layout(); Path(path).parent.mkdir(parents=True, exist_ok=True); fig.savefig(path, dpi=180); plt.close(fig)
