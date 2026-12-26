"""Compare detectors over five seeds. Run: python -m scripts.run_experiment"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src.experiment import detect, make_data, score, theory

OUT = Path(__file__).resolve().parents[1] / "results"
SEEDS = range(5)


def main():
    OUT.mkdir(exist_ok=True)
    rows = []
    for spike in [3, 4, 5, 6, 8]:
        for seed in SEEDS:
            df = make_data(seed, spike_size=spike)
            for name, flagged in detect(df).items():
                rows.append({"spike_size": spike, "seed": seed, "detector": name,
                             **score(df, flagged)})
    runs = pd.DataFrame(rows)
    grouped = runs.drop(columns="seed").groupby(["spike_size", "detector"])
    grouped.mean().round(5).to_csv(OUT / "detector_mean.csv")
    grouped.std().round(5).to_csv(OUT / "detector_std.csv")

    fig, ax = plt.subplots(figsize=(7, 4.5))
    mean = grouped.mean()["recall_spike"].unstack()
    for name in mean.columns:
        ax.plot(mean.index, mean[name], marker="o", label=name)
    ax.plot(mean.index, [theory(k)[1] for k in mean.index], "k--",
            label="theory, known mean and noise")
    ax.set(xlabel="Spike size (sensor standard deviations)",
           ylabel="Share of spikes found")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "spike_recall.png", dpi=150)

    print(grouped.mean().loc[5].round(4).T.to_string())
    print(mean.round(4).to_string())
    print("theory", {k: round(theory(k)[1], 4) for k in mean.index}, theory(5)[0])
    print("max std", grouped.std().max().round(4).to_dict())


if __name__ == "__main__":
    main()
