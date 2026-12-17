"""Check the phase structure function and numerical propagation of the sweep."""

import argparse
import json
from pathlib import Path

import numpy as np

from research.optics import DISTANCE_M, BeamGrid, SplitStepChannel, fidelity, propagate


def power(field):
    return float(np.sum(np.abs(field) ** 2, dtype=np.float64))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--draws", type=int, default=128)
    args = parser.parse_args()
    if args.draws < 2:
        parser.error("Use at least two independent phase-screen draws.")

    rng = np.random.default_rng(260219)
    grid = BeamGrid()
    channel = SplitStepChannel(grid)
    r0_m = 0.05
    lags = (4, 8, 16, 32, 48)
    statistics = np.zeros((args.draws, len(lags)))
    conservation = []
    target = grid.templates[0]
    for i in range(args.draws):
        screens = channel.draw_screens(rng)
        phase = screens.sum(axis=0) * (r0_m ** (-5 / 6) / np.sqrt(channel.SCREEN_COUNT))
        for j, lag in enumerate(lags):
            dx = phase[:, lag:] - phase[:, :-lag]
            dy = phase[lag:, :] - phase[:-lag, :]
            statistics[i, j] = (np.mean(dx**2) + np.mean(dy**2)) / 2
        fields = channel.receive(target, screens, r0_m)
        conservation.append([abs(power(field) / power(target) - 1) for field in fields])

    distance = np.asarray(lags) * grid.dx
    expected = 6.88 * (distance / r0_m) ** (5 / 3)
    zero_screens = np.zeros_like(screens)
    source, distributed = channel.receive(target, zero_screens, r0_m)
    reversed_field = propagate(source, grid.transfer(-DISTANCE_M))
    result = {
        "draws": args.draws,
        "r0_m": r0_m,
        "structure_function": [
            {
                "lag_m": float(distance[j]),
                "kolmogorov_rad2": float(expected[j]),
                "observed_rad2": float(statistics[:, j].mean()),
                "standard_error_rad2": float(statistics[:, j].std(ddof=1) / np.sqrt(args.draws)),
            }
            for j in range(len(lags))
        ],
        "max_relative_power_error_source": float(np.asarray(conservation)[:, 0].max()),
        "max_relative_power_error_distributed": float(np.asarray(conservation)[:, 1].max()),
        "no_turbulence_source_vs_distributed_rms": float(np.sqrt(np.mean(abs(source - distributed) ** 2))),
        "no_turbulence_inverse_fidelity": float(fidelity(reversed_field[None], target[None])[0]),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)


if __name__ == "__main__":
    main()
