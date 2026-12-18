"""Evaluate the trained Swin checkpoint and physics baselines on matched cases."""

import argparse
import csv
import hashlib
import json
from dataclasses import dataclass
from itertools import batched
from pathlib import Path

import h5py
import numpy as np
import torch

from data.generate_hdf5 import normalize_complex
from models.swin_restorer import OAMRestoreNet
from research.optics import (
    DISTANCE_M,
    MODES,
    SIZE,
    BeamGrid,
    SplitStepChannel,
    capture_fraction,
    fidelity,
    propagate,
    ring_purity,
)


APERTURE_RADIUS_M = 0.033
R0_VALUES_M = (0.20, 0.05)
SWEEP_LAYOUTS = ("source", "distributed")
SWEEP_APERTURES = ("open", "cropped")
SWEEP_CONDITIONS = tuple(
    f"{layout}_{aperture}_r0_{r0_m:.2f}"
    for r0_m in R0_VALUES_M
    for layout in SWEEP_LAYOUTS
    for aperture in SWEEP_APERTURES
)


@dataclass(frozen=True)
class Case:
    suite: str
    realization: str
    condition: str
    ell: int
    p: int
    r0_m: float
    captured_power: float
    observed: np.ndarray
    target: np.ndarray


def legacy_cases(path, per_mode, seed):
    rng = np.random.default_rng(seed)
    with h5py.File(path, "r") as dataset:
        metadata = dataset["metadata"][:]
        if not np.allclose(metadata[:, 3], DISTANCE_M):
            raise ValueError("The legacy cases must all use the benchmark distance.")
        selected = []
        for ell, p in MODES:
            pool = np.flatnonzero((metadata[:, 0] == ell) & (metadata[:, 1] == p))
            if len(pool) == 0:
                raise ValueError(f"The legacy set is missing mode {(ell, p)}.")
            subset = rng.choice(pool, min(per_mode, len(pool)), replace=False) if per_mode else pool
            selected.extend(subset)
        for index in sorted(selected):
            ell, p, r0, _ = metadata[index]
            _, real, imaginary = dataset["input"][index]
            gt_real, gt_imaginary = dataset["ground_truth"][index]
            yield Case(
                "legacy",
                str(index),
                "legacy",
                int(ell),
                int(p),
                float(r0),
                1.0,
                real + 1j * imaginary,
                gt_real + 1j * gt_imaginary,
            )


def sweep_cases(grid, repeats, seed):
    channel = SplitStepChannel(grid)
    pupil = grid.radius <= APERTURE_RADIUS_M
    for repeat in range(repeats):
        for index, ((ell, p), target) in enumerate(zip(MODES, grid.templates, strict=True)):
            realization = f"{repeat}-{index}"
            rng = np.random.default_rng(np.random.SeedSequence([seed, repeat, index, 1]))
            screens = channel.draw_screens(rng)
            for r0_m in R0_VALUES_M:
                fields = channel.receive(target, screens, r0_m)
                for layout, field in zip(SWEEP_LAYOUTS, fields, strict=True):
                    captured = capture_fraction(field, pupil)
                    for label, observed, fraction in zip(
                        SWEEP_APERTURES, (field, field * pupil), (1.0, captured), strict=True
                    ):
                        yield Case(
                            "sweep",
                            realization,
                            f"{layout}_{label}_r0_{r0_m:.2f}",
                            ell,
                            p,
                            r0_m,
                            fraction,
                            normalize_complex(observed).astype(np.complex64),
                            target,
                        )


def noise_cases(grid, repeats, seed):
    pupil = grid.radius <= APERTURE_RADIUS_M
    wanted = "distributed_cropped_r0_0.05"
    sources = (case for case in sweep_cases(grid, repeats, seed) if case.condition == wanted)
    for index, case in enumerate(sources):
        rng = np.random.default_rng(np.random.SeedSequence([seed, index, 2]))
        noise = rng.standard_normal(case.observed.shape, dtype=np.float32)
        noise = noise + 1j * rng.standard_normal(case.observed.shape, dtype=np.float32)
        noise *= pupil
        noise *= np.linalg.norm(case.observed) / np.linalg.norm(noise)
        for snr_db in (None, 30, 20, 10):
            label = "noiseless" if snr_db is None else f"snr_{snr_db}db"
            observed = case.observed if snr_db is None else (
                case.observed + noise * 10 ** (-snr_db / 20)
            )
            yield Case(
                "noise", case.realization, f"{wanted}_{label}", case.ell, case.p,
                case.r0_m, case.captured_power, normalize_complex(observed), case.target,
            )


def model_prediction(model, observed, device):
    inputs = np.stack((np.abs(observed) ** 2, observed.real, observed.imag), axis=1)
    with torch.inference_mode():
        prediction = model(torch.from_numpy(inputs).to(device)).cpu().numpy()
    return prediction[:, 0] + 1j * prediction[:, 1]


def score_batch(
    cases, grid, inverse, receiver_templates, aperture_amplitudes, model, device
):
    observed = np.stack([case.observed for case in cases])
    target = np.stack([case.target for case in cases])
    backpropagated = propagate(observed, inverse)
    wrong_radial = np.stack(
        [grid.templates[MODES.index((case.ell, (case.p + 1) % 3))] for case in cases]
    )
    estimated = np.empty_like(observed)
    inverse_amplitude = grid.template_reconstruction(backpropagated)
    aperture_aware = inverse_amplitude.copy()
    amplitude_templates, radii = aperture_amplitudes
    for cropped in (False, True):
        indices = [index for index, case in enumerate(cases) if ("cropped" in case.condition) == cropped]
        if indices:
            correlations = observed[indices].reshape(len(indices), -1) @ receiver_templates[cropped]
            estimated[indices] = grid.templates[np.argmax(np.abs(correlations), axis=1)]
            if cropped:
                aperture_aware[indices] = grid.amplitude_winding_decoder(
                    observed[indices], amplitude_templates, radii
                )
    outputs = {
        "received": observed,
        "backpropagation": backpropagated,
        "template_decoder": inverse_amplitude,
        "receiver_matched_filter": estimated,
        "pupil_aware_amplitude_decoder": aperture_aware,
        "wrong_radial_control": wrong_radial,
        "clean_reference": target,
    }
    if model is not None:
        outputs["swin"] = model_prediction(model, observed, device)

    for method, fields in outputs.items():
        scores = fidelity(fields, target)
        nearest = grid.nearest_modes(fields)
        for case, field, score, (decoded_l, decoded_p) in zip(
            cases, fields, scores, nearest, strict=True
        ):
            yield {
                "suite": case.suite,
                "realization": case.realization,
                "condition": case.condition,
                "ell": case.ell,
                "p": case.p,
                "r0_m": case.r0_m,
                "captured_power": case.captured_power,
                "method": method,
                "predicted_ell": int(decoded_l),
                "predicted_p": int(decoded_p),
                "ring_purity": ring_purity(field, case.ell),
                "legacy_ring_purity": ring_purity(field, case.ell, legacy=True),
                "field_fidelity": float(score),
            }


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--legacy", type=Path, default=Path("test_ood.h5"))
    parser.add_argument("--checkpoint", type=Path, default=Path("best_model_epoch34.pth"))
    parser.add_argument("--suite", choices=("legacy", "sweep", "noise", "all"), default="all")
    parser.add_argument(
        "--condition", nargs="+", choices=SWEEP_CONDITIONS,
        help="Evaluate selected conditions with --suite sweep.",
    )
    parser.add_argument("--legacy-per-mode", type=int, default=2, help="0 uses every legacy case")
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--seed", type=int, default=260217)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--skip-swin", action="store_true")
    args = parser.parse_args()
    if min(args.batch_size, args.repeats, args.threads) < 1 or args.legacy_per_mode < 0:
        parser.error("Batch size, repeats, and threads must be positive. Legacy count can be zero.")
    if args.condition and args.suite != "sweep":
        parser.error("--condition requires --suite sweep.")

    torch.set_num_threads(args.threads)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = None
    if not args.skip_swin:
        model = OAMRestoreNet(pretrained=False)
        state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        model.load_state_dict(state, strict=True)
        model.to(device).eval()

    grid = BeamGrid()
    inverse = grid.transfer(-DISTANCE_M)
    receiver_templates = {
        False: grid.receiver_templates(np.ones_like(grid.radius, dtype=bool)),
        True: grid.receiver_templates(grid.radius <= APERTURE_RADIUS_M),
    }
    aperture_amplitudes = grid.aperture_amplitude_templates(
        receiver_templates[True], APERTURE_RADIUS_M
    )
    settings = {
        **vars(args),
        "torch": str(torch.__version__),
        "numpy": np.__version__,
        "device": str(device),
        "checkpoint_sha256": sha256(args.checkpoint) if model is not None else None,
        "aperture_radius_m": APERTURE_RADIUS_M,
        "distance_m": DISTANCE_M,
        "grid_size": SIZE,
        "sweep_r0_m": R0_VALUES_M,
    }
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "settings.json").write_text(json.dumps(settings, default=str, indent=2))
    suites = {
        "legacy": legacy_cases(args.legacy, args.legacy_per_mode, args.seed),
        "sweep": sweep_cases(grid, args.repeats, args.seed),
        "noise": noise_cases(grid, args.repeats, args.seed),
    }
    selected_suites = ("legacy", "sweep") if args.suite == "all" else (args.suite,)
    with (args.output / "samples.csv").open("x", newline="", encoding="utf-8") as stream:
        writer = None
        for suite in selected_suites:
            cases = suites[suite]
            if args.condition:
                conditions = set(args.condition)
                cases = (case for case in cases if case.condition in conditions)
            count = 0
            for batch_number, batch in enumerate(batched(cases, args.batch_size), start=1):
                for row in score_batch(
                    batch, grid, inverse, receiver_templates, aperture_amplitudes, model, device
                ):
                    if writer is None:
                        writer = csv.DictWriter(stream, fieldnames=list(row))
                        writer.writeheader()
                    writer.writerow(row)
                stream.flush()
                count += len(batch)
                if batch_number % 8 == 0:
                    print(f"{suite}: {count} cases", flush=True)
            print(f"{suite}: complete, {count} cases", flush=True)
    (args.output / "complete").touch()


if __name__ == "__main__":
    main()
