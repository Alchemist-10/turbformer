# TurbFormer

TurbFormer is a computational optics research project on recovering structured light after atmospheric turbulence. It uses a Swin Transformer to reconstruct the real and imaginary components of Laguerre–Gaussian beams carrying orbital angular momentum (OAM). The repository includes a paired simulation benchmark, optical baselines, and a [research manuscript draft](research/manuscript.md).

## Research question

When a receiver captures only part of an optical beam, does high OAM purity on one ring indicate that the full beam was recovered? A beam can have the correct azimuthal phase on the sampled ring while its radial profile is wrong. The benchmark therefore reports ring purity, full-field fidelity, and joint angular-and-radial mode accuracy on the same cases.

The main study covers 48 beam modes and 864 simulated observations. It varies turbulence strength, the placement of phase screens, and the receiver aperture on a fixed 50 m path. The saved Swin model is evaluated alongside inverse Fresnel propagation, optical template decoders, and a wrong-radial-mode control. A separate experiment tests the optical methods under simulated receiver noise.

## Findings

- **Ring purity and field fidelity can rank methods differently.** With a 33 mm receiver pupil in the milder distributed-turbulence condition, backpropagation reached 88.74% ring purity and 24.79% full-field fidelity. Swin reached 66.54% ring purity and 33.88% fidelity.
- **Accounting for the receiver pupil helped under stronger turbulence.** In the clipped, distributed condition at nominal `r0 = 0.05 m`, the pupil-aware amplitude decoder reached 87.40% full-field fidelity, compared with 51.11% for coherent matched filtering and 25.09% for the saved Swin model.
- **A second random seed reproduced both findings.** The pupil-aware decoder reached 87.58% fidelity and Swin reached 23.43% in the stronger clipped condition.

[Main results](research/results/oam_audit_2026/summary.csv) · [Fresh-seed results](research/results/fresh_260221/summary.csv) · [Receiver-noise results](research/results/oam_noise_2026/summary.csv)

![Single-ring OAM purity versus full-field fidelity across simulated receiver conditions](research/results/oam_audit_2026/ring_vs_field.png)

The results apply to the simulated complex-field receiver and the known set of single beam modes used in the benchmark. The [manuscript](research/manuscript.md) documents the phase-screen validation and the limits of the simulation.

## Run a fresh benchmark

Use Python 3.12 with PyTorch, torchvision, timm, NumPy, SciPy, h5py, pandas, and Matplotlib. Place `best_model_epoch34.pth` in the repository root or pass its path with `--checkpoint`. The targeted sweep generates new test fields in memory and evaluates the saved model on 96 cases per condition.

Run these commands from the repository root with your Python environment active.

```powershell
python -m research.benchmark --suite sweep --seed 260222 --condition distributed_cropped_r0_0.20 distributed_cropped_r0_0.05 --output research/results/fresh_260222
python -m research.summarize research/results/fresh_260222
```

Use a unique output directory for each run. The summary includes per-case predictions, mean scores, paired differences with bootstrap intervals, and a plot. See the [reproduction guide](research/README.md) for the full benchmark, the legacy dataset, and the receiver-noise experiment.

## Repository guide

| Path | Contents |
| --- | --- |
| [`models/swin_restorer.py`](models/swin_restorer.py) | Swin encoder and complex-field reconstruction decoder |
| [`data/generate_hdf5.py`](data/generate_hdf5.py) | Original Laguerre–Gaussian dataset generator |
| [`train.py`](train.py) | Training and checkpoint entry point |
| [`research/`](research/) | Optical benchmark, statistical analysis, manuscript, and recorded results |

<details>
<summary>Original restoration preview</summary>

The historical evaluation reported 26.25 ms inference per sample and 99.48% mean ring purity on an NVIDIA T4. The research benchmark above uses additional field and mode scores.

![Restored image](screenshots/restoredImagetested.png)

![Test result](screenshots/testresult.jpg)

</details>
