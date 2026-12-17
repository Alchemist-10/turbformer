# OAM beam-recovery study

[Read the manuscript draft](manuscript.md). The benchmark evaluates the repository’s saved Swin checkpoint with physics baselines and a controlled wrong-radial-mode substitution. The sweep is balanced across 48 beam modes, with two paired phase realizations per mode. A separate receiver-noise panel uses fresh phase draws.

## Reproduce the benchmark

Run from the repository root using Python 3.12 and an environment with PyTorch, timm, NumPy, SciPy, h5py, pandas, and Matplotlib. The recorded run used the repository’s local CPU environment with PyTorch 2.12.1, timm 1.0.27, NumPy 2.4.6, SciPy 1.18.0, h5py 3.16.0, pandas 3.0.3, and Matplotlib 3.11.0. The two inputs are the existing `test_ood.h5` and `best_model_epoch34.pth`. Loading the checkpoint uses local weights.

```powershell
python -m research.benchmark --output research/results/reproduction_main
python -m research.validate_optics --output research/results/reproduction_main/optics_validation.json
python -m research.summarize research/results/reproduction_main
python -m research.benchmark --suite noise --seed 260220 --skip-swin --output research/results/reproduction_noise
python -m research.summarize research/results/reproduction_noise
```

Use a fresh output path when running the benchmark. `--legacy-per-mode 0` evaluates the entire legacy file. The reported legacy panel samples two cases per mode. The default sweep uses two draws per mode with seed 260217. `--skip-swin` runs the physical methods and controls without model inference.

### Run a fresh test of the two clipped-receiver conditions

The following PowerShell commands generate new simulated receiver fields in memory for both distributed-turbulence conditions with the 33 mm pupil. They evaluate the saved checkpoint and the physics methods on 96 cases per condition. The seed is recorded in the output so the run can be repeated.

```powershell
$oamRun = "research/results/fresh_$(Get-Date -Format yyyyMMdd_HHmmss)"
$oamSeed = Get-Random -Minimum 1 -Maximum 2147483647
.\.venv\Scripts\python.exe -B -m research.benchmark --suite sweep --seed $oamSeed --condition distributed_cropped_r0_0.20 distributed_cropped_r0_0.05 --output $oamRun
if ($LASTEXITCODE -eq 0) {
    .\.venv\Scripts\python.exe -B -m research.summarize $oamRun
}
```

Use seed `260221` to repeat the [recorded fresh run](results/fresh_260221/summary.csv). The run directory contains `settings.json` for inputs and the checkpoint hash, `summary.csv` for purity, fidelity, and accuracy by condition and method, `scored_samples.csv` for individual predictions, and `paired_comparisons.csv` for differences with bootstrap intervals. The summary also generates `ring_vs_field.png` and `ring_vs_field.pdf` for these conditions.

The score columns in the CSVs use fractions, so 0.85 represents 85%. Joint-mode accuracy requires both the angular index `ell` and radial index `p` to be correct. The paired differences use percentage points, calculated as the score of `method` minus the score of `baseline`.

## Result files

- [Main summary](results/oam_audit_2026/summary.csv) and [paired comparisons](results/oam_audit_2026/paired_comparisons.csv)
- [Per-case scores for all methods](results/oam_audit_2026/scored_samples.csv)
- [Ring purity versus field fidelity figure](results/oam_audit_2026/ring_vs_field.pdf)
- [Numerical validation](results/oam_audit_2026/optics_validation.json)
- [Independent noise panel](results/oam_noise_2026/summary.csv)

The recorded Swin run began before the pupil-aware decoders were added. The final summary joins the later physics run by the original case keys and verifies that the received scores came from the same set of inputs. The commands above reproduce the combined study in a single main run.

## Journal fit

[SPIE Optical Engineering](https://journals.spiedigitallibrary.org/journals/optical-engineering/scope-and-details) is the first target for the receiver-aperture and recovery evaluation. Its scope includes atmospheric propagation and optical simulation. [Applied Optics](https://opg.optica.org/content/journal/about/item/ao/) is another candidate for a study with measured complex receiver fields or confirmation against an independently implemented channel.
