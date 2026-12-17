# Single-ring orbital-angular-momentum purity and complex-field fidelity in turbulent Laguerre–Gaussian beam recovery

## Abstract

Single-ring orbital angular momentum (OAM) purity measures azimuthal structure at one radius. Its relationship to full complex-field recovery matters when optical receivers collect only part of a beam. We evaluated a fixed Swin restorer, inverse Fresnel propagation, and closed-set optical decoders on 96 archived and 768 newly simulated Laguerre–Gaussian beam observations. Deliberately substituting the wrong radial mode yielded nearly 100% ring purity with 28.13% mean full-field fidelity. In a distributed-turbulence condition with a 33 mm receiver pupil, backpropagation had higher mean ring purity than Swin (88.74% and 66.54%), and Swin had higher mean field fidelity (33.88% and 24.79%). At the lower nominal Fried parameter, a pupil-aware amplitude and phase-winding decoder reached 87.40% mean fidelity, compared with 51.11% for coherent matched filtering and 25.09% for the saved Swin model. The amplitude decoder retained higher mean fidelity than the matched filter at 10 dB in a separate simulated noise panel. These results motivate reporting radial-mode accuracy and full-field fidelity alongside ring purity when benchmarking closed-set optical receivers.

## Introduction

Atmospheric turbulence redistributes optical power across orbital angular momentum (OAM) modes and alters the spatial field at the receiver. Neural correction of vortex beams has been demonstrated with convolutional models, and recent receiver studies include transformer-based intensity restoration and soft demodulation [1, 2]. Radial-mode changes due to turbulence are already documented [3]. In 2026, Jiang et al. used azimuthal spectra evaluated across spatial annuli to characterize where turbulence affects a probe beam [4].

The evaluation question here is whether single-ring OAM purity and source-field fidelity agree about which recovery method performs better. The experiments compare a fixed Swin checkpoint with inverse propagation and three closed-set optical decoders. A paired simulation varies turbulence strength, perturbation location, and receiver aperture while keeping the transmitted modes and path length fixed.

## Why the two metrics can disagree

At the launch plane, an ideal centered Laguerre–Gaussian (LG) mode has the form $U_{\ell,p}(r,\theta)=A_{\ell,p}(r)e^{i\ell\theta}$, where $\ell$ determines the azimuthal phase and $p$ determines the radial profile. On a centered circle where $A_{\ell,p}(r)\ne 0$, the azimuthal Fourier series of the field has a single occupied bin at $\ell$. Normalizing that bin by the sum over bins cancels the radial amplitude. Every radial order with the same $\ell$ therefore has unit ideal ring purity on such a circle. This argument also applies to arbitrary radial profiles multiplied by the same azimuthal phase factor.

Full-field fidelity is the squared magnitude of the complex inner product between the estimated and target fields, divided by the product of their energies, evaluated over the launch-plane grid. It is invariant to global phase and overall amplitude scaling. A field can therefore have high ring purity and low fidelity when it has the correct azimuthal phase and an inaccurate radial profile, or when the sampled ring omits errors elsewhere in the field.

## Methods

### Input fields and legacy evaluation

The source library uses 48 LG modes with $\ell\in\{-8,\ldots,-1,1,\ldots,8\}$, $p\in\{0,1,2\}$, and a 30 mm waist parameter. The field of view is 100 mm square with $224\times224$ samples. Wavelength is 632.8 nm and the propagation distance is 50 m. The target is the unperturbed source-plane field. The archived Swin checkpoint takes three maps derived from the simulated receiver field $V$, namely $\lvert V\rvert^2$, $\operatorname{Re} V$, and $\operatorname{Im} V$. The legacy assessment draws two test realizations per mode without replacement from the existing archive. This archive uses fresh phase draws and reuses the training beam library and distance. The legacy test and training turbulence ranges overlap.

### Paired propagation and aperture sweep

Two fresh phase realizations are generated for each mode. Within each realization the same three independent phase draws are reused across eight conditions. The propagation uses FFT Fresnel transfer functions on a finite periodic grid. The screens are drawn from a discrete Kolmogorov phase spectrum with three low-frequency subharmonic levels [5]. The nominal total Fried parameter is 0.20 m or 0.05 m. Each of the three increments has one third of the nominal integrated phase strength, so their sum gives the phase of the equivalent source screen.

In the source-screen condition, the summed screen is applied at the launch plane. In the distributed condition, the increments are applied at the midpoints of three equal intervals. Each receiver field is analyzed with the full square grid and after clipping it with a centered circular pupil of radius 33 mm. The captured intensity fraction is recorded before peak normalization. The receiver fields contain simulated, noiseless complex measurements and share a fixed nominal beam axis.

A separate sensitivity analysis uses two fresh phase realizations per mode for the stronger distributed channel with the circular pupil. It compares the physical methods using circular complex Gaussian noise added to the simulated measurements inside the pupil. The same noise draw is scaled to receiver signal-to-noise ratios of 30, 20, and 10 dB, defined as the ratio of signal energy to noise energy inside the pupil. A noiseless observation from each realization supplies a paired control.

### Recovery and scoring

The Swin model uses the existing checkpoint with frozen weights. Nominal backpropagation reverses the 50 m Fresnel operator. The amplitude-and-winding decoder uses that backpropagated field, matches its amplitude to the candidate LG magnitudes, and takes the sign of the azimuthal phase winding on an energetic ring. The aperture-aware matched filter propagates the clean LG candidates to the receiver, applies the same pupil used for the observation, and selects the candidate with the largest normalized complex overlap. The pupil-aware amplitude decoder matches the measured amplitude to the magnitudes of the propagated and clipped candidates and measures the winding on the observed field inside the pupil. For an open receiver it uses the backpropagated amplitude and winding. Each decoder returns the corresponding clean template. The physical baselines use the nominal propagation geometry and fixed source alphabet, with phase-screen realizations and labels hidden during recovery.

Ring purity uses 128 unique, equally spaced angles at a radius of one quarter of the image width. A legacy score that duplicates the first angular sample is exported for comparison with the original evaluator. Joint-mode accuracy uses the label of the highest-overlap clean template on the output grid. The negative control uses $(\ell,(p+1)\bmod 3)$ for each target. The analysis reports the fraction of cases with ring purity at least 95% and full-field fidelity below 90%, using these thresholds as descriptive cutoffs. For paired mean differences, percentile intervals resample the 48 mode blocks 5,000 times with all realizations and methods kept together within each block.

### Numerical checks

On 128 independent three-screen draws, the empirical phase structure function at nominal $r_0=0.05$ m was 12–27% below the infinite-screen Kolmogorov expression over lag distances from 1.79 to 21.43 mm. The Fried parameters therefore label nominal simulation settings. Relative power errors before clipping stayed below $1.2\times10^{-7}$ in the numerical check. Without a phase screen, the source-plane and distributed paths agreed to a complex-field RMS difference of $1.2\times10^{-7}$ on the checked mode. The validation script and output record the tested distances and phase statistics.

## Results

### Ring purity and full-field fidelity

Across the 96 legacy cases, Swin yielded 99.99% mean field fidelity and the amplitude-and-winding decoder yielded 100.00% to two decimal places. Both decoded all 96 joint modes correctly. For the wrong-radial control, the corrected ring score was nearly 100%, the historical score was 99.49%, and the mean field fidelity was 28.13%. The control varied the radial order across a finite computational window, which accounts for the nonzero overlap between some radial modes.

Under distributed turbulence at nominal $r_0=0.20$ m, adding the pupil reduced the mean captured power to 27.94%. Clipped-field backpropagation yielded 88.74% mean ring purity and 24.79% mean full-field fidelity. Swin yielded 66.54% ring purity and 33.88% fidelity. The paired Swin-minus-backpropagation difference was −22.20 percentage points in purity (95% bootstrap interval −33.37 to −12.41) and +9.10 points in fidelity (6.23 to 12.30). The metrics placed the two methods in opposite order on 35 of 96 cases where both differences were at least one percentage point. In this condition, 31 of 96 Swin outputs and 20 of 96 backpropagated outputs reached 95% ring purity with fidelity below 90%.

![Single-ring purity and full-field fidelity for individual cases](results/oam_audit_2026/ring_vs_field.png)

**Figure 1.** Each point is an output on a paired case. The shaded region identifies ring purity of at least 95% and full-field fidelity below 90%. The two pupil conditions use the distributed three-screen geometry. Multiple template-decoded fields can share the same coordinates because the decoders return members of the same discrete source library.

### Aperture-aware decoding

The open-receiver amplitude-and-winding decoder recovered every joint mode in the sweep. In the distributed, clipped condition at nominal $r_0=0.05$ m, its joint accuracy fell to 8.33% because its amplitude templates still represented an open receiver. Incorporating the known pupil in the amplitude templates and measuring winding inside the pupil increased accuracy to 85.42%. Mean fidelity was 87.40%, which exceeded the pupil-aware coherent matched filter by 36.29 percentage points (95% bootstrap interval 23.22 to 48.61). This advantage depended on the turbulence setting. At nominal $r_0=0.20$ m, the coherent matched filter recovered all 96 joint modes in the distributed, clipped condition. The pupil-aware amplitude decoder recovered 82.

| Distributed-channel condition | Recovery method | Mean ring purity (%) | Mean fidelity (%) | Joint-mode accuracy (%) |
| --- | --- | ---: | ---: | ---: |
| Pupil, nominal $r_0=0.20$ m | Backpropagation | 88.74 | 24.79 | 50.00 |
| | Swin | 66.54 | 33.88 | 42.71 |
| | Amplitude-and-winding decoder | 15.62 | 8.35 | 8.33 |
| | Coherent matched filter | 100.00 | 100.00 | 100.00 |
| | Pupil-aware amplitude decoder | 90.62 | 88.90 | 85.42 |
| Pupil, nominal $r_0=0.05$ m | Backpropagation | 38.55 | 10.60 | 29.17 |
| | Swin | 50.87 | 25.09 | 35.42 |
| | Amplitude-and-winding decoder | 12.50 | 8.40 | 8.33 |
| | Coherent matched filter | 56.25 | 51.11 | 47.92 |
| | Pupil-aware amplitude decoder | 88.54 | 87.40 | 85.42 |

**Table 1.** Each condition uses 96 paired observations. The complete summary includes the four open-receiver conditions and the two clipped source-screen conditions.

In the separate noise panel, the pupil-aware amplitude decoder yielded 87.66% fidelity at 20 dB and 67.12% at 10 dB. The coherent matched filter had 48.00% fidelity at both levels. At 10 dB the paired difference was 19.12 percentage points (95% bootstrap interval 2.74 to 35.82). Performance under lower signal-to-noise ratios, detector-specific noise, and phase-calibration error remains unresolved.

## Discussion

The rank reversal follows from the physical observables. Backpropagation can preserve a consistent angular phase on one ring after the pupil has removed much of the radial profile. Under stronger phase perturbations, the coherent matched filter may be sensitive to phase errors across its full support. The amplitude decoder discards that phase information during profile matching and uses the measured phase only for winding. The two decoders consequently have different error modes. The synthetic comparisons support reporting purity, joint-mode accuracy, and field fidelity together, with receiver capture reported separately from normalized fidelity.

This study uses a known, centered library of single LG modes, a fixed path length, the same wavelength and waist in every case, and one frozen learned model trained on source-screen data. The closed-set decoders can emit exact templates by construction. Accordingly, the result applies to identification and reconstruction within that source library. The simulation does not establish performance on coherent mode superpositions, unknown beam waists, measured wavefronts, or a restoration model retrained for partial-aperture inputs. The measured structure-function bias also limits physical interpretation of the nominal Fried parameters. Independent propagation or bench measurements would test whether the ranking reversal and the aperture-aware result persist under different channel and receiver assumptions.

## Reproducibility

The source data, weights, and seeds are recorded in the benchmark settings. The archived checkpoint is identified by its SHA-256 digest. The per-case output retains the mode, condition, realization, energy capture, decoded mode, and both field scores. See the [experiment instructions](README.md) for exact commands and file locations.

## References

1. J. Liu et al., “Deep learning based atmospheric turbulence compensation for orbital angular momentum beam distortion and communication,” *Optics Express* **27**, 16671–16688 (2019). [Article](https://doi.org/10.1364/OE.27.016671)
2. P. Wang et al., “Physics-aware restoration and calibrated soft demodulation for turbulence-degraded OAM mode recognition,” *Applied Optics* **65**, 10044–10056 (2026). [Article](https://doi.org/10.1364/AO.605566)
3. Y. Feng et al., “Characterizing the radial content of orbital-angular-momentum photonic states impaired by weak-to-strong atmospheric turbulence,” *Optics Express* **24**, 19713 (2016). [Article](https://doi.org/10.1364/OE.24.019713)
4. W. Jiang, M. Cheng, L. Guo, and A. Forbes, “Spatially-resolved atmospheric turbulence sensing with two-dimensional orbital angular momentum spectroscopy,” *Communications Physics* **9**, 159 (2026). [Article](https://doi.org/10.1038/s42005-026-02587-7)
5. R. G. Lane, A. Glindemann, and J. C. Dainty, “Simulation of a Kolmogorov phase screen,” *Waves in Random Media* **2**, 209–224 (1992). [Article](https://doi.org/10.1088/0959-7174/2/3/003)
