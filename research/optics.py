"""Optical models and diagnostics for the OAM recovery benchmark."""

import numpy as np
from scipy.fft import fft2, ifft2
from scipy.ndimage import map_coordinates

from data.generate_hdf5 import lg_beam, normalize_complex


SIZE = 224
WINDOW_M = 0.10
WAVELENGTH_M = 632.8e-9
DISTANCE_M = 50.0
MODES = [(ell, p) for ell in range(-8, 9) if ell for p in range(3)]


class BeamGrid:
    def __init__(self):
        self.dx = WINDOW_M / SIZE
        axis = np.linspace(-WINDOW_M / 2, WINDOW_M / 2, SIZE)
        self.x, self.y = np.meshgrid(axis, axis, indexing="xy")
        self.radius = np.hypot(self.x, self.y)
        frequencies = np.fft.fftfreq(SIZE, d=self.dx)
        fx, fy = np.meshgrid(frequencies, frequencies, indexing="xy")
        self.f2 = fx**2 + fy**2
        self.angle_grid = np.arange(256) * (2 * np.pi / 256)
        self.templates = np.stack(
            [normalize_complex(lg_beam(self.x, self.y, ell, p)) for ell, p in MODES]
        ).astype(np.complex64)
        flat = self.templates.reshape(len(MODES), -1)
        self.unit_templates = flat / np.linalg.norm(flat, axis=1, keepdims=True)
        self.positive_start = len(MODES) // 2
        self.unit_amplitudes = np.abs(self.unit_templates[self.positive_start :]).copy()
        positive_fields = self.templates[self.positive_start :, SIZE // 2, SIZE // 2 :]
        self.winding_radii = np.argmax(np.abs(positive_fields), axis=1) + 0.5

    def transfer(self, distance_m):
        phase = -np.pi * WAVELENGTH_M * distance_m * self.f2
        return np.exp(1j * phase).astype(np.complex64)

    def nearest_modes(self, fields):
        flat = fields.reshape(len(fields), -1)
        correlations = np.abs(flat @ self.unit_templates.conj().T)
        best = np.argmax(correlations, axis=1)
        return np.array(MODES)[best]

    def receiver_templates(self, pupil):
        forward_fields = propagate(self.templates, self.transfer(DISTANCE_M))
        masked = forward_fields * pupil
        flat = masked.reshape(len(MODES), -1)
        unit = flat / np.linalg.norm(flat, axis=1, keepdims=True)
        return unit.conj().T.copy()

    def template_reconstruction(self, backpropagated):
        return self.amplitude_winding_decoder(
            backpropagated, self.unit_amplitudes.T, self.winding_radii
        )

    def aperture_amplitude_templates(self, receiver_templates, radius_m):
        positive = np.abs(receiver_templates[:, self.positive_start :]).copy()
        profiles = positive.T.reshape(-1, SIZE, SIZE)[:, SIZE // 2, SIZE // 2 :]
        # Keep the sign measurement far enough inside the pupil for interpolation.
        max_index = int(radius_m / self.dx) - 3
        radii = np.argmax(profiles[:, :max_index], axis=1) + 0.5
        return positive, radii

    def amplitude_winding_decoder(self, fields, amplitude_templates, radii):
        amplitudes = np.abs(fields).reshape(len(fields), -1)
        matches = np.argmax(amplitudes @ amplitude_templates, axis=1)
        restored = []
        for field, match in zip(fields, matches, strict=True):
            ring = sample_ring(field, radii[match], self.angle_grid)
            winding = np.angle(np.roll(ring, -1) * ring.conj()).sum()
            template = self.templates[self.positive_start + match]
            restored.append(template if winding >= 0 else template.conj())
        return np.stack(restored)


def propagate(field, transfer):
    return ifft2(fft2(field, axes=(-2, -1)) * transfer, axes=(-2, -1))


class SplitStepChannel:
    """Paired source-plane and three-screen channels with constant integrated strength."""

    SCREEN_COUNT = 3

    def __init__(self, grid):
        self.source_transfer = grid.transfer(DISTANCE_M)
        step = DISTANCE_M / self.SCREEN_COUNT
        self.half_step = grid.transfer(step / 2)
        self.full_step = grid.transfer(step)
        # Kolmogorov phase PSD at unit Fried parameter. The DC term is zero.
        f2 = grid.f2.copy()
        f2[0, 0] = np.inf
        self.fft_amplitude = (
            np.sqrt(0.023 * f2 ** (-11 / 6)) * SIZE**2 / WINDOW_M
        ).astype(np.float32)
        weights = []
        vectors = []
        # Sample three nested low-frequency grids that the FFT misses.
        pixel_axis = (np.arange(SIZE) - (SIZE - 1) / 2) * grid.dx
        px, py = np.meshgrid(pixel_axis, pixel_axis, indexing="xy")
        for level in range(1, 4):
            spacing = 1 / (3**level * WINDOW_M)
            for u in (-1, 0, 1):
                for v in (-1, 0, 1):
                    if (u, v) == (0, 0):
                        continue
                    fx, fy = u * spacing, v * spacing
                    weights.append(np.sqrt(0.023 * np.hypot(fx, fy) ** (-11 / 3)) * spacing)
                    vectors.append(np.exp(2j * np.pi * (fx * px + fy * py)))
        self.subharmonics = (
            np.array(weights)[:, None, None] * np.array(vectors)
        ).astype(np.complex64)

    def draw_screens(self, rng):
        size = (self.SCREEN_COUNT, SIZE, SIZE)
        noise = rng.standard_normal(size, dtype=np.float32)
        noise = noise + 1j * rng.standard_normal(size, dtype=np.float32)
        fine = ifft2(noise * self.fft_amplitude, axes=(-2, -1)).real
        size = (self.SCREEN_COUNT, len(self.subharmonics))
        weights = rng.standard_normal(size, dtype=np.float32)
        weights = weights + 1j * rng.standard_normal(size, dtype=np.float32)
        coarse = np.einsum("sk,khw->shw", weights, self.subharmonics).real
        combined = fine + coarse
        return combined - combined.mean(axis=(-2, -1), keepdims=True)

    def receive(self, clean, unit_screens, r0_m):
        strength = r0_m ** (-5 / 6) / np.sqrt(self.SCREEN_COUNT)
        screens = unit_screens * strength
        source = propagate(clean * np.exp(1j * screens.sum(axis=0)), self.source_transfer)
        distributed = propagate(clean, self.half_step)
        for phase, transfer in zip(
            screens, (self.full_step, self.full_step, self.half_step), strict=True
        ):
            distributed = propagate(distributed * np.exp(1j * phase), transfer)
        return source, distributed


def sample_ring(field, radius_pixels, theta):
    centre_y, centre_x = (np.asarray(field.shape) - 1) / 2
    coords = (
        centre_y + radius_pixels * np.sin(theta),
        centre_x + radius_pixels * np.cos(theta),
    )
    return map_coordinates(field, coords, order=1, prefilter=False)


def ring_purity(field, target_l, *, legacy=False):
    # The historical evaluator repeats 0 at 2π, which spreads energy between bins.
    angles = np.linspace(0, 2 * np.pi, 128, endpoint=legacy)
    ring = sample_ring(field, (field.shape[1] - 1) / 4, angles)
    power = np.abs(np.fft.fft(ring)) ** 2
    return float(power[target_l % len(power)] / max(float(power.sum()), 1e-12))


def fidelity(fields, targets):
    a = fields.reshape(len(fields), -1)
    b = targets.reshape(len(targets), -1)
    numerator = np.abs(np.einsum("bi,bi->b", a.conj(), b)) ** 2
    denominator = np.sum(np.abs(a) ** 2, axis=1) * np.sum(np.abs(b) ** 2, axis=1)
    return np.clip(numerator / np.maximum(denominator, 1e-12), 0, 1)


def capture_fraction(observed, aperture):
    return float(np.sum(np.abs(observed[aperture]) ** 2) / np.sum(np.abs(observed) ** 2))
