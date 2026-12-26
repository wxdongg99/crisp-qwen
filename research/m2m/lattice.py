"""Normal-only spatial counterpart to the motion reliability experiment.

The translated observations are other repeating cells of one synthetic
photograph. These estimates must precede anomaly insertion: correcting
periodicity after editing can remove a genuine bend. This module only uses
the supplied RGB image, never a stored template or a test annotation.
"""

import cv2
import numpy as np
from scipy.optimize import least_squares

from crisp_qwen.core.io import require
from research.m2m.references import quantize

N = 256
Y, X = np.mgrid[:N, :N].astype("f")


def blur(x, sigma):
    return cv2.GaussianBlur(x, (0, 0), sigma)


def gray(image):
    return cv2.cvtColor(image, cv2.COLOR_RGB2GRAY).astype("f")


def harmonic_pair(image):
    """Two non-collinear spectral peaks, refined by quadratic interpolation in log amplitude."""
    z = gray(image)
    high = z - blur(z, 8)
    window = np.hanning(N)
    amp = abs(np.fft.fftshift(np.fft.fft2(high * np.outer(window, window), s=(2 * N, 2 * N))))
    a = amp[N - 70 : N + 71, N - 70 : N + 71]
    row, col = np.mgrid[-70:71, -70:71]
    radius = np.hypot(row, col)
    keep = ((row > 0) | ((row == 0) & (col > 0))) & (radius > 10) & (radius < 65)
    peaks = (a >= cv2.dilate(a, np.ones((9, 9), "uint8"))) & keep & (a > 1e-6)
    axes = []
    for i, j in np.argwhere(peaks)[np.argsort(-a[peaks])]:
        centre = np.log(a[i, j] + 1.0e-6)
        left, right, up, down = np.log(a[[i, i, i - 1, i + 1], [j - 1, j + 1, j, j]] + 1.0e-6)

        def offset(lo, hi):
            return (lo - hi) / 2 / (lo + hi - 2 * centre + 1.0e-12)

        f = np.array([j - 70 + offset(left, right), i - 70 + offset(up, down)], "f") / (2 * N)
        if axes and abs(f @ axes[0]) / (np.linalg.norm(f) * np.linalg.norm(axes[0])) > 0.78:
            continue
        axes.append(f)
        if len(axes) == 2:
            return np.stack(axes)
    return None


def observe(image):
    """Return None on weak, poorly distributed or nonperiodic evidence."""
    require(image.shape == (N, N, 3) and image.dtype == np.uint8, "Expected 256 px RGB bytes")
    frequencies = harmonic_pair(image)
    if frequencies is None:
        return None
    z = gray(image)
    v = z - blur(z, 7)
    win = np.hanning(N)
    power = abs(np.fft.fftshift(np.fft.fft2(v * np.outer(win, win)))) ** 2
    phases = []
    amplitudes = []
    for f in frequencies:
        disk = (X - N / 2 - N * f[0]) ** 2 + (Y - N / 2 - N * f[1]) ** 2 < 2.5**2
        if 2 * power[disk].sum() < 0.035 * power.sum():
            return None
        t = np.float32(2 * np.pi) * (f[0] * X + f[1] * Y)
        width = 0.48 / np.linalg.norm(f)
        c = blur(v * np.cos(t), width)
        s = blur(v * np.sin(t), width)
        magnitude = np.hypot(s, c)
        if 2 * np.median(magnitude) ** 2 < 0.075 * (np.var(v) + 0.01):
            return None
        origin = np.arctan2(-s[24:-24, 24:-24].mean(), -c[24:-24, 24:-24].mean())
        cycles = (np.arctan2(-s, -c) - origin) / (2 * np.pi)
        phases.append(cycles - np.round(cycles))
        amplitudes.append(magnitude)
    return frequencies, np.stack(phases), np.stack(amplitudes)


def local_reference(image, translations):
    """Estimate a centre from pairs of opposing neighbours that agree with each other."""
    num = np.zeros_like(image)
    den = np.zeros_like(X)
    errors = []
    p, q = translations.T
    for a, b in (p, q, p + q, p - q):
        valid = (X > abs(a) + 1) & (X < 254 - abs(a)) & (Y > abs(b) + 1) & (Y < 254 - abs(b))
        left = cv2.remap(image, X + a, Y + b, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT_101)
        right = cv2.remap(image, X - a, Y - b, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT_101)
        error = blur(((left - right) ** 2).mean(2), 1.3)
        weight = valid.astype("f") / (100 + error)
        num += (left + right) * (0.5 * weight)[..., None]
        den += weight
        errors.append(np.where(valid, error, np.inf))
    pred = np.where((den > 0)[..., None], num / np.maximum(1.0e-9, den)[..., None], image)
    signal = blur(((image - pred) ** 2).mean(2), 1.5)
    gain = np.maximum(0, 1 - (40 + 0.8 * np.min(errors, axis=0)) / (signal + 1.0e-6))
    return image + (pred - image) * gain[..., None]


def phase_reference(image, axes, phase, amplitude):
    """Bilinearly accumulate a phase cell on four strips and read only from remote strips."""
    smooth = blur(image, 10)
    texture = image - smooth
    u, v = [(f[0] * X + f[1] * Y) * 40 for f in axes]
    src = np.stack((u, v)) - phase * 40
    ix, iy = np.floor(src).astype("int32")
    dx, dy = src[0] - ix, src[1] - iy
    weights = np.sqrt(amplitude.prod(0))
    weights = np.clip((weights / (np.median(weights) + 1e-4)) ** 2, 0.1, 3)
    bins = []
    for i, wx in enumerate([1 - dx, dx]):
        for j, wy in enumerate([1 - dy, dy]):
            bins.append(((ix + i) % 40 + ((iy + j) % 40) * 40, wx * wy * weights))
    y = np.zeros_like(image)
    den = np.zeros_like(X)
    for index in (X, N - 1 - X, Y, N - 1 - Y):
        # The first contributing readout is 17 pixels beyond the strip's final donor coordinate.
        use = index < 96
        acc = np.zeros((1600, 4))
        flat = texture[use]
        for target, wt in bins:
            dst = target[use]
            w = wt[use]
            acc[:, 3] += np.bincount(dst, w, minlength=1600)
            for k in range(3):
                acc[:, k] += np.bincount(dst, w * flat[:, k], minlength=1600)
        tile = blur(
            np.pad(acc.reshape(40, 40, 4).astype("f"), ((3, 3), (3, 3), (0, 0)), mode="wrap"), 0.55
        )[3:-3, 3:-3]
        template = tile[:, :, :3] / np.maximum(0.05, tile[:, :, 3:])
        proposal = cv2.remap(template, u, v, cv2.INTER_CUBIC, borderMode=cv2.BORDER_WRAP)
        gain = np.clip((index - 111) / 64, 0, 1)
        y += gain[..., None] * proposal
        den += gain
    estimate = y / den[..., None]
    return smooth, texture, estimate - estimate.mean((0, 1))


def orders(rgb):
    z = gray(rgb)
    grad = np.stack([cv2.Sobel(z, -1, 1, 0, scale=0.125), cv2.Sobel(z, -1, 0, 1, scale=0.125)])
    return z - blur(z, 7), grad, cv2.Laplacian(z, -1)


def match(smooth, texture, estimate, *, order=2):
    """Fit three nonnegative gains against observed RMS in orders zero through two."""
    low = blur(estimate, 2.8)
    mid = blur(estimate, 0.87)
    bands = (low, mid - low, estimate - mid)
    target = orders(smooth + texture)
    basis = [orders(b) for b in bands]
    gram = []
    for i in range(order + 1):
        scale = max(0.1, np.sqrt(np.mean(target[i] ** 2)))
        d = np.stack([a[i].ravel() for a in basis]) / scale
        gram.append((d @ d.T) / d.shape[1])

    def errors(w):
        energy = np.einsum("i,kij,j->k", w, np.stack(gram), w)
        return np.r_[np.sqrt(energy.clip(1.0e-9)) - 1, 0.035 * (w - 1)]

    gains = least_squares(
        errors, [1.0, 1.0, 1.0], bounds=([0.45, 0.65, 0.75], [1.8, 3.0, 5.0]), max_nfev=24
    ).x
    return smooth + sum(k * b for k, b in zip(gains, bands))


def correct_normal(image, *, policy="adaptive"):
    """Return an RGB normal candidate and a record of the decision. Never pass an edited photo."""
    require(
        policy in ("adaptive", "local", "global", "value", "first", "misaligned"),
        "Unknown lattice policy",
    )
    obs = observe(image)
    if obs is None:
        return image.copy(), dict(accepted=False, blend=0.0)
    axes, phase, amp = obs
    amount = float(np.percentile(np.abs(phase), 80))
    blend = float(np.clip((amount - 0.016) / 0.024, 0, 1))
    if policy == "global":
        blend = 1.0
    if policy == "local":
        blend = 0.0
    f = image.astype("f")
    local = local_reference(f, np.linalg.inv(axes))
    if blend > 0:
        smooth, texture, est = phase_reference(f, axes, phase, amp)
        target = match(smooth, texture, est, order={"value": 0, "first": 1}.get(policy, 2))
        if policy == "misaligned":
            target = np.roll(target, 7, axis=1)
        _, grad, lap = orders(f - target)
        level = blur(((f - target).mean(2)) ** 2 + (grad**2).sum(0) + 0.25 * lap**2, 2)
        confidence = blur(np.clip(1 - 144 / (level + 0.01), 0, 1), 1.45)
        global_candidate = f + (target - f) * confidence[..., None]
        local = local * (1 - blend) + global_candidate * blend
    return quantize(local), dict(accepted=True, blend=blend, phase80=amount, axes=axes.tolist())
