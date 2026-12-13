# Fission-rate density -> Cherenkov image. Prompt fission gamma rays spread their energy by a 2D (z-integrated)
# point kernel with linear build-up; Compton electrons above threshold emit the Frank-Tamm spectrum computed in
# cherenkov.py; the light reaches the viewer through `depth` metres of pool water and is colour-matched to sRGB.
import math
import numpy as np
import cherenkov as ck


def gamma_kernel(dx, mu, rmax_mfp=6.0, nz=600, buildup=False):
    """2D kernel K(r) = int dz B exp(-mu R) / (4 pi R^2), R = sqrt(r^2 + z^2); pixel size dx (cm).
    B = 1 (uncollided photons: their Compton electrons carry most of the energy above the Cherenkov threshold)
    or the linear build-up 1 + mu R (all deposited energy).
    Radial profile on a fine 1D grid, cell-averaged near the 1/r centre, then mapped to the pixel grid."""
    rad = int(math.ceil(rmax_mfp / mu / dx))
    zmax = rmax_mfp / mu
    z = np.linspace(0, zmax, nz)
    rr = np.concatenate([np.linspace(dx * 0.05, 3 * dx, 60), np.linspace(3 * dx, rad * dx * 1.5, 1500)[1:]])
    R = np.sqrt(rr[:, None] ** 2 + z[None] ** 2)
    prof = 2 * np.trapezoid(((1 + mu * R) if buildup else 1.0) * np.exp(-mu * R) / (4 * np.pi * R ** 2), z, axis=1)
    ax = np.arange(-rad, rad + 1) * dx
    X, Y = np.meshgrid(ax, ax)
    K = np.zeros_like(X)
    ss = (np.arange(4) + 0.5) / 4 - 0.5
    for sx in ss:
        for sy in ss:
            K += np.interp(np.sqrt((X + sx * dx) ** 2 + (Y + sy * dx) ** 2), rr, prof)
    return K / K.sum()


class Renderer:
    def __init__(self, xp, W, H, dx, mu=0.33, depth=6.0, spec=None):
        self.xp, self.W, self.H = xp, W, H
        K = gamma_kernel(dx, mu, buildup=False)
        kh = K.shape[0] // 2
        PW, PH = W + 2 * kh, H + 2 * kh
        Kp = np.zeros((PH, PW))
        Kp[:K.shape[0], :K.shape[1]] = K
        Kp = np.roll(Kp, (-kh, -kh), (0, 1))
        self.kh, self.PW, self.PH = kh, PW, PH
        self.Kf = xp.asarray(np.fft.rfft2(Kp))
        if spec is None:
            spec = ck.photons_per_fission()
        self.spec = spec
        rgb, XYZ, xy = ck.colour(spec, depth)
        self.rgb = xp.asarray(rgb / rgb.max(), dtype=xp.float32)
        self.xy = xy
        self.kernel = K

    def emission(self, F):
        """Cherenkov emission density (arbitrary linear units) from fission-rate density F [H, W]."""
        xp = self.xp
        P = xp.zeros((self.PH, self.PW), xp.float32)
        P[self.kh:self.kh + self.H, self.kh:self.kh + self.W] = F
        E = xp.fft.irfft2(xp.fft.rfft2(P) * self.Kf, s=(self.PH, self.PW))
        return xp.maximum(E[self.kh:self.kh + self.H, self.kh:self.kh + self.W], 0)

    def tonemap(self, E, E0, gain=1.6):
        """Film-like exposure: per-channel 1 - exp(-E/E0 * rgb), then sRGB transfer; bright areas saturate to white."""
        xp = self.xp
        lin = 1 - xp.exp(-(E / E0)[..., None] * self.rgb[None, None] * gain)
        srgb = xp.where(lin <= 0.0031308, 12.92 * lin, 1.055 * xp.power(xp.maximum(lin, 0), 1 / 2.4) - 0.055)
        return (xp.clip(srgb, 0, 1) * 255 + 0.5).astype(xp.uint8)
