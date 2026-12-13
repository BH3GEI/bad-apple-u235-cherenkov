# Cherenkov light from fission gamma rays in light water: Frank-Tamm spectrum of Compton electrons, CSDA slowing
# down (Bethe collision stopping power), pool-water absorption on the way to the viewer, CIE 1931 colour matching
# and conversion to linear sRGB. Pure numpy; the result is a fixed emission colour and a photon yield per fission.
import numpy as np

ALPHA = 1 / 137.035999
ME = 0.51099895                     # MeV
LAM = np.arange(300.0, 781.0, 1.0)  # nm


def n_water(lam_nm):
    """Refractive index of liquid water at 20 C (Daimon & Masumura 2007 Sellmeier fit)."""
    l2 = (np.asarray(lam_nm) / 1000.0) ** 2
    B = (5.684027565e-1, 1.726177391e-1, 2.086189578e-2, 1.130748688e-1)
    C = (5.101829712e-3, 1.821153936e-2, 2.620722293e-2, 1.069792721e1)
    return np.sqrt(1 + sum(b * l2 / (l2 - c) for b, c in zip(B, C)))


# pure-water absorption coefficient, 1/m (Pope & Fry 1997, 380-700 nm; Smith & Baker 1981 beyond; 300-370 nm: Smith & Baker)
_AW = np.array([
    (300, 0.0382), (310, 0.0236), (320, 0.0182), (330, 0.0142), (340, 0.0124), (350, 0.0119), (360, 0.0107),
    (370, 0.0101), (380, 0.01137), (390, 0.00851), (400, 0.00663), (410, 0.00473), (420, 0.00454), (430, 0.00495),
    (440, 0.00635), (450, 0.00922), (460, 0.00979), (470, 0.0106), (480, 0.0127), (490, 0.0150), (500, 0.0204),
    (510, 0.0325), (520, 0.0409), (530, 0.0434), (540, 0.0474), (550, 0.0565), (560, 0.0619), (570, 0.0695),
    (580, 0.0896), (590, 0.1351), (600, 0.2224), (610, 0.2644), (620, 0.2755), (630, 0.2916), (640, 0.3108),
    (650, 0.3400), (660, 0.4100), (670, 0.4390), (680, 0.4650), (690, 0.5160), (700, 0.6240), (710, 0.827),
    (720, 1.231), (730, 1.762), (740, 2.38), (750, 2.47), (760, 2.55), (770, 2.51), (780, 2.36)])


def a_water(lam_nm):
    return np.interp(lam_nm, _AW[:, 0], _AW[:, 1])


def _g(l, mu, s1, s2):
    s = np.where(l < mu, s1, s2)
    return np.exp(-0.5 * ((l - mu) / s) ** 2)


def cie1931(l):
    """CIE 1931 2-degree colour matching functions, multi-lobe fit of Wyman, Sloan & Shirley (JCGT 2013)."""
    x = 1.056 * _g(l, 599.8, 37.9, 31.0) + 0.362 * _g(l, 442.0, 16.0, 26.7) - 0.065 * _g(l, 501.1, 20.4, 26.2)
    y = 0.821 * _g(l, 568.8, 46.9, 40.5) + 0.286 * _g(l, 530.9, 16.3, 31.1)
    z = 1.217 * _g(l, 437.0, 11.8, 36.0) + 0.681 * _g(l, 459.0, 26.0, 13.8)
    return np.stack([x, y, z])


XYZ2RGB = np.array([[3.2406, -1.5372, -0.4986], [-0.9689, 1.8758, 0.0415], [0.0557, -0.2040, 1.0570]])


def frank_tamm(beta, lam_nm):
    """d2N/(dx dlambda) in photons / (cm nm): 2 pi alpha / lambda^2 * (1 - 1/(beta^2 n^2)), zero below threshold."""
    n = n_water(lam_nm)
    lam_cm = np.asarray(lam_nm) * 1e-7
    f = 1 - 1 / (np.asarray(beta)[..., None] ** 2 * n ** 2)
    return np.where(f > 0, 2 * np.pi * ALPHA / lam_cm ** 2 * f * 1e-7, 0.0)


def stopping_power(T):
    """Electron collision stopping power in water, MeV cm^2/g (ICRU 37 Bethe formula, I = 75 eV, no density effect)."""
    tau = T / ME
    b2 = 1 - 1 / (tau + 1) ** 2
    Fm = 1 - b2 + (tau ** 2 / 8 - (2 * tau + 1) * np.log(2)) / (tau + 1) ** 2
    I = 75e-6 / ME
    return 0.153536 * 0.5551 / b2 * (np.log(tau ** 2 * (tau + 2) / (2 * I ** 2)) + Fm)


def electron_photons(T0, lam=LAM, nT=400):
    """Cherenkov photons per nm emitted by one electron of initial kinetic energy T0 (MeV) slowing down in water (CSDA)."""
    T = np.linspace(1e-3, T0, nT)
    beta = np.sqrt(1 - 1 / (1 + T / ME) ** 2)
    dxdT = 1.0 / stopping_power(T)                    # cm per MeV (rho = 1 g/cc)
    ft = frank_tamm(beta, lam)                         # [nT, nlam]
    return np.trapezoid(ft * dxdT[:, None], T, axis=0)


def fission_gamma_spectrum(E):
    """U-235 thermal prompt fission gamma spectrum, photons / (MeV fission) (Verbinski et al. 1973 piecewise fit)."""
    return np.where(E < 0.6, 6.6, np.where(E < 1.5, 20.2 * np.exp(-1.78 * E), 7.2 * np.exp(-1.09 * E))) * (E >= 0.1) * (E <= 10.5)


def compton_electron_pdf(Eg, T):
    """Klein-Nishina electron recoil energy distribution dsigma/dT (unnormalised) for photon energy Eg."""
    k = Eg / ME
    Tmax = 2 * Eg * k / (1 + 2 * k)
    s = T / Eg
    # standard form: dsigma/dT ~ 2 + s^2/(k^2 (1-s)^2) + s/(1-s) (s - 2/k)
    with np.errstate(divide='ignore', invalid='ignore'):
        p = 2 + s ** 2 / (k ** 2 * (1 - s) ** 2) + s / (1 - s) * (s - 2 / k)
    return np.where((T > 0) & (T <= Tmax), p, 0.0)


def photons_per_fission(lam=LAM):
    """Cherenkov photons per nm per fission from prompt fission gammas (first-collision Compton electron spectrum,
    number of electrons per photon scaled so that their summed kinetic energy equals the photon energy)."""
    Eg = np.linspace(0.1, 10.5, 210)
    Te = np.linspace(0.005, 10.4, 700)
    Ne = np.array([electron_photons(t, lam, 200) for t in Te])     # [nTe, nlam]
    tot = np.zeros_like(lam, dtype=float)
    for e, ng in zip(Eg, fission_gamma_spectrum(Eg)):
        p = compton_electron_pdf(e, Te)
        if p.sum() <= 0:
            continue
        p = p / np.trapezoid(p, Te)
        Tm = np.trapezoid(p * Te, Te)
        tot += ng * (e / Tm) * np.trapezoid(p[:, None] * Ne, Te, axis=0)
    return tot * (Eg[1] - Eg[0])


# fission-product beta electrons (equilibrium ~7.8 MeV of beta kinetic energy per fission). Split into a short-lived
# group (decays within seconds, ~30 % of the energy, harder spectrum) and a long-lived group; spectra taken as
# exponentials with the given mean energies (approximation).
BETA_E_PER_FISSION = 7.8
BETA_GROUPS = (dict(name='fast', frac=0.30, mean=0.9, tau=2.0), dict(name='slow', frac=0.70, mean=0.45, tau=60.0))
# the long-lived group integrates hours of operating history: on screen it is a near-uniform, slowly varying
# background; the renderer subtracts it as a constant black level (DRAWN = groups that are drawn)
DRAWN = ()


def beta_photons_per_MeV(mean, lam=LAM):
    """Cherenkov photons (300-600 nm) per MeV of beta kinetic energy for an exponential beta spectrum."""
    E = np.linspace(0.01, 10 * mean, 300)
    w = np.exp(-E / mean)
    sel = lam <= 600
    Y = np.array([np.trapezoid(electron_photons(e, lam, 150)[sel], lam[sel]) for e in E])
    return float(np.trapezoid(w * Y, E) / np.trapezoid(w * E, E))


def beta_yields(lam=LAM):
    return {g['name']: dict(photons_per_fission=BETA_E_PER_FISSION * g['frac'] * beta_photons_per_MeV(g['mean'], lam),
                            tau=g['tau']) for g in BETA_GROUPS}


def colour(spec, depth_m, lam=LAM):
    """Linear-sRGB colour (luminance Y normalised to 1) of a photon spectrum after depth_m of pool water.
    Photon counts are converted to radiant power (x hc/lambda) before colour matching."""
    s = spec * np.exp(-a_water(lam) * depth_m) / lam
    XYZ = np.trapezoid(cie1931(lam) * s[None], lam, axis=1)
    rgb = XYZ2RGB @ (XYZ / XYZ[1])
    if rgb.min() < 0:                                # outside the sRGB gamut: desaturate towards white at equal Y
        w = -rgb.min() / (1 - rgb.min())
        rgb = (1 - w) * rgb + w * np.ones(3)
        rgb = np.maximum(rgb, 0)
    xy = XYZ[:2] / XYZ.sum()
    return rgb, XYZ, xy


if __name__ == '__main__':
    import json, sys
    out = sys.argv[1] if len(sys.argv) > 1 else 'cherenkov.json'
    Tth = ME * (1 / np.sqrt(1 - 1 / n_water(LAM) ** 2) - 1)
    ppf = photons_per_fission()
    e1 = electron_photons(1.0)
    # spectral-shape check: emitted photon spectrum should follow lambda^-2 (times the weak (1 - 1/beta^2 n^2) dispersion)
    sel = (LAM >= 350) & (LAM <= 650)
    slope = np.polyfit(np.log(LAM[sel]), np.log(ppf[sel]), 1)[0]
    res = dict(n_589=float(n_water(589.0)), T_threshold_MeV_400nm=float(Tth[LAM == 400][0]),
               beta_threshold_400nm=float(1 / n_water(400.0)),
               photons_per_cm_beta1_300_600=float(np.trapezoid(frank_tamm(np.array(0.99999), LAM)[(LAM <= 600)], LAM[LAM <= 600])),
               photons_1MeV_electron_300_600=float(np.trapezoid(e1[LAM <= 600], LAM[LAM <= 600])),
               photons_per_fission_300_600=float(np.trapezoid(ppf[LAM <= 600], LAM[LAM <= 600])),
               loglog_slope_350_650=float(slope),
               fission_gammas_per_fission=float(np.trapezoid(fission_gamma_spectrum(np.linspace(0.1, 10.5, 2000)), np.linspace(0.1, 10.5, 2000))),
               fission_gamma_energy_MeV=float(np.trapezoid(np.linspace(0.1, 10.5, 2000) * fission_gamma_spectrum(np.linspace(0.1, 10.5, 2000)), np.linspace(0.1, 10.5, 2000))))
    res['beta'] = beta_yields()
    for d in (0.0, 3.0, 6.0):
        rgb, XYZ, xy = colour(ppf, d)
        res[f'rgb_lin_depth{d:g}m'] = rgb.tolist()
        res[f'xy_depth{d:g}m'] = xy.tolist()
    res['trans6'] = np.exp(-a_water(LAM) * 6.0).tolist()
    res['lam'] = LAM.tolist(); res['ppf'] = ppf.tolist(); res['e1'] = e1.tolist()
    json.dump(res, open(out, 'w'))
    print({k: v for k, v in res.items() if k not in ('lam', 'ppf', 'e1')})
