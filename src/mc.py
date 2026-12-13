# Driver for the multigroup Monte Carlo kernel (kernel.cu): cross-section tables, k-eigenvalue power iteration,
# and the space-time kinetics frame step (delayed-neutron precursor field + prompt fission chains).
# Backend: CuPy on the GPU, or the same kernel compiled as C for CPU tests (MC_CPU=1).
import os, json, ctypes, subprocess, math
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CPU = os.environ.get('MC_CPU') == '1'
if CPU:
    xp = np
    _so = os.path.join('/tmp', 'u235_mc_cpu.so')
    if not os.path.exists(_so) or os.path.getmtime(_so) < os.path.getmtime(os.path.join(HERE, 'kernel.cu')):
        omp = ['-fopenmp'] if os.environ.get('MC_OMP') == '1' else []
        subprocess.check_call(['cc', '-O2', '-shared', '-fPIC', *omp, '-x', 'c', os.path.join(HERE, 'kernel.cu'), '-o', _so, '-lm'])
    _lib = ctypes.CDLL(_so)
    _P = ctypes.c_void_p
    _lib.transport.argtypes = [ctypes.c_int] + [_P] * 8 + [ctypes.c_int] + [_P] * 5 + [ctypes.c_int] * 4 + \
                              [ctypes.c_float, ctypes.c_int, ctypes.c_ulonglong, ctypes.c_int]
else:
    import cupy as xp
    _mod = xp.RawModule(code=open(os.path.join(HERE, 'kernel.cu')).read(), options=('--use_fast_math', '-std=c++14'))
    _kern = _mod.get_function('transport')

F32, I32 = np.float32, np.int32


def _ptr(a):
    return a.ctypes.data if CPU else a.data.ptr


class XS:
    """Macroscopic group constants for the two components (0 fuel, 1 fuel+absorber), with soluble boron as an
    additive per-ppm term, built from OpenMC per-nuclide microscopic MGXS (mgxs.json)."""

    def __init__(self, path, absorber_scale=1.0):
        js = json.load(open(path))
        self.js = js
        self.G = G = len(js['edges_eV']) - 1
        self.ppm_ref = js['ppm_ref']
        self.comp = []
        for name in ('fuel', 'absorber'):
            cs = js['cases'][name]
            dens = cs['density']
            base = dict(a=np.zeros(G), nuf=np.zeros(G), f=np.zeros(G), kf=np.zeros(G), s=np.zeros((G, G)))
            bor = dict(a=np.zeros(G), nuf=np.zeros(G), f=np.zeros(G), kf=np.zeros(G), s=np.zeros((G, G)))
            # soluble-boron atom density at ppm_ref: taken from the fuel case (only source of B there), scaled by water fraction
            for n, d in dens.items():
                mic = cs['nuclides'][n]
                tgt = []
                if n in ('B10', 'B11'):
                    rel = 1.0 if name == 'fuel' else (js['vf']['h2o'] - js['vb4c']) / js['vf']['h2o']
                    nsol = js['cases']['fuel']['density'][n] * rel
                    nsol = min(nsol, d)
                    tgt = [(bor, nsol / max(self.ppm_ref, 1e-9)), (base, (d - nsol) * absorber_scale)]
                elif n.startswith('C1') and name == 'absorber':
                    tgt = [(base, d * absorber_scale)]
                else:
                    tgt = [(base, d)]
                for dst, nd in tgt:
                    for k in ('a', 'nuf', 'f', 'kf'):
                        dst[k] += nd * np.asarray(mic[k])
                    dst['s'] += nd * np.asarray(mic['s'])
            for dst in (base, bor):
                neg = np.minimum(np.diag(dst['s']), 0)       # transport-corrected diagonal can go < 0 (fast H): clamp
                dst['s'][np.diag_indices(G)] -= neg
            self.comp.append((base, bor))
        cf = js['cases']['fuel']
        self.chi = np.asarray(cf.get('chi_p', cf['chi'])); self.chi /= self.chi.sum()
        self.chi_d = np.asarray(cf.get('chi_d', cf['chi'])); self.chi_d /= self.chi_d.sum()
        b = np.asarray(cf['beta_i']); l = np.asarray(cf['lambda_i'])
        keep = (b > 0) & (l > 1e-6) & (l < 100) & (np.arange(len(b)) < 6)
        self.beta_i, self.lam_i = b[keep], l[keep]
        self.beta = float(self.beta_i.sum())

    def macro(self, r, ppm):
        # the regulating absorber (natural boron) uses the fuel-spectrum microscopic data in both components,
        # exactly as the transport kernel samples it (component 2)
        base, bor = self.comp[r][0], self.comp[0][1]
        return {k: base[k] + ppm * bor[k] for k in base}

    def table(self, bmax, mode):
        """kernel table: comps 0/1 without regulating absorber, comp 2 = boron per ppm; majorant for b <= bmax.
        mode 'eigen': nu_bank = nu (prompt + delayed); 'prompt': (1 - beta) nu."""
        G, K = self.G, 3 + self.G
        t = np.zeros(3 * G * K + 2 * G, F32)
        sts = []
        bor = self.comp[0][1]
        for r in (0, 1, 2):
            m = self.comp[r][0] if r < 2 else bor
            ss = m['s'].sum(1)
            st = m['a'] + ss
            nu = m['nuf'] / np.maximum(m['a'], 1e-30) * (1.0 if mode == 'eigen' else 1.0 - self.beta)
            cdf = np.cumsum(m['s'], 1) / np.maximum(ss[:, None], 1e-30)
            for g in range(G):
                o = (r * G + g) * K
                t[o], t[o + 1], t[o + 2] = st[g], m['a'][g] / max(st[g], 1e-30), nu[g]
                t[o + 3:o + 3 + G] = cdf[g]
            sts.append(st)
        maj = np.maximum(sts[0], sts[1]) + bmax * sts[2]
        t[3 * G * K:3 * G * K + G] = maj * 1.0001
        t[3 * G * K + G:] = np.cumsum(self.chi)
        return t, maj

    def rate(self, phi2, ppm, key):
        """reaction-rate density [H, W] from the component-split flux phi2 [2, G, H, W]."""
        """ppm: scalar or tally-grid map of the regulating absorber concentration."""
        a = xp.asarray(self.comp[0][0][key], F32)[:, None, None]
        b = xp.asarray(self.comp[1][0][key], F32)[:, None, None]
        c = xp.asarray(self.comp[0][1][key], F32)[:, None, None]
        return (a * phi2[0]).sum(0) + (b * phi2[1]).sum(0) + ppm * (c * (phi2[0] + phi2[1])).sum(0)

    def boron_rate_per_ppm(self, phi2):
        a = xp.asarray(self.comp[0][1]['a'], F32)[:, None, None]
        return (a * (phi2[0] + phi2[1])).sum(0)

    def grid_xs(self, m, ppm, key):
        """per-cell macro cross section [G, H, W] for the absorber fraction map m (numpy or cupy array)."""
        a = self.macro(0, 0.0)[key]; b = self.macro(1, 0.0)[key]
        a = xp.asarray(a, F32)[:, None, None]; b = xp.asarray(b, F32)[:, None, None]
        return a * (1 - m[None]) + b * m[None]

    def boron_abs_per_ppm(self):
        return [xp.asarray(self.comp[r][1]['a'], F32) for r in (0, 1)]


class Transport:
    def __init__(self, xs, W, H, dx, tf=1, bc=0, bcap=1 << 23, maxcoll=20000, seed=12345):
        self.xs, self.W, self.H, self.dx, self.tf, self.bc = xs, W, H, dx, tf, bc
        self.Wt, self.Ht = W // tf, H // tf
        self.G = xs.G
        self.bcap = bcap
        self.maxcoll = maxcoll
        self.seed = seed
        self.ncall = 0
        self.bx = xp.zeros(bcap, F32); self.by = xp.zeros(bcap, F32); self.bw = xp.zeros(bcap, F32)
        self.bcnt = xp.zeros(1, I32)
        self.phi = xp.zeros((2, self.G, self.Ht, self.Wt), F32)   # [component, group, y, x]
        self.tal = xp.zeros(8, F32)
        self.bmap = xp.zeros((self.Ht, self.Wt), F32)
        self.rng = np.random.default_rng(seed) if CPU else xp.random.default_rng(seed)

    def set_map(self, m):
        self.map = xp.ascontiguousarray(xp.asarray(m, F32))

    def set_table(self, t):
        self.xst = xp.asarray(t)

    def set_absorber(self, ppm, mode):
        """regulating absorber: scalar (uniform) or [Ht, Wt] map; builds the kernel table with the right majorant."""
        if np.ndim(ppm) == 0:
            self.bmap = xp.full((self.Ht, self.Wt), float(ppm), F32)
        else:
            self.bmap = xp.ascontiguousarray(xp.asarray(ppm, F32))
        t, _ = self.xs.table(float(self.bmap.max()), mode)
        self.set_table(t)

    def launch(self, x, y, w, g):
        n = int(x.shape[0])
        self.bcnt[...] = 0
        if n == 0:
            return 0
        self.ncall += 1
        seed = (self.seed * 1000003 + self.ncall * 7919) & ((1 << 63) - 1)
        args = (x, y, w, g, self.bx, self.by, self.bw, self.bcnt)
        if CPU:
            _lib.transport(n, *[_ptr(a) for a in args], self.bcap, _ptr(self.phi), _ptr(self.tal), _ptr(self.map),
                           _ptr(self.bmap), _ptr(self.xst), self.G, self.W, self.H, self.tf, ctypes.c_float(self.dx), self.bc,
                           ctypes.c_ulonglong(seed), self.maxcoll)
        else:
            bs = 128
            _kern(((n + bs - 1) // bs,), (bs,), (np.int32(n), *args, np.int32(self.bcap), self.phi, self.tal, self.map,
                                                 self.bmap, self.xst, np.int32(self.G), np.int32(self.W), np.int32(self.H),
                                                 np.int32(self.tf), np.float32(self.dx), np.int32(self.bc),
                                                 np.uint64(seed), np.int32(self.maxcoll)))
        return min(int(self.bcnt[0]), self.bcap)

    def bank(self, nb):
        return self.bx[:nb].copy(), self.by[:nb].copy(), self.bw[:nb].copy()

    def reset_tallies(self):
        self.phi[...] = 0
        self.tal[...] = 0

    # ---------------- k-eigenvalue power iteration
    def eigen(self, ppm, sx, sy, N, ngen, nskip):
        self.set_absorber(ppm, 'eigen')
        ks = []
        phi = xp.zeros_like(self.phi)
        for it in range(ngen):
            self.reset_tallies()
            idx = self._choice(sx.shape[0], N)
            x, y = sx[idx], sy[idx]
            nb = self.launch(x, y, xp.ones(N, F32), xp.full(N, -1, I32))
            ks.append(float(self.tal[2]) / N)
            sx, sy, _ = self.bank(nb)
            if it >= nskip:
                phi += self.phi / N
        na = ngen - nskip
        phi /= max(na, 1)
        ka = np.array(ks[nskip:])
        return dict(k=float(ka.mean()), k_std=float(ka.std(ddof=1) / math.sqrt(len(ka))) if len(ka) > 1 else 0.0,
                    k_gen=ks, phi=phi, sx=sx, sy=sy)

    def _choice(self, n, N):
        if CPU:
            return self.rng.integers(0, n, N)
        return xp.random.randint(0, n, N)

    def sample_cells(self, dens, N):
        """N positions with probability proportional to a non-negative tally-grid density [Ht, Wt]."""
        p = dens.ravel().astype(xp.float64)
        c = xp.cumsum(p)
        u = (xp.asarray(self.rng.random(N)) if CPU else xp.random.random(N)) * float(c[-1])
        cell = xp.searchsorted(c, u)
        cell = xp.minimum(cell, p.size - 1)
        iy, ix = cell // self.Wt, cell % self.Wt
        r = (xp.asarray(self.rng.random((2, N))) if CPU else xp.random.random((2, N)))
        cw = self.dx * self.tf
        return ((ix + r[0]) * cw).astype(F32), ((iy + r[1]) * cw).astype(F32)

    def sample_group(self, chi, N):
        c = xp.asarray(np.cumsum(chi) / np.sum(chi))
        u = xp.asarray(self.rng.random(N)) if CPU else xp.random.random(N)
        return xp.minimum(xp.searchsorted(c, u), self.G - 1).astype(I32)

    # ---------------- prompt-chain fixed-source solve for a delayed-neutron source
    def prompt_chains(self, ppm, sx, sy, sg, N, cap, gcut=120, rmax=0.997, tail_shape=None, gchk=50, rband=None, rwin=20):
        """Follow N delayed-source neutrons (weight 1) and their prompt fission progeny generation by generation.
        After gcut generations the remaining population is in its dominant prompt mode; its future contribution
        is added as a geometric series with the measured generation ratio r (tail extrapolation, shape = mean of
        the last 20 generations). At generation gchk the ratio is checked against rband = (lo, hi); outside it
        the solve stops early (status 'low'/'high') so the caller can move the regulating absorber and redo."""
        self.set_absorber(ppm, 'prompt')
        self.reset_tallies()
        x, y, w, g = sx, sy, xp.ones(sx.shape[0], F32), sg
        gw = [float(sx.shape[0])]
        ng = 0
        status = 'ok'
        r = 0.0
        fit = lambda k: float(np.exp(np.polyfit(np.arange(k), np.log(np.maximum(gw[-k:], 1e-30)), 1)[0]))
        while x.shape[0] > 0:
            if ng == gcut - 20:
                phi20, tal20 = self.phi.copy(), self.tal.copy()
            if ng == gcut - 1:
                phi1 = self.phi.copy()
            nb = self.launch(x, y, w, g)
            ng += 1
            if nb == 0:
                break
            x, y, w = self.bank(nb)
            if nb > cap:                      # Russian roulette down to cap, weights raised (unbiased)
                keep = self._choice(nb, cap)
                x, y = x[keep], y[keep]
                w = xp.full(cap, nb / cap, F32)
            g = xp.full(x.shape[0], -1, I32)
            gw.append(float(w.sum()))
            if rband is not None and ng == gchk:
                r = fit(min(rwin, ng))
                if r > rband[1]:
                    status = 'high'; break
                if r < rband[0]:
                    status = 'low'; break
            if ng == gcut:
                r = fit(min(rwin, ng))
                if r > rmax:
                    status = 'high'; break
                f = r / (1 - r)
                last = self.phi - phi1
                shape = (self.phi - phi20) if tail_shape is None else tail_shape
                self.phi += shape * (float(last.sum()) / max(float(shape.sum()), 1e-30)) * f
                self.tal += (self.tal - tal20) / 20 * f
                break
        if status == 'ok' and ng < gcut:
            r = fit(min(20, len(gw) - 1)) if len(gw) > 3 else 0.0
        tal = self.tal.get() if not CPU else self.tal.copy()
        return dict(phi=self.phi / N, leak=tal[0] / N, absw=tal[1] / N, born=tal[2] / N, overflow=tal[4], cut=tal[5],
                    ngen=ng, gw=gw, ratio=r, status=status, finished=status == 'ok')
