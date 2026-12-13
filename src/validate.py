# Verification suite for the Monte Carlo kernel and the kinetics scheme. Writes evidence/validate.json.
#  1. One-group criticality: Sood et al. (LA-13511, 1999) problem Ua-1-0-SL, bare U-235 slab, analytic k = 1
#  2. 8-group infinite media: MC k_inf vs deterministic matrix eigenvalue of the same data vs OpenMC CE (ENDF/B-VIII.0)
#  3. 2D finite cores: MC (8-group) vs OpenMC continuous-energy (bench_ce.json)
#  4. Kinetics: infinite medium, step reactivity; frame-by-frame MC + precursor update vs point-kinetics ODE
import os, sys, json, math, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mc
from mc import xp, F32, I32

XSP = sys.argv[1] if len(sys.argv) > 1 else 'xs/mgxs.json'
OUT = sys.argv[2] if len(sys.argv) > 2 else 'evidence/validate.json'
BENCH = sys.argv[3] if len(sys.argv) > 3 else 'xs/bench_ce.json'
NBIG = int(os.environ.get('NBIG', 400000))
res = {}


def unif(n, L, Hh):
    if xp is np:
        return (np.random.rand(n) * L).astype(F32), (np.random.rand(n) * Hh).astype(F32)
    return (xp.random.random(n) * L).astype(F32), (xp.random.random(n) * Hh).astype(F32)


# ---- 1. Sood one-group slab
nuc = dict(tr=[0.32640], a=[0.078336], nuf=[0.176256], f=[0.065280], kf=[0.065280 * 200], s=[[0.248064]])
case = dict(density={'U235': 1.0}, nuclides={'U235': nuc}, chi=[1.0], invv=[1e-9], beta_i=[0.0065], lambda_i=[0.08])
json.dump(dict(edges_eV=[0, 2e7], ppm_ref=0, vf={'h2o': 0.6}, vb4c=0.0, cases={'fuel': case, 'absorber': case}),
          open('/tmp/sood.json', 'w'))
x1 = mc.XS('/tmp/sood.json')
t = time.time()
for name, half in [('Ua-1-0-SL', 2.872934)]:
    W = 400
    tr = mc.Transport(x1, W, 1, 2 * half / W, bc=2)
    tr.set_map(xp.zeros((1, W), F32))
    sx, sy = unif(NBIG, 2 * half, 2 * half / W)
    r = tr.eigen(0, sx, sy, NBIG, 250, 50)
    res['sood_' + name] = dict(k=r['k'], k_std=r['k_std'], k_ref=1.0, half_thickness_cm=half,
                               dev_pcm=(r['k'] - 1) * 1e5)
    print('sood', res['sood_' + name], time.time() - t, flush=True)

# ---- 2. infinite media, 8 groups
xs = mc.XS(XSP)
js = xs.js
for ci, name in enumerate(('fuel', 'absorber')):
    ppm = js['ppm_ref']
    m = xs.macro(ci, ppm)
    G = xs.G
    St = m['a'] + m['s'].sum(1)
    A = np.diag(St) - m['s'].T
    Fm = np.outer(xs.chi, m['nuf'])
    k_det = float(np.max(np.abs(np.linalg.eigvals(np.linalg.solve(A, Fm)))))
    tr = mc.Transport(xs, 8, 8, 1.0, bc=3)
    tr.set_map(xp.full((8, 8), float(ci), F32))
    sx, sy = unif(NBIG, 8, 8)
    r = tr.eigen(ppm, sx, sy, NBIG, 120, 30)
    ce = js['cases'][name]
    res['inf_' + name] = dict(k_mc=r['k'], k_mc_std=r['k_std'], k_det=k_det, k_ce=ce['kinf_ce'], k_ce_std=ce['kinf_ce_err'],
                              mc_minus_det_pcm=(r['k'] - k_det) * 1e5, mg_minus_ce_pcm=(k_det - ce['kinf_ce']) * 1e5)
    print(name, res['inf_' + name], flush=True)

# ---- 3. 2D finite cores vs OpenMC CE
if os.path.exists(BENCH):
    bce = json.load(open(BENCH))
    for name, b in bce.items():
        a, o = b['inner_cm'], b['outer_cm'] or b['inner_cm']
        dx = 0.25
        W = int(round(o / dx))
        Y, X = np.mgrid[0:W, 0:W]
        c = (np.arange(W) + 0.5) * dx - o / 2
        inside = (np.abs(c)[None, :] < a / 2) & (np.abs(c)[:, None] < a / 2)
        mp = np.where(inside, 0.0, 1.0).astype(F32)
        tr = mc.Transport(xs, W, W, dx, bc=0)
        tr.set_map(xp.asarray(mp))
        sx, sy = unif(NBIG, o, o)
        r = tr.eigen(b['ppm'], sx, sy, NBIG, 150, 50)
        res['bench_' + name] = dict(k_mc=r['k'], k_mc_std=r['k_std'], k_ce=b['k_ce'], k_ce_std=b['err'],
                                    diff_pcm=(r['k'] - b['k_ce']) * 1e5, inner_cm=a, outer_cm=b['outer_cm'], ppm=b['ppm'])
        print(name, res['bench_' + name], flush=True)

# ---- 4. kinetics: infinite fuel medium, boron set critical, then a step to rho_step; compare with point kinetics
DT = 1 / 30
beta_i, lam_i = np.asarray(xs.beta_i), np.asarray(xs.lam_i)
beta = beta_i.sum()
tr = mc.Transport(xs, 8, 8, 1.0, bc=3)
tr.set_map(xp.zeros((8, 8), F32))
# critical boron by secant on the infinite-medium deterministic k (same data the MC samples)


def kdet(ppm):
    m = xs.macro(0, ppm)
    A = np.diag(m['a'] + m['s'].sum(1)) - m['s'].T
    return float(np.max(np.abs(np.linalg.eigvals(np.linalg.solve(A, np.outer(xs.chi, m['nuf']))))))


lo, hi = 0.0, 20000.0
for _ in range(60):
    mid = 0.5 * (lo + hi)
    lo, hi = (mid, hi) if kdet(mid) > 1 else (lo, mid)
pc = 0.5 * (lo + hi)
kin = {}
for rho_step in (0.001, -0.003):
    # boron that gives k = 1/(1 - rho)
    kt = 1 / (1 - rho_step)
    lo, hi = 0.0, 20000.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if kdet(mid) > kt else (lo, mid)
    ps = 0.5 * (lo + hi)
    # MC: precursor amounts (single cell aggregate), equilibrium at power 1 (nu F = 1 / s)
    C = beta_i / lam_i * 1.0
    P = []
    nf = 300
    for f in range(nf):
        Sd = float((lam_i * C).sum())
        tr.reset_tallies()
        N = 20000
        sx, sy = unif(N, 8, 8)
        r = tr.prompt_chains(ps if f >= 30 else pc, sx, sy, tr.sample_group(xs.chi_d, N), N, 400000)
        phi = r['phi'] * Sd
        m = xs.macro(0, ps if f >= 30 else pc)
        nuF = float((xp.asarray(m['nuf'], F32)[:, None, None] * phi).sum())
        C = C * np.exp(-lam_i * DT) + beta_i * nuF * (1 - np.exp(-lam_i * DT)) / lam_i
        P.append(nuF)
    # point kinetics (prompt-jump approximation, same 1/30 s frames, exact exponential precursor update)
    Cp = beta_i / lam_i
    Pp = []
    for f in range(nf):
        rho = rho_step if f >= 30 else 0.0
        Sd = (lam_i * Cp).sum()
        Pn = Sd / (beta - rho)              # prompt jump: (beta - rho) P = sum lam C
        Cp = Cp * np.exp(-lam_i * DT) + beta_i * Pn * (1 - np.exp(-lam_i * DT)) / lam_i
        Pp.append(Pn)
    P, Pp = np.array(P), np.array(Pp)
    kin[f'rho_{rho_step:+.3f}'] = dict(ppm_crit=pc, ppm_step=ps, P_mc=P.tolist(), P_pk=Pp.tolist(),
                                      rel_err_last=float(P[-30:].mean() / Pp[-30:].mean() - 1),
                                      prompt_jump_mc=float(P[31:36].mean() / P[:30].mean()),
                                      prompt_jump_pk=float(Pp[31:36].mean() / Pp[:30].mean()))
    print('kinetics', rho_step, {k: v for k, v in kin[f'rho_{rho_step:+.3f}'].items() if not isinstance(v, list)}, flush=True)
res['kinetics'] = kin
res['beta_i'] = beta_i.tolist(); res['lambda_i'] = lam_i.tolist(); res['beta'] = float(beta)
os.makedirs(os.path.dirname(OUT) or '.', exist_ok=True)
json.dump(res, open(OUT, 'w'), indent=1)
print('VALIDATE_DONE', flush=True)
