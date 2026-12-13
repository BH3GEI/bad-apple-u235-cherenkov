# Bad Apple!! as the control-absorber pattern of a U-235 light-water core.
# Space-time kinetics per video frame (dt = 1/30 s):
#   delayed-neutron precursor field C_i(x) (6 groups, ENDF/B-VIII.0 U-235 data)  ->  delayed source S_d(x)
#   -> multigroup Monte Carlo of all prompt fission chains it starts (adiabatic within the frame)
#   -> flux, fission rate, neutron balance, dynamic k_eff = nu F / (absorption + leakage)
#   -> precursor update; zonal regulating absorbers (ZX x ZY zones, like the liquid zone controllers of large
#      loosely coupled power reactors) hold every zone's dynamic k ~ 1 and its power at a share of P0 proportional
#      to the fuel (non-absorber) area in the zone, with feed-forward on the new absorber map.
# Every --kcheck frames a static k-eigenvalue power iteration (same map and boron) is also run.
# Output: 1440x1080 Cherenkov render segments (H.264 CRF), telemetry.json, checkpoint for --resume.
import argparse, os, json, zlib, math, subprocess, time, sys
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument('--xs', default='data/mgxs.json')
ap.add_argument('--mask', default='data/mask1024.bin.z')
ap.add_argument('--mw', type=int, default=1024)
ap.add_argument('--mh', type=int, default=768)
ap.add_argument('--tf', type=int, default=2, help='tally cell = tf x tf map cells')
ap.add_argument('--start', type=int, default=0)
ap.add_argument('--end', type=int, default=6570)
ap.add_argument('--warm', type=int, default=0)
ap.add_argument('--init_frame', type=int, default=-1, help='frame whose map defines the initial critical state')
ap.add_argument('--Lx', type=float, default=240.0, help='core width, cm (height = 3/4)')
ap.add_argument('--absorber', type=float, default=1.0, help='scale of the B4C density in the absorber regions')
ap.add_argument('--N', type=int, default=20000, help='delayed source neutrons per frame')
ap.add_argument('--cap', type=int, default=400000, help='max neutrons per prompt generation (roulette above)')
ap.add_argument('--P0', type=float, default=1.0, help='nominal power, MW per cm of core height')
ap.add_argument('--kappa', type=float, default=0.004, help='power-regulation reactivity per e-fold power error')
ap.add_argument('--kclip', type=float, default=0.004)
ap.add_argument('--kclip_up', type=float, default=0.004, help='max positive reactivity target (power recovery), below prompt critical')
ap.add_argument('--koff', type=float, default=0.0, help='static k target offset (margin to prompt criticality)')
ap.add_argument('--ppm_max', type=float, default=60000)
ap.add_argument('--Ninit', type=int, default=100000)
ap.add_argument('--kcheck', type=int, default=150)
ap.add_argument('--depth', type=float, default=6.0, help='pool water above the core, m')
ap.add_argument('--mu', type=float, default=0.33, help='gamma attenuation coefficient in the core mixture, 1/cm')
ap.add_argument('--expo', type=float, default=0.0, help='exposure (fission-rate density units); 0 = from first frame')
ap.add_argument('--tm_gain', type=float, default=1.0)
ap.add_argument('--expo_pct', type=float, default=99.5)
ap.add_argument('--ae', type=float, default=1.0)
ap.add_argument('--ae_tau', type=float, default=1.0)
ap.add_argument('--rw', type=int, default=1440)
ap.add_argument('--rh', type=int, default=1080)
ap.add_argument('--seg', type=int, default=150)
ap.add_argument('--crf', type=int, default=14)
ap.add_argument('--out', default='out/run')
ap.add_argument('--resume', action='store_true')
ap.add_argument('--norender', action='store_true')
ap.add_argument('--zx', type=int, default=1)
ap.add_argument('--zy', type=int, default=1)
ap.add_argument('--gain', type=float, default=0.0)
ap.add_argument('--dkins', type=float, default=0.01, help='max reactivity inserted per frame (rods drive in fast)')
ap.add_argument('--gcut', type=int, default=120)
ap.add_argument('--gchk', type=int, default=120)
ap.add_argument('--tries', type=int, default=4)
ap.add_argument('--bgain', type=float, default=0.1)
ap.add_argument('--rwin', type=int, default=60)
ap.add_argument('--fb', type=float, default=0.5)
ap.add_argument('--wnear', type=float, default=0.06, help='withdraw only if k is within this of the target')
ap.add_argument('--hmargin', type=float, default=0.003)
ap.add_argument('--dkw', type=float, default=0.002, help='max reactivity withdrawn per frame')
ap.add_argument('--dgain', type=float, default=0.05)
ap.add_argument('--rdel0', type=float, default=-0.004)
ap.add_argument('--overfix', type=float, default=1.0)
ap.add_argument('--band_lo', type=float, default=0.008)
ap.add_argument('--band_hi', type=float, default=0.004)
ap.add_argument('--rmax', type=float, default=0.9985)
ap.add_argument('--npred', type=int, default=0)
ap.add_argument('--pgen', type=int, default=8)
ap.add_argument('--ktilt', type=float, default=0.002)
ap.add_argument('--dkmax', type=float, default=0.0007, help='max reactivity change per zone per frame')
ap.add_argument('--logevery', type=int, default=10)
ap.add_argument('--seed', type=int, default=2026)
args = ap.parse_args()
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mc
from mc import xp, F32
from render import Renderer

os.makedirs(args.out, exist_ok=True)
DT = 1 / 30
MEV = 1.602176634e-13
W, H, TF = args.mw, args.mh, args.tf
Wt, Ht = W // TF, H // TF
dx = args.Lx / W
cell_area = (dx * TF) ** 2
xs = mc.XS(args.xs, absorber_scale=args.absorber)
G = xs.G
tr = mc.Transport(xs, W, H, dx, tf=TF, bc=0, bcap=1 << 23, seed=args.seed)
beta_i = xp.asarray(xs.beta_i, F32)[:, None, None]
lam_i = xp.asarray(xs.lam_i, F32)[:, None, None]
decay = xp.exp(-lam_i * DT)
grow = (1 - decay) / lam_i

raw = np.frombuffer(zlib.decompress(open(args.mask, 'rb').read()), np.uint8).reshape(6570, H, W // 8)
if xp is np:
    from scipy import ndimage as ndi
else:
    from cupyx.scipy import ndimage as ndi


def amap(f):
    """absorber fraction on the map grid (1 = black silhouette = B4C control absorber), 1-cell antialias."""
    m = xp.asarray(np.unpackbits(raw[min(max(f, 0), 6569)], axis=-1).astype(np.float32))
    return ndi.gaussian_filter(m, 0.7, mode='nearest')


def coarse(m):
    return m.reshape(Ht, TF, Wt, TF).mean((1, 3))


def macro_grid(mt, ppm, key):
    return xs.grid_xs(mt, ppm, key)


def rates(phi, mt, ppm):
    """phi [2,G,Ht,Wt] (component-split, n/cm2/s) -> per-cell rates (per s per cm height).
    mt: if given, the flux is re-split for a new absorber map (feed-forward prediction with the old total flux)."""
    if mt is not None:
        tot = phi.sum(0)
        phi = xp.stack([tot * (1 - mt)[None], tot * mt[None]])
    nuF = xs.rate(phi, ppm, 'nuf') * cell_area
    F = xs.rate(phi, ppm, 'f') * cell_area
    kF = xs.rate(phi, ppm, 'kf') * cell_area
    A = xs.rate(phi, ppm, 'a') * cell_area
    AB1 = xs.boron_rate_per_ppm(phi) * cell_area
    return nuF, F, kF, A, AB1


ZX, ZY = args.zx, args.zy
HZ, WZ = Ht // ZY, Wt // ZX


def zsum(a):
    return a.reshape(ZY, HZ, ZX, WZ).sum((1, 3))


def bmap_of(cz):
    """smooth regulating-absorber concentration field on the tally grid (bilinear between zone centres)."""
    return xp.maximum(ndi.zoom(cz.astype(F32), (Ht / ZY, Wt / ZX), order=1, mode='nearest', grid_mode=True), 0)


def control(phi, mt, cz, Lz, P_z, L_tot, kb=0.0):
    """CANDU-style regulation with the old flux re-split on the new absorber map:
    differential (tilt) control: each zone's absorber moves so its local multiplication follows its power share
    (share = P0 x fuel area of the zone / total fuel area);
    bulk control: a uniform shift of all zones holds the predicted core k_eff at 1 + kappa ln(P0 / P).
    Both moves are rate-limited (finite rod speed)."""
    b = bmap_of(cz)
    nuF, _, kF, A, AB1 = rates(phi, mt, b)
    nuFz, Az, ABz, ABcur = zsum(nuF), zsum(A), zsum(AB1), zsum(AB1 * b)
    A0z = Az - ABcur
    white = zsum(1 - mt)
    Pt = float(xp.sum(P_z)) * white / max(float(white.sum()), 1e-9)
    act = white >= 0.03 * HZ * WZ
    kz = 1 + xp.clip(args.ktilt * xp.log(xp.maximum(Pt, 1e-9) / xp.maximum(P_z, 1e-9)), -args.kclip, args.kclip)
    need = nuFz / kz - A0z - Lz
    dA = xp.clip(args.gain * (need - ABcur), -args.dkmax * nuFz, args.dkmax * nuFz)
    dA = xp.where(act, dA, 0)
    dA = dA - float(dA.sum()) * ABz / max(float(ABz.sum()), 1e-30)          # tilt only: zero net absorption change
    cz = xp.clip(cz + dA / xp.maximum(ABz, 1e-30), 0, args.ppm_max)
    # bulk
    b = bmap_of(cz)
    _, _, _, A, AB1 = rates(phi, mt, b)
    P = float(xp.sum(P_z))
    ktg = 1 + float(np.clip(args.kappa * math.log(args.P0 / max(P, 1e-9)), -args.kclip, args.kclip)) - kb
    nuFt, At, ABt = float(nuF.sum()), float(A.sum()), float(AB1.sum())
    dAt = float(np.clip(args.gain * (nuFt / ktg - At - L_tot), -args.dkmax * nuFt, args.dkins * nuFt))   # fast insert, slow withdraw
    cz = xp.clip(cz + dAt / max(ABt, 1e-30), 0, args.ppm_max)
    return cz, ktg


# ---------------------------------------------------------------- state
ck_path = os.path.join(args.out, 'state.npz')
tele_path = os.path.join(args.out, 'telemetry.json')
tele = []
if args.resume and os.path.exists(ck_path):
    st = np.load(ck_path)
    C = xp.asarray(st['C']); phi = xp.asarray(st['phi']); cz = xp.asarray(st['cz']); f0 = int(st['f']) + 1
    Lz = xp.asarray(st['Lz']); Pz = xp.asarray(st['Pz']); expo = float(st['expo']); L_last = float(st['L']); Fsrc = xp.asarray(st['Fsrc']); pbias = float(st['pbias']); rdel = float(st['rdel']); pema = float(st['pema'])
    tele = json.load(open(tele_path))
    tele = [t for t in tele if t['f'] < f0]
    print('resume at frame', f0, flush=True)
    B_resume = {k[2:]: xp.asarray(st[k]) for k in st.files if k.startswith('B_')}
else:
    f0 = max(args.start - args.warm, 0)
    m0 = amap(args.init_frame if args.init_frame >= 0 else f0)   # initial critical state (frame 0 of the video is fully black)
    tr.set_map(m0)
    mt = coarse(m0)
    # initial boron search with the static eigenvalue (perturbation update of the uniform boron)
    ppm = 1000.0
    rng = np.random.default_rng(1)
    w0 = (1 - mt).ravel()
    sx, sy = tr.sample_cells(xp.maximum(1 - mt, 0.02), args.Ninit)
    for it in range(5):
        r = tr.eigen(ppm, sx, sy, args.Ninit, 40 if it == 0 else 25, 15 if it == 0 else 10)
        sx, sy = r['sx'], r['sy']
        nuF, _, _, A, AB1 = rates(r['phi'], None, ppm)
        nuF, AB1 = float(nuF.sum()), float(AB1.sum())
        dkdc = -r['k'] ** 2 * AB1 / nuF
        print(f'init it{it} ppm {ppm:.1f} k {r["k"]:.5f} +- {r["k_std"]:.5f}', flush=True)
        ppm = float(min(max(ppm + (1 - r['k']) / dkdc, 0), args.ppm_max))
    r = tr.eigen(ppm, sx, sy, args.Ninit, 30, 10)
    print(f'init final ppm {ppm:.1f} k {r["k"]:.5f} +- {r["k_std"]:.5f}', flush=True)
    shape = r['phi'] / cell_area
    _, _, kF, _, _ = rates(shape, None, ppm)
    amp = args.P0 * 1e6 / (float(kF.sum()) * MEV)
    phi = shape * amp
    nuF, _, _, _, _ = rates(phi, None, ppm)
    C = beta_i * nuF[None] / lam_i           # equilibrium precursors (per cell, per cm height)
    cz = xp.full((ZY, ZX), ppm, F32)
    b0 = bmap_of(cz)
    nuF0, _, kF0, A0_, _ = rates(phi, None, b0)
    Sd0 = (lam_i * C).sum(0)
    Lz = zsum(Sd0) + (1 - xs.beta) * zsum(nuF0) - zsum(A0_)
    Pz = zsum(kF0) * MEV / 1e6
    L_last = 0.0
    pbias = 0.0
    rdel = args.rdel0
    pema = 1.0
    _, Fsrc, _, _, _ = rates(phi, None, ppm)
    expo = args.expo

# regulating absorber expressed as an equivalent uniform B4C volume fraction (per mille)
_nb = sum(xs.js['cases']['fuel']['density'].get(n, 0.0) for n in ('B10', 'B11')) / max(xs.ppm_ref, 1e-9)
PERMIL_PER_PPM = _nb / (4 * 2.52 / 55.255 * 0.602214076) * 1000

rend = None
if not args.norender:
    rend = Renderer(xp, args.rw, args.rh, args.Lx / args.rw, mu=args.mu, depth=args.depth)


import cherenkov as ckm
Y_G = float(np.trapezoid(rend.spec[ckm.LAM <= 600], ckm.LAM[ckm.LAM <= 600])) if rend is not None else 0.0
BY = {k: v for k, v in ckm.beta_yields().items() if k in ckm.DRAWN}
B_state = dict(B_resume) if 'B_resume' in globals() else {}


def fission_render(phi, m):
    """fission-rate density on the render grid: tally flux (bilinear) x local Sigma_f (map)."""
    zt = (H / Ht, W / Wt)
    pt = phi.sum(0)
    ph = xp.stack([ndi.zoom(pt[g], zt, order=1, mode='nearest') for g in range(G)])
    Fm = (xs.grid_xs(m, 0.0, 'f') * ph).sum(0)
    return ndi.zoom(Fm, (args.rh / H, args.rw / W), order=1, mode='nearest')


def render(phi, m):
    """Cherenkov emission: prompt fission gammas (transported by the 2D point kernel) + fission-product beta
    electrons (local, two decay groups with time constants tau, tracked as exponential averages of the fission rate)."""
    Fr = fission_render(phi, m)
    for name, b in BY.items():
        a = math.exp(-DT / b['tau'])
        B_state[name] = Fr.copy() if name not in B_state else B_state[name] * a + Fr * (1 - a)
    return Y_G * rend.emission(Fr) + sum(b['photons_per_fission'] * B_state[n] for n, b in BY.items())


# exposure reference: the initial critical state at nominal power (not the first rendered frame, which may be dark)
if expo <= 0 and rend is not None and not (args.resume and os.path.exists(ck_path)):
    expo = float(xp.percentile(Y_G * rend.emission(fission_render(phi, m0)), args.expo_pct))
    print('exposure (initial critical state)', expo, flush=True)

proc = None
seg_id = None


def open_seg(f):
    global proc, seg_id
    seg_id = (f - args.start) // args.seg
    path = os.path.join(args.out, f'seg_{seg_id:04d}.mp4')
    proc = subprocess.Popen(['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{args.rw}x{args.rh}',
                             '-r', '30', '-i', '-', '-c:v', 'libx264', '-preset', 'medium', '-crf', str(args.crf),
                             '-pix_fmt', 'yuv420p', path], stdin=subprocess.PIPE)


def close_seg():
    global proc
    if proc is not None:
        proc.stdin.close(); proc.wait(); proc = None


def save_state(f):
    h = (lambda a: xp.asnumpy(a)) if xp is not np else (lambda a: a)
    np.savez(ck_path.replace('state.npz', f'state_{f:04d}.npz'), C=h(C), phi=h(phi), cz=h(cz), f=f, Lz=h(Lz), Pz=h(Pz), expo=expo, L=L_last, Fsrc=h(Fsrc), pbias=pbias, rdel=rdel, pema=pema, **{'B_' + k: h(v) for k, v in B_state.items()})
    np.savez(ck_path, C=h(C), phi=h(phi), cz=h(cz), f=f, Lz=h(Lz), Pz=h(Pz), expo=expo, L=L_last, Fsrc=h(Fsrc), pbias=pbias, rdel=rdel, pema=pema, **{'B_' + k: h(v) for k, v in B_state.items()})
    json.dump(tele, open(tele_path, 'w'))


t_start = time.time()
for f in range(f0, args.end):
    t0 = time.time()
    m = amap(f)
    tr.set_map(m)
    mt = coarse(m)
    # ---- controller: feed-forward on the new absorber map with last flux shape, power regulation, bias feedback
    cz, kt = control(phi, mt, cz, Lz, Pz, L_last, pbias)
    # predictor-corrector on the uniform regulating absorber: short static power iteration on the new map,
    # warm-started from last frame's fission distribution, then one Newton step to the static k target
    P_now = float(xp.sum(Pz))
    ks_t = 1 + args.koff + float(np.clip(args.kappa * math.log(args.P0 / max(P_now, 1e-9)), -args.kclip, args.kclip_up))
    if args.npred > 0:
        for it in range(2):
            src_x, src_y = tr.sample_cells(xp.maximum(Fsrc, 0) + 1e-6 * float(Fsrc.max()) * (1 - mt), args.npred)
            rp = tr.eigen(bmap_of(cz), src_x, src_y, args.npred, args.pgen, args.pgen // 2)
            nuFp, _, _, _, ABp = rates(rp['phi'], None, bmap_of(cz))
            dkdc = -rp['k'] ** 2 * float(ABp.sum()) / float(nuFp.sum())
            cz = xp.clip(cz + (ks_t - pbias - rp['k']) / dkdc, 0, args.ppm_max)
            k_pred = rp['k']
            tail_shape = rp['phi']
    ppm = bmap_of(cz)
    # ---- delayed source
    nguard = 0
    Sd = (lam_i * C).sum(0)
    S_tot = float(Sd.sum())
    beta = xs.beta
    nfix = 0
    wdr = 0.0          # reactivity withdrawn this frame (finite rod speed: withdrawal <= dkw per frame, insertion unlimited)
    for attempt in range(args.tries):
        sx, sy = tr.sample_cells(Sd, args.N)
        sg = tr.sample_group(xs.chi_d, args.N)
        band = ((ks_t - rdel - args.band_lo) * (1 - beta), (ks_t - rdel + args.band_hi) * (1 - beta))
        last_try = attempt == args.tries - 1
        res = tr.prompt_chains(ppm, sx, sy, sg, args.N, args.cap, gcut=args.gcut, rmax=args.rmax,
                               gchk=args.gchk, rband=None if last_try else band, rwin=args.rwin)
        if attempt == 0:
            # integral feedback on the feed-forward error: the old-flux estimate of the new map's k is biased
            # (flux shape lags the map); learn that bias from the first measured prompt ratio of every frame
            k_r0 = res['ratio'] / (1 - beta) if res['ratio'] > 0 else ks_t
            pbias = float(np.clip(pbias + args.bgain * (k_r0 - ks_t), -0.03, 0.03))
        if res['status'] == 'ok':
            break
        # move the regulating absorber by the reactivity implied by the measured prompt generation ratio
        k_r = res['ratio'] / (1 - beta)
        nuF_, _, _, _, AB1_ = rates(phi, mt, ppm)
        dkdc = -float(AB1_.sum()) / float(nuF_.sum())
        if res['status'] == 'low':
            # withdraw only when the core is close to critical: in frames with too little fuel the absorber is held
            # (withdrawing there only stores reactivity that is released when the fuel returns)
            if k_r + rdel < ks_t - args.wnear:
                break
            dk = min(ks_t - k_r - rdel, args.dkw - wdr)
            if dk <= 1e-5:
                break                               # withdrawal speed limit reached this frame
        else:
            # above the band: the prompt ratio saturates when the chain population grows, so the insertion is sized
            # from a short static eigenvalue calculation on the current map (Newton step to k = target - margin)
            re_ = tr.eigen(ppm, *tr.sample_cells(xp.maximum(1 - mt, 0.02), args.Ninit // 4), args.Ninit // 4, 20, 8)
            nuFe, _, _, _, ABe = rates(re_['phi'], None, ppm)
            dkdc = -re_['k'] ** 2 * float(ABe.sum()) / max(float(nuFe.sum()), 1e-30)
            dk = min(ks_t - args.hmargin - re_['k'], -0.002)
            print(f"frame {f}: static k {re_['k']:.4f}", flush=True)
        wdr += max(dk, 0.0)
        cz = xp.clip(cz + dk / dkdc, 0, args.ppm_max)
        ppm = bmap_of(cz)
        nfix += 1
        if res['status'] == 'high':
            nguard += 1
            print(f"frame {f}: prompt ratio {res['ratio']:.4f} (k {k_r:.4f}) above band; absorber {dk * 1e5:+.0f} pcm", flush=True)
        if res['status'] == 'low' and cz.max() <= 0:
            break
    else:
        if res['status'] == 'high':
            print(f'frame {f}: still prompt-supercritical after {args.tries} tries', flush=True)
    t_mc = time.time() - t0
    # feedback: the measured prompt generation ratio gives the dominant-mode k ~ r / (1 - beta)
    k_r = res['ratio'] / (1 - xs.beta) if res['ratio'] > 0 else ks_t
    phi = res['phi'] * (S_tot / cell_area)
    nuF, F, kF, A, AB1 = rates(phi, None, ppm)
    # regulator: proportional step of the uniform absorber toward the target, from this frame's measured prompt ratio
    # (calibrated to k_eff by rdel); applied for the next frame
    if res['status'] == 'ok' and res['ratio'] > 0:
        dkdc_ = -float(AB1.sum()) / max(float(nuF.sum()), 1e-30)
        step = args.fb * (ks_t - k_r - rdel)
        if step > 0 and k_r + rdel < ks_t - args.wnear:
            step = 0.0                                   # hold the absorber in frames with too little fuel
        cz = xp.clip(cz + min(step, max(args.dkw - wdr, 0.0)) / dkdc_, 0, args.ppm_max)
    Fsrc = F
    nuF_t, A_t, P = float(nuF.sum()), float(A.sum()), float(kF.sum()) * MEV / 1e6
    L_last = res['leak'] * S_tot
    A_an = res['absw'] * S_tot
    k_dyn = nuF_t / (A_t + L_last)
    if res['status'] == 'ok' and res['ratio'] > 0 and 0.97 < k_dyn < 1.03:
        rdel = float(np.clip(rdel + args.dgain * (k_dyn - k_r - rdel), -0.02, 0.02))
    Lz = zsum(Sd) + (1 - xs.beta) * zsum(nuF) - zsum(A)
    Pz = zsum(kF) * MEV / 1e6
    # neutron balance per source neutron (analog): 1 + prompt neutrons born = absorbed + leaked
    bal = (1 + res['born'] - res['absw'] - res['leak']) / (1 + res['born'])
    C = C * decay + beta_i * nuF[None] * grow
    rec = dict(f=f, k_dyn=k_dyn, k_pred=k_pred if args.npred > 0 else 0.0, k_target=ks_t, ppm=float(cz.mean()), ppm_max=float(cz.max()), ctrl_permil=float(cz.mean()) * PERMIL_PER_PPM, P_MWcm=P, P_rel=P / args.P0, S_d=S_tot, ngen=res['ngen'],
               chains_per_src=res['born'] + 1, balance=bal, abs_ce_over_analog=A_t / max(A_an, 1e-30),
               leak_frac=L_last / (A_t + L_last), absorber_frac=float(m.mean()),
               phi_th_max=float(phi[:, G - 4:].sum((0, 1)).max()), phi_th_mean=float(phi[:, G - 4:].sum((0, 1)).mean()),
               phi_fast_mean=float(phi[:, :3].sum((0, 1)).mean()), gen_ratio=res['ratio'], k_prompt_mode=k_r, pbias=pbias, rdel=rdel, overflow=float(res['overflow']), cut=float(res['cut']), guard=nguard)
    if args.kcheck and (f - args.start) % args.kcheck == 0 and f >= args.start:
        r = tr.eigen(ppm, *tr.sample_cells(xp.maximum(F, 0), args.Ninit // 2), args.Ninit // 2, 30, 12)
        rec['k_static'], rec['k_static_std'] = r['k'], r['k_std']
    # camera auto-exposure: exposure follows an exponential average of the reactor power (time constant ae_tau),
    # with partial adaptation exponent ae (0 = fixed exposure, 1 = full); the readout panel still shows true power
    a_ = 1 - math.exp(-DT / args.ae_tau)
    pema = float(np.clip(pema * (1 - a_) + a_ * (P / args.P0), 1e-7, 1e3))
    rec['exposure_rel'] = pema ** args.ae
    if rend is not None:
        E = render(phi, m)
    if f >= args.start and rend is not None:
        if expo <= 0:
            expo = float(xp.percentile(E, args.expo_pct)) / rec['exposure_rel']
            print('exposure', expo, flush=True)
        img = rend.tonemap(E, expo * rec['exposure_rel'], args.tm_gain)
        if proc is None or (f - args.start) // args.seg != seg_id:
            close_seg(); open_seg(f)
        proc.stdin.write((xp.asnumpy(img) if xp is not np else img).tobytes())
    rec['sec'] = time.time() - t0
    rec['sec_mc'] = t_mc
    rec['fixes'] = nfix
    rec['status'] = res['status']
    rec = {k: (float(v) if not isinstance(v, (int, str)) else v) for k, v in rec.items()}
    tele.append(rec)
    if f % args.logevery == 0 or f == args.end - 1:
        print(f"f {f} k {k_dyn:.5f} ppm {float(cz.mean()):7.1f} P {P / args.P0:6.3f} gen {res['ngen']} bal {bal:+.1e} "
              f"absr {rec['abs_ce_over_analog']:.4f} {rec['sec']:.2f}s" + (f" kst {rec['k_static']:.5f}" if 'k_static' in rec else ''), flush=True)
    if f >= args.start and ((f - args.start + 1) % args.seg == 0 or f == args.end - 1):
        close_seg()
        save_state(f)
close_seg()
save_state(args.end - 1)
json.dump(dict(beta_i=list(map(float, xs.beta_i)), lambda_i=list(map(float, xs.lam_i)), beta=xs.beta, Lx=args.Lx, dx=dx,
               xy=list(map(float, rend.xy)) if rend else None, rgb=list(map(float, (xp.asnumpy(rend.rgb) if xp is not np else rend.rgb))) if rend else None,
               expo=expo, args=vars(args)), open(os.path.join(args.out, 'meta.json'), 'w'), indent=1)
print('RUNEND', time.time() - t_start, flush=True)
