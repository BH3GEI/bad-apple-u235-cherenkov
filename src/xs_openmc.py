# Continuous-energy reference + multigroup cross-section generation with OpenMC (ENDF/B-VIII.0 HDF5 library).
# Homogenised U-235 light-water core mixtures:
#   "fuel"     = UO2 (enriched) + Zr cladding + light water (+ soluble natural boron)
#   "absorber" = the same mixture with a B4C control absorber blended in (the Bad Apple pattern)
# For each spectrum case an infinite-medium (reflective cube) eigenvalue run gives the CE k_inf and per-nuclide
# 8-group cross sections (transport-corrected P0), chi, inverse velocity, and delayed-neutron data.
# usage: python xs_openmc.py <case> [particles] [batches]     case in {kinf_scan, mgxs, bench}
import sys, json, os
import numpy as np
import openmc
import openmc.mgxs as mgxs

CASE = sys.argv[1]
NP = int(sys.argv[2]) if len(sys.argv) > 2 else 20000
NB = int(sys.argv[3]) if len(sys.argv) > 3 else 120
OUT = os.environ.get('XS_OUT', '/content/u235/xs')
os.makedirs(OUT, exist_ok=True)
T = 293.6
# CASMO-8 group boundaries (eV)
EDGES = np.array([0.0, 0.058, 0.14, 0.28, 0.625, 4.0, 5.53e3, 8.21e5, 2.0e7])

ENR = float(os.environ.get('ENR', 19.75))          # wt% U-235
VF = dict(uo2=0.30, zr=0.10, h2o=0.60)            # homogenised lattice volume fractions
VB4C = float(os.environ.get('VB4C', 0.02))         # absorber: B4C volume fraction (replaces water)


def base_mats(ppm, vb4c=0.0):
    uo2 = openmc.Material(name='uo2', temperature=T)
    uo2.add_element('U', 1.0, enrichment=ENR)
    uo2.add_element('O', 2.0)
    uo2.set_density('g/cm3', 10.4)
    zr = openmc.Material(name='zr', temperature=T)
    zr.add_element('Zr', 1.0)
    zr.set_density('g/cm3', 6.55)
    w = openmc.Material(name='water', temperature=T)
    w.add_element('H', 2.0)
    w.add_element('O', 1.0)
    w.set_density('g/cm3', 1.0)
    mats = [uo2, zr, w]
    fr = [VF['uo2'], VF['zr'], VF['h2o'] - vb4c]
    if ppm > 0:
        b = openmc.Material(name='bsol', temperature=T)
        b.add_element('B', 1.0)
        b.set_density('g/cm3', 2.34)
        # ppm by mass in water -> volume fraction of a 2.34 g/cc boron "phase"
        fb = ppm * 1e-6 * 1.0 / 2.34 * (VF['h2o'] - vb4c)
        mats.append(b); fr.append(fb)
    if vb4c > 0:
        b4c = openmc.Material(name='b4c', temperature=T)
        b4c.add_element('B', 4.0)
        b4c.add_element('C', 1.0)
        b4c.set_density('g/cm3', 2.52)
        mats.append(b4c); fr.append(vb4c)
    m = openmc.Material.mix_materials(mats, fr, 'vo')
    m.temperature = T
    m.add_s_alpha_beta('c_H_in_H2O')
    return m


def inf_model(mat, np_, nb, ni=30):
    box = openmc.model.RectangularParallelepiped(-10, 10, -10, 10, -10, 10, boundary_type='reflective')
    cell = openmc.Cell(fill=mat, region=-box)
    geo = openmc.Geometry([cell])
    s = openmc.Settings()
    s.particles, s.batches, s.inactive = np_, nb, ni
    s.source = openmc.IndependentSource(space=openmc.stats.Box((-10, -10, -10), (10, 10, 10)))
    s.temperature = {'method': 'interpolation'}
    s.output = {'tallies': False}
    return openmc.Model(geometry=geo, materials=openmc.Materials([mat]), settings=s), cell


def run(model, d):
    os.makedirs(d, exist_ok=True)
    sp = model.run(cwd=d, output=False)
    with openmc.StatePoint(sp) as s:
        k = s.keff
    return sp, float(k.nominal_value), float(k.std_dev)


if CASE == 'kinf_scan':
    res = []
    for enr in [5.0, 10.0, 19.75]:
        ENR = enr
        for ppm, vb in [(0, 0), (2000, 0), (0, 0.01), (0, 0.02), (0, 0.04)]:
            m = base_mats(ppm, vb)
            model, _ = inf_model(m, 5000, 60, 15)
            _, k, e = run(model, f'{OUT}/scan')
            res.append(dict(enr=enr, ppm=ppm, vb4c=vb, kinf=k, err=e))
            print(res[-1], flush=True)
    json.dump(res, open(f'{OUT}/kinf_scan.json', 'w'), indent=1)

elif CASE == 'mgxs':
    PPM_REF = float(os.environ.get('PPM_REF', 1000))
    out = dict(edges_eV=EDGES.tolist(), enr=ENR, vf=VF, vb4c=VB4C, ppm_ref=PPM_REF, cases={})
    for name, ppm, vb in [('fuel', PPM_REF, 0.0), ('absorber', PPM_REF, VB4C)]:
        m = base_mats(ppm, vb)
        model, cell = inf_model(m, NP, NB)
        lib = mgxs.Library(model.geometry)
        lib.energy_groups = mgxs.EnergyGroups(EDGES)
        lib.mgxs_types = ['transport', 'absorption', 'nu-fission', 'fission', 'scatter matrix', 'chi', 'inverse-velocity',
                          'kappa-fission']
        lib.domain_type = 'material'
        lib.domains = [m]
        lib.by_nuclide = True
        lib.correction = 'P0'
        lib.legendre_order = 0
        lib.build_library()
        tal = openmc.Tallies()
        lib.add_to_tallies(tal, merge=True)
        # delayed-neutron data (macro): delayed-nu-fission per delayed group, decay-rate, total nu-fission
        dg = openmc.DelayedGroupFilter(list(range(1, 9)))
        td = openmc.Tally(name='delayed')
        td.filters = [dg]
        td.scores = ['delayed-nu-fission', 'decay-rate']
        tn = openmc.Tally(name='nufis')
        tn.scores = ['nu-fission', 'prompt-nu-fission', 'delayed-nu-fission']
        tc = openmc.Tally(name='chiout')
        tc.filters = [openmc.EnergyoutFilter(EDGES)]
        tc.scores = ['prompt-nu-fission', 'delayed-nu-fission']
        tal += [td, tn, tc]
        model.tallies = tal
        sp, k, e = run(model, f'{OUT}/{name}')
        with openmc.StatePoint(sp) as s:
            lib.load_from_statepoint(s)
            dd = s.get_tally(name='delayed')
            dnf = dd.get_values(scores=['delayed-nu-fission']).ravel()
            dec = dd.get_values(scores=['decay-rate']).ravel()
            nn = s.get_tally(name='nufis')
            nuf, pnf, dnft = [float(v) for v in nn.mean.ravel()]
            cc = s.get_tally(name='chiout')
            chi_p = cc.get_values(scores=['prompt-nu-fission']).ravel()[::-1]   # EnergyoutFilter is low->high; groups high->low
            chi_d = cc.get_values(scores=['delayed-nu-fission']).ravel()[::-1]
        nucs = m.get_nuclides()
        dens = m.get_nuclide_atom_densities()
        cs = dict(kinf_ce=k, kinf_ce_err=e, nuclides={}, beta_i=(dnf / nuf).tolist(), lambda_i=(dec / np.maximum(dnf, 1e-30)).tolist(),
                  beta=dnft / nuf, density={n: float(dens[n]) for n in nucs})
        for n in nucs:
            g = lambda t: lib.get_mgxs(m, t).get_xs(nuclides=[n], xs_type='micro')
            cs['nuclides'][n] = dict(tr=g('transport').ravel().tolist(), a=g('absorption').ravel().tolist(),
                                     nuf=g('nu-fission').ravel().tolist(), f=g('fission').ravel().tolist(),
                                     kf=g('kappa-fission').ravel().tolist(),
                                     s=np.asarray(g('scatter matrix')).reshape(8, 8).tolist())
        cs['chi'] = lib.get_mgxs(m, 'chi').get_xs(xs_type='macro').ravel().tolist()
        cs['chi_p'] = (chi_p / chi_p.sum()).tolist()
        cs['chi_d'] = (chi_d / chi_d.sum()).tolist()
        cs['invv'] = lib.get_mgxs(m, 'inverse-velocity').get_xs(xs_type='macro').ravel().tolist()
        out['cases'][name] = cs
        print(name, 'kinf_ce', k, e, 'beta', cs['beta'], flush=True)
    json.dump(out, open(f'{OUT}/mgxs.json', 'w'), indent=1)

elif CASE == 'bench':
    # 2D finite benchmarks (reflective in z): (a) bare fuel square, (b) fuel square in absorber ring, vacuum outside.
    PPM = float(os.environ.get('PPM_B', 1000))
    res = {}
    for name, a, b in [('bare_fuel_sq', float(os.environ.get('BARE', 40)), None),
                       ('fuel_in_absorber', float(os.environ.get('INNER', 40)), float(os.environ.get('OUTER', 80)))]:
        f = base_mats(PPM, 0.0)
        z = openmc.ZPlane(-10, boundary_type='reflective'), openmc.ZPlane(10, boundary_type='reflective')
        inner = openmc.model.RectangularPrism(a, a, boundary_type='vacuum' if b is None else 'transmission')
        cells = [openmc.Cell(fill=f, region=-inner & +z[0] & -z[1])]
        mats = [f]
        if b is not None:
            ab = base_mats(PPM, VB4C)
            outer = openmc.model.RectangularPrism(b, b, boundary_type='vacuum')
            cells.append(openmc.Cell(fill=ab, region=+inner & -outer & +z[0] & -z[1]))
            mats.append(ab)
        geo = openmc.Geometry(cells)
        s = openmc.Settings()
        s.particles, s.batches, s.inactive = NP, NB, 40
        s.source = openmc.IndependentSource(space=openmc.stats.Box((-a / 2, -a / 2, -10), (a / 2, a / 2, 10)))
        s.output = {'tallies': False}
        model = openmc.Model(geometry=geo, materials=openmc.Materials(mats), settings=s)
        _, k, e = run(model, f'{OUT}/{name}')
        res[name] = dict(k_ce=k, err=e, inner_cm=a, outer_cm=b, ppm=PPM, vb4c=VB4C, enr=ENR)
        print(name, res[name], flush=True)
    json.dump(res, open(f'{OUT}/bench_ce.json', 'w'), indent=1)
