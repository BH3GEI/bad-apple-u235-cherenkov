# Bad Apple!! with Cherenkov radiation from a U-235 reactor (Monte Carlo neutron transport)

Each of the 6570 frames of *Bad Apple!!* defines the absorber layout of a two-dimensional light-water reactor core.
The black silhouette is a region of fuel mixture with 2 % B4C by volume; the rest is the fuel mixture.
For every video frame (1/30 s of simulated time; one video second equals one simulated second) a multigroup Monte Carlo calculation gives the
fission-rate distribution, a regulating absorber keeps the core near criticality, and the image is the Cherenkov
light produced in the pool water by Compton electrons from prompt fission gamma rays.

中文说明见 B 站简介；本仓库是完整的计算代码与校验数据。

## Physics and numerics

| | |
|---|---|
| Core | 2D, 240 cm × 180 cm, vacuum boundary; homogenised 5 % enriched UO2 (30 vol %), Zr (10 %), light water (60 %) |
| Absorber pattern | silhouette at 1024 × 768 cells (0.234 cm); tallies on 512 × 384 cells |
| Cross sections | 8 groups (CASMO-8 boundaries), per nuclide, transport-corrected P0, collapsed with OpenMC 0.16 from ENDF/B-VIII.0 continuous-energy data in the infinite-medium spectrum of each mixture |
| Transport | GPU multigroup Monte Carlo, Woodcock delta tracking, collision estimator for the flux |
| Kinetics | 6-group delayed-neutron precursor field on the tally grid. Each frame: delayed-neutron source (2×10^4 histories) → prompt fission chains followed for 120 generations → remainder extrapolated with the measured generation ratio; adiabatic within a frame |
| Control | uniform regulating absorber (soluble-poison equivalent, displayed as B4C volume fraction). The reactivity is estimated from the prompt generation ratio over generations 60–120; outside the allowed band the absorber is corrected and the frame recomputed (above the band the correction is sized by a short static eigenvalue calculation). Increase unlimited; decrease ≤ 200 pcm per frame and only while k_eff is within 0.06 of the target |
| Cherenkov light | Frank–Tamm yield with the dispersion of water, Bethe stopping power, prompt fission gamma spectrum and Klein–Nishina Compton electrons; 2D uncollided gamma point kernel; 6 m water absorption; CIE 1931 → sRGB |
| Display | linear intensity, sRGB transfer; automatic exposure normalised to the power averaged over ≈ 1 s; the on-screen readout shows the actual power |

## Checks

| check | result |
|---|---|
| Sood Ua-1-0-SL one-group bare slab (k = 1) | k = 1.00006 ± 0.00014 (+6 pcm) |
| 8-group infinite medium, MC vs deterministic (fuel / absorber) | −3 / +2 pcm |
| 8-group vs continuous energy, infinite medium (fuel / absorber) | −117 / −12 pcm |
| 8-group MC vs continuous energy, 2D finite blocks | +1982 (bare block) / +1704 (block in absorber ring) pcm |
| delayed kinetics, reactivity step vs point kinetics | +100 pcm: prompt jump 1.179 (MC) vs 1.178 (PK), power at 10 s −10.8 %; −300 pcm: 0.664 vs 0.688, −4.2 % |
| Cherenkov spectrum, log-log slope 350–650 nm | −2.10 (Frank–Tamm: −2) |
| photons per fission, 300–600 nm | 445 |

The 2D finite-block bias of the 8-group P0 set (≈ +1700 to +2000 pcm against continuous energy) comes from the
transport approximation and the infinite-medium collapse spectrum; criticality is controlled inside the multigroup model.

Full video: in the 4030 frames where the silhouette covers less than 70 % of the core, the instantaneous k_eff has median 0.9991, 66 % of frames within 1 ± 0.01, mean 0.954 and standard deviation 0.104 (the deviations occur while the power recovers after dark frames); the neutron balance residual is at most 1.4 %; about 45 % of all frames have a thermal power below 1 % of nominal. Per-frame values are in `evidence/telemetry.json`.

## Limitations

2D geometry (infinite axial height); fuel, cladding and water homogenised (no pin lattice); cross sections fixed to the
infinite-medium spectrum; no temperature or xenon feedback; the regulating absorber is spatially uniform, not discrete
control rods; Cherenkov light only from prompt fission gamma rays (uncollided 2D kernel), no fission-product beta
afterglow. In frames where the silhouette covers most of the core the fuel is insufficient for criticality; the core is
subcritical and the power decays with the delayed-neutron time constants. The initial state is the critical state of
frame 78 at nominal power (frame 0 is entirely black).

## Files

- `src/xs_openmc.py` – OpenMC continuous-energy runs: k_inf scan, 8-group cross sections, 2D benchmark blocks
- `src/mc.py`, `src/kernel.cu` – multigroup Monte Carlo (CUDA via CuPy; the same kernel compiles as C for CPU tests)
- `src/run.py` – space-time kinetics, criticality control, rendering, video segments
- `src/cherenkov.py`, `src/render.py` – Cherenkov spectrum, colour, gamma point kernel
- `src/validate.py`, `src/proof.py` – checks and the proof figure
- `src/overlay.py`, `src/compose.sh` – side panels and 4K composition (−14 LUFS)
- `src/prep_mask.py` – packs the 6570 silhouettes into the absorber masks (not included)
- `data/mgxs.json`, `data/bench_ce.json` – generated cross sections and continuous-energy benchmark values
- `evidence/` – validation JSON, Cherenkov data, proof figure, per-frame telemetry

## Run

```
python src/xs_openmc.py mgxs              # OpenMC + ENDF/B-VIII.0 HDF5 library (OPENMC_CROSS_SECTIONS)
python src/xs_openmc.py bench
python src/cherenkov.py evidence/cherenkov.json
python src/prep_mask.py <silhouette dir> 1024 768 data/mask1024.bin.z
python src/validate.py data/mgxs.json evidence/validate.json data/bench_ce.json
python src/run.py --start 0 --end 6570 --init_frame 78 --out out/full     # CUDA GPU; T4 ≈ 0.3 s/frame
bash src/compose.sh out/full 0 6570 out/full_4k.mp4 20M
```

Music: *Bad Apple!!* feat. nomico (Alstroemeria Records). Silhouettes from the original shadow-art video; neither is
included in this repository.

License: MIT (code).
