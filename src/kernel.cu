// Multigroup Monte Carlo neutron transport, 2D x-y geometry (infinite and uniform in z, 3D isotropic directions),
// Woodcock delta tracking on a voxel material map that blends two homogenised media:
//   component 0 = fuel mixture, component 1 = fuel + control absorber; map value m in [0,1] = absorber fraction.
// One thread follows one neutron history until absorption or leakage. Fission at absorption banks
// round(w * nu_bank + xi) new neutrons (next generation). Flux is tallied with the collision estimator w / Sigma_maj
// at every (real or virtual) collision, which is unbiased under delta tracking.
// Compiles with NVRTC (CuPy RawModule) for the GPU and with a plain C compiler for CPU tests (same physics code).
#ifdef __CUDACC__
#define HD __device__ __forceinline__
#define AADD(p, v) atomicAdd((p), (v))
#define AADDI(p, v) atomicAdd((p), (v))
#define LOGF __logf
typedef unsigned long long u64;
#else
#include <math.h>
#define HD static inline
#define LOGF logf
typedef unsigned long long u64;
static inline float AADD(float *p, float v) {          // lock-free float add (OpenMP-safe)
    union { float f; unsigned int u; } o, n;
    do { o.u = __atomic_load_n((unsigned int *)p, __ATOMIC_RELAXED); n.f = o.f + v; }
    while (!__atomic_compare_exchange_n((unsigned int *)p, &o.u, n.u, 0, __ATOMIC_RELAXED, __ATOMIC_RELAXED));
    return o.f;
}
static inline int AADDI(int *p, int v) { return __atomic_fetch_add(p, v, __ATOMIC_RELAXED); }
static inline int min(int a, int b) { return a < b ? a : b; }
#endif

HD u64 smix(u64 *s) {
    u64 z = (*s += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}
HD float rnd(u64 *s) { return ((float)(smix(s) >> 40) + 0.5f) * (1.0f / 16777216.0f); }

// xs layout: for comp r in {0,1,2}, group g: [sig_t, p_abs, nu_bank, cdf_0 .. cdf_{G-1}]  (K = 3 + G floats)
// comp 2 = regulating absorber (natural boron) per unit concentration; its local density is bmap (tally grid).
// then sig_maj[G], then chi cdf[G]
HD void history(int i, const float *sx, const float *sy, const float *sw, const int *sg,
                float *bx, float *by, float *bw, int *bcnt, int bcap,
                float *phi, float *tal, const float *map, const float *bmap, const float *xs,
                int G, int W, int H, int tf, float dx, int bc, u64 seed, int maxcoll) {
    const int K = 3 + G;
    const float *maj = xs + 3 * G * K;
    const float *chi = maj + G;
    const int Wt = W / tf, Ht = H / tf, NT = Wt * Ht;
    const float Lx = W * dx, Ly = H * dx, PI2 = 6.2831853f;
    u64 s = seed ^ ((u64)(i + 1) * 0xD1B54A32D192ED03ULL);
    smix(&s);
    float x = sx[i], y = sy[i], w = sw[i];
    int g = sg[i];
    if (g < 0) { float r = rnd(&s); g = 0; while (g < G - 1 && r > chi[g]) g++; }
    float mu = 2.f * rnd(&s) - 1.f, st = sqrtf(fmaxf(0.f, 1.f - mu * mu)), ph = PI2 * rnd(&s);
    float ux = st * cosf(ph), uy = st * sinf(ph);
    for (int c = 0; c < maxcoll; c++) {
        float smaj = maj[g];
        float d = -LOGF(rnd(&s)) / smaj;
        x += d * ux; y += d * uy;
        if (x < 0.f || x >= Lx) {
            if (!(bc & 1)) { AADD(&tal[0], w); return; }
            while (x < 0.f || x >= Lx) { if (x < 0.f) x = -x; else x = 2.f * Lx - x - 1e-4f * dx; ux = -ux; }
        }
        if (y < 0.f || y >= Ly) {
            if (!(bc & 2)) { AADD(&tal[0], w); return; }
            while (y < 0.f || y >= Ly) { if (y < 0.f) y = -y; else y = 2.f * Ly - y - 1e-4f * dx; uy = -uy; }
        }
        int ix = min((int)(x / dx), W - 1), iy = min((int)(y / dx), H - 1);
        float m = map[iy * W + ix];
        float bc_ = bmap[(iy / tf) * Wt + ix / tf];
        {   // collision-estimator flux, split by component so reaction rates are exact on the coarse tally grid
            int ti = g * NT + (iy / tf) * Wt + ix / tf;
            float sc = w / smaj;
            if (m < 1.f) AADD(&phi[ti], sc * (1.f - m));
            if (m > 0.f) AADD(&phi[G * NT + ti], sc * m);
        }
        float p0 = (1.f - m) * xs[g * K], p1 = m * xs[(G + g) * K], p2 = bc_ * xs[(2 * G + g) * K];
        float r = rnd(&s) * smaj;
        if (r >= p0 + p1 + p2) continue;                  // virtual collision
        int base = ((r < p0) ? g : (r < p0 + p1) ? G + g : 2 * G + g) * K;   // collided component
        if (rnd(&s) < xs[base + 1]) {                     // absorption (capture or fission)
            AADD(&tal[1], w);
            int k = (int)(w * xs[base + 2] + rnd(&s));
            if (k > 0) {
                AADD(&tal[2], (float)k);
                int j = AADDI(bcnt, k);
                for (int q = 0; q < k; q++) {
                    if (j + q < bcap) { bx[j + q] = x; by[j + q] = y; bw[j + q] = 1.f; }
                    else AADD(&tal[4], 1.f);
                }
            }
            return;
        }
        float r2 = rnd(&s);                               // scattering: outgoing group from the component's CDF
        int ng = 0;
        while (ng < G - 1 && r2 > xs[base + 3 + ng]) ng++;
        g = ng;
        mu = 2.f * rnd(&s) - 1.f; st = sqrtf(fmaxf(0.f, 1.f - mu * mu)); ph = PI2 * rnd(&s);
        ux = st * cosf(ph); uy = st * sinf(ph);
    }
    AADD(&tal[5], w);                                     // history cut at maxcoll (should stay ~0)
}

#ifdef __CUDACC__
extern "C" __global__ void transport(int n, const float *sx, const float *sy, const float *sw, const int *sg,
                                     float *bx, float *by, float *bw, int *bcnt, int bcap,
                                     float *phi, float *tal, const float *map, const float *bmap, const float *xs,
                                     int G, int W, int H, int tf, float dx, int bc, u64 seed, int maxcoll) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) history(i, sx, sy, sw, sg, bx, by, bw, bcnt, bcap, phi, tal, map, bmap, xs, G, W, H, tf, dx, bc, seed, maxcoll);
}
#else
void transport(int n, const float *sx, const float *sy, const float *sw, const int *sg,
               float *bx, float *by, float *bw, int *bcnt, int bcap,
               float *phi, float *tal, const float *map, const float *bmap, const float *xs,
               int G, int W, int H, int tf, float dx, int bc, u64 seed, int maxcoll) {
    #pragma omp parallel for schedule(dynamic, 256)
    for (int i = 0; i < n; i++) history(i, sx, sy, sw, sg, bx, by, bw, bcnt, bcap, phi, tal, map, bmap, xs, G, W, H, tf, dx, bc, seed, maxcoll);
}
#endif
