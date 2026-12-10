/* SPDX-License-Identifier: GPL-3.0-only
 * Copyright (C) 2026 pirelli20062
 */
/* Mixed scalar/SIMD workloads resembling what general-purpose benchmarks
 * (compression, navigation, text processing, ray tracing, image filters) spend
 * time on.  Built twice: -march=haswell (what an AVX2 build of an application
 * looks like: BMI2 shifts, ANDN, TZCNT, scalar FMA everywhere) and
 * -march=ivybridge (the native reference).
 *
 * Usage: suite [kernel] [reps]     prints "<kernel> <ms>" lines (min of reps).
 */
#define _GNU_SOURCE
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double
now_ms(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1e3 + ts.tv_nsec / 1e6;
}

static uint64_t g_sink;

static uint64_t rng_s = 0x9E3779B97F4A7C15ull;
static inline uint64_t
rng(void)
{
    rng_s ^= rng_s << 13;
    rng_s ^= rng_s >> 7;
    rng_s ^= rng_s << 17;
    return rng_s;
}

/* ---------------- LZ77 match finder (compression) ---------------- */
#define LZ_N (1 << 20)
static uint8_t *lz_buf;
static uint32_t lz_head[1 << 16];
static uint32_t lz_chain[LZ_N];

static void
lz_setup(void)
{
    lz_buf = malloc(LZ_N + 64);
    /* text-like data with repetitions */
    const char *words[] = { "the ", "quick ", "brown ", "fox ", "jumps ", "over ", "lazy ",
                            "dog ", "and ", "runs ", "away ", "from ", "a ", "cat ", "\n" };
    size_t p = 0;
    while (p < LZ_N) {
        const char *w = words[rng() % 15];
        size_t l = strlen(w);
        if (p + l > LZ_N)
            l = LZ_N - p;
        memcpy(lz_buf + p, w, l);
        p += l;
        if ((rng() & 63) == 0)
            lz_buf[p - 1] ^= (uint8_t)rng();
    }
    memset(lz_buf + LZ_N, 0, 64);
}

static inline uint32_t
lz_hash(const uint8_t *p)
{
    uint32_t v;
    memcpy(&v, p, 4);
    return (v * 2654435761u) >> 16;
}

static void
k_lz(void)
{
    memset(lz_head, 0xff, sizeof(lz_head));
    uint64_t total = 0;
    uint32_t i = 0;
    while (i + 8 < LZ_N) {
        uint32_t h = lz_hash(lz_buf + i);
        uint32_t cand = lz_head[h];
        lz_chain[i] = cand;
        lz_head[h] = i;
        uint32_t best = 0;
        for (int d = 0; d < 8 && cand != 0xffffffffu && i - cand < 65536; d++) {
            uint64_t a, b;
            uint32_t len = 0;
            while (i + len + 8 < LZ_N) {
                memcpy(&a, lz_buf + i + len, 8);
                memcpy(&b, lz_buf + cand + len, 8);
                uint64_t x = a ^ b;
                if (x) {
                    len += __builtin_ctzll(x) >> 3;
                    break;
                }
                len += 8;
                if (len > 256)
                    break;
            }
            if (len > best)
                best = len;
            cand = lz_chain[cand];
        }
        if (best >= 4) {
            total += best;
            i += best;
        } else {
            i++;
        }
    }
    g_sink += total;
}

/* ---------------- bit reader / Huffman-like decode ---------------- */
#define BR_N (1 << 21)
static uint64_t *br_words;
static uint16_t br_tab[1 << 11];

static void
br_setup(void)
{
    br_words = malloc(BR_N / 8 * 8 + 64);
    for (size_t i = 0; i < BR_N / 8 + 8; i++)
        br_words[i] = rng();
    for (int i = 0; i < (1 << 11); i++)
        br_tab[i] = (uint16_t)(((i * 7) & 0xff) | ((1 + (i % 11)) << 8));
}

static void
k_bits(void)
{
    const uint8_t *p = (const uint8_t *)br_words;
    uint64_t bitpos = 0, acc = 0;
    const uint64_t limit = (uint64_t)(BR_N - 16) * 8;
    while (bitpos < limit) {
        uint64_t w;
        memcpy(&w, p + (bitpos >> 3), 8);
        w >>= (bitpos & 7);
        uint32_t e = br_tab[w & 0x7ff];
        acc += e & 0xff;
        bitpos += e >> 8;
        /* second symbol with variable shifts (shlx/shrx territory) */
        uint32_t s = (uint32_t)(w >> (e >> 8)) & 31;
        acc ^= (acc << s) | (acc >> (63 & -s));
    }
    g_sink += acc;
}

/* ---------------- Dijkstra on a grid (navigation) ---------------- */
#define GW 384
#define GN (GW * GW)
static uint32_t *g_cost;
static uint32_t *g_dist;
static uint32_t *g_heap;
static uint32_t *g_pos;

static void
graph_setup(void)
{
    g_cost = malloc(GN * 4);
    g_dist = malloc(GN * 4);
    g_heap = malloc(GN * 4 * 2);
    g_pos = malloc(GN * 4);
    for (int i = 0; i < GN; i++)
        g_cost[i] = 1 + (rng() % 9);
}

static inline void
h_up(uint32_t *n, uint32_t k)
{
    uint32_t v = g_heap[k];
    while (k > 0) {
        uint32_t p = (k - 1) >> 1;
        if (g_dist[g_heap[p]] <= g_dist[v])
            break;
        g_heap[k] = g_heap[p];
        g_pos[g_heap[k]] = k;
        k = p;
    }
    g_heap[k] = v;
    g_pos[v] = k;
    (void)n;
}

static void
k_dijkstra(void)
{
    for (int i = 0; i < GN; i++) {
        g_dist[i] = 0xffffffffu;
        g_pos[i] = 0xffffffffu;
    }
    uint32_t n = 0;
    g_dist[0] = 0;
    g_heap[n++] = 0;
    g_pos[0] = 0;
    while (n) {
        uint32_t u = g_heap[0];
        g_pos[u] = 0xfffffffeu;
        uint32_t last = g_heap[--n];
        if (n) {
            uint32_t k = 0;
            for (;;) {
                uint32_t c = 2 * k + 1;
                if (c >= n)
                    break;
                if (c + 1 < n && g_dist[g_heap[c + 1]] < g_dist[g_heap[c]])
                    c++;
                if (g_dist[g_heap[c]] >= g_dist[last])
                    break;
                g_heap[k] = g_heap[c];
                g_pos[g_heap[k]] = k;
                k = c;
            }
            g_heap[k] = last;
            g_pos[last] = k;
        }
        int x = u % GW, y = u / GW;
        static const int dx[4] = { 1, -1, 0, 0 }, dy[4] = { 0, 0, 1, -1 };
        for (int d = 0; d < 4; d++) {
            int nx = x + dx[d], ny = y + dy[d];
            if ((unsigned)nx >= GW || (unsigned)ny >= GW)
                continue;
            uint32_t v = ny * GW + nx;
            if (g_pos[v] == 0xfffffffeu)
                continue;
            uint32_t nd = g_dist[u] + g_cost[v];
            if (nd < g_dist[v]) {
                g_dist[v] = nd;
                if (g_pos[v] == 0xffffffffu) {
                    g_heap[n] = v;
                    g_pos[v] = n;
                    n++;
                }
                h_up(&n, g_pos[v]);
            }
        }
    }
    g_sink += g_dist[GN - 1];
}

/* ---------------- text: tokenize + hash table word count ---------------- */
#define HT_SZ (1 << 15)
static struct {
    uint64_t h;
    uint32_t cnt;
} ht[HT_SZ];

static void
k_text(void)
{
    memset(ht, 0, sizeof(ht));
    const uint8_t *p = lz_buf, *end = lz_buf + LZ_N;
    uint64_t words = 0;
    while (p < end) {
        while (p < end && (*p == ' ' || *p == '\n'))
            p++;
        uint64_t h = 1469598103934665603ull;
        const uint8_t *s = p;
        while (p < end && *p != ' ' && *p != '\n') {
            uint8_t c = *p++;
            if (c >= 'A' && c <= 'Z')
                c += 32;
            h = (h ^ c) * 1099511628211ull;
        }
        if (p == s)
            continue;
        h ^= h >> 29;
        uint32_t i = (uint32_t)(h & (HT_SZ - 1));
        while (ht[i].cnt && ht[i].h != h)
            i = (i + 1) & (HT_SZ - 1);
        ht[i].h = h;
        ht[i].cnt++;
        words++;
    }
    g_sink += words;
}

/* ---------------- ray tracer (scalar double, FMA-heavy) ---------------- */
typedef struct {
    double x, y, z;
} v3;
static inline v3
v_add(v3 a, v3 b)
{
    return (v3){ a.x + b.x, a.y + b.y, a.z + b.z };
}
static inline v3
v_sub(v3 a, v3 b)
{
    return (v3){ a.x - b.x, a.y - b.y, a.z - b.z };
}
static inline v3
v_mul(v3 a, double s)
{
    return (v3){ a.x * s, a.y * s, a.z * s };
}
static inline double
v_dot(v3 a, v3 b)
{
    return a.x * b.x + a.y * b.y + a.z * b.z;
}
static inline v3
v_norm(v3 a)
{
    return v_mul(a, 1.0 / sqrt(v_dot(a, a)));
}

#define NSPH 24
static v3 sph_c[NSPH];
static double sph_r[NSPH];

static void
rt_setup(void)
{
    for (int i = 0; i < NSPH; i++) {
        sph_c[i] = (v3){ (double)(rng() % 200) / 20 - 5, (double)(rng() % 200) / 20 - 5,
                         5 + (double)(rng() % 100) / 10 };
        sph_r[i] = 0.3 + (double)(rng() % 10) / 10;
    }
}

static double
trace(v3 o, v3 d, int depth)
{
    double best = 1e30;
    int hit = -1;
    for (int i = 0; i < NSPH; i++) {
        v3 oc = v_sub(o, sph_c[i]);
        double b = v_dot(oc, d);
        double c = v_dot(oc, oc) - sph_r[i] * sph_r[i];
        double disc = b * b - c;
        if (disc > 0) {
            double t = -b - sqrt(disc);
            if (t > 1e-6 && t < best) {
                best = t;
                hit = i;
            }
        }
    }
    if (hit < 0)
        return 0.2 + 0.8 * d.y * d.y;
    v3 p = v_add(o, v_mul(d, best));
    v3 n = v_norm(v_sub(p, sph_c[hit]));
    v3 l = v_norm((v3){ 1, 1, -1 });
    double diff = fmax(0, v_dot(n, l));
    if (depth < 3) {
        v3 r = v_sub(d, v_mul(n, 2 * v_dot(d, n)));
        return 0.6 * diff + 0.4 * trace(p, r, depth + 1);
    }
    return diff;
}

static void
k_ray(void)
{
    double acc = 0;
    const int W = 192, H = 144;
    for (int y = 0; y < H; y++)
        for (int x = 0; x < W; x++) {
            v3 d = v_norm((v3){ (x - W / 2) / (double)W, (y - H / 2) / (double)W, 1 });
            acc += trace((v3){ 0, 0, 0 }, d, 0);
        }
    g_sink += (uint64_t)(acc * 1000);
}

/* ---------------- image: 3x3 blur + gamma on u8 RGBA (vectorizable) ---------------- */
#define IW 1024
#define IH 768
static uint8_t *img_in, *img_out;
static float *img_f;

static void
img_setup(void)
{
    img_in = malloc(IW * IH * 4);
    img_out = malloc(IW * IH * 4);
    img_f = malloc(IW * IH * 4 * sizeof(float));
    for (int i = 0; i < IW * IH * 4; i++)
        img_in[i] = (uint8_t)rng();
}

static void
k_blur(void)
{
    for (int y = 1; y < IH - 1; y++) {
        const uint8_t *r0 = img_in + (y - 1) * IW * 4, *r1 = r0 + IW * 4, *r2 = r1 + IW * 4;
        uint8_t *o = img_out + y * IW * 4;
        for (int x = 4; x < (IW - 1) * 4; x++) {
            unsigned s = r0[x - 4] + 2 * r0[x] + r0[x + 4] + 2 * r1[x - 4] + 4 * r1[x] +
                2 * r1[x + 4] + r2[x - 4] + 2 * r2[x] + r2[x + 4];
            o[x] = (uint8_t)(s >> 4);
        }
    }
    g_sink += img_out[IW * 4 * 5 + 17];
}

static void
k_filter(void)
{
    const float k = 1.0f / 255.0f;
    for (int i = 0; i < IW * IH * 4; i++)
        img_f[i] = img_in[i] * k;
    for (int i = 0; i < IW * IH * 4; i++) {
        float v = img_f[i];
        v = v * v * (3.0f - 2.0f * v); /* smoothstep */
        v = v * 0.9f + 0.05f;
        img_out[i] = (uint8_t)(v * 255.0f + 0.5f);
    }
    g_sink += img_out[123];
}

/* ---------------- matrix multiply float (SIMD FMA) ---------------- */
#define MN 192
static float ma[MN * MN], mb[MN * MN], mc[MN * MN];

static void
k_sgemm(void)
{
    memset(mc, 0, sizeof(mc));
    for (int i = 0; i < MN; i++)
        for (int k = 0; k < MN; k++) {
            float a = ma[i * MN + k];
            for (int j = 0; j < MN; j++)
                mc[i * MN + j] += a * mb[k * MN + j];
        }
    g_sink += (uint64_t)mc[77];
}

/* ---------------- qsort of records (branchy, calls) ---------------- */
typedef struct {
    uint32_t key;
    uint32_t val;
} rec;
#define RN 300000
static rec *recs, *recs0;

static int
rec_cmp(const void *a, const void *b)
{
    uint32_t x = ((const rec *)a)->key, y = ((const rec *)b)->key;
    return (x > y) - (x < y);
}

static void
sort_setup(void)
{
    recs = malloc(RN * sizeof(rec));
    recs0 = malloc(RN * sizeof(rec));
    for (int i = 0; i < RN; i++)
        recs0[i] = (rec){ (uint32_t)rng(), (uint32_t)i };
}

static void
k_sort(void)
{
    memcpy(recs, recs0, RN * sizeof(rec));
    qsort(recs, RN, sizeof(rec), rec_cmp);
    g_sink += recs[RN / 2].val;
}

/* ---------------- crc/hash mixing (rotates, multiplies) ---------------- */
static void
k_hash(void)
{
    const uint64_t *w = (const uint64_t *)lz_buf;
    uint64_t h1 = 1, h2 = 2, h3 = 3, h4 = 4;
    for (size_t i = 0; i + 4 <= LZ_N / 8; i += 4) {
        h1 = ((h1 ^ w[i]) * 0x9E3779B185EBCA87ull);
        h1 = (h1 << 31) | (h1 >> 33);
        h2 = ((h2 ^ w[i + 1]) * 0xC2B2AE3D27D4EB4Full);
        h2 = (h2 << 27) | (h2 >> 37);
        h3 += w[i + 2] * 0x165667B19E3779F9ull;
        h3 = (h3 << 33) | (h3 >> 31);
        h4 ^= w[i + 3] + (h4 << 6) + (h4 >> 2);
    }
    for (int r = 0; r < 8; r++)
        for (size_t i = 0; i < LZ_N / 8; i++) {
            unsigned __int128 m = (unsigned __int128)(h1 ^ w[i]) * 0x9E3779B97F4A7C15ull;
            h1 = (uint64_t)m ^ (uint64_t)(m >> 64);
        }
    g_sink += h1 ^ h2 ^ h3 ^ h4;
}

typedef struct {
    const char *name;
    void (*fn)(void);
} kernel_t;

static const kernel_t kernels[] = {
    { "lz", k_lz },         { "bits", k_bits },     { "dijkstra", k_dijkstra },
    { "text", k_text },     { "ray", k_ray },       { "blur", k_blur },
    { "filter", k_filter }, { "sgemm", k_sgemm },   { "sort", k_sort },
    { "hash", k_hash },
};

int
main(int argc, char **argv)
{
    const char *only = argc > 1 ? argv[1] : "all";
    int reps = argc > 2 ? atoi(argv[2]) : 5;
    lz_setup();
    br_setup();
    graph_setup();
    rt_setup();
    img_setup();
    sort_setup();
    for (int i = 0; i < MN * MN; i++) {
        ma[i] = (float)(rng() % 100) / 50;
        mb[i] = (float)(rng() % 100) / 50;
    }
    double total = 0;
    for (size_t k = 0; k < sizeof(kernels) / sizeof(kernels[0]); k++) {
        if (strcmp(only, "all") && strcmp(only, kernels[k].name))
            continue;
        double best = 1e30;
        for (int r = 0; r < reps; r++) {
            double t0 = now_ms();
            kernels[k].fn();
            double t = now_ms() - t0;
            if (t < best)
                best = t;
        }
        total += best;
        printf("%-9s %8.2f\n", kernels[k].name, best);
    }
    printf("%-9s %8.2f\n", "TOTAL", total);
    fprintf(stderr, "sink %llu\n", (unsigned long long)g_sink);
    return 0;
}
