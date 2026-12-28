// Copyright (c) 2026 Kevin John Cutler
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

// edtnd: exact Euclidean distances and nearest pixels on N-D grids.
//
// edtsq     squared distance from each pixel to the nearest boundary
// nearest   index of, and squared distance to, the nearest nonzero pixel
//
// Boundaries come from a "source", which answers two questions about pixel i:
//   fg(i)       is it foreground?
//   joined(i)   is it connected to the next pixel along the current axis?
// Labels answers from an image. Graph answers from connectivity bits, so it can
// also hold boundaries inside one label.
//
// Both transforms work one axis at a time. Along an axis the exact result is
//     out[y] = min( border(y)^2 , min_q f[q] + w^2 (y-q)^2 )
// with q over the WHOLE line. Boundaries need no special handling in the min-plus
// part: if one lies between q and y, then |y-q| >= border(y) and f >= 0, so
// that candidate can never beat the border term. Between labels, the pixel across
// the boundary has f = 0, so later axes see it. A wall inside a graph has no such
// pixel, so ``spread`` carries its loose ends across the earlier axes. ``nearest`` has no border term
// and remembers which q won. Several neighboring lines are solved together.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <type_traits>
#include <utility>
#include <vector>
namespace edtnd {
// Measured: lines solved together for distances and for nearest pixels, and the rows
// to scan before the envelope is cheaper.
#ifndef EDTND_TUNED
#ifdef __AVX__
#define EDTND_TUNED 32, 32, 48
#else
#define EDTND_TUNED 64, 16, 20
#endif
#endif
struct Tuning { int distance, nearest, lim; };
constexpr Tuning TUNED{EDTND_TUNED};
constexpr int LIM = TUNED.lim;
constexpr float INF = std::numeric_limits<float>::infinity();
static inline float mn(float a, float b) { return a < b ? a : b; }

// Floats that are >= 0 sort like their bits, and unlike a float maximum an integer
// one vectorizes without -ffast-math.
static inline int32_t bits(float a) { int32_t i; std::memcpy(&i, &a, 4); return i; }
static inline float unbits(int32_t i) { float a; std::memcpy(&a, &i, 4); return a; }

// ---- where boundaries come from --------------------------------------------

template <typename T> struct Labels {
  static constexpr bool walls = false;
  const T* p; int64_t st;
  Labels axis(int, int, int64_t stride) const { return {p, stride}; }
  Labels at(int64_t i) const { return {p + i, st}; }
  bool fg(int64_t i) const { return p[i] != 0; }
  bool joined(int64_t i) const { return p[i] == p[i+st]; }
};

// Bit 0 marks foreground; bit 2*(dims-1-a)+1 joins a pixel to the next one along
// axis a. Any nonzero value is foreground. G needs 2*dims bits at most.
template <typename G> struct Graph {
  static constexpr bool walls = true;
  const G* p; int shift;
  Graph axis(int a, int dims, int64_t) const { return {p, 2*(dims-1-a)+1}; }
  Graph at(int64_t i) const { return {p + i, shift}; }
  bool fg(int64_t i) const { return p[i] != 0; }
  bool joined(int64_t i) const { return (p[i] & G(G(1) << shift)) != 0; }
  G link(int64_t i) const { return G(p[i] >> shift); }                 // in bit 0
};

// ---- min-plus along one axis -----------------------------------------------

struct None {};                                   // "do not track which pixel won"
template <typename I> constexpr bool tracks = !std::is_same<I, None>::value;
template <typename I> constexpr int lanes = tracks<I> ? TUNED.nearest : TUNED.distance;

template <typename I> struct Scratch {
  static constexpr int W = lanes<I>;
  std::vector<float> f, up, best, line; std::vector<double> z, inv; std::vector<int> v; std::vector<I> from, to;
  void size(size_t n) {
    if (v.size() > n) return;
    f.resize(n*W); up.resize(n*W); best.resize(n*W); line.resize(n+1); z.resize(n+2); inv.resize(n+1);
    if (tracks<I>) { from.resize(n*W); to.resize(n*W); }
    for (size_t k = 1; k <= n; k++) inv[k] = 1.0/double(k);
    v.resize(n+1);
  }
};

template <int M> static inline float largest(const float* a, const float* b, int m_) {
  const int m = M ? M : m_; int32_t t = 0;
  for (int x = 0; x < m; x++) { const int32_t c = bits(mn(a[x], b[x])); t = t > c ? t : c; }
  return unbits(t);
}

// Lower envelope of parabolas for lane x; used where distances are long. A pixel
// with f == 0 shields everything behind it, so each gap between zeros is solved on
// its own. Equal distances go to the lower q.
template <typename I> inline void envelope(int x, int64_t n, float w2, Scratch<I>& s) {
  constexpr int W = lanes<I>; const float* f = s.f.data() + x; float* best = s.best.data() + x;
  int* v = s.v.data(); double* z = s.z.data(); float* g = s.line.data(); const double* inv = s.inv.data();
  for (int64_t i = 0; i < n; i++) g[i] = f[i*W];
  const double i2 = 0.5/w2;
  for (int64_t i = 0; i < n;) {
    if (g[i] == 0) { i++; continue; }
    const int64_t lo = i ? i-1 : 0; while (i < n && g[i] != 0) i++;
    const int64_t hi = i < n ? i+1 : n;
    int k = -1;
    for (int64_t q = lo; q < hi; q++) {
      const float fq = g[q]; if (!(fq < INF)) continue;
      double at = -std::numeric_limits<double>::infinity();
      while (k >= 0) {
        const int p = v[k];
        const double c = (double(fq) - double(g[p]))*i2*inv[q-p] + 0.5*double(q+p);
        if (c > z[k]) { at = c; break; }
        k--;
      }
      k++; v[k] = int(q); z[k] = at;
    }
    int64_t y = lo;
    for (int j = 0; j <= k; j++) {
      int64_t end = hi;
      // 1e-9 absorbs rounding: a true crossing is never that close to a pixel
      // without being on it.
      if (j < k) { const double e = z[j+1] + 1e-9; if (e < double(y)) continue; if (e < double(hi-1)) end = int64_t(e) + 1; }
      const int vj = v[j]; const float gj = g[vj];
      for (; y < end; y++) {
        const float d = float(int(y) - vj), r = gj + w2*d*d;
        if constexpr (tracks<I>) { best[y*W] = r; s.to[y*W+x] = s.from[vj*W+x]; } else best[y*W] = mn(best[y*W], r);
      }
    }
  }
}

// Exact min-plus for row y, all lanes at once, looking no farther than the largest
// distance still possible. Returns the steps used, or -1 past ``limit``.
template <int M, typename I>
inline int scan(const float* __restrict F, float* __restrict b, const float* __restrict prev, const I* __restrict from, I* __restrict id,
                int64_t y, int64_t n, int m_, float w2, int limit) {
  constexpr int W = lanes<I>; const int m = M ? M : m_; float reach = largest<M>(b, prev, m);
  int k = 1;
  while (k < n) {
    const float c = w2*float(k)*float(k);
    if (c > reach*1.00001f) break;
    if (k > limit) return -1;
    const bool lo = y-k >= 0, hi = y+k < n; if (!lo && !hi) break;
    const float *l = F + (y-k)*W, *h = F + (y+k)*W;
    if constexpr (tracks<I>) {                    // equal distances go to the lower q
      if (lo) { const I* i = from + (y-k)*W; for (int x = 0; x < m; x++) { const float r = l[x] + c; const bool t = r <= b[x]; b[x] = t ? r : b[x]; id[x] = t ? i[x] : id[x]; } }
      if (hi) { const I* i = from + (y+k)*W; for (int x = 0; x < m; x++) { const float r = h[x] + c; const bool t = r < b[x];  b[x] = t ? r : b[x]; id[x] = t ? i[x] : id[x]; } }
    } else if (k >= 4 && y-k-3 >= 0 && y+k+3 < n) {   // four steps per pass over the lanes
      const float c1 = w2*float(k+1)*float(k+1), c2 = w2*float(k+2)*float(k+2), c3 = w2*float(k+3)*float(k+3); int32_t top = 0;
      for (int x = 0; x < m; x++) {
        float v = mn(b[x], mn(l[x], h[x]) + c);
        v = mn(v, mn(l[x-W], h[x+W]) + c1); v = mn(v, mn(l[x-2*W], h[x+2*W]) + c2); v = mn(v, mn(l[x-3*W], h[x+3*W]) + c3);
        b[x] = v; const int32_t t = bits(mn(v, prev[x])); top = top > t ? top : t;
      }
      reach = unbits(top); k += 4; continue;
    }
    else if (lo && hi) for (int x = 0; x < m; x++) b[x] = mn(b[x], mn(l[x], h[x]) + c);
    else if (lo)       for (int x = 0; x < m; x++) b[x] = mn(b[x], l[x] + c);
    else               for (int x = 0; x < m; x++) b[x] = mn(b[x], h[x] + c);
    if ((k & 3) == 3) reach = largest<M>(b, prev, m);
    k++;
  }
  return k;
}

// s.f holds the input rows and s.best the starting bounds; the result replaces s.best.
template <int M, typename I> inline void minplus(int64_t n, int m_, float w, Scratch<I>& s) {
  constexpr int W = lanes<I>; const int m = M ? M : m_; const float w2 = w*w; const float* F = s.f.data(); float* B = s.best.data();
  const I* from = s.from.data(); I* to = s.to.data();
  auto row = [&](int64_t y) { return tracks<I> ? to + y*W : to; };
  float prev[W]; for (int x = 0; x < W; x++) prev[x] = INF;
  // Probe a few rows to choose the method from the data alone, so the output does
  // not depend on thread count or timing. A probed row is simply solved early.
  int cost = 0; const int probes = n < 16 ? 0 : 6;
  for (int p = 0; p < probes; p++) {
    const int64_t y = (2*p+1)*n/(2*probes); const int c = scan<M>(F, B + y*W, prev, from, row(y), y, n, m, w2, LIM*2);
    cost += c < 0 ? LIM*2 : c;
  }
  if (cost > LIM*probes) { for (int x = 0; x < m; x++) envelope(x, n, w2, s); return; }
  for (int64_t y = 0; y < n; y++) {
    float* b = B + y*W; scan<M>(F, b, prev, from, row(y), y, n, m, w2, int(n));
    for (int x = 0; x < m; x++) { const float r = std::sqrt(b[x]) + w; prev[x] = r*r; }   // a distance changes by at most w per step
  }
}

// ---- one axis of each transform --------------------------------------------

// m <= lanes neighboring lines of length n and stride st.
template <int M, typename Src>
inline void edt_tile(const Src src, float* out, int64_t n, int64_t st, int m_, float w, bool bb, Scratch<None>& s) {
  constexpr int W = lanes<None>; const int m = M ? M : m_; const float w2 = w*w;
  s.size(size_t(n));
  float *F = s.f.data(), *U = s.up.data(), *B = s.best.data();
  // Steps to the last border before y, then after y.
  int32_t any = 0;
  for (int64_t y = 0; y < n; y++) {
    const Src l = src.at(y*st), p = src.at((y ? y-1 : 0)*st); float* __restrict u = U + y*W; const float* __restrict q = u - W;
    if (y == 0) for (int x = 0; x < m; x++) u[x] = l.fg(x) ? (bb ? 1.f : INF) : 0.f;
    else        for (int x = 0; x < m; x++) { const float c = p.joined(x) ? q[x] + 1.f : 1.f; u[x] = l.fg(x) ? c : 0.f; }
    for (int x = 0; x < m; x++) { const int32_t c = bits(u[x]); any = any > c ? any : c; }
  }
  if (any == 0) return;
  float dn[W];
  for (int64_t y = n; y-- > 0;) {
    const Src l = src.at(y*st); const float* __restrict u = U + y*W; const float* __restrict o = out + y*st;
    float* __restrict b = B + y*W; float* __restrict f = F + y*W;
    if (y == n-1) for (int x = 0; x < m; x++) dn[x] = l.fg(x) ? (bb ? 1.f : INF) : 0.f;
    else          for (int x = 0; x < m; x++) { const float c = l.joined(x) ? dn[x] + 1.f : 1.f; dn[x] = l.fg(x) ? c : 0.f; }
    for (int x = 0; x < m; x++) { const float c = mn(u[x], dn[x]); f[x] = o[x]; b[x] = mn(f[x], w2*c*c); }
  }
  minplus<M>(n, m, w, s);
  for (int64_t y = 0; y < n; y++) std::memcpy(out + y*st, B + y*W, size_t(m)*sizeof(float));
}

template <int M, typename I>
inline void nearest_tile(float* out, I* id, int64_t n, int64_t st, int m_, float w, Scratch<I>& s) {
  constexpr int W = lanes<I>; const int m = M ? M : m_; s.size(size_t(n));
  int32_t any = 0; const size_t fb = size_t(m)*sizeof(float), ib = size_t(m)*sizeof(I);
  for (int64_t y = 0; y < n; y++) {
    const float* f = out + y*st; for (int x = 0; x < m; x++) { const int32_t c = bits(f[x]); any = any > c ? any : c; }
    std::memcpy(s.f.data() + y*W, f, fb); std::memcpy(s.best.data() + y*W, f, fb);
    std::memcpy(s.from.data() + y*W, id + y*st, ib); std::memcpy(s.to.data() + y*W, id + y*st, ib);
  }
  if (any == 0) return;
  minplus<M>(n, m, w, s);
  for (int64_t y = 0; y < n; y++) { std::memcpy(out + y*st, s.best.data() + y*W, fb); std::memcpy(id + y*st, s.to.data() + y*W, ib); }
}

// The innermost axis is contiguous, so plain runs are best.
template <typename Src> inline void edt_row(const Src l, float* o, int64_t n, float w, bool bb) {
  const float w2 = w*w;
  for (int64_t i = 0; i < n;) {
    if (!l.fg(i)) { do o[i++] = 0; while (i < n && !l.fg(i)); continue; }
    int64_t e = i + 1; while (e < n && l.joined(e-1) && l.fg(e)) e++;
    const bool L = i > 0 || bb, R = e < n || bb; const int64_t len = e - i, mid = L && R ? (len + 1)/2 : L ? len : 0;
    for (int64_t k = 0; k < mid; k++) { const float d = float(int(k+1)); o[i+k] = w2*d*d; }
    if (R) for (int64_t k = mid; k < len; k++) { const float d = float(int(len-k)); o[i+k] = w2*d*d; }
    else if (!L) for (int64_t k = 0; k < len; k++) o[i+k] = INF;
    i = e;
  }
}

template <typename T, typename I> inline void nearest_row(const T* seed, float* o, I* id, int64_t base, int64_t n, float w) {
  const float w2 = w*w; int64_t last = -1;
  auto fill = [&](int64_t b, int64_t e, int64_t q) { for (int64_t y = b; y < e; y++) { const float d = float(int(y - q)); o[y] = w2*d*d; id[y] = I(base + q); } };
  for (int64_t i = 0; i < n; i++) if (seed[i] != 0) {
    const int64_t mid = last < 0 ? 0 : (last + i)/2 + 1;      // the middle pixel goes to the lower seed
    if (last >= 0) fill(last, mid, last);
    fill(mid, i, i); last = i;
  }
  if (last >= 0) fill(last, n, last); else for (int64_t y = 0; y < n; y++) { o[y] = INF; id[y] = I(-1); }
}

// ---- N-D --------------------------------------------------------------------
// par(count, f) must call f(begin, end) on ranges that cover [0, count).

// then(a, stride) runs after each axis but the last.
template <int W, typename Row, typename Tile, typename Then, typename Par>
inline void each_axis(const int64_t* shape, int dims, Par&& par, Row&& row, Tile&& tile, Then&& then) {
  int64_t total = 1, st = 1; for (int d = 0; d < dims; d++) total *= shape[d];
  if (!total) return;
  for (int a = dims; a-- > 0;) {
    const int64_t n = shape[a], outer = total/(n*st), stride = st, cols = (st + W - 1)/W;
    if (a == dims-1) par(outer, [&](int64_t b, int64_t e) { for (int64_t i = b; i < e; i++) row(a, i*n, n); });
    else par(outer*cols, [&](int64_t b, int64_t e) {
      for (int64_t i = b; i < e; i++) tile(a, (i/cols)*n*stride + (i%cols)*W, n, stride, int(std::min<int64_t>(W, stride - (i%cols)*W)));
    });
    if (a < dims-1) then(a, stride);
    st *= n;
  }
}

// Lower envelope for few parabolas: row[x] = min(row[x], g[q] + w^2 (x-q)^2) over the
// sorted positions q, for results up to ``top``.
inline void few(const float* g, const std::vector<int64_t>& q, float* row, int64_t n, float w, float top, std::vector<int64_t>& v, std::vector<double>& z) {
  const float w2 = w*w; v.clear(); z.clear();
  for (const int64_t c : q) {
    double at = -std::numeric_limits<double>::infinity();
    while (!v.empty()) {
      const int64_t o = v.back(); const double x = (double(g[c]) - double(g[o]))/(2.0*w2*double(c-o)) + 0.5*double(c+o);
      if (x > z.back()) { at = x; break; }
      v.pop_back(); z.pop_back();
    }
    v.push_back(c); z.push_back(at);
  }
  for (size_t j = 0; j < v.size(); j++) {
    const int64_t c = v[j]; const float f = g[c]; if (f >= top) continue;
    const double r = std::sqrt(double(top) - double(f))/w + 1;
    // one pixel of overlap absorbs rounding, and the minimum makes it harmless
    const int64_t b = int64_t(std::max({0.0, z[j] - 1, double(c) - r})), e = int64_t(std::min({double(n), j+1 < v.size() ? z[j+1] + 2 : double(n), double(c) + r + 1}));
    for (int64_t x = b; x < e; x++) { const float d = float(int(x - c)); row[x] = mn(row[x], f + w2*d*d); }
  }
}

// Largest of m values >= 0, and the smallest.
static inline float most(const float* a, int64_t m) { int32_t t = 0; for (int64_t x = 0; x < m; x++) { const int32_t c = bits(a[x]); t = t > c ? t : c; } return unbits(t); }
static inline float least(const float* a, int64_t m) { int32_t t = bits(INF); for (int64_t x = 0; x < m; x++) { const int32_t c = bits(a[x]); t = t < c ? t : c; } return unbits(t); }

struct SpreadScratch { std::vector<float> g, line, square, low; std::vector<int64_t> q, v; std::vector<double> z; Scratch<None> s; };

// Lower row[x] to min_q g[q] + w^2 (x-q)^2 where that is below ``top``.
inline void spread_row(const float* __restrict g, float* __restrict row, int64_t n, float w, float top, SpreadScratch& t) {
  t.q.resize(size_t(n)); int64_t* q = t.q.data(); size_t k = 0;
  for (int64_t x = 0; x < n; x++) { q[k] = x; k += g[x] < top; }
  t.q.resize(k); if (!k) return;
  const double radius = std::sqrt(double(top))/w + 1;
  if (radius > 32) { few(g, t.q, row, n, w, top, t.v, t.z); return; }
  const int64_t r = int64_t(radius); t.square.resize(size_t(2*r+1)); float* sq = t.square.data() + r;     // short reach: add each one directly
  for (int64_t d = -r; d <= r; d++) sq[d] = w*w*float(d*d);
  for (const int64_t c : t.q) {
    const int64_t b = std::max<int64_t>(-r, -c), e = std::min(r + 1, n - c); const float f = g[c]; float* __restrict o = row + c;
    for (int64_t d = b; d < e; d++) o[d] = mn(o[d], f + sq[d]);
  }
}

// The same for m <= lanes lines of g with stride st, into out (which may be g).
template <int M> inline void spread_tile(float* g, float* out, int64_t n, int64_t st, int m_, float w, float top, SpreadScratch& t) {
  constexpr int W = lanes<None>; const int m = M ? M : m_; const size_t fb = size_t(m)*sizeof(float); const float w2 = w*w;
  t.low.resize(size_t(n)); float* low = t.low.data(); float lowest = INF;
  t.q.clear();
  for (int64_t y = 0; y < n; y++) { low[y] = least(g + y*st, m); if (low[y] < top) { t.q.push_back(y); lowest = mn(lowest, low[y]); } }
  if (t.q.empty()) return;
  const int64_t rows = int64_t(t.q.size()), a = t.q.front(), z = t.q.back();
  const int64_t reach = int64_t(std::min(double(n), std::sqrt(double(top - lowest))/w + 1)); const bool same = g == out;
  if (std::min(rows, 2*reach + 1) > 2*LIM) {
    t.s.size(size_t(n));
    for (int64_t y = 0; y < n; y++) {
      const float* __restrict f = g + y*st; const float* h = out + y*st; float* __restrict b = t.s.best.data() + y*W;
      for (int x = 0; x < m; x++) b[x] = mn(f[x], h[x]);
      std::memcpy(t.s.f.data() + y*W, f, fb);
    }
    minplus<M>(n, m, w, t.s);
    for (int64_t y = 0; y < n; y++) std::memcpy(out + y*st, t.s.best.data() + y*W, fb);
    return;
  }
  const float* F = g; int64_t fs = st;
  if (same) { t.s.size(size_t(n)); for (int64_t y = a; y <= z; y++) std::memcpy(t.s.f.data() + y*W, g + y*st, fb); F = t.s.f.data(); fs = W; }
  for (int64_t y = std::max<int64_t>(0, a - reach), e = std::min(n, z + reach + 1); y < e; y++) {
    float* __restrict o = out + y*st; float high = same ? top : most(o, m);
    if (rows <= reach) {                          // few rows: visit just those
      for (const int64_t l : t.q) {
        const float d = float(int(y - l)), c = w2*d*d; if (low[l] + c >= high) continue;
        const float* __restrict p = F + l*fs; for (int x = 0; x < m; x++) o[x] = mn(o[x], p[x] + c);
      }
      continue;
    }
    for (int64_t k = 0; k <= reach; k++) {
      const float c = w2*float(k)*float(k); if (lowest + c >= high) break;
      const int64_t l = y - k, h = y + k; const bool lo = l >= 0 && low[l] + c < high, hi = k && h < n && low[h] + c < high;
      const float *__restrict p = F + l*fs, *__restrict q = F + h*fs;
      if (lo && hi) for (int x = 0; x < m; x++) o[x] = mn(o[x], mn(p[x], q[x]) + c);
      else if (lo)  for (int x = 0; x < m; x++) o[x] = mn(o[x], p[x] + c);
      else if (hi)  for (int x = 0; x < m; x++) o[x] = mn(o[x], q[x] + c);
      if (!same && (k & 1)) high = most(o, m);
    }
  }
}

// Lower ``out`` to the distance to walls across axis a, for pixels beside them.
//
// Only loose ends matter. Say there is a wall between pixels p and p+1 of a line.
// Seen from the side of a neighboring line, it is no nearer than that line's own
// wall at p, or than a wall between the two lines at p or p+1. Only if there is
// neither does the wall have to be carried over. Graphs of labels have no loose ends.
template <typename Src, typename Par>
void spread(const Src& in, float* out, const int64_t* shape, const float* w, int dims, int a, int64_t st, Par&& par) {
  int64_t total = 1; for (int d = 0; d < dims; d++) total *= shape[d];
  const int64_t n = shape[a], nx = shape[dims-1], slices = total/st, lines = st/nx; const Src A = in.axis(a, dims, st);
  // A slice holds the pixels with one position along a. List the ends by slice.
  std::vector<std::vector<int64_t>> ends; std::vector<std::pair<int32_t, int64_t>> where(size_t(slices), {-1, 0}); std::vector<int64_t> count(size_t(slices), 0); std::mutex lock;
  par(slices, [&](int64_t b, int64_t e) {
    std::vector<int64_t> mine, first; std::vector<uint8_t> loose(size_t(nx + 8));
    for (int64_t t = b; t < e; t++) {
      first.push_back(int64_t(mine.size())); if (t%n == n-1) continue;
      for (int64_t r = 0; r < lines; r++) {
        const int64_t in_slice = r*nx, at = t*st + in_slice;
        int64_t sc = 1;
        for (int c = dims; --c > a; sc *= shape[c]) {
          if (c != dims-1 && in_slice/sc%shape[c] == shape[c]-1) continue;
          const Src C = in.axis(c, dims, sc), p = A.at(at), q = A.at(at+sc), i = C.at(at), j = C.at(at+st);
          const int64_t m = c == dims-1 ? nx-1 : nx; decltype(p.link(0)) any = 0;
          for (int64_t x = 0; x < m; x++) any |= (p.link(x) ^ q.link(x)) & (i.link(x) & j.link(x));
          if (!(any & 1)) continue;
          for (int64_t x = 0; x < m; x++) loose[size_t(x)] = uint8_t((p.link(x) ^ q.link(x)) & i.link(x) & j.link(x) & 1);
          for (int64_t x = m; x < nx + 8; x++) loose[size_t(x)] = 0;
          for (int64_t x = 0; x < m; x += 8) {            // most groups of eight have none
            uint64_t eight; std::memcpy(&eight, &loose[size_t(x)], 8); if (!eight) continue;
            for (int64_t k = x; k < x + 8; k++) if (loose[size_t(k)]) mine.push_back(in_slice + k + (p.link(k) & 1 ? sc : 0));
          }
        }
      }
    }
    if (mine.empty()) return;
    first.push_back(int64_t(mine.size()));
    const std::lock_guard<std::mutex> l(lock); const int32_t id = int32_t(ends.size());
    for (int64_t t = b; t < e; t++) { where[size_t(t)] = {id, first[size_t(t-b)]}; count[size_t(t)] = first[size_t(t-b+1)] - first[size_t(t-b)]; }
    ends.push_back(std::move(mine));
  });
  if (ends.empty()) return;
  par(slices, [&](int64_t b, int64_t e) {
    thread_local SpreadScratch s; s.g.assign(size_t(st), INF); float* g = s.g.data(); const float w2 = w[a]*w[a];
    int64_t block = -1; std::vector<int64_t> walls;          // positions along a that have ends
    for (int64_t t = b; t < e; t++) {
      const int64_t base = t/n*n, y = t - base; float* o = out + t*st;
      if (base != block) { block = base; walls.clear(); for (int64_t p = 0; p < n; p++) if (count[size_t(base+p)]) walls.push_back(p); }
      if (walls.empty()) continue;
      const float top = most(o, st); bool used = false;      // farther ends cannot matter
      for (const int64_t p : walls) {
        const float h = float(int(y <= p ? p+1-y : y-p)), f = w2*h*h; if (f >= top) continue;
        const auto i = where[size_t(base+p)]; const int64_t* x = ends[size_t(i.first)].data() + i.second;
        for (int64_t k = 0, m = count[size_t(base+p)]; k < m; k++) g[x[k]] = mn(g[x[k]], f);
        used = true;
      }
      if (!used) continue;
      if (a == dims-2) spread_row(g, o, nx, w[dims-1], top, s);
      else {
        for (int64_t r = 0; r < lines; r++) {
          float* f = g + r*nx; if (least(f, nx) >= top) continue;
          s.line.assign(size_t(nx), INF); spread_row(f, s.line.data(), nx, w[dims-1], top, s); std::memcpy(f, s.line.data(), size_t(nx)*sizeof(float));
        }
        int64_t sc = nx;
        for (int c = dims-1; --c > a; sc *= shape[c]) {      // the last axis lowers ``out``
          const int64_t len = shape[c]; float* to = c == a+1 ? o : g;
          for (int64_t i = 0; i < st; i += len*sc) for (int64_t x = 0; x < sc; x += lanes<None>) {
            const int L = lanes<None>, m = int(std::min<int64_t>(L, sc - x));
            if (m == L) spread_tile<lanes<None>>(g+i+x, to+i+x, len, sc, m, w[c], top, s); else spread_tile<0>(g+i+x, to+i+x, len, sc, m, w[c], top, s);
          }
        }
      }
      std::fill(g, g + st, INF);
    }
  });
}

template <typename Src, typename Par>
void edtsq(const Src in, float* out, const int64_t* shape, const float* w, int dims, bool black_border, Par&& par) {
  constexpr int W = lanes<None>;
  each_axis<W>(shape, dims, par,
    [&](int a, int64_t at, int64_t n) { edt_row(in.axis(a, dims, 1).at(at), out + at, n, w[a], black_border); },
    [&](int a, int64_t at, int64_t n, int64_t st, int m) {
      thread_local Scratch<None> s; const Src src = in.axis(a, dims, st).at(at);
      if (n == 1 && !black_border) return;
      if (m == lanes<None>) edt_tile<lanes<None>>(src, out + at, n, st, m, w[a], black_border, s); else edt_tile<0>(src, out + at, n, st, m, w[a], black_border, s);
    },
    [&](int a, int64_t st) {
      if constexpr (Src::walls) { if (shape[a] > 1) spread(in, out, shape, w, dims, a, st, par); }
    });
}

// Distances inside labels minus distances in the background, squared or not.
template <typename T, typename Par>
void sdf(const T* lab, float* out, const int64_t* shape, const float* w, int dims, bool black_border, bool squared, Par&& par) {
  int64_t total = 1; for (int d = 0; d < dims; d++) total *= shape[d];
  const std::unique_ptr<float[]> outside(new float[size_t(total)]); float* o = outside.get();
  const std::unique_ptr<uint8_t[]> background(new uint8_t[size_t(total)]); uint8_t* g = background.get();
  par(total, [&](int64_t b, int64_t e) { for (int64_t i = b; i < e; i++) g[i] = lab[i] == 0; });
  edtsq(Labels<T>{lab, 0}, out, shape, w, dims, black_border, par);
  edtsq(Labels<uint8_t>{g, 0}, o, shape, w, dims, black_border, par);
  par(total, [&](int64_t b, int64_t e) {
    if (squared) for (int64_t i = b; i < e; i++) out[i] -= o[i];
    else         for (int64_t i = b; i < e; i++) out[i] = std::sqrt(out[i]) - std::sqrt(o[i]);
  });
}

// Equal distances go to the lowest index. With no seeds at all, distances are
// infinite and every index is I(-1).
template <typename T, typename I, typename Par>
void nearest(const T* seeds, I* index, float* distsq, const int64_t* shape, const float* w, int dims, Par&& par) {
  constexpr int W = lanes<I>;
  each_axis<W>(shape, dims, par,
    [&](int a, int64_t at, int64_t n) { nearest_row(seeds + at, distsq + at, index + at, at, n, w[a]); },
    [&](int a, int64_t at, int64_t n, int64_t st, int m) {
      thread_local Scratch<I> s; if (n == 1) return;
      if (m == lanes<I>) nearest_tile<lanes<I>>(distsq + at, index + at, n, st, m, w[a], s); else nearest_tile<0>(distsq + at, index + at, n, st, m, w[a], s);
    }, [](int, int64_t) {});
}

// Each zero pixel takes the value of its nearest seed. With black_border it stays
// zero if the image edge is at least as near.
template <typename T, typename I, typename Par>
void expand(const T* seeds, const I* index, const float* distsq, T* out, const int64_t* shape, const float* w, int dims, bool black_border, Par&& par) {
  int64_t total = 1; for (int d = 0; d < dims; d++) total *= shape[d];
  if (!total) return;
  const int64_t n = shape[dims-1];
  par(total/n, [&](int64_t b, int64_t e) {
    for (int64_t r = b; r < e; r++) {
      const int64_t at = r*n; float edge = INF;
      if (black_border) { int64_t rest = r; for (int a = dims-1; a-- > 0;) { const int64_t y = rest%shape[a]; rest /= shape[a]; const float d = w[a]*float(std::min(y+1, shape[a]-y)); edge = mn(edge, d*d); } }
      for (int64_t x = 0; x < n; x++) {
        const I i = index[at+x]; T v = i == I(-1) ? T(0) : seeds[i];
        if (black_border && distsq[at+x] > 0) { const float d = float(std::min(x+1, n-x)); if (mn(edge, w[dims-1]*w[dims-1]*d*d) <= distsq[at+x]) v = T(0); }
        out[at+x] = v;
      }
    }
  });
}

// The graph of a label image: pixels are joined where neighboring labels are equal.
template <typename T, typename G, typename Par>
void build_graph(const T* lab, G* graph, const int64_t* shape, int dims, Par&& par) {
  int64_t total = 1; for (int d = 0; d < dims; d++) total *= shape[d];
  if (!total) return;
  const int64_t n = shape[dims-1];
  par(total/n, [&](int64_t b, int64_t e) {
    for (int64_t r = b; r < e; r++) {
      const T* l = lab + r*n; G* g = graph + r*n;
      for (int64_t x = 0; x < n; x++) g[x] = G(l[x] != 0);
      for (int64_t x = 0; x + 1 < n; x++) g[x] = G(g[x] | (G(l[x] == l[x+1]) & g[x]) << 1);
      int64_t rest = r, st = n;
      for (int a = dims-1; a-- > 0; st *= shape[a]) {
        const int64_t y = rest%shape[a]; rest /= shape[a]; const int shift = 2*(dims-1-a)+1;
        if (y + 1 < shape[a]) for (int64_t x = 0; x < n; x++) g[x] = G(g[x] | G(G(G(l[x] == l[x+st]) & g[x]) & G(1)) << shift);
      }
    }
  });
}
}
