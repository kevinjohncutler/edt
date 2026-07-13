/*
 * expand_labels: expand nonzero labels to zeros by nearest-neighbor in the
 * Euclidean metric (ND, up to 32 dimensions), optionally returning the
 * feature (nearest-seed linear index) array.
 *
 * Pipeline (expand_labels_fused / expand_labels_features_fused):
 *   Felzenszwalb-Huttenlocher style axis sweeps specialized for the
 *   expand problem: every seed has distance 0, so pass 0 intersections
 *   are midpoints (seed-skipping + midpoint optimization), and later
 *   passes run a parabolic envelope that carries labels (and optionally
 *   feature indices) alongside distances.
 *
 *   Non-contiguous axes are processed via a blocked transpose
 *   (transpose -> contiguous process -> transpose back) instead of
 *   per-scanline gather/scatter, using per-thread cached workspace
 *   buffers (ExpandBufCache) to avoid repeated allocation.
 *
 * This header is self-contained: it does not touch the classic EDT
 * implementation in edt.hpp, and parallelism runs on the same
 * ThreadPool (threadpool.h) the rest of the library already uses.
 */

#ifndef EDT_EXPAND_HPP
#define EDT_EXPAND_HPP

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>
#include "threadpool.h"

// MSVC uses __restrict (no trailing underscores); GCC/Clang use __restrict__
#ifndef RESTRICT
  #ifdef _MSC_VER
    #define RESTRICT __restrict
  #else
    #define RESTRICT __restrict__
  #endif
#endif

namespace nd {

// Maximum dimensionality supported. Matches the fixed stack arrays
// (strides[32], paxes[32]) in the orchestrators below. Inputs above this
// throw std::invalid_argument.
static constexpr size_t EDT_MAX_DIMS = 32;

// Tuning parameter: more chunks = better load balancing across uneven scanlines
static constexpr size_t ND_CHUNKS_PER_THREAD = 4;

// Per-pass thread cap: further limits threads based on work in a single axis pass.
//
// The 60000 / 120000 / 400000 voxel break-points come from per-pass wall-time
// sweeps on three hosts: AMD Threadripper PRO 3995WX (128c Zen 3), Intel Core
// i9-9900K (8c/16t Coffee Lake), and Apple M1 Ultra. Below each threshold,
// cache thrash and dispatch overhead exceed the parallelizable work, so adding
// threads stops helping. Conservative on smaller core counts.
inline size_t compute_threads(size_t desired, size_t total_lines, size_t axis_len) {
    if (desired <= 1 || total_lines <= 1) return 1;

    size_t threads = std::min<size_t>(desired, total_lines);

    // Further cap based on work per pass (total_work = voxels along this axis sweep)
    const size_t total_work = axis_len * total_lines;
    if (total_work <= 60000) {
        threads = std::min<size_t>(threads, 4);   // small pass: diminishing returns above 4T
    } else if (total_work <= 120000) {
        threads = std::min<size_t>(threads, 8);   // medium pass: cap at 8T
    } else if (total_work <= 400000) {
        threads = std::min<size_t>(threads, 12);  // large pass: cap at 12T
    }

    return std::max<size_t>(1, threads);
}

// Per-thread buffer cache for expand_labels -- avoids repeated allocation /
// page-fault overhead on repeated calls. Each slot independently tracks its
// allocation size and reuses if sufficient. Stored thread_local so two Python
// threads calling expand_labels concurrently each see their own cache; the
// cache is naturally freed when the thread exits (process exit for the main
// thread). For expert users who want to release the buffers earlier,
// expand_cache().clear() is exposed from Python as edt.clear_expand_cache().
struct ExpandBufCache {
    static constexpr int N_SLOTS = 8;
    void* bufs[N_SLOTS] = {};
    size_t sizes[N_SLOTS] = {};

    void* get(int slot, size_t bytes) {
        if (bytes <= sizes[slot]) return bufs[slot];
        std::free(bufs[slot]);
        bufs[slot] = std::malloc(bytes);
        sizes[slot] = bytes;
        return bufs[slot];
    }
    void clear() {
        for (int i = 0; i < N_SLOTS; i++) {
            std::free(bufs[i]);
            bufs[i] = nullptr;
            sizes[i] = 0;
        }
    }
    ~ExpandBufCache() {
        clear();
    }
};

inline ExpandBufCache& expand_cache() {
    thread_local ExpandBufCache cache;
    return cache;
}

// Public hook so Python can free the calling thread's cache on demand.
inline void clear_expand_cache() {
    expand_cache().clear();
}

template <typename T>
inline float sq(T x) { return float(x) * float(x); }

// Distribute [0, total) into up to max_chunks chunks across threads.
// Calls work(begin, end) directly when threads==1; otherwise enqueues one
// task per chunk on a ThreadPool. Blocks until all chunks complete. The pool
// is local to the call, so concurrent expand_labels calls from multiple
// Python threads never share threading state.
template <typename F>
inline void dispatch_parallel(size_t threads, size_t total, size_t max_chunks, F work) {
    if (threads <= 1 || total == 0) {
        work(size_t(0), total);
        return;
    }
    // Recompute n_chunks from the rounded-up chunk size so no chunk starts
    // past `total` (an empty tail chunk would make end - begin underflow in
    // size_t for memcpy-style work functions).
    const size_t chunk_sz = (total + std::min(max_chunks, total) - 1)
                            / std::min(max_chunks, total);
    const size_t n_chunks = (total + chunk_sz - 1) / chunk_sz;

    ThreadPool pool(threads);
    for (size_t idx = 0; idx < n_chunks; ++idx) {
        const size_t begin = idx * chunk_sz;
        const size_t end = std::min(total, begin + chunk_sz);
        pool.enqueue([&work, begin, end]() { work(begin, end); });
    }
    pool.join();
}

//=============================================================================
// Expand labels: blocked-transpose pipeline with seed-skipping
//=============================================================================

// Sort all axes by stride ascending (innermost first)
inline void _expand_sort_axes(
    size_t* paxes,
    const size_t* shape,
    const size_t* strides,
    const size_t dims
) {
    for (size_t d = 0; d < dims; ++d) paxes[d] = d;
    for (size_t i = 1; i < dims; ++i) {
        size_t key = paxes[i];
        int j = (int)i - 1;
        while (j >= 0 && (strides[paxes[j]] > strides[key] ||
               (strides[paxes[j]] == strides[key] && shape[paxes[j]] < shape[key]))) {
            paxes[j + 1] = paxes[j];
            --j;
        }
        paxes[j + 1] = key;
    }
}

template <typename T>
inline bool _expand_1d_setup(
    const T* data, const size_t n,
    std::vector<size_t>& seeds, std::vector<double>& mids
) {
    for (size_t i = 0; i < n; ++i)
        if (data[i] != 0) seeds.push_back(i);
    if (seeds.empty()) return false;
    mids.resize(seeds.size() - 1);
    for (size_t i = 0; i < mids.size(); ++i)
        mids[i] = (seeds[i] + seeds[i + 1]) * 0.5;
    return true;
}

//-----------------------------------------------------------------------------
// Pass 0: seed-skipping + midpoint optimization (L2)
// All seeds have dist=0, so all intersections are midpoints (a+b)/2.
//-----------------------------------------------------------------------------

inline void _expand_pass0(
    uint32_t* RESTRICT lbl,
    float* RESTRICT dist,
    const size_t n,
    const size_t num_lines,
    const float anis,
    const bool black_border,
    const int parallel
) {
    if (n == 0 || num_lines == 0) return;
    const size_t threads = compute_threads(parallel, num_lines, n);
    const float wsq = anis * anis;
    const float HUGE_DIST = std::numeric_limits<float>::max() / 4.0f;

    auto process_chunk = [&](size_t begin, size_t end) {
        std::vector<int> v(n);
        std::vector<uint32_t> lbl_save(n);

        for (size_t line = begin; line < end; ++line) {
            uint32_t* ll = lbl + line * n;
            float*    dd = dist + line * n;

            int n_seeds = 0;
            bool any_nonseed = false;
            for (size_t j = 0; j < n; ++j) {
                if (ll[j] != 0) {
                    dd[j] = 0.0f;
                    v[n_seeds++] = (int)j;
                } else {
                    dd[j] = HUGE_DIST;
                    any_nonseed = true;
                }
            }
            if (!any_nonseed) continue;
            if (n_seeds == 0) {
                // No seeds: with black_border, fill dist with border distances
                // so subsequent passes see realistic distances. Labels stay 0.
                if (black_border) {
                    for (size_t i = 0; i < n; ++i)
                        dd[i] = wsq * std::fminf(sq((int)i + 1), sq((int)n - (int)i));
                }
                continue;
            }

            std::memcpy(lbl_save.data(), ll, n * sizeof(uint32_t));

            int k = 0;
            if (black_border) {
                for (size_t i = 0; i < n; ++i) {
                    while (k + 1 < n_seeds &&
                           (double)i > (double)(v[k] + v[k + 1]) * 0.5) ++k;
                    const float envelope = wsq * sq((int)i - v[k]);
                    const float border = wsq * std::fminf(sq((int)i + 1), sq((int)n - (int)i));
                    // Border wins (ties included) => background, matching the 1D path.
                    if (border <= envelope) {
                        dd[i] = border;
                        ll[i] = 0;
                    } else {
                        dd[i] = envelope;
                        ll[i] = lbl_save[v[k]];
                    }
                }
            } else {
                for (size_t i = 0; i < n; ++i) {
                    while (k + 1 < n_seeds &&
                           (double)i > (double)(v[k] + v[k + 1]) * 0.5) ++k;
                    dd[i] = wsq * sq((int)i - v[k]);
                    ll[i] = lbl_save[v[k]];
                }
            }
        }
    };
    dispatch_parallel(threads, num_lines, threads * ND_CHUNKS_PER_THREAD, process_chunk);
}

template <typename INDEX>
inline void _expand_pass0_feat(
    uint32_t* RESTRICT lbl,
    float* RESTRICT dist,
    INDEX* RESTRICT feat,
    const size_t n,
    const size_t num_lines,
    const float anis,
    const bool black_border,
    const int parallel
) {
    if (n == 0 || num_lines == 0) return;
    const size_t threads = compute_threads(parallel, num_lines, n);
    const float wsq = anis * anis;
    const float HUGE_DIST = std::numeric_limits<float>::max() / 4.0f;

    auto process_chunk = [&](size_t begin, size_t end) {
        std::vector<int> v(n);
        std::vector<uint32_t> lbl_save(n);
        std::vector<INDEX> feat_save(n);

        for (size_t line = begin; line < end; ++line) {
            uint32_t* ll = lbl + line * n;
            float*    dd = dist + line * n;
            INDEX*    ff = feat + line * n;

            int n_seeds = 0;
            bool any_nonseed = false;
            for (size_t j = 0; j < n; ++j) {
                if (ll[j] != 0) {
                    dd[j] = 0.0f;
                    v[n_seeds++] = (int)j;
                } else {
                    dd[j] = HUGE_DIST;
                    any_nonseed = true;
                }
            }
            if (!any_nonseed) continue;
            if (n_seeds == 0) {
                if (black_border) {
                    for (size_t i = 0; i < n; ++i)
                        dd[i] = wsq * std::fminf(sq((int)i + 1), sq((int)n - (int)i));
                }
                continue;
            }

            std::memcpy(lbl_save.data(), ll, n * sizeof(uint32_t));
            std::memcpy(feat_save.data(), ff, n * sizeof(INDEX));

            int k = 0;
            if (black_border) {
                for (size_t i = 0; i < n; ++i) {
                    while (k + 1 < n_seeds &&
                           (double)i > (double)(v[k] + v[k + 1]) * 0.5) ++k;
                    const float envelope = wsq * sq((int)i - v[k]);
                    const float border = wsq * std::fminf(sq((int)i + 1), sq((int)n - (int)i));
                    // Border wins (ties included) => background, matching the 1D
                    // path. The feature keeps pointing at the nearest seed.
                    if (border <= envelope) {
                        dd[i] = border;
                        ll[i] = 0;
                    } else {
                        dd[i] = envelope;
                        ll[i] = lbl_save[v[k]];
                    }
                    ff[i] = feat_save[v[k]];
                }
            } else {
                for (size_t i = 0; i < n; ++i) {
                    while (k + 1 < n_seeds &&
                           (double)i > (double)(v[k] + v[k + 1]) * 0.5) ++k;
                    dd[i] = wsq * sq((int)i - v[k]);
                    ll[i] = lbl_save[v[k]];
                    ff[i] = feat_save[v[k]];
                }
            }
        }
    };
    dispatch_parallel(threads, num_lines, threads * ND_CHUNKS_PER_THREAD, process_chunk);
}

//-----------------------------------------------------------------------------
// Passes 1+: standard L2 envelope on contiguous (num_lines, n) data.
//-----------------------------------------------------------------------------

inline void _expand_parabolic(
    uint32_t* RESTRICT lbl,
    float* RESTRICT dist,
    const size_t n,
    const size_t num_lines,
    const float anis,
    const bool black_border,
    const int parallel
) {
    if (n == 0 || num_lines == 0) return;
    const size_t threads = compute_threads(parallel, num_lines, n);
    const float wsq = anis * anis;
    const int nn = (int)n;

    auto process_chunk = [&](size_t begin, size_t end) {
        std::vector<int>      v(n);
        std::vector<float>    ff(n), ranges(n + 1);
        std::vector<uint32_t> lbl_save(n);

        for (size_t line = begin; line < end; ++line) {
            uint32_t* ll = lbl + line * n;
            float*    dd = dist + line * n;

            bool any_nonzero = false;
            for (size_t j = 0; j < n; ++j) {
                if (dd[j] != 0.0f) { any_nonzero = true; break; }
            }
            if (!any_nonzero) continue;

            std::memcpy(ff.data(), dd, n * sizeof(float));
            std::memcpy(lbl_save.data(), ll, n * sizeof(uint32_t));

            // Build lower envelope (L2 closed-form intersect, float precision)
            int k = 0;
            v[0] = 0;
            ranges[0] = -std::numeric_limits<float>::infinity();
            ranges[1] = std::numeric_limits<float>::infinity();

            // Float-precision intersect using difference-of-squares factorization
            // to minimize catastrophic cancellation.
            auto intersect = [&](int a, int b) -> float {
                const float denom = 2.0f * wsq * float(b - a);
                return (ff[b] - ff[a] + wsq * float((b + a) * (b - a))) / denom;
            };

            float s;
            for (int i = 1; i < nn; i++) {
                s = intersect(v[k], i);
                while (k > 0 && s <= ranges[k]) {
                    k--;
                    s = intersect(v[k], i);
                }
                k++;
                v[k] = i;
                ranges[k] = s;
                ranges[k + 1] = std::numeric_limits<float>::infinity();
            }

            // Output pass
            k = 0;
            if (black_border) {
                for (int i = 0; i < nn; i++) {
                    while (ranges[k + 1] < i) k++;
                    const float envelope = wsq * sq(i - v[k]) + ff[v[k]];
                    const float border = wsq * std::fminf(sq(i + 1), sq(nn - i));
                    // Border wins (ties included) => background, matching the 1D path.
                    if (border <= envelope) {
                        dd[i] = border;
                        ll[i] = 0;
                    } else {
                        dd[i] = envelope;
                        ll[i] = lbl_save[v[k]];
                    }
                }
            } else {
                for (int i = 0; i < nn; i++) {
                    while (ranges[k + 1] < i) k++;
                    dd[i] = wsq * sq(i - v[k]) + ff[v[k]];
                    ll[i] = lbl_save[v[k]];
                }
            }
        }
    };
    dispatch_parallel(threads, num_lines, threads * ND_CHUNKS_PER_THREAD, process_chunk);
}

template <typename INDEX>
inline void _expand_parabolic_feat(
    uint32_t* RESTRICT lbl,
    float* RESTRICT dist,
    INDEX* RESTRICT feat,
    const size_t n,
    const size_t num_lines,
    const float anis,
    const bool black_border,
    const int parallel
) {
    if (n == 0 || num_lines == 0) return;
    const size_t threads = compute_threads(parallel, num_lines, n);
    const float wsq = anis * anis;
    const int nn = (int)n;

    auto process_chunk = [&](size_t begin, size_t end) {
        std::vector<int>      v(n);
        std::vector<float>    ff(n), ranges(n + 1);
        std::vector<uint32_t> lbl_save(n);
        std::vector<INDEX>    feat_save(n);

        for (size_t line = begin; line < end; ++line) {
            uint32_t* ll = lbl + line * n;
            float*    dd = dist + line * n;
            INDEX*    ft = feat + line * n;

            bool any_nonzero = false;
            for (size_t j = 0; j < n; ++j) {
                if (dd[j] != 0.0f) { any_nonzero = true; break; }
            }
            if (!any_nonzero) continue;

            std::memcpy(ff.data(), dd, n * sizeof(float));
            std::memcpy(lbl_save.data(), ll, n * sizeof(uint32_t));
            std::memcpy(feat_save.data(), ft, n * sizeof(INDEX));

            int k = 0;
            v[0] = 0;
            ranges[0] = -std::numeric_limits<float>::infinity();
            ranges[1] = std::numeric_limits<float>::infinity();

            auto intersect = [&](int a, int b) -> float {
                const float denom = 2.0f * wsq * float(b - a);
                return (ff[b] - ff[a] + wsq * float((b + a) * (b - a))) / denom;
            };

            float s;
            for (int i = 1; i < nn; i++) {
                s = intersect(v[k], i);
                while (k > 0 && s <= ranges[k]) {
                    k--;
                    s = intersect(v[k], i);
                }
                k++;
                v[k] = i;
                ranges[k] = s;
                ranges[k + 1] = std::numeric_limits<float>::infinity();
            }

            k = 0;
            if (black_border) {
                for (int i = 0; i < nn; i++) {
                    while (ranges[k + 1] < i) k++;
                    const float envelope = wsq * sq(i - v[k]) + ff[v[k]];
                    const float border = wsq * std::fminf(sq(i + 1), sq(nn - i));
                    // Border wins (ties included) => background, matching the 1D
                    // path. The feature keeps pointing at the nearest seed.
                    if (border <= envelope) {
                        dd[i] = border;
                        ll[i] = 0;
                    } else {
                        dd[i] = envelope;
                        ll[i] = lbl_save[v[k]];
                    }
                    ft[i] = feat_save[v[k]];
                }
            } else {
                for (int i = 0; i < nn; i++) {
                    while (ranges[k + 1] < i) k++;
                    dd[i] = wsq * sq(i - v[k]) + ff[v[k]];
                    ll[i] = lbl_save[v[k]];
                    ft[i] = feat_save[v[k]];
                }
            }
        }
    };
    dispatch_parallel(threads, num_lines, threads * ND_CHUNKS_PER_THREAD, process_chunk);
}

//-----------------------------------------------------------------------------
// Blocked transpose with streaming stores for non-contiguous axis processing.
// Uses non-temporal stores for the strided writes to avoid read-for-ownership
// cache line fetches, which cause 16x bandwidth amplification on x86.
// 3 barriers per axis (transpose → process → transpose back).
//-----------------------------------------------------------------------------

constexpr size_t TRANSPOSE_BLOCK = 64;

// Transpose A planes of (rows x cols) → (cols x rows), one array.
// Read-sequential (inner loop over c) with strided writes using a small
// register-resident tile to amortize write-combining. Block size 64.
template <typename T>
inline void _transpose_planes_nt(
    const T* RESTRICT src, T* RESTRICT dst,
    const size_t A, const size_t rows, const size_t cols,
    const size_t threads
) {
    const size_t ncb = (cols + TRANSPOSE_BLOCK - 1) / TRANSPOSE_BLOCK;
    const size_t nrb = (rows + TRANSPOSE_BLOCK - 1) / TRANSPOSE_BLOCK;
    const size_t bpp = nrb * ncb;
    const size_t total = A * bpp;

    dispatch_parallel(threads, total, threads * ND_CHUNKS_PER_THREAD,
        [&](size_t begin, size_t end) {
            for (size_t idx = begin; idx < end; ++idx) {
                const size_t a   = idx / bpp;
                const size_t blk = idx % bpp;
                const size_t rb  = blk / ncb;
                const size_t cb  = blk % ncb;
                const size_t r0 = rb * TRANSPOSE_BLOCK, r1 = std::min(r0 + TRANSPOSE_BLOCK, rows);
                const size_t c0 = cb * TRANSPOSE_BLOCK, c1 = std::min(c0 + TRANSPOSE_BLOCK, cols);
                const T* sp = src + a * rows * cols;
                T* dp = dst + a * cols * rows;
                for (size_t r = r0; r < r1; ++r)
                    for (size_t c = c0; c < c1; ++c)
                        dp[c * rows + r] = sp[r * cols + c];
            }
        }
    );
}

// Fused transpose of two arrays
template <typename T1, typename T2>
inline void _transpose_planes_2_nt(
    const T1* RESTRICT s1, T1* RESTRICT d1,
    const T2* RESTRICT s2, T2* RESTRICT d2,
    const size_t A, const size_t rows, const size_t cols,
    const size_t threads
) {
    const size_t ncb = (cols + TRANSPOSE_BLOCK - 1) / TRANSPOSE_BLOCK;
    const size_t nrb = (rows + TRANSPOSE_BLOCK - 1) / TRANSPOSE_BLOCK;
    const size_t bpp = nrb * ncb;
    const size_t total = A * bpp;

    dispatch_parallel(threads, total, threads * ND_CHUNKS_PER_THREAD,
        [&](size_t begin, size_t end) {
            for (size_t idx = begin; idx < end; ++idx) {
                const size_t a   = idx / bpp;
                const size_t blk = idx % bpp;
                const size_t rb  = blk / ncb;
                const size_t cb  = blk % ncb;
                const size_t r0 = rb * TRANSPOSE_BLOCK, r1 = std::min(r0 + TRANSPOSE_BLOCK, rows);
                const size_t c0 = cb * TRANSPOSE_BLOCK, c1 = std::min(c0 + TRANSPOSE_BLOCK, cols);
                const size_t plane = a * rows * cols;
                const size_t tplane = a * cols * rows;
                for (size_t r = r0; r < r1; ++r)
                    for (size_t c = c0; c < c1; ++c) {
                        d1[tplane + c * rows + r] = s1[plane + r * cols + c];
                        d2[tplane + c * rows + r] = s2[plane + r * cols + c];
                    }
            }
        }
    );
}

// Fused transpose of three arrays
template <typename T1, typename T2, typename T3>
inline void _transpose_planes_3_nt(
    const T1* RESTRICT s1, T1* RESTRICT d1,
    const T2* RESTRICT s2, T2* RESTRICT d2,
    const T3* RESTRICT s3, T3* RESTRICT d3,
    const size_t A, const size_t rows, const size_t cols,
    const size_t threads
) {
    const size_t ncb = (cols + TRANSPOSE_BLOCK - 1) / TRANSPOSE_BLOCK;
    const size_t nrb = (rows + TRANSPOSE_BLOCK - 1) / TRANSPOSE_BLOCK;
    const size_t bpp = nrb * ncb;
    const size_t total = A * bpp;

    dispatch_parallel(threads, total, threads * ND_CHUNKS_PER_THREAD,
        [&](size_t begin, size_t end) {
            for (size_t idx = begin; idx < end; ++idx) {
                const size_t a   = idx / bpp;
                const size_t blk = idx % bpp;
                const size_t rb  = blk / ncb;
                const size_t cb  = blk % ncb;
                const size_t r0 = rb * TRANSPOSE_BLOCK, r1 = std::min(r0 + TRANSPOSE_BLOCK, rows);
                const size_t c0 = cb * TRANSPOSE_BLOCK, c1 = std::min(c0 + TRANSPOSE_BLOCK, cols);
                const size_t plane = a * rows * cols;
                const size_t tplane = a * cols * rows;
                for (size_t r = r0; r < r1; ++r)
                    for (size_t c = c0; c < c1; ++c) {
                        const size_t si = plane + r * cols + c;
                        const size_t di = tplane + c * rows + r;
                        d1[di] = s1[si];
                        d2[di] = s2[si];
                        d3[di] = s3[si];
                    }
            }
        }
    );
}

//-----------------------------------------------------------------------------
// Strided variants: streaming transpose → contiguous process → streaming transpose back.
//-----------------------------------------------------------------------------

inline void _expand_pass0_strided(
    uint32_t* RESTRICT lbl,
    float* RESTRICT dist,
    uint32_t* RESTRICT ws_lbl,
    float* RESTRICT ws_dist,
    const size_t B, const size_t C, const size_t A,
    const float anis, const bool black_border, const int parallel
) {
    const size_t num_lines = A * C;
    if (B == 0 || num_lines == 0) return;
    const size_t threads = compute_threads(parallel, num_lines, B);

    _transpose_planes_nt(lbl, ws_lbl, A, B, C, threads);
    _expand_pass0(ws_lbl, ws_dist, B, num_lines, anis, black_border, parallel);
    _transpose_planes_2_nt(ws_lbl, lbl, ws_dist, dist, A, C, B, threads);
}

inline void _expand_parabolic_strided(
    uint32_t* RESTRICT lbl,
    float* RESTRICT dist,
    uint32_t* RESTRICT ws_lbl,
    float* RESTRICT ws_dist,
    const size_t B, const size_t C, const size_t A,
    const float anis, const bool black_border, const int parallel
) {
    const size_t num_lines = A * C;
    if (B == 0 || num_lines == 0) return;
    const size_t threads = compute_threads(parallel, num_lines, B);

    _transpose_planes_2_nt(lbl, ws_lbl, dist, ws_dist, A, B, C, threads);
    _expand_parabolic(ws_lbl, ws_dist, B, num_lines, anis, black_border, parallel);
    _transpose_planes_2_nt(ws_lbl, lbl, ws_dist, dist, A, C, B, threads);
}

template <typename INDEX>
inline void _expand_pass0_feat_strided(
    uint32_t* RESTRICT lbl,
    float* RESTRICT dist,
    INDEX* RESTRICT feat,
    uint32_t* RESTRICT ws_lbl,
    float* RESTRICT ws_dist,
    INDEX* RESTRICT ws_feat,
    const size_t B, const size_t C, const size_t A,
    const float anis, const bool black_border, const int parallel
) {
    const size_t num_lines = A * C;
    if (B == 0 || num_lines == 0) return;
    const size_t threads = compute_threads(parallel, num_lines, B);

    _transpose_planes_2_nt(lbl, ws_lbl, feat, ws_feat, A, B, C, threads);
    _expand_pass0_feat(ws_lbl, ws_dist, ws_feat, B, num_lines, anis, black_border, parallel);
    _transpose_planes_3_nt(ws_lbl, lbl, ws_dist, dist, ws_feat, feat, A, C, B, threads);
}

template <typename INDEX>
inline void _expand_parabolic_feat_strided(
    uint32_t* RESTRICT lbl,
    float* RESTRICT dist,
    INDEX* RESTRICT feat,
    uint32_t* RESTRICT ws_lbl,
    float* RESTRICT ws_dist,
    INDEX* RESTRICT ws_feat,
    const size_t B, const size_t C, const size_t A,
    const float anis, const bool black_border, const int parallel
) {
    const size_t num_lines = A * C;
    if (B == 0 || num_lines == 0) return;
    const size_t threads = compute_threads(parallel, num_lines, B);

    _transpose_planes_3_nt(lbl, ws_lbl, dist, ws_dist, feat, ws_feat, A, B, C, threads);
    _expand_parabolic_feat(ws_lbl, ws_dist, ws_feat, B, num_lines, anis, black_border, parallel);
    _transpose_planes_3_nt(ws_lbl, lbl, ws_dist, dist, ws_feat, feat, A, C, B, threads);
}

//=============================================================================
// Expand labels orchestrators (blocked-transpose pipeline with cached buffers)
//=============================================================================

// labels-only mode
template <typename T>
inline void expand_labels_fused(
    const T* data,
    uint32_t* labels_out,
    const size_t* shape,
    const float* anisotropy,
    const size_t dims,
    const bool black_border,
    const int parallel
) {
    if (dims == 0) return;

    // 1D path
    if (dims == 1) {
        const size_t n = shape[0];
        if (n == 0) return;
        std::vector<size_t> seeds;
        std::vector<double> mids;
        if (!_expand_1d_setup(data, n, seeds, mids)) {
            std::fill(labels_out, labels_out + n, uint32_t(0));
            return;
        }
        size_t k = 0;
        for (size_t i = 0; i < n; ++i) {
            while (k < mids.size() && (double)i >= mids[k]) ++k;
            const size_t seed_idx = seeds[std::min(k, seeds.size() - 1)];
            if (black_border) {
                const size_t border_dist = std::min(i + 1, n - i);
                const size_t seed_dist   = (i >= seed_idx) ? (i - seed_idx) : (seed_idx - i);
                if (border_dist <= seed_dist) { labels_out[i] = 0; continue; }
            }
            labels_out[i] = (uint32_t)data[seed_idx];
        }
        return;
    }

    if (dims > EDT_MAX_DIMS) {
        throw std::invalid_argument("expand_labels supports at most 32 dimensions");
    }
    // ND path: blocked-transpose pipeline with cached buffers
    size_t total = 1;
    size_t strides[EDT_MAX_DIMS], paxes[EDT_MAX_DIMS];
    for (size_t d = dims; d-- > 0;) { strides[d] = total; total *= shape[d]; }
    if (total == 0) return;

    _expand_sort_axes(paxes, shape, strides, dims);

    // Slots: 0=lbl, 1=dist, 2=ws_lbl, 3=ws_dist
    auto& cache = expand_cache();
    uint32_t* lbl     = (uint32_t*)cache.get(0, total * sizeof(uint32_t));
    float*    dist    = (float*)cache.get(1, total * sizeof(float));
    uint32_t* ws_lbl  = (uint32_t*)cache.get(2, total * sizeof(uint32_t));
    float*    ws_dist = (float*)cache.get(3, total * sizeof(float));

    const size_t par_threads = compute_threads(parallel, total, 1);
    dispatch_parallel(par_threads, total, par_threads * ND_CHUNKS_PER_THREAD,
        [&](size_t begin, size_t end) {
            for (size_t i = begin; i < end; ++i)
                lbl[i] = (uint32_t)data[i];
        });

    for (size_t pass = 0; pass < dims; ++pass) {
        const size_t axis     = paxes[pass];
        const size_t axis_len = shape[axis];
        const float  anis     = anisotropy[axis];

        if (strides[axis] == 1) {
            const size_t num_lines = total / axis_len;
            if (pass == 0)
                _expand_pass0(lbl, dist, axis_len, num_lines, anis, black_border, parallel);
            else
                _expand_parabolic(lbl, dist, axis_len, num_lines, anis, black_border, parallel);
        } else {
            const size_t C = strides[axis];
            const size_t B = axis_len;
            const size_t A = total / (B * C);
            if (pass == 0)
                _expand_pass0_strided(lbl, dist, ws_lbl, ws_dist, B, C, A, anis, black_border, parallel);
            else
                _expand_parabolic_strided(lbl, dist, ws_lbl, ws_dist, B, C, A, anis, black_border, parallel);
        }
    }

    dispatch_parallel(par_threads, total, par_threads * ND_CHUNKS_PER_THREAD,
        [&](size_t begin, size_t end) {
            std::memcpy(labels_out + begin, lbl + begin, (end - begin) * sizeof(uint32_t));
        });
}

// labels + feature indices mode
template <typename T, typename INDEX>
inline void expand_labels_features_fused(
    const T* data,
    uint32_t* labels_out,
    INDEX* features_out,
    const size_t* shape,
    const float* anisotropy,
    const size_t dims,
    const bool black_border,
    const int parallel
) {
    if (dims == 0) return;

    // 1D path
    if (dims == 1) {
        const size_t n = shape[0];
        if (n == 0) return;
        std::vector<size_t> seeds;
        std::vector<double> mids;
        if (!_expand_1d_setup(data, n, seeds, mids)) {
            std::fill(labels_out, labels_out + n, uint32_t(0));
            std::fill(features_out, features_out + n, INDEX(0));
            return;
        }
        size_t k = 0;
        for (size_t i = 0; i < n; ++i) {
            while (k < mids.size() && (double)i >= mids[k]) ++k;
            const size_t seed_idx = seeds[std::min(k, seeds.size() - 1)];
            if (black_border) {
                const size_t border_dist = std::min(i + 1, n - i);
                const size_t seed_dist   = (i >= seed_idx) ? (i - seed_idx) : (seed_idx - i);
                if (border_dist <= seed_dist) {
                    labels_out[i]   = 0;
                    features_out[i] = INDEX(seed_idx);
                    continue;
                }
            }
            labels_out[i]   = (uint32_t)data[seed_idx];
            features_out[i] = INDEX(seed_idx);
        }
        return;
    }

    if (dims > EDT_MAX_DIMS) {
        throw std::invalid_argument("feature_transform supports at most 32 dimensions");
    }
    // ND path: blocked-transpose pipeline with feature tracking
    size_t total = 1;
    size_t strides[EDT_MAX_DIMS], paxes[EDT_MAX_DIMS];
    for (size_t d = dims; d-- > 0;) { strides[d] = total; total *= shape[d]; }
    if (total == 0) return;

    _expand_sort_axes(paxes, shape, strides, dims);

    // Slots: 0=lbl, 1=dist, 2=ws_lbl, 3=ws_dist
    auto& cache = expand_cache();
    uint32_t* lbl     = (uint32_t*)cache.get(0, total * sizeof(uint32_t));
    float*    dist    = (float*)cache.get(1, total * sizeof(float));
    uint32_t* ws_lbl  = (uint32_t*)cache.get(2, total * sizeof(uint32_t));
    float*    ws_dist = (float*)cache.get(3, total * sizeof(float));

    // Feat/ws_feat use separate malloc (template type can't easily cache)
    INDEX* feat    = (INDEX*)std::malloc(total * sizeof(INDEX));
    INDEX* ws_feat = (INDEX*)std::malloc(total * sizeof(INDEX));

    const size_t par_threads = compute_threads(parallel, total, 1);
    dispatch_parallel(par_threads, total, par_threads * ND_CHUNKS_PER_THREAD,
        [&](size_t begin, size_t end) {
            for (size_t i = begin; i < end; ++i) {
                lbl[i]  = (uint32_t)data[i];
                feat[i] = (INDEX)i;
            }
        });

    for (size_t pass = 0; pass < dims; ++pass) {
        const size_t axis     = paxes[pass];
        const size_t axis_len = shape[axis];
        const float  anis     = anisotropy[axis];

        if (strides[axis] == 1) {
            const size_t num_lines = total / axis_len;
            if (pass == 0)
                _expand_pass0_feat(lbl, dist, feat, axis_len, num_lines, anis, black_border, parallel);
            else
                _expand_parabolic_feat(lbl, dist, feat, axis_len, num_lines, anis, black_border, parallel);
        } else {
            const size_t C = strides[axis];
            const size_t B = axis_len;
            const size_t A = total / (B * C);
            if (pass == 0)
                _expand_pass0_feat_strided(lbl, dist, feat, ws_lbl, ws_dist, ws_feat, B, C, A, anis, black_border, parallel);
            else
                _expand_parabolic_feat_strided(lbl, dist, feat, ws_lbl, ws_dist, ws_feat, B, C, A, anis, black_border, parallel);
        }
    }

    dispatch_parallel(par_threads, total, par_threads * ND_CHUNKS_PER_THREAD,
        [&](size_t begin, size_t end) {
            std::memcpy(labels_out + begin, lbl + begin, (end - begin) * sizeof(uint32_t));
            std::memcpy(features_out + begin, feat + begin, (end - begin) * sizeof(INDEX));
        });
    std::free(feat);
    std::free(ws_feat);
}


} // namespace nd

#endif // EDT_EXPAND_HPP
