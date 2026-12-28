/*
 * Euclidean Distance Transform (ND)
 *
 * Input: a labels array or a pre-built voxel connectivity graph
 *        (bit-encoded uint8 for 1-4D, uint16 for 5-8D, uint32 for 9-16D, uint64 for 17-32D).
 *
 * edtnd.hpp computes the distances, one axis at a time, straight from the
 * labels or from the graph. This file adds the thread pool, graph building,
 * expand_labels, and feature_transform.
 *
 * See src/README.md for graph bit encoding, memory layout, and algorithm details.
 */

#ifndef EDT_HPP
#define EDT_HPP

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <unordered_map>
#include <vector>
#include "threadpool.h"
#include "edtnd.hpp"
#ifdef EDT_ENABLE_BENCH_BACKENDS
// Benchmark-only (the EDT_POOL_BACKEND switch): alternate worker backends for
// the new-vs-old A/B. The taskqueue baseline includes the actual pre-PR pool
// verbatim -- the only coupling to legacy/ -- so it is gated out of production
// builds (enable with `EDT_BENCH_BACKENDS=1 python setup.py build_ext`).
#include <future>
#include <thread>
#include "../legacy/threadpool.h"
#endif

// MSVC uses __restrict (no trailing underscores); GCC/Clang use __restrict__
#ifdef _MSC_VER
  #define RESTRICT __restrict
#else
  #define RESTRICT __restrict__
#endif

namespace nd {

// Maximum dimensionality supported by the ND path. Limited by the bit-encoded
// graph type (uint64 covers 2*(dims-1)+1 bits, so dims<=32) and by the fixed
// stack arrays in the typed implementation (strides[32], shape64[32], etc.).
// Inputs above this throw std::invalid_argument from _edtsq_fused.
static constexpr size_t EDT_MAX_DIMS = 32;

// Tuning parameter: more chunks = better load balancing with atomic work-stealing
static size_t ND_CHUNKS_PER_THREAD = 4;

inline void set_tuning(size_t chunks_per_thread) {
    if (chunks_per_thread > 0) ND_CHUNKS_PER_THREAD = chunks_per_thread;
}

// Shared fork-join pool keyed by thread count; created lazily on first use.
//
// Thread-safety: the static mutex serializes map insert/lookup. The
// returned reference remains valid after the function returns because
// (a) std::unordered_map does not invalidate references to mapped values
//     on rehash (only iterators), and
// (b) the unique_ptrs live in the static map for the whole process,
//     so the underlying ForkJoinPool object is never destroyed while
//     callers hold a reference.
// The ForkJoinPool serializes concurrent parallel() calls from multiple
// driver threads via an internal per-pool mutex (see ForkJoinPool::parallel),
// so sharing one pool across Python threads is safe.
inline edt::ForkJoinPool& shared_pool_for(size_t threads) {
    static std::mutex pool_mu;
    static std::unordered_map<size_t, std::unique_ptr<edt::ForkJoinPool>> pools;
    std::lock_guard<std::mutex> lock(pool_mu);
    auto& entry = pools[threads];
    if (!entry) {
        entry = std::make_unique<edt::ForkJoinPool>(threads);
    }
    return *entry;
}

// Per-pass thread cap: further limits threads based on work in a single EDT axis pass.
// This is a C++-level inner cap applied per axis pass; the caller-supplied `desired`
// is already capped at the Python level by _adaptive_thread_limit_nd.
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
// page-fault overhead on repeated calls (like ncolor's module-level
// np.empty() globals). Each slot independently tracks its allocation size
// and reuses if sufficient. Stored thread_local so two Python threads
// calling expand_labels concurrently each see their own cache; the cache
// is naturally freed when the thread exits (process exit for the main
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

#ifdef EDT_ENABLE_BENCH_BACKENDS
// Thread-backend selection, for A/B benchmarking the threading model. Gated out
// of production builds; enable with EDT_BENCH_BACKENDS=1 at build time.
//
// The production path is the persistent fork-join pool (ForkJoinPool). The env
// var EDT_POOL_BACKEND routes the SAME algorithm and SAME chunk decomposition
// through a different worker mechanism, so the pool's contribution can be
// measured in isolation rather than conflated with algorithm changes:
//   (unset) / "forkjoin" : persistent spinning pool, work-stealing  [default]
//   "taskqueue"          : the actual pre-PR ThreadPool (mutex+condvar queue +
//                          packaged_task), created+destroyed per dispatch --
//                          identical to the old threading model
//   "stdthread"          : spawn std::thread per dispatch, join each call
//   "serial"             : run all chunks on the calling thread (baseline)
// Read once into a static, so there is no per-call getenv on the hot path.
enum class PoolBackend { ForkJoin, TaskQueue, StdThread, Serial };

inline PoolBackend pool_backend() {
    static const PoolBackend backend = []() {
        const char* e = std::getenv("EDT_POOL_BACKEND");
        if (e) {
            if (std::strcmp(e, "taskqueue") == 0) return PoolBackend::TaskQueue;
            if (std::strcmp(e, "stdthread") == 0) return PoolBackend::StdThread;
            if (std::strcmp(e, "serial") == 0)    return PoolBackend::Serial;
        }
        return PoolBackend::ForkJoin;
    }();
    return backend;
}
#endif  // EDT_ENABLE_BENCH_BACKENDS

// Distribute [0, total) into up to max_chunks chunks across threads.
// Calls work(begin, end) directly when threads==1; otherwise dispatches the
// same atomic work-stealing loop onto the selected backend. Blocks until all
// chunks complete.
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

#ifdef EDT_ENABLE_BENCH_BACKENDS
    const PoolBackend backend = pool_backend();

    if (backend == PoolBackend::Serial) {
        for (size_t idx = 0; idx < n_chunks; ++idx) {
            const size_t begin = idx * chunk_sz;
            const size_t end = std::min(total, begin + chunk_sz);
            work(begin, end);
        }
        return;
    }

    if (backend == PoolBackend::TaskQueue) {
        // Identical to the pre-PR threading model: the legacy mutex+condvar
        // queue + packaged_task ThreadPool, created and torn down per dispatch,
        // mirroring the old code's per-pass start()/join() that destroyed and
        // recreated worker threads on every axis pass. One task per chunk;
        // join() drains the queue, runs remaining tasks, and joins the workers.
        ThreadPool pool(threads);
        for (size_t idx = 0; idx < n_chunks; ++idx) {
            const size_t begin = idx * chunk_sz;
            const size_t end = std::min(total, begin + chunk_sz);
            pool.enqueue([&work, begin, end]() { work(begin, end); });
        }
        pool.join();
        return;
    }
#endif  // EDT_ENABLE_BENCH_BACKENDS

    std::atomic<size_t> next{0};
    auto steal = [&]() {
        size_t idx;
        while ((idx = next.fetch_add(1, std::memory_order_relaxed)) < n_chunks) {
            const size_t begin = idx * chunk_sz;
            const size_t end = std::min(total, begin + chunk_sz);
            work(begin, end);
        }
    };

#ifdef EDT_ENABLE_BENCH_BACKENDS
    if (backend == PoolBackend::StdThread) {
        // No persistent pool: pay thread create/join on every dispatch.
        std::vector<std::thread> workers;
        workers.reserve(threads - 1);
        for (size_t t = 1; t < threads; ++t) workers.emplace_back(steal);
        steal();  // calling thread participates too
        for (auto& w : workers) w.join();
        return;
    }
#endif  // EDT_ENABLE_BENCH_BACKENDS

    // ForkJoin (default, production): persistent workers, no per-call spawn.
    edt::ForkJoinPool& pool = shared_pool_for(threads);
    pool.parallel(steal);
}

template <typename T>
inline float sq(T x) { return float(x) * float(x); }

//-----------------------------------------------------------------------------
// Distances (edtnd.hpp) on this file's thread pool
//-----------------------------------------------------------------------------

template <typename SOURCE>
inline void edtsq_from_source(
    const SOURCE& source,
    float* output,
    const size_t* shape,
    const float* anisotropy,
    const size_t dims,
    const bool black_border,
    const int parallel
) {
    if (dims == 0) return;
    if (dims > EDT_MAX_DIMS) {
        throw std::invalid_argument("EDT supports at most 32 dimensions");
    }
    int64_t extents[EDT_MAX_DIMS];
    size_t total = 1;
    for (size_t d = 0; d < dims; d++) {
        extents[d] = int64_t(shape[d]);
        total *= shape[d];
    }
    if (total == 0) return;

    const size_t row = shape[dims - 1];
    const size_t threads = compute_threads(size_t(std::max(parallel, 1)), dims == 1 ? 1 : std::max(total / row, row), dims == 1 ? row : std::min(total / row, row));
    edtnd::edtsq(source, output, extents, anisotropy, int(dims), black_border,
        [&](int64_t count, auto&& work) {
            dispatch_parallel(threads, size_t(count), threads * ND_CHUNKS_PER_THREAD,
                [&](size_t begin, size_t end) { work(int64_t(begin), int64_t(end)); });
        });
}

// Axis a joins a voxel to the next one with bit 2*(dims-1-a)+1; bit 0 = foreground.
template <typename GRAPH_T>
inline void edtsq_from_graph(
    const GRAPH_T* graph,
    float* output,
    const size_t* shape,
    const float* anisotropy,
    const size_t dims,
    const bool black_border,
    const int parallel
) {
    edtsq_from_source(edtnd::Graph<GRAPH_T>{graph, 0}, output, shape, anisotropy, dims, black_border, parallel);
}

//-----------------------------------------------------------------------------
// Build connectivity graph from labels (single-pass, unified ND algorithm)
//
// 1D: dedicated linear scan.
// 2D+: unified ND path (chunk-based background skipping on innermost dim).
// Fixed internal arrays support up to 32D.
//-----------------------------------------------------------------------------

template <typename T, typename GRAPH_T = uint8_t>
inline void build_connectivity_graph(
    const T* labels,
    GRAPH_T* graph,
    const size_t* shape,
    const size_t dims,
    const int parallel
) {
    if (dims == 0) return;

    size_t total = 1;
    for (size_t d = 0; d < dims; d++) total *= shape[d];
    if (total == 0) return;

    const int threads = std::max(1, parallel);
    constexpr GRAPH_T fg_bit = 0b00000001;  // Foreground bit (bit 0)

    //-------------------------------------------------------------------------
    // 1D path: simple linear scan
    //-------------------------------------------------------------------------
    if (dims == 1) {
        const size_t n = shape[0];
        constexpr GRAPH_T axis_bit = 0b00000010;  // axis 0 bit for 1D

        auto process_1d = [&](size_t begin, size_t end) {
            for (size_t i = begin; i < end; i++) {
                const T label = labels[i];
                GRAPH_T g = (label != 0) ? fg_bit : 0;
                if (label != 0 && i + 1 < n && labels[i + 1] == label) {
                    g |= axis_bit;
                }
                graph[i] = g;
            }
        };
        dispatch_parallel((size_t)threads, n, (size_t)threads, process_1d);
        return;
    }

    //-------------------------------------------------------------------------
    // Unified ND path for 2D+ - parallelize over first dimension with
    // chunk-based background skipping on the inner loop
    //-------------------------------------------------------------------------
    int64_t strides[EDT_MAX_DIMS];
    int64_t shape64[EDT_MAX_DIMS];
    GRAPH_T axis_bits[EDT_MAX_DIMS];
    {
        int64_t s = 1;
        for (size_t d = dims; d-- > 0;) {
            strides[d] = s;
            shape64[d] = shape[d];
            s *= shape64[d];
        }
        for (size_t d = 0; d < dims; d++) {
            axis_bits[d] = GRAPH_T(1) << (2 * (dims - 1 - d) + 1);
        }
    }

    const int64_t first_extent = shape64[0];
    const int64_t first_stride = strides[0];
    const int64_t last_extent = shape64[dims - 1];
    const GRAPH_T last_bit = axis_bits[dims - 1];
    const GRAPH_T first_bit = axis_bits[0];

    // Middle dimensions product (dims 1 to dims-2); = 1 for 2D (empty product)
    int64_t mid_product = 1;
    for (size_t d = 1; d + 1 < dims; d++) {
        mid_product *= shape64[d];
    }

    // Number of middle dimensions (dims between first and last); 0 for 2D, 1 for 3D, etc.
    // Safe: dims >= 2 is guaranteed by the dims == 1 early return above.
    const size_t num_mid = dims - 2;

    constexpr int64_t CHUNK = 8;  // chunk size for background-skipping in inner loop

    // Process range of first dimension (outer loop) for 2D+
    auto process_dim0_range = [&](int64_t d0_start, int64_t d0_end) {
        // Thread-local storage for precomputed middle dimension info
        const T* mid_neighbor_row[30];  // Neighbor row pointers for middle dims (max 30 for 32D)
        bool mid_can_check[30];         // Whether we can check each mid neighbor
        GRAPH_T mid_bits[30];           // Bit to set for each mid dimension (constant per call)
        for (size_t mid = 0; mid < num_mid; mid++)
            mid_bits[mid] = axis_bits[mid + 1];

        for (int64_t d0 = d0_start; d0 < d0_end; d0++) {
            const int64_t base0 = d0 * first_stride;
            const bool can_d0 = (d0 + 1 < first_extent);

            // Iterate middle dimensions (dims 1 to dims-2)
            int64_t mid_coords[30] = {0};  // For dims 1..dims-2 (max 30 for 32D)
            int64_t mid_offset = 0;

            for (int64_t mid = 0; mid < mid_product; mid++) {
                const int64_t base = base0 + mid_offset;

                // Precompute row pointers for tight inner loop
                const T* row = labels + base;
                GRAPH_T* rowg = graph + base;
                const T* row_d0_next = can_d0 ? (labels + base + first_stride) : nullptr;

                // Precompute middle dimension neighbor info BEFORE inner loop
                for (size_t mid = 0; mid < num_mid; mid++) {
                    const size_t d = mid + 1;  // Actual dimension index
                    mid_can_check[mid] = (mid_coords[mid] + 1 < shape64[d]);
                    mid_neighbor_row[mid] = mid_can_check[mid] ? (labels + base + strides[d]) : nullptr;
                }

                // Inner loop over last dimension with chunk-based background skipping
                int64_t x = 0;
                const int64_t chunk_end = last_extent - (last_extent % CHUNK);
                for (; x < chunk_end; x += CHUNK) {
                    T any_fg = row[x]   | row[x+1] | row[x+2] | row[x+3] |
                               row[x+4] | row[x+5] | row[x+6] | row[x+7];
                    if (any_fg == 0) {
                        std::memset(rowg + x, 0, CHUNK * sizeof(GRAPH_T));
                    } else {
                        for (int64_t i = 0; i < CHUNK; i++) {
                            const int64_t xi = x + i;
                            const T label = row[xi];
                            GRAPH_T g = (label != 0) ? fg_bit : 0;
                            if (label != 0) {
                                if (xi + 1 < last_extent && row[xi + 1] == label) g |= last_bit;
                                if (can_d0 && row_d0_next[xi] == label) g |= first_bit;
                                for (size_t mid = 0; mid < num_mid; mid++) {
                                    if (mid_can_check[mid] && mid_neighbor_row[mid][xi] == label) g |= mid_bits[mid];
                                }
                            }
                            rowg[xi] = g;
                        }
                    }
                }
                for (; x < last_extent; x++) {
                    const T label = row[x];
                    GRAPH_T g = (label != 0) ? fg_bit : 0;
                    if (label != 0) {
                        if (x + 1 < last_extent && row[x + 1] == label) g |= last_bit;
                        if (can_d0 && row_d0_next[x] == label) g |= first_bit;
                        for (size_t mid = 0; mid < num_mid; mid++) {
                            if (mid_can_check[mid] && mid_neighbor_row[mid][x] == label) g |= mid_bits[mid];
                        }
                    }
                    rowg[x] = g;
                }

                // Increment mid coords; skip on last mid iteration
                // (mid_coords is re-initialized for each d0 row, so
                //  the final increment before that reset is always wasted)
                if (mid + 1 < mid_product) {
                    for (size_t d = dims - 2; d >= 1; d--) {
                        mid_coords[d - 1]++;
                        mid_offset += strides[d];
                        if (mid_coords[d - 1] < shape64[d]) break;
                        mid_offset -= mid_coords[d - 1] * strides[d];
                        mid_coords[d - 1] = 0;
                    }
                }
            }
        }
    };

    dispatch_parallel((size_t)threads, (size_t)first_extent, (size_t)threads,
        [&](size_t begin, size_t end) { process_dim0_range((int64_t)begin, (int64_t)end); });
}

// Distances from labels. No graph is built.
template <typename T>
inline void edtsq_from_labels_fused(
    const T* labels,
    float* output,
    const size_t* shape,
    const float* anisotropy,
    const size_t dims,
    const bool black_border,
    const int parallel
) {
    edtsq_from_source(edtnd::Labels<T>{labels, 0}, output, shape, anisotropy, dims, black_border, parallel);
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

//=============================================================================
// Backwards-compatibility shims: namespace edt {} wrappers matching the
// legacy/edt.hpp signatures. Thin overloads that forward to the ND graph-first
// path; caller owns the returned float* (allocated with new[]). For new code
// prefer the explicit build_graph() + edtsq_graph() API exposed from Python.
//=============================================================================

namespace edt {

template <typename T>
inline float* edt(
    T* labels,
    const int sx,
    const float wx,
    const bool black_border = false
) {
    const size_t shape[1]    = { static_cast<size_t>(sx) };
    const float  anisotropy[1] = { wx };
    float* out = new float[sx]();
    nd::edtsq_from_labels_fused<T>(labels, out, shape, anisotropy, 1, black_border, 1);
    for (int i = 0; i < sx; i++) out[i] = std::sqrt(out[i]);
    return out;
}

template <typename T>
inline float* edt(
    T* labels,
    const int sx, const int sy,
    const float wx, const float wy,
    const bool black_border = false,
    const int parallel = 1,
    float* output = nullptr
) {
    const size_t total       = static_cast<size_t>(sx) * static_cast<size_t>(sy);
    const size_t shape[2]    = { static_cast<size_t>(sx), static_cast<size_t>(sy) };
    const float  anisotropy[2] = { wx, wy };
    if (output == nullptr) output = new float[total]();
    nd::edtsq_from_labels_fused<T>(labels, output, shape, anisotropy, 2, black_border, parallel);
    for (size_t i = 0; i < total; i++) output[i] = std::sqrt(output[i]);
    return output;
}

template <typename T>
inline float* edt(
    T* labels,
    const int sx, const int sy, const int sz,
    const float wx, const float wy, const float wz,
    const bool black_border = false,
    const int parallel = 1,
    float* output = nullptr
) {
    const size_t total       = static_cast<size_t>(sx) * static_cast<size_t>(sy) * static_cast<size_t>(sz);
    const size_t shape[3]    = { static_cast<size_t>(sx), static_cast<size_t>(sy), static_cast<size_t>(sz) };
    const float  anisotropy[3] = { wx, wy, wz };
    if (output == nullptr) output = new float[total]();
    nd::edtsq_from_labels_fused<T>(labels, output, shape, anisotropy, 3, black_border, parallel);
    for (size_t i = 0; i < total; i++) output[i] = std::sqrt(output[i]);
    return output;
}

} // namespace edt

#endif // EDT_HPP
