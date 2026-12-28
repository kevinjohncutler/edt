/* Euclidean transforms for N-dimensional images with anisotropic voxels.
 *
 * nearest: finds the nearest nonzero voxel (the "seed") of each voxel.
 *    expand_labels copies the label of that seed.
 * edtsq: squared distance of each voxel to the nearest boundary, where
 *    boundaries come from labels or from a voxel connectivity graph.
 *
 * Both work one axis at a time (Saito and Toriwaki 1994). Along an
 * axis, the result of nearest at y is
 *
 *    min over q of  f[q] + w^2 * (y - q)^2
 *
 * where f is the squared distance from the previous axes. We also
 * remember which q won. For edtsq, see "Distance transform" below.
 * Two methods solve this exactly:
 *
 *  1. scan: try q = y, y +/- 1, y +/- 2, ... and stop once
 *     w^2 * k^2 exceeds the largest distance still possible. Fast when
 *     seeds are close. Several neighboring lines are solved
 *     together, which lets the compiler vectorize the loops.
 *  2. envelope: the lower envelope of parabolas (Felzenszwalb and
 *     Huttenlocher 2012). Linear time, used when seeds are far apart.
 *
 * Arrays are row-major: the last axis is contiguous.
 *
 * License: GNU 3.0
 * Author: Kevin Cutler
 * Date: December 2026
 */

#ifndef EDT_ND_H
#define EDT_ND_H

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <exception>
#include <future>
#include <limits>
#include <memory>
#include <stdexcept>
#include <type_traits>
#include <vector>
#include "threadpool.h"

namespace pyedt {
namespace nd {

constexpr float INF = std::numeric_limits<float>::infinity();

// LANES: neighboring lines solved together.
// SCAN_LIMIT: average scan length above which the envelope is cheaper.
// Both only affect speed. Chosen by timing 2D and 3D label images
// on an Apple M1 Ultra (no AVX) and an AMD Threadripper (AVX2).
#ifdef __AVX__
constexpr int LANES = 32;
constexpr int SCAN_LIMIT = 48;
#else
constexpr int LANES = 16;
constexpr int SCAN_LIMIT = 20;
#endif

// Threads are only worth starting for at least this many voxels each.
constexpr int64_t MIN_VOXELS_PER_THREAD = 4096;

inline float minf(const float a, const float b) {
  return a < b ? a : b;
}

inline int64_t num_voxels(const int64_t* shape, const int dims) {
  int64_t voxels = 1;
  for (int d = 0; d < dims; d++) {
    voxels *= shape[d];
  }
  return voxels;
}

// Splits loops over a ThreadPool. The pool and its threads
// live exactly as long as this object.
class Parallel {
  int threads;
  std::unique_ptr<ThreadPool> pool;

public:
  Parallel(const int parallel, const int64_t voxels) {
    threads = static_cast<int>(std::max<int64_t>(
      1, std::min<int64_t>(parallel, voxels / MIN_VOXELS_PER_THREAD)
    ));
    if (threads > 1) {
      pool.reset(new ThreadPool(threads));
    }
  }

  // Calls fn(begin, end) on ranges that cover [0, count).
  template <typename F>
  void operator()(const int64_t count, const F& fn) {
    if (count <= 0) {
      return;
    }
    if (threads == 1 || count == 1) {
      fn(static_cast<int64_t>(0), count);
      return;
    }

    const int64_t chunk = std::max<int64_t>(1, count / (threads * 8));
    std::vector<std::future<void>> tasks;
    tasks.reserve(static_cast<size_t>(count / chunk + 1));
    std::exception_ptr error;

    try {
      for (int64_t begin = 0; begin < count; begin += chunk) {
        const int64_t end = std::min(begin + chunk, count);
        tasks.push_back(pool->enqueue([&fn, begin, end]() { fn(begin, end); }));
      }
    }
    catch (...) {
      error = std::current_exception();
    }

    // Tasks refer to fn, so wait for all of them before leaving.
    for (std::future<void>& task : tasks) {
      try {
        task.get();
      }
      catch (...) {
        error = std::current_exception();
      }
    }
    if (error) {
      std::rethrow_exception(error);
    }
  }
};

// Working memory for LANES lines of length n. Element x of
// row y is stored at [y * LANES + x].
template <typename INDEX>
struct Workspace {
  std::vector<float> f;       // squared distance from previous axes
  std::vector<float> best;    // squared distance including this axis
  std::vector<INDEX> from;    // seed belonging to f
  std::vector<INDEX> to;      // seed belonging to best
  std::vector<float> line;    // envelope: one line of f
  std::vector<int64_t> vertex;
  std::vector<double> start;  // envelope: where each parabola takes over

  explicit Workspace(const int64_t n) :
    f(n * LANES), best(n * LANES), from(n * LANES), to(n * LANES),
    line(n), vertex(n), start(n + 1) {}
};

// Largest value that min(a, b) takes over the m lanes.
template <int M>
inline float largest(const float* a, const float* b, const int lanes) {
  const int m = M ? M : lanes;
  // Nonnegative floats sort like their bits. Compilers vectorize an
  // integer maximum, but a float one only with -ffast-math.
  int32_t top = 0;
  for (int x = 0; x < m; x++) {
    const float value = minf(a[x], b[x]);
    int32_t bits;
    std::memcpy(&bits, &value, sizeof(bits));
    top = top > bits ? top : bits;
  }
  float result;
  std::memcpy(&result, &top, sizeof(result));
  return result;
}

// Solves one line with the lower envelope of parabolas. Calls
// emit(y, q, f[q] + w^2 * (y - q)^2) for each y and the q that won.
template <typename EMIT>
void envelope(
  const float* f, const int64_t n, const float w2,
  int64_t* vertex, double* start, const EMIT& emit
) {
  int64_t k = -1;
  for (int64_t q = 0; q < n; q++) {
    if (f[q] == INF) {
      continue;
    }
    double crossing = -std::numeric_limits<double>::infinity();
    while (k >= 0) {
      const int64_t p = vertex[k];
      crossing = (static_cast<double>(f[q]) - static_cast<double>(f[p]))
        / (2.0 * static_cast<double>(w2) * static_cast<double>(q - p))
        + 0.5 * static_cast<double>(q + p);
      if (crossing > start[k]) {
        break;
      }
      crossing = -std::numeric_limits<double>::infinity();
      k--;
    }
    k++;
    vertex[k] = q;
    start[k] = crossing;
  }

  // Integer voxels exactly on a crossing go to the lower vertex. 1e-9
  // absorbs rounding: other crossings are never that close to a voxel.
  int64_t y = 0;
  for (int64_t j = 0; j <= k; j++) {
    const int64_t q = vertex[j];
    for (; y < n && (j == k || static_cast<double>(y) <= start[j + 1] + 1e-9); y++) {
      const float d = static_cast<float>(y - q);
      emit(y, q, f[q] + w2 * d * d);
    }
  }
}

// Solves row y of all lanes by looking outward from y. bound[x] is an upper
// bound on the result. Returns the number of steps, or -1 if more than limit
// steps are needed. Equal distances go to the lower q.
template <int M, typename INDEX>
int64_t scan(
  const int64_t y, const int64_t n, const int lanes, const float w2,
  const float* bound, const int64_t limit, Workspace<INDEX>& ws
) {
  const int m = M ? M : lanes;
  const float* f = ws.f.data();
  const INDEX* from = ws.from.data();
  float* __restrict best = ws.best.data() + y * LANES;
  INDEX* __restrict to = ws.to.data() + y * LANES;

  float reach = largest<M>(best, bound, lanes);

  int64_t k = 1;
  for (; k < n; k++) {
    const float step = w2 * static_cast<float>(k) * static_cast<float>(k);
    if (step > reach * 1.00001f) { // margin for rounding
      break;
    }
    if (k > limit) {
      return -1;
    }
    if (y - k >= 0) {
      const float* __restrict g = f + (y - k) * LANES;
      const INDEX* __restrict id = from + (y - k) * LANES;
      for (int x = 0; x < m; x++) {
        const float candidate = g[x] + step;
        const bool closer = candidate <= best[x];
        best[x] = closer ? candidate : best[x];
        to[x] = closer ? id[x] : to[x];
      }
    }
    if (y + k < n) {
      const float* __restrict g = f + (y + k) * LANES;
      const INDEX* __restrict id = from + (y + k) * LANES;
      for (int x = 0; x < m; x++) {
        const float candidate = g[x] + step;
        const bool closer = candidate < best[x];
        best[x] = closer ? candidate : best[x];
        to[x] = closer ? id[x] : to[x];
      }
    }
    if ((k & 3) == 3) {
      reach = largest<M>(best, bound, lanes);
    }
  }
  return k;
}

// Processes neighboring lines of length n along a non-contiguous axis.
// M is the number of lines if known at compile time, or else 0.
template <int M, typename INDEX>
void nearest_lines(
  float* distsq, INDEX* index,
  const int64_t n, const int64_t stride, const int lanes,
  const float w, Workspace<INDEX>& ws
) {
  const int m = M ? M : lanes;
  const float w2 = w * w;

  for (int64_t y = 0; y < n; y++) {
    std::copy_n(distsq + y * stride, m, ws.f.data() + y * LANES);
    std::copy_n(distsq + y * stride, m, ws.best.data() + y * LANES);
    std::copy_n(index + y * stride, m, ws.from.data() + y * LANES);
    std::copy_n(index + y * stride, m, ws.to.data() + y * LANES);
  }

  float bound[LANES];
  std::fill_n(bound, LANES, INF);

  // Solve a few rows first to see how far the scans have to look.
  const int probes = n < 16 ? 0 : 6;
  int64_t steps = 0;
  for (int p = 0; p < probes; p++) {
    const int64_t y = (2 * p + 1) * n / (2 * probes);
    const int64_t used = scan<M>(y, n, lanes, w2, bound, 2 * SCAN_LIMIT, ws);
    steps += used < 0 ? 2 * SCAN_LIMIT : used;
  }

  if (steps > SCAN_LIMIT * probes) {
    for (int x = 0; x < m; x++) {
      for (int64_t y = 0; y < n; y++) {
        ws.line[y] = ws.f[y * LANES + x];
      }
      envelope(
        ws.line.data(), n, w2, ws.vertex.data(), ws.start.data(),
        [&ws, x](const int64_t y, const int64_t q, const float value) {
          ws.best[y * LANES + x] = value;
          ws.to[y * LANES + x] = ws.from[q * LANES + x];
        }
      );
    }
  }
  else {
    for (int64_t y = 0; y < n; y++) {
      scan<M>(y, n, lanes, w2, bound, n, ws);
      // From one row to the next, a distance grows by at most w.
      const float* best = ws.best.data() + y * LANES;
      for (int x = 0; x < m; x++) {
        const float d = std::sqrt(best[x]) + w;
        bound[x] = d * d;
      }
    }
  }

  for (int64_t y = 0; y < n; y++) {
    std::copy_n(ws.best.data() + y * LANES, m, distsq + y * stride);
    std::copy_n(ws.to.data() + y * LANES, m, index + y * stride);
  }
}

// The contiguous axis: two seeds share the gap between them.
// first is the index of labels[0] in the image.
template <typename T, typename INDEX>
void nearest_row(
  const T* labels, float* distsq, INDEX* index,
  const int64_t first, const int64_t n, const float w
) {
  auto assign = [&](const int64_t begin, const int64_t end, const int64_t seed) {
    for (int64_t x = begin; x < end; x++) {
      const float d = static_cast<float>(x - seed);
      distsq[x] = w * w * d * d;
      index[x] = static_cast<INDEX>(first + seed);
    }
  };

  int64_t last = -1;
  for (int64_t x = 0; x < n; x++) {
    if (labels[x] == 0) {
      continue;
    }
    // the middle voxel of an odd gap goes to the lower seed
    const int64_t middle = last < 0 ? 0 : (last + x) / 2 + 1;
    if (last >= 0) {
      assign(last, middle, last);
    }
    assign(middle, x, x);
    last = x;
  }

  if (last >= 0) {
    assign(last, n, last);
  }
  else {
    std::fill_n(distsq, n, INF);
    std::fill_n(index, n, std::numeric_limits<INDEX>::max());
  }
}

/* Finds the nearest nonzero voxel of each voxel.
 *
 * Writes its row-major index to index and the squared distance to distsq.
 * Equal distances go to the lowest index. If labels are all zero, index is
 * filled with the largest INDEX and distsq with infinity.
 */
template <typename T, typename INDEX>
void nearest(
  const T* labels, INDEX* index, float* distsq,
  const int64_t* shape, const float* anisotropy, const int dims,
  Parallel& parallel
) {
  const int64_t voxels = num_voxels(shape, dims);
  if (voxels == 0) {
    return;
  }

  const int64_t sx = shape[dims - 1];
  parallel(voxels / sx, [&](const int64_t begin, const int64_t end) {
    for (int64_t row = begin; row < end; row++) {
      const int64_t i = row * sx;
      nearest_row(labels + i, distsq + i, index + i, i, sx, anisotropy[dims - 1]);
    }
  });

  int64_t stride = sx;
  for (int axis = dims - 2; axis >= 0; axis--) {
    const int64_t n = shape[axis];
    if (n > 1) {
      const float w = anisotropy[axis];
      // Lines start at every voxel of a slab, taken LANES at a time.
      const int64_t slabs = voxels / (n * stride);
      const int64_t groups = (stride + LANES - 1) / LANES;

      parallel(slabs * groups, [&](const int64_t begin, const int64_t end) {
        Workspace<INDEX> ws(n);
        for (int64_t i = begin; i < end; i++) {
          const int64_t offset = (i % groups) * LANES;
          const int64_t loc = (i / groups) * n * stride + offset;
          const int lanes = static_cast<int>(std::min<int64_t>(LANES, stride - offset));
          if (lanes == LANES) {
            nearest_lines<LANES>(distsq + loc, index + loc, n, stride, lanes, w, ws);
          }
          else {
            nearest_lines<0>(distsq + loc, index + loc, n, stride, lanes, w, ws);
          }
        }
      });
    }
    stride *= n;
  }
}

/* Gives each voxel the label of its nearest seed. With black_border, voxels at
 * least as close to the outside of the image as to a seed become zero.
 */
template <typename T, typename INDEX>
void take_labels(
  const T* labels, const INDEX* index, const float* distsq, T* output,
  const int64_t* shape, const float* anisotropy, const int dims,
  const bool black_border, Parallel& parallel
) {
  const int64_t voxels = num_voxels(shape, dims);
  if (voxels == 0) {
    return;
  }

  const int64_t sx = shape[dims - 1];
  const float wx = anisotropy[dims - 1];

  parallel(voxels / sx, [&](const int64_t begin, const int64_t end) {
    for (int64_t row = begin; row < end; row++) {
      const int64_t loc = row * sx;

      // squared distance to the border along all axes but the last
      float row_border = INF;
      if (black_border) {
        int64_t rest = row;
        for (int axis = dims - 2; axis >= 0; axis--) {
          const int64_t y = rest % shape[axis];
          rest /= shape[axis];
          const float d = anisotropy[axis] * static_cast<float>(std::min(y + 1, shape[axis] - y));
          row_border = minf(row_border, d * d);
        }
      }

      for (int64_t x = 0; x < sx; x++) {
        const INDEX seed = index[loc + x];
        output[loc + x] = seed == std::numeric_limits<INDEX>::max()
          ? static_cast<T>(0) : labels[seed];
        if (black_border && distsq[loc + x] > 0) {
          const float d = wx * static_cast<float>(std::min(x + 1, sx - x));
          if (minf(row_border, d * d) <= distsq[loc + x]) {
            output[loc + x] = 0;
          }
        }
      }
    }
  });
}

// Converts indices for shape reversed (i.e. an array of the opposite
// memory order) into row-major indices for the original shape.
template <typename INDEX>
void reverse_index_order(
  INDEX* index, const int64_t* shape, const int dims, Parallel& parallel
) {
  const int64_t voxels = num_voxels(shape, dims);
  parallel(voxels, [&](const int64_t begin, const int64_t end) {
    for (int64_t i = begin; i < end; i++) {
      if (index[i] == std::numeric_limits<INDEX>::max()) {
        continue;
      }
      INDEX rest = index[i];
      INDEX reversed = 0;
      for (int axis = dims - 1; axis >= 0; axis--) {
        const INDEX n = static_cast<INDEX>(shape[axis]);
        reversed = reversed * n + rest % n;
        rest /= n;
      }
      index[i] = reversed;
    }
  });
}

/* Expands labels into the background. Each output is optional (may be NULL).
 *
 * output: receives the expanded labels
 * index: receives the index of each voxel's seed
 * distance: receives the distance to each voxel's seed
 * reverse_index: labels is an F order array described by its reversed shape,
 *    so return indices that are row-major in its original shape.
 */
template <typename T, typename INDEX>
void expand_labels(
  const T* labels, T* output, INDEX* index, float* distance,
  const int64_t* shape, const float* anisotropy, const int dims,
  const bool black_border, const int threads, const bool reverse_index
) {
  const int64_t voxels = num_voxels(shape, dims);

  std::unique_ptr<INDEX[]> index_buffer;
  if (index == NULL) {
    index_buffer.reset(new INDEX[voxels]);
    index = index_buffer.get();
  }
  std::unique_ptr<float[]> distance_buffer;
  if (distance == NULL) {
    distance_buffer.reset(new float[voxels]);
    distance = distance_buffer.get();
  }

  Parallel parallel(threads, voxels);
  nearest(labels, index, distance, shape, anisotropy, dims, parallel);
  if (output != NULL) {
    take_labels(
      labels, index, distance, output,
      shape, anisotropy, dims, black_border, parallel
    );
  }
  if (reverse_index && !index_buffer) {
    reverse_index_order(index, shape, dims, parallel);
  }
  if (!distance_buffer) {
    parallel(voxels, [&](const int64_t begin, const int64_t end) {
      for (int64_t i = begin; i < end; i++) {
        distance[i] = std::sqrt(distance[i]);
      }
    });
  }
}

/* ---- Distance transform ----
 *
 * Boundaries are described by a "source" with three members:
 *
 *   foreground(i): is voxel i foreground?
 *   joined(i): is there no boundary between voxel i and the next one on
 *      this axis? Steps between foreground and background may be either.
 *   GAP: distance, in voxels, from a voxel to a boundary next to it.
 *
 * Along an axis, the result at y is
 *
 *    min( border(y)^2, min over q of  f[q] + w^2 * (y - q)^2 )
 *
 * where border(y) is the distance to the nearest boundary on the line, and
 * q runs over the entire line, regardless of boundaries: if one lies between
 * q and y, then w * |y - q| >= border(y), so q cannot win. That is why the
 * inner loops need no logic for labels, and can be vectorized.
 *
 * Between labels, the boundary is a voxel with f = 0, which every later axis
 * takes into account. A wall inside a graph has no such voxel: the axis it
 * lies on only notices it on its own line. For sources with WALLS,
 * spread_walls therefore carries its ends across the axes that came before.
 */

// Boundaries lie between different labels. Zero is background.
template <typename T>
struct LabelSource {
  static constexpr float GAP = 1.0f;
  static constexpr bool WALLS = false;
  const T* labels;
  int64_t stride;

  LabelSource axis(const int, const int64_t axis_stride) const {
    return LabelSource{labels, axis_stride};
  }
  bool foreground(const int64_t i) const {
    return labels[i] != 0;
  }
  bool joined(const int64_t i) const {
    return labels[i] == labels[i + stride];
  }
};

// Boundaries are given by a voxel connectivity graph, as made by cc3d. Bit
// 2 * a allows travel from a voxel to the next one along axis a, counted from
// the contiguous axis. A forbidden step is a wall. It is as far away as the
// voxel behind it, like the boundary between two labels, or with
// HALF_WALLS it lies halfway between the voxels.
template <typename T, typename GRAPH_TYPE, bool HALF_WALLS = false>
struct GraphSource {
  static constexpr float GAP = HALF_WALLS ? 0.5f : 1.0f;
  static constexpr bool WALLS = true;
  const T* labels;
  const GRAPH_TYPE* graph;
  GRAPH_TYPE bit;

  GraphSource axis(const int from_last, const int64_t) const {
    return GraphSource{
      labels, graph,
      static_cast<GRAPH_TYPE>(static_cast<GRAPH_TYPE>(1) << (2 * from_last))
    };
  }
  bool foreground(const int64_t i) const {
    return labels[i] != 0;
  }
  bool joined(const int64_t i) const {
    return (graph[i] & bit) != 0;
  }
};

// Like LANES, but for distances only.
#ifdef __AVX__
constexpr int EDT_LANES = 32;
#else
constexpr int EDT_LANES = 64;
#endif

// Element x of row y is stored at [y * EDT_LANES + x].
struct EDTWorkspace {
  std::vector<float> f;       // squared distance from previous axes
  std::vector<float> before;  // voxels to the last boundary before this one
  std::vector<float> best;    // squared distance including this axis
  std::vector<float> line;    // envelope: one line of f
  std::vector<int64_t> vertex;
  std::vector<double> start;

  explicit EDTWorkspace(const int64_t n) :
    f(n * EDT_LANES), before(n * EDT_LANES), best(n * EDT_LANES),
    line(n), vertex(n), start(n + 1) {}
};

// Like scan, but computes only the distance.
template <int M>
int64_t edt_scan(
  const int64_t y, const int64_t n, const int lanes, const float w2,
  const float* bound, const int64_t limit, EDTWorkspace& ws
) {
  constexpr int64_t L = EDT_LANES;
  const int m = M ? M : lanes;
  const float* f = ws.f.data();
  float* __restrict best = ws.best.data() + y * L;

  auto step = [w2](const int64_t k) {
    return w2 * static_cast<float>(k) * static_cast<float>(k);
  };

  float reach = largest<M>(best, bound, lanes);

  int64_t k = 1;
  while (k < n) {
    if (step(k) > reach * 1.00001f) { // margin for rounding
      break;
    }
    if (k > limit) {
      return -1;
    }

    if (k >= 4 && y - k - 3 >= 0 && y + k + 3 < n) {
      // On long scans, take four steps per pass over the lanes.
      const float* __restrict lo = f + (y - k) * L;
      const float* __restrict hi = f + (y + k) * L;
      const float s0 = step(k), s1 = step(k + 1), s2 = step(k + 2), s3 = step(k + 3);
      for (int x = 0; x < m; x++) {
        float value = minf(best[x], minf(lo[x], hi[x]) + s0);
        value = minf(value, minf(lo[x - L], hi[x + L]) + s1);
        value = minf(value, minf(lo[x - 2 * L], hi[x + 2 * L]) + s2);
        value = minf(value, minf(lo[x - 3 * L], hi[x + 3 * L]) + s3);
        best[x] = value;
      }
      reach = largest<M>(best, bound, lanes);
      k += 4;
      continue;
    }

    const float s = step(k);
    if (y - k >= 0) {
      const float* __restrict lo = f + (y - k) * L;
      for (int x = 0; x < m; x++) {
        best[x] = minf(best[x], lo[x] + s);
      }
    }
    if (y + k < n) {
      const float* __restrict hi = f + (y + k) * L;
      for (int x = 0; x < m; x++) {
        best[x] = minf(best[x], hi[x] + s);
      }
    }
    if ((k & 3) == 3) {
      reach = largest<M>(best, bound, lanes);
    }
    k++;
  }
  return k;
}

// Computes min(best, min over q of f[q] + w^2 * (y - q)^2) for all lanes.
template <int M>
void solve_lines(const int64_t n, const int lanes, const float w, EDTWorkspace& ws) {
  constexpr int64_t L = EDT_LANES;
  const int m = M ? M : lanes;
  const float w2 = w * w;

  float bound[EDT_LANES];
  std::fill_n(bound, EDT_LANES, INF);

  // Solve a few rows first to see how far the scans have to look.
  const int probes = n < 16 ? 0 : 6;
  int64_t steps = 0;
  for (int p = 0; p < probes; p++) {
    const int64_t y = (2 * p + 1) * n / (2 * probes);
    const int64_t used = edt_scan<M>(y, n, lanes, w2, bound, 2 * SCAN_LIMIT, ws);
    steps += used < 0 ? 2 * SCAN_LIMIT : used;
  }

  if (steps > SCAN_LIMIT * probes) {
    float* line = ws.line.data();
    for (int x = 0; x < m; x++) {
      for (int64_t y = 0; y < n; y++) {
        line[y] = ws.f[y * L + x];
      }
      // No parabola reaches past a voxel with f = 0,
      // so solve the stretches between them one by one.
      for (int64_t y = 0; y < n; ) {
        if (line[y] == 0) {
          y++;
          continue;
        }
        const int64_t begin = y > 0 ? y - 1 : 0;
        while (y < n && line[y] != 0) {
          y++;
        }
        const int64_t end = y < n ? y + 1 : n;
        float* best = ws.best.data() + begin * L + x;
        envelope(
          line + begin, end - begin, w2, ws.vertex.data(), ws.start.data(),
          [best](const int64_t i, const int64_t, const float value) {
            best[i * EDT_LANES] = minf(best[i * EDT_LANES], value);
          }
        );
      }
    }
  }
  else {
    for (int64_t y = 0; y < n; y++) {
      edt_scan<M>(y, n, lanes, w2, bound, n, ws);
      // From one row to the next, a distance grows by at most w.
      const float* best = ws.best.data() + y * L;
      for (int x = 0; x < m; x++) {
        const float d = std::sqrt(best[x]) + w;
        bound[x] = d * d;
      }
    }
  }
}

// Like nearest_lines, but for distances to boundaries.
template <int M, typename SOURCE>
void edt_lines(
  const SOURCE source, float* distsq, const int64_t loc,
  const int64_t n, const int64_t stride, const int lanes,
  const float w, const bool black_border, EDTWorkspace& ws
) {
  constexpr int64_t L = EDT_LANES;
  constexpr float GAP = SOURCE::GAP;
  const int m = M ? M : lanes;
  const float w2 = w * w;
  const float edge = black_border ? GAP : INF;

  // Two sweeps measure the distance to the nearest boundary on each line.
  bool any_foreground = false;
  for (int64_t y = 0; y < n; y++) {
    const int64_t i = loc + y * stride;
    float* __restrict cur = ws.before.data() + y * L;
    int found = 0;
    if (y == 0) {
      for (int x = 0; x < m; x++) {
        cur[x] = source.foreground(i + x) ? edge : 0.0f;
        found |= source.foreground(i + x) ? 1 : 0;
      }
    }
    else {
      const float* __restrict prev = ws.before.data() + (y - 1) * L;
      for (int x = 0; x < m; x++) {
        const float steps = source.joined(i - stride + x) ? prev[x] + 1.0f : GAP;
        cur[x] = source.foreground(i + x) ? steps : 0.0f;
        found |= source.foreground(i + x) ? 1 : 0;
      }
    }
    any_foreground |= (found != 0);
  }

  if (!any_foreground) {
    return; // distsq is already zero
  }

  float after[EDT_LANES];
  for (int64_t y = n - 1; y >= 0; y--) {
    const int64_t i = loc + y * stride;
    const float* __restrict before = ws.before.data() + y * L;
    const float* __restrict input = distsq + i;
    float* __restrict f = ws.f.data() + y * L;
    float* __restrict best = ws.best.data() + y * L;
    if (y == n - 1) {
      for (int x = 0; x < m; x++) {
        after[x] = source.foreground(i + x) ? edge : 0.0f;
      }
    }
    else {
      for (int x = 0; x < m; x++) {
        const float steps = source.joined(i + x) ? after[x] + 1.0f : GAP;
        after[x] = source.foreground(i + x) ? steps : 0.0f;
      }
    }
    for (int x = 0; x < m; x++) {
      const float border = minf(before[x], after[x]);
      f[x] = input[x];
      best[x] = minf(input[x], w2 * border * border);
    }
  }

  solve_lines<M>(n, lanes, w, ws);

  for (int64_t y = 0; y < n; y++) {
    std::copy_n(ws.best.data() + y * L, m, distsq + loc + y * stride);
  }
}

// The contiguous axis: handles each run of joined voxels separately.
template <typename SOURCE>
void edt_row(
  const SOURCE source, float* distsq,
  const int64_t loc, const int64_t n, const float w, const bool black_border
) {
  const float w2 = w * w;
  const float edge = black_border ? SOURCE::GAP : INF;

  // distance to the end of a run between voxels i and i + 1
  auto gap = [&](const int64_t i) {
    return source.joined(loc + i) ? 1.0f : SOURCE::GAP;
  };

  for (int64_t x = 0; x < n; ) {
    if (!source.foreground(loc + x)) {
      distsq[loc + x] = 0;
      x++;
      continue;
    }
    int64_t end = x + 1;
    while (end < n && source.joined(loc + end - 1) && source.foreground(loc + end)) {
      end++;
    }
    const float left = x > 0 ? gap(x - 1) : edge;
    const float right = end < n ? gap(end - 1) : edge;
    const int len = static_cast<int>(end - x);
    float* __restrict out = distsq + loc + x;
    for (int i = 0; i < len; i++) {
      const float d = minf(
        left + static_cast<float>(i), right + static_cast<float>(len - 1 - i)
      );
      out[i] = w2 * d * d;
    }
    x = end;
  }
}

// Calls fn(loc, lanes, workspace) for groups of neighboring lines along
// an axis. Elements of a line are stride apart, lines are line_stride apart.
template <typename F>
void for_each_group(
  const int64_t* shape, const int dims, const int axis,
  const int64_t stride, Parallel& parallel, const F& fn
) {
  const int64_t n = shape[axis];
  const int64_t lines = num_voxels(shape, dims) / n;
  // Lines start at every voxel of a slab. Along the contiguous
  // axis, treat the entire image as one slab of rows.
  const int64_t slab = axis == dims - 1 ? lines : stride;
  const int64_t line_stride = axis == dims - 1 ? n : 1;
  const int64_t groups = (slab + EDT_LANES - 1) / EDT_LANES;

  parallel(lines / slab * groups, [&](const int64_t begin, const int64_t end) {
    EDTWorkspace ws(n);
    for (int64_t i = begin; i < end; i++) {
      const int64_t first = (i % groups) * EDT_LANES;
      const int64_t loc = (i / groups) * n * stride + first * line_stride;
      fn(loc, static_cast<int>(std::min<int64_t>(EDT_LANES, slab - first)), ws);
    }
  });
}

// Smallest or largest of n nonnegative values. See largest above.
inline float smallest_value(const float* values, const int64_t n) {
  int32_t low;
  std::memcpy(&low, &INF, sizeof(low));
  for (int64_t i = 0; i < n; i++) {
    int32_t bits;
    std::memcpy(&bits, values + i, sizeof(bits));
    low = low < bits ? low : bits;
  }
  float result;
  std::memcpy(&result, &low, sizeof(result));
  return result;
}

inline float largest_value(const float* values, const int64_t n) {
  int32_t top = 0;
  for (int64_t i = 0; i < n; i++) {
    int32_t bits;
    std::memcpy(&bits, values + i, sizeof(bits));
    top = top > bits ? top : bits;
  }
  float result;
  std::memcpy(&result, &top, sizeof(result));
  return result;
}

// Working memory for spread_walls. n is the longest axis.
struct WallWorkspace {
  std::vector<float> field;     // squared distance to the wall ends, one slice
  std::vector<float> row;
  std::vector<float> parabola;
  std::vector<float> low;       // smallest value of each row of a group
  std::vector<int64_t> rows;    // rows of a group that hold anything
  EDTWorkspace lines;

  WallWorkspace(const int64_t slice, const int64_t n) :
    field(slice, INF), row(n), low(n), lines(n) {}
};

// Lowers out[x] to the minimum over q of f[q] + w^2 * (x - q)^2.
// Results of limit or more are not needed.
inline void spread_along_row(
  const float* __restrict f, float* __restrict out,
  const int64_t n, const float w, const float limit, WallWorkspace& ws
) {
  const float w2 = w * w;
  const double radius = std::sqrt(static_cast<double>(limit)) / w + 1;
  if (radius > 32) {
    envelope(
      f, n, w2, ws.lines.vertex.data(), ws.lines.start.data(),
      [out](const int64_t x, const int64_t, const float value) {
        out[x] = minf(out[x], value);
      }
    );
    return;
  }

  // If they reach only a few voxels, add the parabolas one by one.
  const int64_t r = static_cast<int64_t>(radius);
  ws.parabola.resize(static_cast<size_t>(2 * r + 1));
  float* parabola = ws.parabola.data() + r;
  for (int64_t d = -r; d <= r; d++) {
    parabola[d] = w2 * static_cast<float>(d * d);
  }
  for (int64_t q = 0; q < n; q++) {
    if (f[q] >= limit) {
      continue;
    }
    const float height = f[q];
    float* __restrict center = out + q;
    const int64_t end = std::min(r + 1, n - q);
    for (int64_t d = std::max(-r, -q); d < end; d++) {
      center[d] = minf(center[d], height + parabola[d]);
    }
  }
}

// The same for neighboring lines along another axis. out may be f.
template <int M>
void spread_along_lines(
  float* f, float* out, const int64_t n, const int64_t stride,
  const int lanes, const float w, const float limit, WallWorkspace& ws
) {
  constexpr int64_t L = EDT_LANES;
  const int m = M ? M : lanes;
  const float w2 = w * w;

  float* low = ws.low.data();
  float lowest = INF;
  ws.rows.clear();
  for (int64_t y = 0; y < n; y++) {
    low[y] = smallest_value(f + y * stride, m);
    if (low[y] < limit) {
      ws.rows.push_back(y);
      lowest = minf(lowest, low[y]);
    }
  }
  if (ws.rows.empty()) {
    return;
  }
  const int64_t reach = static_cast<int64_t>(std::min(
    static_cast<double>(n), std::sqrt(static_cast<double>(limit - lowest)) / w + 1
  ));
  const int64_t num_rows = static_cast<int64_t>(ws.rows.size());
  const bool in_place = f == out;

  if (in_place || std::min(num_rows, 2 * reach + 1) > 2 * SCAN_LIMIT) {
    for (int64_t y = 0; y < n; y++) {
      for (int x = 0; x < m; x++) {
        ws.lines.f[y * L + x] = f[y * stride + x];
        ws.lines.best[y * L + x] = minf(f[y * stride + x], out[y * stride + x]);
      }
    }
    solve_lines<M>(n, lanes, w, ws.lines);
    for (int64_t y = 0; y < n; y++) {
      std::copy_n(ws.lines.best.data() + y * L, m, out + y * stride);
    }
    return;
  }

  auto lower = [&](float* __restrict dest, const int64_t q, const float add) {
    const float* __restrict src = f + q * stride;
    for (int x = 0; x < m; x++) {
      dest[x] = minf(dest[x], src[x] + add);
    }
  };

  const int64_t begin = std::max<int64_t>(0, ws.rows.front() - reach);
  const int64_t end = std::min(n, ws.rows.back() + reach + 1);
  for (int64_t y = begin; y < end; y++) {
    float* dest = out + y * stride;
    float top = largest_value(dest, m);
    if (num_rows <= reach) {
      for (const int64_t q : ws.rows) {
        const float d = static_cast<float>(y - q);
        if (low[q] + w2 * d * d < top) {
          lower(dest, q, w2 * d * d);
        }
      }
      continue;
    }
    for (int64_t k = 0; k <= reach; k++) {
      const float add = w2 * static_cast<float>(k) * static_cast<float>(k);
      if (lowest + add >= top) {
        break;
      }
      if (y - k >= 0 && low[y - k] + add < top) {
        lower(dest, y - k, add);
      }
      if (k > 0 && y + k < n && low[y + k] + add < top) {
        lower(dest, y + k, add);
      }
      if (k & 1) {
        top = largest_value(dest, m);
      }
    }
  }
}

/* Lowers distsq to the squared distance to the walls across an axis, for
 * voxels beside them. Those on the same line are already done.
 *
 * Only the ends of walls matter. Take a wall between voxels p and p+1 of a
 * line, seen from the side of a neighboring line. If that line has a wall at p
 * too, it is nearer. So is a wall between the two lines, if there is one
 * at p and at p+1 (or at either, if a wall is as far as the next voxel).
 * In all other cases, the wall has an end here and must be carried over.
 */
template <typename SOURCE>
void spread_walls(
  const SOURCE source, float* distsq,
  const int64_t* shape, const float* anisotropy, const int dims,
  const int axis, const int64_t stride, Parallel& parallel
) {
  constexpr bool HALF = SOURCE::GAP < 1.0f;
  const int64_t n = shape[axis];
  const int64_t sx = shape[dims - 1];
  const int64_t rows = stride / sx;
  // A slice is all voxels with the same position along the axis.
  const int64_t slices = num_voxels(shape, dims) / stride;
  const SOURCE along = source.axis(dims - 1 - axis, stride);

  // For each slice, voxels with a wall end between them and the next slice
  std::vector<std::vector<int64_t>> ends(static_cast<size_t>(slices));
  std::atomic<bool> any_ends(false);

  parallel(slices, [&](const int64_t begin, const int64_t end) {
    std::vector<int64_t> found;
    std::vector<uint8_t> is_end(static_cast<size_t>(sx + 8));
    for (int64_t s = begin; s < end; s++) {
      if (s % n == n - 1) {
        continue;
      }
      found.clear();
      for (int64_t row = 0; row < rows; row++) {
        const int64_t loc = s * stride + row * sx;
        int64_t across = 1;
        for (int other = dims - 1; other > axis; other--) {
          const bool contiguous = other == dims - 1;
          if (contiguous || row * sx / across % shape[other] < shape[other] - 1) {
            const SOURCE side = source.axis(dims - 1 - other, across);
            const int64_t len = contiguous ? sx - 1 : sx;
            uint8_t any = 0;
            for (int64_t x = 0; x < len; x++) {
              const int64_t i = loc + x;
              const uint8_t differ = along.joined(i) != along.joined(i + across);
              const uint8_t here = side.joined(i), next = side.joined(i + stride);
              is_end[x] = differ & (HALF ? (here | next) : (here & next));
              any |= is_end[x];
            }
            std::fill(is_end.begin() + len, is_end.end(), static_cast<uint8_t>(0));
            for (int64_t x = 0; any && x < len; x += 8) {
              uint64_t eight;
              std::memcpy(&eight, is_end.data() + x, sizeof(eight));
              for (int64_t k = x; eight != 0 && k < x + 8; k++) {
                if (is_end[k]) {
                  found.push_back(row * sx + k + (along.joined(loc + k) ? across : 0));
                }
              }
            }
          }
          across *= shape[other];
        }
      }
      if (!found.empty()) {
        ends[s].assign(found.begin(), found.end());
        any_ends = true;
      }
    }
  });

  if (!any_ends) {
    return;
  }

  const int64_t longest = *std::max_element(shape + axis + 1, shape + dims);
  parallel(slices, [&](const int64_t begin, const int64_t end) {
    WallWorkspace ws(stride, longest);
    float* field = ws.field.data();
    std::vector<int64_t> with_ends; // positions along the axis
    int64_t last_block = -1;

    for (int64_t s = begin; s < end; s++) {
      const int64_t y = s % n;
      const int64_t block = s - y;
      if (block != last_block) {
        last_block = block;
        with_ends.clear();
        for (int64_t p = 0; p < n; p++) {
          if (!ends[block + p].empty()) {
            with_ends.push_back(p);
          }
        }
      }
      if (with_ends.empty()) {
        continue;
      }

      // Walls farther than the largest distance here cannot matter.
      float* out = distsq + s * stride;
      const float limit = largest_value(out, stride);
      bool any = false;
      for (const int64_t p : with_ends) {
        const int64_t between = y <= p ? p - y : y - p - 1;
        const float d = anisotropy[axis] * (static_cast<float>(between) + SOURCE::GAP);
        if (d * d >= limit) {
          continue;
        }
        any = true;
        for (const int64_t i : ends[block + p]) {
          field[i] = minf(field[i], d * d);
        }
      }
      if (!any) {
        continue;
      }

      if (axis == dims - 2) {
        spread_along_row(field, out, sx, anisotropy[dims - 1], limit, ws);
      }
      else {
        for (int64_t row = 0; row < rows; row++) {
          float* f = field + row * sx;
          if (smallest_value(f, sx) < limit) {
            std::fill_n(ws.row.begin(), sx, INF);
            spread_along_row(f, ws.row.data(), sx, anisotropy[dims - 1], limit, ws);
            std::copy_n(ws.row.begin(), sx, f);
          }
        }
        int64_t across = sx;
        for (int other = dims - 2; other > axis; other--) {
          const int64_t len = shape[other];
          float* dest = other == axis + 1 ? out : field; // the last axis
          for (int64_t loc = 0; loc < stride; loc += len * across) {
            for (int64_t x = 0; x < across; x += EDT_LANES) {
              const int lanes = static_cast<int>(std::min<int64_t>(EDT_LANES, across - x));
              if (lanes == EDT_LANES) {
                spread_along_lines<EDT_LANES>(
                  field + loc + x, dest + loc + x, len, across, lanes, anisotropy[other], limit, ws
                );
              }
              else {
                spread_along_lines<0>(
                  field + loc + x, dest + loc + x, len, across, lanes, anisotropy[other], limit, ws
                );
              }
            }
          }
          across *= len;
        }
      }
      std::fill_n(field, stride, INF);
    }
  });
}

/* Computes the squared distance of each voxel to the nearest boundary.
 *
 * If there is no boundary, the distance is infinite. With black_border,
 * the outside of the image is a boundary.
 */
template <typename SOURCE>
void edtsq(
  const SOURCE source, float* distsq,
  const int64_t* shape, const float* anisotropy, const int dims,
  const bool black_border, const int threads
) {
  const int64_t voxels = num_voxels(shape, dims);
  if (voxels == 0) {
    return;
  }
  Parallel parallel(threads, voxels);

  const int64_t sx = shape[dims - 1];
  parallel(voxels / sx, [&](const int64_t begin, const int64_t end) {
    const SOURCE src = source.axis(0, 1);
    for (int64_t row = begin; row < end; row++) {
      edt_row(src, distsq, row * sx, sx, anisotropy[dims - 1], black_border);
    }
  });

  int64_t stride = sx;
  for (int axis = dims - 2; axis >= 0; axis--) {
    const int64_t n = shape[axis];
    const float w = anisotropy[axis];
    const SOURCE src = source.axis(dims - 1 - axis, stride);

    if (n > 1 || black_border) {
      for_each_group(shape, dims, axis, stride, parallel,
        [&](const int64_t loc, const int lanes, EDTWorkspace& ws) {
          if (lanes == EDT_LANES) {
            edt_lines<EDT_LANES>(src, distsq, loc, n, stride, lanes, w, black_border, ws);
          }
          else {
            edt_lines<0>(src, distsq, loc, n, stride, lanes, w, black_border, ws);
          }
        }
      );
    }
    if (SOURCE::WALLS && n > 1) {
      spread_walls(source, distsq, shape, anisotropy, dims, axis, stride, parallel);
    }
    stride *= n;
  }
}

// Distances between labels.
template <typename T>
void edtsq_labels(
  const T* labels, float* distsq,
  const int64_t* shape, const float* anisotropy, const int dims,
  const bool black_border, const int threads
) {
  edtsq(LabelSource<T>{labels, 1}, distsq, shape, anisotropy, dims, black_border, threads);
}

// Distances in a graph, with walls 1 or 0.5 voxels away.
template <typename T, typename GRAPH_TYPE>
void edtsq_graph(
  const T* labels, const GRAPH_TYPE* graph, float* distsq,
  const int64_t* shape, const float* anisotropy, const int dims,
  const bool black_border, const int threads, const float wall_distance
) {
  if (wall_distance == 1.0f) {
    edtsq(
      GraphSource<T, GRAPH_TYPE, false>{labels, graph, 0}, distsq,
      shape, anisotropy, dims, black_border, threads
    );
  }
  else if (wall_distance == 0.5f) {
    edtsq(
      GraphSource<T, GRAPH_TYPE, true>{labels, graph, 0}, distsq,
      shape, anisotropy, dims, black_border, threads
    );
  }
  else {
    throw std::invalid_argument("wall_distance must be 1 or 0.5.");
  }
}

} // namespace nd
} // namespace pyedt

#endif
