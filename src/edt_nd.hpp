/* Nearest-seed transform (feature transform) for N-dimensional images.
 *
 * For every voxel, finds the nearest nonzero voxel (its "seed") under
 * the Euclidean metric with anisotropic voxels. expand_labels copies
 * the label of that seed.
 *
 * Like the distance transform in edt.hpp, this works one axis at a
 * time (Saito and Toriwaki 1994). Along an axis, the result at y is
 *
 *    min over q of  f[q] + w^2 * (y - q)^2
 *
 * where f is the squared distance from the previous axes. We also
 * remember which q won. Two methods solve this exactly:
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
#include <cmath>
#include <cstdint>
#include <cstring>
#include <exception>
#include <future>
#include <limits>
#include <memory>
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

// Solves lane x of the workspace with the lower envelope of parabolas.
template <typename INDEX>
void envelope(const int x, const int64_t n, const float w2, Workspace<INDEX>& ws) {
  float* f = ws.line.data();
  int64_t* vertex = ws.vertex.data();
  double* start = ws.start.data();

  for (int64_t i = 0; i < n; i++) {
    f[i] = ws.f[i * LANES + x];
  }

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
      ws.best[y * LANES + x] = f[q] + w2 * d * d;
      ws.to[y * LANES + x] = ws.from[q * LANES + x];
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
      envelope(x, n, w2, ws);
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

} // namespace nd
} // namespace pyedt

#endif
