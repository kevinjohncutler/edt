/* Multi-Label Anisotropic Euclidean Distance Transform 3D
 *
 * This file contains a specialization for handling voxel
 * graphs that restrict movement in particular directions.
 * This is a simple version of handling fractional voxels.
 *
 * The definiton of this graph lives in
 * https://github.com/seung-lab/connected-components-3d/blob/master/cc3d_graphs.hpp
 * because that is the function that will produce it.
 *
 * There are many ways to define fractional voxels. In the ordinary
 * EDT, each voxel's mass is located in the center of a voxel, so
 * the distance to a neighboring voxel is 1. When the voxel graph
 * prevents motion along a particular direction, there are two options:
 *
 *   wall_distance = 1: the voxel on the other side counts as
 *     background. The result is the same as if the two sides had
 *     different labels.
 *   wall_distance = 0.5: the edge between those two voxels contains
 *     a point of background. This suits voxels that represent an area,
 *     e.g. an image of a cell that touches itself.
 *
 * The edt represents the foreground labels as 6-connected,
 * and so we only concern outselves with the XYZ axes and not
 * any of the diagonals in the graph representation.
 * 
 * edt_voxel_graph - compute the euclidean distance transform 
 *     on a single or multi-labeled image all at once that exist
 *     in the context of a voxel graph that proscribes certain
 *     directions for moving between
 *
 * Author: William Silversmith
 * Affiliation: Seung Lab, Princeton Neuroscience Insitute
 * Date: October-November 2020, April 2021
 */

#ifndef EDT_VOXEL_GRAPH_H
#define EDT_VOXEL_GRAPH_H

#include <cmath>
#include <cstdint>
#include <algorithm>
#include <limits>
#include "threadpool.h"
#include "edt.hpp"

// The pyedt namespace contains the primary implementation,
// but users will probably want to use the edt namespace (bottom)
// as the function sigs are a bit cleaner.
// pyedt names are underscored to prevent namespace collisions
// in the Cython wrapper.

namespace pyedt {

template <typename T, typename GRAPH_TYPE = uint8_t>
float* _edt2dsq_voxel_graph(
    T* labels, GRAPH_TYPE* graph,
    const int64_t sx, const int64_t sy,
    const float wx, const float wy, 
    const bool black_border=false, float* workspace=NULL,
  const int parallel=1, const float wall_distance=1.0f
  ) {
  if (workspace == NULL) {
    workspace = new float[sx * sy]();
  }

  const int64_t shape[2] = { sy, sx };
  const float anisotropy[2] = { wy, wx };
  nd::edtsq_graph(
    labels, graph, workspace,
    shape, anisotropy, /*dims=*/2, black_border, parallel, wall_distance
  );
  return workspace;
}

template <typename T, typename GRAPH_TYPE = uint8_t>
float* _edt3dsq_voxel_graph(
  T* labels, GRAPH_TYPE* graph,
  const int64_t sx, const int64_t sy, const int64_t sz, 
  const float wx, const float wy, const float wz,
  const bool black_border=false, float* workspace=NULL,
  const int parallel=1, const float wall_distance=1.0f
) {
  if (workspace == NULL) {
    workspace = new float[sx * sy * sz]();
  }

  const int64_t shape[3] = { sz, sy, sx };
  const float anisotropy[3] = { wz, wy, wx };
  nd::edtsq_graph(
    labels, graph, workspace,
    shape, anisotropy, /*dims=*/3, black_border, parallel, wall_distance
  );
  return workspace;
}

template <typename T, typename GRAPH_TYPE = uint8_t>
float* _edt3d_voxel_graph(
  T* labels, GRAPH_TYPE* graph,
  const int64_t sx, const int64_t sy, const int64_t sz, 
  const float wx, const float wy, const float wz,
  const bool black_border=false, float* workspace=NULL,
  const int parallel=1, const float wall_distance=1.0f
) {

  float* transform = _edt3dsq_voxel_graph<T, GRAPH_TYPE>(
    labels, graph,
    sx, sy, sz,
    wx, wy, wz,
    black_border, workspace, parallel, wall_distance
  );

  for (int64_t i = 0; i < sx * sy * sz; i++) {
    transform[i] = std::sqrt(transform[i]);
  }

  return transform;
}

template <typename T>
std::map<T, std::vector<std::pair<int64_t, int64_t>>> 
extract_runs(T* labels, const int64_t voxels) {
  std::map<T, std::vector<std::pair<int64_t, int64_t>>> runs;
  if (voxels == 0) {
    return runs;
  }

  T cur = labels[0];
  int64_t start = 0; // of run

  if (voxels == 1) {
    runs[cur].push_back(std::pair<int64_t,int64_t>(0,1));
    return runs;
  }

  int64_t loc = 1;
  for (loc = 1; loc < voxels; loc++) {
    if (labels[loc] != cur) {
      runs[cur].push_back(std::pair<int64_t,int64_t>(start,loc));
      cur = labels[loc];
      start = loc;
    }
  }

  if (loc > start) {
    runs[cur].push_back(std::pair<int64_t,int64_t>(start,voxels));
  }

  return runs;
}

template <typename T>
void set_run_voxels(
  const T val,
  const std::vector<std::pair<int64_t, int64_t>> runs,
  T* labels, const int64_t voxels
) {
  for (std::pair<int64_t, int64_t> run : runs) {
    if (
      run.first < 0 || run.second > voxels 
      || run.second < 0 || run.second > voxels
      || run.first >= run.second
    ) {
      throw std::runtime_error("Invalid run.");
    }

    for (int64_t loc = run.first; loc < run.second; loc++) {
      labels[loc] = val;
    }
  }
}

template <typename T = float>
void transfer_run_voxels(
  const std::vector<std::pair<int64_t, int64_t>> runs,
  T* src, T* dest,
  const int64_t voxels
) {
  for (std::pair<int64_t, int64_t> run : runs) {
    if (
      run.first < 0 || run.second > voxels 
      || run.second < 0 || run.second > voxels
      || run.first >= run.second
    ) {
      throw std::runtime_error("Invalid run.");
    }

    for (int64_t loc = run.first; loc < run.second; loc++) {
      dest[loc] = src[loc];
    }
  }
}


} // namespace pyedt



#endif

