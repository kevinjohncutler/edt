# cython: language_level=3
"""
Cython binding for the C++ multi-label Euclidean Distance
Transform library by William Silversmith based on the 
algorithms of Meijister et al (2002) Felzenzwalb et al. (2012) 
and Saito et al. (1994).

Given an N-dimensional volume of labels, compute the Euclidean
Distance Transform such that label boundaries are marked as
distance 1 and 0 is always 0.

Key methods: 
  edt, edtsq
  edt1d,   edt2d,   edt3d,
  edt1dsq, edt2dsq, edt3dsq
  expand_labels, feature_transform

License: GNU 3.0

Author: William Silversmith
Affiliation: Seung Lab, Princeton Neuroscience Institute
Date: July 2018 - December 2023
"""
import operator
from functools import reduce
from libc.stdint cimport (
  uint8_t, uint16_t, uint32_t, uint64_t,
   int8_t,  int16_t,  int32_t,  int64_t
)
from libcpp cimport bool as native_bool
from libcpp.map cimport map as mapcpp
from libcpp.utility cimport pair as cpp_pair
from libcpp.vector cimport vector

import multiprocessing

import cython
from cython cimport floating
from cpython cimport array 
cimport numpy as np
np.import_array()

import numpy as np

ctypedef fused UINT:
  uint8_t
  uint16_t
  uint32_t
  uint64_t

ctypedef fused INT:
  int8_t
  int16_t
  int32_t
  int64_t

ctypedef fused NUMBER:
  UINT
  INT
  float
  double

cdef extern from "edt.hpp" namespace "pyedt":
  cdef void squared_edt_1d_multi_seg[T](
    T *labels,
    float *dest,
    int64_t n,
    int64_t stride,
    float anisotropy,
    native_bool black_border
  ) nogil

  cdef float* _edt2dsq[T](
    T* labels,
    int64_t sx, int64_t sy, 
    float wx, float wy,
    native_bool black_border, int parallel,
    float* output
  ) nogil

  cdef float* _edt3dsq[T](
    T* labels, 
    int64_t sx, int64_t sy, int64_t sz,
    float wx, float wy, float wz,
    native_bool black_border, int parallel,
    float* output
  ) nogil

cdef extern from "edt_voxel_graph.hpp" namespace "pyedt":
  cdef float* _edt2dsq_voxel_graph[T,GRAPH_TYPE](
    T* labels, GRAPH_TYPE* graph,
    int64_t sx, int64_t sy,
    float wx, float wy,
    native_bool black_border, float* workspace, int parallel,
    float wall_distance
  ) except + nogil
  cdef float* _edt3dsq_voxel_graph[T,GRAPH_TYPE](
    T* labels, GRAPH_TYPE* graph,
    int64_t sx, int64_t sy, int64_t sz, 
    float wx, float wy, float wz,
    native_bool black_border, float* workspace, int parallel,
    float wall_distance
  ) except + nogil
  cdef mapcpp[T, vector[cpp_pair[int64_t,int64_t]]] extract_runs[T](
    T* labels, int64_t voxels
  )
  void set_run_voxels[T](
    T key,
    vector[cpp_pair[int64_t, int64_t]] all_runs,
    T* labels, int64_t voxels
  ) except +
  void transfer_run_voxels[T](
    vector[cpp_pair[int64_t, int64_t]] all_runs,
    T* src, T* dest,
    int64_t voxels
  ) except +

cdef extern from "edt_nd.hpp" namespace "pyedt::nd":
  cdef void _expand_labels "pyedt::nd::expand_labels"[T, INDEX](
    const T* labels, T* output, INDEX* index, float* distance,
    const int64_t* shape, const float* anisotropy, int dims,
    native_bool black_border, int threads, native_bool reverse_index
  ) except + nogil

  cdef void _edtsq_labels "pyedt::nd::edtsq_labels"[T](
    const T* labels, float* distsq,
    const int64_t* shape, const float* anisotropy, int dims,
    native_bool black_border, int threads
  ) except + nogil
  cdef void _edtsq_graph "pyedt::nd::edtsq_graph"[T, GRAPH_TYPE](
    const T* labels, const GRAPH_TYPE* graph, float* distsq,
    const int64_t* shape, const float* anisotropy, int dims,
    native_bool black_border, int threads, float wall_distance
  ) except + nogil

def nvl(val, default_val):
  if val is None:
    return default_val
  return val

@cython.binding(True)
def sdf(
  data, anisotropy=None, black_border=False,
  int parallel = 1, voxel_graph=None, order=None,
  float wall_distance=1.0
):
  """
  Computes the anisotropic Signed Distance Function (SDF) using the Euclidean
  Distance Transform (EDT) of N-dimensional numpy arrays. The SDF is the same as the
  EDT except that the background (zero) color is also processed and assigned a 
  negative distance.

  Supported Data Types:
    (u)int8, (u)int16, (u)int32, (u)int64, 
     float32, float64, and boolean

  Required:
    data: a numpy array with a supported data type.
  Optional:
    anisotropy:
      1D: scalar (default: 1.0)
      2D: (x, y) (default: (1.0, 1.0) )
      3D: (x, y, z) (default: (1.0, 1.0, 1.0) )
      4D and up: one number, or one per axis (default: 1.0)
    black_border: (boolean) if true, consider the edge of the
      image to be surrounded by zeros.
    parallel: number of threads to use (does not apply to 1D)
    order: no longer functional, for backwards compatibility
    voxel_graph, wall_distance: see edt
  Returns: SDF of data
  """
  def fn(labels):
    return edt(
      labels,
      anisotropy=anisotropy,
      black_border=black_border,
      parallel=parallel,
      voxel_graph=voxel_graph,
      wall_distance=wall_distance,
    )
  dt = fn(data)
  dt -= fn(data == 0)
  return dt

@cython.binding(True)
def sdfsq(
  data, anisotropy=None, black_border=False,
  int parallel = 1, voxel_graph=None,
  float wall_distance=1.0
):
  """
  sdfsq(data, anisotropy=None, black_border=False, order="K", parallel=1)

  Computes the squared anisotropic Signed Distance Function (SDF) using the Euclidean
  Distance Transform (EDT) of N-dimensional numpy arrays. The SDF is the same as the
  EDT except that the background (zero) color is also processed and assigned a 
  negative distance.

  data is assumed to be memory contiguous in either C (XYZ) or Fortran (ZYX) order. 
  The algorithm works both ways, however you'll want to reverse the order of the
  anisotropic arguments for Fortran order.

  Supported Data Types:
    (u)int8, (u)int16, (u)int32, (u)int64, 
     float32, float64, and boolean

  Required:
    data: a numpy array with a supported data type.
  Optional:
    anisotropy:
      1D: scalar (default: 1.0)
      2D: (x, y) (default: (1.0, 1.0) )
      3D: (x, y, z) (default: (1.0, 1.0, 1.0) )
      4D and up: one number, or one per axis (default: 1.0)
    black_border: (boolean) if true, consider the edge of the
      image to be surrounded by zeros.
    parallel: number of threads to use (does not apply to 1D)
    voxel_graph, wall_distance: see edt

  Returns: squared SDF of data
  """
  def fn(labels):
    return edtsq(
      labels,
      anisotropy=anisotropy,
      black_border=black_border,
      parallel=parallel,
      voxel_graph=voxel_graph,
      wall_distance=wall_distance,
    )
  return fn(data) - fn(data == 0)

@cython.binding(True)
def edt(
  data, anisotropy=None, black_border=False, 
  int parallel=1, voxel_graph=None, order=None,
  float wall_distance=1.0
):
  """
  Computes the anisotropic Euclidean Distance Transform (EDT) of N-dimensional numpy arrays.

  data is assumed to be memory contiguous in either C (XYZ) or Fortran (ZYX) order. 
  The algorithm works both ways, however you'll want to reverse the order of the
  anisotropic arguments for Fortran order.

  Supported Data Types:
    (u)int8, (u)int16, (u)int32, (u)int64, 
     float32, float64, and boolean

  Required:
    data: a numpy array with a supported data type.
  Optional:
    anisotropy:
      1D: scalar (default: 1.0)
      2D: (x, y) (default: (1.0, 1.0) )
      3D: (x, y, z) (default: (1.0, 1.0, 1.0) )
      4D and up: one number, or one per axis (default: 1.0)
    black_border: (boolean) if true, consider the edge of the
      image to be surrounded by zeros.
    parallel: number of threads to use (does not apply to 1D)
    voxel_graph: A numpy array where each voxel contains a  bitfield that 
      represents a directed graph of the allowed directions for transit 
      between voxels. If a connection is allowed, the respective direction 
      is set to 1 else it set to 0.

      See https://github.com/seung-lab/connected-components-3d/blob/master/cc3d.pyx#L743-L783
      for details.

      The lowest bit is the positive direction of the fastest
      changing axis, followed by its negative direction, then the
      next axis, and so on. The data type needs at least two bits
      per dimension, so up to 32 dimensions are possible.
    order: no longer functional, for backwards compatibility
    wall_distance: distance to a direction that voxel_graph does not
      allow, in voxels. 1 (default) is the distance to the voxel on the other
      side, as if it had a different label. 0.5 is the distance to the
      face between the two voxels. With voxel_graph, this also
      applies to the edge of the image if black_border is set.

  Returns: EDT of data
  """
  dt = edtsq(
    data, anisotropy, black_border, parallel, voxel_graph,
    wall_distance=wall_distance
  )
  return np.sqrt(dt,dt)

@cython.binding(True)
def edtsq(
  data, anisotropy=None, native_bool black_border=False, 
  int parallel=1, voxel_graph=None, order=None,
  float wall_distance=1.0
):
  """
  Computes the squared anisotropic Euclidean Distance Transform (EDT) of N-dimensional numpy arrays.

  Squaring allows for omitting an sqrt operation, so may be faster if your use case allows for it.

  data is assumed to be memory contiguous in either C (XYZ) or Fortran (ZYX) order. 
  The algorithm works both ways, however you'll want to reverse the order of the
  anisotropic arguments for Fortran order.

  Supported Data Types:
    (u)int8, (u)int16, (u)int32, (u)int64, 
     float32, float64, and boolean

  Required:
    data: a numpy array with a supported data type.
  Optional:
    anisotropy:
      1D: scalar (default: 1.0)
      2D: (x, y) (default: (1.0, 1.0) )
      3D: (x, y, z) (default: (1.0, 1.0, 1.0) )
      4D and up: one number, or one per axis (default: 1.0)
    black_border: (boolean) if true, consider the edge of the
      image to be surrounded by zeros.
    parallel: number of threads to use (does not apply to 1D)
    order: no longer functional, for backwards compatibility
    voxel_graph, wall_distance: see edt

  Returns: Squared EDT of data
  """
  if isinstance(data, list):
    data = np.array(data)

  dims = len(data.shape)

  if data.size == 0:
    return np.zeros(shape=data.shape, dtype=np.float32)

  order = 'F' if data.flags.f_contiguous else 'C'
  if not data.flags.c_contiguous and not data.flags.f_contiguous:
    data = np.ascontiguousarray(data)

  if parallel <= 0:
    parallel = multiprocessing.cpu_count()

  if voxel_graph is not None and dims < 2:
    raise TypeError("Voxel connectivity graph is only supported for 2D and up. Got {}.".format(dims))

  if wall_distance not in (0.5, 1.0):
    raise ValueError(f"wall_distance must be 1 or 0.5. Got {wall_distance}")

  if voxel_graph is not None:
    if order == 'C':
      voxel_graph = np.ascontiguousarray(voxel_graph)
    else:
      voxel_graph = np.asfortranarray(voxel_graph)

  if dims == 1:
    anisotropy = nvl(anisotropy, 1.0)
    return edt1dsq(data, anisotropy, black_border)
  elif dims == 2:
    anisotropy = nvl(anisotropy, (1.0, 1.0))
    return edt2dsq(data, anisotropy, black_border, parallel, voxel_graph, wall_distance)
  elif dims == 3:
    anisotropy = nvl(anisotropy, (1.0, 1.0, 1.0))
    return edt3dsq(data, anisotropy, black_border, parallel, voxel_graph, wall_distance)
  else:
    return _edtsq_nd(data, anisotropy, black_border, parallel, voxel_graph, wall_distance)

def _nd_anisotropy(anisotropy, int dims):
  """One float32 voxel size per axis. Accepts None, a number, or a sequence."""
  weights = np.asarray(nvl(anisotropy, 1.0), dtype=np.float64)
  if weights.ndim == 0:
    weights = np.full(dims, weights)
  if weights.shape != (dims,):
    raise ValueError(f"anisotropy must be one number or {dims} numbers. Got {anisotropy}")

  # Distances are computed from squared float32 weights,
  # which must neither overflow nor vanish.
  limits = np.finfo(np.float32)
  squares = np.square(np.clip(weights, 0, 1e30)) # nan stays nan
  if not np.all((squares >= limits.tiny) & (squares <= limits.max)):
    raise ValueError(f"anisotropy must be positive and its square must fit in float32. Got {anisotropy}")
  return weights.astype(np.float32)

cdef _expand_labels_typed(
  NUMBER* labels, NUMBER* output, np.ndarray index, float* distance,
  int64_t[::1] shape, float[::1] anisotropy,
  native_bool black_border, int parallel, native_bool reverse_index
):
  cdef int dims = shape.size
  cdef void* index_ptr = NULL if index is None else np.PyArray_DATA(index)
  # The largest index value is reserved to mean "no seed".
  cdef native_bool wide = np.prod(shape, dtype=np.float64) >= 2.0 ** 32 - 1

  if wide:
    with nogil:
      _expand_labels(
        labels, output, <uint64_t*>index_ptr, distance,
        &shape[0], &anisotropy[0], dims,
        black_border, parallel, reverse_index
      )
  else:
    with nogil:
      _expand_labels(
        labels, output, <uint32_t*>index_ptr, distance,
        &shape[0], &anisotropy[0], dims,
        black_border, parallel, reverse_index
      )

@cython.binding(True)
def expand_labels(
  data, anisotropy=None, native_bool black_border=False,
  int parallel=1, native_bool return_features=False
):
  """
  Gives every background (zero) voxel the label of the nearest 
  labeled voxel. Works in any number of dimensions.

  If several labeled voxels are equally near, the one that comes 
  first in memory wins.

  Supported Data Types:
    (u)int8, (u)int16, (u)int32, (u)int64, 
     float32, float64, and boolean

  Required:
    data: a numpy array with a supported data type.
  Optional:
    anisotropy: voxel size, as one number or one per axis (default: 1.0)
    black_border: (boolean) if true, consider the edge of the
      image to be surrounded by zeros: voxels at least as close to
      the outside of the image as to a label stay zero.
    parallel: number of threads to use, <= 0 sets to num cpu
    return_features: (boolean) if true, also return the feature 
      transform: for each voxel, the index of the nearest labeled 
      voxel. Use np.unravel_index(features, data.shape) to get 
      coordinates. If there are no labels, all indices are the
      maximum value of their dtype.

  Returns: labels, or (labels, features) 
    labels: same shape, dtype, and memory order as data
    features: uint32 (uint64 for images of 2^32 - 1 voxels or more)
  """
  labels, features, _ = _nearest_label(
    data, anisotropy, black_border, parallel, 
    True, return_features, False
  )
  if return_features:
    return labels, features
  return labels

@cython.binding(True)
def feature_transform(
  data, anisotropy=None, int parallel=1, native_bool return_distances=False
):
  """
  Finds the nearest nonzero voxel of each voxel. Works in any 
  number of dimensions. 

  If several are equally near, the one that comes first in memory wins.

  Required:
    data: a numpy array with a data type supported by expand_labels.
  Optional:
    anisotropy: voxel size, as one number or one per axis (default: 1.0)
    parallel: number of threads to use, <= 0 sets to num cpu
    return_distances: (boolean) if true, also return the distance
      to the nearest nonzero voxel.

  Returns: features, or (features, distances)
    features: index of the nearest nonzero voxel. uint32 (uint64 for 
      images of 2^32 - 1 voxels or more). np.unravel_index(features, 
      data.shape) gives coordinates. If data is all zero, all 
      indices are the maximum value of their dtype.
    distances: float32, infinite if data is all zero
  """
  _, features, distances = _nearest_label(
    data, anisotropy, False, parallel, 
    False, True, return_distances
  )
  if return_distances:
    return features, distances
  return features

def _nearest_label(
  data, anisotropy, native_bool black_border, int parallel,
  native_bool return_labels, native_bool return_features, 
  native_bool return_distances
):
  """Computes the requested outputs of expand_labels and feature_transform."""
  data = np.asarray(data)
  if data.ndim == 0:
    raise ValueError("data must have at least one dimension.")
  if not data.dtype.isnative:
    data = data.astype(data.dtype.newbyteorder("="))
  if not data.flags.c_contiguous and not data.flags.f_contiguous:
    data = np.ascontiguousarray(data)

  weights = _nd_anisotropy(anisotropy, data.ndim)
  if parallel <= 0:
    parallel = multiprocessing.cpu_count()

  # An F order array is a C order array with its axes reversed.
  cdef native_bool reverse = not data.flags.c_contiguous
  order = "F" if reverse else "C"
  shape = np.array(data.shape, dtype=np.int64)
  if reverse:
    shape = shape[::-1].copy()
    weights = weights[::-1].copy()

  cdef np.ndarray arr = data
  cdef np.ndarray output = None
  cdef np.ndarray features = None
  cdef np.ndarray distances = None
  if return_labels:
    output = np.empty(data.shape, dtype=data.dtype, order=order)
  if return_distances:
    distances = np.empty(data.shape, dtype=np.float32, order=order)
  if return_features:
    features = np.empty(
      data.shape, order=order,
      dtype=(np.uint64 if data.size >= 2 ** 32 - 1 else np.uint32), 
    )

  cdef void* src = np.PyArray_DATA(arr)
  cdef void* dest = NULL if output is None else np.PyArray_DATA(output)
  cdef float* dist = NULL
  if distances is not None:
    dist = <float*>np.PyArray_DATA(distances)

  # Only equality with zero matters, so signed 
  # integers and booleans can be read as unsigned.
  if data.size == 0:
    pass
  elif data.dtype in (np.uint8, np.int8, bool):
    _expand_labels_typed[uint8_t](
      <uint8_t*>src, <uint8_t*>dest,
      features, dist, shape, weights, black_border, parallel, reverse
    )
  elif data.dtype in (np.uint16, np.int16):
    _expand_labels_typed[uint16_t](
      <uint16_t*>src, <uint16_t*>dest,
      features, dist, shape, weights, black_border, parallel, reverse
    )
  elif data.dtype in (np.uint32, np.int32):
    _expand_labels_typed[uint32_t](
      <uint32_t*>src, <uint32_t*>dest,
      features, dist, shape, weights, black_border, parallel, reverse
    )
  elif data.dtype in (np.uint64, np.int64):
    _expand_labels_typed[uint64_t](
      <uint64_t*>src, <uint64_t*>dest,
      features, dist, shape, weights, black_border, parallel, reverse
    )
  elif data.dtype == np.float32:
    _expand_labels_typed[float](
      <float*>src, <float*>dest,
      features, dist, shape, weights, black_border, parallel, reverse
    )
  elif data.dtype == np.float64:
    _expand_labels_typed[double](
      <double*>src, <double*>dest,
      features, dist, shape, weights, black_border, parallel, reverse
    )
  else:
    raise TypeError(f"Data type not supported: {data.dtype}")

  return output, features, distances

cdef _edtsq_labels_typed(
  NUMBER* labels, float* distsq,
  int64_t[::1] shape, float[::1] anisotropy,
  native_bool black_border, int parallel
):
  cdef int dims = shape.size
  with nogil:
    _edtsq_labels(
      labels, distsq, &shape[0], &anisotropy[0], dims, black_border, parallel
    )

cdef _edtsq_graph_typed(
  uint8_t* foreground, UINT* graph, float* distsq,
  int64_t[::1] shape, float[::1] anisotropy,
  native_bool black_border, int parallel, float wall_distance
):
  cdef int dims = shape.size
  with nogil:
    _edtsq_graph(
      foreground, graph, distsq,
      &shape[0], &anisotropy[0], dims, black_border, parallel, wall_distance
    )

def _edtsq_nd(
  data, anisotropy, native_bool black_border, int parallel,
  voxel_graph, float wall_distance
):
  """edtsq for any number of dimensions. data must be contiguous."""
  weights = _nd_anisotropy(anisotropy, data.ndim)
  shape = np.array(data.shape, dtype=np.int64)
  order = "C"
  if data.flags.f_contiguous:
    # An F order array is a C order array with its axes reversed.
    shape = shape[::-1].copy()
    weights = weights[::-1].copy()
    order = "F"

  cdef np.ndarray output = np.zeros(data.shape, dtype=np.float32, order=order)
  cdef float* dest = <float*>np.PyArray_DATA(output)
  cdef np.ndarray arr = data
  cdef np.ndarray graph
  cdef void* src
  cdef void* edges

  if voxel_graph is not None:
    if voxel_graph.shape != data.shape:
      raise ValueError(
        f"voxel_graph must have the same shape as data. Got {voxel_graph.shape} and {data.shape}"
      )
    if voxel_graph.dtype.kind not in "iu" or voxel_graph.dtype.itemsize * 8 < 2 * data.ndim:
      raise TypeError(
        f"voxel_graph must be an integer type with at least {2 * data.ndim} bits "
        f"for {data.ndim} dimensions. Got {voxel_graph.dtype}"
      )
    arr = (data != 0).view(np.uint8)
    graph = voxel_graph
    src = np.PyArray_DATA(arr)
    edges = np.PyArray_DATA(graph)
    if graph.dtype.itemsize == 1:
      _edtsq_graph_typed[uint8_t](<uint8_t*>src, <uint8_t*>edges, dest, shape, weights, black_border, parallel, wall_distance)
    elif graph.dtype.itemsize == 2:
      _edtsq_graph_typed[uint16_t](<uint8_t*>src, <uint16_t*>edges, dest, shape, weights, black_border, parallel, wall_distance)
    elif graph.dtype.itemsize == 4:
      _edtsq_graph_typed[uint32_t](<uint8_t*>src, <uint32_t*>edges, dest, shape, weights, black_border, parallel, wall_distance)
    else:
      _edtsq_graph_typed[uint64_t](<uint8_t*>src, <uint64_t*>edges, dest, shape, weights, black_border, parallel, wall_distance)
    return output

  src = np.PyArray_DATA(arr)
  if data.dtype in (np.uint8, np.int8, bool):
    _edtsq_labels_typed[uint8_t](<uint8_t*>src, dest, shape, weights, black_border, parallel)
  elif data.dtype in (np.uint16, np.int16):
    _edtsq_labels_typed[uint16_t](<uint16_t*>src, dest, shape, weights, black_border, parallel)
  elif data.dtype in (np.uint32, np.int32):
    _edtsq_labels_typed[uint32_t](<uint32_t*>src, dest, shape, weights, black_border, parallel)
  elif data.dtype in (np.uint64, np.int64):
    _edtsq_labels_typed[uint64_t](<uint64_t*>src, dest, shape, weights, black_border, parallel)
  elif data.dtype == np.float32:
    _edtsq_labels_typed[float](<float*>src, dest, shape, weights, black_border, parallel)
  elif data.dtype == np.float64:
    _edtsq_labels_typed[double](<double*>src, dest, shape, weights, black_border, parallel)
  else:
    raise TypeError(f"Data type not supported: {data.dtype}")

  return output

def edt1d(data, anisotropy=1.0, native_bool black_border=False):
  result = edt1dsq(data, anisotropy, black_border)
  return np.sqrt(result, result)

def edt1dsq(data, anisotropy=1.0, native_bool black_border=False):
  cdef uint8_t[:] arr_memview8
  cdef uint16_t[:] arr_memview16
  cdef uint32_t[:] arr_memview32
  cdef uint64_t[:] arr_memview64
  cdef float[:] arr_memviewfloat
  cdef double[:] arr_memviewdouble

  cdef int64_t voxels = data.size
  cdef np.ndarray[float, ndim=1] output = np.zeros( (voxels,), dtype=np.float32 )
  cdef float[:] outputview = output

  if data.dtype in (np.uint8, np.int8):
    arr_memview8 = data.astype(np.uint8)
    squared_edt_1d_multi_seg[uint8_t](
      <uint8_t*>&arr_memview8[0],
      &outputview[0],
      data.size,
      1,
      anisotropy,
      black_border
    )
  elif data.dtype in (np.uint16, np.int16):
    arr_memview16 = data.astype(np.uint16)
    squared_edt_1d_multi_seg[uint16_t](
      <uint16_t*>&arr_memview16[0],
      &outputview[0],
      data.size,
      1,
      anisotropy,
      black_border
    )
  elif data.dtype in (np.uint32, np.int32):
    arr_memview32 = data.astype(np.uint32)
    squared_edt_1d_multi_seg[uint32_t](
      <uint32_t*>&arr_memview32[0],
      &outputview[0],
      data.size,
      1,
      anisotropy,
      black_border
    )
  elif data.dtype in (np.uint64, np.int64):
    arr_memview64 = data.astype(np.uint64)
    squared_edt_1d_multi_seg[uint64_t](
      <uint64_t*>&arr_memview64[0],
      &outputview[0],
      data.size,
      1,
      anisotropy,
      black_border
    )
  elif data.dtype == np.float32:
    arr_memviewfloat = data
    squared_edt_1d_multi_seg[float](
      <float*>&arr_memviewfloat[0],
      &outputview[0],
      data.size,
      1,
      anisotropy,
      black_border
    )
  elif data.dtype == np.float64:
    arr_memviewdouble = data
    squared_edt_1d_multi_seg[double](
      <double*>&arr_memviewdouble[0],
      &outputview[0],
      data.size,
      1,
      anisotropy,
      black_border
    )
  elif data.dtype == bool:
    arr_memview8 = data.astype(np.uint8)
    squared_edt_1d_multi_seg[native_bool](
      <native_bool*>&arr_memview8[0],
      &outputview[0],
      data.size,
      1,
      anisotropy,
      black_border
    )
  
  return output

def edt2d(
  data, anisotropy=(1.0, 1.0), 
  native_bool black_border=False,
  parallel=1, voxel_graph=None,
  float wall_distance=1.0
):
  result = edt2dsq(data, anisotropy, black_border, parallel, voxel_graph, wall_distance)
  return np.sqrt(result, result)

def edt2dsq(
  data, anisotropy=(1.0, 1.0), 
  native_bool black_border=False,
  parallel=1, voxel_graph=None,
  float wall_distance=1.0
):
  if voxel_graph is not None:
    return __edt2dsq_voxel_graph(
      data, voxel_graph, anisotropy, black_border, parallel, wall_distance
    )
  return __edt2dsq(data, anisotropy, black_border, parallel)

def __edt2dsq(
  data, anisotropy=(1.0, 1.0), 
  native_bool black_border=False,
  parallel=1
):
  cdef uint8_t[:,:] arr_memview8
  cdef uint16_t[:,:] arr_memview16
  cdef uint32_t[:,:] arr_memview32
  cdef uint64_t[:,:] arr_memview64
  cdef float[:,:] arr_memviewfloat
  cdef double[:,:] arr_memviewdouble
  cdef native_bool[:,:] arr_memviewbool

  cdef int64_t sx = data.shape[1] # C: rows
  cdef int64_t sy = data.shape[0] # C: cols
  cdef float ax = anisotropy[1]
  cdef float ay = anisotropy[0]

  order = 'C'
  if data.flags.f_contiguous:
    sx = data.shape[0] # F: cols
    sy = data.shape[1] # F: rows
    ax = anisotropy[0]
    ay = anisotropy[1]
    order = 'F'

  cdef int64_t voxels = sx * sy
  cdef np.ndarray[float, ndim=1] output = np.zeros( (voxels,), dtype=np.float32 )
  cdef float[:] outputview = output

  if data.dtype in (np.uint8, np.int8):
    arr_memview8 = data.astype(np.uint8)
    _edt2dsq[uint8_t](
      <uint8_t*>&arr_memview8[0,0],
      sx, sy,
      ax, ay,
      black_border, parallel,
      &outputview[0]
    )
  elif data.dtype in (np.uint16, np.int16):
    arr_memview16 = data.astype(np.uint16)
    _edt2dsq[uint16_t](
      <uint16_t*>&arr_memview16[0,0],
      sx, sy,
      ax, ay,
      black_border, parallel,
      &outputview[0]      
    )
  elif data.dtype in (np.uint32, np.int32):
    arr_memview32 = data.astype(np.uint32)
    _edt2dsq[uint32_t](
      <uint32_t*>&arr_memview32[0,0],
      sx, sy,
      ax, ay,
      black_border, parallel,
      &outputview[0]      
    )
  elif data.dtype in (np.uint64, np.int64):
    arr_memview64 = data.astype(np.uint64)
    _edt2dsq[uint64_t](
      <uint64_t*>&arr_memview64[0,0],
      sx, sy,
      ax, ay,
      black_border, parallel,
      &outputview[0]      
    )
  elif data.dtype == np.float32:
    arr_memviewfloat = data
    _edt2dsq[float](
      <float*>&arr_memviewfloat[0,0],
      sx, sy,
      ax, ay,
      black_border, parallel,
      &outputview[0]      
    )
  elif data.dtype == np.float64:
    arr_memviewdouble = data
    _edt2dsq[double](
      <double*>&arr_memviewdouble[0,0],
      sx, sy,
      ax, ay,
      black_border, parallel,
      &outputview[0]      
    )
  elif data.dtype == bool:
    arr_memview8 = data.view(np.uint8)
    _edt2dsq[native_bool](
      <native_bool*>&arr_memview8[0,0],
      sx, sy,
      ax, ay,
      black_border, parallel,
      &outputview[0]      
    )

  return output.reshape(data.shape, order=order)

def __edt2dsq_voxel_graph(
    data, voxel_graph, anisotropy=(1.0, 1.0), 
    native_bool black_border=False,
  int parallel=1, float wall_distance=1.0
):
  cdef uint8_t[:,:] arr_memview8
  cdef uint16_t[:,:] arr_memview16
  cdef uint32_t[:,:] arr_memview32
  cdef uint64_t[:,:] arr_memview64
  cdef float[:,:] arr_memviewfloat
  cdef double[:,:] arr_memviewdouble
  cdef native_bool[:,:] arr_memviewbool

  cdef uint8_t[:,:] graph_memview8
  if voxel_graph.dtype in (np.uint8, np.int8):
    graph_memview8 = voxel_graph.view(np.uint8)
  else:
    graph_memview8 = voxel_graph.astype(np.uint8) # we only need first 6 bits

  cdef int64_t sx = data.shape[1] # C: rows
  cdef int64_t sy = data.shape[0] # C: cols
  cdef float ax = anisotropy[1]
  cdef float ay = anisotropy[0]
  order = 'C'

  if data.flags.f_contiguous:
    sx = data.shape[0] # F: cols
    sy = data.shape[1] # F: rows
    ax = anisotropy[0]
    ay = anisotropy[1]
    order = 'F'

  cdef int64_t voxels = sx * sy
  cdef np.ndarray[float, ndim=1] output = np.zeros( (voxels,), dtype=np.float32 )
  cdef float[:] outputview = output

  if data.dtype in (np.uint8, np.int8):
    arr_memview8 = data.astype(np.uint8)
    _edt2dsq_voxel_graph[uint8_t,uint8_t](
      <uint8_t*>&arr_memview8[0,0],
      <uint8_t*>&graph_memview8[0,0],
      sx, sy,
      ax, ay,
      black_border,
      &outputview[0], parallel, wall_distance
    )
  elif data.dtype in (np.uint16, np.int16):
    arr_memview16 = data.astype(np.uint16)
    _edt2dsq_voxel_graph[uint16_t,uint8_t](
      <uint16_t*>&arr_memview16[0,0],
      <uint8_t*>&graph_memview8[0,0],
      sx, sy,
      ax, ay,
      black_border,
      &outputview[0], parallel, wall_distance
    )
  elif data.dtype in (np.uint32, np.int32):
    arr_memview32 = data.astype(np.uint32)
    _edt2dsq_voxel_graph[uint32_t,uint8_t](
      <uint32_t*>&arr_memview32[0,0],
      <uint8_t*>&graph_memview8[0,0],
      sx, sy,
      ax, ay,
      black_border,
      &outputview[0], parallel, wall_distance
    )
  elif data.dtype in (np.uint64, np.int64):
    arr_memview64 = data.astype(np.uint64)
    _edt2dsq_voxel_graph[uint64_t,uint8_t](
      <uint64_t*>&arr_memview64[0,0],
      <uint8_t*>&graph_memview8[0,0],
      sx, sy,
      ax, ay,
      black_border,
      &outputview[0], parallel, wall_distance
    )
  elif data.dtype == np.float32:
    arr_memviewfloat = data
    _edt2dsq_voxel_graph[float,uint8_t](
      <float*>&arr_memviewfloat[0,0],
      <uint8_t*>&graph_memview8[0,0],
      sx, sy,
      ax, ay,
      black_border,
      &outputview[0], parallel, wall_distance
    )
  elif data.dtype == np.float64:
    arr_memviewdouble = data
    _edt2dsq_voxel_graph[double,uint8_t](
      <double*>&arr_memviewdouble[0,0],
      <uint8_t*>&graph_memview8[0,0],
      sx, sy,
      ax, ay,
      black_border,
      &outputview[0], parallel, wall_distance
    )
  elif data.dtype == bool:
    arr_memview8 = data.view(np.uint8)
    _edt2dsq_voxel_graph[native_bool,uint8_t](
      <native_bool*>&arr_memview8[0,0],
      <uint8_t*>&graph_memview8[0,0],
      sx, sy,
      ax, ay,
      black_border,
      &outputview[0], parallel, wall_distance
    )

  return output.reshape( data.shape, order=order)

def edt3d(
  data, anisotropy=(1.0, 1.0, 1.0), 
  native_bool black_border=False,
  parallel=1, voxel_graph=None,
  float wall_distance=1.0
):
  result = edt3dsq(data, anisotropy, black_border, parallel, voxel_graph, wall_distance)
  return np.sqrt(result, result)

def edt3dsq(
  data, anisotropy=(1.0, 1.0, 1.0), 
  native_bool black_border=False,
  int parallel=1, voxel_graph=None,
  float wall_distance=1.0
):
  if voxel_graph is not None:
    return __edt3dsq_voxel_graph(
      data, voxel_graph, anisotropy, black_border, parallel, wall_distance
    )
  return __edt3dsq(data, anisotropy, black_border, parallel)

def __edt3dsq(
  data, anisotropy=(1.0, 1.0, 1.0), 
  native_bool black_border=False,
  int parallel=1
):
  cdef uint8_t[:,:,:] arr_memview8
  cdef uint16_t[:,:,:] arr_memview16
  cdef uint32_t[:,:,:] arr_memview32
  cdef uint64_t[:,:,:] arr_memview64
  cdef float[:,:,:] arr_memviewfloat
  cdef double[:,:,:] arr_memviewdouble

  cdef int64_t sx = data.shape[2]
  cdef int64_t sy = data.shape[1]
  cdef int64_t sz = data.shape[0]
  cdef float ax = anisotropy[2]
  cdef float ay = anisotropy[1]
  cdef float az = anisotropy[0]

  order = 'C'
  if data.flags.f_contiguous:
    sx, sy, sz = sz, sy, sx
    ax = anisotropy[0]
    ay = anisotropy[1]
    az = anisotropy[2]
    order = 'F'

  cdef int64_t voxels = sx * sy * sz
  cdef np.ndarray[float, ndim=1] output = np.zeros( (voxels,), dtype=np.float32 )
  cdef float[:] outputview = output

  if data.dtype in (np.uint8, np.int8):
    arr_memview8 = data.astype(np.uint8)
    _edt3dsq[uint8_t](
      <uint8_t*>&arr_memview8[0,0,0],
      sx, sy, sz,
      ax, ay, az,
      black_border, parallel,
      <float*>&outputview[0]
    )
  elif data.dtype in (np.uint16, np.int16):
    arr_memview16 = data.astype(np.uint16)
    _edt3dsq[uint16_t](
      <uint16_t*>&arr_memview16[0,0,0],
      sx, sy, sz,
      ax, ay, az,
      black_border, parallel,
      <float*>&outputview[0]
    )
  elif data.dtype in (np.uint32, np.int32):
    arr_memview32 = data.astype(np.uint32)
    _edt3dsq[uint32_t](
      <uint32_t*>&arr_memview32[0,0,0],
      sx, sy, sz,
      ax, ay, az,
      black_border, parallel,
      <float*>&outputview[0]
    )
  elif data.dtype in (np.uint64, np.int64):
    arr_memview64 = data.astype(np.uint64)
    _edt3dsq[uint64_t](
      <uint64_t*>&arr_memview64[0,0,0],
      sx, sy, sz,
      ax, ay, az,
      black_border, parallel,
      <float*>&outputview[0]
    )
  elif data.dtype == np.float32:
    arr_memviewfloat = data
    _edt3dsq[float](
      <float*>&arr_memviewfloat[0,0,0],
      sx, sy, sz,
      ax, ay, az,
      black_border, parallel,
      <float*>&outputview[0]
    )
  elif data.dtype == np.float64:
    arr_memviewdouble = data
    _edt3dsq[double](
      <double*>&arr_memviewdouble[0,0,0],
      sx, sy, sz,
      ax, ay, az,
      black_border, parallel,
      <float*>&outputview[0]
    )
  elif data.dtype == bool:
    arr_memview8 = data.view(np.uint8)
    _edt3dsq[native_bool](
      <native_bool*>&arr_memview8[0,0,0],
      sx, sy, sz,
      ax, ay, az,
      black_border, parallel,
      <float*>&outputview[0]
    )

  return output.reshape( data.shape, order=order)

def __edt3dsq_voxel_graph(
    data, voxel_graph, 
    anisotropy=(1.0, 1.0, 1.0), 
    native_bool black_border=False,
  int parallel=1, float wall_distance=1.0
):
  cdef uint8_t[:,:,:] arr_memview8
  cdef uint16_t[:,:,:] arr_memview16
  cdef uint32_t[:,:,:] arr_memview32
  cdef uint64_t[:,:,:] arr_memview64
  cdef float[:,:,:] arr_memviewfloat
  cdef double[:,:,:] arr_memviewdouble

  cdef uint8_t[:,:,:] graph_memview8
  if voxel_graph.dtype in (np.uint8, np.int8):
    graph_memview8 = voxel_graph.view(np.uint8)
  else:
    graph_memview8 = voxel_graph.astype(np.uint8) # we only need first 6 bits

  cdef int64_t sx = data.shape[2]
  cdef int64_t sy = data.shape[1]
  cdef int64_t sz = data.shape[0]
  cdef float ax = anisotropy[2]
  cdef float ay = anisotropy[1]
  cdef float az = anisotropy[0]
  order = 'C'

  if data.flags.f_contiguous:
    sx, sy, sz = sz, sy, sx
    ax = anisotropy[0]
    ay = anisotropy[1]
    az = anisotropy[2]
    order = 'F'

  cdef int64_t voxels = sx * sy * sz
  cdef np.ndarray[float, ndim=1] output = np.zeros( (voxels,), dtype=np.float32 )
  cdef float[:] outputview = output

  if data.dtype in (np.uint8, np.int8):
    arr_memview8 = data.astype(np.uint8)
    _edt3dsq_voxel_graph[uint8_t,uint8_t](
      <uint8_t*>&arr_memview8[0,0,0],
      <uint8_t*>&graph_memview8[0,0,0],
      sx, sy, sz,
      ax, ay, az,
      black_border,
      <float*>&outputview[0], parallel, wall_distance
    )
  elif data.dtype in (np.uint16, np.int16):
    arr_memview16 = data.astype(np.uint16)
    _edt3dsq_voxel_graph[uint16_t,uint8_t](
      <uint16_t*>&arr_memview16[0,0,0], 
      <uint8_t*>&graph_memview8[0,0,0],
      sx, sy, sz,
      ax, ay, az,
      black_border,
      <float*>&outputview[0], parallel, wall_distance
    )
  elif data.dtype in (np.uint32, np.int32):
    arr_memview32 = data.astype(np.uint32)
    _edt3dsq_voxel_graph[uint32_t,uint8_t](
      <uint32_t*>&arr_memview32[0,0,0],
      <uint8_t*>&graph_memview8[0,0,0],
      sx, sy, sz,
      ax, ay, az,
      black_border,
      <float*>&outputview[0], parallel, wall_distance
    )
  elif data.dtype in (np.uint64, np.int64):
    arr_memview64 = data.astype(np.uint64)
    _edt3dsq_voxel_graph[uint64_t,uint8_t](
      <uint64_t*>&arr_memview64[0,0,0],
      <uint8_t*>&graph_memview8[0,0,0],
      sx, sy, sz,
      ax, ay, az,
      black_border,
      <float*>&outputview[0], parallel, wall_distance
    )
  elif data.dtype == np.float32:
    arr_memviewfloat = data
    _edt3dsq_voxel_graph[float,uint8_t](
      <float*>&arr_memviewfloat[0,0,0],
      <uint8_t*>&graph_memview8[0,0,0],
      sx, sy, sz,
      ax, ay, az,
      black_border,
      <float*>&outputview[0], parallel, wall_distance
    )
  elif data.dtype == np.float64:
    arr_memviewdouble = data
    _edt3dsq_voxel_graph[double,uint8_t](
      <double*>&arr_memviewdouble[0,0,0],
      <uint8_t*>&graph_memview8[0,0,0],
      sx, sy, sz,
      ax, ay, az,
      black_border,
      <float*>&outputview[0], parallel, wall_distance
    )
  elif data.dtype == bool:
    arr_memview8 = data.view(np.uint8)
    _edt3dsq_voxel_graph[native_bool,uint8_t](
      <native_bool*>&arr_memview8[0,0,0],
      <uint8_t*>&graph_memview8[0,0,0],
      sx, sy, sz,
      ax, ay, az,
      black_border,
      <float*>&outputview[0], parallel, wall_distance
    )

  return output.reshape(data.shape, order=order)


## These below functions are concerned with fast rendering
## of a densely labeled image into a series of binary images.

# from https://github.com/seung-lab/fastremap/blob/master/fastremap.pyx
def reshape(arr, shape, order=None):
  """
  If the array is contiguous, attempt an in place reshape
  rather than potentially making a copy.
  Required:
    arr: The input numpy array.
    shape: The desired shape (must be the same size as arr)
  Optional: 
    order: 'C', 'F', or None (determine automatically)
  Returns: reshaped array
  """
  if order is None:
    if arr.flags['F_CONTIGUOUS']:
      order = 'F'
    elif arr.flags['C_CONTIGUOUS']:
      order = 'C'
    else:
      return arr.reshape(shape)

  cdef int nbytes = np.dtype(arr.dtype).itemsize

  if order == 'C':
    strides = [ reduce(operator.mul, shape[i:]) * nbytes for i in range(1, len(shape)) ]
    strides += [ nbytes ]
    return np.lib.stride_tricks.as_strided(arr, shape=shape, strides=strides)
  else:
    strides = [ reduce(operator.mul, shape[:i]) * nbytes for i in range(1, len(shape)) ]
    strides = [ nbytes ] + strides
    return np.lib.stride_tricks.as_strided(arr, shape=shape, strides=strides)

# from https://github.com/seung-lab/connected-components-3d/blob/master/cc3d.pyx
def runs(labels):
  """
  runs(labels)

  Returns a dictionary describing where each label is located.
  Use this data in conjunction with render and erase.
  """
  return _runs(reshape(labels, (labels.size,)))

def _runs(
    np.ndarray[NUMBER, ndim=1, cast=True] labels
  ):
  return extract_runs(<NUMBER*>&labels[0], <int64_t>labels.size)

def draw(
  label, 
  vector[cpp_pair[int64_t, int64_t]] runs,
  image
):
  """
  draw(label, runs, image)

  Draws label onto the provided image according to 
  runs.
  """
  return _draw(label, runs, reshape(image, (image.size,)))

def _draw( 
  label, 
  vector[cpp_pair[int64_t, int64_t]] runs,
  np.ndarray[NUMBER, ndim=1, cast=True] image
):
  set_run_voxels(<NUMBER>label, runs, <NUMBER*>&image[0], <int64_t>image.size)
  return image

def transfer(
  vector[cpp_pair[int64_t, int64_t]] runs,
  src, dest
):
  """
  transfer(runs, src, dest)

  Transfers labels from source to destination image 
  according to runs.
  """
  return _transfer(runs, reshape(src, (src.size,)), reshape(dest, (dest.size,)))

def _transfer( 
  vector[cpp_pair[int64_t, int64_t]] runs,
  np.ndarray[floating, ndim=1, cast=True] src,
  np.ndarray[floating, ndim=1, cast=True] dest,
):
  assert src.size == dest.size
  transfer_run_voxels(runs, <floating*>&src[0], <floating*>&dest[0], src.size)
  return dest

def erase( 
  vector[cpp_pair[int64_t, int64_t]] runs, 
  image
):
  """
  erase(runs, image)

  Erases (sets to 0) part of the provided image according to 
  runs.
  """
  return draw(0, runs, image)

@cython.binding(True)
def each(labels, dt, in_place=False):
  """
  Returns an iterator that extracts each label's distance transform.
  labels is the original labels the distance transform was calculated from.
  dt is the distance transform.

  in_place: much faster but the resulting image will be read-only

  Example:
  for label, img in cc3d.each(labels, dt, in_place=False):
    process(img)

  Returns: iterator
  """
  all_runs = runs(labels)
  order = 'F' if labels.flags.f_contiguous else 'C'
  dtype = np.float32

  class ImageIterator():
    def __len__(self):
      return len(all_runs) - int(0 in all_runs)
    def __iter__(self):
      for key, rns in all_runs.items():
        if key == 0:
          continue
        img = np.zeros(labels.shape, dtype=dtype, order=order)
        transfer(rns, dt, img)
        yield (key, img)

  class InPlaceImageIterator(ImageIterator):
    def __iter__(self):
      img = np.zeros(labels.shape, dtype=dtype, order=order)
      for key, rns in all_runs.items():
        if key == 0:
          continue
        transfer(rns, dt, img)
        img.setflags(write=0)
        yield (key, img)
        img.setflags(write=1)
        erase(rns, img)

  if in_place:
    return InPlaceImageIterator()
  return ImageIterator()
