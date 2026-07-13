# cython: language_level=3
"""
Cython binding for the C++ multi-label Euclidean Distance
Transform library by William Silversmith based on the 
algorithms of Meijister et al (2002) Felzenzwalb et al. (2012) 
and Saito et al. (1994).

Given a 1d, 2d, or 3d volume of labels, compute the Euclidean
Distance Transform such that label boundaries are marked as
distance 1 and 0 is always 0.

Key methods: 
  edt, edtsq
  edt1d,   edt2d,   edt3d,
  edt1dsq, edt2dsq, edt3dsq
  expand_labels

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
    native_bool black_border, float* workspace
  ) nogil 
  cdef float* _edt3dsq_voxel_graph[T,GRAPH_TYPE](
    T* labels, GRAPH_TYPE* graph,
    int64_t sx, int64_t sy, int64_t sz, 
    float wx, float wy, float wz,
    native_bool black_border, float* workspace
  ) nogil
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

cdef extern from "edt_expand.hpp" namespace "nd":
  # Release per-thread expand_labels workspace buffers (calling thread only)
  cdef void _nd_clear_expand_cache "nd::clear_expand_cache"() nogil

  # Fused expand_labels (orchestration in C++)
  cdef void expand_labels_fused[T](
    const T* data,
    uint32_t* labels_out,
    const size_t* shape,
    const float* anisotropy,
    size_t dims,
    native_bool black_border,
    int parallel
  ) nogil

  cdef void expand_labels_features_fused[T, INDEX](
    const T* data,
    uint32_t* labels_out,
    INDEX* features_out,
    const size_t* shape,
    const float* anisotropy,
    size_t dims,
    native_bool black_border,
    int parallel
  ) nogil

def nvl(val, default_val):
  if val is None:
    return default_val
  return val

def _expand_check_dims(nd):
  if nd == 0:
    raise ValueError("expand_labels requires at least 1 dimension (got a 0-dimensional scalar).")
  if nd > 32:
    raise ValueError(f"expand_labels supports at most 32 dimensions, got {nd}.")

def _expand_prepare_array(arr, dtype):
  """Return (contiguous_array, is_fortran).

  Preserves F-contiguous layout to avoid an unnecessary copy.
  Checks C-contiguous first so arrays that satisfy both (e.g. 1D or
  size-1 dimensions) take the cheaper C path.
  """
  if arr.flags.c_contiguous:
    return np.ascontiguousarray(arr, dtype=dtype), False
  if arr.flags.f_contiguous:
    return np.asfortranarray(arr, dtype=dtype), True
  # Non-contiguous: force C-order copy
  return np.ascontiguousarray(arr, dtype=dtype), False

def _expand_normalize_anisotropy(anisotropy, nd):
  """Return anisotropy as a float tuple of length nd.

  None -> isotropic (1.0,)*nd; scalar -> replicated; sequence -> validated.
  Each value must be positive and finite, with a finite float32 square
  (the kernels compute squared distances in float32).
  """
  if anisotropy is None:
    return (1.0,) * nd
  if hasattr(anisotropy, '__len__'):
    anis = tuple(float(a) for a in anisotropy)
  else:
    anis = (float(anisotropy),) * nd
  if len(anis) != nd:
    raise ValueError(f"anisotropy must have {nd} elements, got {len(anis)}")
  for w in anis:
    # Kernels square the anisotropy in float32: reject squares that
    # overflow (> ~3.4e38, float32 max) or flush to subnormal/zero
    # (< ~1.2e-38, float32 min normal), either of which degenerates
    # the distance field.
    if not (w > 0.0 and 1.2e-38 < w * w < 3.4e38):
      raise ValueError(
        f"anisotropy values must be positive with a finite, non-vanishing "
        f"float32 square (roughly 1.1e-19 to 1.8e19); got {w}")
  return anis

def _expand_check_labels(arr):
  """Reject label values that cannot round-trip through uint32."""
  kind = arr.dtype.kind
  if kind == 'f':
    raise ValueError(
      "expand_labels requires an integer or boolean label array; "
      "cast explicitly first (e.g. arr.astype(np.uint32)).")
  if arr.size == 0 or kind not in 'iu':
    return
  if kind == 'i' and int(arr.min()) < 0:
    raise ValueError(
      "expand_labels requires non-negative labels (stored as uint32).")
  if arr.dtype.itemsize == 8 and int(arr.max()) > 0xFFFFFFFF:
    raise ValueError(
      "label values exceed the uint32 range (labels are stored as uint32).")

def _expand_resolve_parallel(parallel):
  """Cap parallel thread count to cpu_count; 0 or negative means use all CPUs."""
  if parallel <= 0:
    return multiprocessing.cpu_count()
  return max(1, min(parallel, multiprocessing.cpu_count()))

def clear_expand_cache():
  """Release the calling thread's expand_labels workspace buffers.

  ``expand_labels`` keeps a thread-local cache of intermediate buffers
  so repeated calls avoid reallocation. The cache is freed automatically
  when the thread exits; call this to return the memory earlier.
  """
  _nd_clear_expand_cache()

@cython.binding(True)
def expand_labels(data, anisotropy=None, black_border=False, int parallel=1, return_features=False):
  """Expand nonzero labels to zeros by nearest-neighbor in Euclidean metric (ND).

  Parameters
  ----------
  data : ndarray
    Integer or boolean array; nonzero elements are seeds whose values are
    the labels. Values must be non-negative and fit in uint32.
  anisotropy : float or sequence of float, optional
    Per-axis voxel size (default 1.0 for all axes); must be positive
    and finite.
  black_border : bool, optional
    Treat image edges as background (default False).
  parallel : int, optional
    Number of threads; if <= 0, uses cpu_count().
  return_features : bool, optional
    If True, also return the feature (nearest-seed linear index) array.

  Returns
  -------
  labels : ndarray, dtype=uint32
    Expanded labels, same shape as input.
  features : ndarray, optional
    If return_features=True, the nearest-seed linear indices. With
    black_border=True, feature indices are meaningful only for voxels
    whose output label is nonzero (they then reference a seed carrying
    exactly that label); background voxels' features may reference
    non-seed positions.
  """
  cdef int nd
  cdef size_t total
  cdef size_t* cshape
  cdef float* canis
  cdef const uint32_t* data_p
  cdef uint32_t* lout_p
  cdef uint32_t* feat_u32_p
  cdef size_t* feat_sz_p
  cdef bint use_u32_feat
  cdef bint is_fortran
  cdef native_bool bb
  cdef np.ndarray[np.uint32_t, ndim=1] labels_out
  cdef np.ndarray[np.uint32_t, ndim=1] feat_u32
  cdef np.ndarray feat_sz
  cdef int i

  arr = np.asarray(data)
  _expand_check_dims(arr.ndim)
  _expand_check_labels(arr)
  if arr.dtype == np.int32:
    # Same width -- reinterpret without copy; label values are non-negative so
    # bit patterns are identical to the uint32 representation.
    arr, is_fortran = _expand_prepare_array(arr, np.int32)
    arr = arr.view(np.uint32)
  else:
    arr, is_fortran = _expand_prepare_array(arr, np.uint32)
  nd = arr.ndim

  anis = _expand_normalize_anisotropy(anisotropy, nd)

  # For F-contiguous arrays, reverse shape and anisotropy so C++ sees a
  # C-order array of reversed shape -- same memory, no copy.
  cpp_shape = arr.shape[::-1] if is_fortran else arr.shape
  cpp_anis  = anis[::-1] if is_fortran else anis

  parallel = _expand_resolve_parallel(parallel)

  bb = black_border

  cshape_arr = np.empty(nd, dtype=np.uintp)
  canis_arr = np.empty(nd, dtype=np.float32)
  cshape = <size_t*> np.PyArray_DATA(cshape_arr)
  canis = <float*> np.PyArray_DATA(canis_arr)

  total = 1
  for i in range(nd):
    cshape[i] = <size_t>cpp_shape[i]
    canis[i] = <float>cpp_anis[i]
    total *= cshape[i]

  labels_out = np.empty((total,), dtype=np.uint32)
  lout_p = <uint32_t*> np.PyArray_DATA(labels_out)
  data_p = <const uint32_t*> np.PyArray_DATA(arr)

  if return_features:
    use_u32_feat = (total < (<size_t>1 << 32))
    if use_u32_feat:
      feat_u32 = np.empty((total,), dtype=np.uint32)
      feat_u32_p = <uint32_t*> np.PyArray_DATA(feat_u32)
      with nogil:
        expand_labels_features_fused[uint32_t, uint32_t](
          data_p, lout_p, feat_u32_p,
          cshape, canis, <size_t>nd, bb, parallel)
    else:
      feat_sz = np.empty((total,), dtype=np.uintp)
      feat_sz_p = <size_t*> np.PyArray_DATA(feat_sz)
      with nogil:
        expand_labels_features_fused[uint32_t, size_t](
          data_p, lout_p, feat_sz_p,
          cshape, canis, <size_t>nd, bb, parallel)
  else:
    with nogil:
      expand_labels_fused[uint32_t](
        data_p, lout_p, cshape, canis, <size_t>nd, bb, parallel)

  if return_features:
    if is_fortran:
      # C++ returned flat buffer offsets in cpp_shape (reversed) space.
      # Convert to C-order linear indices in the original arr.shape so the
      # caller gets consistent indices regardless of input memory order.
      if use_u32_feat:
        feat_raw = feat_u32
      else:
        feat_raw = feat_sz
      coords = np.unravel_index(feat_raw.reshape(cpp_shape), cpp_shape)
      feat_dtype = np.uint32 if use_u32_feat else np.uintp
      feat_conv = np.ravel_multi_index(coords[::-1], tuple(arr.shape)).astype(feat_dtype)
      return labels_out.reshape(cpp_shape).T, feat_conv.T
    if use_u32_feat:
      return labels_out.reshape(arr.shape), feat_u32.reshape(arr.shape)
    return labels_out.reshape(arr.shape), feat_sz.reshape(arr.shape)
  return labels_out.reshape(cpp_shape).T if is_fortran else labels_out.reshape(arr.shape)

@cython.binding(True)
def sdf(
  data, anisotropy=None, black_border=False,
  int parallel = 1, voxel_graph=None, order=None
):
  """
  Computes the anisotropic Signed Distance Function (SDF) using the Euclidean
  Distance Transform (EDT) of up to 3D numpy arrays. The SDF is the same as the
  EDT except that the background (zero) color is also processed and assigned a 
  negative distance.

  Supported Data Types:
    (u)int8, (u)int16, (u)int32, (u)int64, 
     float32, float64, and boolean

  Required:
    data: a 1d, 2d, or 3d numpy array with a supported data type.
  Optional:
    anisotropy:
      1D: scalar (default: 1.0)
      2D: (x, y) (default: (1.0, 1.0) )
      3D: (x, y, z) (default: (1.0, 1.0, 1.0) )
    black_border: (boolean) if true, consider the edge of the
      image to be surrounded by zeros.
    parallel: number of threads to use (only applies to 2D and 3D)
    order: no longer functional, for backwards compatibility
  Returns: SDF of data
  """
  def fn(labels):
    return edt(
      labels,
      anisotropy=anisotropy,
      black_border=black_border,
      parallel=parallel,
      voxel_graph=voxel_graph,
    )
  dt = fn(data)
  dt -= fn(data == 0)
  return dt

@cython.binding(True)
def sdfsq(
  data, anisotropy=None, black_border=False,
  int parallel = 1, voxel_graph=None
):
  """
  sdfsq(data, anisotropy=None, black_border=False, order="K", parallel=1)

  Computes the squared anisotropic Signed Distance Function (SDF) using the Euclidean
  Distance Transform (EDT) of up to 3D numpy arrays. The SDF is the same as the
  EDT except that the background (zero) color is also processed and assigned a 
  negative distance.

  data is assumed to be memory contiguous in either C (XYZ) or Fortran (ZYX) order. 
  The algorithm works both ways, however you'll want to reverse the order of the
  anisotropic arguments for Fortran order.

  Supported Data Types:
    (u)int8, (u)int16, (u)int32, (u)int64, 
     float32, float64, and boolean

  Required:
    data: a 1d, 2d, or 3d numpy array with a supported data type.
  Optional:
    anisotropy:
      1D: scalar (default: 1.0)
      2D: (x, y) (default: (1.0, 1.0) )
      3D: (x, y, z) (default: (1.0, 1.0, 1.0) )
    black_border: (boolean) if true, consider the edge of the
      image to be surrounded by zeros.
    parallel: number of threads to use (only applies to 2D and 3D)

  Returns: squared SDF of data
  """
  def fn(labels):
    return edtsq(
      labels,
      anisotropy=anisotropy,
      black_border=black_border,
      parallel=parallel,
      voxel_graph=voxel_graph,
    )
  return fn(data) - fn(data == 0)

@cython.binding(True)
def edt(
  data, anisotropy=None, black_border=False, 
  int parallel=1, voxel_graph=None, order=None,
):
  """
  Computes the anisotropic Euclidean Distance Transform (EDT) of 1D, 2D, or 3D numpy arrays.

  data is assumed to be memory contiguous in either C (XYZ) or Fortran (ZYX) order. 
  The algorithm works both ways, however you'll want to reverse the order of the
  anisotropic arguments for Fortran order.

  Supported Data Types:
    (u)int8, (u)int16, (u)int32, (u)int64, 
     float32, float64, and boolean

  Required:
    data: a 1d, 2d, or 3d numpy array with a supported data type.
  Optional:
    anisotropy:
      1D: scalar (default: 1.0)
      2D: (x, y) (default: (1.0, 1.0) )
      3D: (x, y, z) (default: (1.0, 1.0, 1.0) )
    black_border: (boolean) if true, consider the edge of the
      image to be surrounded by zeros.
    parallel: number of threads to use (only applies to 2D and 3D)
    voxel_graph: A numpy array where each voxel contains a  bitfield that 
      represents a directed graph of the allowed directions for transit 
      between voxels. If a connection is allowed, the respective direction 
      is set to 1 else it set to 0.

      See https://github.com/seung-lab/connected-components-3d/blob/master/cc3d.pyx#L743-L783
      for details.
    order: no longer functional, for backwards compatibility

  Returns: EDT of data
  """
  dt = edtsq(data, anisotropy, black_border, parallel, voxel_graph)
  return np.sqrt(dt,dt)

@cython.binding(True)
def edtsq(
  data, anisotropy=None, native_bool black_border=False, 
  int parallel=1, voxel_graph=None, order=None,
):
  """
  Computes the squared anisotropic Euclidean Distance Transform (EDT) of 1D, 2D, or 3D numpy arrays.

  Squaring allows for omitting an sqrt operation, so may be faster if your use case allows for it.

  data is assumed to be memory contiguous in either C (XYZ) or Fortran (ZYX) order. 
  The algorithm works both ways, however you'll want to reverse the order of the
  anisotropic arguments for Fortran order.

  Supported Data Types:
    (u)int8, (u)int16, (u)int32, (u)int64, 
     float32, float64, and boolean

  Required:
    data: a 1d, 2d, or 3d numpy array with a supported data type.
  Optional:
    anisotropy:
      1D: scalar (default: 1.0)
      2D: (x, y) (default: (1.0, 1.0) )
      3D: (x, y, z) (default: (1.0, 1.0, 1.0) )
    black_border: (boolean) if true, consider the edge of the
      image to be surrounded by zeros.
    parallel: number of threads to use (only applies to 2D and 3D)
    order: no longer functional, for backwards compatibility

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

  if voxel_graph is not None and dims not in (2,3):
    raise TypeError("Voxel connectivity graph is only supported for 2D and 3D. Got {}.".format(dims))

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
    return edt2dsq(data, anisotropy, black_border, parallel=parallel, voxel_graph=voxel_graph)
  elif dims == 3:
    anisotropy = nvl(anisotropy, (1.0, 1.0, 1.0))
    return edt3dsq(data, anisotropy, black_border, parallel=parallel, voxel_graph=voxel_graph)
  else:
    raise TypeError("Multi-Label EDT library only supports up to 3 dimensions got {}.".format(dims))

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
  parallel=1, voxel_graph=None
):
  result = edt2dsq(data, anisotropy, black_border, parallel, voxel_graph)
  return np.sqrt(result, result)

def edt2dsq(
  data, anisotropy=(1.0, 1.0), 
  native_bool black_border=False,
  parallel=1, voxel_graph=None
):
  if voxel_graph is not None:
    return __edt2dsq_voxel_graph(data, voxel_graph, anisotropy, black_border)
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
      &outputview[0]
    )
  elif data.dtype in (np.uint16, np.int16):
    arr_memview16 = data.astype(np.uint16)
    _edt2dsq_voxel_graph[uint16_t,uint8_t](
      <uint16_t*>&arr_memview16[0,0],
      <uint8_t*>&graph_memview8[0,0],
      sx, sy,
      ax, ay,
      black_border,
      &outputview[0]      
    )
  elif data.dtype in (np.uint32, np.int32):
    arr_memview32 = data.astype(np.uint32)
    _edt2dsq_voxel_graph[uint32_t,uint8_t](
      <uint32_t*>&arr_memview32[0,0],
      <uint8_t*>&graph_memview8[0,0],
      sx, sy,
      ax, ay,
      black_border,
      &outputview[0]      
    )
  elif data.dtype in (np.uint64, np.int64):
    arr_memview64 = data.astype(np.uint64)
    _edt2dsq_voxel_graph[uint64_t,uint8_t](
      <uint64_t*>&arr_memview64[0,0],
      <uint8_t*>&graph_memview8[0,0],
      sx, sy,
      ax, ay,
      black_border,
      &outputview[0]      
    )
  elif data.dtype == np.float32:
    arr_memviewfloat = data
    _edt2dsq_voxel_graph[float,uint8_t](
      <float*>&arr_memviewfloat[0,0],
      <uint8_t*>&graph_memview8[0,0],
      sx, sy,
      ax, ay,
      black_border,
      &outputview[0]      
    )
  elif data.dtype == np.float64:
    arr_memviewdouble = data
    _edt2dsq_voxel_graph[double,uint8_t](
      <double*>&arr_memviewdouble[0,0],
      <uint8_t*>&graph_memview8[0,0],
      sx, sy,
      ax, ay,
      black_border,
      &outputview[0]      
    )
  elif data.dtype == bool:
    arr_memview8 = data.view(np.uint8)
    _edt2dsq_voxel_graph[native_bool,uint8_t](
      <native_bool*>&arr_memview8[0,0],
      <uint8_t*>&graph_memview8[0,0],
      sx, sy,
      ax, ay,
      black_border,
      &outputview[0]      
    )

  return output.reshape( data.shape, order=order)

def edt3d(
  data, anisotropy=(1.0, 1.0, 1.0), 
  native_bool black_border=False,
  parallel=1, voxel_graph=None
):
  result = edt3dsq(data, anisotropy, black_border, parallel, voxel_graph)
  return np.sqrt(result, result)

def edt3dsq(
  data, anisotropy=(1.0, 1.0, 1.0), 
  native_bool black_border=False,
  int parallel=1, voxel_graph=None
):
  if voxel_graph is not None:
    return __edt3dsq_voxel_graph(data, voxel_graph, anisotropy, black_border)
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
      <float*>&outputview[0]
    )
  elif data.dtype in (np.uint16, np.int16):
    arr_memview16 = data.astype(np.uint16)
    _edt3dsq_voxel_graph[uint16_t,uint8_t](
      <uint16_t*>&arr_memview16[0,0,0], 
      <uint8_t*>&graph_memview8[0,0,0],
      sx, sy, sz,
      ax, ay, az,
      black_border,
      <float*>&outputview[0]
    )
  elif data.dtype in (np.uint32, np.int32):
    arr_memview32 = data.astype(np.uint32)
    _edt3dsq_voxel_graph[uint32_t,uint8_t](
      <uint32_t*>&arr_memview32[0,0,0],
      <uint8_t*>&graph_memview8[0,0,0],
      sx, sy, sz,
      ax, ay, az,
      black_border,
      <float*>&outputview[0]
    )
  elif data.dtype in (np.uint64, np.int64):
    arr_memview64 = data.astype(np.uint64)
    _edt3dsq_voxel_graph[uint64_t,uint8_t](
      <uint64_t*>&arr_memview64[0,0,0],
      <uint8_t*>&graph_memview8[0,0,0],
      sx, sy, sz,
      ax, ay, az,
      black_border,
      <float*>&outputview[0]
    )
  elif data.dtype == np.float32:
    arr_memviewfloat = data
    _edt3dsq_voxel_graph[float,uint8_t](
      <float*>&arr_memviewfloat[0,0,0],
      <uint8_t*>&graph_memview8[0,0,0],
      sx, sy, sz,
      ax, ay, az,
      black_border,
      <float*>&outputview[0]
    )
  elif data.dtype == np.float64:
    arr_memviewdouble = data
    _edt3dsq_voxel_graph[double,uint8_t](
      <double*>&arr_memviewdouble[0,0,0],
      <uint8_t*>&graph_memview8[0,0,0],
      sx, sy, sz,
      ax, ay, az,
      black_border,
      <float*>&outputview[0]
    )
  elif data.dtype == bool:
    arr_memview8 = data.view(np.uint8)
    _edt3dsq_voxel_graph[native_bool,uint8_t](
      <native_bool*>&arr_memview8[0,0,0],
      <uint8_t*>&graph_memview8[0,0,0],
      sx, sy, sz,
      ax, ay, az,
      black_border,
      <float*>&outputview[0]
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
