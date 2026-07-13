import pytest

import math

import edt
import numpy as np
from scipy import ndimage

INTEGER_TYPES = [
  np.uint8, np.uint16, np.uint32, np.uint64,
]

TYPES_NO_BOOL = INTEGER_TYPES + [ np.float32 ]

TYPES = TYPES_NO_BOOL + [ bool ]

@pytest.mark.parametrize("dtype", TYPES)
@pytest.mark.parametrize("parallel", (1,2))
def test_one_d_simple(dtype, parallel):
  labels = np.array([ 0 ], dtype=dtype)
  result = edt.edt(labels, black_border=True, parallel=parallel)
  assert np.all(result == labels)

  result = edt.edt(labels, black_border=False, parallel=parallel)
  assert np.all(result == labels)

  labels = np.array([ 1 ], dtype=dtype)
  result = edt.edt(labels, black_border=True, parallel=parallel)
  assert np.all(result == labels)

  result = edt.edt(labels, black_border=False, parallel=parallel)
  assert np.all(result == np.array([ np.inf ]))

  labels = np.array([ 0, 1 ], dtype=dtype)
  result = edt.edt(labels, black_border=True, parallel=parallel)
  assert np.all(result == labels)

  result = edt.edt(labels, black_border=False, parallel=parallel)
  assert np.all(result == labels)

  labels = np.array([ 1, 0 ], dtype=dtype)
  result = edt.edt(labels, black_border=True, parallel=parallel)
  assert np.all(result == labels)

  result = edt.edt(labels, black_border=False, parallel=parallel)
  assert np.all(result == labels)

  labels = np.array([ 0, 1, 0 ], dtype=dtype)
  result = edt.edt(labels, black_border=True, parallel=parallel)
  assert np.all(result == labels)  

  result = edt.edt(labels, black_border=False, parallel=parallel)
  assert np.all(result == labels)  

  labels = np.array([ 0, 1, 1, 0 ], dtype=dtype)
  result = edt.edt(labels, black_border=True, parallel=parallel)
  assert np.all(result == labels)  

  result = edt.edt(labels, black_border=False, parallel=parallel)
  assert np.all(result == labels)  

def test_one_d_black_border():
  def cmp(labels, ans, types=TYPES, anisotropy=1.0):
    for dtype in types:
      print(dtype)
      labels = np.array(labels, dtype=dtype)
      ans = np.array(ans, dtype=np.float32)
      result = edt.edtsq(labels, anisotropy=anisotropy, black_border=True)
      assert np.all(result == ans)  

  cmp([], [])

  cmp([1], [1])

  cmp([5], [1])

  cmp(
    [ 0, 1, 1, 1, 0 ],
    [ 0, 1, 4, 1, 0 ]
  )

  cmp(
    [ 1, 1, 1, 1 ],
    [ 1, 4, 4, 1 ]
  )

  cmp(
    [ 1, 1, 1, 1 ],
    [ 4, 16, 16, 4 ],
    anisotropy=2.0
  )

  cmp(
    [ 1, 1, 1, 1, 1, 0, 2, 2, 2, 2, 2, 1, 1, 1, 1, 3 ],
    [ 1, 4, 9, 4, 1, 0, 1, 4, 9, 4, 1, 1, 4, 4, 1, 1 ],
    types=TYPES_NO_BOOL,
  )

def test_one_d():
  def cmp(labels, ans, types=TYPES, anisotropy=1.0):
    for dtype in types:
      print(dtype)
      labels = np.array(labels, dtype=dtype)
      ans = np.array(ans, dtype=np.float32)
      result = edt.edtsq(labels, anisotropy=anisotropy, black_border=False)
      assert np.all(result == ans)  

  inf = np.inf

  cmp([], [])

  cmp([1], [inf])

  cmp([5], [inf])

  cmp(
    [ 0, 1, 1, 1, 0 ],
    [ 0, 1, 4, 1, 0 ]
  )

  cmp(
    [ 0, 1, 1, 1,  1 ],
    [ 0, 1, 4, 9, 16 ]
  )

  cmp(
    [  1, 1, 1, 1, 0 ],
    [ 16, 9, 4, 1, 0 ]
  )

  cmp(
    [ 1, 1, 1, 1 ],
    [ inf, inf, inf, inf ]
  )

  cmp(
    [ 1, 1, 1, 1 ],
    [ inf, inf, inf, inf ],
    anisotropy=2.0
  )

  cmp(
    [  1,  1, 1, 1, 1, 0, 2, 2, 2, 2, 2, 1, 1, 1, 1, 3 ],
    [ 25, 16, 9, 4, 1, 0, 1, 4, 9, 4, 1, 1, 4, 4, 1, 1 ],
    types=TYPES_NO_BOOL,
  )

def test_1d_scipy_comparison():
  for _ in range(20):
    randos = np.random.randint(0, 2, size=(100), dtype=np.uint32)
    labels = np.zeros( (randos.shape[0] + 2,), dtype=np.uint32)
    # Scipy requires zero borders
    labels[1:-1] = randos

    print("INPUT")
    print(labels)

    print("MLAEDT")
    mlaedt_result_bb = edt.edt(labels, black_border=True)
    mlaedt_result = edt.edt(labels, black_border=True)
    print(mlaedt_result)

    print("SCIPY")
    scipy_result = ndimage.distance_transform_edt(labels)
    print(scipy_result)

    assert np.all( np.abs(scipy_result - mlaedt_result) < 0.000001 )
    assert np.all( np.abs(scipy_result - mlaedt_result_bb) < 0.000001 )

def test_1d_scipy_comparison_no_border():
  for _ in range(20):
    randos = np.random.randint(0, 2, size=(100), dtype=np.uint32)
    labels = np.zeros( (randos.shape[0] + 2,), dtype=np.uint32)

    print("INPUT")
    print(labels)

    print("MLAEDT")
    mlaedt_result = edt.edt(labels, black_border=False)
    print(mlaedt_result)

    print("SCIPY")
    scipy_result = ndimage.distance_transform_edt(labels)
    print(scipy_result)

    assert np.all( np.abs(scipy_result - mlaedt_result) < 0.000001 )

def test_two_d_ident_no_border():  
  def cmp(labels, ans, types=TYPES, anisotropy=(1.0, 1.0)):
    for dtype in types:
      print(dtype)
      labels = np.array(labels, dtype=dtype)
      ans = np.array(ans, dtype=np.float32)
      result = edt.edtsq(labels, anisotropy=anisotropy, black_border=False)
      assert np.all(result == ans)  

  I = np.inf

  cmp([[]], [[]])
  cmp([[0]], [[0]])
  cmp([[1]], [[I]])
  cmp([[1, 0], [0, 1]], [[1, 0], [0, 1]])

  cmp([[1, 1], [1, 1]], [[I, I], [I, I]])

  cmp(
    [[1, 1, 1, 1, 1], [1, 1, 1, 1, 1]], 
    [[I, I, I, I, I], [I, I, I, I, I]]
  )


def test_two_d_ident_black_border():  
  def cmp(labels, ans, types=TYPES, anisotropy=(1.0, 1.0)):
    for dtype in types:
      print(dtype)
      labels = np.array(labels, dtype=dtype)
      ans = np.array(ans, dtype=np.float32)
      result = edt.edtsq(labels, anisotropy=anisotropy, black_border=True)
      assert np.all(result == ans)  

  cmp([[]], [[]])
  cmp([[0]], [[0]])
  cmp([[1]], [[1]])
  cmp([[1, 1], [1, 1]], [[1, 1], [1, 1]])
  cmp([[1, 0], [0, 1]], [[1, 0], [0, 1]])
  
  cmp(
    [[1, 1, 1, 1, 1], [1, 1, 1, 1, 1]], 
    [[1, 1, 1, 1, 1], [1, 1, 1, 1, 1]]
  )

def test_two_d():  
  def cmp(labels, ans, types=TYPES, anisotropy=(1.0, 1.0)):
    for parallel in (1,2):
      for dtype in types:
        print(dtype)
        labels = np.array(labels, dtype=dtype)
        ans = np.array(ans, dtype=np.float32)
        result = edt.edtsq(
          labels, anisotropy=anisotropy, 
          black_border=True, parallel=parallel
        )
        print(result)
        assert np.all(result == ans)  

  cmp(
    [
      [ 1, 1, 1, 1, 1 ], 
      [ 1, 1, 1, 1, 1 ], 
      [ 1, 1, 1, 1, 1 ], 
      [ 1, 1, 1, 1, 1 ], 
      [ 1, 1, 1, 1, 1 ], 
    ], 
    [
      [ 1, 1, 1, 1, 1 ], 
      [ 1, 4, 4, 4, 1 ], 
      [ 1, 4, 9, 4, 1 ], 
      [ 1, 4, 4, 4, 1 ], 
      [ 1, 1, 1, 1, 1 ], 
    ]
  )

  cmp(
    [
      [ 1, 1, 1, 1, 1 ], 
      [ 1, 1, 1, 1, 1 ], 
      [ 1, 1, 1, 1, 1 ], 
      [ 1, 1, 1, 1, 1 ], 
      [ 1, 1, 1, 1, 1 ], 
    ], 
    [
      [  25,  25,  25,  25,  25 ], 
      [  36, 100, 100, 100,  36 ], 
      [  36, 144, 225, 144,  36 ], 
      [  36, 100, 100, 100,  36 ], 
      [  25,  25,  25,  25,  25 ], 
    ],
    anisotropy=(5.0, 6.0)
  )

  cmp(
    [
      [ 1, 1, 1, 1, 1 ], 
      [ 1, 1, 1, 1, 1 ], 
      [ 1, 1, 0, 1, 1 ], 
      [ 1, 1, 1, 1, 1 ], 
      [ 1, 1, 1, 1, 1 ], 
    ], 
    [
      [ 1, 1, 1, 1, 1 ], 
      [ 1, 2, 1, 2, 1 ], 
      [ 1, 1, 0, 1, 1 ], 
      [ 1, 2, 1, 2, 1 ], 
      [ 1, 1, 1, 1, 1 ], 
    ]
  )

  cmp(
    [
      [ 1, 1, 1, 1, 1 ], 
      [ 1, 1, 1, 1, 1 ], 
      [ 1, 1, 2, 1, 1 ], 
      [ 1, 1, 1, 1, 1 ], 
      [ 1, 1, 1, 1, 1 ], 
    ], 
    [
      [ 1, 1, 1, 1, 1 ], 
      [ 1, 2, 1, 2, 1 ], 
      [ 1, 1, 1, 1, 1 ], 
      [ 1, 2, 1, 2, 1 ], 
      [ 1, 1, 1, 1, 1 ], 
    ],
    types=TYPES_NO_BOOL
  )
  
  cmp(
    [
      [ 1, 1, 1, 1, 1, 1 ], 
      [ 1, 1, 1, 1, 1, 1 ], 
      [ 1, 1, 1, 1, 1, 1 ], 
      [ 2, 2, 2, 2, 2, 2 ], 
      [ 2, 2, 2, 2, 2, 2 ], 
      [ 2, 2, 2, 2, 2, 2 ], 
    ], 
    [
      [ 1, 1, 1, 1, 1, 1 ], 
      [ 1, 4, 4, 4, 4, 1 ], 
      [ 1, 1, 1, 1, 1, 1 ],
      [ 1, 1, 1, 1, 1, 1 ], 
      [ 1, 4, 4, 4, 4, 1 ], 
      [ 1, 1, 1, 1, 1, 1 ], 
    ],
    types=TYPES_NO_BOOL
  )

  labels = np.ones( (6, 5), dtype=np.uint32)
  labels[3:,:] = 2 # rows 3-6 = 2

  cmp(labels, [
      [ 1, 1, 1, 1, 1 ], 
      [ 1, 4, 4, 4, 1 ], 
      [ 1, 1, 1, 1, 1 ],
      [ 1, 1, 1, 1, 1 ],
      [ 1, 4, 4, 4, 1 ], 
      [ 1, 1, 1, 1, 1 ], 
    ],
    types=TYPES_NO_BOOL
  )

  labels = np.ones( (5, 6), dtype=np.uint32)
  labels[3:,:] = 2 # rows 4-5 = 2

  cmp(labels, 
    [
      [ 1, 1, 1, 1, 1, 1 ], 
      [ 1, 4, 4, 4, 4, 1 ], 
      [ 1, 1, 1, 1, 1, 1 ], 
      [ 1, 1, 1, 1, 1, 1 ],
      [ 1, 1, 1, 1, 1, 1 ], 
    ],
    types=TYPES_NO_BOOL
  )

  labels = np.ones( (7, 7), dtype=np.uint32)
  labels[0,:] = 0 
  labels[1:3,:] = 1 
  labels[3:,:] = 2 
  labels[5,5] = 3

  cmp(labels, 
    [
      [ 0, 0, 0, 0, 0, 0, 0 ], 
      [ 1, 1, 1, 1, 1, 1, 1 ], 
      [ 1, 1, 1, 1, 1, 1, 1 ], 
      [ 1, 1, 1, 1, 1, 1, 1 ], 
      [ 1, 4, 4, 4, 2, 1, 1 ], 
      [ 1, 4, 4, 4, 1, 1, 1 ], 
      [ 1, 1, 1, 1, 1, 1, 1 ], 
    ],
    types=TYPES_NO_BOOL
  )

def test_2d_scipy_comparison_black_border():
  for dtype in INTEGER_TYPES:
    print(dtype)
    randos = np.random.randint(0, 2, size=(3, 3), dtype=dtype)
    labels = np.zeros( (randos.shape[0] + 2, randos.shape[1] + 2), dtype=dtype)
    # Scipy requires zero borders
    labels[1:-1,1:-1] = randos

    print("INPUT")
    print(labels)

    print("MLAEDT")
    mlaedt_result = edt.edt(labels, black_border=False)
    # mlaedt_result_bb = edt.edt(labels, black_border=True)
    print(mlaedt_result)

    print("SCIPY")
    scipy_result = ndimage.distance_transform_edt(labels)
    print(scipy_result)

    assert np.all( np.abs(scipy_result - mlaedt_result) < 0.000001 )
    # assert np.all( np.abs(scipy_result - mlaedt_result_bb) < 0.000001 )

def test_2d_scipy_comparison():
  for _ in range(20):
    for parallel in (1,2):
      for dtype in (np.uint32, bool):
        randos = np.random.randint(0, 2, size=(5, 5), dtype=dtype)
        labels = np.zeros( (randos.shape[0] + 2, randos.shape[1] + 2), dtype=dtype)

        print("INPUT")
        print(labels)

        print("MLAEDT")
        mlaedt_result = edt.edt(labels, black_border=False, parallel=parallel)
        print(mlaedt_result)

        print("SCIPY")
        scipy_result = ndimage.distance_transform_edt(labels)
        print(scipy_result)

        assert np.all( np.abs(scipy_result - mlaedt_result) < 0.000001 )

def test_three_d():  
  def cmp(labels, ans, types=TYPES, anisotropy=(1.0, 1.0, 1.0)):
    for parallel in (1,2):
      for dtype in types:
        print(dtype, anisotropy)
        labels = np.array(labels, dtype=dtype)
        ans = np.array(ans, dtype=np.float32)
        print(labels)
        print(ans)
        result = edt.edtsq(
          labels, anisotropy=anisotropy, 
          black_border=True, 
          parallel=parallel
        )
        assert np.all(result.T == ans) # written in human understandable order so needs transpose 

  cmp([[[]]], [[[]]])
  cmp([[[0]]], [[[0]]])
  cmp([[[1]]], [[[1]]])
  cmp([[[5]]], [[[1]]])

  cmp([
    [
      [1, 1, 1], 
      [1, 1, 1],
      [1, 1, 1]
    ],
    [
      [1, 1, 1], 
      [1, 1, 1],
      [1, 1, 1]
    ],
    [
      [1, 1, 1], 
      [1, 1, 1],
      [1, 1, 1]
    ],
  ], 
  [
    [
      [1, 1, 1], 
      [1, 1, 1],
      [1, 1, 1]
    ],
    [
      [1, 1, 1], 
      [1, 4, 1],
      [1, 1, 1]
    ],
    [
      [1, 1, 1], 
      [1, 1, 1],
      [1, 1, 1]
    ],
  ])


  cmp([
    [
      [1, 1, 1], 
      [1, 1, 1],
      [1, 1, 1]
    ],
    [
      [1, 1, 1], 
      [1, 1, 1],
      [1, 1, 1]
    ],
    [
      [1, 1, 1], 
      [1, 1, 1],
      [1, 1, 1]
    ],
  ], 
  [
    [
      [16, 16, 16], 
      [16, 16, 16],
      [16, 16, 16]
    ],
    [
      [16, 16, 16], 
      [16, 64, 16],
      [16, 16, 16]
    ],
    [
      [16, 16, 16], 
      [16, 16, 16],
      [16, 16, 16]
    ],
  ], anisotropy=(4,4,4))

  cmp([
    [
      [1, 1, 1], 
      [1, 1, 1],
      [1, 1, 1]
    ],
    [
      [1, 1, 1], 
      [1, 1, 1],
      [1, 1, 1]
    ],
    [
      [1, 1, 1], 
      [1, 1, 1],
      [1, 1, 1]
    ],
  ], 
  [
    [
      [25, 25, 25], 
      [25, 25, 25],
      [25, 25, 25]
    ],
    [
      [36, 36, 36], 
      [36,100, 36],
      [36, 36, 36]
    ],
    [
      [25, 25, 25], 
      [25, 25, 25],
      [25, 25, 25]
    ],
  ], anisotropy=(6,6,5))

@pytest.mark.parametrize("order", ("C", "F"))
@pytest.mark.parametrize("parallel", (1,2))
@pytest.mark.parametrize("dtype", (np.uint32, bool))
def test_3d_scipy_comparison(dtype, parallel, order):
  for _ in range(5):
    randos = np.random.randint(0, 2, size=(100, 100, 100), dtype=dtype)
    labels = np.zeros( (randos.shape[0] + 2, randos.shape[1] + 2, randos.shape[2] + 2), dtype=dtype, order=order)
    # Scipy requires zero borders
    labels[1:-1,1:-1,1:-1] = randos

    print("INPUT")
    print(labels)

    print("MLAEDT")
    mlaedt_result = edt.edt(labels, black_border=False, parallel=parallel)
    print(mlaedt_result)

    print("SCIPY")
    scipy_result = ndimage.distance_transform_edt(labels)
    print(scipy_result)

    print("DIFF")
    print(np.abs(scipy_result == mlaedt_result))
    print(np.max(np.abs(scipy_result - mlaedt_result)))

    assert np.all( np.abs(scipy_result - mlaedt_result) < 0.000001 )

def test_non_mutation_2d():
  """
  This example helped debug the error 
  caused by reading/writing to the same array.
  """
  x = np.array(
  [
   [  True, False,  True,  True,  ],
   [ False,  True,  True,  True,  ],
   [ False,  True,  True,  True,  ],
   [  True,  True,  True,  True,  ],
   [ False,  True,  True,  True,  ],], dtype=bool)
 
  compare_scipy_edt(x)

def test_dots(numdots=5, N=100, radius=20):
  img = np.zeros((N, N), dtype=bool)
  locations=np.random.randint(0, N-1, size=(numdots, 2), dtype=int)
  xx,yy = np.meshgrid(range(N), range(N), indexing='xy')

  for loc in locations:
    dx = xx - loc[0]
    dy = yy - loc[1]
    d = np.sqrt(dx ** 2 + dy ** 2)
    img[d <= radius] = True

  img[ :, 0] = 0
  img[ 0, :] = 0
  img[-1, :] = 0
  img[ :,-1] = 0

  compare_scipy_edt(img)

def compare_scipy_edt(labels):
  print("INPUT", labels.shape)
  print(labels)

  print("MLAEDT")
  mlaedt_result = edt.edt(labels, black_border=False)
  print(mlaedt_result)

  print("SCIPY")
  scipy_result = ndimage.distance_transform_edt(labels)
  print(scipy_result)

  print("DIFF")
  print(np.abs(scipy_result - mlaedt_result) < 0.000001)
  print("MAX Diff")
  print(np.max(np.abs(scipy_result - mlaedt_result)))

  assert np.all( np.abs(scipy_result - mlaedt_result) < 0.000001 )

def test_2d_even_anisotropy():
  labels = np.zeros( (15,15), dtype=bool, order='F')
  labels[2:12, 2:12] = True
  img = edt.edt(labels, anisotropy=(1,1))
  for i in range(1, 150):
    w = float(i)
    aimg = edt.edt(labels, anisotropy=(w, w))
    assert np.all(w * img == aimg)

def test_3d_even_anisotropy():
  labels = np.zeros( (15,15,15), dtype=bool, order='F')
  labels[2:12, 2:12, 5:10] = True
  img = edt.edt(labels, anisotropy=(1,1,1))
  for parallel in (1,2):
    for i in range(1, 150):
      w = float(i)
      aimg = edt.edt(labels, anisotropy=(w, w, w), parallel=parallel)
      assert np.all(w * img == aimg)

def test_2d_lopsided():
  def gen(x, y, order):
    x = np.zeros((x, y), dtype=np.uint32, order=order)
    x[0:25,5:50] = 3
    x[25:50,5:50] = 1
    x[60:110,5:50] = 2
    return x

  sizes = [
    (150, 150),
    (150,  75),
    (75,  150),
  ]

  for size in sizes:
    cres = edt.edt(gen(size[0], size[1], 'C'))
    fres = edt.edt(gen(size[0], size[1], 'F'))

    print(size)
    assert np.all(cres[:] == fres[:])

@pytest.mark.parametrize("size", [ (150, 150), (150, 75), (75, 150)])
def test_2d_lopsided_anisotropic(size):
  def gen(x, y, order):
    x = np.zeros((x, y), dtype=np.uint32, order=order)
    x[0:25,5:50] = 3
    x[25:50,5:50] = 1
    x[60:110,5:50] = 2
    return x

  cres = edt.edt(gen(size[0], size[1], 'C'), anisotropy=(2,3))
  fres = edt.edt(gen(size[0], size[1], 'F'), anisotropy=(2,3))
  assert np.all(np.isclose(cres, fres))

@pytest.mark.parametrize("size", [     
    (150, 150, 150),
    (150,  75,  23),
    (75,  150,  37),
])
def test_3d_lopsided(size):
  def gen(x, y, z, order):
    x = np.zeros((x, y, z), dtype=np.uint32, order=order)
    x[ 0:25,  5:50, 0:25] = 3
    x[25:50,  5:50, 0:25] = 1
    x[60:110, 5:50, 0:25] = 2
    return x

  cres = edt.edt(gen(size[0], size[1], size[2], 'C'))
  fres = edt.edt(gen(size[0], size[1], size[2], 'F'))
  assert np.all(np.isclose(cres, fres))

def test_3d_high_anisotropy():
  shape = (256, 256, 256)
  anisotropy = (1000000, 1200000, 40)

  labels = np.ones( shape, dtype=np.uint8)
  labels[0, 0, 0] = 0
  labels[-1, -1, -1] = 0

  resedt = edt.edt(labels, anisotropy=anisotropy, black_border=False)

  mx = np.max(resedt)
  assert np.isfinite(mx)
  assert mx <= (1e6 * 256) ** 2 + (1e6 * 256) ** 2 + (666 * 256) ** 2

  resscipy = ndimage.distance_transform_edt(labels, sampling=anisotropy)

  print("min difference:", np.min(np.abs(resscipy - resedt)))
  print("max difference:", np.max(np.abs(resscipy - resedt)))

  assert np.all(np.isclose(resscipy, resedt))

def test_all_inf():
  shape = (128, 128, 128)
  labels = np.ones( shape, dtype=np.uint8)
  res = edt.edt(labels, black_border=False, anisotropy=(1,1,1))
  assert np.all(res == np.inf)

def test_numpy_anisotropy():
  labels = np.zeros(shape=(128, 128, 128), dtype=np.uint32)
  labels[1:-1,1:-1,1:-1] = 1

  resolution = np.array([4,4,40])
  res = edt.edtsq(labels, anisotropy=resolution)

def test_voxel_connectivity_graph_2d():
  labels = np.array([
    [1, 1, 1, 1, 1, 1],
    [1, 1, 1, 1, 1, 1],
    [1, 1, 1, 1, 1, 1],
    [1, 1, 1, 1, 1, 1],
    [1, 1, 1, 1, 1, 1],
  ])

  omni = 0b111111
  noxf = 0b111110
  noxb = 0b111101

  graph = np.array([
    [omni, omni, omni, omni, omni, omni],
    [omni, omni, omni, omni, omni, omni],
    [omni, omni, omni, omni, omni, omni],
    [omni, omni, omni, omni, omni, omni],
    [omni, omni, omni, omni, omni, omni],
  ], dtype=np.uint8)

  dt = edt.edt(labels, voxel_graph=graph)
  assert np.all(dt == np.inf)

  dt = edt.edt(labels, voxel_graph=graph, black_border=True)
  assert np.all(dt == np.array([
    [0.5, 0.5, 0.5, 0.5, 0.5, 0.5],
    [0.5, 1.5, 1.5, 1.5, 1.5, 0.5],
    [0.5, 1.5, 2.5, 2.5, 1.5, 0.5],
    [0.5, 1.5, 1.5, 1.5, 1.5, 0.5],
    [0.5, 0.5, 0.5, 0.5, 0.5, 0.5]
  ]))

  graph = np.array([
    [omni, omni, omni, omni, omni, omni],
    [omni, omni, omni, omni, omni, omni],
    [omni, omni, noxf, noxb, omni, omni],
    [omni, omni, omni, omni, omni, omni],
    [omni, omni, omni, omni, omni, omni],
  ], dtype=np.uint8, order="C")
  dt = edt.edt(labels, voxel_graph=graph, black_border=True)

  ans = np.array([
    [1,        1,        1,        1,        1,        1],
    [1,        1.8027756,1.118034, 1.118034, 1.8027756,1],
    [1,        1.5,      0.5,      0.5,      1.5,      1],
    [1,        1.8027756,1.118034, 1.118034, 1.8027756,1],
    [1,        1,        1,        1,        1,        1]
  ])
  assert np.all(np.abs(dt - ans)) < 0.000002

  graph = np.asfortranarray(graph)
  dt = edt.edt(labels, voxel_graph=graph, black_border=True)
  assert np.all(np.abs(dt - ans)) < 0.000002

def test_small_anisotropy():
  d = np.array([
    [True, True ], 
    [True, False],
  ])
  res = edt.edt(d, anisotropy=[0.5, 0.5], black_border=False)

  assert np.all(np.isclose(res, [[np.sqrt(2) / 2, 0.5],[0.5, 0.0]]))

@pytest.mark.parametrize("weight", [
  0.0000001, 0.000001, 0.00001, 0.0001, 0.001, 0.01, 0.1, 
  1., 10., 100., 1000., 10000., 100000., 1000000., 10000000., 100000000.
])
def test_anisotropy_range(weight):
  img = np.ones((100,97,99), dtype=np.uint8)
  img[0,0,0] = 0

  res = edt.edt(img, anisotropy=(weight, weight, weight), black_border=False)

  sx = weight * (img.shape[0] - 1)
  sy = weight * (img.shape[1] - 1)
  sz = weight * (img.shape[2] - 1)

  max_val = res[99, 96, 98]
  expected = math.sqrt(sx*sx + sy*sy + sz*sz)

  assert math.isclose(expected, max_val, rel_tol=0.000001)

def test_nan_large_array():
  arr = np.ones((46342, 1))
  arr[0, 0] = 0
  res = edt.edt(arr)
  assert not np.any(np.isnan(res))

def test_column_off_by_one():
  img = np.array([[1,1], [2,1]], dtype=np.int64, order="C")
  res = edt.edt(img)
  ans = np.array([[1, 1.41421],[1, 1]], dtype=np.float32)
  assert np.all(np.isclose(res, ans))

@pytest.mark.parametrize("dtype", TYPES)
@pytest.mark.parametrize("in_place", [ True, False ])
def test_each(dtype, in_place):
  labels = np.zeros((64,64,64), dtype=dtype)
  half = 32
  i = 1
  for x in range(2):
    for y in range(2):
      for z in range(2):
        labels[x*half:(x+1)*half, y*half:(y+1)*half, z*half:(z+1)*half ] = i
        i += 1

  mdt = edt.edt(labels) # multiple dt

  for label, dt in edt.each(labels, mdt, in_place=in_place):
    single = (labels == label) * mdt
    assert np.all(single == dt), label

@pytest.mark.parametrize("in_place", [ True, False ])
def test_each_random(in_place):
  labels = np.random.randint(0,75, size=(62,65,69))
  mdt = edt.edt(labels) # multiple dt

  for label, dt in edt.each(labels, mdt, in_place=in_place):
    single = (labels == label) * mdt
    assert np.all(single == dt), label  

def test_zero_trailing_2d():
  labels = np.array([[
    [1, 1, 1, 0],
    [1, 1, 1, 1],
    [1, 1, 1, 1],
    [0, 0, 0, 0],
    [0, 0, 0, 0],
    [0, 0, 0, 0],
  ]], dtype=np.uint8)

  ans = np.array([[
    [9, 4, 1, 0],
    [4, 4, 2, 1],
    [1, 1, 1, 1],
    [0, 0, 0, 0],
    [0, 0, 0, 0],
    [0, 0, 0, 0],
  ]], dtype=np.uint8)

  assert np.all(ans == edt.edtsq(labels))

@pytest.mark.parametrize("dtype", INTEGER_TYPES)
def test_sdf(dtype):
  labels = np.array([
    [0, 0, 0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0, 0, 0],
    [0, 0, 1, 1, 1, 0, 0],
    [0, 0, 1, 1, 1, 0, 0],
    [0, 0, 1, 1, 1, 0, 0],
    [0, 0, 0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0, 0, 0],
  ], dtype=dtype)

  ans = edt.edt(labels) - edt.edt(labels == 0)
  res = edt.sdf(labels)
  assert np.all(res == ans)

# Issue https://github.com/seung-lab/euclidean-distance-transform-3d/issues/61
def test_binary_field():
  a = np.ones((16, 16), dtype=bool)
  a[8, 8] = False

  dt = edt.edtsq(a)
  assert np.isfinite(dt).all(), "edt returned all-inf"



# --- expand_labels ---------------------------------------------------------

def _nearest_seed_distance(shape, feats, anisotropy):
  """Distance from each voxel to its assigned seed (C-order linear indices)."""
  anis = np.asarray(anisotropy, dtype=np.float64)
  coords = np.indices(shape, dtype=np.float64).reshape(len(shape), -1).T
  seed_coords = np.array(
    np.unravel_index(np.asarray(feats).ravel(), shape)
  ).T.astype(np.float64)
  diffs = (coords - seed_coords) * anis[None, :]
  return np.sqrt(np.sum(diffs * diffs, axis=1)).reshape(shape)

def test_expand_labels_simple_1d():
  labels = np.array([0, 1, 0, 0, 0, 0, 0, 2, 0], dtype=np.uint32)
  out = edt.expand_labels(labels)
  # Index 4 is exactly equidistant to both seeds; ties go to the later seed.
  expected = np.array([1, 1, 1, 1, 2, 2, 2, 2, 2], dtype=np.uint32)
  assert np.array_equal(out, expected)

@pytest.mark.parametrize("dims", (1, 2, 3, 4))
def test_expand_labels_single_seed_fills(dims):
  shape = (7,) * dims
  labels = np.zeros(shape, dtype=np.uint32)
  labels[(2,) * dims] = 42
  out = edt.expand_labels(labels)
  assert out.shape == shape
  assert np.all(out == 42)

@pytest.mark.parametrize("shape,anisotropy", [
  ((37, 29), (1.0, 1.0)),
  ((37, 29), (2.0, 0.5)),
  ((13, 17, 11), (1.0, 1.0, 1.0)),
  ((13, 17, 11), (1.0, 1.5, 2.0)),
])
@pytest.mark.parametrize("parallel", (1, 4))
def test_expand_labels_matches_scipy(shape, anisotropy, parallel):
  rng = np.random.default_rng(sum(shape))
  labels = np.zeros(shape, dtype=np.uint32)
  n_seeds = 20
  flat = rng.choice(labels.size, size=n_seeds, replace=False)
  labels.ravel()[flat] = np.arange(1, n_seeds + 1)

  out, feats = edt.expand_labels(
    labels, anisotropy=anisotropy, parallel=parallel, return_features=True
  )

  # Every voxel takes the label of the seed its feature points at.
  assert np.array_equal(out, labels.ravel()[np.asarray(feats).ravel()].reshape(shape))
  # Seeds keep their own labels.
  assert np.array_equal(out.ravel()[flat], labels.ravel()[flat])

  # Distance to the assigned seed equals scipy's optimal nearest-seed
  # distance (label identity can differ on exact ties, distance cannot).
  ref_dist = ndimage.distance_transform_edt(labels == 0, sampling=anisotropy)
  got_dist = _nearest_seed_distance(shape, feats, anisotropy)
  assert np.allclose(got_dist, ref_dist, rtol=1e-5, atol=1e-5)

def test_expand_labels_fortran_order():
  # Tie-free seed placement: C- and F-order processing must agree exactly.
  labels = np.zeros((15, 20, 25), dtype=np.uint32)
  labels[2, 3, 4] = 1
  labels[10, 15, 20] = 2
  labels[7, 10, 12] = 3

  out_c = edt.expand_labels(labels)
  out_f = edt.expand_labels(np.asfortranarray(labels))
  np.testing.assert_array_equal(out_c, out_f)
  assert out_f.flags.f_contiguous

  out_c, feat_c = edt.expand_labels(labels, return_features=True)
  out_f, feat_f = edt.expand_labels(np.asfortranarray(labels), return_features=True)
  np.testing.assert_array_equal(out_c, out_f)
  # Feature indices are C-order linear indices regardless of input layout.
  np.testing.assert_array_equal(feat_c, feat_f)

def test_expand_labels_fortran_order_random_distance_parity():
  # Random seeds create exact-distance ties whose winner depends on axis
  # processing order, so compare achieved seed distances rather than labels.
  rng = np.random.default_rng(0)
  labels = np.zeros((19, 23, 9), dtype=np.uint32)
  flat = rng.choice(labels.size, size=15, replace=False)
  labels.ravel()[flat] = np.arange(1, 16)
  anis = (1.0, 1.0, 1.0)

  _, feat_c = edt.expand_labels(labels, return_features=True)
  _, feat_f = edt.expand_labels(np.asfortranarray(labels), return_features=True)
  d_c = _nearest_seed_distance(labels.shape, feat_c, anis)
  d_f = _nearest_seed_distance(labels.shape, np.ascontiguousarray(feat_f), anis)
  assert np.allclose(d_c, d_f, rtol=1e-5, atol=1e-5)

def test_expand_labels_all_zero():
  labels = np.zeros((11, 13), dtype=np.uint32)
  out = edt.expand_labels(labels)
  assert np.all(out == 0)

@pytest.mark.parametrize("dtype", [bool, np.uint8, np.uint16, np.int32, np.uint32])
def test_expand_labels_input_dtypes(dtype):
  labels = np.zeros((16, 16), dtype=dtype)
  labels[3, 4] = 1
  labels[12, 11] = 1 if dtype == bool else 3
  ref = edt.expand_labels(labels.astype(np.uint32))
  out = edt.expand_labels(labels)
  assert out.dtype == np.uint32
  assert np.array_equal(out, ref)

def test_expand_labels_black_border_1d():
  # black_border: a voxel at least as close to the image border as to any
  # seed stays background. border_dist = min(i+1, n-i).
  labels = np.array([0, 0, 0, 0, 5, 0, 0, 0, 0], dtype=np.uint32)
  out = edt.expand_labels(labels, black_border=True)
  n = labels.size
  expected = np.array([
    5 if min(i + 1, n - i) > abs(i - 4) else 0 for i in range(n)
  ], dtype=np.uint32)
  assert np.array_equal(out, expected)

def test_expand_labels_black_border_2d():
  labels = np.zeros((15, 15), dtype=np.uint32)
  labels[7, 7] = 9
  out = edt.expand_labels(labels, black_border=True)
  assert out[7, 7] == 9
  assert out[0, 0] == 0 and out[0, 14] == 0 and out[14, 0] == 0 and out[14, 14] == 0
  # Without black_border the whole image takes the label.
  assert np.all(edt.expand_labels(labels) == 9)

@pytest.mark.parametrize("parallel", (1, 4))
def test_expand_labels_black_border_every_line_seeded(parallel):
  # Regression: when every scanline contains a seed there are no label-0
  # scanlines to propagate background, so the kernels themselves must zero
  # voxels whose border distance beats their seed distance.
  labels = np.zeros((15, 15), dtype=np.uint32)
  labels[:, 7] = np.arange(1, 16)
  out = edt.expand_labels(labels, black_border=True, parallel=parallel)

  d_seed = ndimage.distance_transform_edt(labels == 0)
  ii, jj = np.indices(labels.shape)
  d_border = np.minimum.reduce(
    [ii + 1, 15 - ii, jj + 1, 15 - jj]).astype(float)
  assert np.all(out[d_border < d_seed] == 0)
  assert np.all(out[d_seed < d_border] != 0)

  # 3D, anisotropic
  labels3 = np.zeros((9, 11, 13), dtype=np.uint32)
  labels3[:, 5, 6] = np.arange(1, 10)
  anis = (2.0, 1.0, 1.5)
  out3 = edt.expand_labels(labels3, anisotropy=anis, black_border=True, parallel=parallel)
  d_seed3 = ndimage.distance_transform_edt(labels3 == 0, sampling=anis)
  kk, ll, mm = np.indices(labels3.shape)
  d_border3 = np.minimum.reduce([
    anis[0] * (kk + 1), anis[0] * (9 - kk),
    anis[1] * (ll + 1), anis[1] * (11 - ll),
    anis[2] * (mm + 1), anis[2] * (13 - mm),
  ])
  eps = 1e-5
  assert np.all(out3[d_border3 < d_seed3 - eps] == 0)
  assert np.all(out3[d_seed3 < d_border3 - eps] != 0)

def test_expand_labels_black_border_features():
  # With black_border=True, feature indices are meaningful only for voxels
  # whose output label is nonzero: there they reference a seed carrying
  # exactly that label. (Background voxels' features may reference non-seed
  # positions in ND; in 1D they always point at the nearest seed.)
  rng = np.random.default_rng(11)
  labels = np.zeros((17, 13), dtype=np.uint32)
  flat = rng.choice(labels.size, size=9, replace=False)
  labels.ravel()[flat] = np.arange(1, 10)
  lbl, feat = edt.expand_labels(labels, black_border=True, return_features=True)
  nz = np.asarray(lbl).ravel() != 0
  assert np.array_equal(
    labels.ravel()[np.asarray(feat).ravel()[nz]],
    np.asarray(lbl).ravel()[nz],
  )

  # 1D: features always reference real seeds, labeled or not.
  line = np.zeros(21, dtype=np.uint32)
  line[4] = 2; line[16] = 7
  _, feat1d = edt.expand_labels(line, black_border=True, return_features=True)
  assert np.all(line[np.asarray(feat1d)] != 0)

def test_expand_labels_clear_cache():
  labels = np.zeros((32, 32), dtype=np.uint32)
  labels[5, 5] = 1
  ref = edt.expand_labels(labels)
  edt.clear_expand_cache()
  out = edt.expand_labels(labels)
  assert np.array_equal(out, ref)

def test_expand_labels_input_validation():
  # Inputs that would silently corrupt are rejected instead:
  # float labels truncate (0.5 -> background), negative ints reinterpret,
  # 64-bit labels above uint32 range truncate, and non-positive/non-finite
  # anisotropies (or squares overflowing float32) poison the distance field.
  f = np.zeros((5, 5), dtype=np.float32); f[1, 1] = 0.5
  with pytest.raises(ValueError):
    edt.expand_labels(f)
  neg = np.zeros((5, 5), dtype=np.int32); neg[1, 1] = -3
  with pytest.raises(ValueError):
    edt.expand_labels(neg)
  big = np.zeros((5, 5), dtype=np.uint64); big[1, 1] = 2**33
  with pytest.raises(ValueError):
    edt.expand_labels(big)
  ok = np.zeros((5, 5), dtype=np.uint32); ok[1, 1] = 4
  for bad in [(0.0, 1.0), (-1.0, 1.0), (float("nan"), 1.0), (1e30, 1e30),
              (1e-30, 1e-30)]:
    with pytest.raises(ValueError):
      edt.expand_labels(ok, anisotropy=bad)
  # In-range 64-bit labels still work.
  ok64 = np.zeros((5, 5), dtype=np.uint64); ok64[1, 1] = 7
  assert np.all(np.asarray(edt.expand_labels(ok64)) == 7)

def test_expand_labels_small_arrays_parallel():
  # Regression: chunked dispatch used to produce an empty tail chunk whose
  # begin exceeded `total` on small arrays with parallel > 1, making
  # end - begin underflow in the memcpy copy-out (SIGSEGV/SIGBUS). Runs in a
  # subprocess so a regression surfaces as a test failure, not a dead pytest.
  import subprocess, sys, textwrap
  sweep = textwrap.dedent("""
    import numpy as np
    import edt

    rng = np.random.default_rng(0)
    for shape in [(5,), (7, 6), (1, 7, 6), (3, 4, 5), (2, 3, 2, 2)]:
      total = int(np.prod(shape))
      for density in (0.2, 1.0):
        a = np.zeros(shape, np.uint32)
        k = max(1, int(density * total))
        a.ravel()[rng.choice(total, size=k, replace=False)] = \\
          rng.integers(1, 100, k)
        ref = edt.expand_labels(a, parallel=1)
        ref_l, ref_f = edt.expand_labels(a, parallel=1, return_features=True)
        for par in (2, 3, 8):
          out = edt.expand_labels(a, parallel=par)
          assert np.array_equal(out, ref), (shape, density, par)
          lbl, feats = edt.expand_labels(a, parallel=par, return_features=True)
          assert np.array_equal(lbl, ref_l), (shape, density, par)
          assert np.array_equal(feats, ref_f), (shape, density, par)
    raise SystemExit(0)
  """)
  result = subprocess.run([sys.executable, "-c", sweep], timeout=300)
  assert result.returncode == 0

def test_expand_labels_concurrent_threads():
  # expand_labels releases the GIL, so multiple Python threads may run it
  # simultaneously; guard that concurrent parallel calls stay correct and
  # crash-free. A segfault would kill the pytest process, so the stress runs
  # in a subprocess and we assert a clean exit.
  import subprocess, sys, textwrap
  stress = textwrap.dedent("""
    import threading
    import numpy as np
    import edt

    def make(seed, n=256, k=100):
      rng = np.random.default_rng(seed)
      a = np.zeros((n, n), np.uint32)
      ys = rng.integers(0, n, k); xs = rng.integers(0, n, k)
      for i, (y, x) in enumerate(zip(ys, xs), 1):
        a[max(0, y - 4):y + 4, max(0, x - 4):x + 4] = i
      return a

    THREADS, REPS, PAR = 4, 4, 4
    segs = [make(t) for t in range(THREADS)]
    refs = [edt.expand_labels(s, parallel=1) for s in segs]
    errs = []

    def work(seg, ref):
      try:
        for _ in range(REPS):
          lbl = edt.expand_labels(seg, parallel=PAR)
          assert np.array_equal(lbl, ref)
      except BaseException as e:
        errs.append(repr(e))

    ts = [threading.Thread(target=work, args=(s, r)) for s, r in zip(segs, refs)]
    for t in ts: t.start()
    for t in ts: t.join()
    raise SystemExit(1 if errs else 0)
  """)
  result = subprocess.run([sys.executable, "-c", stress], timeout=300)
  assert result.returncode == 0
