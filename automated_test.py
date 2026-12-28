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
  assert np.array_equal(dt, edt.edt(labels, black_border=True))

  dt = edt.edt(labels, voxel_graph=graph, black_border=True, wall_distance=0.5)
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
  assert np.allclose(dt, [
    [1, 1, 1,         1,         1, 1],
    [1, 2, 1.4142135, 1.4142135, 2, 1],
    [1, 2, 1,         1,         2, 1],
    [1, 2, 1.4142135, 1.4142135, 2, 1],
    [1, 1, 1,         1,         1, 1]
  ])

  dt = edt.edt(labels, voxel_graph=graph, black_border=True, wall_distance=0.5)
  assert np.allclose(dt, [
    [0.5, 0.5, 0.5,      0.5,      0.5, 0.5],
    [0.5, 1.5, 1.118034, 1.118034, 1.5, 0.5],
    [0.5, 1.5, 0.5,      0.5,      1.5, 0.5],
    [0.5, 1.5, 1.118034, 1.118034, 1.5, 0.5],
    [0.5, 0.5, 0.5,      0.5,      0.5, 0.5]
  ])

  with pytest.raises(ValueError):
    edt.edt(labels, voxel_graph=graph, wall_distance=0.7)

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




def brute_force_nearest(labels, anisotropy):
  """Squared distance to the nearest nonzero voxel, by checking all of them."""
  w = np.asarray(anisotropy, dtype=np.float64)
  seeds = np.argwhere(labels) * w
  voxels = np.indices(labels.shape).reshape(labels.ndim, -1).T * w
  dist = ((voxels[:, None, :] - seeds[None, :, :]) ** 2).sum(axis=2)
  return dist.min(axis=1).reshape(labels.shape)

def border_distance_sq(shape, anisotropy):
  dist = np.full(shape, np.inf)
  for axis, (n, w) in enumerate(zip(shape, anisotropy)):
    d = np.minimum(np.arange(n) + 1, n - np.arange(n)) * w
    dist = np.minimum(dist, (d ** 2).reshape([-1 if a == axis else 1 for a in range(len(shape))]))
  return dist

def feature_distance_sq(features, anisotropy):
  """Squared distance from each voxel to the voxel that features points at."""
  coords = np.unravel_index(features, features.shape)
  return sum(
    ((c - i) * float(w)) ** 2 
    for c, i, w in zip(coords, np.indices(features.shape), anisotropy)
  )

@pytest.mark.parametrize("order", ("C", "F"))
@pytest.mark.parametrize("parallel", (1, 3))
@pytest.mark.parametrize("shape", (
  (1,), (50,), (1, 1), (1, 40), (40, 1), (37, 45), (150, 40), 
  (13, 17, 11), (4, 60, 35), (5, 6, 7, 8), (3, 4, 2, 5, 3), (2,) * 9,
))
def test_expand_labels(shape, parallel, order):
  rng = np.random.default_rng(len(shape) * 1000 + shape[0])
  for num_seeds in (1, 2, 5, 60):
    for aniso in (np.ones(len(shape)), rng.choice([0.3, 1, 2, 7.5], size=len(shape))):
      labels = np.zeros(shape, dtype=np.uint16)
      labels.flat[rng.integers(labels.size, size=num_seeds)] = rng.integers(1, 2**16, size=num_seeds)
      original = labels.copy()
      labels = np.array(labels, order=order)

      expected = brute_force_nearest(labels, aniso)
      res, features = edt.expand_labels(
        labels, anisotropy=aniso, parallel=parallel, return_features=True
      )
      assert np.array_equal(labels, original)
      assert res.dtype == labels.dtype and res.shape == labels.shape
      assert np.array_equal(res, labels[np.unravel_index(features, shape)])
      assert np.all(res != 0)
      assert np.allclose(feature_distance_sq(features, aniso), expected, rtol=1e-5)
      assert np.array_equal(res, edt.expand_labels(labels, aniso, parallel=parallel))

      border = border_distance_sq(shape, aniso)
      bordered = edt.expand_labels(labels, aniso, black_border=True, parallel=parallel)
      inside, outside = expected < border * 0.9999, expected > border * 1.0001
      assert np.array_equal(bordered[inside], res[inside])
      assert np.all(bordered[outside] == 0)

def test_expand_labels_large():
  # Large enough to use threads and both of the algorithms for a line.
  rng = np.random.default_rng(0)
  for num_seeds in (3, 200, 50000):
    labels = np.zeros((300, 200, 40), dtype=np.uint32)
    labels.flat[rng.choice(labels.size, num_seeds, replace=False)] = np.arange(1, num_seeds + 1)
    aniso = (1.0, 2.5, 6.0)
    expected = ndimage.distance_transform_edt(labels == 0, sampling=aniso)
    res, features = edt.expand_labels(labels, aniso, return_features=True)
    assert np.allclose(np.sqrt(feature_distance_sq(features, aniso)), expected, rtol=1e-5)
    for parallel in (2, 7, 0):
      other, other_features = edt.expand_labels(labels, aniso, parallel=parallel, return_features=True)
      assert np.array_equal(res, other)
      assert np.array_equal(features, other_features)

def test_expand_labels_ties():
  # the voxel in the middle goes to the label that is first in memory
  assert edt.expand_labels(np.array([7, 0, 3])).tolist() == [7, 7, 3]
  assert edt.expand_labels(np.array([7, 0, 0, 3])).tolist() == [7, 7, 3, 3]
  assert edt.expand_labels(np.array([[7], [0], [3]])).ravel().tolist() == [7, 7, 3]
  # black border: a tie with the border stays zero
  assert edt.expand_labels(np.array([0, 7, 0, 0]), black_border=True).tolist() == [0, 7, 7, 0]
  assert edt.expand_labels(np.array([0, 0, 0, 7, 0, 0]), black_border=True).tolist() == [0, 0, 7, 7, 7, 0]

@pytest.mark.parametrize("dtype", INTEGER_TYPES + [np.float32, np.float64, bool, ">i4"])
def test_expand_labels_dtypes(dtype):
  labels = np.zeros((9, 8), dtype=dtype)
  labels[2, 1] = 1
  labels[7, 7] = 100
  if labels.dtype.kind == "i":
    labels[7, 7] = -5
  if labels.dtype.itemsize == 8 and labels.dtype.kind == "u":
    labels[7, 7] = 2**64 - 1
  res = edt.expand_labels(labels)
  assert res.dtype == np.dtype(dtype).newbyteorder("=")
  assert res[0, 0] == labels[2, 1] and res[8, 7] == labels[7, 7]
  assert set(np.unique(res)) == set(np.unique(labels[labels != 0]))

def test_expand_labels_edge_cases():
  assert edt.expand_labels(np.zeros((0, 5), dtype=np.uint8)).shape == (0, 5)

  empty = np.zeros((6, 7), dtype=np.int32)
  res, features = edt.expand_labels(empty, return_features=True)
  assert np.all(res == 0) and np.all(features == 2**32 - 1)

  labels = np.zeros((40, 40), dtype=np.uint8)
  labels[10, 30] = 3
  labels[36, 2] = 4
  strided = labels[::2, ::2]
  assert np.array_equal(edt.expand_labels(strided), edt.expand_labels(strided.copy()))
  read_only = labels.copy()
  read_only.setflags(write=False)
  assert np.array_equal(edt.expand_labels(read_only), edt.expand_labels(labels))
  assert np.array_equal(
    edt.expand_labels(labels, anisotropy=2), edt.expand_labels(labels, anisotropy=(2, 2))
  )

  for bad in (0, -1, np.nan, np.inf, 1e-30, 1e30, (1, 2, 3), (1,), (1, 0)):
    with pytest.raises(ValueError):
      edt.expand_labels(labels, anisotropy=bad)
  with pytest.raises(ValueError):
    edt.expand_labels(np.uint8(1))
  with pytest.raises(TypeError):
    edt.expand_labels(labels.astype(complex))

def test_expand_labels_concurrent_calls():
  from concurrent.futures import ThreadPoolExecutor
  rng = np.random.default_rng(3)
  images = [ rng.integers(0, 500, size=(200, 210)) for _ in range(4) ]
  images = [ np.where(img < 5, img, 0) for img in images ]
  expected = [ edt.expand_labels(img) for img in images ]
  with ThreadPoolExecutor(4) as pool:
    results = list(pool.map(lambda img: edt.expand_labels(img, parallel=3), images * 10))
  for i, res in enumerate(results):
    assert np.array_equal(res, expected[i % 4])

@pytest.mark.parametrize("order", ("C", "F"))
@pytest.mark.parametrize("parallel", (1, 3))
def test_feature_transform(parallel, order):
  rng = np.random.default_rng(5)
  for shape in ((30,), (90, 70), (30, 21, 12), (5, 6, 7, 8)):
    aniso = rng.choice([0.3, 1, 2, 7.5], size=len(shape))
    labels = np.array(rng.random(shape) < 0.02, order=order)
    labels.flat[3] = True
    features, distances = edt.feature_transform(
      labels, aniso, parallel=parallel, return_distances=True
    )
    assert np.all(labels[np.unravel_index(features, shape)])
    expected = np.sqrt(brute_force_nearest(labels, aniso))
    assert np.allclose(distances, expected, rtol=1e-5)
    assert np.allclose(np.sqrt(feature_distance_sq(features, aniso)), expected, rtol=1e-5)
    assert np.array_equal(features, edt.feature_transform(labels, aniso, parallel=parallel))
    _, expected_features = edt.expand_labels(labels, aniso, return_features=True)
    assert np.array_equal(features, expected_features)

def test_feature_transform_empty():
  features, distances = edt.feature_transform(np.zeros((4, 5)), return_distances=True)
  assert np.all(features == 2**32 - 1) and np.all(np.isinf(distances))
  assert edt.feature_transform(np.zeros((0, 5))).shape == (0, 5)

def edt_by_doubling(labels, graph, anisotropy, black_border):
  """
  Reference for wall_distance=0.5. On a grid of twice the resolution, voxels
  lie on even positions and the walls between them on odd ones.
  """
  shape = np.array(labels.shape)
  grid = np.ones(2 * shape + 1, dtype=bool)
  grid[tuple(slice(1, None, 2) for _ in shape)] = labels != 0
  for axis in range(labels.ndim):
    bit = 1 << (2 * (labels.ndim - 1 - axis))
    inner = tuple(slice(0, -1) if a == axis else slice(None) for a in range(labels.ndim))
    walls = tuple(slice(2, -1, 2) if a == axis else slice(1, None, 2) for a in range(labels.ndim))
    grid[walls] = (graph[inner] & bit) != 0
    if black_border:
      for end in (0, -1):
        grid[tuple(end if a == axis else slice(None) for a in range(labels.ndim))] = False
  if grid.all():
    return np.full(labels.shape, np.inf)
  dist = ndimage.distance_transform_edt(grid, sampling=np.asarray(anisotropy) / 2)
  return dist[tuple(slice(1, None, 2) for _ in shape)]

@pytest.mark.parametrize("black_border", (False, True))
@pytest.mark.parametrize("wall_density", (0.0005, 0.05, 0.5))
@pytest.mark.parametrize("shape", ((40, 70), (2, 30), (30, 2), (130, 90), (12, 25, 31), (40, 1, 9)))
def test_voxel_graph_matches_doubled_grid(shape, wall_density, black_border):
  rng = np.random.default_rng(shape[0])
  for density in (0, 0.01):
    labels = (rng.random(shape) >= density).astype(np.uint32) * 5
    aniso = rng.choice([0.5, 1, 3], size=len(shape))
    graph = np.full(shape, 0b111111, dtype=np.uint8)
    for axis in range(len(shape)):
      graph[rng.random(shape) < wall_density] &= 0b111111 ^ (1 << 2 * axis)
    expected = edt_by_doubling(labels, graph, aniso, black_border)
    for parallel in (1, 3):
      res = edt.edt(
        labels, aniso, black_border, parallel, voxel_graph=graph, wall_distance=0.5
      )
      assert np.allclose(res, expected, rtol=1e-5)

def edt_by_brute_force(labels, graph, anisotropy, black_border):
  """Reference for wall_distance=1: a wall counts as the voxel behind it."""
  shape, dims = labels.shape, labels.ndim
  where = np.indices(shape).reshape(dims, -1)
  size = np.reshape(anisotropy, (dims, 1))
  dist = np.full(labels.size, np.inf)
  for q in np.argwhere(labels == 0):
    dist = np.minimum(dist, np.sum(((where - q[:, None]) * size) ** 2, axis=0))
  for axis in range(dims):
    if black_border:
      edge = np.minimum(where[axis] + 1, shape[axis] - where[axis])
      dist = np.minimum(dist, (edge * size[axis]) ** 2)
    forbidden = (graph & (1 << (2 * (dims - 1 - axis)))) == 0
    for p in np.argwhere(forbidden):
      if p[axis] + 1 < shape[axis]:
        offset = where - p[:, None]
        offset[axis] = np.where(offset[axis] <= 0, 1 - offset[axis], offset[axis])
        dist = np.minimum(dist, np.sum((offset * size) ** 2, axis=0))
  return np.sqrt(np.where(labels.ravel() != 0, dist, 0)).reshape(shape)

@pytest.mark.parametrize("black_border", (False, True))
@pytest.mark.parametrize("walls", (1, 3, 30, 400))
@pytest.mark.parametrize("shape", ((30, 70), (2, 40), (40, 2), (9, 12, 11), (30, 1, 5), (3, 25, 9)))
def test_voxel_graph_walls_are_like_labels(shape, walls, black_border):
  rng = np.random.default_rng(walls)
  dims = len(shape)
  for density in (0, 0.01):
    labels = (rng.random(shape) >= density).astype(np.uint32) * 5
    aniso = rng.choice([0.5, 1, 3], size=dims)
    graph = np.full(shape, 0b111111, dtype=np.uint8)
    for _ in range(walls):
      graph[tuple(rng.integers(0, shape))] &= 0b111111 ^ (1 << 2 * int(rng.integers(dims)))
    expected = edt_by_brute_force(labels, graph, aniso, black_border)
    for parallel in (1, 3):
      res = edt.edt(labels, aniso, black_border, parallel, voxel_graph=graph)
      assert np.allclose(res, expected, rtol=1e-5)

@pytest.mark.parametrize("shape", ((60, 80), (20, 30, 25)))
def test_voxel_graph_matches_labels(shape):
  # splitting one label with walls must be the same as using two labels
  labels = np.random.default_rng(1).integers(1, 4, size=[ -(-n // 8) for n in shape ])
  for axis, n in enumerate(shape):
    labels = np.repeat(labels, 8, axis=axis).take(range(n), axis=axis)
  graph = np.full(shape, 0b111111, dtype=np.uint8)
  for axis in range(len(shape)):
    here = tuple(slice(-1) if a == axis else slice(None) for a in range(len(shape)))
    differ = np.diff(labels, axis=axis) != 0
    graph[here][differ] &= 0b111111 ^ (1 << (2 * (len(shape) - 1 - axis)))
  for black_border in (False, True):
    expected = edt.edt(labels, black_border=black_border)
    res = edt.edt(np.ones(shape, dtype=np.uint8), voxel_graph=graph, black_border=black_border)
    assert np.allclose(res, expected, rtol=1e-6)

@pytest.mark.parametrize("wall_distance", (0.5, 1))
def test_voxel_graph_symmetry(wall_distance):
  # a wall must have the same effect whichever axis it is on
  labels = np.ones((9, 9, 9), dtype=np.uint8)
  results = []
  for axis in range(3):
    graph = np.full(labels.shape, 0b111111, dtype=np.uint8)
    graph[4, 4, 4] ^= 1 << (2 * (2 - axis))
    res = edt.edt(labels, voxel_graph=graph, wall_distance=wall_distance)
    results.append(np.moveaxis(res, axis, 0))
  # the two other axes are interchangeable
  for res in results:
    assert np.allclose(res, results[0]) or np.allclose(res, results[0].swapaxes(1, 2))
    assert np.all(np.isfinite(res))

def test_edt_random_labels():
  rng = np.random.default_rng(9)
  for shape in ((70, 90), (300, 5), (20, 33, 41)):
    for num_labels in (1, 3):
      labels = rng.integers(0, num_labels + 1, size=[ -(-n // 7) for n in shape ])
      for axis, n in enumerate(shape):
        labels = np.repeat(labels, 7, axis=axis).take(range(n), axis=axis)
      aniso = rng.choice([0.5, 1, 3], size=len(shape))
      expected = np.zeros(shape)
      for label in range(1, num_labels + 1):
        mask = labels == label
        expected[mask] = ndimage.distance_transform_edt(mask, sampling=aniso)[mask]
      for parallel in (1, 3):
        assert np.allclose(edt.edt(labels, aniso, parallel=parallel), expected, rtol=1e-5)

@pytest.mark.parametrize("order", ("C", "F"))
@pytest.mark.parametrize("black_border", (False, True))
@pytest.mark.parametrize("shape", ((9, 8, 7, 6), (40, 3, 5, 30), (4, 5, 3, 4, 5), (3, 2, 3, 2, 3, 2, 3)))
def test_nd(shape, black_border, order):
  rng = np.random.default_rng(len(shape))
  aniso = tuple(rng.choice([0.5, 1, 3], size=len(shape)))
  for density in (0.3, 0.97):
    labels = np.array(rng.random(shape) < density, order=order) * np.uint32(3)
    padded = np.pad(labels, 1) if black_border else labels
    expected = ndimage.distance_transform_edt(padded, sampling=aniso)
    if black_border:
      expected = expected[(slice(1, -1),) * len(shape)]
    for dtype in (np.uint8, np.int64, np.float32, bool):
      res = edt.edt(labels.astype(dtype), aniso, black_border, parallel=2)
      assert res.dtype == np.float32
      assert np.allclose(res, expected, rtol=1e-5)

    graph = np.full(shape, 2 ** (2 * len(shape)) - 1, dtype=np.uint32, order=order)
    if order == "C":
      for axis in range(len(shape)):
        graph[rng.random(shape) < 0.02] &= ~np.uint32(1 << 2 * axis)
      references = { 1: edt_by_brute_force(labels, graph, aniso, black_border) }
      if labels.size < 3000:
        references[0.5] = edt_by_doubling(labels, graph, aniso, black_border)
    else:
      references = {
        d: edt.edt(labels.T, aniso[::-1], black_border, voxel_graph=graph.T, wall_distance=d).T
        for d in (0.5, 1)
      }
    for wall_distance, expected in references.items():
      res = edt.edt(
        labels, aniso, black_border, parallel=2, voxel_graph=graph, wall_distance=wall_distance
      )
      assert np.allclose(res, expected, rtol=1e-5)

def test_nd_matches_lower_dimensions():
  rng = np.random.default_rng(1)
  labels = rng.integers(0, 4, size=(10, 12, 9)).repeat(3, axis=0).repeat(4, axis=1)
  expected = edt.edt(labels, (1, 2, 3))
  assert np.array_equal(edt.edt(labels[None], (5, 1, 2, 3))[0], expected)
  assert np.array_equal(edt.edt(labels[..., None], (1, 2, 3, 5))[..., 0], expected)
  assert np.array_equal(edt.sdf(labels[None], (5, 1, 2, 3))[0], edt.sdf(labels, (1, 2, 3)))

def test_32_dimensions():
  shape = (1,) * 29 + (5, 1, 7)
  labels = np.ones(shape, dtype=np.uint8)
  labels[(0,) * 32] = 0
  expected = edt.edt(labels.reshape(5, 7))
  assert np.array_equal(edt.edt(labels).reshape(5, 7), expected)
  graph = np.full(shape, 2**64 - 1, dtype=np.uint64)
  assert np.array_equal(edt.edt(labels, voxel_graph=graph).reshape(5, 7), expected)

def test_nd_errors():
  labels = np.ones((2,) * 5, dtype=np.uint8)
  with pytest.raises(TypeError): # needs 10 bits
    edt.edt(labels, voxel_graph=labels)
  with pytest.raises(ValueError):
    edt.edt(labels, voxel_graph=np.ones((2,) * 4 + (3,), dtype=np.uint16))
  with pytest.raises(ValueError):
    edt.edt(labels, anisotropy=(1, 2, 3))
