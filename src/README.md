# EDT Implementation

Euclidean Distance Transform of labels or connectivity graphs. The distances are computed in `edtnd.hpp`.


## Algorithm Overview

This implementation uses the separable approach from Meijster et al (2002) and Felzenszwalb & Huttenlocher (2012):

**Key insight**: The N-dimensional EDT can be computed as N sequential 1D transforms, one along each axis. Each pass reads the previous pass's output and updates it.

### Pass 0: 1D Distance Along First Axis

For each 1D scanline along axis 0, compute squared distance to nearest segment boundary:

```
Scanline:    [A][A][A][B][B]     (A and B are different labels)
Pass 0:      [1][4][1][1][4]     (squared distance to boundary)
```

Within a segment, distance grows quadratically from each end: 1, 4, 9, 16...

### Passes 1+: Combining Axes

For each later axis, the new squared distance at `y` is the smaller of two values:

- the squared distance to the nearest boundary on this line
- the minimum over all `q` on this line of `f[q] + (w * (y - q))^2`, where `f` is the previous result

Several neighboring lines are solved together. Where distances are short, the minimum is searched directly, no farther than the largest distance still possible. Where they are long, it comes from the lower envelope of parabolas (Felzenszwalb & Huttenlocher). Both are exact.

### Boundaries

A boundary between two labels is found by comparing neighbors. A graph stores the same information as bits, so it can also hold boundaries inside one label.

Between labels, the voxel across the boundary has distance 0, so every later pass sees it. A wall inside a label has no such voxel. After each pass, the loose ends of its walls are therefore carried over to the axes already processed. A graph built from labels has no loose ends, so this costs little.

## API

```python
import edt

# Standard usage: labels → EDT
result = edt.edtsq(labels, parallel=8, black_border=True)

# Or build graph explicitly (useful if computing EDT multiple times)
graph = edt.build_graph(labels, parallel=8)
result = edt.edtsq_graph(graph, parallel=8, black_border=True)

# Custom connectivity via voxel_graph (labels optional)
result = edt.edtsq(voxel_graph=custom_graph)
```

## Graph Format

| Property | Value |
|----------|-------|
| Shape | Same as input labels |
| dtype | uint8 (2D-4D), uint16 (5D+) |
| Background | 0 |
| Foreground marker | bit 0 (0b00000001 = 1) |

**Edge bit encoding** (connectivity to next voxel along each axis):

Formula: `bit_position = 2 * (ndim - 1 - axis) + 1`

| Dimension | Axis 0 | Axis 1 | Axis 2 | Axis 3 | dtype |
|-----------|--------|--------|--------|--------|-------|
| 2D | bit 3 (8) | bit 1 (2) | - | - | uint8 |
| 3D | bit 5 (32) | bit 3 (8) | bit 1 (2) | - | uint8 |
| 4D | bit 7 (128) | bit 5 (32) | bit 3 (8) | bit 1 (2) | uint8 |
| 5D-8D | bit 9+ | ... | ... | ... | uint16 |
| 9D-12D | bit 17+ | ... | ... | ... | uint32 |
| 13D-16D | bit 25+ | ... | ... | ... | uint64 |

Note: Bit 0 is reserved for the foreground marker, so 4D is the maximum for uint8.


## Memory Usage

Let N = number of voxels.

- Output: 4N bytes (float32).
- Labels are read directly. No graph or copy is made.
- A graph takes 1N bytes (uint8) for 1D-4D and 2N bytes (uint16) for 5D-8D.
- Each thread also uses a small buffer, about 200 values per voxel of the longest axis. Graphs with walls inside a label add a list of their loose ends and one slice of the image per thread.

### Voxel Graph Input

When using `voxel_graph` input, the bidirectional cc3d format is translated to the internal ND graph format:

1. **Mask out negative direction bits** - voxel_graph uses 2 bits per axis (positive + negative); ND graph uses only forward edges
2. **Add foreground marker** - bit 0 (0b00000001) is set for non-zero voxels

This creates a temporary uint8 array (1N bytes), but avoids the grid doubling required by the legacy approach. Assuming 16-bit labels (2N memory allocation):

**Peak memory for voxel_graph input**:

| Component | This version | Legacy 2D | Legacy 3D |
|-----------|-------------|-----------|-----------|
| Input voxel_graph | 1N | 1N | 1N |
| Translated ND graph | 1N | - | - |
| Labels (legacy requires) | - | 2N | 2N |
| double_labels (uint8) | - | 4N | 8N |
| Transform on doubled grid | - | 16N | 32N |
| Output (float32) | 4N | 4N | 4N | 
| **Peak** | **6N** | **23N** | **43N** |
| **Theoretical savings** | 1x | 3.8x | 7.2x |

## Implementation Details

### Threading

Each pass is parallelized across independent scanlines using a shared thread pool.

This implementation adds work-based capping to avoid thread overhead on small arrays:
- < 60K voxels: max 4 threads
- < 120K voxels: max 8 threads
- < 400K voxels: max 12 threads

### Axis Processing Order

Both implementations process the innermost axis (stride=1) first, then work outward to larger strides. This ensures sequential memory access patterns in the cache-critical first pass.

## References

- Meijster, A., Roerdink, J.B.T.M., Hesselink, W.H. (2002). "A General Algorithm for Computing Distance Transforms in Linear Time"
- Felzenszwalb, P.F., Huttenlocher, D.P. (2012). "Distance Transforms of Sampled Functions"
- Saito, T., Toriwaki, J. (1994). "New algorithms for Euclidean distance transformation"
