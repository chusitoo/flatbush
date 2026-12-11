# Flatbush for C++

[![Format](https://github.com/chusitoo/flatbush/actions/workflows/format.yml/badge.svg)](https://github.com/chusitoo/flatbush/actions/workflows/format.yml)
[![CppCheck](https://github.com/chusitoo/flatbush/actions/workflows/cppcheck.yml/badge.svg)](https://github.com/chusitoo/flatbush/actions/workflows/cppcheck.yml)
[![CodeQL](https://github.com/chusitoo/flatbush/actions/workflows/codeql.yml/badge.svg)](https://github.com/chusitoo/flatbush/actions/workflows/codeql.yml)
[![Unit Tests](https://github.com/chusitoo/flatbush/actions/workflows/test.yml/badge.svg)](https://github.com/chusitoo/flatbush/actions/workflows/test.yml)
[![Fuzz tests](https://github.com/chusitoo/flatbush/actions/workflows/fuzz.yml/badge.svg)](https://github.com/chusitoo/flatbush/actions/workflows/fuzz.yml)
[![Benchmarks](https://github.com/chusitoo/flatbush/actions/workflows/bench.yml/badge.svg)](https://github.com/chusitoo/flatbush/actions/workflows/bench.yml)

[![GitHub release (latest by date)](https://img.shields.io/github/v/release/chusitoo/flatbush)](https://github.com/chusitoo/flatbush/releases/latest)
[![Conan Center](https://img.shields.io/conan/v/flatbush)](https://conan.io/center/recipes/flatbush)
[![Vcpkg](https://img.shields.io/vcpkg/v/flatbush)](https://vcpkg.io/en/package/flatbush)

A C++ adaptation of the great Flatbush JS library which implements a packed Hilbert R-tree algorithm.

As such, unit tests and benchmarks are largely based on the original source in order to provide a close comparison.

## Acknowledgement

[A very fast static spatial index for 2D points and rectangles in JavaScript](https://github.com/mourner/flatbush) by Vladimir Agafonkin, licensed under [ISC](https://github.com/mourner/flatbush/blob/master/LICENSE)

## Usage

### Create and build the index

```cpp
using namespace flatbush;

// initialize the builder
FlatbushBuilder<double> builder;
// ... or reserve storage for 1000 items
FlatbushBuilder<double> builder(1000);

// fill it with 1000 rectangles
for (const auto& box : boxes) {
    builder.add(box);
}

// points are indexed as zero-area boxes
builder.add(Point<double>{10, 20});

// perform the indexing
auto index = builder.finish();

// inspect the total extent of all indexed items without copying it
const auto& bounds = index.bounds();
```

`finish()` transfers the accumulated boxes into the index and resets the builder, which can
then be filled again to build another independent index.

The constructor count is a reservation rather than a required item count. If it substantially
overestimates the number added, call `builder.trim()` after the final `add()` and before `finish()`
to release excess reserved storage. Trimming reallocates and copies the accumulated boxes, so
`finish()` does not perform it automatically.

### Searching a bounding box

```cpp
// make a bounding box query
Box<double> boundingBox{40, 40, 60, 60};
auto foundIds = index.search(boundingBox);

// make a bounding box query using a filter function 
auto filterEven = [](size_t id, const Box<double>&){ return id % 2 == 0; };
auto evenIds = index.search({40, 40, 60, 60}, filterEven);

// stop after 100 accepted matches
auto firstEvenIds = index.search(boundingBox, filterEven, 100);
```

An omitted limit returns all matches; zero returns none. Results follow tree traversal order.

Filters and distance callbacks must be callable through a const reference.

### Visiting bounding box results

The `search(visitor, bounds, filter, maxResults)` method invokes a callback for each item that `search(bounds, filter, maxResults)`
returns, in the same order, without constructing a result vector. The filter and limit are optional and behave as
above. Return `true` from the callback to continue or `false` to stop immediately. The method returns `false` only when
the callback stopped the traversal, so running out of matches or reaching `maxResults` both return `true`. The visitor
goes first to distinguish it from the filtering overload, `search(bounds, filter, maxResults)`.

```cpp
auto visitor = [](size_t id, const Box<double>& box) {
    process(id, box);
    return shouldContinue();
};
auto completed = index.search(visitor, {40, 40, 60, 60});

// visit at most 100 accepted matches
auto completedEven = index.search(visitor, boundingBox, filterEven, 100);
```

### Checking for collisions

`collides` tells whether any item intersects or touches a box. It gives the same answer as
`!search(bounds, filter, 1).empty()`, but stops at the first match without building a result vector.

```cpp
// can something be placed here without overlapping any item?
auto isFree = !index.collides({10, 10, 20, 20});
```

### Searching for nearest neighbors

```cpp
// make a k-nearest-neighbors query
Point<double> targetPoint{40, 60};
auto neighborIds = index.neighbors(targetPoint);

// make a k-nearest-neighbors query with a maximum result threshold
auto neighborIds = index.neighbors({40, 60}, maxResults);

// make a k-nearest-neighbors query with a maximum result threshold and limit the distance
auto neighborIds = index.neighbors(targetPoint, maxResults, maxDistance);

// make a k-nearest-neighbors query using a filter function
auto filterOdd = [](size_t id, const Box<double>&){ return id % 2 != 0; };
auto oddIds = index.neighbors({40, 60}, maxResults, maxDistance, filterOdd);
```

`maxDistance` may be infinite, in which case no candidates are pruned by distance.
A zero `maxDistance` searches for boxes containing or touching the query point.

### Visiting nearest neighbors

The `neighbors(visitor, point, maxResults, maxDistance, filter, distance)` mthod invokes a callback for each item that
`neighbors(point, maxResults, maxDistance, filter, distance)` returns, in nearest-first order, without constructing a
result vector. Every parameter after the point is optional and behaves as above. The callback receives the item ID,
its box, and its distance in the metric's units: the squared Euclidean distance by default, even though `maxDistance`
is then a radius, or whatever a [distance callback](#searching-for-nearest-neighbors-with-a-custom-metric) returns.
Return `true` to continue or `false` to stop; the method returns `false` only when the callback stopped the traversal,
so running out of matches or reaching `maxResults` both return `true`.

```cpp
auto visitor = [](size_t id, const Box<double>& box, double distanceSquared) {
    process(id, box, distanceSquared);
    return shouldContinue();
};
auto completed = index.neighbors(visitor, targetPoint);

// visit the nearest odd IDs, at most maxResults of them within maxDistance
auto completedOdd = index.neighbors(visitor, {40, 60}, maxResults, maxDistance, filterOdd);
```

### Searching for nearest neighbors with a custom metric

By default, `neighbors` ranks and prunes on the planar Euclidean distance and `maxDistance` is
expressed in index units. Passing a distance callback replaces that metric, in which case
`maxDistance` is compared directly against whatever the callback returns.

```cpp
// e.g. a great-circle metric for a lon/lat index, with maxDistance then given in metres
auto haversine = [](const Point<double>& point, const Box<double>& box) -> double {
    return distanceToBoxInMetres(point, box);
};
auto nearbyIds = index.neighbors({13.4, 52.5}, 10, 5000.0, {}, haversine);
```

The callback must return a **lower bound** of the distance from the point to any point inside the
box, otherwise the traversal prunes and orders on a value it cannot trust. Note that it is invoked
once per visited node box, so it bypasses the SIMD path used by the built-in metric.

### Reconstruct from raw data

```cpp
// get the view to the raw array buffer
auto buffer = index.data();

// then pass the underlying data, specifying the template type
// NOTE: an exception will be thrown if the template is incompatible with the encoded type
auto other = FlatbushBuilder<double>::from(buffer.data(), buffer.size());
// or, move the source vector into the builder
auto vector = std::vector<uint8_t>{buffer.begin(), buffer.end()};
auto other = FlatbushBuilder<double>::from(std::move(vector));
```

`FlatbushBuilder<uint8_t>` also accepts indexes encoded by the JavaScript library with
`Uint8ClampedArray`, since clamping affects writes but not the serialized byte layout.

Like a freshly built index, the copy made by `from(data, size)` places its boxes, which follow the 8-byte header, on a cache line boundary (64 bytes unless [`FLATBUSH_CACHE_LINE_SIZE`](#compiling) says otherwise). Moving a vector in keeps its allocation as is, so its boxes start wherever the allocator happened to place them.

### Reconstruct without copying

`fromView` builds the index directly on top of bytes it does not own, 
so nothing is copied. The buffer stays the caller's responsibility and 
**must outlive the index and remain unchanged**, which makes this the right fit for a memory
mapping or a long-lived buffer shared between several indices.

```cpp
// the index reads these bytes in place; `storage` must outlive `view` and remain unchanged
auto storage = std::vector<uint8_t>{buffer.begin(), buffer.end()};
auto bytes = span<const uint8_t>{storage.data(), storage.size()};
auto view = FlatbushBuilder<double>::fromView(bytes);

// several indices can share one buffer
auto second = FlatbushBuilder<double>::fromView(bytes);
```

Because the boxes are read in place, the buffer must be suitably 
aligned; an exception is thrown otherwise. `isView()` reports whether 
an index borrows its bytes rather than owning them.

Queries run a few percent faster when the boxes start on a cache line boundary, i.e. when the buffer begins 8 bytes before one (`(address + 8) % FLATBUSH_CACHE_LINE_SIZE == 0`). This is not required, but worth arranging when the buffer is allocated or mapped by the caller.

## Compiling
This is a single header library with the aim to support C++11 and up.

The header automatically uses `std::span` in C++20 and later when supported by the standard library, and otherwise uses a minimalistic implementation. No configuration is required for older C++ standards.

Define `FLATBUSH_SPAN` to force the custom implementation, or configure CMake with `-DWITH_SPAN=ON`. The default, `WITH_SPAN=OFF`, uses automatic selection and requires only C++11. Use the same span implementation across translation units that share Flatbush types.

Indexes that own their buffer start the boxes on a 64-byte cache line, and queries prefetch nodes one line at a time. Define `FLATBUSH_CACHE_LINE_SIZE` for targets with other line sizes, e.g. `-DFLATBUSH_CACHE_LINE_SIZE=128` for Apple silicon or POWER. It must be a power of two of at least 8, and the same in every translation unit.

### SIMD Optimizations
The library automatically detects and uses SIMD instructions for improved performance. You can control the SIMD level with the following flags:

| ISA Level | GCC/Clang | MSVC |
|-----------|-----------|------|
| **SSE2** (default on x64) | `-msse2` | `/arch:SSE2` |
| **SSE3** | `-msse3` | N/A |
| **SSE4** | `-msse4`  | N/A |
| **AVX** | `-mavx` | `/arch:AVX` |
| **AVX2** | `-mavx2` | `/arch:AVX2` |
| **AVX512** | `-mavx512f -mavx512bw` | `/arch:AVX512` |

### Unit tests
    
```shell
(cmake -B build/tests -DWITH_TESTS=ON && cmake --build build/tests -j $(nproc) && ./build/tests/unit_test)
```

### Bench tests

```shell
(cmake -B build/bench -DWITH_BENCHMARKS=ON && cmake --build build/bench -j $(nproc) && ./build/bench/bench_test)
```

### Fuzz tests

```shell
(cmake -B build/fuzz -DWITH_FUZZING=ON -DFUZZTEST_FUZZING_MODE=ON && cmake --build build/fuzz -j $(nproc) && ./build/fuzz/fuzz_test)
```

## Performance

On an i7-1185G7 @ 3.00GHz, Win11 version 25H2 / Ubuntu 24.04.2 LTS

bench test | clang 18.1.3  | gcc 13.3.0 | cl 19.51.36260
--- | --- | --- | ---
index 1000000 rectangles: | 55ms | 51ms | 72ms
1000 searches 10%: | 53ms | 57ms | 76ms
1000 searches 1%: | 15ms | 15ms | 17ms
1000 searches 0.01%: | 2ms | 2ms | 2ms
1000 searches of 100 neighbors: | 11ms | 11ms | 12ms
1 searches of 1000000 neighbors: | 58ms | 55ms | 63ms
100000 searches of 1 neighbors: | 106ms | 122ms | 153ms

Runner benchmarks over time for [gcc](https://chusitoo.github.io/flatbush/benchmarks/g++) and [clang](https://chusitoo.github.io/flatbush/benchmarks/clang++)
