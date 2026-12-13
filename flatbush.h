/*
MIT License

Copyright (c) 2021 Alex Emirov

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
*/

#ifndef FLATBUSH_FLATBUSH_H
#define FLATBUSH_FLATBUSH_H

#include <algorithm>    // for max, min, sort, inplace_merge
#include <array>        // for array
#include <cmath>        // for isnan
#include <cstdint>      // for uint32_t, uint8_t, uint16_t, int16_t, int32_t, int8_t
#include <cstring>      // for size_t, memcpy
#include <limits>       // for numeric_limits
#include <stdexcept>    // for invalid_argument
#include <string>       // for operator+, to_string, allocator, basic_string, char_traits, string
#include <type_traits>  // for enable_if, is_same, false_type, integral_constant
#include <utility>      // for swap
#include <vector>       // for vector

#if __cplusplus >= 202002L || (defined(_MSVC_LANG) && _MSVC_LANG >= 202002L)
#if defined(__has_include)
#if __has_include(<bit>)
#include <bit>
#endif
#endif
#endif

#ifndef FLATBUSH_SPAN
#if __cplusplus >= 202002L || (defined(_MSVC_LANG) && _MSVC_LANG >= 202002L)
#if defined(__has_include)
#if __has_include(<span>)
#include <span>
#endif
#endif
#endif

#if !defined(__cpp_lib_span) || __cpp_lib_span < 202002L
#define FLATBUSH_SPAN
#endif
#endif

#ifndef FLATBUSH_NODISCARD
#if __cplusplus >= 201703L || (defined(_MSVC_LANG) && _MSVC_LANG >= 201703L)
#define FLATBUSH_NODISCARD [[nodiscard]]
#else
#define FLATBUSH_NODISCARD
#endif
#endif

#ifndef FLATBUSH_CONSTEXPR_14
#if __cplusplus >= 201402L || (defined(_MSVC_LANG) && _MSVC_LANG >= 201402L)
#define FLATBUSH_CONSTEXPR_14 constexpr
#else
#define FLATBUSH_CONSTEXPR_14
#endif
#endif

#ifndef FLATBUSH_CACHE_LINE_SIZE
#define FLATBUSH_CACHE_LINE_SIZE 64
#endif

#define FLATBUSH_USE_AVX512 7
#define FLATBUSH_USE_AVX2 6
#define FLATBUSH_USE_AVX 5
#define FLATBUSH_USE_SSE4 4
#define FLATBUSH_USE_SSSE3 3
#define FLATBUSH_USE_SSE3 2
#define FLATBUSH_USE_SSE2 1

// SIMD intrinsics support detection
#if defined(__AVX512F__) && defined(__AVX512BW__)
#define FLATBUSH_USE_SIMD FLATBUSH_USE_AVX512
#include <immintrin.h>
#pragma message("Detected AVX512 support")
#elif defined(__AVX2__)
#define FLATBUSH_USE_SIMD FLATBUSH_USE_AVX2
#include <immintrin.h>
#pragma message("Detected AVX2 support")
#elif defined(__AVX__)
#define FLATBUSH_USE_SIMD FLATBUSH_USE_AVX
#include <immintrin.h>
#pragma message("Detected AVX support")
#elif defined(__SSE4_1__)
#define FLATBUSH_USE_SIMD FLATBUSH_USE_SSE4
#include <smmintrin.h>
#pragma message("Detected SSE4 support")
#elif defined(__SSSE3__)
#define FLATBUSH_USE_SIMD FLATBUSH_USE_SSSE3
#include <tmmintrin.h>
#pragma message("Detected SSSE3 support")
#elif defined(__SSE3__)
#define FLATBUSH_USE_SIMD FLATBUSH_USE_SSE3
#include <pmmintrin.h>
#pragma message("Detected SSE3 support")
#elif defined(__SSE2__) || (defined(_MSC_VER) && (defined(_M_X64) || (defined(_M_IX86_FP) && _M_IX86_FP >= 2)))
#define FLATBUSH_USE_SIMD FLATBUSH_USE_SSE2
#include <emmintrin.h>
#pragma message("Detected SSE2 support")
#endif

#if defined(FLATBUSH_USE_SIMD)
#pragma message("Using SIMD intrinsics")
#ifdef _MSC_VER
#include <intrin.h>
#endif
#endif

namespace flatbush {
#ifndef FLATBUSH_SPAN
using std::span;
#else
template <typename Type>
class span {
  Type* mPtr = nullptr;
  size_t mLen = 0;

 public:
  constexpr span() noexcept = default;
  constexpr span(Type* iPtr, size_t iLen) noexcept : mPtr { iPtr }, mLen { iLen } {}
  FLATBUSH_NODISCARD FLATBUSH_CONSTEXPR_14 Type& operator[](size_t iIndex) noexcept { return mPtr[iIndex]; }
  FLATBUSH_NODISCARD constexpr Type const& operator[](size_t iIndex) const noexcept { return mPtr[iIndex]; }
  FLATBUSH_NODISCARD constexpr const Type* data() const noexcept { return mPtr; }
  FLATBUSH_NODISCARD constexpr size_t size() const noexcept { return mLen; }
  FLATBUSH_NODISCARD constexpr bool empty() const noexcept { return mLen == 0; }
  FLATBUSH_NODISCARD FLATBUSH_CONSTEXPR_14 Type* begin() noexcept { return mPtr; }
  FLATBUSH_NODISCARD constexpr const Type* begin() const noexcept { return mPtr; }
  FLATBUSH_NODISCARD FLATBUSH_CONSTEXPR_14 Type* end() noexcept { return mPtr + mLen; }
  FLATBUSH_NODISCARD constexpr const Type* end() const noexcept { return mPtr + mLen; }
};
#endif  // FLATBUSH_SPAN

using NarrowIndexType = uint16_t;
using WideIndexType = uint32_t;
constexpr auto gNarrowIndexSize = sizeof(NarrowIndexType);
constexpr auto gWideIndexSize = sizeof(WideIndexType);
constexpr double gMaxHilbert = std::numeric_limits<uint16_t>::max();
constexpr auto gMaxDistance = std::numeric_limits<double>::infinity();
constexpr auto gMaxResults = std::numeric_limits<size_t>::max();
constexpr auto gInvalidArrayType = std::numeric_limits<uint8_t>::max();
constexpr auto gMinNodeSize = uint16_t { 2 };
constexpr auto gMaxNodeSize = std::numeric_limits<uint16_t>::max();
constexpr auto gMaxNumNodes = gMaxNodeSize / 4UL;
constexpr auto gDefaultNodeSize = 16UL;
constexpr auto gHeaderByteSize = 8UL;
constexpr uint8_t gValidityFlag = 0xfb;
constexpr uint8_t gVersion = 3;  // serialized format version

template <typename ArrayType>
struct Box {
  ArrayType mMinX;
  ArrayType mMinY;
  ArrayType mMaxX;
  ArrayType mMaxY;

  template <typename OtherType>
  constexpr explicit operator Box<OtherType>() const {
    return Box<OtherType> { static_cast<OtherType>(mMinX),
                            static_cast<OtherType>(mMinY),
                            static_cast<OtherType>(mMaxX),
                            static_cast<OtherType>(mMaxY) };
  }
};

template <typename ArrayType>
struct Point {
  ArrayType mX;
  ArrayType mY;

  template <typename OtherType>
  constexpr explicit operator Point<OtherType>() const {
    return Point<OtherType> { static_cast<OtherType>(mX), static_cast<OtherType>(mY) };
  }
};

namespace detail {

#if defined(__cpp_lib_bit_cast) && __cpp_lib_bit_cast >= 201806L
using std::bit_cast;
#else
// From https://www.boost.org/doc/libs/1_81_0/boost/core/bit.hpp (modified)
template <class To, class From>
inline To bit_cast(const From& from) noexcept {
  static_assert(std::is_trivially_copyable<From>::value, "From type must be trivially copyable");
  static_assert(std::is_trivially_copyable<To>::value, "To type must be trivially copyable");
  static_assert(sizeof(To) == sizeof(From), "Cannot cast types of different size");

  To to;
  std::memcpy(&to, &from, sizeof(To));
  return to;
}
#endif

template <typename Type>
inline Type readUnaligned(const uint8_t* iData) noexcept {
  static_assert(std::is_trivially_copyable<Type>::value, "Type must be trivially copyable");

  Type wValue;
  std::memcpy(&wValue, iData, sizeof(wValue));
  return wValue;
}

template <typename Type>
inline typename std::enable_if<std::is_floating_point<Type>::value, bool>::type isNan(Type iValue) noexcept {
  return std::isnan(iValue);
}

template <typename Type>
constexpr typename std::enable_if<!std::is_floating_point<Type>::value, bool>::type isNan(Type) noexcept {
  return false;
}

static_assert((FLATBUSH_CACHE_LINE_SIZE) > 0, "FLATBUSH_CACHE_LINE_SIZE must be positive");
constexpr auto kCacheLineSize = static_cast<size_t>(FLATBUSH_CACHE_LINE_SIZE);
static_assert(kCacheLineSize >= 8U && (kCacheLineSize & (kCacheLineSize - 1U)) == 0U,
              "FLATBUSH_CACHE_LINE_SIZE must be a power of two, and at least 8 to keep boxes aligned");

constexpr size_t alignedCapacity(size_t iDataSize) noexcept {
  return iDataSize > std::numeric_limits<size_t>::max() - (kCacheLineSize - 1UL) ? iDataSize
                                                                                 : iDataSize + (kCacheLineSize - 1UL);
}

// Reserves room for serialized bytes plus any leading pad needed so the boxes, which follow the
// header, start on a cache line, and returns that pad. Allocators never align the +8 byte offset.
inline size_t reserveAligned(std::vector<uint8_t>& ioData, size_t iDataSize) {
  ioData.reserve(alignedCapacity(iDataSize));
  return (kCacheLineSize - (bit_cast<uintptr_t>(ioData.data()) + gHeaderByteSize) % kCacheLineSize) % kCacheLineSize;
}

template <typename MaskType>
inline
    typename std::enable_if<std::is_unsigned<MaskType>::value && (sizeof(MaskType) <= sizeof(uint32_t)), size_t>::type
    lowestSetBitIndex(MaskType iMask) noexcept {
#if defined(__GNUC__) || defined(__clang__)
  return static_cast<size_t>(__builtin_ctz(static_cast<uint32_t>(iMask)));
#elif defined(_MSC_VER) && defined(FLATBUSH_USE_SIMD)
  unsigned long wBitIndex;
  _BitScanForward(&wBitIndex, iMask);
  return static_cast<size_t>(wBitIndex);
#else
  size_t wBitIndex = 0UL;
  for (; (iMask & 1U) == 0U; iMask >>= 1U) {
    ++wBitIndex;
  }
  return wBitIndex;
#endif
}

template <typename MaskType>
inline
    typename std::enable_if<std::is_unsigned<MaskType>::value && (sizeof(MaskType) == sizeof(uint64_t)), size_t>::type
    lowestSetBitIndex(MaskType iMask) noexcept {
#if defined(__GNUC__) || defined(__clang__)
  return static_cast<size_t>(__builtin_ctzll(static_cast<uint64_t>(iMask)));
#elif defined(_MSC_VER) && defined(_M_X64)
  unsigned long wBitIndex;
  _BitScanForward64(&wBitIndex, iMask);
  return static_cast<size_t>(wBitIndex);
#else
  size_t wBitIndex = 0UL;
  for (; (iMask & 1U) == 0U; iMask >>= 1U) {
    ++wBitIndex;
  }
  return wBitIndex;
#endif
}

template <typename MaskType>
inline
    typename std::enable_if<std::is_unsigned<MaskType>::value && (sizeof(MaskType) <= sizeof(uint32_t)), size_t>::type
    highestSetBitIndex(MaskType iMask) noexcept {
#if defined(__GNUC__) || defined(__clang__)
  return static_cast<size_t>(std::numeric_limits<uint32_t>::digits - 1 - __builtin_clz(static_cast<uint32_t>(iMask)));
#elif defined(_MSC_VER) && defined(FLATBUSH_USE_SIMD)
  unsigned long wBitIndex;
  _BitScanReverse(&wBitIndex, iMask);
  return static_cast<size_t>(wBitIndex);
#else
  size_t wBitIndex = 0UL;
  for (; iMask > 1U; iMask >>= 1U) {
    ++wBitIndex;
  }
  return wBitIndex;
#endif
}

template <typename MaskType>
inline
    typename std::enable_if<std::is_unsigned<MaskType>::value && (sizeof(MaskType) == sizeof(uint64_t)), size_t>::type
    highestSetBitIndex(MaskType iMask) noexcept {
#if defined(__GNUC__) || defined(__clang__)
  return static_cast<size_t>(std::numeric_limits<unsigned long long>::digits - 1 -
                             __builtin_clzll(static_cast<unsigned long long>(iMask)));
#elif defined(_MSC_VER) && defined(_M_X64)
  unsigned long wBitIndex;
  _BitScanReverse64(&wBitIndex, iMask);
  return static_cast<size_t>(wBitIndex);
#else
  size_t wBitIndex = 0UL;
  for (; iMask > 1U; iMask >>= 1U) {
    ++wBitIndex;
  }
  return wBitIndex;
#endif
}

// A node is walked start to end, but it spans several cache lines and is reached by pointer
// chasing, so every line is requested up front rather than waiting for the stride detector
template <typename BoxType>
inline void prefetchNode(const BoxType* iBoxes, size_t iCount) noexcept {
  static constexpr size_t kBoxSize = sizeof(BoxType);
  static constexpr size_t kStride = (kCacheLineSize < kBoxSize) ? 1UL : kCacheLineSize / kBoxSize;

  for (size_t wIdx = 0; wIdx < iCount; wIdx += kStride) {
#if defined(__GNUC__) || defined(__clang__)
    __builtin_prefetch(iBoxes + wIdx, 0, 3);
#elif defined(_MSC_VER) && defined(FLATBUSH_USE_SIMD)
    _mm_prefetch(bit_cast<const char*>(iBoxes + wIdx), _MM_HINT_T0);
#else
    (void)iBoxes;  // maybe unused
#endif
  }
}

FLATBUSH_CONSTEXPR_14 inline uint32_t Interleave(uint32_t v) noexcept {
  v = (v | (v << 8U)) & 0x00FF00FF;
  v = (v | (v << 4U)) & 0x0F0F0F0F;
  v = (v | (v << 2U)) & 0x33333333;
  v = (v | (v << 1U)) & 0x55555555;
  return v;
}

// From https://github.com/rawrunprotected/hilbert_curves (public domain)
FLATBUSH_CONSTEXPR_14 inline uint32_t HilbertXYToIndex(uint32_t x, uint32_t y) noexcept {
  // Initial prefix scan round, prime with x and y
  uint32_t a = x ^ y;
  uint32_t b = 0xFFFF ^ a;
  uint32_t c = 0xFFFF ^ (x | y);
  uint32_t d = x & (y ^ 0xFFFF);
  uint32_t A = a | (b >> 1U);
  uint32_t B = (a >> 1U) ^ a;
  uint32_t C = ((c >> 1U) ^ (b & (d >> 1U))) ^ c;
  uint32_t D = ((a & (c >> 1U)) ^ (d >> 1U)) ^ d;

  a = A;
  b = B;
  c = C;
  d = D;
  A = ((a & (a >> 2U)) ^ (b & (b >> 2U)));
  B = ((a & (b >> 2U)) ^ (b & ((a ^ b) >> 2U)));
  C ^= ((a & (c >> 2U)) ^ (b & (d >> 2U)));
  D ^= ((b & (c >> 2U)) ^ ((a ^ b) & (d >> 2U)));

  a = A;
  b = B;
  c = C;
  d = D;
  A = ((a & (a >> 4U)) ^ (b & (b >> 4U)));
  B = ((a & (b >> 4U)) ^ (b & ((a ^ b) >> 4U)));
  C ^= ((a & (c >> 4U)) ^ (b & (d >> 4U)));
  D ^= ((b & (c >> 4U)) ^ ((a ^ b) & (d >> 4U)));

  // Final round and projection
  a = A;
  b = B;
  c = C;
  d = D;
  C ^= ((a & (c >> 8U)) ^ (b & (d >> 8U)));
  D ^= ((b & (c >> 8U)) ^ ((a ^ b) & (d >> 8U)));

  // Undo transformation prefix scan
  a = C ^ (C >> 1U);
  b = D ^ (D >> 1U);

  // Recover index bits
  const auto i0 = x ^ y;
  const auto i1 = b | (0xFFFF ^ (i0 | a));

  return (Interleave(i1) << 1U) | Interleave(i0);
}

template <typename ArrayType>
constexpr uint8_t arrayTypeIndex() noexcept {
  return std::is_same<ArrayType, int8_t>::value     ? uint8_t { 0 }
         : std::is_same<ArrayType, uint8_t>::value  ? uint8_t { 1 }
         : std::is_same<ArrayType, int16_t>::value  ? uint8_t { 3 }
         : std::is_same<ArrayType, uint16_t>::value ? uint8_t { 4 }
         : std::is_same<ArrayType, int32_t>::value  ? uint8_t { 5 }
         : std::is_same<ArrayType, uint32_t>::value ? uint8_t { 6 }
         : std::is_same<ArrayType, float>::value    ? uint8_t { 7 }
         : std::is_same<ArrayType, double>::value   ? uint8_t { 8 }
                                                    : gInvalidArrayType;
}

template <typename ArrayType>
constexpr bool isArrayTypeCompatible(size_t iIndex) noexcept {
  // Uint8ClampedArray only changes JS writes; its serialized bytes have uint8_t layout
  return iIndex == arrayTypeIndex<ArrayType>() || (std::is_same<ArrayType, uint8_t>::value && iIndex == 2UL);
}

inline const char* arrayTypeName(size_t iIndex) noexcept {
  static constexpr auto kUnknownType = "unknown";
  static constexpr auto kArrayTypeNames = std::array<const char*, 9> { "int8_t",   "uint8_t",  "uint8_t",
                                                                       "int16_t",  "uint16_t", "int32_t",
                                                                       "uint32_t", "float",    "double" };
  return iIndex < kArrayTypeNames.size() ? kArrayTypeNames.at(iIndex) : kUnknownType;
}

template <typename ArrayType>
inline size_t approximateResultsSize(const Box<ArrayType>& iBoxIndex,
                                     const Box<ArrayType>& iBoxSearch,
                                     const size_t iNumItems) {
  const auto wBoundsIndex = static_cast<const Box<double>>(iBoxIndex);
  const auto wBoundsSearch = static_cast<const Box<double>>(iBoxSearch);

  // Calculate index area
  const auto wIndexWidth = wBoundsIndex.mMaxX - wBoundsIndex.mMinX;
  const auto wIndexHeight = wBoundsIndex.mMaxY - wBoundsIndex.mMinY;
  const auto wIndexArea = wIndexWidth * wIndexHeight;

  // Calculate search area
  const auto wSearchWidth = wBoundsSearch.mMaxX - wBoundsSearch.mMinX;
  const auto wSearchHeight = wBoundsSearch.mMaxY - wBoundsSearch.mMinY;
  const auto wSearchArea = wSearchWidth * wSearchHeight;

  if (wIndexWidth <= 0 || wIndexHeight <= 0 || wIndexArea <= 0 || wSearchWidth <= 0 || wSearchHeight <= 0 ||
      !std::isfinite(wSearchWidth) || !std::isfinite(wSearchHeight) || !std::isfinite(wSearchArea) ||
      wSearchArea <= 0) {
    return 0UL;
  }

  // Approximate results size based as ratio of areas, assuming uniform distribution
  const auto wAreaRatio = wSearchArea / wIndexArea;
  if (!std::isfinite(wAreaRatio) || wAreaRatio > 1.0) {
    return iNumItems;
  }

  return static_cast<size_t>(static_cast<double>(iNumItems) * std::min(1.0, wAreaRatio * 1.5));
}

template <typename ArrayType>
constexpr bool boxesIntersect(const Box<ArrayType>& iQuery, const Box<ArrayType>& iBox) noexcept {
  // Bitwise or instead of logical or: the four comparisons are cheap and independent,
  // so evaluating them all beats short circuiting on unpredictable data
  // cppcheck-suppress bitwiseOnBoolean
  return !((iQuery.mMaxX < iBox.mMinX) | (iQuery.mMaxY < iBox.mMinY) | (iQuery.mMinX > iBox.mMaxX) |
           (iQuery.mMinY > iBox.mMaxY));
}

// True when the query swallows the box whole, so every descendant of it matches
template <typename ArrayType>
constexpr bool boxContains(const Box<ArrayType>& iQuery, const Box<ArrayType>& iBox) noexcept {
  // cppcheck-suppress bitwiseOnBoolean
  return !((iQuery.mMinX > iBox.mMinX) | (iQuery.mMinY > iBox.mMinY) | (iQuery.mMaxX < iBox.mMaxX) |
           (iQuery.mMaxY < iBox.mMaxY));
}

template <typename ArrayType>
FLATBUSH_CONSTEXPR_14 inline void updateBounds(Box<ArrayType>& ioSrc, const Box<ArrayType>& iBox) noexcept {
  // Only float and double specialize below; hand-vectorising the integer types measured no
  // faster here, and slower for 8-bit boxes, which fit in a general purpose register anyway
  ioSrc.mMinX = std::min(ioSrc.mMinX, iBox.mMinX);
  ioSrc.mMinY = std::min(ioSrc.mMinY, iBox.mMinY);
  ioSrc.mMaxX = std::max(ioSrc.mMaxX, iBox.mMaxX);
  ioSrc.mMaxY = std::max(ioSrc.mMaxY, iBox.mMaxY);
}

template <typename ArrayType>
FLATBUSH_CONSTEXPR_14 inline double axisDistance(ArrayType iValue, ArrayType iMin, ArrayType iMax) noexcept {
  const auto wValue = static_cast<double>(iValue);
  const auto wMin = static_cast<double>(iMin);
  const auto wMax = static_cast<double>(iMax);
  return std::max(0.0, std::max(wMin - wValue, wValue - wMax));
}

template <typename ArrayType>
constexpr bool acceptAllFilter(size_t, const Box<ArrayType>&) noexcept {
  return true;
}

template <typename ArrayType>
FLATBUSH_CONSTEXPR_14 inline double computeDistanceSquared(const Point<ArrayType>& iPoint,
                                                           const Box<ArrayType>& iBox) noexcept {
  const auto wDistX = axisDistance(iPoint.mX, iBox.mMinX, iBox.mMaxX);
  const auto wDistY = axisDistance(iPoint.mY, iBox.mMinY, iBox.mMaxY);
  return wDistX * wDistX + wDistY * wDistY;
}

template <typename ArrayType>
FLATBUSH_CONSTEXPR_14 inline double computeMaxDistanceSquared(const Point<ArrayType>& iPoint,
                                                              const Box<ArrayType>& iBox) noexcept {
  const auto wX = static_cast<double>(iPoint.mX);
  const auto wY = static_cast<double>(iPoint.mY);
  const auto wDistX = std::max(wX - static_cast<double>(iBox.mMinX), static_cast<double>(iBox.mMaxX) - wX);
  const auto wDistY = std::max(wY - static_cast<double>(iBox.mMinY), static_cast<double>(iBox.mMaxY) - wY);
  return wDistX * wDistX + wDistY * wDistY;
}

#if defined(FLATBUSH_USE_SIMD)
static constexpr auto kShuffleUnpackLo = _MM_SHUFFLE(1, 0, 1, 0);
static constexpr auto kShuffleUnpackHi = _MM_SHUFFLE(3, 2, 3, 2);
static constexpr auto kShuffleBlendMinMax = _MM_SHUFFLE(3, 2, 1, 0);
static const auto kOffset32 = _mm_set1_epi32(std::numeric_limits<int32_t>::min());
static const auto kUnsignedBiasPd = _mm_set1_pd(2147483648.0);
static const auto kZeroPd = _mm_setzero_pd();

#if FLATBUSH_USE_SIMD >= FLATBUSH_USE_AVX512
static const auto kLaneIndices32 = _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
// clang-format off
static const auto kLaneIndices16 = _mm512_set_epi16(31, 30, 29, 28, 27, 26, 25, 24, 23, 22, 21, 20, 19, 18, 17, 16,
                                                    15, 14, 13, 12, 11, 10,  9,  8,  7,  6,  5,  4,  3,  2,  1,  0);
// clang-format on
#elif FLATBUSH_USE_SIMD >= FLATBUSH_USE_AVX2
static const auto kWideIndexBias = _mm256_set1_epi32(std::numeric_limits<int32_t>::min());
static const auto kLaneIndices32 = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
static const auto kLaneIndices16 = _mm256_setr_epi16(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
static const auto kNarrowIndexBias = _mm256_set1_epi16(std::numeric_limits<int16_t>::min());
#else
static const auto kLaneIndices16 = _mm_setr_epi16(0, 1, 2, 3, 4, 5, 6, 7);
static const auto kNarrowIndexBias = _mm_set1_epi16(std::numeric_limits<int16_t>::min());
#endif

// True when no lane of a comparison mask is set
inline bool isNoneSet(__m128 iMask) noexcept {
#if FLATBUSH_USE_SIMD >= FLATBUSH_USE_AVX
  return _mm_testz_ps(iMask, iMask) != 0;
#else
  return _mm_movemask_ps(iMask) == 0;
#endif
}

template <>
inline bool boxesIntersect<float>(const Box<float>& iQuery, const Box<float>& iBox) noexcept {
  const auto wQuery = _mm_loadu_ps(&iQuery.mMinX);
  const auto wBox = _mm_loadu_ps(&iBox.mMinX);
  const auto wMin = _mm_shuffle_ps(wQuery, wBox, kShuffleUnpackLo);
  const auto wMax = _mm_shuffle_ps(wBox, wQuery, kShuffleUnpackHi);
  return isNoneSet(_mm_cmplt_ps(wMax, wMin));
}

template <>
inline bool boxesIntersect<double>(const Box<double>& iQuery, const Box<double>& iBox) noexcept {
#if FLATBUSH_USE_SIMD >= FLATBUSH_USE_AVX
  // Assembling the halves costs a load port instead of the lane-crossing shuffle port
  const auto wMax = _mm256_set_m128d(_mm_loadu_pd(&iBox.mMaxX), _mm_loadu_pd(&iQuery.mMaxX));
  const auto wMin = _mm256_set_m128d(_mm_loadu_pd(&iQuery.mMinX), _mm_loadu_pd(&iBox.mMinX));
  return _mm256_movemask_pd(_mm256_cmp_pd(wMax, wMin, _CMP_LT_OQ)) == 0;
#else
  const auto wCmpMax = _mm_cmplt_pd(_mm_loadu_pd(&iQuery.mMaxX), _mm_loadu_pd(&iBox.mMinX));
  const auto wCmpMin = _mm_cmpgt_pd(_mm_loadu_pd(&iQuery.mMinX), _mm_loadu_pd(&iBox.mMaxX));
  return _mm_movemask_pd(_mm_or_pd(wCmpMax, wCmpMin)) == 0;
#endif
}

// Disjoint iff any lane of [bMaxX qMaxX bMaxY qMaxY] < [qMinX bMinX qMinY bMinY].
// Narrower integers reach this through the scalar template above: their whole box fits in a
// general purpose register, so the shuffling needed to vectorise costs more than it saves.
inline bool boxesIntersectForIntegral(__m128i iQuery, __m128i iBox) noexcept {
  const auto wMin = _mm_unpacklo_epi32(iQuery, iBox);
  const auto wMax = _mm_unpackhi_epi32(iBox, iQuery);
  return isNoneSet(_mm_castsi128_ps(_mm_cmplt_epi32(wMax, wMin)));
}

template <>
inline bool boxesIntersect<int32_t>(const Box<int32_t>& iQuery, const Box<int32_t>& iBox) noexcept {
  return boxesIntersectForIntegral(_mm_loadu_si128(bit_cast<const __m128i*>(&iQuery.mMinX)),
                                   _mm_loadu_si128(bit_cast<const __m128i*>(&iBox.mMinX)));
}

template <>
inline bool boxesIntersect<uint32_t>(const Box<uint32_t>& iQuery, const Box<uint32_t>& iBox) noexcept {
  // Biasing into the signed domain turns the signed compare into an unsigned one
  return boxesIntersectForIntegral(_mm_add_epi32(_mm_loadu_si128(bit_cast<const __m128i*>(&iQuery.mMinX)), kOffset32),
                                   _mm_add_epi32(_mm_loadu_si128(bit_cast<const __m128i*>(&iBox.mMinX)), kOffset32));
}

template <>
inline void updateBounds<float>(Box<float>& ioSrc, const Box<float>& iBox) noexcept {
  const auto wCur = _mm_loadu_ps(&ioSrc.mMinX);
  const auto wNew = _mm_loadu_ps(&iBox.mMinX);
  const auto wMins = _mm_min_ps(wCur, wNew);
  const auto wMaxs = _mm_max_ps(wCur, wNew);
#if FLATBUSH_USE_SIMD >= FLATBUSH_USE_SSE4
  _mm_storeu_ps(&ioSrc.mMinX, _mm_blend_ps(wMins, wMaxs, 0xC));
#else
  _mm_storeu_ps(&ioSrc.mMinX, _mm_shuffle_ps(wMins, wMaxs, kShuffleBlendMinMax));
#endif
}

template <>
inline void updateBounds<double>(Box<double>& ioSrc, const Box<double>& iBox) noexcept {
#if FLATBUSH_USE_SIMD >= FLATBUSH_USE_AVX
  const auto wCur = _mm256_loadu_pd(&ioSrc.mMinX);
  const auto wNew = _mm256_loadu_pd(&iBox.mMinX);
  const auto wMins = _mm256_min_pd(wCur, wNew);
  const auto wMaxs = _mm256_max_pd(wCur, wNew);
  _mm256_storeu_pd(&ioSrc.mMinX, _mm256_blend_pd(wMins, wMaxs, 0xC));
#else
  _mm_storeu_pd(&ioSrc.mMinX, _mm_min_pd(_mm_loadu_pd(&ioSrc.mMinX), _mm_loadu_pd(&iBox.mMinX)));
  _mm_storeu_pd(&ioSrc.mMaxX, _mm_max_pd(_mm_loadu_pd(&ioSrc.mMaxX), _mm_loadu_pd(&iBox.mMaxX)));
#endif
}

inline double computeDistanceSquaredPd(__m128d iBoxMin, __m128d iBoxMax, __m128d iPoint) noexcept {
  // Compute axis distances - using max to clamp to zero
  const auto wDist = _mm_max_pd(kZeroPd, _mm_max_pd(_mm_sub_pd(iBoxMin, iPoint), _mm_sub_pd(iPoint, iBoxMax)));
  // Square and sum
  const auto wDistSq = _mm_mul_pd(wDist, wDist);
  const auto wResult = _mm_add_sd(wDistSq, _mm_unpackhi_pd(wDistSq, wDistSq));
  return _mm_cvtsd_f64(wResult);
}

inline double computeDistanceSquaredEpi32(__m128i iBox, __m128i iPoint) noexcept {
  return computeDistanceSquaredPd(_mm_cvtepi32_pd(iBox),
                                  _mm_cvtepi32_pd(_mm_srli_si128(iBox, 8)),
                                  _mm_cvtepi32_pd(iPoint));
}

template <>
inline double computeDistanceSquared<double>(const Point<double>& iPoint, const Box<double>& iBox) noexcept {
  // Two half loads beat a full load plus extractf128: same cache line, and no shuffle
  return computeDistanceSquaredPd(_mm_loadu_pd(&iBox.mMinX), _mm_loadu_pd(&iBox.mMaxX), _mm_loadu_pd(&iPoint.mX));
}

template <>
inline double computeDistanceSquared<float>(const Point<float>& iPoint, const Box<float>& iBox) noexcept {
  // Widen before subtracting so neither the difference nor its square overflows float
  const auto wBox = _mm_loadu_ps(&iBox.mMinX);
  return computeDistanceSquaredPd(_mm_cvtps_pd(wBox),
                                  _mm_cvtps_pd(_mm_movehl_ps(wBox, wBox)),
                                  _mm_cvtps_pd(_mm_castpd_ps(_mm_load_sd(bit_cast<const double*>(&iPoint.mX)))));
}

template <>
inline double computeDistanceSquared<int8_t>(const Point<int8_t>& iPoint, const Box<int8_t>& iBox) noexcept {
  const auto wWiden = [](__m128i iValues) noexcept {
#if FLATBUSH_USE_SIMD >= FLATBUSH_USE_SSE4
    return _mm_cvtepi8_epi32(iValues);
#else
    const auto wSign8 = _mm_cmpgt_epi8(_mm_setzero_si128(), iValues);
    const auto wValues16 = _mm_unpacklo_epi8(iValues, wSign8);
    return _mm_unpacklo_epi16(wValues16, _mm_srai_epi16(wValues16, 15));
#endif
  };

  return computeDistanceSquaredEpi32(wWiden(_mm_loadu_si32(&iBox.mMinX)), wWiden(_mm_loadu_si16(&iPoint.mX)));
}

template <>
inline double computeDistanceSquared<uint8_t>(const Point<uint8_t>& iPoint, const Box<uint8_t>& iBox) noexcept {
  const auto wWiden = [](__m128i iValues) noexcept {
#if FLATBUSH_USE_SIMD >= FLATBUSH_USE_SSE4
    return _mm_cvtepu8_epi32(iValues);
#else
    const auto wValues16 = _mm_unpacklo_epi8(iValues, _mm_setzero_si128());
    return _mm_unpacklo_epi16(wValues16, _mm_setzero_si128());
#endif
  };

  return computeDistanceSquaredEpi32(wWiden(_mm_loadu_si32(&iBox.mMinX)), wWiden(_mm_loadu_si16(&iPoint.mX)));
}

template <>
inline double computeDistanceSquared<int16_t>(const Point<int16_t>& iPoint, const Box<int16_t>& iBox) noexcept {
  const auto wWiden = [](__m128i iValues) noexcept {
#if FLATBUSH_USE_SIMD >= FLATBUSH_USE_SSE4
    return _mm_cvtepi16_epi32(iValues);
#else
    return _mm_unpacklo_epi16(iValues, _mm_srai_epi16(iValues, 15));
#endif
  };

  return computeDistanceSquaredEpi32(wWiden(_mm_loadl_epi64(bit_cast<const __m128i*>(&iBox.mMinX))),
                                     wWiden(_mm_loadu_si32(&iPoint.mX)));
}

template <>
inline double computeDistanceSquared<uint16_t>(const Point<uint16_t>& iPoint, const Box<uint16_t>& iBox) noexcept {
  const auto wWiden = [](__m128i iValues) noexcept {
#if FLATBUSH_USE_SIMD >= FLATBUSH_USE_SSE4
    return _mm_cvtepu16_epi32(iValues);
#else
    return _mm_unpacklo_epi16(iValues, _mm_setzero_si128());
#endif
  };

  return computeDistanceSquaredEpi32(wWiden(_mm_loadl_epi64(bit_cast<const __m128i*>(&iBox.mMinX))),
                                     wWiden(_mm_loadu_si32(&iPoint.mX)));
}

template <>
inline double computeDistanceSquared<int32_t>(const Point<int32_t>& iPoint, const Box<int32_t>& iBox) noexcept {
  const auto wBox = _mm_loadu_si128(bit_cast<const __m128i*>(&iBox.mMinX));
  return computeDistanceSquaredEpi32(wBox, _mm_loadl_epi64(bit_cast<const __m128i*>(&iPoint.mX)));
}

template <>
inline double computeDistanceSquared<uint32_t>(const Point<uint32_t>& iPoint, const Box<uint32_t>& iBox) noexcept {
  const auto wWiden = [](__m128i iValues) noexcept {
    return _mm_add_pd(_mm_cvtepi32_pd(_mm_add_epi32(iValues, kOffset32)), kUnsignedBiasPd);
  };
  const auto wBox = _mm_loadu_si128(bit_cast<const __m128i*>(&iBox.mMinX));
  return computeDistanceSquaredPd(wWiden(wBox),
                                  wWiden(_mm_srli_si128(wBox, 8)),
                                  wWiden(_mm_loadl_epi64(bit_cast<const __m128i*>(&iPoint.mX))));
}
#endif  // defined(FLATBUSH_USE_SIMD)

using HilbertValueType = uint32_t;
using HilbertValues = std::vector<HilbertValueType>;

template <class ArrayType>
inline HilbertValues computeHilbertValues(size_t iNumItems,
                                          const Box<ArrayType>& iBounds,
                                          span<Box<ArrayType>> iBoxes) {
  static constexpr auto kMaxHilbertRatio = 0.5 * gMaxHilbert;
  const auto wMinX = static_cast<double>(iBounds.mMinX);
  const auto wMinY = static_cast<double>(iBounds.mMinY);
  const auto wWidth = static_cast<double>(iBounds.mMaxX) - wMinX;
  const auto wHeight = static_cast<double>(iBounds.mMaxY) - wMinY;
  const auto wScaleX = wWidth == 0.0 ? 0.0 : kMaxHilbertRatio / wWidth;
  const auto wScaleY = wHeight == 0.0 ? 0.0 : kMaxHilbertRatio / wHeight;
  auto wHilbertValues = HilbertValues(iNumItems);

  for (size_t wIdx = 0UL; wIdx < iNumItems; ++wIdx) {
    const auto& wBox = iBoxes[wIdx];
    const auto wX = wScaleX * (static_cast<double>(wBox.mMinX) - wMinX) +
                    wScaleX * (static_cast<double>(wBox.mMaxX) - wMinX);
    const auto wY = wScaleY * (static_cast<double>(wBox.mMinY) - wMinY) +
                    wScaleY * (static_cast<double>(wBox.mMaxY) - wMinY);
    const auto wClampedX = std::isfinite(wX) ? static_cast<uint32_t>(std::max(0.0, std::min(gMaxHilbert, wX))) : 0U;
    const auto wClampedY = std::isfinite(wY) ? static_cast<uint32_t>(std::max(0.0, std::min(gMaxHilbert, wY))) : 0U;
    wHilbertValues[wIdx] = HilbertXYToIndex(wClampedX, wClampedY);
  }

  return wHilbertValues;
}

template <typename ArrayType>
FLATBUSH_NODISCARD FLATBUSH_CONSTEXPR_14 inline bool tryCalculateDataSize(size_t iNumItems,
                                                                          uint16_t iNodeSize,
                                                                          size_t& oDataSize) noexcept {
  constexpr auto kMaxChildPosition = std::numeric_limits<WideIndexType>::max() / 4UL;
  if (iNumItems > std::numeric_limits<uint32_t>::max()) return false;

  uint64_t wLevelStart = 0U;
  uint64_t wCount = iNumItems;
  uint64_t wNumNodes = iNumItems;

  do {
    wCount = (wCount + iNodeSize - 1UL) / iNodeSize;
    if (wCount == 1U && wLevelStart > kMaxChildPosition) return false;
    wLevelStart = wNumNodes;
    wNumNodes += wCount;
  } while (wCount > 1U);

  const auto wIndexByteSize = (wNumNodes > gMaxNumNodes) ? gWideIndexSize : gNarrowIndexSize;
  const auto wDataSize = static_cast<uint64_t>(gHeaderByteSize) + wNumNodes * (sizeof(Box<ArrayType>) + wIndexByteSize);
  if (wDataSize > std::numeric_limits<size_t>::max()) {
    return false;
  }

  oDataSize = static_cast<size_t>(wDataSize);
  return true;
}
}  // namespace detail

template <class ArrayType>
class Flatbush;
template <class ArrayType>
class FlatbushBuilder {
  static constexpr auto kBoxByteSize = sizeof(Box<ArrayType>);

 public:
  explicit FlatbushBuilder(size_t iNumItems = 10, uint16_t iNodeSize = gDefaultNodeSize)
      : mNodeSize(std::min(std::max(iNodeSize, gMinNodeSize), gMaxNodeSize)) {
    static_assert(detail::arrayTypeIndex<ArrayType>() != gInvalidArrayType,
                  "Unexpected typed array class. Expecting non 64-bit integral "
                  "or floating point.");

    size_t wDataSize;
    if (!detail::tryCalculateDataSize<ArrayType>(iNumItems, mNodeSize, wDataSize)) {
      throw std::length_error("Requested index exceeds the serialized format or platform limits.");
    }

    init(wDataSize);
  }

  inline void clear() { init(); }

  inline size_t add(const Box<ArrayType>& iBox) {
    if (mData.size() < mPad + gHeaderByteSize) init();
    const auto wBytes = detail::bit_cast<const uint8_t*>(&iBox);
    mData.insert(mData.end(), wBytes, wBytes + kBoxByteSize);
    return (mData.size() - mPad - gHeaderByteSize) / kBoxByteSize - 1UL;
  }

  inline size_t add(const Point<ArrayType>& iPoint) { return add({ iPoint.mX, iPoint.mY, iPoint.mX, iPoint.mY }); }

  void trim();

  FLATBUSH_NODISCARD Flatbush<ArrayType> finish();
  FLATBUSH_NODISCARD static Flatbush<ArrayType> from(const uint8_t* iData, size_t iSize);
  FLATBUSH_NODISCARD static Flatbush<ArrayType> from(std::vector<uint8_t>&& iData);
  // Zero-copy: caller-owned bytes must outlive the index and remain unchanged
  FLATBUSH_NODISCARD static Flatbush<ArrayType> fromView(span<const uint8_t> iBytes);

 private:
  inline void init(size_t iDataSize = gHeaderByteSize) {
    mData.clear();
    mPad = detail::reserveAligned(mData, iDataSize);
    mData.resize(mPad + gHeaderByteSize, 0U);
  }

  static void validate(const uint8_t* iData, size_t iSize);
  template <typename IndexType>
  FLATBUSH_NODISCARD static bool validateLeafItems(const uint8_t* iIndexes, uint32_t iNumItems) noexcept;
  template <typename IndexType>
  FLATBUSH_NODISCARD static bool validateInternalNodes(const uint8_t* iIndexes,
                                                       size_t iNumNodes,
                                                       uint32_t iNumItems,
                                                       uint16_t iNodeSize) noexcept;
  uint16_t mNodeSize;
  std::vector<uint8_t> mData;
  size_t mPad = 0UL;  // bytes ahead of the header, which keep the boxes on a cache line
};

template <typename ArrayType>
void FlatbushBuilder<ArrayType>::trim() {
  const auto wPrefixSize = mPad + gHeaderByteSize;
  if (mData.size() <= wPrefixSize) {
    mData = std::vector<uint8_t> {};
    mPad = 0UL;
    return;
  }

  const auto wNumItems = (mData.size() - wPrefixSize) / kBoxByteSize;
  size_t wDataSize;
  if (!detail::tryCalculateDataSize<ArrayType>(wNumItems, mNodeSize, wDataSize)) {
    throw std::length_error("Built index exceeds the serialized format or platform limits.");
  }

  if (mData.capacity() <= detail::alignedCapacity(wDataSize)) {
    return;
  }

  std::vector<uint8_t> wData;
  const auto wPad = detail::reserveAligned(wData, wDataSize);
  wData.resize(wPad + gHeaderByteSize, 0U);
  wData.insert(wData.end(), mData.begin() + static_cast<ptrdiff_t>(wPrefixSize), mData.end());
  mData.swap(wData);
  mPad = wPad;
}

template <typename ArrayType>
Flatbush<ArrayType> FlatbushBuilder<ArrayType>::finish() {
  if (mData.size() <= mPad + gHeaderByteSize) {
    throw std::invalid_argument("No items have been added. Nothing to build.");
  }

  const auto wNumItems = (mData.size() - mPad - gHeaderByteSize) / kBoxByteSize;
  size_t wDataSize;
  if (!detail::tryCalculateDataSize<ArrayType>(wNumItems, mNodeSize, wDataSize)) {
    throw std::length_error("Built index exceeds the serialized format or platform limits.");
  }

  // Adding past the reserved count moves the buffer and loses the pad, so shift the boxes back
  // onto a cache line. Reserving the largest pad up front keeps the shift itself from moving it.
  const auto wPad = detail::reserveAligned(mData, wDataSize);

  if (wPad != mPad) {
    const auto wItemBytes = wNumItems * kBoxByteSize;
    if (wPad > mPad) {
      mData.resize(wPad + gHeaderByteSize + wItemBytes, 0U);
    }
    std::memmove(&mData[wPad + gHeaderByteSize], &mData[mPad + gHeaderByteSize], wItemBytes);
  }

  mData.resize(wPad + wDataSize, 0U);
  mData[wPad] = gValidityFlag;
  mData[wPad + 1] = (gVersion << 4U) + detail::arrayTypeIndex<ArrayType>();
  *detail::bit_cast<uint16_t*>(&mData[wPad + 2]) = mNodeSize;
  *detail::bit_cast<uint32_t*>(&mData[wPad + 4]) = static_cast<uint32_t>(wNumItems);

  Flatbush<ArrayType> wIndex(std::move(mData), wPad, !Flatbush<ArrayType>::kIsPacked);
  mData = std::vector<uint8_t> {};
  mPad = 0UL;

  if (wIndex.mIsWideIndex) {
    wIndex.template pack<WideIndexType>();
  } else {
    wIndex.template pack<NarrowIndexType>();
  }

  return wIndex;
}

template <typename ArrayType>
Flatbush<ArrayType> FlatbushBuilder<ArrayType>::from(const uint8_t* iData, size_t iSize) {
  validate(iData, iSize);

  // Copy behind a pad so the boxes start on a cache line, as in a freshly built index.
  std::vector<uint8_t> wData;
  const auto wPad = detail::reserveAligned(wData, iSize);
  wData.resize(wPad, 0U);
  // validate() rejects a null buffer, so the offset below is only ever taken on a live pointer
  // cppcheck-suppress nullPointerArithmetic
  wData.insert(wData.end(), iData, iData + iSize);

  return Flatbush<ArrayType>(std::move(wData), wPad);
}

template <typename ArrayType>
Flatbush<ArrayType> FlatbushBuilder<ArrayType>::from(std::vector<uint8_t>&& iData) {
  validate(iData.data(), iData.size());

  return Flatbush<ArrayType>(std::move(iData));
}

template <typename ArrayType>
Flatbush<ArrayType> FlatbushBuilder<ArrayType>::fromView(span<const uint8_t> iBytes) {
  // Zero-copy queries access boxes and indexes through typed views, so external bytes must be aligned.
  static constexpr auto kAlignment = alignof(Box<ArrayType>) > alignof(uint32_t) ? alignof(Box<ArrayType>)
                                                                                 : alignof(uint32_t);

  if ((detail::bit_cast<uintptr_t>(iBytes.data()) + gHeaderByteSize) % kAlignment != 0UL) {
    throw std::invalid_argument("Data buffer must be aligned to " + std::to_string(kAlignment) + " bytes.");
  }

  validate(iBytes.data(), iBytes.size());

  return Flatbush<ArrayType>(iBytes);
}

template <typename ArrayType>
void FlatbushBuilder<ArrayType>::validate(const uint8_t* iData, size_t iSize) {
  static constexpr auto kNarrowNodeByteSize = kBoxByteSize + gNarrowIndexSize;
  static constexpr auto kWideNodeByteSize = kBoxByteSize + gWideIndexSize;

  static_assert(detail::arrayTypeIndex<ArrayType>() != gInvalidArrayType,
                "Unexpected typed array class. Expecting non 64-bit integral "
                "or floating point.");

  if (iSize < gHeaderByteSize) {
    throw std::invalid_argument("Data buffer size must be at least " + std::to_string(gHeaderByteSize) + " bytes.");
  }

  if (iData == nullptr) {
    throw std::invalid_argument("Data is incomplete or missing.");
  }

  const auto wMagic = iData[0];
  if (wMagic != gValidityFlag) {
    throw std::invalid_argument("Data does not appear to be in a Flatbush format.");
  }

  const uint8_t wEncodedVersion = iData[1] >> 4U;
  if (wEncodedVersion != gVersion) {
    throw std::invalid_argument("Got v" + std::to_string(wEncodedVersion) + " data when expected v" +
                                std::to_string(gVersion) + ".");
  }

  constexpr auto wExpectedType = detail::arrayTypeIndex<ArrayType>();
  const uint8_t wEncodedType = iData[1] & 0x0fU;
  if (!detail::isArrayTypeCompatible<ArrayType>(wEncodedType)) {
    throw std::invalid_argument(std::string("Expected type is ")
                                    .append(detail::arrayTypeName(wEncodedType))
                                    .append(", but got template type ")
                                    .append(detail::arrayTypeName(wExpectedType)));
  }

  const auto wNodeSize = detail::readUnaligned<uint16_t>(iData + sizeof(uint16_t));
  if (wNodeSize < gMinNodeSize) {
    throw std::invalid_argument("Node size cannot be < " + std::to_string(gMinNodeSize) + ".");
  }

  const auto wNumItems = detail::readUnaligned<uint32_t>(iData + sizeof(uint32_t));
  if (wNumItems == 0U) {
    throw std::invalid_argument("Num items cannot be 0.");
  }

  size_t wSize;
  if (!detail::tryCalculateDataSize<ArrayType>(wNumItems, wNodeSize, wSize)) {
    throw std::invalid_argument("Data exceeds the serialized format or platform limits.");
  }

  if (wSize != iSize) {
    throw std::invalid_argument("Num items dictates a total size of " + std::to_string(wSize) +
                                ", but got buffer size " + std::to_string(iSize) + ".");
  }

  // Exact size is known, so the box-plus-index stride determines the node count and index width.
  const auto wPayloadSize = iSize - gHeaderByteSize;
  const auto wIsWideIndex = wPayloadSize > (gMaxNumNodes * kNarrowNodeByteSize);
  const auto wNumNodes = wPayloadSize / (wIsWideIndex ? kWideNodeByteSize : kNarrowNodeByteSize);
  const auto wIndexes = iData + gHeaderByteSize + wNumNodes * kBoxByteSize;

  if (wIsWideIndex ? !validateLeafItems<WideIndexType>(wIndexes, wNumItems)
                   : !validateLeafItems<NarrowIndexType>(wIndexes, wNumItems)) {
    throw std::invalid_argument("Data contains an invalid leaf item index.");
  }

  if (wIsWideIndex ? !validateInternalNodes<WideIndexType>(wIndexes, wNumNodes, wNumItems, wNodeSize)
                   : !validateInternalNodes<NarrowIndexType>(wIndexes, wNumNodes, wNumItems, wNodeSize)) {
    throw std::invalid_argument("Data contains an invalid internal node index.");
  }
}

template <typename ArrayType>
template <typename IndexType>
bool FlatbushBuilder<ArrayType>::validateLeafItems(const uint8_t* iIndexes, uint32_t iNumItems) noexcept {
  size_t wPosition = 0UL;

#if defined(FLATBUSH_USE_SIMD)
  static constexpr auto kIsWideIndex = std::is_same<IndexType, WideIndexType>::value;

  if (kIsWideIndex) {
    const auto wSignedNumItems = static_cast<int32_t>(iNumItems);
#if FLATBUSH_USE_SIMD >= FLATBUSH_USE_AVX512
    const auto wLimit = _mm512_set1_epi32(wSignedNumItems);
    for (; wPosition + 16UL <= iNumItems; wPosition += 16UL) {
      const auto wValues = _mm512_loadu_si512(iIndexes + wPosition * gWideIndexSize);
      if (_mm512_cmp_epu32_mask(wValues, wLimit, _MM_CMPINT_NLT) != 0U) {
        return false;
      }
    }
#elif FLATBUSH_USE_SIMD >= FLATBUSH_USE_AVX2
    const auto wLimit = _mm256_xor_si256(_mm256_set1_epi32(wSignedNumItems), detail::kWideIndexBias);
    for (; wPosition + 8UL <= iNumItems; wPosition += 8UL) {
      const auto wValues = _mm256_xor_si256(_mm256_loadu_si256(detail::bit_cast<const __m256i*>(
                                                iIndexes + wPosition * gWideIndexSize)),
                                            detail::kWideIndexBias);
      if (static_cast<uint32_t>(_mm256_movemask_epi8(_mm256_cmpgt_epi32(wLimit, wValues))) != 0xFFFFFFFFU) {
        return false;
      }
    }
#else  // FLATBUSH_USE_SIMD < FLATBUSH_USE_AVX2
    const auto wLimit = _mm_xor_si128(_mm_set1_epi32(wSignedNumItems), detail::kOffset32);
    for (; wPosition + 4UL <= iNumItems; wPosition += 4UL) {
      const auto wValues = _mm_xor_si128(_mm_loadu_si128(
                                             detail::bit_cast<const __m128i*>(iIndexes + wPosition * gWideIndexSize)),
                                         detail::kOffset32);
      if (_mm_movemask_epi8(_mm_cmpgt_epi32(wLimit, wValues)) != 0xFFFF) {
        return false;
      }
    }
#endif
  } else {
    const auto wSignedNumItems = static_cast<int16_t>(iNumItems);
#if FLATBUSH_USE_SIMD >= FLATBUSH_USE_AVX512
    const auto wLimit = _mm512_set1_epi16(wSignedNumItems);
    for (; wPosition + 32UL <= iNumItems; wPosition += 32UL) {
      const auto wValues = _mm512_loadu_si512(iIndexes + wPosition * gNarrowIndexSize);
      if (_mm512_cmp_epu16_mask(wValues, wLimit, _MM_CMPINT_NLT) != 0U) {
        return false;
      }
    }
#elif FLATBUSH_USE_SIMD >= FLATBUSH_USE_AVX2
    const auto wLimit = _mm256_xor_si256(_mm256_set1_epi16(wSignedNumItems), detail::kNarrowIndexBias);
    for (; wPosition + 16UL <= iNumItems; wPosition += 16UL) {
      const auto wValues = _mm256_xor_si256(_mm256_loadu_si256(detail::bit_cast<const __m256i*>(
                                                iIndexes + wPosition * gNarrowIndexSize)),
                                            detail::kNarrowIndexBias);
      if (static_cast<uint32_t>(_mm256_movemask_epi8(_mm256_cmpgt_epi16(wLimit, wValues))) != 0xFFFFFFFFU) {
        return false;
      }
    }
#else  // FLATBUSH_USE_SIMD < FLATBUSH_USE_AVX2
    const auto wLimit = _mm_xor_si128(_mm_set1_epi16(wSignedNumItems), detail::kNarrowIndexBias);
    for (; wPosition + 8UL <= iNumItems; wPosition += 8UL) {
      const auto wValues = _mm_xor_si128(_mm_loadu_si128(
                                             detail::bit_cast<const __m128i*>(iIndexes + wPosition * gNarrowIndexSize)),
                                         detail::kNarrowIndexBias);
      if (_mm_movemask_epi8(_mm_cmpgt_epi16(wLimit, wValues)) != 0xFFFF) {
        return false;
      }
    }
#endif
  }
#endif  // defined(FLATBUSH_USE_SIMD)

  for (; wPosition < iNumItems; ++wPosition) {
    const size_t wLeafId = detail::readUnaligned<IndexType>(iIndexes + wPosition * sizeof(IndexType));

    if (wLeafId >= iNumItems) {
      return false;
    }
  }

  return true;
}

template <typename ArrayType>
template <typename IndexType>
bool FlatbushBuilder<ArrayType>::validateInternalNodes(const uint8_t* iIndexes,
                                                       size_t iNumNodes,
                                                       uint32_t iNumItems,
                                                       uint16_t iNodeSize) noexcept {
  size_t wChildStart = 0UL;
  size_t wChildEnd = iNumItems;
  size_t wParentIndex = iNumItems;

  // Each parent follows its child level and points to the first child in its fixed-size group.
  while (wParentIndex < iNumNodes) {
    auto wChildIndex = wChildStart;

#if defined(FLATBUSH_USE_SIMD)
    static constexpr auto kIsWideIndex = std::is_same<IndexType, WideIndexType>::value;

    if (kIsWideIndex) {
#if FLATBUSH_USE_SIMD >= FLATBUSH_USE_AVX512
      const auto wOffsets = _mm512_mullo_epi32(detail::kLaneIndices32,
                                               _mm512_set1_epi32(static_cast<int32_t>(iNodeSize) * 4));
      for (; wChildIndex + 15UL * iNodeSize < wChildEnd; wChildIndex += 16UL * iNodeSize, wParentIndex += 16UL) {
        const auto wExpected = _mm512_add_epi32(_mm512_set1_epi32(static_cast<int32_t>(wChildIndex << 2U)), wOffsets);
        const auto wStored = _mm512_loadu_si512(iIndexes + wParentIndex * gWideIndexSize);
        if (_mm512_cmpneq_epi32_mask(wStored, wExpected) != 0U) {
          return false;
        }
      }
#elif FLATBUSH_USE_SIMD >= FLATBUSH_USE_AVX2
      const auto wOffsets = _mm256_mullo_epi32(detail::kLaneIndices32,
                                               _mm256_set1_epi32(static_cast<int32_t>(iNodeSize) * 4));
      for (; wChildIndex + 7UL * iNodeSize < wChildEnd; wChildIndex += 8UL * iNodeSize, wParentIndex += 8UL) {
        const auto wExpected = _mm256_add_epi32(_mm256_set1_epi32(static_cast<int32_t>(wChildIndex << 2U)), wOffsets);
        const auto wStored = _mm256_loadu_si256(
            detail::bit_cast<const __m256i*>(iIndexes + wParentIndex * gWideIndexSize));
        if (static_cast<uint32_t>(_mm256_movemask_epi8(_mm256_cmpeq_epi32(wStored, wExpected))) != 0xFFFFFFFFU) {
          return false;
        }
      }
#else  // FLATBUSH_USE_SIMD < FLATBUSH_USE_AVX2
      const auto wStride = static_cast<int32_t>(iNodeSize) * 4;
      const auto wOffsets = _mm_setr_epi32(0, wStride, wStride * 2, wStride * 3);
      for (; wChildIndex + 3UL * iNodeSize < wChildEnd; wChildIndex += 4UL * iNodeSize, wParentIndex += 4UL) {
        const auto wExpected = _mm_add_epi32(_mm_set1_epi32(static_cast<int32_t>(wChildIndex << 2U)), wOffsets);
        const auto wStored = _mm_loadu_si128(
            detail::bit_cast<const __m128i*>(iIndexes + wParentIndex * gWideIndexSize));
        if (_mm_movemask_epi8(_mm_cmpeq_epi32(wStored, wExpected)) != 0xFFFF) {
          return false;
        }
      }
#endif
    } else {
#if FLATBUSH_USE_SIMD >= FLATBUSH_USE_AVX512
      const auto wOffsets = _mm512_mullo_epi16(detail::kLaneIndices16,
                                               _mm512_set1_epi16(static_cast<int16_t>(iNodeSize * 4U)));
      for (; wChildIndex + 31UL * iNodeSize < wChildEnd; wChildIndex += 32UL * iNodeSize, wParentIndex += 32UL) {
        const auto wExpected = _mm512_add_epi16(_mm512_set1_epi16(static_cast<int16_t>(wChildIndex << 2U)), wOffsets);
        const auto wStored = _mm512_loadu_si512(iIndexes + wParentIndex * gNarrowIndexSize);
        if (_mm512_cmpneq_epi16_mask(wStored, wExpected) != 0U) {
          return false;
        }
      }
#elif FLATBUSH_USE_SIMD >= FLATBUSH_USE_AVX2
      const auto wOffsets = _mm256_mullo_epi16(detail::kLaneIndices16,
                                               _mm256_set1_epi16(static_cast<int16_t>(iNodeSize * 4U)));
      for (; wChildIndex + 15UL * iNodeSize < wChildEnd; wChildIndex += 16UL * iNodeSize, wParentIndex += 16UL) {
        const auto wExpected = _mm256_add_epi16(_mm256_set1_epi16(static_cast<int16_t>(wChildIndex << 2U)), wOffsets);
        const auto wStored = _mm256_loadu_si256(
            detail::bit_cast<const __m256i*>(iIndexes + wParentIndex * gNarrowIndexSize));
        if (static_cast<uint32_t>(_mm256_movemask_epi8(_mm256_cmpeq_epi16(wStored, wExpected))) != 0xFFFFFFFFU) {
          return false;
        }
      }
#else  // FLATBUSH_USE_SIMD < FLATBUSH_USE_AVX2
      const auto wOffsets = _mm_mullo_epi16(detail::kLaneIndices16,
                                            _mm_set1_epi16(static_cast<int16_t>(iNodeSize * 4U)));
      for (; wChildIndex + 7UL * iNodeSize < wChildEnd; wChildIndex += 8UL * iNodeSize, wParentIndex += 8UL) {
        const auto wExpected = _mm_add_epi16(_mm_set1_epi16(static_cast<int16_t>(wChildIndex << 2U)), wOffsets);
        const auto wStored = _mm_loadu_si128(
            detail::bit_cast<const __m128i*>(iIndexes + wParentIndex * gNarrowIndexSize));
        if (_mm_movemask_epi8(_mm_cmpeq_epi16(wStored, wExpected)) != 0xFFFF) {
          return false;
        }
      }
#endif
    }
#endif  // defined(FLATBUSH_USE_SIMD)

    for (; wChildIndex < wChildEnd; wChildIndex += iNodeSize, ++wParentIndex) {
      const size_t wExpectedIndex = wChildIndex << 2U;
      const size_t wStoredIndex = detail::readUnaligned<IndexType>(iIndexes + wParentIndex * sizeof(IndexType));

      if (wStoredIndex != wExpectedIndex) {
        return false;
      }
    }

    wChildStart = wChildEnd;
    wChildEnd = wParentIndex;
  }

  return true;
}

template <typename ArrayType>
class Flatbush {
  using DefaultFilterFn = std::integral_constant<decltype(&detail::acceptAllFilter<ArrayType>),
                                                 &detail::acceptAllFilter<ArrayType>>;
  using DefaultDistanceFn = std::integral_constant<decltype(&detail::computeDistanceSquared<ArrayType>),
                                                   &detail::computeDistanceSquared<ArrayType>>;
  template <typename Visitor>
  using SearchVisitedResultFrom = decltype(static_cast<bool>(
      std::declval<Visitor&>()(std::declval<size_t>(), std::declval<const Box<ArrayType>&>())));
  template <typename Visitor>
  using NeighborsVisitedResultFrom = decltype(static_cast<bool>(
      std::declval<Visitor&>()(std::declval<size_t>(), std::declval<const Box<ArrayType>&>(), std::declval<double>())));

 public:
  Flatbush(const Flatbush&) = delete;
  Flatbush& operator=(const Flatbush&) = delete;
  Flatbush(Flatbush&&) noexcept = default;
  Flatbush& operator=(Flatbush&&) noexcept = default;
  ~Flatbush() = default;

  template <typename Visitor, typename FilterFn = DefaultFilterFn>
  auto search(Visitor&& iVisitorFn,
              const Box<ArrayType>& iBounds,
              const FilterFn& iFilterFn = FilterFn {},
              size_t iMaxResults = gMaxResults) const -> SearchVisitedResultFrom<Visitor>;

  template <typename FilterFn = DefaultFilterFn>
  FLATBUSH_NODISCARD bool collides(const Box<ArrayType>& iBounds, const FilterFn& iFilterFn = FilterFn {}) const;

  template <typename FilterFn = DefaultFilterFn>
  FLATBUSH_NODISCARD std::vector<size_t> search(const Box<ArrayType>& iBounds,
                                                const FilterFn& iFilterFn = FilterFn {},
                                                size_t iMaxResults = gMaxResults) const;

  template <typename Visitor, typename FilterFn = DefaultFilterFn, typename DistanceFn = DefaultDistanceFn>
  auto neighbors(Visitor&& iVisitorFn,
                 const Point<ArrayType>& iPoint,
                 size_t iMaxResults = gMaxResults,
                 double iMaxDistance = gMaxDistance,
                 const FilterFn& iFilterFn = FilterFn {},
                 const DistanceFn& iDistanceFn = DistanceFn {}) const -> NeighborsVisitedResultFrom<Visitor>;

  template <typename FilterFn = DefaultFilterFn, typename DistanceFn = DefaultDistanceFn>
  FLATBUSH_NODISCARD std::vector<size_t> neighbors(const Point<ArrayType>& iPoint,
                                                   size_t iMaxResults = gMaxResults,
                                                   double iMaxDistance = gMaxDistance,
                                                   const FilterFn& iFilterFn = FilterFn {},
                                                   const DistanceFn& iDistanceFn = DistanceFn {}) const;

  FLATBUSH_NODISCARD inline size_t nodeSize() const noexcept {
    return detail::readUnaligned<uint16_t>(mBytes.data() + 2);
  }

  FLATBUSH_NODISCARD inline size_t numItems() const noexcept {
    return detail::readUnaligned<uint32_t>(mBytes.data() + 4);
  }

  FLATBUSH_NODISCARD constexpr size_t indexSize() const noexcept { return mBoxes.size(); }

  FLATBUSH_NODISCARD constexpr const Box<ArrayType>& bounds() const noexcept { return mBounds; }

  FLATBUSH_NODISCARD inline bool isView() const noexcept { return mData.empty(); }

  FLATBUSH_NODISCARD constexpr span<const uint8_t> data() const noexcept { return mBytes; }

  friend class FlatbushBuilder<ArrayType>;

 private:
  static constexpr ArrayType kMaxValue = std::numeric_limits<ArrayType>::max();
  static constexpr ArrayType kMinValue = std::numeric_limits<ArrayType>::lowest();
  static constexpr auto kIsPacked = true;

  inline bool canDoSearch(const Box<ArrayType>& iBounds) const noexcept {
    const auto wIsNanBounds = detail::isNan(iBounds.mMinX) || detail::isNan(iBounds.mMinY) ||
                              detail::isNan(iBounds.mMaxX) || detail::isNan(iBounds.mMaxY);

    return !wIsNanBounds && iBounds.mMaxX >= mBounds.mMinX && iBounds.mMinX <= mBounds.mMaxX &&
           iBounds.mMaxY >= mBounds.mMinY && iBounds.mMinY <= mBounds.mMaxY;
  }

  template <typename DistanceFn>
  inline bool canDoNeighbors(const Point<ArrayType>& iPoint,
                             size_t iMaxResults,
                             const DistanceFn& iDistanceFn,
                             double iMaxDistance,
                             double iThreshold) const {
    const auto wIsNanPoint = detail::isNan(iPoint.mX) || detail::isNan(iPoint.mY);
    const auto wDistance = static_cast<double>(iDistanceFn(iPoint, mBounds));

    return !wIsNanPoint && iMaxResults != 0UL && iMaxDistance >= 0.0 && !std::isnan(wDistance) &&
           wDistance <= iThreshold;
  }

  explicit Flatbush(std::vector<uint8_t>&& iData, size_t iOffset = 0UL, bool iIsPacked = kIsPacked);
  explicit Flatbush(span<const uint8_t> iBytes);

  template <typename IndexType>
  void pack();
  void init(bool iIsPacked);
  template <typename IndexType>
  void sort(detail::HilbertValues& iValues, size_t iLeft, size_t iRight, uint32_t iShift, std::vector<size_t>& ioStack);
  template <typename IndexType>
  void sort(detail::HilbertValues& iValues, size_t iLeft, size_t iRight, std::vector<size_t>& ioStack);
  template <typename IndexType>
  void swap(detail::HilbertValues& iValues, size_t iLeft, size_t iRight) noexcept;

  template <typename IndexType>
  inline const IndexType* indexes() const noexcept {
    return detail::bit_cast<const IndexType*>(mIndexes);
  }

  template <typename IndexType>
  inline IndexType* indexes() noexcept {
    return detail::bit_cast<IndexType*>(mIndexes);
  }

  template <typename IndexType>
  inline IndexType getIndex(size_t iPosition) const noexcept {
    return indexes<IndexType>()[iPosition];
  }

  template <typename IndexType>
  inline void setIndex(size_t iPosition, IndexType iValue) noexcept {
    indexes<IndexType>()[iPosition] = iValue;
  }

  template <typename IndexType>
  static constexpr IndexType encodeNodeIndex(size_t iPosition) noexcept {
    return static_cast<IndexType>(iPosition << 2U);  // for binary compatibility with JS
  }

  template <typename IndexType>
  static constexpr size_t decodeNodeIndex(IndexType iIndex) noexcept {
    return static_cast<size_t>(iIndex) >> 2U;  // for binary compatibility with JS
  }

  struct DefaultVisitor {
    std::vector<size_t>& mResults;

    inline bool operator()(size_t iIndex, const Box<ArrayType>&, double = 0.0) const {
      mResults.push_back(iIndex);
      return true;
    }
  };

  static_assert(std::is_reference<decltype(DefaultVisitor::mResults)>::value,
                "DefaultVisitor must reference, not own, the results container");

  struct AnyMatchVisitor {
    constexpr bool operator()(size_t, const Box<ArrayType>&) const noexcept { return false; }
  };

  template <typename IndexType, typename FilterFn, typename Visitor>
  bool searchImpl(const Box<ArrayType>& iBounds,
                  const FilterFn& iFilterFn,
                  size_t iMaxResults,
                  Visitor& iVisitorFn) const;

  template <typename IndexType, typename FilterFn, typename DistanceFn, typename Visitor>
  bool neighborsImpl(const Point<ArrayType>& iPoint,
                     size_t iMaxResults,
                     double iMaxDistance,
                     const FilterFn& iFilterFn,
                     const DistanceFn& iDistanceFn,
                     Visitor& iVisitorFn) const;

  template <typename IndexType>
  struct SearchNode {
    constexpr SearchNode(size_t iIndex, size_t iLevel) noexcept
        : mIndex(static_cast<IndexType>(iIndex)), mLevel(static_cast<IndexType>(iLevel)) {}

    IndexType mIndex;  // stored child offset (<< 2), low bit flags full containment
    IndexType mLevel;
  };

  template <typename IndexType>
  struct NeighborNode {
    // Left uninitialized on purpose: a default member initializer would make the default
    // constructor non trivial, and inplace_merge then move constructs its whole temporary
    // buffer on every call. Nothing reads a slot before the merge writes it.
    // cppcheck-suppress uninitMemberVar
    NeighborNode() noexcept = default;
    constexpr NeighborNode(size_t iId, size_t iLevel, double iDistance) noexcept
        : mId(static_cast<IndexType>(iId)), mLevel(static_cast<IndexType>(iLevel)), mDistance(iDistance) {}
    constexpr bool operator<(const NeighborNode& iOther) const noexcept { return iOther.mDistance < mDistance; }

    IndexType mId;     // leaf item/position when mLevel == 0, parent node position when mLevel > 0
    IndexType mLevel;  // 0 for a leaf item, tree level + 1 for a node
    double mDistance;
  };

  static_assert(std::is_trivially_default_constructible<NeighborNode<NarrowIndexType>>::value &&
                    std::is_trivially_default_constructible<NeighborNode<WideIndexType>>::value,
                "A non trivial default constructor makes inplace_merge build its whole buffer");

  std::vector<uint8_t> mData;  // backing store, empty when the packed bytes are managed externally
  span<const uint8_t> mBytes;
  span<Box<ArrayType>> mBoxes;
  uint8_t* mIndexes = nullptr;
  // pick appropriate index view
  bool mIsWideIndex = false;
  // box stuff
  std::vector<size_t> mLevelBounds;
  Box<ArrayType> mBounds;
};

template <typename ArrayType>
Flatbush<ArrayType>::Flatbush(std::vector<uint8_t>&& iData, size_t iOffset, bool iIsPacked)
    : mData(std::move(iData)), mBytes(mData.data() + iOffset, mData.size() - iOffset) {
  init(iIsPacked);
}

template <typename ArrayType>
Flatbush<ArrayType>::Flatbush(span<const uint8_t> iBytes) : mBytes(iBytes) {
  init(kIsPacked);
}

template <typename ArrayType>
void Flatbush<ArrayType>::init(bool iIsPacked) {
  // Const is shed only to bind the typed views; externally managed bytes are never written to
  const auto wBase = const_cast<uint8_t*>(mBytes.data());
  const auto wNumItems = numItems();
  const auto wNodeSize = nodeSize();

  mBounds = { kMaxValue, kMaxValue, kMinValue, kMinValue };

  // Calculate the total number of nodes in the R-tree to allocate space for
  // and the index of each tree level (used in search later)
  size_t wCount = wNumItems;
  size_t wNumNodes = wNumItems;
  mLevelBounds.push_back(wNumNodes);

  do {
    wCount = (wCount + wNodeSize - 1UL) / wNodeSize;
    wNumNodes += wCount;
    mLevelBounds.push_back(wNumNodes);
  } while (wCount > 1UL);

  mIsWideIndex = wNumNodes > gMaxNumNodes;

  const size_t wNodesByteSize = wNumNodes * sizeof(Box<ArrayType>);
  mBoxes = { detail::bit_cast<Box<ArrayType>*>(wBase + gHeaderByteSize), wNumNodes };
  mIndexes = wBase + gHeaderByteSize + wNodesByteSize;

  // Already-packed bytes already carry the root bounds in the final box
  if (iIsPacked && wNumNodes > 0UL) {
    mBounds = mBoxes[wNumNodes - 1UL];
  }
}

template <typename ArrayType>
template <typename IndexType>
void Flatbush<ArrayType>::pack() {
  const auto wNumItems = static_cast<IndexType>(numItems());

  for (IndexType wPosition = 0U; wPosition < wNumItems; ++wPosition) {
    setIndex<IndexType>(wPosition, wPosition);
    detail::updateBounds(mBounds, mBoxes[wPosition]);
  }

  const auto wNodeSize = nodeSize();

  if (wNumItems <= wNodeSize) {
    setIndex<IndexType>(wNumItems, 0U);
    mBoxes[wNumItems] = mBounds;
    return;
  }

  // map item centers into Hilbert coordinate space and calculate Hilbert values
  auto wHilbertValues = detail::computeHilbertValues(wNumItems, mBounds, mBoxes);

  // sort items by their Hilbert value (for packing later)
  if (!std::is_sorted(wHilbertValues.begin(), wHilbertValues.end())) {
    // one buffer serves every range the radix hands down to the comparison sort
    std::vector<size_t> wSortStack;
    sort<IndexType>(wHilbertValues,
                    0U,
                    wNumItems - 1U,
                    std::numeric_limits<detail::HilbertValueType>::digits,
                    wSortStack);
  }

  for (size_t wIdx = 0UL, wPosition = 0UL, wParentPosition = wNumItems; wIdx < mLevelBounds.size() - 1UL; ++wIdx) {
    const auto wEnd = mLevelBounds[wIdx];

    // generate a parent node for each block of consecutive <nodeSize> nodes
    while (wPosition < wEnd) {
      const auto wNodeIndex = encodeNodeIndex<IndexType>(wPosition);
      auto wNodeBox = mBoxes[wPosition];

      // calculate bbox for the new node
      for (size_t wCount = 0UL; wCount < wNodeSize && wPosition < wEnd; ++wCount, ++wPosition) {
        detail::updateBounds(wNodeBox, mBoxes[wPosition]);
      }

      // add the new node to the tree data
      setIndex<IndexType>(wParentPosition, wNodeIndex);
      mBoxes[wParentPosition++] = wNodeBox;
    }
  }
}

// MSD radix that permutes the boxes in place by cycle following, so it needs a histogram
// but no scratch copy. The node granularity cutoff usually stops it after two passes: one
// byte splits a million items 256 ways, and a second lands every bucket inside a node.
template <typename ArrayType>
template <typename IndexType>
void Flatbush<ArrayType>::sort(
    detail::HilbertValues& iValues, size_t iLeft, size_t iRight, uint32_t iShift, std::vector<size_t>& ioStack) {
  // Below this a histogram costs more than the comparison sort it would replace
  static constexpr auto kRadixCutoff = 512UL;
  static constexpr auto kRadixBits = 8U;
  static constexpr auto kDigits = 1UL << kRadixBits;
  static constexpr auto kDigitMask = static_cast<detail::HilbertValueType>(kDigits - 1UL);
  const auto wNodeSize = nodeSize();
  const auto wShift = iShift - kRadixBits;

  // Membership is settled once a range lies inside one node, exactly as the quicksort has it
  if (iLeft / wNodeSize >= iRight / wNodeSize) {
    return;
  }

  // A short range cannot repay a whole histogram, so hand it to the comparison sort
  if (iRight - iLeft < kRadixCutoff) {
    sort<IndexType>(iValues, iLeft, iRight, ioStack);
    return;
  }

  // Positions are bounded by the uint32_t item count, so the cursors need no more width
  std::array<uint32_t, kDigits> wBucketEnd = { 0 };
  std::array<uint32_t, kDigits> wCursor = { 0 };

  for (auto wIdx = iLeft; wIdx <= iRight; ++wIdx) {
    ++wBucketEnd[(iValues[wIdx] >> wShift) & kDigitMask];
  }

  auto wRunning = static_cast<uint32_t>(iLeft);

  for (size_t wDigit = 0UL; wDigit < kDigits; ++wDigit) {
    wCursor[wDigit] = wRunning;
    wRunning += wBucketEnd[wDigit];
    wBucketEnd[wDigit] = wRunning;
  }

  // Each misplaced element is thrown straight at its own bucket's cursor, which drags another
  // one back in return, so every swap settles at least one element and the cycles terminate
  for (size_t wDigit = 0UL; wDigit < kDigits; ++wDigit) {
    while (wCursor[wDigit] < wBucketEnd[wDigit]) {
      const auto wTarget = (iValues[wCursor[wDigit]] >> wShift) & kDigitMask;

      if (wTarget != wDigit) {
        swap<IndexType>(iValues, wCursor[wDigit], wCursor[wTarget]);
      }

      ++wCursor[wTarget];
    }
  }

  if (wShift == 0U) {
    return;
  }

  auto wStart = static_cast<uint32_t>(iLeft);

  for (size_t wDigit = 0UL; wDigit < kDigits; ++wDigit) {
    if (wBucketEnd[wDigit] > wStart + 1U) {
      sort<IndexType>(iValues, wStart, wBucketEnd[wDigit] - 1U, wShift, ioStack);
    }

    wStart = wBucketEnd[wDigit];
  }
}

// custom quicksort that partially sorts bbox data alongside the hilbert values
template <typename ArrayType>
template <typename IndexType>
void Flatbush<ArrayType>::sort(detail::HilbertValues& iValues,
                               size_t iLeft,
                               size_t iRight,
                               std::vector<size_t>& ioStack) {
  // Scale the initial stack capacity with the sortable key width; the vector grows if a pivot goes bad
  static constexpr auto kStackReserve = 4UL * std::numeric_limits<detail::HilbertValueType>::digits;
  const auto wNodeSize = nodeSize();
  auto& wStack = ioStack;
  wStack.clear();
  wStack.reserve(kStackReserve);
  wStack.push_back(iLeft);
  wStack.push_back(iRight);

  while (wStack.size() > 1) {
    const auto wRight = wStack.back();
    wStack.pop_back();
    const auto wLeft = wStack.back();
    wStack.pop_back();

    // Once a range lies inside one node its membership is already settled, and order within
    // a node cannot change that node's bounding box, so there is nothing left to sort
    if (wLeft / wNodeSize < wRight / wNodeSize) {
      const auto wStart = iValues[wLeft];
      const auto wMid = iValues[(wLeft + wRight) >> 1];
      const auto wEnd = iValues[wRight];
      const auto wPivot = ((wStart > wMid) != (wStart > wEnd)) ? wStart
                          : ((wMid < wStart) != (wMid < wEnd)) ? wMid
                                                               : wEnd;
      auto wPivotLeft = wLeft - 1UL;
      auto wPivotRight = wRight + 1UL;

#if defined(FLATBUSH_USE_SIMD)
#if FLATBUSH_USE_SIMD >= FLATBUSH_USE_AVX512
      static constexpr size_t kSortBatch = sizeof(__m512i) / sizeof(detail::HilbertValueType);
      const auto wPivotVec = _mm512_set1_epi32(static_cast<int32_t>(wPivot));
      const auto wScanMask = [&](size_t iPos, bool iScanLeft) noexcept -> uint32_t {
        const auto wVals = _mm512_loadu_si512(&iValues[iPos]);
        return iScanLeft ? _mm512_cmp_epu32_mask(wPivotVec, wVals, _MM_CMPINT_LE)
                         : _mm512_cmp_epu32_mask(wVals, wPivotVec, _MM_CMPINT_LE);
      };
#elif FLATBUSH_USE_SIMD >= FLATBUSH_USE_AVX2
      static constexpr size_t kSortBatch = sizeof(__m256i) / sizeof(detail::HilbertValueType);
      const auto wPivotVec = _mm256_xor_si256(_mm256_set1_epi32(static_cast<int32_t>(wPivot)), detail::kWideIndexBias);
      const auto wScanMask = [&](size_t iPos, bool iScanLeft) noexcept -> uint32_t {
        const auto wVals = _mm256_xor_si256(_mm256_loadu_si256(detail::bit_cast<const __m256i*>(&iValues[iPos])),
                                            detail::kWideIndexBias);
        const auto wCmp = iScanLeft ? _mm256_cmpgt_epi32(wPivotVec, wVals) : _mm256_cmpgt_epi32(wVals, wPivotVec);
        return ~static_cast<uint32_t>(_mm256_movemask_ps(_mm256_castsi256_ps(wCmp))) & 0xFFU;
      };
#else
      static constexpr size_t kSortBatch = sizeof(__m128i) / sizeof(detail::HilbertValueType);
      const auto wPivotVec = _mm_xor_si128(_mm_set1_epi32(static_cast<int32_t>(wPivot)), detail::kOffset32);
      const auto wScanMask = [&](size_t iPos, bool iScanLeft) noexcept -> uint32_t {
        const auto wVals = _mm_xor_si128(_mm_loadu_si128(detail::bit_cast<const __m128i*>(&iValues[iPos])),
                                         detail::kOffset32);
        const auto wCmp = iScanLeft ? _mm_cmpgt_epi32(wPivotVec, wVals) : _mm_cmpgt_epi32(wVals, wPivotVec);
        return ~static_cast<uint32_t>(_mm_movemask_ps(_mm_castsi128_ps(wCmp))) & 0xFU;
      };
#endif
#endif  // defined(FLATBUSH_USE_SIMD)

      while (true) {
#if defined(FLATBUSH_USE_SIMD)
        // SIMD-accelerated left scan: skip batches where all values < pivot
        for (auto wPos = wPivotLeft + 1; wPos + kSortBatch <= wPivotRight; wPos += kSortBatch, wPivotLeft = wPos - 1) {
          if (const auto wMask = wScanMask(wPos, true)) {
            wPivotLeft = wPos + detail::lowestSetBitIndex(wMask) - 1;
            break;
          }
        }
#endif  // defined(FLATBUSH_USE_SIMD)
        while (iValues[++wPivotLeft] < wPivot);

#if defined(FLATBUSH_USE_SIMD)
        // SIMD-accelerated right scan: skip batches where all values > pivot
        for (auto wPos = wPivotRight - kSortBatch; wPivotRight > wPivotLeft + kSortBatch;
             wPos -= kSortBatch, wPivotRight -= kSortBatch) {
          if (const auto wMask = wScanMask(wPos, false)) {
            wPivotRight = wPos + detail::highestSetBitIndex(wMask) + 1;
            break;
          }
        }
#endif  // defined(FLATBUSH_USE_SIMD)
        while (iValues[--wPivotRight] > wPivot);

        if (wPivotLeft >= wPivotRight) {
          break;
        }

        swap<IndexType>(iValues, wPivotLeft, wPivotRight);
      }

      wStack.push_back(wLeft);
      wStack.push_back(wPivotRight);
      wStack.push_back(wPivotRight + 1UL);
      wStack.push_back(wRight);
    }
  }
}

// swap two values and two corresponding boxes
template <typename ArrayType>
template <typename IndexType>
void Flatbush<ArrayType>::swap(detail::HilbertValues& iValues, size_t iLeft, size_t iRight) noexcept {
  std::swap(iValues[iLeft], iValues[iRight]);
  std::swap(mBoxes[iLeft], mBoxes[iRight]);

  auto wIndexes = indexes<IndexType>();
  std::swap(wIndexes[iLeft], wIndexes[iRight]);
}

template <typename ArrayType>
template <typename IndexType, typename FilterFn, typename Visitor>
bool Flatbush<ArrayType>::searchImpl(const Box<ArrayType>& iBounds,
                                     const FilterFn& iFilterFn,
                                     size_t iMaxResults,
                                     Visitor& iVisitorFn) const {
  static constexpr auto kDefaultFilterFn = std::is_same<typename std::decay<FilterFn>::type, DefaultFilterFn>::value;
  static constexpr auto kDefaultVisitorFn = std::is_same<typename std::decay<Visitor>::type, DefaultVisitor>::value;
  static constexpr auto kAnyMatchVisitorFn = std::is_same<typename std::decay<Visitor>::type, AnyMatchVisitor>::value;
  // Every node holds at least one item, so without a filter a contained one already proves a match
  static constexpr auto kStopAtContained = kDefaultFilterFn && kAnyMatchVisitorFn;
  static constexpr size_t kIntersectMaskSize = std::numeric_limits<uint64_t>::digits;

  if (iMaxResults == 0UL || !canDoSearch(iBounds)) {
    return true;
  }

  const auto wNumItems = numItems();
  size_t wNumResults = 0UL;

  if (kDefaultVisitorFn) {
    auto& wResults = detail::bit_cast<const DefaultVisitor*>(&iVisitorFn)->mResults;
    wResults.reserve(std::min(iMaxResults, detail::approximateResultsSize(mBounds, iBounds, wNumItems)));
  }

  // Emit a contiguous leaf range known to lie inside the query box
  const auto wVisitContained = [&](size_t iStart, size_t iEnd) -> bool {
    if (kDefaultFilterFn && kDefaultVisitorFn) {
      auto& wResults = detail::bit_cast<const DefaultVisitor*>(&iVisitorFn)->mResults;
      const auto wBegin = indexes<IndexType>() + iStart;
      const auto wCopyCount = std::min(iEnd - iStart, iMaxResults - wNumResults);
      wResults.insert(wResults.end(), wBegin, wBegin + wCopyCount);
      wNumResults += wCopyCount;
    } else {
      for (size_t wPosition = iStart; wPosition < iEnd && wNumResults < iMaxResults; ++wPosition) {
        const auto wIndex = getIndex<IndexType>(wPosition);

        if (iFilterFn(wIndex, mBoxes[wPosition])) {
          ++wNumResults;
          if (!iVisitorFn(wIndex, mBoxes[wPosition])) {
            return false;
          }
        }
      }
    }

    return true;
  };

  // Fast path: query covers the entire index, so every item matches
  if (detail::boxContains(iBounds, mBounds)) {
    return wVisitContained(0UL, wNumItems);
  }

  // Depth-first traversal starting below the root, whose bounds are already checked above
  const auto wNodeSize = nodeSize();
  std::vector<SearchNode<IndexType>> wQueue;
  wQueue.reserve(wNodeSize << 2U);
  wQueue.emplace_back(getIndex<IndexType>(mBoxes.size() - 1UL), mLevelBounds.size() - 2UL);

  while (!wQueue.empty() && wNumResults < iMaxResults) {
    const auto wNode = wQueue.back();
    wQueue.pop_back();
    auto wNodeIndex = decodeNodeIndex(wNode.mIndex);
    const auto wLevel = static_cast<size_t>(wNode.mLevel);
    const auto wContained = (wNode.mIndex & 1U) != 0U;
    const auto wInternalNode = wLevel != 0UL;

    if (wContained) {
      // Contained subtree: descend to its first leaf and emit the contiguous range without box checks
      auto wCount = wNodeSize;

      for (auto wDepth = wLevel; wDepth > 0UL; --wDepth) {
        wNodeIndex = decodeNodeIndex(getIndex<IndexType>(wNodeIndex));
        wCount = std::min(wCount * wNodeSize, wNumItems);
      }

      const auto wEnd = std::min(wNodeIndex + wCount, wNumItems);
      if (!wVisitContained(wNodeIndex, wEnd)) {
        return false;
      }

      continue;
    }

    const auto wEnd = std::min(wNodeIndex + wNodeSize, mLevelBounds[wLevel]);
    detail::prefetchNode(&mBoxes[wNodeIndex], wEnd - wNodeIndex);
    // Whenever the node just popped is a leaf it pushes no children, so the new top is the
    // one after it; requesting it now gives the load a whole node of work to hide behind
    if (!wQueue.empty() && (wQueue.back().mIndex & 1U) == 0U) {
      const auto wNextIndex = decodeNodeIndex(wQueue.back().mIndex);
      detail::prefetchNode(&mBoxes[wNextIndex], std::min(wNodeSize, mBoxes.size() - wNextIndex));
    }

    if (wInternalNode) {
      // Internal node: enqueue intersecting children, tagging fully contained ones
      const auto wChildLevel = wLevel - 1UL;

      for (auto wPosition = wNodeIndex; wPosition < wEnd; ++wPosition) {
        if (detail::boxesIntersect(iBounds, mBoxes[wPosition])) {
          const auto wChildContained = detail::boxContains(iBounds, mBoxes[wPosition]);

          if (kStopAtContained && wChildContained) {
            return false;
          }

          wQueue.emplace_back(getIndex<IndexType>(wPosition) | (wChildContained ? 1U : 0U), wChildLevel);
        }
      }
    } else {
      // Leaf node: test intersections in 64-item bitmask batches, then filter and visit hits
      for (auto wStart = wNodeIndex; wStart < wEnd && wNumResults < iMaxResults;) {
        // Cap candidates by remaining result slots so the filter loop needs no limit check.
        const auto wCount = std::min({ kIntersectMaskSize, wEnd - wStart, iMaxResults - wNumResults });
        uint64_t wMask = 0U;
        // One bit per hit separates intersection checks from filtering.
        for (size_t wLane = 0UL; wLane < wCount; ++wLane) {
          const auto wIntersect = detail::boxesIntersect(iBounds, mBoxes[wStart + wLane]);
          wMask |= static_cast<uint64_t>(wIntersect) << wLane;
        }
        // Find the lowest set bits to preserve result and callback order.
        while (wMask != 0U) {
          const auto wLane = detail::lowestSetBitIndex(wMask);
          wMask &= wMask - 1U;
          const auto wPosition = wStart + wLane;
          const auto wIndex = getIndex<IndexType>(wPosition);

          if (iFilterFn(wIndex, mBoxes[wPosition])) {
            ++wNumResults;
            if (!iVisitorFn(wIndex, mBoxes[wPosition])) {
              return false;
            }
          }
        }

        wStart += wCount;
      }
    }
  }

  return true;
}

template <typename ArrayType>
template <typename Visitor, typename FilterFn>
auto Flatbush<ArrayType>::search(Visitor&& iVisitorFn,
                                 const Box<ArrayType>& iBounds,
                                 const FilterFn& iFilterFn,
                                 size_t iMaxResults) const -> SearchVisitedResultFrom<Visitor> {
  if (mIsWideIndex) {
    return searchImpl<WideIndexType>(iBounds, iFilterFn, iMaxResults, iVisitorFn);
  }

  return searchImpl<NarrowIndexType>(iBounds, iFilterFn, iMaxResults, iVisitorFn);
}

template <typename ArrayType>
template <typename FilterFn>
std::vector<size_t> Flatbush<ArrayType>::search(const Box<ArrayType>& iBounds,
                                                const FilterFn& iFilterFn,
                                                size_t iMaxResults) const {
  std::vector<size_t> wResults;
  static_cast<void>(search(DefaultVisitor { wResults }, iBounds, iFilterFn, iMaxResults));
  return wResults;
}

template <typename ArrayType>
template <typename FilterFn>
bool Flatbush<ArrayType>::collides(const Box<ArrayType>& iBounds, const FilterFn& iFilterFn) const {
  return !search(AnyMatchVisitor {}, iBounds, iFilterFn, 1);
}

template <typename ArrayType>
template <typename IndexType, typename FilterFn, typename DistanceFn, typename Visitor>
bool Flatbush<ArrayType>::neighborsImpl(const Point<ArrayType>& iPoint,
                                        size_t iMaxResults,
                                        double iMaxDistance,
                                        const FilterFn& iFilterFn,
                                        const DistanceFn& iDistanceFn,
                                        Visitor& iVisitorFn) const {
  static constexpr auto kMergeThreshold = 128UL * 1024UL;
  static constexpr auto kIsWideIndex = std::is_same<IndexType, WideIndexType>::value;
  static_assert(gMaxNumNodes <= kMergeThreshold, "Narrow index cannot exceed merge threshold");
  static constexpr auto kDefaultDistFn = std::is_same<typename std::decay<DistanceFn>::type, DefaultDistanceFn>::value;
  static constexpr auto kDefaultFilterFn = std::is_same<typename std::decay<FilterFn>::type, DefaultFilterFn>::value;
  static constexpr auto kDefaultVisitorFn = std::is_same<typename std::decay<Visitor>::type, DefaultVisitor>::value;
  // The bound inside counts every item under a node, so a filter that rejects some of them, or
  // a metric that cannot say where a box ends, both invalidate it
  static constexpr auto kCanBound = kDefaultDistFn && kDefaultFilterFn;
  // Whether we can return all results without further filtering or distance checks
  static constexpr auto kCanReturnAll = kCanBound && kDefaultVisitorFn;
  // A custom metric owns its units, so its threshold is taken as given; the built-in one
  // compares squared distances to keep the square root out of the traversal
  const auto wThreshold = kDefaultDistFn ? iMaxDistance * iMaxDistance : iMaxDistance;

  if (!canDoNeighbors(iPoint, iMaxResults, iDistanceFn, iMaxDistance, wThreshold)) {
    return true;
  }

  const auto wNumItems = numItems();
  const auto wNodeSize = nodeSize();
  const auto wReturnAll = kCanReturnAll && iMaxResults >= wNumItems &&
                          (iMaxDistance >= gMaxDistance ||
                           detail::computeMaxDistanceSquared(iPoint, mBounds) <= wThreshold);
  std::vector<NeighborNode<IndexType>> wQueue;
  wQueue.reserve(wReturnAll ? wNumItems : (wNodeSize << 2U));

  if (kDefaultVisitorFn) {
    auto& wResults = detail::bit_cast<const DefaultVisitor*>(&iVisitorFn)->mResults;
    wResults.reserve(std::min(wNumItems, iMaxResults));
  }

  // Fast path: every item qualifies, so score and sort all leaves directly without tree traversal
  if (wReturnAll) {
    for (size_t wPosition = 0UL; wPosition < wNumItems; ++wPosition) {
      wQueue.emplace_back(getIndex<IndexType>(wPosition), 0UL, iDistanceFn(iPoint, mBoxes[wPosition]));
    }

    std::sort(wQueue.begin(), wQueue.end());

    for (auto wItem = wQueue.rbegin(); wItem != wQueue.rend(); ++wItem) {
      if (!iVisitorFn(wItem->mId, mBoxes[0], wItem->mDistance)) {
        return false;
      }
    }

    return true;
  }

  // Wanting a single result makes the closest leaf accepted so far a valid bound: nothing
  // farther away can displace it, so anything beyond it need not be queued at all
  const auto wTrackNearest = iMaxResults == 1UL;
  const auto wUseHeap = kIsWideIndex && std::min(iMaxResults, wNumItems) > kMergeThreshold;
  // Every item under a node sits inside that node's box, so once a subtree is known to hold at
  // least iMaxResults of them its farthest corner is an upper bound on the k-th distance
  auto wBound = wThreshold;
  size_t wBoundLevel = 0UL;

  for (size_t wItems = 1UL; wItems < iMaxResults && wBoundLevel + 1UL < mLevelBounds.size(); ++wBoundLevel) {
    wItems = std::min(wItems * wNodeSize, wNumItems);
  }

  // A greedy first descent finds a real leaf to bound by, queueing every sibling it scores on the way
  if (kCanBound && wTrackNearest && mLevelBounds.size() > 2UL) {
    auto wNodeIndex = decodeNodeIndex(getIndex<IndexType>(mBoxes.size() - 1UL));

    for (auto wLevel = mLevelBounds.size() - 2UL;; --wLevel) {
      const auto wEnd = std::min(wNodeIndex + wNodeSize, mLevelBounds[wLevel]);
      const auto wIsLeaf = wLevel == 0UL;
      auto wBestSlot = wQueue.size();
      auto wBestDist = gMaxDistance;
      detail::prefetchNode(&mBoxes[wNodeIndex], wEnd - wNodeIndex);

      for (auto wPosition = wNodeIndex; wPosition < wEnd; ++wPosition) {
        const auto wDistance = static_cast<double>(iDistanceFn(iPoint, mBoxes[wPosition]));
        wQueue.emplace_back(wPosition, wLevel, wDistance);
        // ties pop newest first, so follow the last tied child just as the traversal would
        const auto wIsBetter = wDistance <= wBestDist;
        wBestDist = wIsBetter ? wDistance : wBestDist;
        wBestSlot = wIsBetter ? wQueue.size() - 1UL : wBestSlot;
      }

      if (wIsLeaf) {
        wBound = std::min(wBound, wBestDist);
        break;
      }

      wNodeIndex = decodeNodeIndex(getIndex<IndexType>(wQueue[wBestSlot].mId));
      wQueue.erase(wQueue.begin() + static_cast<ptrdiff_t>(wBestSlot));
    }

    const auto wOutOfBounds = [wBound](const NeighborNode<IndexType>& iItem) noexcept {
      return iItem.mDistance > wBound;
    };
    wQueue.erase(std::remove_if(wQueue.begin(), wQueue.end(), wOutOfBounds), wQueue.end());
    std::sort(wQueue.begin(), wQueue.end());
  } else {
    // Seed traversal with the root node
    wQueue.emplace_back(mBoxes.size() - 1UL, mLevelBounds.size() - 1UL, 0.0);
  }

  if (wQueue.empty()) {
    return true;
  }

  // Best-first traversal: always emit or expand the closest queued entry
  size_t wNumResults = 0UL;
  auto wEntry = wQueue.back();
  wQueue.pop_back();

  while (true) {
    const auto wQueueSize = wQueue.size();

    if (wEntry.mLevel == 0U) {
      // Leaf item: emit directly to the visitor
      const auto wPosition = wEntry.mId;
      if (!iVisitorFn(getIndex<IndexType>(wPosition), mBoxes[wPosition], wEntry.mDistance)) {
        return false;
      }
      ++wNumResults;
    } else {
      // Node entry: prefetch and enqueue children within the current distance bound
      const auto wNodeIndex = decodeNodeIndex(getIndex<IndexType>(wEntry.mId));
      const auto wLevel = static_cast<size_t>(wEntry.mLevel - 1U);
      const auto wLevelEnd = mLevelBounds[wLevel];
      const auto wLastAtLevel = wLevelEnd - 1UL;
      const auto wEnd = std::min(wNodeIndex + wNodeSize, wLevelEnd);
      const auto wInternalNode = wLevel != 0UL;

      detail::prefetchNode(&mBoxes[wNodeIndex], wEnd - wNodeIndex);
      // If the next queued entry is a subtree, overlap its fetch with this node scan
      if (!wTrackNearest && !wQueue.empty()) {
        const auto& wNext = wUseHeap ? wQueue.front() : wQueue.back();
        if (wNext.mLevel != 0U) {
          const auto wNextIndex = decodeNodeIndex(getIndex<IndexType>(wNext.mId));
          const auto wNextEnd = std::min(wNextIndex + wNodeSize, mLevelBounds[wNext.mLevel - 1U]);
          detail::prefetchNode(&mBoxes[wNextIndex], wNextEnd - wNextIndex);
        }
      }

      // only a full node carries the count guarantee, and just the last of a level can be short
      const auto wCanTighten = kCanBound && wInternalNode && wLevel >= wBoundLevel;
      const auto wCanTightenNearest = wTrackNearest && !wInternalNode;

      for (auto wPosition = wNodeIndex; wPosition < wEnd; ++wPosition) {
        const auto wDistance = static_cast<double>(iDistanceFn(iPoint, mBoxes[wPosition]));

        if (wDistance <= wBound) {
          if (!wInternalNode && !iFilterFn(getIndex<IndexType>(wPosition), mBoxes[wPosition])) {
            continue;
          }

          wQueue.emplace_back(wPosition, wLevel, wDistance);
          wBound = wCanTightenNearest ? wDistance : wBound;
          wBound = wCanTighten && wPosition != wLastAtLevel
                       ? std::min(wBound, detail::computeMaxDistanceSquared(iPoint, mBoxes[wPosition]))
                       : wBound;
        }
      }
    }

    if (wQueue.empty() || wNumResults >= iMaxResults) {
      break;
    }

    // Restore queue ordering (heap for large k, sorted merge for small k) and advance to the next entry
    if (wUseHeap) {
      for (auto wSize = wQueueSize + 1UL; wSize <= wQueue.size(); ++wSize) {
        std::push_heap(wQueue.begin(), wQueue.begin() + static_cast<ptrdiff_t>(wSize));
      }
      std::pop_heap(wQueue.begin(), wQueue.end());
    } else if (wQueue.size() > wQueueSize) {
      const auto wMid = wQueue.begin() + static_cast<ptrdiff_t>(wQueueSize);
      std::sort(wMid, wQueue.end());
      std::inplace_merge(wQueue.begin(), wMid, wQueue.end());
    }

    wEntry = wQueue.back();
    wQueue.pop_back();
  }

  return true;
}

template <typename ArrayType>
template <typename Visitor, typename FilterFn, typename DistanceFn>
auto Flatbush<ArrayType>::neighbors(Visitor&& iVisitorFn,
                                    const Point<ArrayType>& iPoint,
                                    size_t iMaxResults,
                                    double iMaxDistance,
                                    const FilterFn& iFilterFn,
                                    const DistanceFn& iDistanceFn) const -> NeighborsVisitedResultFrom<Visitor> {
  if (mIsWideIndex) {
    return neighborsImpl<WideIndexType>(iPoint, iMaxResults, iMaxDistance, iFilterFn, iDistanceFn, iVisitorFn);
  }

  return neighborsImpl<NarrowIndexType>(iPoint, iMaxResults, iMaxDistance, iFilterFn, iDistanceFn, iVisitorFn);
}

template <typename ArrayType>
template <typename FilterFn, typename DistanceFn>
std::vector<size_t> Flatbush<ArrayType>::neighbors(const Point<ArrayType>& iPoint,
                                                   size_t iMaxResults,
                                                   double iMaxDistance,
                                                   const FilterFn& iFilterFn,
                                                   const DistanceFn& iDistanceFn) const {
  std::vector<size_t> wResults;
  static_cast<void>(neighbors(DefaultVisitor { wResults }, iPoint, iMaxResults, iMaxDistance, iFilterFn, iDistanceFn));
  return wResults;
}
}  // namespace flatbush

#endif  // FLATBUSH_FLATBUSH_H
