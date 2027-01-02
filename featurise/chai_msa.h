// chai-1's MSA inputs where AlphaFold 3's differ, once there is an alignment: shared/af3/featurise/chai-msa.js, whose
// header says what and why (af3-any-model 1f9b3cf _chai_msa; a query-only alignment is none, ColabFold ebbd90d).
// test:featurise holds the two to the same bytes.
#pragma once
#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <cstdint>
#include <cstring>
#include <map>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include "featurise.h"
#include "chai_pool.h"

#if !LF_CHAI_X86_AVX512 || !LF_SIMD_X86_AVX512_CAPABLE || defined(__CUDACC__)
#undef LF_CHAI_MSA_AVX512
#define LF_CHAI_MSA_AVX512 0
#elif !defined(LF_CHAI_MSA_AVX512)
#define LF_CHAI_MSA_AVX512 1
#endif

#if defined(__aarch64__) && !defined(__CUDACC__) && (!defined(__BYTE_ORDER__) || __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__)
#define LF_CHAI_ARM64_NEON 1
#include <arm_neon.h>
#else
#define LF_CHAI_ARM64_NEON 0
#endif

namespace lf {

struct ChaiRow { std::vector<int> tokens, deletions; };

namespace chai_detail {

inline const std::array<int8_t, 256>& chaiAaLut() {
  static const std::array<int8_t, 256> LUT = [] {
    std::array<int8_t, 256> t; t.fill(-1);
    for (int c = 'A'; c <= 'Z'; ++c) t[c] = 20;
    const char* PROTEIN = "ARNDCQEGHILKMFPSTWYV";
    for (int i = 0; i < 20; ++i) t[(unsigned char)PROTEIN[i]] = (int8_t)i;
    t[(unsigned char)'-'] = (int8_t)MSA_GAP;
    return t;
  }();
  return LUT;
}

// Same mapping as chaiAaLut(), except lowercase insertions 'a'..'z' map to -2 (other ignored bytes to -1).
inline const std::array<int8_t, 256>& chaiAaLut2() {
  static const std::array<int8_t, 256> LUT = [] {
    std::array<int8_t, 256> t; t.fill(-1);
    for (int c = 'a'; c <= 'z'; ++c) t[(size_t)c] = -2;
    for (int c = 'A'; c <= 'Z'; ++c) t[(size_t)c] = 20;
    const char* PROTEIN = "ARNDCQEGHILKMFPSTWYV";
    for (int i = 0; i < 20; ++i) t[(unsigned char)PROTEIN[i]] = (int8_t)i;
    t[(unsigned char)'-'] = (int8_t)MSA_GAP;
    return t;
  }();
  return LUT;
}

// 64-byte VPERMB LUT indexed by (ch & 0x3F): 'A'..'Z' (0x41..0x5A -> 1..26) and '-' (0x2D -> 45) are disjoint.
inline constexpr std::array<uint8_t, 64> makeChaiVpermbLut64() noexcept {
  std::array<uint8_t, 64> t{};
  for (int i = 0; i < 64; ++i) t[(size_t)i] = 20;
  constexpr char kProt[21] = "ARNDCQEGHILKMFPSTWYV";
  for (int i = 0; i < 20; ++i) t[(size_t)((unsigned char)kProt[i] & 0x3Fu)] = (uint8_t)i;
  t[(size_t)((unsigned char)'-' & 0x3Fu)] = (uint8_t)MSA_GAP;
  return t;
}
alignas(64) inline constexpr std::array<uint8_t, 64> CHAI_VPERMB_LUT64 = makeChaiVpermbLut64();

inline void chaiAccumDelTileScalar(const uint8_t* delBase, const int* keptPtr, size_t nKeptSz,
                                   size_t w, int k0, int len, int64_t* tileDel) noexcept {
  if (len <= 0) return;
  std::memset(tileDel, 0, (size_t)len * sizeof(int64_t));
  if (nKeptSz == 0) return;
  uint16_t accDel[64];
  for (int base = 0; base < len; base += 64) {
    const int chunk = std::min(64, len - base);
    for (size_t ri = 0; ri < nKeptSz; ) {
      // Batch <= 255 rows in uint16_t (max 255*255 = 65025 < 65535) so compilers auto-vectorize cleanly.
      const size_t batchEnd = std::min(nKeptSz, ri + (size_t)255);
      std::memset(accDel, 0, (size_t)chunk * sizeof(uint16_t));
      for (; ri < batchEnd; ++ri) {
        const uint8_t* dRow = delBase + (size_t)keptPtr[ri] * w + (size_t)(k0 + base);
        for (int kk = 0; kk < chunk; ++kk) accDel[kk] = (uint16_t)(accDel[kk] + dRow[kk]);
      }
      for (int kk = 0; kk < chunk; ++kk) tileDel[base + kk] += (int64_t)accDel[kk];
    }
  }
}

#if LF_CHAI_X86_AVX2
__attribute__((target("avx2")))
inline void chaiTokeniseExactBytesAvx2(std::string_view row, size_t width, uint8_t* tokOut, uint8_t* delOut) {
  if (width == 0) return;
  const int8_t* LUT = chaiAaLut().data();
  // Mapping for 'A'..'Z' (offset 0..25): ARNDCQEGHILKMFPSTWYV -> 0..19, B/J/O/U/X/Z -> 20.
  const __m256i vLutLo = _mm256_setr_epi8(
      0, 20, 4, 3, 6, 13, 7, 8, 9, 20, 11, 10, 12, 2, 20, 14,
      0, 20, 4, 3, 6, 13, 7, 8, 9, 20, 11, 10, 12, 2, 20, 14);
  const __m256i vLutHi = _mm256_setr_epi8(
      5, 1, 15, 16, 20, 19, 17, 20, 18, 20, 20, 20, 20, 20, 20, 20,
      5, 1, 15, 16, 20, 19, 17, 20, 18, 20, 20, 20, 20, 20, 20, 20);
  const __m256i vA = _mm256_set1_epi8('A');
  const __m256i vLo = _mm256_set1_epi8('A' - 1);
  const __m256i vHi = _mm256_set1_epi8('Z' + 1);
  const __m256i vLoa = _mm256_set1_epi8('a' - 1);
  const __m256i vHiz = _mm256_set1_epi8('z' + 1);
  const __m256i vDash = _mm256_set1_epi8('-');
  const __m256i vGap = _mm256_set1_epi8((char)MSA_GAP);
  const __m256i v15 = _mm256_set1_epi8(15);
  const __m256i v16 = _mm256_set1_epi8(16);
  const __m256i vZero = _mm256_setzero_si256();
  size_t out = 0;
  int lower = 0;
  const unsigned char* p = reinterpret_cast<const unsigned char*>(row.data());
  const unsigned char* const end = p + row.size();
  while ((size_t)(end - p) >= 32 && out + 32 <= width) {
    const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p));
    const __m256i isUp = _mm256_and_si256(_mm256_cmpgt_epi8(v, vLo), _mm256_cmpgt_epi8(vHi, v));
    const __m256i isDash = _mm256_cmpeq_epi8(v, vDash);
    const __m256i isAligned = _mm256_or_si256(isUp, isDash);
    const uint32_t aMask = (uint32_t)_mm256_movemask_epi8(isAligned);

    const __m256i idx = _mm256_sub_epi8(v, vA);
    const __m256i isHi = _mm256_cmpgt_epi8(idx, v15);
    const __m256i loRes = _mm256_shuffle_epi8(vLutLo, idx);
    const __m256i hiRes = _mm256_shuffle_epi8(vLutHi, _mm256_sub_epi8(idx, v16));
    const __m256i res = _mm256_blendv_epi8(_mm256_blendv_epi8(loRes, hiRes, isHi), vGap, isDash);

    if (aMask == 0xFFFFFFFFu) {
      _mm256_storeu_si256(reinterpret_cast<__m256i*>(tokOut + out), res);
      _mm256_storeu_si256(reinterpret_cast<__m256i*>(delOut + out), vZero);
      if (lower > 0) {
        delOut[out] = (uint8_t)(lower > 255 ? 255 : lower);
        lower = 0;
      }
      p += 32;
      out += 32;
      continue;
    }

    const __m256i isLower = _mm256_and_si256(_mm256_cmpgt_epi8(v, vLoa), _mm256_cmpgt_epi8(vHiz, v));
    const uint32_t lMask = (uint32_t)_mm256_movemask_epi8(isLower);
    if (aMask == 0u) {
      lower += chaiPopcnt32(lMask);
      if (lower > 255) lower = 255;
      p += 32;
      continue;
    }

    // Insertion-tolerant 4 x 8-byte lane compaction (writes stay strictly within [out, out + 32) <= width).
    const size_t outStart = out;
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(delOut + outStart), vZero);
    const __m128i lo128 = _mm256_castsi256_si128(res);
    const __m128i hi128 = _mm256_extracti128_si256(res, 1);
    const uint8_t m0 = (uint8_t)(aMask & 0xFFu);
    const uint8_t m1 = (uint8_t)((aMask >> 8) & 0xFFu);
    const uint8_t m2 = (uint8_t)((aMask >> 16) & 0xFFu);
    const uint8_t m3 = (uint8_t)((aMask >> 24) & 0xFFu);
    uint8_t* dst = tokOut + outStart;
    _mm_storel_epi64((__m128i*)dst, _mm_shuffle_epi8(lo128, _mm_loadl_epi64((const __m128i*)&CHAI_COMPACT8_LUT[m0])));
    dst += CHAI_POPCNT8_LUT[m0];
    _mm_storel_epi64((__m128i*)dst, _mm_shuffle_epi8(_mm_srli_si128(lo128, 8), _mm_loadl_epi64((const __m128i*)&CHAI_COMPACT8_LUT[m1])));
    dst += CHAI_POPCNT8_LUT[m1];
    _mm_storel_epi64((__m128i*)dst, _mm_shuffle_epi8(hi128, _mm_loadl_epi64((const __m128i*)&CHAI_COMPACT8_LUT[m2])));
    dst += CHAI_POPCNT8_LUT[m2];
    _mm_storel_epi64((__m128i*)dst, _mm_shuffle_epi8(_mm_srli_si128(hi128, 8), _mm_loadl_epi64((const __m128i*)&CHAI_COMPACT8_LUT[m3])));
    dst += CHAI_POPCNT8_LUT[m3];
    const size_t outN = (size_t)(dst - (tokOut + outStart));

    const int firstA = chaiCtz32(aMask);
    const int lastA = 31 - chaiClz32(aMask);
    const uint32_t leadMask = (1u << firstA) - 1u;
    const int totalLead = lower + chaiPopcnt32(lMask & leadMask);
    if (totalLead > 0) delOut[outStart] = (uint8_t)(totalLead > 255 ? 255 : totalLead);
    uint32_t inner = lMask & (((1u << lastA) - 1u) & ~leadMask);
    while (inner != 0u) {
      const int b = chaiCtz32(inner);
      const int nextA = chaiCtz32(aMask >> b) + b;
      const uint32_t runMask = (1u << nextA) - (1u << b);
      const int cnt = chaiPopcnt32(lMask & runMask);
      const size_t outIdx = outStart + (size_t)chaiPopcnt32(aMask & ((1u << nextA) - 1u));
      delOut[outIdx] = (uint8_t)cnt;
      inner &= ~((1u << nextA) - 1u);
    }
    const uint32_t trailMask = (lastA == 31) ? 0u : (~0u << (lastA + 1));
    lower = chaiPopcnt32(lMask & trailMask);
    out = outStart + outN;
    p += 32;
  }
  while (p < end && out < width) {
    const unsigned char ch = *p++;
    const int8_t code = LUT[ch];
    if (code >= 0) {
      tokOut[out] = (uint8_t)code;
      delOut[out] = (uint8_t)(lower > 255 ? 255 : lower);
      ++out;
      lower = 0;
    } else {
      lower += (unsigned)(ch - (unsigned char)'a') < 26u ? 1 : 0;
    }
  }
  if (out < width) {
    std::memset(tokOut + out, MSA_GAP, width - out);
    std::memset(delOut + out, 0, width - out);
  }
}

__attribute__((target("avx2")))
inline void chaiAccumDelTileAvx2(const uint8_t* delBase, const int* keptPtr, size_t nKeptSz,
                                 size_t w, int k0, int len, int64_t* tileDel) noexcept {
  if (len <= 0) return;
  std::memset(tileDel, 0, (size_t)len * sizeof(int64_t));
  if (nKeptSz == 0) return;
  const __m256i vZero = _mm256_setzero_si256();
  int kk = 0;
  for (; kk + 32 <= len; kk += 32) {
    size_t ri = 0;
    while (ri < nKeptSz) {
      // Flush into int64_t every <= 16,000,000 rows so uint32_t sums (<= 4.08e9) can never overflow.
      const size_t outerEnd = std::min(nKeptSz, ri + (size_t)16000000);
      __m256i sum32_0 = vZero, sum32_1 = vZero, sum32_2 = vZero, sum32_3 = vZero;
      while (ri < outerEnd) {
        // Accumulate <= 255 rows in uint16_t (max 255*255 = 65025 < 65535), then widen to uint32_t.
        const size_t batchEnd = std::min(outerEnd, ri + (size_t)255);
        __m256i accLo = vZero, accHi = vZero;
        for (; ri < batchEnd; ++ri) {
          const uint8_t* dRow = delBase + (size_t)keptPtr[ri] * w + (size_t)(k0 + kk);
          const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dRow));
          accLo = _mm256_add_epi16(accLo, _mm256_unpacklo_epi8(v, vZero));
          accHi = _mm256_add_epi16(accHi, _mm256_unpackhi_epi8(v, vZero));
        }
        sum32_0 = _mm256_add_epi32(sum32_0, _mm256_unpacklo_epi16(accLo, vZero));
        sum32_1 = _mm256_add_epi32(sum32_1, _mm256_unpackhi_epi16(accLo, vZero));
        sum32_2 = _mm256_add_epi32(sum32_2, _mm256_unpacklo_epi16(accHi, vZero));
        sum32_3 = _mm256_add_epi32(sum32_3, _mm256_unpackhi_epi16(accHi, vZero));
      }
      alignas(32) uint32_t s0[8], s1[8], s2[8], s3[8];
      _mm256_store_si256(reinterpret_cast<__m256i*>(s0), sum32_0);
      _mm256_store_si256(reinterpret_cast<__m256i*>(s1), sum32_1);
      _mm256_store_si256(reinterpret_cast<__m256i*>(s2), sum32_2);
      _mm256_store_si256(reinterpret_cast<__m256i*>(s3), sum32_3);
      for (int j = 0; j < 4; ++j) {
        tileDel[kk + 0 + j]  += (int64_t)s0[j];
        tileDel[kk + 4 + j]  += (int64_t)s1[j];
        tileDel[kk + 8 + j]  += (int64_t)s2[j];
        tileDel[kk + 12 + j] += (int64_t)s3[j];
        tileDel[kk + 16 + j] += (int64_t)s0[4 + j];
        tileDel[kk + 20 + j] += (int64_t)s1[4 + j];
        tileDel[kk + 24 + j] += (int64_t)s2[4 + j];
        tileDel[kk + 28 + j] += (int64_t)s3[4 + j];
      }
    }
  }
  for (; kk + 16 <= len; kk += 16) {
    size_t ri = 0;
    while (ri < nKeptSz) {
      const size_t outerEnd = std::min(nKeptSz, ri + (size_t)16000000);
      __m256i sum0 = vZero, sum1 = vZero;
      while (ri < outerEnd) {
        const size_t batchEnd = std::min(outerEnd, ri + (size_t)255);
        __m256i acc = vZero;
        for (; ri < batchEnd; ++ri) {
          const uint8_t* dRow = delBase + (size_t)keptPtr[ri] * w + (size_t)(k0 + kk);
          acc = _mm256_add_epi16(acc, _mm256_cvtepu8_epi16(
              _mm_loadu_si128(reinterpret_cast<const __m128i*>(dRow))));
        }
        sum0 = _mm256_add_epi32(sum0, _mm256_cvtepu16_epi32(_mm256_castsi256_si128(acc)));
        sum1 = _mm256_add_epi32(sum1, _mm256_cvtepu16_epi32(_mm256_extracti128_si256(acc, 1)));
      }
      alignas(32) uint32_t buf[16];
      _mm256_store_si256(reinterpret_cast<__m256i*>(buf + 0), sum0);
      _mm256_store_si256(reinterpret_cast<__m256i*>(buf + 8), sum1);
      for (int j = 0; j < 16; ++j) tileDel[kk + j] += (int64_t)buf[j];
    }
  }
  if (kk < len) {
    const int rem = len - kk;
    uint16_t acc[16];
    for (size_t ri = 0; ri < nKeptSz; ) {
      const size_t batchEnd = std::min(nKeptSz, ri + (size_t)255);
      std::memset(acc, 0, sizeof(acc));
      for (; ri < batchEnd; ++ri) {
        const uint8_t* dRow = delBase + (size_t)keptPtr[ri] * w + (size_t)(k0 + kk);
        for (int j = 0; j < rem; ++j) acc[j] = (uint16_t)(acc[j] + dRow[j]);
      }
      for (int j = 0; j < rem; ++j) tileDel[kk + j] += (int64_t)acc[j];
    }
  }
}

__attribute__((target("avx2")))
inline void chaiAdd4CountsMod256Avx2(uint8_t* dst0, const uint8_t* s1,
                                     const uint8_t* s2, const uint8_t* s3, size_t bytes) noexcept {
  size_t off = 0;
  for (; off + 32 <= bytes; off += 32) {
    const __m256i a = _mm256_add_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst0 + off)),
                                      _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s1 + off)));
    const __m256i b = _mm256_add_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(s2 + off)),
                                      _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s3 + off)));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst0 + off), _mm256_add_epi8(a, b));
  }
  for (; off < bytes; ++off) dst0[off] = (uint8_t)(dst0[off] + s1[off] + s2[off] + s3[off]);
}
#endif

#if LF_CHAI_MSA_AVX512
inline bool chaiHasAvx512BwMsa() noexcept { return lf::detail::hasAvx512Bw(); }
inline bool chaiHasAvx512Vbmi2() noexcept { return lf::detail::hasAvx512Vbmi2(); }

// AVX-512BW (non-VBMI2) 64-byte tokeniser fallback using VPSHUFB + 8x8-byte PSHUFB compaction.
__attribute__((target("avx512f,avx512bw,popcnt")))
inline void chaiTokeniseExactBytesAvx512Bw(std::string_view row, size_t width, uint8_t* tokOut, uint8_t* delOut) {
  if (width == 0) return;
  const int8_t* LUT = chaiAaLut().data();
  const __m128i lutLo128 = _mm_setr_epi8(0, 20, 4, 3, 6, 13, 7, 8, 9, 20, 11, 10, 12, 2, 20, 14);
  const __m128i lutHi128 = _mm_setr_epi8(5, 1, 15, 16, 20, 19, 17, 20, 18, 20, 20, 20, 20, 20, 20, 20);
  const __m512i vLutLo = _mm512_broadcast_i32x4(lutLo128);
  const __m512i vLutHi = _mm512_broadcast_i32x4(lutHi128);
  const __m512i vA = _mm512_set1_epi8('A');
  const __m512i va = _mm512_set1_epi8('a');
  const __m512i v26 = _mm512_set1_epi8(26);
  const __m512i v15 = _mm512_set1_epi8(15);
  const __m512i vDash = _mm512_set1_epi8('-');
  const __m512i vGap = _mm512_set1_epi8((char)MSA_GAP);
  const __m512i vZero = _mm512_setzero_si512();

  size_t out = 0;
  int lower = 0;
  const unsigned char* p = reinterpret_cast<const unsigned char*>(row.data());
  const unsigned char* const end = p + row.size();

  while ((size_t)(end - p) >= 64 && out + 64 <= width) {
    const __m512i v = _mm512_loadu_si512(reinterpret_cast<const void*>(p));
    const __m512i idx = _mm512_sub_epi8(v, vA);
    const __mmask64 isUpM = _mm512_cmplt_epu8_mask(idx, v26);
    const __mmask64 isDashM = _mm512_cmpeq_epi8_mask(v, vDash);
    const uint64_t aMask = (uint64_t)(isUpM | isDashM);

    __m512i res = _mm512_mask_shuffle_epi8(_mm512_shuffle_epi8(vLutLo, idx),
                                           _mm512_cmpgt_epi8_mask(idx, v15), vLutHi, idx);
    res = _mm512_mask_mov_epi8(res, isDashM, vGap);

    if (aMask == ~0ULL) {
      _mm512_storeu_si512(reinterpret_cast<void*>(tokOut + out), res);
      _mm512_storeu_si512(reinterpret_cast<void*>(delOut + out), vZero);
      if (lower > 0) {
        delOut[out] = (uint8_t)(lower > 255 ? 255 : lower);
        lower = 0;
      }
      p += 64;
      out += 64;
      continue;
    }

    const uint64_t lMask = (uint64_t)_mm512_cmplt_epu8_mask(_mm512_sub_epi8(v, va), v26);
    if (aMask == 0ULL) {
      lower += __builtin_popcountll(lMask);
      if (lower > 255) lower = 255;
      p += 64;
      continue;
    }

    const size_t outStart = out;
    _mm512_storeu_si512(reinterpret_cast<void*>(delOut + outStart), vZero);
    const __m256i lo256 = _mm512_castsi512_si256(res);
    const __m256i hi256 = _mm512_extracti64x4_epi64(res, 1);
    const __m128i qs[4] = {
        _mm256_castsi256_si128(lo256),
        _mm256_extracti128_si256(lo256, 1),
        _mm256_castsi256_si128(hi256),
        _mm256_extracti128_si256(hi256, 1),
    };
    uint8_t* dst = tokOut + outStart;
    for (int qi = 0; qi < 4; ++qi) {
      const uint16_t m16 = (uint16_t)((aMask >> (qi * 16)) & 0xFFFFu);
      const uint8_t mLo = (uint8_t)(m16 & 0xFFu);
      const uint8_t mHi = (uint8_t)(m16 >> 8);
      _mm_storel_epi64((__m128i*)dst, _mm_shuffle_epi8(qs[qi], _mm_loadl_epi64((const __m128i*)&CHAI_COMPACT8_LUT[mLo])));
      dst += CHAI_POPCNT8_LUT[mLo];
      _mm_storel_epi64((__m128i*)dst, _mm_shuffle_epi8(_mm_srli_si128(qs[qi], 8), _mm_loadl_epi64((const __m128i*)&CHAI_COMPACT8_LUT[mHi])));
      dst += CHAI_POPCNT8_LUT[mHi];
    }
    const size_t outN = (size_t)(dst - (tokOut + outStart));

    if (lMask != 0ULL || lower > 0) {
      const int firstA = __builtin_ctzll(aMask);
      const int leadCnt = (firstA == 0) ? 0 : __builtin_popcountll(lMask << (64 - firstA));
      const int totalLead = lower + leadCnt;
      if (totalLead > 0) delOut[outStart] = (uint8_t)(totalLead > 255 ? 255 : totalLead);
      if (lMask != 0ULL) {
        const int lastA = 63 - __builtin_clzll(aMask);
        uint64_t inner = (lastA <= firstA) ? 0ULL : (((lMask << (64 - lastA)) >> (64 - lastA)) & (~0ULL << firstA));
        while (inner != 0ULL) {
          const int b = __builtin_ctzll(inner);
          const int gap = __builtin_ctzll(aMask >> b);
          const int nextA = b + gap;
          const size_t outIdx = outStart + (size_t)__builtin_popcountll(aMask << (64 - nextA));
          delOut[outIdx] = (uint8_t)__builtin_popcountll((lMask >> b) << (64 - gap));
          inner &= (~0ULL << nextA);
        }
        lower = (lastA == 63) ? 0 : __builtin_popcountll(lMask >> (lastA + 1));
      } else {
        lower = 0;
      }
    }
    out = outStart + outN;
    p += 64;
  }
  while (p < end && out < width) {
    const unsigned char ch = *p++;
    const int8_t code = LUT[ch];
    if (code >= 0) {
      tokOut[out] = (uint8_t)code;
      delOut[out] = (uint8_t)(lower > 255 ? 255 : lower);
      ++out;
      lower = 0;
    } else {
      lower += (unsigned)(ch - (unsigned char)'a') < 26u ? 1 : 0;
    }
  }
  if (out < width) {
    std::memset(tokOut + out, MSA_GAP, width - out);
    std::memset(delOut + out, 0, width - out);
  }
}

__attribute__((target("popcnt")))
inline void chaiEmitDel64Popcnt(uint64_t aMask, uint64_t lMask, int& lower, uint8_t* dDst, size_t maxOut = 64) noexcept {
  const int firstA = __builtin_ctzll(aMask);
  const int leadCnt = (firstA == 0) ? 0 : __builtin_popcountll(lMask << (64 - firstA));
  const int totalLead = lower + leadCnt;
  if (totalLead > 0) dDst[0] = (uint8_t)(totalLead > 255 ? 255 : totalLead);
  if (lMask != 0ULL) {
    const int lastA = 63 - __builtin_clzll(aMask);
    uint64_t inner = (lastA <= firstA) ? 0ULL : (((lMask << (64 - lastA)) >> (64 - lastA)) & (~0ULL << firstA));
    while (inner != 0ULL) {
      const int b = __builtin_ctzll(inner);
      const int gap = __builtin_ctzll(aMask >> b);
      const int nextA = b + gap;
      const size_t idx = (size_t)__builtin_popcountll(aMask << (64 - nextA));
      if (idx >= maxOut) break;
      dDst[idx] = (uint8_t)__builtin_popcountll((lMask >> b) << (64 - gap));
      inner &= (~0ULL << nextA);
    }
    lower = (lastA == 63) ? 0 : __builtin_popcountll(lMask >> (lastA + 1));
  } else {
    lower = 0;
  }
}

// AVX-512VBMI + AVX-512VBMI2 64-byte tokeniser using VPERMB 64-entry LUT + register VPCOMPRESSB.
__attribute__((target("avx512f,avx512bw,avx512vbmi,avx512vbmi2,popcnt")))
inline void chaiTokeniseExactBytesAvx512(std::string_view row, size_t width, uint8_t* tokOut, uint8_t* delOut) {
  if (width == 0) return;
  const __m512i vLut64 = _mm512_load_si512(reinterpret_cast<const void*>(CHAI_VPERMB_LUT64.data()));
  const __m512i vA = _mm512_set1_epi8('A');
  const __m512i va = _mm512_set1_epi8('a');
  const __m512i v26 = _mm512_set1_epi8(26);
  const __m512i vDash = _mm512_set1_epi8('-');
  const __m512i vZero = _mm512_setzero_si512();

  size_t out = 0;
  int lower = 0;
  const unsigned char* p = reinterpret_cast<const unsigned char*>(row.data());
  const unsigned char* const end = p + row.size();

  while ((size_t)(end - p) >= 64 && out + 64 <= width) {
    const __m512i v = _mm512_loadu_si512(reinterpret_cast<const void*>(p));
    const __mmask64 isUpM = _mm512_cmplt_epu8_mask(_mm512_sub_epi8(v, vA), v26);
    const __mmask64 isDashM = _mm512_cmpeq_epi8_mask(v, vDash);
    const uint64_t aMask = (uint64_t)(isUpM | isDashM);
    const __m512i res = _mm512_permutexvar_epi8(v, vLut64);

    if (aMask == ~0ULL) {
      _mm512_storeu_si512(reinterpret_cast<void*>(tokOut + out), res);
      _mm512_storeu_si512(reinterpret_cast<void*>(delOut + out), vZero);
      if (lower > 0) {
        delOut[out] = (uint8_t)(lower > 255 ? 255 : lower);
        lower = 0;
      }
      p += 64;
      out += 64;
      continue;
    }

    const uint64_t lMask = (uint64_t)_mm512_cmplt_epu8_mask(_mm512_sub_epi8(v, va), v26);
    if (aMask == 0ULL) {
      lower += __builtin_popcountll(lMask);
      if (lower > 255) lower = 255;
      p += 64;
      continue;
    }

    const size_t outStart = out;
    const size_t outN = (size_t)__builtin_popcountll(aMask);
    _mm512_storeu_si512(reinterpret_cast<void*>(tokOut + outStart),
                        _mm512_maskz_compress_epi8((__mmask64)aMask, res));
    _mm512_storeu_si512(reinterpret_cast<void*>(delOut + outStart), vZero);
    if (lMask != 0ULL || lower > 0) chaiEmitDel64Popcnt(aMask, lMask, lower, delOut + outStart);
    out = outStart + outN;
    p += 64;
  }

  // Masked 64-byte VBMI2 tail loop: direct _mm512_mask_storeu_epi8 avoids stack STLF stalls & OOB reads/writes.
  while (p < end && out < width) {
    const size_t chunk = std::min<size_t>((size_t)(end - p), 64);
    const __mmask64 loadM = (chunk == 64) ? ~__mmask64(0) : ((__mmask64(1) << chunk) - 1u);
    const __m512i v = _mm512_maskz_loadu_epi8(loadM, p);
    const __mmask64 isUpM = _mm512_cmplt_epu8_mask(_mm512_sub_epi8(v, vA), v26);
    const __mmask64 isDashM = _mm512_cmpeq_epi8_mask(v, vDash);
    const uint64_t aMask = (uint64_t)(isUpM | isDashM);
    const uint64_t lMask = (uint64_t)_mm512_cmplt_epu8_mask(_mm512_sub_epi8(v, va), v26);

    if (aMask == 0ULL) {
      lower += __builtin_popcountll(lMask);
      if (lower > 255) lower = 255;
      p += chunk;
      continue;
    }

    const size_t outN = (size_t)__builtin_popcountll(aMask);
    const size_t take = std::min(outN, width - out);
    const __mmask64 takeM = (take == 64) ? ~__mmask64(0) : ((__mmask64(1) << take) - 1u);
    const __m512i comp = _mm512_maskz_compress_epi8((__mmask64)aMask, _mm512_permutexvar_epi8(v, vLut64));
    _mm512_mask_storeu_epi8(tokOut + out, takeM, comp);
    _mm512_mask_storeu_epi8(delOut + out, takeM, vZero);
    if (lMask != 0ULL || lower > 0) chaiEmitDel64Popcnt(aMask, lMask, lower, delOut + out, take);
    out += take;
    p += chunk;
  }

  if (out < width) {
    std::memset(tokOut + out, MSA_GAP, width - out);
    std::memset(delOut + out, 0, width - out);
  }
}

__attribute__((target("avx512f,avx512bw")))
inline void chaiAccumDelTileAvx512(const uint8_t* delBase, const int* keptPtr, size_t nKeptSz,
                                   size_t w, int k0, int len, int64_t* tileDel) noexcept {
  if (len <= 0) return;
  std::memset(tileDel, 0, (size_t)len * sizeof(int64_t));
  if (nKeptSz == 0) return;
  const __m512i vZero = _mm512_setzero_si512();
  int kk = 0;
  for (; kk + 64 <= len; kk += 64) {
    size_t ri = 0;
    while (ri < nKeptSz) {
      // Flush into int64_t every <= 16,000,000 rows so uint32_t sums (<= 4.08e9) can never overflow.
      const size_t outerEnd = std::min(nKeptSz, ri + (size_t)16000000);
      __m512i sum0 = vZero, sum1 = vZero, sum2 = vZero, sum3 = vZero;
      while (ri < outerEnd) {
        // Accumulate <= 255 rows in uint16_t (max 255*255 = 65025 < 65535), then widen to uint32_t.
        const size_t batchEnd = std::min(outerEnd, ri + (size_t)255);
        __m512i acc0 = vZero, acc1 = vZero;
        for (; ri < batchEnd; ++ri) {
          const uint8_t* dRow = delBase + (size_t)keptPtr[ri] * w + (size_t)(k0 + kk);
          acc0 = _mm512_add_epi16(acc0, _mm512_cvtepu8_epi16(
              _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dRow))));
          acc1 = _mm512_add_epi16(acc1, _mm512_cvtepu8_epi16(
              _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dRow + 32))));
        }
        sum0 = _mm512_add_epi32(sum0, _mm512_cvtepu16_epi32(_mm512_castsi512_si256(acc0)));
        sum1 = _mm512_add_epi32(sum1, _mm512_cvtepu16_epi32(_mm512_extracti64x4_epi64(acc0, 1)));
        sum2 = _mm512_add_epi32(sum2, _mm512_cvtepu16_epi32(_mm512_castsi512_si256(acc1)));
        sum3 = _mm512_add_epi32(sum3, _mm512_cvtepu16_epi32(_mm512_extracti64x4_epi64(acc1, 1)));
      }
      alignas(64) uint32_t buf[64];
      _mm512_store_si512(reinterpret_cast<void*>(buf + 0), sum0);
      _mm512_store_si512(reinterpret_cast<void*>(buf + 16), sum1);
      _mm512_store_si512(reinterpret_cast<void*>(buf + 32), sum2);
      _mm512_store_si512(reinterpret_cast<void*>(buf + 48), sum3);
      for (int j = 0; j < 64; ++j) tileDel[kk + j] += (int64_t)buf[j];
    }
  }
  const int rem = len - kk;
  if (rem >= 32) {
    const int remHi = rem - 32;
    const __mmask64 hiMask = (remHi > 0) ? ((__mmask64(1) << remHi) - 1u) : __mmask64(0);
    size_t ri = 0;
    while (ri < nKeptSz) {
      const size_t outerEnd = std::min(nKeptSz, ri + (size_t)16000000);
      __m512i sum0 = vZero, sum1 = vZero, sum2 = vZero, sum3 = vZero;
      if (remHi == 0) {
        while (ri < outerEnd) {
          const size_t batchEnd = std::min(outerEnd, ri + (size_t)255);
          __m512i acc0 = vZero;
          for (; ri < batchEnd; ++ri) {
            const uint8_t* dRow = delBase + (size_t)keptPtr[ri] * w + (size_t)(k0 + kk);
            acc0 = _mm512_add_epi16(acc0, _mm512_cvtepu8_epi16(
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dRow))));
          }
          sum0 = _mm512_add_epi32(sum0, _mm512_cvtepu16_epi32(_mm512_castsi512_si256(acc0)));
          sum1 = _mm512_add_epi32(sum1, _mm512_cvtepu16_epi32(_mm512_extracti64x4_epi64(acc0, 1)));
        }
      } else {
        while (ri < outerEnd) {
          const size_t batchEnd = std::min(outerEnd, ri + (size_t)255);
          __m512i acc0 = vZero, acc1 = vZero;
          for (; ri < batchEnd; ++ri) {
            const uint8_t* dRow = delBase + (size_t)keptPtr[ri] * w + (size_t)(k0 + kk);
            acc0 = _mm512_add_epi16(acc0, _mm512_cvtepu8_epi16(
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dRow))));
            const __m512i vHi = _mm512_maskz_loadu_epi8(hiMask, dRow + 32);
            acc1 = _mm512_add_epi16(acc1, _mm512_cvtepu8_epi16(_mm512_castsi512_si256(vHi)));
          }
          sum0 = _mm512_add_epi32(sum0, _mm512_cvtepu16_epi32(_mm512_castsi512_si256(acc0)));
          sum1 = _mm512_add_epi32(sum1, _mm512_cvtepu16_epi32(_mm512_extracti64x4_epi64(acc0, 1)));
          sum2 = _mm512_add_epi32(sum2, _mm512_cvtepu16_epi32(_mm512_castsi512_si256(acc1)));
          sum3 = _mm512_add_epi32(sum3, _mm512_cvtepu16_epi32(_mm512_extracti64x4_epi64(acc1, 1)));
        }
      }
      alignas(64) uint32_t buf[64];
      _mm512_store_si512(reinterpret_cast<void*>(buf + 0), sum0);
      _mm512_store_si512(reinterpret_cast<void*>(buf + 16), sum1);
      _mm512_store_si512(reinterpret_cast<void*>(buf + 32), sum2);
      _mm512_store_si512(reinterpret_cast<void*>(buf + 48), sum3);
      for (int j = 0; j < rem; ++j) tileDel[kk + j] += (int64_t)buf[j];
    }
  } else if (rem > 0) {
    const __mmask64 loMask = (__mmask64(1) << rem) - 1u;
    size_t ri = 0;
    while (ri < nKeptSz) {
      const size_t outerEnd = std::min(nKeptSz, ri + (size_t)16000000);
      __m512i sum0 = vZero, sum1 = vZero;
      while (ri < outerEnd) {
        const size_t batchEnd = std::min(outerEnd, ri + (size_t)255);
        __m512i acc0 = vZero;
        for (; ri < batchEnd; ++ri) {
          const uint8_t* dRow = delBase + (size_t)keptPtr[ri] * w + (size_t)(k0 + kk);
          const __m512i vLo = _mm512_maskz_loadu_epi8(loMask, dRow);
          acc0 = _mm512_add_epi16(acc0, _mm512_cvtepu8_epi16(_mm512_castsi512_si256(vLo)));
        }
        sum0 = _mm512_add_epi32(sum0, _mm512_cvtepu16_epi32(_mm512_castsi512_si256(acc0)));
        sum1 = _mm512_add_epi32(sum1, _mm512_cvtepu16_epi32(_mm512_extracti64x4_epi64(acc0, 1)));
      }
      alignas(64) uint32_t buf[32];
      _mm512_store_si512(reinterpret_cast<void*>(buf + 0), sum0);
      _mm512_store_si512(reinterpret_cast<void*>(buf + 16), sum1);
      for (int j = 0; j < rem; ++j) tileDel[kk + j] += (int64_t)buf[j];
    }
  }
}

__attribute__((target("avx512f,avx512bw")))
inline void chaiAdd4CountsMod256Avx512(uint8_t* dst0, const uint8_t* s1,
                                       const uint8_t* s2, const uint8_t* s3, size_t bytes) noexcept {
  size_t off = 0;
  for (; off + 64 <= bytes; off += 64) {
    const __m512i a = _mm512_add_epi8(_mm512_loadu_si512(reinterpret_cast<const void*>(dst0 + off)),
                                      _mm512_loadu_si512(reinterpret_cast<const void*>(s1 + off)));
    const __m512i b = _mm512_add_epi8(_mm512_loadu_si512(reinterpret_cast<const void*>(s2 + off)),
                                      _mm512_loadu_si512(reinterpret_cast<const void*>(s3 + off)));
    _mm512_storeu_si512(reinterpret_cast<void*>(dst0 + off), _mm512_add_epi8(a, b));
  }
  for (; off + 32 <= bytes; off += 32) {
    const __m256i a = _mm256_add_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst0 + off)),
                                      _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s1 + off)));
    const __m256i b = _mm256_add_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(s2 + off)),
                                      _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s3 + off)));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst0 + off), _mm256_add_epi8(a, b));
  }
  for (; off < bytes; ++off) dst0[off] = (uint8_t)(dst0[off] + s1[off] + s2[off] + s3[off]);
}
#endif

inline void chaiAdd4CountsMod256Scalar(uint8_t* dst0, const uint8_t* s1,
                                       const uint8_t* s2, const uint8_t* s3, size_t bytes) noexcept {
#if LF_CHAI_ARM64_NEON
  size_t off = 0;
  for (; off + 16 <= bytes; off += 16) {
    const uint8x16_t a = vaddq_u8(vld1q_u8(dst0 + off), vld1q_u8(s1 + off));
    const uint8x16_t b = vaddq_u8(vld1q_u8(s2 + off), vld1q_u8(s3 + off));
    vst1q_u8(dst0 + off, vaddq_u8(a, b));
  }
  for (; off < bytes; ++off) dst0[off] = (uint8_t)(dst0[off] + s1[off] + s2[off] + s3[off]);
#else
  for (size_t off = 0; off < bytes; ++off) dst0[off] = (uint8_t)(dst0[off] + s1[off] + s2[off] + s3[off]);
#endif
}

// 4-way unrolled kept-row uint8_t wrapping histogram (eliminates cross-row STLF stalls on conserved columns).
// Sums tc0 + tc1 + tc2 + tc3 modulo 256 back into tc0[0..len-1][0..31].
template <int TILE>
inline void chaiAccumTokTileMod256(const uint8_t* tokBase, const int* keptPtr, size_t nKeptSz,
                                   size_t w, int k0, int len,
                                   uint8_t (&tc0)[TILE][32], uint8_t (&tc1)[TILE][32],
                                   uint8_t (&tc2)[TILE][32], uint8_t (&tc3)[TILE][32],
                                   bool useAvx512Bw, bool useAvx2) noexcept {
  if (len <= 0) return;
  const size_t bytes = (size_t)len * 32;
  std::memset(tc0, 0, bytes);
  if (nKeptSz >= 4) {
    std::memset(tc1, 0, bytes);
    std::memset(tc2, 0, bytes);
    std::memset(tc3, 0, bytes);
  }
  const size_t nKept4 = nKeptSz & ~(size_t)3;
  size_t ri = 0;
  for (; ri < nKept4; ri += 4) {
    const uint8_t* r0 = tokBase + (size_t)keptPtr[ri + 0] * w + (size_t)k0;
    const uint8_t* r1 = tokBase + (size_t)keptPtr[ri + 1] * w + (size_t)k0;
    const uint8_t* r2 = tokBase + (size_t)keptPtr[ri + 2] * w + (size_t)k0;
    const uint8_t* r3 = tokBase + (size_t)keptPtr[ri + 3] * w + (size_t)k0;
    int kk = 0;
#if !defined(__BYTE_ORDER__) || __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
    for (; kk + 4 <= len; kk += 4) {
      uint32_t w0, w1, w2, w3;
      std::memcpy(&w0, r0 + kk, 4);
      std::memcpy(&w1, r1 + kk, 4);
      std::memcpy(&w2, r2 + kk, 4);
      std::memcpy(&w3, r3 + kk, 4);
      ++tc0[kk + 0][(uint8_t)w0];         ++tc1[kk + 0][(uint8_t)w1];         ++tc2[kk + 0][(uint8_t)w2];         ++tc3[kk + 0][(uint8_t)w3];
      ++tc0[kk + 1][(uint8_t)(w0 >> 8)];  ++tc1[kk + 1][(uint8_t)(w1 >> 8)];  ++tc2[kk + 1][(uint8_t)(w2 >> 8)];  ++tc3[kk + 1][(uint8_t)(w3 >> 8)];
      ++tc0[kk + 2][(uint8_t)(w0 >> 16)]; ++tc1[kk + 2][(uint8_t)(w1 >> 16)]; ++tc2[kk + 2][(uint8_t)(w2 >> 16)]; ++tc3[kk + 2][(uint8_t)(w3 >> 16)];
      ++tc0[kk + 3][w0 >> 24];            ++tc1[kk + 3][w1 >> 24];            ++tc2[kk + 3][w2 >> 24];            ++tc3[kk + 3][w3 >> 24];
    }
#endif
    for (; kk < len; ++kk) {
      const uint8_t b0 = r0[kk], b1 = r1[kk], b2 = r2[kk], b3 = r3[kk];
      ++tc0[kk][b0]; ++tc1[kk][b1]; ++tc2[kk][b2]; ++tc3[kk][b3];
    }
  }
  for (; ri < nKeptSz; ++ri) {
    const uint8_t* r0 = tokBase + (size_t)keptPtr[ri] * w + (size_t)k0;
    int kk = 0;
    for (; kk + 4 <= len; kk += 4) {
      ++tc0[kk + 0][r0[kk + 0]]; ++tc0[kk + 1][r0[kk + 1]];
      ++tc0[kk + 2][r0[kk + 2]]; ++tc0[kk + 3][r0[kk + 3]];
    }
    for (; kk < len; ++kk) ++tc0[kk][r0[kk]];
  }
  if (nKeptSz >= 4) {
    uint8_t* const p0 = &tc0[0][0];
    const uint8_t* const p1 = &tc1[0][0];
    const uint8_t* const p2 = &tc2[0][0];
    const uint8_t* const p3 = &tc3[0][0];
#if LF_CHAI_MSA_AVX512
    if (useAvx512Bw) {
      chaiAdd4CountsMod256Avx512(p0, p1, p2, p3, bytes);
      return;
    }
#else
    (void)useAvx512Bw;
#endif
#if LF_CHAI_X86_AVX2
    if (useAvx2) {
      chaiAdd4CountsMod256Avx2(p0, p1, p2, p3, bytes);
      return;
    }
#else
    (void)useAvx2;
#endif
    chaiAdd4CountsMod256Scalar(p0, p1, p2, p3, bytes);
  }
}

#if LF_CHAI_ARM64_NEON
inline uint16_t chaiNeonMovemask16(uint8x16_t mask) noexcept {
  static constexpr uint8_t kBitWeight[16] = {1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128};
  const uint8x16_t bits = vandq_u8(mask, vld1q_u8(kBitWeight));
  const uint8x16_t p1 = vpaddq_u8(bits, bits);
  const uint8x16_t p2 = vpaddq_u8(p1, p1);
  const uint8x16_t p3 = vpaddq_u8(p2, p2);
  return vgetq_lane_u16(vreinterpretq_u16_u8(p3), 0);
}

inline void chaiTokeniseExactBytesNeon(std::string_view row, size_t width, uint8_t* tokOut, uint8_t* delOut) {
  const int8_t* LUT = chaiAaLut().data();
  // Mapping for 'A'..'Z' (offset 0..25): ARNDCQEGHILKMFPSTWYV -> 0..19, B/J/O/U/X/Z -> 20.
  static constexpr uint8_t kLut0[16] = {0, 20, 4, 3, 6, 13, 7, 8, 9, 20, 11, 10, 12, 2, 20, 14};
  static constexpr uint8_t kLut1[16] = {5, 1, 15, 16, 20, 19, 17, 20, 18, 20, 20, 20, 20, 20, 20, 20};
  const uint8x16x2_t vLut = {{vld1q_u8(kLut0), vld1q_u8(kLut1)}};
  const uint8x16_t vA = vdupq_n_u8('A');
  const uint8x16_t vLowerA = vdupq_n_u8('a');
  const uint8x16_t v26 = vdupq_n_u8(26);
  const uint8x16_t vDash = vdupq_n_u8('-');
  const uint8x16_t vGap = vdupq_n_u8((uint8_t)MSA_GAP);
  const uint8x16_t vZero = vdupq_n_u8(0);

  size_t out = 0;
  int lower = 0;
  const unsigned char* p = reinterpret_cast<const unsigned char*>(row.data());
  const unsigned char* const end = p + row.size();

  // Opportunistic 32-byte fast path when both 16-byte chunks are pure aligned characters ([A-Z] or '-').
  while ((size_t)(end - p) >= 32 && out + 32 <= width) {
    const uint8x16_t v0 = vld1q_u8(p);
    const uint8x16_t v1 = vld1q_u8(p + 16);
    const uint8x16_t idx0 = vsubq_u8(v0, vA);
    const uint8x16_t idx1 = vsubq_u8(v1, vA);
    const uint8x16_t isDash0 = vceqq_u8(v0, vDash);
    const uint8x16_t isDash1 = vceqq_u8(v1, vDash);
    const uint8x16_t isAl0 = vorrq_u8(vcltq_u8(idx0, v26), isDash0);
    const uint8x16_t isAl1 = vorrq_u8(vcltq_u8(idx1, v26), isDash1);
    if (vminvq_u8(vandq_u8(isAl0, isAl1)) == 0xFFu) {
      const uint8x16_t r0 = vbslq_u8(isDash0, vGap, vqtbl2q_u8(vLut, idx0));
      const uint8x16_t r1 = vbslq_u8(isDash1, vGap, vqtbl2q_u8(vLut, idx1));
      vst1q_u8(tokOut + out, r0);
      vst1q_u8(tokOut + out + 16, r1);
      vst1q_u8(delOut + out, vZero);
      vst1q_u8(delOut + out + 16, vZero);
      if (lower > 0) {
        delOut[out] = (uint8_t)(lower > 255 ? 255 : lower);
        lower = 0;
      }
      p += 32;
      out += 32;
      continue;
    }
    break;
  }

  // Insertion-tolerant 16-byte lane-compaction loop (writes stay strictly within [out, out + 16) <= width).
  while ((size_t)(end - p) >= 16 && out + 16 <= width) {
    const uint8x16_t v = vld1q_u8(p);
    const uint8x16_t idx = vsubq_u8(v, vA);
    const uint8x16_t isDash = vceqq_u8(v, vDash);
    const uint8x16_t isAl = vorrq_u8(vcltq_u8(idx, v26), isDash);
    const uint8x16_t res = vbslq_u8(isDash, vGap, vqtbl2q_u8(vLut, idx));

    if (vminvq_u8(isAl) == 0xFFu) {
      vst1q_u8(tokOut + out, res);
      vst1q_u8(delOut + out, vZero);
      if (lower > 0) {
        delOut[out] = (uint8_t)(lower > 255 ? 255 : lower);
        lower = 0;
      }
      p += 16;
      out += 16;
      continue;
    }

    const uint16_t aMask = chaiNeonMovemask16(isAl);
    const uint16_t lMask = chaiNeonMovemask16(vcltq_u8(vsubq_u8(v, vLowerA), v26));
    if (aMask == 0u) {
      lower += chaiPopcnt32((uint32_t)lMask);
      if (lower > 255) lower = 255;
      p += 16;
      continue;
    }

    const size_t outStart = out;
    vst1q_u8(delOut + outStart, vZero);
    const uint8_t m0 = (uint8_t)(aMask & 0xFFu);
    const uint8_t m1 = (uint8_t)(aMask >> 8);
    uint8_t* dst = tokOut + outStart;
    vst1_u8(dst, vtbl1_u8(vget_low_u8(res), vcreate_u8(CHAI_COMPACT8_LUT[m0])));
    dst += CHAI_POPCNT8_LUT[m0];
    vst1_u8(dst, vtbl1_u8(vget_high_u8(res), vcreate_u8(CHAI_COMPACT8_LUT[m1])));
    dst += CHAI_POPCNT8_LUT[m1];
    const size_t outN = (size_t)(dst - (tokOut + outStart));

    const uint32_t aMask32 = (uint32_t)aMask;
    const uint32_t lMask32 = (uint32_t)lMask;
    const int firstA = chaiCtz32(aMask32);
    const int lastA = 31 - chaiClz32(aMask32);
    const uint32_t leadMask = (1u << firstA) - 1u;
    const int totalLead = lower + chaiPopcnt32(lMask32 & leadMask);
    if (totalLead > 0) delOut[outStart] = (uint8_t)(totalLead > 255 ? 255 : totalLead);
    uint32_t inner = (~aMask32) & (((1u << lastA) - 1u) & ~leadMask);
    while (inner != 0u) {
      const int b = chaiCtz32(inner);
      const int nextA = chaiCtz32(aMask32 >> b) + b;
      const uint32_t runMask = (1u << nextA) - (1u << b);
      const int cnt = chaiPopcnt32(lMask32 & runMask);
      if (cnt > 0) {
        const size_t outIdx = outStart + (size_t)chaiPopcnt32(aMask32 & ((1u << nextA) - 1u));
        delOut[outIdx] = (uint8_t)cnt;
      }
      inner &= ~((1u << nextA) - 1u);
    }
    const uint32_t trailMask = (lastA == 15) ? 0u : (0xFFFFu & (~0u << (lastA + 1)));
    lower = chaiPopcnt32(lMask32 & trailMask);
    out = outStart + outN;
    p += 16;
  }

  while (p < end) {
    const unsigned char ch = *p++;
    const int8_t code = LUT[ch];
    if (code >= 0) {
      if (out >= width) return;
      tokOut[out] = (uint8_t)code;
      delOut[out] = (uint8_t)(lower > 255 ? 255 : lower);
      ++out;
      lower = 0;
    } else {
      lower += (unsigned)(ch - (unsigned char)'a') < 26u ? 1 : 0;
    }
  }
  if (out < width) {
    std::memset(tokOut + out, MSA_GAP, width - out);
    std::memset(delOut + out, 0, width - out);
  }
}

inline void chaiAccumDelTileNeon(const uint8_t* delBase, const int* keptPtr, size_t nKeptSz,
                                 size_t w, int k0, int len, int64_t* tileDel) noexcept {
  int kk = 0;
  for (; kk + 32 <= len; kk += 32) {
    for (int j = 0; j < 32; ++j) tileDel[kk + j] = 0;
    size_t ri = 0;
    while (ri < nKeptSz) {
      // Flush into int64_t every <= 16,000,000 rows so uint32_t sums (<= 4.08e9) can never overflow.
      const size_t outerEnd = std::min(nKeptSz, ri + (size_t)16000000);
      uint32x4_t s0 = vdupq_n_u32(0), s1 = vdupq_n_u32(0), s2 = vdupq_n_u32(0), s3 = vdupq_n_u32(0);
      uint32x4_t s4 = vdupq_n_u32(0), s5 = vdupq_n_u32(0), s6 = vdupq_n_u32(0), s7 = vdupq_n_u32(0);
      while (ri < outerEnd) {
        // Accumulate <= 255 rows in uint16_t (max 255*255 = 65025 <= 65535), then widen to uint32_t.
        const size_t batchEnd = std::min(outerEnd, ri + (size_t)255);
        uint16x8_t a0 = vdupq_n_u16(0), a1 = vdupq_n_u16(0), a2 = vdupq_n_u16(0), a3 = vdupq_n_u16(0);
        for (; ri < batchEnd; ++ri) {
          const uint8_t* dRow = delBase + (size_t)keptPtr[ri] * w + (size_t)(k0 + kk);
          const uint8x16_t v0 = vld1q_u8(dRow);
          const uint8x16_t v1 = vld1q_u8(dRow + 16);
          a0 = vaddw_u8(a0, vget_low_u8(v0));
          a1 = vaddw_high_u8(a1, v0);
          a2 = vaddw_u8(a2, vget_low_u8(v1));
          a3 = vaddw_high_u8(a3, v1);
        }
        s0 = vaddw_u16(s0, vget_low_u16(a0));
        s1 = vaddw_high_u16(s1, a0);
        s2 = vaddw_u16(s2, vget_low_u16(a1));
        s3 = vaddw_high_u16(s3, a1);
        s4 = vaddw_u16(s4, vget_low_u16(a2));
        s5 = vaddw_high_u16(s5, a2);
        s6 = vaddw_u16(s6, vget_low_u16(a3));
        s7 = vaddw_high_u16(s7, a3);
      }
      alignas(16) uint32_t buf[32];
      vst1q_u32(buf + 0, s0);  vst1q_u32(buf + 4, s1);
      vst1q_u32(buf + 8, s2);  vst1q_u32(buf + 12, s3);
      vst1q_u32(buf + 16, s4); vst1q_u32(buf + 20, s5);
      vst1q_u32(buf + 24, s6); vst1q_u32(buf + 28, s7);
      for (int j = 0; j < 32; ++j) tileDel[kk + j] += (int64_t)buf[j];
    }
  }
  for (; kk + 16 <= len; kk += 16) {
    for (int j = 0; j < 16; ++j) tileDel[kk + j] = 0;
    size_t ri = 0;
    while (ri < nKeptSz) {
      const size_t outerEnd = std::min(nKeptSz, ri + (size_t)16000000);
      uint32x4_t s0 = vdupq_n_u32(0), s1 = vdupq_n_u32(0), s2 = vdupq_n_u32(0), s3 = vdupq_n_u32(0);
      while (ri < outerEnd) {
        const size_t batchEnd = std::min(outerEnd, ri + (size_t)255);
        uint16x8_t a0 = vdupq_n_u16(0), a1 = vdupq_n_u16(0);
        for (; ri < batchEnd; ++ri) {
          const uint8_t* dRow = delBase + (size_t)keptPtr[ri] * w + (size_t)(k0 + kk);
          const uint8x16_t v0 = vld1q_u8(dRow);
          a0 = vaddw_u8(a0, vget_low_u8(v0));
          a1 = vaddw_high_u8(a1, v0);
        }
        s0 = vaddw_u16(s0, vget_low_u16(a0));
        s1 = vaddw_high_u16(s1, a0);
        s2 = vaddw_u16(s2, vget_low_u16(a1));
        s3 = vaddw_high_u16(s3, a1);
      }
      alignas(16) uint32_t buf[16];
      vst1q_u32(buf + 0, s0); vst1q_u32(buf + 4, s1);
      vst1q_u32(buf + 8, s2); vst1q_u32(buf + 12, s3);
      for (int j = 0; j < 16; ++j) tileDel[kk + j] += (int64_t)buf[j];
    }
  }
  for (; kk < len; ++kk) {
    uint64_t s = 0;
    for (size_t ri = 0; ri < nKeptSz; ++ri) s += delBase[(size_t)keptPtr[ri] * w + (size_t)(k0 + kk)];
    tileDel[kk] = (int64_t)s;
  }
}
#endif

inline void chaiTokeniseExactBytesScalar(std::string_view row, size_t width, uint8_t* tokOut, uint8_t* delOut) {
  if (width == 0) return;
  const int8_t* LUT = chaiAaLut2().data();
  size_t out = 0;
  unsigned lower = 0;
  const unsigned char* p = reinterpret_cast<const unsigned char*>(row.data());
  const unsigned char* const end = p + row.size();
  // Pure C++17 8-wide fast path when input length matches width (clean FASTA/A3M rows).
  if (row.size() == width) {
    while ((size_t)(end - p) >= 8) {
      const int8_t c0 = LUT[p[0]], c1 = LUT[p[1]], c2 = LUT[p[2]], c3 = LUT[p[3]];
      const int8_t c4 = LUT[p[4]], c5 = LUT[p[5]], c6 = LUT[p[6]], c7 = LUT[p[7]];
      if ((c0 | c1 | c2 | c3 | c4 | c5 | c6 | c7) < 0) break;
      tokOut[out + 0] = (uint8_t)c0; tokOut[out + 1] = (uint8_t)c1;
      tokOut[out + 2] = (uint8_t)c2; tokOut[out + 3] = (uint8_t)c3;
      tokOut[out + 4] = (uint8_t)c4; tokOut[out + 5] = (uint8_t)c5;
      tokOut[out + 6] = (uint8_t)c6; tokOut[out + 7] = (uint8_t)c7;
      const uint64_t zero = 0;
      std::memcpy(delOut + out, &zero, 8);
      p += 8;
      out += 8;
    }
  }
  // 4-wide branchless speculative loop (zero mispredicts on insertions; safe since out + 4 <= width).
  while ((size_t)(end - p) >= 4 && out + 4 <= width) {
    if (lower >= 252u) {
      for (int k = 0; k < 4; ++k) {
        const int8_t c = LUT[p[k]];
        const unsigned a = (unsigned)(c >= 0);
        tokOut[out] = (uint8_t)c;
        delOut[out] = (uint8_t)lower;
        out += a;
        lower = a ? 0u : (lower + (unsigned)(c == -2 && lower < 255u));
      }
      p += 4;
      continue;
    }
    const int8_t c0 = LUT[p[0]], c1 = LUT[p[1]], c2 = LUT[p[2]], c3 = LUT[p[3]];
    const unsigned a0 = (unsigned)(c0 >= 0), a1 = (unsigned)(c1 >= 0);
    const unsigned a2 = (unsigned)(c2 >= 0), a3 = (unsigned)(c3 >= 0);
    const unsigned l0 = (unsigned)(c0 == -2), l1 = (unsigned)(c1 == -2);
    const unsigned l2 = (unsigned)(c2 == -2), l3 = (unsigned)(c3 == -2);
    const unsigned d0 = lower;
    const unsigned d1 = a0 ? 0u : (d0 + l0);
    const unsigned d2 = a1 ? 0u : (d1 + l1);
    const unsigned d3 = a2 ? 0u : (d2 + l2);
    size_t o = out;
    tokOut[o] = (uint8_t)c0; delOut[o] = (uint8_t)d0; o += a0;
    tokOut[o] = (uint8_t)c1; delOut[o] = (uint8_t)d1; o += a1;
    tokOut[o] = (uint8_t)c2; delOut[o] = (uint8_t)d2; o += a2;
    tokOut[o] = (uint8_t)c3; delOut[o] = (uint8_t)d3; o += a3;
    out = o;
    lower = a3 ? 0u : (d3 + l3);
    p += 4;
  }
  while (p < end && out < width) {
    const int8_t c = LUT[*p++];
    const unsigned a = (unsigned)(c >= 0);
    tokOut[out] = (uint8_t)c;
    delOut[out] = (uint8_t)lower;
    out += a;
    lower = a ? 0u : (lower + (unsigned)(c == -2 && lower < 255u));
  }
  if (out < width) {
    std::memset(tokOut + out, MSA_GAP, width - out);
    std::memset(delOut + out, 0, width - out);
  }
}

// Tokenise directly into caller-provided uint8_t buffers of length `width` (padded with MSA_GAP / 0).
inline void chaiTokeniseExactBytes(std::string_view row, size_t width, uint8_t* tokOut, uint8_t* delOut) {
  if (width == 0) return;
#if LF_CHAI_MSA_AVX512
  if (chaiHasAvx512Vbmi2()) {
    chaiTokeniseExactBytesAvx512(row, width, tokOut, delOut);
    return;
  }
  if (width >= 64 && row.size() >= 64 && chaiHasAvx512BwMsa()) {
    chaiTokeniseExactBytesAvx512Bw(row, width, tokOut, delOut);
    return;
  }
#endif
#if LF_CHAI_X86_AVX2
  if (width >= 32 && row.size() >= 32 && chaiHasAvx2()) {
    chaiTokeniseExactBytesAvx2(row, width, tokOut, delOut);
    return;
  }
#elif LF_CHAI_ARM64_NEON
  if (width >= 16 && row.size() >= 16) {
    chaiTokeniseExactBytesNeon(row, width, tokOut, delOut);
    return;
  }
#endif
  chaiTokeniseExactBytesScalar(row, width, tokOut, delOut);
}

inline void chaiTokeniseBytes(std::string_view row, long width, std::vector<uint8_t>& tokOut, std::vector<uint8_t>& delOut) {
  if (width >= 0) {
    const size_t w = (size_t)width;
    tokOut.resize(w);
    delOut.resize(w);
    if (w > 0) chaiTokeniseExactBytes(row, w, tokOut.data(), delOut.data());
    return;
  }
  const int8_t* LUT = chaiAaLut2().data();
  const size_t n = row.size();
  tokOut.resize(n);
  delOut.resize(n);
  uint8_t* const tPtr = tokOut.data();
  uint8_t* const dPtr = delOut.data();
  const unsigned char* p = reinterpret_cast<const unsigned char*>(row.data());
  const unsigned char* const end = p + n;
  size_t out = 0;
  unsigned lower = 0;
  while ((size_t)(end - p) >= 8) {
    const int8_t c0 = LUT[p[0]], c1 = LUT[p[1]], c2 = LUT[p[2]], c3 = LUT[p[3]];
    const int8_t c4 = LUT[p[4]], c5 = LUT[p[5]], c6 = LUT[p[6]], c7 = LUT[p[7]];
    if ((c0 | c1 | c2 | c3 | c4 | c5 | c6 | c7) < 0) break;
    tPtr[out + 0] = (uint8_t)c0; tPtr[out + 1] = (uint8_t)c1;
    tPtr[out + 2] = (uint8_t)c2; tPtr[out + 3] = (uint8_t)c3;
    tPtr[out + 4] = (uint8_t)c4; tPtr[out + 5] = (uint8_t)c5;
    tPtr[out + 6] = (uint8_t)c6; tPtr[out + 7] = (uint8_t)c7;
    const uint64_t zero = 0;
    std::memcpy(dPtr + out, &zero, 8);
    p += 8;
    out += 8;
  }
  while ((size_t)(end - p) >= 4) {
    if (lower >= 252u) {
      for (int k = 0; k < 4; ++k) {
        const int8_t c = LUT[p[k]];
        const unsigned a = (unsigned)(c >= 0);
        tPtr[out] = (uint8_t)c;
        dPtr[out] = (uint8_t)lower;
        out += a;
        lower = a ? 0u : (lower + (unsigned)(c == -2 && lower < 255u));
      }
      p += 4;
      continue;
    }
    const int8_t c0 = LUT[p[0]], c1 = LUT[p[1]], c2 = LUT[p[2]], c3 = LUT[p[3]];
    const unsigned a0 = (unsigned)(c0 >= 0), a1 = (unsigned)(c1 >= 0);
    const unsigned a2 = (unsigned)(c2 >= 0), a3 = (unsigned)(c3 >= 0);
    const unsigned l0 = (unsigned)(c0 == -2), l1 = (unsigned)(c1 == -2);
    const unsigned l2 = (unsigned)(c2 == -2), l3 = (unsigned)(c3 == -2);
    const unsigned d0 = lower;
    const unsigned d1 = a0 ? 0u : (d0 + l0);
    const unsigned d2 = a1 ? 0u : (d1 + l1);
    const unsigned d3 = a2 ? 0u : (d2 + l2);
    size_t o = out;
    tPtr[o] = (uint8_t)c0; dPtr[o] = (uint8_t)d0; o += a0;
    tPtr[o] = (uint8_t)c1; dPtr[o] = (uint8_t)d1; o += a1;
    tPtr[o] = (uint8_t)c2; dPtr[o] = (uint8_t)d2; o += a2;
    tPtr[o] = (uint8_t)c3; dPtr[o] = (uint8_t)d3; o += a3;
    out = o;
    lower = a3 ? 0u : (d3 + l3);
    p += 4;
  }
  while (p < end) {
    const int8_t c = LUT[*p++];
    const unsigned a = (unsigned)(c >= 0);
    tPtr[out] = (uint8_t)c;
    dPtr[out] = (uint8_t)lower;
    out += a;
    lower = a ? 0u : (lower + (unsigned)(c == -2 && lower < 255u));
  }
  tokOut.resize(out);
  delOut.resize(out);
}

}  // namespace chai_detail

// chai's a3m tokeniser over one row (width < 0: every column)
inline ChaiRow chaiTokenise(std::string_view row, long width = -1) {
  const int8_t* LUT = chai_detail::chaiAaLut2().data();
  ChaiRow out;
  const size_t cap = width >= 0 ? (size_t)width : row.size();
  out.tokens.resize(cap);
  out.deletions.resize(cap);
  int* const tPtr = out.tokens.data();
  int* const dPtr = out.deletions.data();
  const unsigned char* p = reinterpret_cast<const unsigned char*>(row.data());
  const unsigned char* const end = p + row.size();
  size_t n = 0;
  unsigned lower = 0;
  if (width < 0 || row.size() == cap) {
    while ((size_t)(end - p) >= 8) {
      const int8_t c0 = LUT[p[0]], c1 = LUT[p[1]], c2 = LUT[p[2]], c3 = LUT[p[3]];
      const int8_t c4 = LUT[p[4]], c5 = LUT[p[5]], c6 = LUT[p[6]], c7 = LUT[p[7]];
      if ((c0 | c1 | c2 | c3 | c4 | c5 | c6 | c7) < 0) break;
      tPtr[n + 0] = (int)c0; tPtr[n + 1] = (int)c1;
      tPtr[n + 2] = (int)c2; tPtr[n + 3] = (int)c3;
      tPtr[n + 4] = (int)c4; tPtr[n + 5] = (int)c5;
      tPtr[n + 6] = (int)c6; tPtr[n + 7] = (int)c7;
      dPtr[n + 0] = 0; dPtr[n + 1] = 0; dPtr[n + 2] = 0; dPtr[n + 3] = 0;
      dPtr[n + 4] = 0; dPtr[n + 5] = 0; dPtr[n + 6] = 0; dPtr[n + 7] = 0;
      p += 8;
      n += 8;
    }
  }
  while ((size_t)(end - p) >= 4 && n + 4 <= cap) {
    if (lower >= 252u) {
      for (int k = 0; k < 4; ++k) {
        const int8_t c = LUT[p[k]];
        const unsigned a = (unsigned)(c >= 0);
        tPtr[n] = (int)c;
        dPtr[n] = (int)lower;
        n += a;
        lower = a ? 0u : (lower + (unsigned)(c == -2 && lower < 255u));
      }
      p += 4;
      continue;
    }
    const int8_t c0 = LUT[p[0]], c1 = LUT[p[1]], c2 = LUT[p[2]], c3 = LUT[p[3]];
    const unsigned a0 = (unsigned)(c0 >= 0), a1 = (unsigned)(c1 >= 0);
    const unsigned a2 = (unsigned)(c2 >= 0), a3 = (unsigned)(c3 >= 0);
    const unsigned l0 = (unsigned)(c0 == -2), l1 = (unsigned)(c1 == -2);
    const unsigned l2 = (unsigned)(c2 == -2), l3 = (unsigned)(c3 == -2);
    const unsigned d0 = lower;
    const unsigned d1 = a0 ? 0u : (d0 + l0);
    const unsigned d2 = a1 ? 0u : (d1 + l1);
    const unsigned d3 = a2 ? 0u : (d2 + l2);
    size_t o = n;
    tPtr[o] = (int)c0; dPtr[o] = (int)d0; o += a0;
    tPtr[o] = (int)c1; dPtr[o] = (int)d1; o += a1;
    tPtr[o] = (int)c2; dPtr[o] = (int)d2; o += a2;
    tPtr[o] = (int)c3; dPtr[o] = (int)d3; o += a3;
    n = o;
    lower = a3 ? 0u : (d3 + l3);
    p += 4;
  }
  while (p < end && n < cap) {
    const int8_t c = LUT[*p++];
    const unsigned a = (unsigned)(c >= 0);
    tPtr[n] = (int)c;
    dPtr[n] = (int)lower;
    n += a;
    lower = a ? 0u : (lower + (unsigned)(c == -2 && lower < 255u));
  }
  if (width >= 0) {
    if (n < cap) {
      std::fill(tPtr + n, tPtr + cap, MSA_GAP);
      std::fill(dPtr + n, dPtr + cap, 0);
    }
  } else {
    out.tokens.resize(n);
    out.deletions.resize(n);
  }
  return out;
}

inline std::vector<std::string> chaiRecords(const std::string& text) {
  std::vector<std::string> out;
  const char* const data = text.data();
  const size_t total = text.size();
  out.reserve(total / 256 + 16);
  std::string current;
  size_t prevLen = 0;
  size_t at = 0;
  while (at <= total) {
    const void* nl = at < total ? std::memchr(data + at, '\n', total - at) : nullptr;
    const size_t end = nl ? (size_t)((const char*)nl - data) : total;
    size_t a = at, z = end;
    while (a < z && detail::isWsChar((unsigned char)data[a])) ++a;
    while (z > a && detail::isWsChar((unsigned char)data[z - 1])) --z;
    if (a < z && data[a] == '>') {
      if (!current.empty()) {
        prevLen = current.size();
        out.push_back(std::move(current));
        current.clear();
      }
    } else if (a < z) {
      if (current.empty() && prevLen > (z - a)) current.reserve(prevLen);
      current.append(data + a, z - a);
    }
    at = end + 1;
  }
  if (!current.empty()) out.push_back(std::move(current));
  return out;
}

// an A3M's records with their headers (chai-msa.js headedRecords)
struct HeadedRecord { std::string header, row; };
inline std::vector<HeadedRecord> chaiHeadedRecords(const std::string& text) {
  std::vector<HeadedRecord> out;
  const char* const data = text.data();
  const size_t total = text.size();
  out.reserve(total / 256 + 16);
  HeadedRecord current;
  size_t prevRowLen = 0;
  size_t at = 0;
  while (at <= total) {
    const void* nl = at < total ? std::memchr(data + at, '\n', total - at) : nullptr;
    const size_t end = nl ? (size_t)((const char*)nl - data) : total;
    size_t a = at, z = end;
    while (a < z && detail::isWsChar((unsigned char)data[a])) ++a;
    while (z > a && detail::isWsChar((unsigned char)data[z - 1])) --z;
    if (a < z && data[a] == '>') {
      if (!current.row.empty()) {
        prevRowLen = current.row.size();
        out.push_back(std::move(current));
      }
      current.header.assign(data + a + 1, z - a - 1);
      current.row.clear();
    } else if (a < z) {
      if (current.row.empty() && prevRowLen > (z - a)) current.row.reserve(prevRowLen);
      current.row.append(data + a, z - a);
    }
    at = end + 1;
  }
  if (!current.row.empty()) out.push_back(std::move(current));
  return out;
}
// chain `chain`'s (1-based) own header out of a merged one (chai-msa.js chainHeader)
// (ColabFold joins a paired row's headers with tabs, DUMMY for a chain with no hit; its hits share one database)
// header.split(/ (?=\d+:)/): a piece starts at the beginning or after a space followed by digits and a colon
inline std::string chaiChainHeader(const std::string& header, int chain) {
  const std::string want = std::to_string(chain) + ":";
  return std::string(chai_detail::chaiChainHeaderView(header, want));
}

struct ChaiChain { std::string sequence, kind; };

// false, the batch untouched, where no chain has a row but its own query. `tables` holds each chain's chai-lab
// table (chai_pool.h: chaiA3mTable/chaiServerTable or zero-copy ChaiFlatTable over its own alignment), empty for a
// chain with none; the batch's MSA is replaced by chai-lab's joined rows, every cell with its database (msaSource)
// and IsPairedMSA (msaPaired), and the profile and deletion mean are over each chain's own rows after the quota,
// deduplicated.
namespace chai_detail {

template <bool Flat, typename TableVec>
inline bool applyChaiMsaImpl(Batch& b, const std::vector<ChaiChain>& chains,
                             const TableVec& tables, bool coversNucleic,
                             const ChaiPrepackAlloc& prepack) {
  const int tokens = b.tokens;
  if (tokens < 0) throw std::invalid_argument("chai: negative token count");
  const size_t uTokens = (size_t)tokens;
  if (b.asymId.size() < uTokens) throw std::invalid_argument("chai: asymId shorter than tokens");
  if (b.residueIndex.size() < uTokens) throw std::invalid_argument("chai: residueIndex shorter than tokens");
  if (b.seqMask.size() < uTokens) throw std::invalid_argument("chai: seqMask shorter than tokens");
  if (b.deletionMean.size() < uTokens) throw std::invalid_argument("chai: deletionMean shorter than tokens");
  if (uTokens > SIZE_MAX / (size_t)RESTYPES || b.profile.size() < uTokens * (size_t)RESTYPES)
    throw std::invalid_argument("chai: profile shorter than tokens * RESTYPES");
  const size_t nChains = chains.size();
  std::vector<ChaiCompactContext> contexts(nChains);
  std::vector<std::vector<int>> tokenOf(nChains);
  std::vector<uint8_t> alignedFlag(nChains, 0);
  std::vector<size_t> alignedChains;
  size_t totalTableRows = 0, heavyAligned = 0;
  for (int t = 0; t < tokens; ++t) {
    const int a = b.asymId[t];
    if (a >= 1 && (size_t)(a - 1) < nChains) tokenOf[(size_t)(a - 1)].push_back(t);
  }
  for (size_t c = 0; c < nChains; ++c) {
    contexts[c].width = (int)tokenOf[c].size();
    size_t nRows = 0;
    if constexpr (Flat) nRows = c < tables.size() ? tables[c].rows.size() : 0;
    else nRows = c < tables.size() ? tables[c].size() : 0;
    const bool aligned = chains[c].kind == "protein" && nRows > 0 && (coversNucleic || chains[c].kind == "protein");
    if (aligned) {
      alignedFlag[c] = 1;
      alignedChains.push_back(c);
      totalTableRows += nRows;
      if (nRows * (size_t)contexts[c].width >= (size_t)65536) ++heavyAligned;
    }
  }

  std::vector<std::vector<long>> orders(nChains);
  std::vector<std::vector<int>> keptPerChain(nChains);
  std::vector<std::vector<uint64_t>> chainHashes(nChains);
  std::atomic<uint8_t> anyFound{0};

  auto dedupChain = [&](size_t c, bool intraPar) {
    const ChaiCompactContext& m = contexts[c];
    if (!m.width) return;
    const uint8_t* tokBase = m.tokens.get();
    auto& hashes = chainHashes[c];
    hashes.resize((size_t)m.depth);
    if (intraPar && (size_t)m.depth * (size_t)m.width >= (size_t)262144 && m.depth >= 256) {
      detail::parallelFor((size_t)m.depth, 128, [&](size_t lo, size_t hi, size_t) {
        for (size_t r = lo; r < hi; ++r) hashes[r] = hashBytes(tokBase + r * (size_t)m.width, (size_t)m.width);
      });
    } else {
      for (size_t r = 0; r < (size_t)m.depth; ++r) hashes[r] = hashBytes(tokBase + r * (size_t)m.width, (size_t)m.width);
    }
    FlatByteRowSet seen;
    seen.init(tokBase, (size_t)m.width, (size_t)m.depth);
    auto& kept = keptPerChain[c];
    kept.reserve((size_t)m.depth);
    for (int r = 0; r < m.depth; ++r) {
      if (r + 16 < m.depth) seen.prefetchSlot(hashes[(size_t)(r + 16)]);
      if (seen.insertWithHash(r, hashes[(size_t)r])) kept.push_back(r);
    }
  };

  auto buildChainContext = [&](size_t c, bool intraPar, bool doOrderAndKeys) {
    ChaiCompactContext& m = contexts[c];
    if (alignedFlag[c]) {
      const size_t seqLen = chains[c].sequence.size();
      if constexpr (Flat) {
        if (doOrderAndKeys) orders[c] = chaiParseFlatIndices(tables[c].rows);
      } else {
        if (doOrderAndKeys) orders[c] = chaiParseIndices(tables[c]);
      }
      const auto& order = orders[c];
      m.depth = (int)order.size();
      const size_t cells = (size_t)m.depth * (size_t)m.width;
      if (cells > 0) {
        m.tokens.reset(new uint8_t[cells]);
        m.deletions.reset(new uint8_t[cells]);
      }
      if constexpr (Flat) {
        m.rowKey.resize((size_t)m.depth);
        const auto& rows = tables[c].rows;
        for (int r = 0; r < m.depth; ++r) m.rowKey[(size_t)r] = rows[(size_t)order[(size_t)r]].keyInt;
      }
      m.rowSource.resize((size_t)m.depth);

      std::vector<uint8_t> queryTok, queryDel;
      chaiTokeniseBytes(chains[c].sequence, -1, queryTok, queryDel);
      const bool querySameLen = queryTok.size() == seqLen;
      bool identityCols = (m.width == (int)seqLen);
      for (int k = 0; identityCols && k < m.width; ++k) {
        if ((int64_t)b.residueIndex[tokenOf[c][k]] - 1 != (int64_t)k) identityCols = false;
      }

      const bool usePar = intraPar && cells >= (size_t)262144 && m.depth >= 256;
      uint8_t* tokBase = m.tokens.get();
      uint8_t* delBase = m.deletions.get();
      auto rowSeq = [&](size_t idx) -> std::string_view {
        if constexpr (Flat) return tables[c].rows[idx].seq;
        else return tables[c][idx].seq;
      };
      auto rowSrc = [&](size_t idx) -> uint8_t {
        if constexpr (Flat) {
          const uint8_t slot = tables[c].rows[idx].sourceSlot;
          if (slot >= 6) throw std::out_of_range("chai: sourceSlot out of range");
          return kKnownSourceInt[slot];
        } else {
          return (uint8_t)chaiSourceInt(tables[c][idx].source);
        }
      };
      if (identityCols) {
        const size_t w = (size_t)m.width;
        auto tokRange = [&](size_t lo, size_t hi, size_t) {
          bool localAny = anyFound.load(std::memory_order_relaxed) != 0;
          for (size_t ru = lo; ru < hi; ++ru) {
            const size_t idx = (size_t)order[ru];
            uint8_t* tDst = tokBase ? (tokBase + ru * w) : nullptr;
            uint8_t* dDst = delBase ? (delBase + ru * w) : nullptr;
            chaiTokeniseExactBytes(rowSeq(idx), w, tDst, dDst);
            if (!localAny && (!querySameLen || (w > 0 && std::memcmp(tDst, queryTok.data(), w) != 0))) {
              localAny = true;
              anyFound.store(1, std::memory_order_relaxed);
            }
            m.rowSource[ru] = rowSrc(idx);
          }
        };
        if (usePar) detail::parallelFor((size_t)m.depth, 128, tokRange);
        else tokRange(0, (size_t)m.depth, 0);
      } else {
        auto tokRange = [&](size_t lo, size_t hi, size_t) {
          std::vector<uint8_t> wTok((size_t)seqLen), wDel((size_t)seqLen);
          bool localAny = anyFound.load(std::memory_order_relaxed) != 0;
          for (size_t ru = lo; ru < hi; ++ru) {
            const size_t idx = (size_t)order[ru];
            chaiTokeniseExactBytes(rowSeq(idx), (size_t)seqLen, wTok.data(), wDel.data());
            if (!localAny && (!querySameLen ||
                              (seqLen > 0 && std::memcmp(wTok.data(), queryTok.data(), seqLen) != 0))) {
              localAny = true;
              anyFound.store(1, std::memory_order_relaxed);
            }
            m.rowSource[ru] = rowSrc(idx);
            const int64_t rowLen = (int64_t)seqLen;
            const size_t base = ru * (size_t)m.width;
            for (int k = 0; k < m.width; ++k) {
              const int64_t col = std::min((int64_t)b.residueIndex[tokenOf[c][k]] - 1, rowLen - 1);
              tokBase[base + (size_t)k] = col >= 0 ? wTok[(size_t)col] : (uint8_t)MSA_GAP;
              delBase[base + (size_t)k] = col >= 0 ? wDel[(size_t)col] : (uint8_t)0;
            }
          }
        };
        if (usePar) detail::parallelFor((size_t)m.depth, 128, tokRange);
        else tokRange(0, (size_t)m.depth, 0);
      }
    } else {
      // chai's single-sequence context: the sequence string (one letter a residue, modified or not) through the PROTEIN
      // a3m tokeniser - a DNA A/C/G/T reads ALA/CYS/GLY/THR - as the query row, the query's database
      std::vector<uint8_t> scratchTok, scratchDel;
      chaiTokeniseBytes(chains[c].sequence, -1, scratchTok, scratchDel);
      m.depth = 1;
      if (m.width > 0) {
        m.tokens.reset(new uint8_t[(size_t)m.width]);
        m.deletions.reset(new uint8_t[(size_t)m.width]);
      }
      m.rowKey.assign(1, -1);
      m.rowSource.assign(1, (uint8_t)chaiSourceInt("query"));
      const int64_t rowLen = (int64_t)scratchTok.size();
      uint8_t* tokBase = m.tokens.get();
      uint8_t* delBase = m.deletions.get();
      for (int k = 0; k < m.width; ++k) {
        const int64_t col = std::min((int64_t)b.residueIndex[tokenOf[c][k]] - 1, rowLen - 1);
        tokBase[(size_t)k] = col >= 0 ? scratchTok[(size_t)col] : (uint8_t)MSA_GAP;
        delBase[(size_t)k] = col >= 0 ? scratchDel[(size_t)col] : (uint8_t)0;
      }
    }
    dedupChain(c, intraPar);
  };

  if constexpr (!Flat) {
    if (alignedChains.size() >= 2 && totalTableRows >= 4096) {
      detail::parallelFor(alignedChains.size(), 1, [&](size_t lo, size_t hi, size_t) {
        for (size_t idx = lo; idx < hi; ++idx) orders[alignedChains[idx]] = chaiParseIndices(tables[alignedChains[idx]]);
      });
    } else {
      for (size_t c : alignedChains) orders[c] = chaiParseIndices(tables[c]);
    }
    FlatStrViewIntMap keyIds;
    for (size_t c : alignedChains) {
      const auto& tbl = tables[c];
      const auto& order = orders[c];
      contexts[c].rowKey.resize(order.size());
      for (size_t r = 0; r < order.size(); ++r) {
        const std::string& key = tbl[(size_t)order[r]].key;
        contexts[c].rowKey[r] = key.empty() ? -1 : keyIds.getOrInsert(key, (int)keyIds.count);
      }
    }
  }

  if (heavyAligned >= 2) {
    // Fuse per-chain quota/sort + tokenise + hash/dedup into one parallel pass per chain (zero nested threads, L2-hot).
    detail::parallelFor(nChains, 1, [&](size_t lo, size_t hi, size_t) {
      for (size_t c = lo; c < hi; ++c) buildChainContext(c, false, Flat);
    });
  } else {
    for (size_t c = 0; c < nChains; ++c) buildChainContext(c, true, Flat);
  }
  if (!anyFound.load(std::memory_order_relaxed)) return false;

  // a ligand chain's own context, as chai-lab's get_msa_contexts_for_seq builds one for any chain that is not a
  // protein with an MSA (MSAContext.create_single_seq): one query row, UNK, live - joined and deduplicated with the
  // rest, so the query row is live on its tokens and a hit equal to the query on the protein columns is kept
  // (30zq's alignment carries its own query as a hit: 9,991 rows with the ligands, 9,990 without)
  std::vector<std::pair<int, int>> ligSpans;
  {
    std::map<int, std::vector<int>> ligandTokens;
    bool ligNeedsFix = false;
    int lastAsym = -1;
    std::vector<int>* lastVec = nullptr;
    const size_t ligSz = b.isLigand.size();
    for (int t = 0; t < tokens; ++t) {
      if ((size_t)t < ligSz && b.isLigand[t] && b.seqMask[t]) {
        const int asym = b.asymId[t];
        if (!lastVec || asym != lastAsym) {
          lastVec = &ligandTokens[asym];
          lastAsym = asym;
        }
        lastVec->push_back(t);
        if (asym >= 1 && asym <= (int)nChains) ligNeedsFix = true;
      }
    }
    if (ligNeedsFix) {
      for (const auto& [asym, ts] : ligandTokens) {
        (void)asym;
        for (int t : ts) {
          if (!ligSpans.empty() && ligSpans.back().second == t) ++ligSpans.back().second;
          else ligSpans.push_back({t, t + 1});
        }
      }
      // Keep ligSpans sorted by token index when multiple ligand chains interleave.
      if (ligSpans.size() > 1) {
        std::sort(ligSpans.begin(), ligSpans.end());
        size_t w = 0;
        for (size_t i = 0; i < ligSpans.size(); ++i) {
          if (w > 0 && ligSpans[w - 1].second == ligSpans[i].first)
            ligSpans[w - 1].second = ligSpans[i].second;
          else ligSpans[w++] = ligSpans[i];
        }
        ligSpans.resize(w);
      }
    }
    for (auto& [asym, ts] : ligandTokens) {
      (void)asym;
      ChaiCompactContext m;
      m.depth = 1; m.width = (int)ts.size();
      std::vector<uint64_t> lh;
      if (!ts.empty()) {
        m.tokens.reset(new uint8_t[ts.size()]);
        m.deletions.reset(new uint8_t[ts.size()]);
        std::memset(m.tokens.get(), 20, ts.size());
        std::memset(m.deletions.get(), 0, ts.size());
        lh.push_back(hashBytes(m.tokens.get(), ts.size()));
      }
      m.rowKey.assign(1, -1);
      m.rowSource.assign(1, (uint8_t)chaiSourceInt("query"));
      contexts.push_back(std::move(m));
      tokenOf.push_back(std::move(ts));
      chainHashes.push_back(std::move(lh));
    }
  }
  chaiJoinIntoBatch(b, contexts, tokenOf, tokens, prepack, ligSpans, &chainHashes);
  b.pairedRows = 0;
  // the profile and deletion mean: each chain's own rows, deduplicated, counted in chai's uint8 (a count wraps at
  // 256 before it is normalised by their sum: MSAProfileGenerator's scatter_add), the mean over the same rows
  size_t totalProfWork = 0;
  for (size_t c = 0; c < nChains; ++c) totalProfWork += keptPerChain[c].size() * (size_t)contexts[c].width;

  constexpr int TILE = 64;
  static_assert(MSA_GAP < RESTYPES && RESTYPES == 31, "Chai protein tokens lie in [0, 21] < RESTYPES (31)");
#if LF_CHAI_MSA_AVX512
  const bool useAvx512Bw = chaiHasAvx512BwMsa();
#else
  const bool useAvx512Bw = false;
#endif
#if LF_CHAI_X86_AVX2
  const bool useAvx2 = chaiHasAvx2();
#else
  const bool useAvx2 = false;
#endif

  // Unified per-tile worker for both parallel (>=2 tiles) and serial (<2 tiles) paths:
  // - 4 independent L1-resident stride-32 uint8_t tables (8 KB total) eliminate cross-row STLF stalls;
  // - SIMD uint16->uint32->int64 deletion accumulation runs on all tile counts (including L <= 64).
  auto runProfTile = [&](size_t c, int k0, int len,
                         uint8_t (&tc0)[TILE][32], uint8_t (&tc1)[TILE][32],
                         uint8_t (&tc2)[TILE][32], uint8_t (&tc3)[TILE][32],
                         int64_t (&tileDel)[TILE]) {
    const ChaiCompactContext& m = contexts[c];
    const uint8_t* tokBase = m.tokens.get();
    const uint8_t* delBase = m.deletions.get();
    const int* tokMap = tokenOf[c].data();
    const int* keptPtr = keptPerChain[c].data();
    const size_t nKeptSz = keptPerChain[c].size();
    const double nKept = (double)nKeptSz;
    const size_t w = (size_t)m.width;

    // Every byte in contexts[0..nChains-1].tokens was emitted by chaiTokenise{Exact,}Bytes / MSA_GAP in [0, 21].
    chaiAccumTokTileMod256<TILE>(tokBase, keptPtr, nKeptSz, w, k0, len, tc0, tc1, tc2, tc3, useAvx512Bw, useAvx2);

#if LF_CHAI_MSA_AVX512
    if (useAvx512Bw) {
      chaiAccumDelTileAvx512(delBase, keptPtr, nKeptSz, w, k0, len, tileDel);
    } else
#endif
#if LF_CHAI_X86_AVX2
    if (useAvx2) {
      chaiAccumDelTileAvx2(delBase, keptPtr, nKeptSz, w, k0, len, tileDel);
    } else
#elif LF_CHAI_ARM64_NEON
    if (len >= 16) {
      chaiAccumDelTileNeon(delBase, keptPtr, nKeptSz, w, k0, len, tileDel);
    } else
#endif
    {
      chaiAccumDelTileScalar(delBase, keptPtr, nKeptSz, w, k0, len, tileDel);
    }

    for (int kk = 0; kk < len; ++kk) {
      const uint8_t* col = tc0[kk];
      long total = 0;
      for (int q = 0; q < RESTYPES; ++q) total += (long)col[q];
      const int t = tokMap[k0 + kk];
      const double denom = (double)std::max(total, 1L);
      float* pDst = b.profile.data() + (size_t)t * RESTYPES;
      for (int q = 0; q < RESTYPES; ++q) pDst[q] = (float)((double)col[q] / denom);
      b.deletionMean[t] = (float)((double)tileDel[kk] / nKept);
    }
  };

  struct ProfTileTask { size_t chain; int k0; int len; };
  std::vector<ProfTileTask> tileTasks;
  if (totalProfWork >= (size_t)262144) {
    for (size_t c = 0; c < nChains; ++c) {
      const int w = contexts[c].width;
      if (w <= 0) continue;
      for (int k0 = 0; k0 < w; k0 += TILE) tileTasks.push_back({c, k0, std::min(TILE, w - k0)});
    }
  }
  if (tileTasks.size() >= 2) {
    detail::parallelFor(tileTasks.size(), 1, [&](size_t tLo, size_t tHi, size_t) {
      alignas(64) uint8_t tc0[TILE][32], tc1[TILE][32], tc2[TILE][32], tc3[TILE][32];
      int64_t tileDel[TILE];
      for (size_t ti = tLo; ti < tHi; ++ti) {
        runProfTile(tileTasks[ti].chain, tileTasks[ti].k0, tileTasks[ti].len, tc0, tc1, tc2, tc3, tileDel);
      }
    });
  } else {
    alignas(64) uint8_t tc0[TILE][32], tc1[TILE][32], tc2[TILE][32], tc3[TILE][32];
    int64_t tileDel[TILE];
    for (size_t c = 0; c < nChains; ++c) {
      const int w = contexts[c].width;
      if (w <= 0) continue;
      for (int k0 = 0; k0 < w; k0 += TILE) {
        runProfTile(c, k0, std::min(TILE, w - k0), tc0, tc1, tc2, tc3, tileDel);
      }
    }
  }
  // a ligand token: UNK's profile (MSA row 0 = 20 / rows >= 1 = 31 is already set in chaiJoinIntoBatch)
  for (int t = 0; t < tokens; ++t) {
    if (t >= (int)b.isLigand.size() || !b.isLigand[t] || !b.seqMask[t]) continue;
    for (int k = 0; k < RESTYPES; ++k) b.profile[(size_t)t * RESTYPES + k] = k == 20 ? 1.f : 0.f;
  }
  return true;
}

}  // namespace chai_detail

inline bool applyChaiMsa(Batch& b, const std::vector<ChaiChain>& chains,
                         const std::vector<std::vector<ChaiTableRow>>& tables, bool coversNucleic,
                         const chai_detail::ChaiPrepackAlloc& prepack = {}) {
  return chai_detail::applyChaiMsaImpl<false>(b, chains, tables, coversNucleic, prepack);
}

inline bool applyChaiMsaFlat(Batch& b, const std::vector<ChaiChain>& chains,
                             const std::vector<ChaiFlatTable>& tables, bool coversNucleic,
                             const chai_detail::ChaiPrepackAlloc& prepack = {}) {
  return chai_detail::applyChaiMsaImpl<true>(b, chains, tables, coversNucleic, prepack);
}

}  // namespace lf
