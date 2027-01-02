// Standalone 0-ULP bit-exact parity test and 7-round interleaved ABBA benchmark
// for AVX-512BW alignment DP and AVX-512F O(T^2) template geometry / sparse emitters
// in featurise/templates.h (comparing AVX-512 vs AVX2 vs Scalar byte-for-byte).
//
// Compile & run:
//   c++ -std=c++17 -O3 -ffp-contract=off -Wall -Wextra -Werror -pthread -I. featurise/templates_avx512_perf_parity_test.cpp -o /tmp/templates_avx512_perf_parity_test && /tmp/templates_avx512_perf_parity_test

namespace {
int gSimdTestMaxLevel = 2;  // 0 = Scalar, 1 = AVX2, 2 = AVX-512
int gForceAllAvx512 = 1;    // 1 in parity tests (exercises all 5 AVX-512 geometry kernels at all T), 0 in default-dispatch benchmarks
}
#define LF_TEMPLATES_SIMD_TEST_MAX_LEVEL gSimdTestMaxLevel
#define LF_TEMPLATES_FORCE_AVX512 gForceAllAvx512

#include "featurise/templates.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {
using namespace lf;

size_t gChecks = 0;

void check(bool ok, const std::string& msg) {
  ++gChecks;
  if (!ok) throw std::runtime_error("FAIL: " + msg);
}

template <typename T>
void checkMemcmpExact(const std::vector<T>& got, const std::vector<T>& want, const std::string& label) {
  ++gChecks;
  if (got.size() != want.size()) {
    std::ostringstream os;
    os << label << ": size mismatch got=" << got.size() << " want=" << want.size();
    throw std::runtime_error(os.str());
  }
  if (!got.empty() && std::memcmp(got.data(), want.data(), got.size() * sizeof(T)) != 0) {
    for (size_t i = 0; i < got.size(); ++i) {
      if (std::memcmp(&got[i], &want[i], sizeof(T)) != 0) {
        uint64_t gb = 0, wb = 0;
        std::memcpy(&gb, &got[i], sizeof(T));
        std::memcpy(&wb, &want[i], sizeof(T));
        std::ostringstream os;
        os << label << ": 0-ULP mismatch at index " << i << " (of " << got.size()
           << "): got=" << got[i] << " (0x" << std::hex << gb
           << ") want=" << want[i] << " (0x" << wb << std::dec << ")";
        throw std::runtime_error(os.str());
      }
    }
  }
}

void checkGeometryExact(const Geometry& got, const Geometry& want, const std::string& label) {
  check(got.bins == want.bins, label + ".bins");
  checkMemcmpExact(got.bin, want.bin, label + ".bin");
  checkMemcmpExact(got.pseudoBetaMask2d, want.pseudoBetaMask2d, label + ".pseudoBetaMask2d");
  checkMemcmpExact(got.backboneMask2d, want.backboneMask2d, label + ".backboneMask2d");
  checkMemcmpExact(got.unitVector, want.unitVector, label + ".unitVector");
}

void checkPairsExact(const std::vector<std::pair<int, int>>& got,
                     const std::vector<std::pair<int, int>>& want,
                     const std::string& label) {
  ++gChecks;
  if (got != want) {
    std::ostringstream os;
    os << label << ": pair vector mismatch (got size=" << got.size() << ", want size=" << want.size() << ")";
    for (size_t i = 0; i < std::min(got.size(), want.size()); ++i) {
      if (got[i] != want[i]) {
        os << " first diff at [" << i << "]: got=(" << got[i].first << "," << got[i].second
           << ") want=(" << want[i].first << "," << want[i].second << ")";
        break;
      }
    }
    throw std::runtime_error(os.str());
  }
}

// 32-byte aligned sink to exercise StreamStores=true paths directly on T >= 512.
struct AlignedStreamSink {
  int* idxBuf = nullptr;
  float* valBuf = nullptr;
  size_t count = 0;
  size_t cap = 0;
  ~AlignedStreamSink() {
    std::free(idxBuf);
    std::free(valBuf);
  }
  void alloc(size_t n, bool) {
    count = n;
    if (n <= cap && idxBuf && valBuf) return;
    std::free(idxBuf);
    std::free(valBuf);
    cap = n;
    const size_t bytesI = ((n * sizeof(int) + 63u) & ~size_t(63u));
    const size_t bytesF = ((n * sizeof(float) + 63u) & ~size_t(63u));
    idxBuf = static_cast<int*>(std::aligned_alloc(64, bytesI ? bytesI : 64));
    valBuf = static_cast<float*>(std::aligned_alloc(64, bytesF ? bytesF : 64));
    if (!idxBuf || !valBuf) throw std::bad_alloc();
  }
  void reserveForAppend(size_t) {}
  void appendTile(const int*, const float*, size_t) {}
  bool directSerial() const noexcept { return true; }
  bool canStream32() const noexcept { return true; }
  int* idxPtr() noexcept { return idxBuf; }
  float* valPtr() noexcept { return valBuf; }
  void compact(size_t rows, int maxNz, int K) {
    if (K < maxNz) {
      for (size_t r = 1; r < rows; ++r) {
        std::memmove(idxBuf + r * (size_t)K, idxBuf + r * (size_t)maxNz, (size_t)K * sizeof(int));
        std::memmove(valBuf + r * (size_t)K, valBuf + r * (size_t)maxNz, (size_t)K * sizeof(float));
      }
      count = rows * (size_t)K;
    }
  }
  std::vector<int> toIdxVec() const { return std::vector<int>(idxBuf, idxBuf + count); }
  std::vector<float> toValVec() const { return std::vector<float>(valBuf, valBuf + count); }
};

std::string makeRandomSeq(std::mt19937& rng, int len, bool allowSpecial) {
  static const char kStd[] = "ACDEFGHIKLMNPQRSTVWY";
  static const char kExt[] = "ACDEFGHIKLMNPQRSTVWYXBZJUO*?";
  const char* alpha = allowSpecial ? kExt : kStd;
  const int nAlpha = allowSpecial ? 28 : 20;
  std::string s((size_t)len, 'A');
  for (int i = 0; i < len; ++i) s[(size_t)i] = alpha[rng() % (unsigned)nAlpha];
  return s;
}

std::string makeRandomBlastpSeq(std::mt19937& rng, int len) {
  static const char kBlastp[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZ*";
  std::string s((size_t)len, 'A');
  for (int i = 0; i < len; ++i) s[(size_t)i] = kBlastp[rng() % 27u];
  return s;
}

std::string mutateSeqWithIndels(std::mt19937& rng, const std::string& base, bool blastpAlpha) {
  static const char kStd[] = "ACDEFGHIKLMNPQRSTVWY";
  static const char kBlastp[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZ*";
  std::string out;
  out.reserve(base.size() + 32);
  for (size_t i = 0; i < base.size(); ++i) {
    const uint32_t r = rng() % 100u;
    if (r < 6) {
      // Deletion of 1..5 residues
      i += rng() % 5u;
      if (i >= base.size()) break;
    } else if (r < 12) {
      // Insertion of 1..6 residues
      const int ins = 1 + (int)(rng() % 6u);
      for (int k = 0; k < ins; ++k) {
        out.push_back(blastpAlpha ? kBlastp[rng() % 27u] : kStd[rng() % 20u]);
      }
      out.push_back(base[i]);
    } else if (r < 32) {
      out.push_back(blastpAlpha ? kBlastp[rng() % 27u] : kStd[rng() % 20u]);
    } else {
      out.push_back(base[i]);
    }
  }
  if (out.empty()) out.push_back('A');
  return out;
}

// Direct kernel tests for fillSubRowBlosumAvx512 & fillSubRowBlastpAvx512.
void testSubRowKernels() {
#if LF_TEMPLATES_X86_AVX512 && LF_TEMPLATES_X86_AVX2 && !defined(__CUDACC__)
  if (!detail::hasAvx512Bw() || !detail::hasAvx2()) return;
  std::mt19937 rng(0x5120001u);
  const std::vector<int> lengths = {
    1, 2, 7, 15, 16, 17, 31, 32, 33, 47, 48, 49, 63, 64, 65, 95, 96, 97, 127, 128, 129, 511, 1500, 1600
  };
  for (int m : lengths) {
    std::vector<int8_t> bCode((size_t)m);
    std::vector<uint8_t> sB8((size_t)m);
    for (int j = 0; j < m; ++j) {
      bCode[(size_t)j] = (int8_t)((int)(rng() % 21u) - 1);  // -1..19
      sB8[(size_t)j] = (uint8_t)(rng() % 27u);              // 0..26
    }
    for (int ai = 0; ai < 20; ++ai) {
      const int8_t* sRow = BLOSUM62_TABLE[ai];
      std::vector<int8_t> ref((size_t)m), avx2((size_t)m), avx512((size_t)m);
      for (int j = 0; j < m; ++j) ref[(size_t)j] = bCode[(size_t)j] >= 0 ? sRow[bCode[(size_t)j]] : (int8_t)-1;
      fillSubRowBlosumAvx2(sRow, bCode.data(), m, avx2.data());
      fillSubRowBlosumAvx512(sRow, bCode.data(), m, avx512.data());
      checkMemcmpExact(avx2, ref, "fillSubRowBlosumAvx2 m=" + std::to_string(m));
      checkMemcmpExact(avx512, ref, "fillSubRowBlosumAvx512 m=" + std::to_string(m));
    }
    static const int8_t kSampleBlastpRow[27] = {
      -3, -4, -2, -4, -3, 1, -2, -2, -3, -2, -3, -2, -1, -4, -1, -4, -2, -3, -3, -2, -2, -3, 11, -1, 2, -2, -4
    };
    std::vector<int8_t> refB((size_t)m), avx2B((size_t)m), avx512B((size_t)m);
    for (int j = 0; j < m; ++j) refB[(size_t)j] = kSampleBlastpRow[sB8[(size_t)j]];
    fillSubRowBlastpAvx2(kSampleBlastpRow, sB8.data(), m, avx2B.data());
    fillSubRowBlastpAvx512(kSampleBlastpRow, sB8.data(), m, avx512B.data());
    checkMemcmpExact(avx2B, refB, "fillSubRowBlastpAvx2 nB=" + std::to_string(m));
    checkMemcmpExact(avx512B, refB, "fillSubRowBlastpAvx512 nB=" + std::to_string(m));
  }
#endif
}

// Direct row-level kernel tests for alignPositionsRowAvx512I16, boltzGapFreeRowAvx512I16, boltzFullRowAvx512I16.
void testAlignmentRowKernelsDirect() {
#if LF_TEMPLATES_X86_AVX512 && LF_TEMPLATES_X86_AVX2 && !defined(__CUDACC__)
  if (!detail::hasAvx512Bw() || !detail::hasAvx2()) return;
  std::mt19937 rng(0x5120002u);
  const std::vector<int> widths = {
    1, 2, 7, 15, 16, 17, 31, 32, 33, 47, 48, 49, 63, 64, 65, 95, 96, 97, 127, 128, 129, 511, 1500, 1600
  };
  for (int m : widths) {
    for (int mode = 0; mode < 5; ++mode) {
      // mode 0: random realistic DP scores
      // mode 1: constant ties (forces diagonal vs up vs left tie-breaking & bestScore tie-breaking)
      // mode 2: huge cliff triggering 32+ column affine left-gap cascade across register boundaries
      // mode 3: all negative substitutions (zero clamping everywhere)
      // mode 4: near int16_t max saturation boundary (27400..27500)
      std::vector<int16_t> prevS((size_t)m + 1, 0), prevU((size_t)m + 1, 0);
      std::vector<int8_t> rowSub((size_t)m, 0);
      for (int j = 1; j <= m; ++j) {
        if (mode == 0) {
          prevS[(size_t)j] = (int16_t)(rng() % 300u);
          prevU[(size_t)j] = (int16_t)((int)(rng() % 312u) - 12);
          rowSub[(size_t)j - 1] = (int8_t)((int)(rng() % 16u) - 4);
        } else if (mode == 1) {
          prevS[(size_t)j] = 50;
          prevU[(size_t)j] = 39;  // uOpen = 38, uExt = 38 -> exact open/extend tie!
          rowSub[(size_t)j - 1] = -12;  // d = 38 -> exact d == u == l tie!
        } else if (mode == 2) {
          prevS[(size_t)j] = (j % 37 == 1) ? (int16_t)400 : (int16_t)0;
          prevU[(size_t)j] = -12;
          rowSub[(size_t)j - 1] = (j % 37 == 1) ? (int8_t)11 : (int8_t)-4;
        } else if (mode == 3) {
          prevS[(size_t)j] = 0;
          prevU[(size_t)j] = -12;
          rowSub[(size_t)j - 1] = -4;
        } else {
          prevS[(size_t)j] = (int16_t)(27450 + (int)(rng() % 50u));
          prevU[(size_t)j] = (int16_t)(27440 + (int)(rng() % 50u));
          rowSub[(size_t)j - 1] = (int8_t)((int)(rng() % 16u) - 4);
        }
      }

      std::vector<int16_t> curS_sc((size_t)m + 1, 0), curU_sc((size_t)m + 1, 0);
      std::vector<int16_t> curS_a2((size_t)m + 1, 0), curU_a2((size_t)m + 1, 0);
      std::vector<int16_t> curS_a5((size_t)m + 1, 0), curU_a5((size_t)m + 1, 0);
      std::vector<uint8_t> tb_sc((size_t)m, 0), tb_a2((size_t)m, 0), tb_a5((size_t)m, 0);
      int best_sc = (mode == 1) ? 37 : 10, bi_sc = 1, bj_sc = 1;
      int best_a2 = best_sc, bi_a2 = 1, bj_a2 = 1;
      int best_a5 = best_sc, bi_a5 = 1, bj_a5 = 1;

      // Scalar reference row
      {
        int leftScore = 0, leftGap = 0;
        for (int j = 1; j <= m; ++j) {
          const int uOpen = (int)prevS[(size_t)j] - 12;
          const int uExt = (int)prevU[(size_t)j] - 1;
          const int u = uOpen >= uExt ? uOpen : uExt;
          curU_sc[(size_t)j] = (int16_t)u;
          const int lOpen = leftScore - 12;
          const int lExt = leftGap - 1;
          const int l = lOpen >= lExt ? lOpen : lExt;
          const int d = (int)prevS[(size_t)j - 1] + (int)rowSub[(size_t)j - 1];
          int s = d > 0 ? d : 0;
          if (u > s) s = u;
          if (l > s) s = l;
          uint8_t dir = 0;
          if (s > 0) {
            if (s == d) dir = 1;
            else if (s == u) dir = 2;
            else dir = 3;
          }
          tb_sc[(size_t)j - 1] = (uint8_t)(dir | (u == uOpen ? 4u : 0u) | (l == lOpen ? 8u : 0u));
          curS_sc[(size_t)j] = (int16_t)s;
          if (s > best_sc) { best_sc = s; bi_sc = 7; bj_sc = j; }
          leftScore = s;
          leftGap = l;
        }
      }

      alignPositionsRowAvx2I16(7, m, prevS.data(), prevU.data(), rowSub.data(),
                               curS_a2.data(), curU_a2.data(), tb_a2.data(), best_a2, bi_a2, bj_a2);
      alignPositionsRowAvx512I16(7, m, prevS.data(), prevU.data(), rowSub.data(),
                                 curS_a5.data(), curU_a5.data(), tb_a5.data(), best_a5, bi_a5, bj_a5);

      const std::string tag = "alignRowI16 m=" + std::to_string(m) + " mode=" + std::to_string(mode);
      checkMemcmpExact(curS_a2, curS_sc, tag + " avx2.curS");
      checkMemcmpExact(curS_a5, curS_sc, tag + " avx512.curS");
      checkMemcmpExact(curU_a2, curU_sc, tag + " avx2.curU");
      checkMemcmpExact(curU_a5, curU_sc, tag + " avx512.curU");
      checkMemcmpExact(tb_a2, tb_sc, tag + " avx2.tb");
      checkMemcmpExact(tb_a5, tb_sc, tag + " avx512.tb");
      check(best_a5 == best_sc && bi_a5 == bi_sc && bj_a5 == bj_sc, tag + " avx512.best");
      check(best_a2 == best_sc && bi_a2 == bi_sc && bj_a2 == bj_sc, tag + " avx2.best");
    }

    // Direct test of boltzGapFreeRowAvx512I16 and boltzFullRowAvx512I16 (including <=989 and >989 / >1000 gap blocks)
    if (m >= 2) {
      for (int bmode = 0; bmode < 4; ++bmode) {
        // bmode 0: gap-free scores <= 989
        // bmode 1: mixed blocks straddling 989/1000 threshold (some 32-col blocks <=989, some >1000 with H/V gaps!)
        // bmode 2: score ties on H, V, D and multiple maximum END ties
        // bmode 3: near int16_t 31800 saturation boundary
        std::vector<int16_t> prevR((size_t)m + 1, 0);
        std::vector<int8_t> rSub((size_t)m, 0);
        for (int j = 0; j <= m; ++j) {
          if (bmode == 0) prevR[(size_t)j] = (int16_t)(rng() % 989u);
          else if (bmode == 1) prevR[(size_t)j] = ((j / 32) % 2 == 0) ? (int16_t)(rng() % 989u) : (int16_t)(985 + (rng() % 1200u));
          else if (bmode == 2) prevR[(size_t)j] = (j % 5 == 0) ? (int16_t)2000 : (int16_t)996;
          else prevR[(size_t)j] = (int16_t)(31800 + (rng() % 80u));
        }
        for (int j = 0; j < m; ++j) {
          rSub[(size_t)j] = (bmode == 2) ? (int8_t)4 : (int8_t)((int)(rng() % 16u) - 4);
        }

        if (bmode == 0) {
          std::vector<int16_t> cur_a2((size_t)m + 1, 0), cur_a5((size_t)m + 1, 0);
          std::vector<uint8_t> tr_a2((size_t)m + 1, 0), tr_a5((size_t)m + 1, 0);
          int max_a2 = 500, max_a5 = 500;
          std::vector<std::pair<int, int>> ends_a2, ends_a5;
          const int rm2 = boltzGapFreeRowAvx2I16(5, m, prevR.data(), rSub.data(), cur_a2.data(), tr_a2.data(), max_a2, ends_a2);
          const int rm5 = boltzGapFreeRowAvx512I16(5, m, prevR.data(), rSub.data(), cur_a5.data(), tr_a5.data(), max_a5, ends_a5);
          const std::string tag = "boltzGapFreeI16 nB=" + std::to_string(m);
          check(rm5 == rm2 && max_a5 == max_a2, tag + " rowMax/max");
          checkMemcmpExact(cur_a5, cur_a2, tag + " curRow");
          checkMemcmpExact(tr_a5, tr_a2, tag + " trRow");
          checkPairsExact(ends_a5, ends_a2, tag + " endCells");
        }

        {
          std::vector<int16_t> cur_a2((size_t)m + 1, 0), cur_a5((size_t)m + 1, 0);
          std::vector<uint8_t> tr_a2((size_t)m + 1, 0), tr_a5((size_t)m + 1, 0);
          int max_a2 = 500, max_a5 = 500;
          std::vector<std::pair<int, int>> ends_a2, ends_a5;
          const int rm2 = boltzFullRowAvx2I16(5, m, prevR.data(), rSub.data(), cur_a2.data(), tr_a2.data(), max_a2, ends_a2);
          const int rm5 = boltzFullRowAvx512I16(5, m, prevR.data(), rSub.data(), cur_a5.data(), tr_a5.data(), max_a5, ends_a5);
          const std::string tag = "boltzFullI16 nB=" + std::to_string(m) + " bmode=" + std::to_string(bmode);
          check(rm5 == rm2 && max_a5 == max_a2, tag + " rowMax/max");
          checkMemcmpExact(cur_a5, cur_a2, tag + " curRow");
          checkMemcmpExact(tr_a5, tr_a2, tag + " trRow");
          checkPairsExact(ends_a5, ends_a2, tag + " endCells");
        }
      }
    }
  }
#endif
}

// End-to-end alignment parity across Scalar (0), AVX2 (1), and AVX-512 (2).
void testAlignmentEndToEndParity() {
  std::mt19937 rng(0x5120003u);
  const std::vector<int> lengths = {
    1, 2, 7, 15, 16, 17, 31, 32, 33, 47, 48, 49, 63, 64, 65, 128, 511, 1500, 1600
  };
  auto checkAll3Align = [&](const std::string& a, const std::string& b, const std::string& tag) {
    gSimdTestMaxLevel = 0;
    const auto r0 = alignPositions(a, b);
    gSimdTestMaxLevel = 1;
    const auto r1 = alignPositions(a, b);
    gSimdTestMaxLevel = 2;
    const auto r2 = alignPositions(a, b);
    checkPairsExact(r1, r0, tag + " avx2 vs scalar");
    checkPairsExact(r2, r0, tag + " avx512 vs scalar");
  };
  auto checkAll3Boltz = [&](const std::string& q, const std::string& t, const std::string& tag) {
    gSimdTestMaxLevel = 0;
    const auto r0 = boltzLocalStarts(q, t);
    gSimdTestMaxLevel = 1;
    const auto r1 = boltzLocalStarts(q, t);
    gSimdTestMaxLevel = 2;
    const auto r2 = boltzLocalStarts(q, t);
    checkPairsExact(r1, r0, tag + " avx2 vs scalar");
    checkPairsExact(r2, r0, tag + " avx512 vs scalar");
  };

  // Sweep every length 1..96 exhaustively, plus all target milestone lengths up to 1600.
  std::vector<int> allLens;
  for (int L = 1; L <= 96; ++L) allLens.push_back(L);
  for (int L : lengths) if (L > 96) allLens.push_back(L);

  for (int L : allLens) {
    const std::string qStd = makeRandomSeq(rng, L, L % 5 == 0);
    const std::string tStd = mutateSeqWithIndels(rng, qStd, false);
    checkAll3Align(qStd, tStd, "alignPositions L=" + std::to_string(L));

    const std::string qBlz = makeRandomBlastpSeq(rng, L);
    const std::string tBlz = mutateSeqWithIndels(rng, qBlz, true);
    checkAll3Boltz(qBlz, tBlz, "boltzLocalStarts L=" + std::to_string(L));
  }

  // Tie-heavy, zero-score, high-score (>1000 gap-activating in Boltz), and int16 overflow-guard boundary (2500/2501, 2900/2901).
  checkAll3Align("WWWWWWWWWWWWWWWW", "GGGGGGGGGGGGGGGG", "alignPositions all-mismatch");
  checkAll3Align(std::string(65, 'A'), std::string(65, 'A'), "alignPositions homopolymer-ties");
  checkAll3Align(std::string(97, 'X'), std::string(97, 'X'), "alignPositions non-blosum-X");
  checkAll3Boltz(std::string(65, 'A'), std::string(65, 'A'), "boltzLocalStarts multi-END-ties");
  // High-score (>2500) gapped Boltz alignment: 260 W's with an internal 3-residue indel so score > 260*11 - 1000 > 1800!
  {
    const std::string hiA = std::string(140, 'W') + "ACD" + std::string(140, 'W');
    const std::string hiB = std::string(140, 'W') + std::string(140, 'W');
    checkAll3Boltz(hiA, hiB, "boltzLocalStarts high-score-1000-gap");
  }
  // int16_t overflow guard boundary for alignPositions (2500 uses I16, 2501 uses I32 fallback)
  {
    const std::string s2500 = makeRandomSeq(rng, 2500, false);
    const std::string t2500 = mutateSeqWithIndels(rng, s2500, false);
    checkAll3Align(s2500.substr(0, 64), s2500, "alignPositions asym 64x2500");
    checkAll3Align(t2500.substr(0, 2500), s2500, "alignPositions mutated 2500");
    checkAll3Align(s2500, s2500, "alignPositions boundary 2500");
    const std::string s2501 = s2500 + "W";
    checkAll3Align(s2501, s2501, "alignPositions overflow-guard 2501");
  }
  // int16_t overflow guard boundary for boltzLocalStarts (2900 uses I16, 2901 uses I32 fallback)
  {
    const std::string b2900 = makeRandomBlastpSeq(rng, 2900);
    checkAll3Boltz(b2900.substr(0, 65), b2900, "boltzLocalStarts asym 65x2900");
    const std::string b2901 = b2900 + "W";
    checkAll3Boltz(b2901.substr(0, 65), b2901, "boltzLocalStarts asym 65x2901");
    // The guard uses min(nA, nB). Both dimensions must cross it to select the wider fallback.
    checkAll3Boltz(b2900, b2900, "boltzLocalStarts boundary 2900");
    checkAll3Boltz(b2901, b2901, "boltzLocalStarts overflow-guard 2901");
  }
  gSimdTestMaxLevel = 2;
}

struct SyntheticTemplateCase {
  TemplateSlot slot;
  std::vector<int> hf3Aatype;
  std::vector<float> mask;
};

// Build rich adversarial template slot covering:
// - Standard & nucleic & UNK & GAP & out-of-range aatypes
// - Missing backbone atoms (frameMask == 0), missing CB atoms (betaMask == 0), zeroGeom residues
// - Negative coordinates (-x, -y, -z) to verify -0.0f signbit preservation when masked out
// - Exact distogram bin edges (+/- 0 and +/- 1 ULP) for AF3, Chai, Boltz-2, RF3, and HF3
// - Near-coincident atoms (d ~ 0) and orthogonal CA vectors forcing Sterbenz boltz2SignFallback8Avx512
// - Multichain mask values: 1.0f, 0.0f, -0.0f, and fractional 0.5f
SyntheticTemplateCase makeAdversarialTemplate(int T, uint32_t seed, bool fractionalMasks = false) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> coordDist(-45.0f, 45.0f);
  SyntheticTemplateCase tc;
  tc.slot.slots = NUM_DENSE;
  tc.slot.aatype.resize((size_t)T);
  tc.hf3Aatype.resize((size_t)T);
  tc.slot.atomPositions.assign((size_t)T * NUM_DENSE * 3, 0.0f);
  tc.slot.atomMask.assign((size_t)T * NUM_DENSE, 0.0f);
  tc.mask.assign((size_t)T * (size_t)T, 1.0f);

  for (int t = 0; t < T; ++t) {
    int aa = (int)(rng() % 22u);
    if (t % 19 == 0) aa = 20;            // UNK
    else if (t % 23 == 0) aa = 21;       // GAP
    else if (t % 29 == 0) aa = 22 + (t % 9);  // RNA/DNA 22..30
    tc.slot.aatype[(size_t)t] = aa;
    tc.hf3Aatype[(size_t)t] = (t % 31 == 0) ? -1 : ((t % 37 == 0) ? 32 : aa);

    const bool zeroRes = (t % 11 == 3);
    const bool missingBb = (t % 13 == 5);
    const bool missingCb = (t % 7 == 2);
    const bool forceNegCoords = (t % 5 == 1);
    if (zeroRes) continue;

    float cx = coordDist(rng), cy = coordDist(rng), cz = coordDist(rng);
    if (forceNegCoords) {
      cx = -std::fabs(cx) - 1.5f;
      cy = -std::fabs(cy) - 2.5f;
      cz = -std::fabs(cz) - 3.5f;
    }
    // Inject exact distogram bin edges relative to token 0!
    if (t > 0 && t < 45) {
      const float base0x = tc.slot.atomPositions[1 * 3 + 0];
      const float base0y = tc.slot.atomPositions[1 * 3 + 1];
      const float base0z = tc.slot.atomPositions[1 * 3 + 2];
      float targetDist = 0.0f;
      if (t <= 39) {
        // Exact AF3 / Protenix / HF3 bin edge (3.25 + 1.25 * (t - 1))
        targetDist = 3.25f + 1.25f * (float)(t - 1);
        if (t % 3 == 1) targetDist = std::nextafter(targetDist, 0.0f);
        else if (t % 3 == 2) targetDist = std::nextafter(targetDist, 1000.0f);
      } else if (t == 40) {
        targetDist = 0.0f;  // Coincident atoms!
      } else if (t == 41) {
        targetDist = 1.0f;  // Exact RF3 lower bound[0]
      } else if (t == 42) {
        targetDist = 20.0f;  // Exact RF3 upper bound[62]
      } else if (t == 43) {
        targetDist = (float)(3.25 + (50.75 - 3.25) * 17.0 / 36.0);  // Boltz-2 edge
      } else {
        targetDist = (float)(3.25 + (47.5 * 19) / 37.0);  // Chai edge
      }
      cx = base0x + targetDist;
      cy = base0y;
      cz = base0z;
    }

    for (int s = 0; s < 6; ++s) {
      const size_t idx = (size_t)t * NUM_DENSE + (size_t)s;
      tc.slot.atomPositions[idx * 3 + 0] = cx + 0.53f * (float)(s - 1);
      tc.slot.atomPositions[idx * 3 + 1] = cy + ((s == 2) ? 1.21f : -0.37f * (float)s);
      tc.slot.atomPositions[idx * 3 + 2] = cz + ((s == 0) ? 0.89f : 0.29f * (float)s);
      tc.slot.atomMask[idx] = 1.0f;
    }
    if (fractionalMasks && (t % 17 == 4)) {
      const auto bb = backboneSlots(aa);
      tc.slot.atomMask[(size_t)t * NUM_DENSE + (size_t)bb[0]] = 0.75f;  // Non-binary frameMask for Boltz-2!
    }
    if (missingBb) {
      const auto bb = backboneSlots(aa);
      tc.slot.atomMask[(size_t)t * NUM_DENSE + (size_t)bb[2]] = 0.0f;
    }
    if (missingCb) {
      const int pb = pseudoBetaSlot(aa == 20 ? 0 : aa);
      tc.slot.atomMask[(size_t)t * NUM_DENSE + (size_t)pb] = 0.0f;
    }
    // Axis-aligned frame on some tokens so dot products hit exact 0.0 / -0.0 in Boltz-2 Sterbenz fallback!
    if (t % 16 == 6 && !missingBb) {
      const auto bb = backboneSlots(aa);
      auto setAtom = [&](int slot, float x, float y, float z) {
        const size_t idx = (size_t)t * NUM_DENSE + (size_t)slot;
        tc.slot.atomPositions[idx * 3 + 0] = x;
        tc.slot.atomPositions[idx * 3 + 1] = y;
        tc.slot.atomPositions[idx * 3 + 2] = z;
        tc.slot.atomMask[idx] = 1.0f;
      };
      setAtom(bb[1], 10.0f, -10.0f, 5.0f);   // CA
      setAtom(bb[0], 11.5f, -10.0f, 5.0f);   // C (+x)
      setAtom(bb[2], 10.0f, -8.5f, 5.0f);    // N (+y)
    }
  }

  const int split = std::max(1, (T * 2) / 3);
  for (int i = 0; i < T; ++i) {
    for (int j = 0; j < T; ++j) {
      const bool sameChain = (i < split) == (j < split);
      float m = sameChain ? 1.0f : 0.0f;
      if (!sameChain && ((i + j) % 11 == 0)) m = -0.0f;  // Test -0.0f multichain mask!
      if (fractionalMasks && sameChain && ((i * 7 + j) % 29 == 0)) m = 0.5f;
      tc.mask[(size_t)i * (size_t)T + (size_t)j] = m;
    }
  }
  return tc;
}

void testAll5GeometryKernels0Ulp() {
  const std::vector<int> tokenCounts = {
    1, 7, 8, 9, 15, 16, 17, 31, 32, 33, 127, 512, 1024
  };
  for (int T : tokenCounts) {
    const bool useFrac = (T <= 127);
    const SyntheticTemplateCase tc = makeAdversarialTemplate(T, 0x512A000u + (uint32_t)T, useFrac);
    const std::string tTag = "T=" + std::to_string(T);

    // 1. templateGeometry (AF3/Chai x addFrameEpsilon=false/true)
    for (int chaiInt = 0; chaiInt <= 1; ++chaiInt) {
      for (int epsInt = 0; epsInt <= 1; ++epsInt) {
        if (T >= 512 && chaiInt == 1 && epsInt == 1) continue;  // Keep T=1024 test runtime crisp while testing AF3, Protenix-eps, and Chai
        const bool chai = chaiInt != 0;
        const bool addEps = epsInt != 0;
        gSimdTestMaxLevel = 0;
        const Geometry g0 = templateGeometry(tc.slot, tc.mask, T, chai, addEps);
        gSimdTestMaxLevel = 1;
        const Geometry g1 = templateGeometry(tc.slot, tc.mask, T, chai, addEps);
        gSimdTestMaxLevel = 2;
        const Geometry g2 = templateGeometry(tc.slot, tc.mask, T, chai, addEps);
        const std::string lbl = "templateGeometry(" + tTag + ",chai=" + std::to_string(chaiInt) + ",eps=" + std::to_string(epsInt) + ")";
        checkGeometryExact(g1, g0, lbl + " avx2 vs scalar");
        checkGeometryExact(g2, g0, lbl + " avx512 vs scalar");
      }
    }

    // 2. sparseProtenixRows (non-streaming VecSparseSink + streaming AlignedStreamSink)
    {
      std::vector<int> idx0, idx1, idx2;
      std::vector<float> val0, val1, val2;
      int k0 = 0, k1 = 0, k2 = 0;
      gSimdTestMaxLevel = 0;
      sparseProtenixRows(tc.slot, tc.mask, T, 39, 32, idx0, val0, k0);
      gSimdTestMaxLevel = 1;
      sparseProtenixRows(tc.slot, tc.mask, T, 39, 32, idx1, val1, k1);
      gSimdTestMaxLevel = 2;
      sparseProtenixRows(tc.slot, tc.mask, T, 39, 32, idx2, val2, k2);
      check(k1 == k0 && k2 == k0, "sparseProtenixRows K " + tTag);
      checkMemcmpExact(idx1, idx0, "sparseProtenixRows idx avx2 " + tTag);
      checkMemcmpExact(val1, val0, "sparseProtenixRows val avx2 " + tTag);
      checkMemcmpExact(idx2, idx0, "sparseProtenixRows idx avx512 " + tTag);
      checkMemcmpExact(val2, val0, "sparseProtenixRows val avx512 " + tTag);

      if (T >= 512) {
        AlignedStreamSink ss;
        int ks = 0;
        gSimdTestMaxLevel = 2;
        sparseProtenixRowsWithSink(tc.slot, tc.mask, T, 39, 32, ss, ks);
        check(ks == k0, "sparseProtenixRows stream K " + tTag);
        checkMemcmpExact(ss.toIdxVec(), idx0, "sparseProtenixRows stream idx avx512 " + tTag);
        checkMemcmpExact(ss.toValVec(), val0, "sparseProtenixRows stream val avx512 " + tTag);
      }
    }

    // 3. sparseBoltz2Rows (non-streaming + streaming)
    {
      std::vector<int> idx0, idx1, idx2;
      std::vector<float> val0, val1, val2;
      int k0 = 0, k1 = 0, k2 = 0;
      gSimdTestMaxLevel = 0;
      sparseBoltz2Rows(tc.slot, tc.mask, T, idx0, val0, k0);
      gSimdTestMaxLevel = 1;
      sparseBoltz2Rows(tc.slot, tc.mask, T, idx1, val1, k1);
      gSimdTestMaxLevel = 2;
      sparseBoltz2Rows(tc.slot, tc.mask, T, idx2, val2, k2);
      check(k1 == k0 && k2 == k0, "sparseBoltz2Rows K " + tTag);
      checkMemcmpExact(idx1, idx0, "sparseBoltz2Rows idx avx2 " + tTag);
      checkMemcmpExact(val1, val0, "sparseBoltz2Rows val avx2 " + tTag);
      checkMemcmpExact(idx2, idx0, "sparseBoltz2Rows idx avx512 " + tTag);
      checkMemcmpExact(val2, val0, "sparseBoltz2Rows val avx512 " + tTag);

      if (T >= 512) {
        AlignedStreamSink ss;
        int ks = 0;
        gSimdTestMaxLevel = 2;
        sparseBoltz2RowsWithSink(tc.slot, tc.mask, T, ss, ks);
        check(ks == k0, "sparseBoltz2Rows stream K " + tTag);
        checkMemcmpExact(ss.toIdxVec(), idx0, "sparseBoltz2Rows stream idx avx512 " + tTag);
        checkMemcmpExact(ss.toValVec(), val0, "sparseBoltz2Rows stream val avx512 " + tTag);
      }
    }

    // 4. sparseRosettafold3Rows (single-slot) & sparseRosettafold3MeanRows (4-slot multi-template)
    {
      std::vector<int> idx0, idx1, idx2;
      std::vector<float> val0, val1, val2;
      int k0 = 0, k1 = 0, k2 = 0;
      gSimdTestMaxLevel = 0;
      sparseRosettafold3Rows(tc.slot, tc.mask, T, idx0, val0, k0);
      gSimdTestMaxLevel = 1;
      sparseRosettafold3Rows(tc.slot, tc.mask, T, idx1, val1, k1);
      gSimdTestMaxLevel = 2;
      sparseRosettafold3Rows(tc.slot, tc.mask, T, idx2, val2, k2);
      check(k1 == k0 && k2 == k0, "sparseRosettafold3Rows K " + tTag);
      checkMemcmpExact(idx1, idx0, "sparseRosettafold3Rows idx avx2 " + tTag);
      checkMemcmpExact(val1, val0, "sparseRosettafold3Rows val avx2 " + tTag);
      checkMemcmpExact(idx2, idx0, "sparseRosettafold3Rows idx avx512 " + tTag);
      checkMemcmpExact(val2, val0, "sparseRosettafold3Rows val avx512 " + tTag);

      // Multi-template 4-slot RF3 with partial domain coverage across slots 0..3 and distinct/shared masks!
      const SyntheticTemplateCase tc1 = makeAdversarialTemplate(T, 0x512B100u + (uint32_t)T, useFrac);
      const SyntheticTemplateCase tc2 = makeAdversarialTemplate(T, 0x512B200u + (uint32_t)T, useFrac);
      TemplateSlot slot0Partial = tc.slot;
      // Zero out CA on first third of slot 0 so slot 1/2 win via firstS > 0!
      for (int i = 0; i < T / 3; ++i) {
        const int caSlot = backboneSlots(slot0Partial.aatype[(size_t)i])[1];
        slot0Partial.atomMask[(size_t)i * NUM_DENSE + (size_t)caSlot] = 0.0f;
      }
      // Inject subnormal-product float underflow on last slot check if T >= 8
      if (T >= 8) {
        const int caSlot = backboneSlots(slot0Partial.aatype[T / 2])[1];
        slot0Partial.atomMask[(size_t)(T / 2) * NUM_DENSE + (size_t)caSlot] = 1e-25f;
        slot0Partial.atomMask[(size_t)(T / 2 + 1) * NUM_DENSE + (size_t) backboneSlots(slot0Partial.aatype[T / 2 + 1])[1]] = 1e-25f;
      }
      const std::vector<const TemplateSlot*> slots = {&slot0Partial, &tc1.slot, &tc2.slot, &tc.slot};
      const std::vector<const std::vector<float>*> sharedMasks = {&tc.mask, &tc.mask, &tc.mask, &tc.mask};
      const std::vector<const std::vector<float>*> mixedMasks = {&tc.mask, &tc1.mask, &tc2.mask, &tc.mask};
      for (int mcase = 0; mcase < 2; ++mcase) {
        const auto& mlist = (mcase == 0) ? sharedMasks : mixedMasks;
        std::vector<int> mi0, mi1, mi2;
        std::vector<float> mv0, mv1, mv2;
        int mk0 = 0, mk1 = 0, mk2 = 0;
        gSimdTestMaxLevel = 0;
        sparseRosettafold3MeanRows(slots, mlist, T, mi0, mv0, mk0);
        gSimdTestMaxLevel = 1;
        sparseRosettafold3MeanRows(slots, mlist, T, mi1, mv1, mk1);
        gSimdTestMaxLevel = 2;
        sparseRosettafold3MeanRows(slots, mlist, T, mi2, mv2, mk2);
        const std::string mTag = "sparseRf3Mean4(" + tTag + ",mcase=" + std::to_string(mcase) + ")";
        check(mk1 == mk0 && mk2 == mk0, mTag + " K");
        checkMemcmpExact(mi1, mi0, mTag + " idx avx2");
        checkMemcmpExact(mv1, mv0, mTag + " val avx2");
        checkMemcmpExact(mi2, mi0, mTag + " idx avx512");
        checkMemcmpExact(mv2, mv0, mTag + " val avx512");
      }
    }

    // 5. sparseHf3Rows (non-streaming + streaming)
    {
      std::vector<int> idx0, idx1, idx2;
      std::vector<float> val0, val1, val2;
      int k0 = 0, k1 = 0, k2 = 0;
      gSimdTestMaxLevel = 0;
      sparseHf3Rows(&tc.slot, tc.hf3Aatype, tc.mask, T, idx0, val0, k0);
      gSimdTestMaxLevel = 1;
      sparseHf3Rows(&tc.slot, tc.hf3Aatype, tc.mask, T, idx1, val1, k1);
      gSimdTestMaxLevel = 2;
      sparseHf3Rows(&tc.slot, tc.hf3Aatype, tc.mask, T, idx2, val2, k2);
      check(k1 == k0 && k2 == k0, "sparseHf3Rows K " + tTag);
      checkMemcmpExact(idx1, idx0, "sparseHf3Rows idx avx2 " + tTag);
      checkMemcmpExact(val1, val0, "sparseHf3Rows val avx2 " + tTag);
      checkMemcmpExact(idx2, idx0, "sparseHf3Rows idx avx512 " + tTag);
      checkMemcmpExact(val2, val0, "sparseHf3Rows val avx512 " + tTag);

      if (T >= 512) {
        AlignedStreamSink ss;
        int ks = 0;
        gSimdTestMaxLevel = 2;
        sparseHf3RowsWithSink(&tc.slot, tc.hf3Aatype, tc.mask, T, ss, ks);
        check(ks == k0, "sparseHf3Rows stream K " + tTag);
        checkMemcmpExact(ss.toIdxVec(), idx0, "sparseHf3Rows stream idx avx512 " + tTag);
        checkMemcmpExact(ss.toValVec(), val0, "sparseHf3Rows stream val avx512 " + tTag);
      }
    }
  }
  gSimdTestMaxLevel = 2;
}

template <typename Fn>
double timeMs(Fn&& fn) {
  const auto t0 = std::chrono::steady_clock::now();
  fn();
  const auto t1 = std::chrono::steady_clock::now();
  return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

double medianOf(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}

// 7-round interleaved ABBA benchmark (Scalar -> AVX2 -> AVX512 -> AVX512 -> AVX2 -> Scalar per round).
template <typename WorkFn>
void runAbba7Benchmark(const std::string& name, WorkFn&& work) {
  constexpr int ROUNDS = 7;
  // Warmup all 3 tiers
  for (int lvl = 0; lvl <= 2; ++lvl) {
    gSimdTestMaxLevel = lvl;
    work();
  }
  std::vector<double> tScalar(ROUNDS), tAvx2(ROUNDS), tAvx512(ROUNDS);
  for (int r = 0; r < ROUNDS; ++r) {
    double sSum = 0.0, a2Sum = 0.0, a5Sum = 0.0;
    const int order[6] = {
      (r % 2 == 0) ? 0 : 2,
      1,
      (r % 2 == 0) ? 2 : 0,
      (r % 2 == 0) ? 2 : 0,
      1,
      (r % 2 == 0) ? 0 : 2
    };
    for (int step = 0; step < 6; ++step) {
      const int lvl = order[step];
      gSimdTestMaxLevel = lvl;
      const double ms = timeMs(work);
      if (lvl == 0) sSum += ms;
      else if (lvl == 1) a2Sum += ms;
      else a5Sum += ms;
    }
    tScalar[(size_t)r] = sSum * 0.5;
    tAvx2[(size_t)r] = a2Sum * 0.5;
    tAvx512[(size_t)r] = a5Sum * 0.5;
  }
  gSimdTestMaxLevel = 2;
  const double medS = medianOf(tScalar);
  const double medA2 = medianOf(tAvx2);
  const double medA5 = medianOf(tAvx512);
  std::cout << std::left << std::setw(42) << name
            << " | Scalar: " << std::right << std::setw(8) << std::fixed << std::setprecision(2) << medS << " ms"
            << " | AVX2: " << std::setw(8) << medA2 << " ms"
            << " | AVX-512: " << std::setw(8) << medA5 << " ms"
            << " | vs AVX2: " << std::setw(5) << std::setprecision(2) << (medA2 / medA5) << "x"
            << " | vs Scalar: " << std::setw(5) << (medS / medA5) << "x\n";
}

struct ReusableGeomSink {
  std::vector<float> pbm, bbm, uv;
  std::vector<int> bin;
  void alloc(size_t pairs, bool) {
    if (pbm.size() < pairs) pbm.resize(pairs);
    if (bbm.size() < pairs) bbm.resize(pairs);
    if (uv.size() < pairs * 3) uv.resize(pairs * 3);
    if (bin.size() < pairs) bin.resize(pairs);
  }
  bool directSerial() const noexcept { return true; }
  float* pbmPtr() noexcept { return pbm.data(); }
  float* bbmPtr() noexcept { return bbm.data(); }
  float* uvPtr() noexcept { return uv.data(); }
  int* binPtr() noexcept { return bin.data(); }
  void appendTile(const float*, const float*, const float*, const int*, int) {}
};

// Realistic 2-chain protein template (~88% structural coverage with unaligned N/C flanks and internal loop gaps).
SyntheticTemplateCase makeRealisticTemplate(int T, uint32_t seed, int slotIdx) {
  std::mt19937 rng(seed);
  SyntheticTemplateCase tc;
  tc.slot.slots = NUM_DENSE;
  tc.slot.aatype.resize((size_t)T);
  tc.hf3Aatype.resize((size_t)T);
  tc.slot.atomPositions.assign((size_t)T * NUM_DENSE * 3, 0.0f);
  tc.slot.atomMask.assign((size_t)T * NUM_DENSE, 0.0f);
  tc.mask.assign((size_t)T * (size_t)T, 0.0f);

  const int flankL = 16 + slotIdx * 12;
  const int flankR = T - (20 + slotIdx * 8);
  const int loopStart = (T / 2) - 24 + slotIdx * 10;
  const int loopEnd = loopStart + 18;
  for (int t = 0; t < T; ++t) {
    const bool inGap = (t < flankL) || (t >= flankR) || (t >= loopStart && t < loopEnd);
    const int aa = inGap ? 21 : (int)(rng() % 20u);
    tc.slot.aatype[(size_t)t] = aa;
    tc.hf3Aatype[(size_t)t] = aa;
    if (inGap) continue;
    // Smooth 3D protein trace (~3.8 A step along helix/sheet fold so pair distances span 3.5..60 A realistically).
    const float theta = 0.62f * (float)t;
    const float cx = 14.0f * std::cos(theta * 0.11f) + 2.3f * std::cos(theta);
    const float cy = 14.0f * std::sin(theta * 0.11f) + 2.3f * std::sin(theta);
    const float cz = 0.42f * (float)(t - T / 2) + 4.5f * std::sin(theta * 0.07f);
    for (int s = 0; s < 5; ++s) {
      const size_t idx = (size_t)t * NUM_DENSE + (size_t)s;
      tc.slot.atomPositions[idx * 3 + 0] = cx + (s == 0 ? 1.15f : (s == 2 ? -1.10f : (s == 3 ? 0.55f : 0.0f)));
      tc.slot.atomPositions[idx * 3 + 1] = cy + (s == 0 ? 0.85f : (s == 2 ? 0.92f : (s == 3 ? -1.35f : 0.0f)));
      tc.slot.atomPositions[idx * 3 + 2] = cz + (s == 0 ? -0.45f : (s == 2 ? 0.38f : (s == 3 ? 0.62f : 0.0f)));
      tc.slot.atomMask[idx] = 1.0f;
    }
  }
  const int split = (T * 2) / 3;
  for (int i = 0; i < T; ++i) {
    for (int j = 0; j < T; ++j) {
      tc.mask[(size_t)i * (size_t)T + (size_t)j] = ((i < split) == (j < split)) ? 1.0f : 0.0f;
    }
  }
  return tc;
}

void runBenchmarks() {
  gForceAllAvx512 = 0;
  std::cout << "\n=== 7-Round Interleaved ABBA Benchmark (Scalar vs AVX2 vs Shipped Default Dispatch) ===\n";
  std::mt19937 rng(0xBEEF512u);

  // 1. 200 template alignments of L = 512 x 512
  constexpr int N_ALIGN = 200, L_ALIGN = 512;
  std::vector<std::string> queries(N_ALIGN), tmpls(N_ALIGN);
  for (int k = 0; k < N_ALIGN; ++k) {
    queries[(size_t)k] = makeRandomSeq(rng, L_ALIGN, false);
    tmpls[(size_t)k] = mutateSeqWithIndels(rng, queries[(size_t)k], false);
  }
  volatile size_t sinkAcc = 0;
  runAbba7Benchmark("alignPositions (200x 512x512 BLOSUM62)", [&]() {
    size_t acc = 0;
    for (int k = 0; k < N_ALIGN; ++k) {
      acc += alignPositions(queries[(size_t)k], tmpls[(size_t)k]).size();
    }
    sinkAcc = acc;
  });

  runAbba7Benchmark("boltzLocalStarts (200x 512x512 BLASTP)", [&]() {
    size_t acc = 0;
    for (int k = 0; k < N_ALIGN; ++k) {
      acc += boltzLocalStarts(queries[(size_t)k], tmpls[(size_t)k]).size();
    }
    sinkAcc = acc;
  });

  // 2a. T = 384 (16x = 4x4 templates, L3-cache-resident single-core compute-bound monomer/dimer size)
  constexpr int T_CACHE = 384, N_TMPL = 4, REPS_CACHE = 4;
  std::vector<SyntheticTemplateCase> tcs384;
  tcs384.reserve(N_TMPL);
  for (int s = 0; s < N_TMPL; ++s) {
    tcs384.push_back(makeRealisticTemplate(T_CACHE, 0xC384000u + (uint32_t)s, s));
  }
  const std::vector<const TemplateSlot*> rf3Slots384 = {
    &tcs384[0].slot, &tcs384[1].slot, &tcs384[2].slot, &tcs384[3].slot
  };
  const std::vector<const std::vector<float>*> rf3Masks384 = {
    &tcs384[0].mask, &tcs384[0].mask, &tcs384[0].mask, &tcs384[0].mask
  };

  ReusableGeomSink geomSink;
  AlignedStreamSink streamSink;

  runAbba7Benchmark("templateGeometry AF3 (16x T=384, L3)", [&]() {
    size_t acc = 0;
    for (int rep = 0; rep < REPS_CACHE; ++rep) {
      for (int s = 0; s < N_TMPL; ++s) {
        templateGeometryWithSink(tcs384[(size_t)s].slot, tcs384[0].mask, T_CACHE, false, false, geomSink);
        acc += (size_t)(geomSink.bin[0] + 2);
      }
    }
    sinkAcc = acc;
  });

  runAbba7Benchmark("sparseProtenixRows (16x T=384, L3)", [&]() {
    int kSum = 0;
    for (int rep = 0; rep < REPS_CACHE; ++rep) {
      for (int s = 0; s < N_TMPL; ++s) {
        int K = 0;
        sparseProtenixRowsWithSink(tcs384[(size_t)s].slot, tcs384[0].mask, T_CACHE, 39, 32, streamSink, K);
        kSum += K;
      }
    }
    sinkAcc = (size_t)kSum;
  });

  runAbba7Benchmark("sparseBoltz2Rows (16x T=384, L3)", [&]() {
    int kSum = 0;
    for (int rep = 0; rep < REPS_CACHE; ++rep) {
      for (int s = 0; s < N_TMPL; ++s) {
        int K = 0;
        sparseBoltz2RowsWithSink(tcs384[(size_t)s].slot, tcs384[0].mask, T_CACHE, streamSink, K);
        kSum += K;
      }
    }
    sinkAcc = (size_t)kSum;
  });

  runAbba7Benchmark("sparseRf3MeanRows (16x 4-slot T=384, L3)", [&]() {
    int kSum = 0;
    for (int rep = 0; rep < 16; ++rep) {
      int K = 0;
      sparseRosettafold3MeanRowsWithSink(rf3Slots384, rf3Masks384, T_CACHE, streamSink, K);
      kSum += K;
    }
    sinkAcc = (size_t)kSum;
  });

  runAbba7Benchmark("sparseHf3Rows (16x T=384, L3)", [&]() {
    int kSum = 0;
    for (int rep = 0; rep < REPS_CACHE; ++rep) {
      for (int s = 0; s < N_TMPL; ++s) {
        int K = 0;
        sparseHf3RowsWithSink(&tcs384[(size_t)s].slot, tcs384[(size_t)s].hf3Aatype, tcs384[0].mask, T_CACHE, streamSink, K);
        kSum += K;
      }
    }
    sinkAcc = (size_t)kSum;
  });

  // 2b. T = 1024, 4 templates dense & sparse geometry (4-core parallel DRAM-streaming multimer size)
  constexpr int T_BENCH = 1024;
  std::vector<SyntheticTemplateCase> tcs;
  tcs.reserve(N_TMPL);
  for (int s = 0; s < N_TMPL; ++s) {
    tcs.push_back(makeRealisticTemplate(T_BENCH, 0xC0DE000u + (uint32_t)s, s));
  }
  const std::vector<const TemplateSlot*> rf3Slots = {
    &tcs[0].slot, &tcs[1].slot, &tcs[2].slot, &tcs[3].slot
  };
  const std::vector<const std::vector<float>*> rf3Masks = {
    &tcs[0].mask, &tcs[0].mask, &tcs[0].mask, &tcs[0].mask
  };

  runAbba7Benchmark("templateGeometry AF3 (4x T=1024, 4-thr)", [&]() {
    size_t acc = 0;
    for (int s = 0; s < N_TMPL; ++s) {
      templateGeometryWithSink(tcs[(size_t)s].slot, tcs[0].mask, T_BENCH, false, false, geomSink);
      acc += (size_t)(geomSink.bin[0] + 2);
    }
    sinkAcc = acc;
  });

  runAbba7Benchmark("sparseProtenixRows (4x T=1024, 4-thr)", [&]() {
    int kSum = 0;
    for (int s = 0; s < N_TMPL; ++s) {
      int K = 0;
      sparseProtenixRowsWithSink(tcs[(size_t)s].slot, tcs[0].mask, T_BENCH, 39, 32, streamSink, K);
      kSum += K;
    }
    sinkAcc = (size_t)kSum;
  });

  runAbba7Benchmark("sparseBoltz2Rows (4x T=1024, 4-thr)", [&]() {
    int kSum = 0;
    for (int s = 0; s < N_TMPL; ++s) {
      int K = 0;
      sparseBoltz2RowsWithSink(tcs[(size_t)s].slot, tcs[0].mask, T_BENCH, streamSink, K);
      kSum += K;
    }
    sinkAcc = (size_t)kSum;
  });

  runAbba7Benchmark("sparseRf3MeanRows (4x 4-slot T=1024, 4-thr)", [&]() {
    int kSum = 0;
    for (int rep = 0; rep < N_TMPL; ++rep) {
      int K = 0;
      sparseRosettafold3MeanRowsWithSink(rf3Slots, rf3Masks, T_BENCH, streamSink, K);
      kSum += K;
    }
    sinkAcc = (size_t)kSum;
  });

  runAbba7Benchmark("sparseHf3Rows (4x T=1024, 4-thr)", [&]() {
    int kSum = 0;
    for (int s = 0; s < N_TMPL; ++s) {
      int K = 0;
      sparseHf3RowsWithSink(&tcs[(size_t)s].slot, tcs[(size_t)s].hf3Aatype, tcs[0].mask, T_BENCH, streamSink, K);
      kSum += K;
    }
    sinkAcc = (size_t)kSum;
  });
  (void)sinkAcc;
}

}  // namespace

int main(int argc, char** argv) {
  bool runBench = true;
  bool benchOnly = false;
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--no-bench") == 0) runBench = false;
    else if (std::strcmp(argv[i], "--bench-only") == 0) benchOnly = true;
  }

  std::cout << "CPU features: avx2=" << detail::hasAvx2()
            << " avx512f=" << detail::hasAvx512F()
            << " avx512bw=" << detail::hasAvx512Bw() << "\n";

  if (!benchOnly) {
    testSubRowKernels();
    std::cout << "[PASS] fillSubRowBlosumAvx512 & fillSubRowBlastpAvx512 0-ULP parity\n";
    testAlignmentRowKernelsDirect();
    std::cout << "[PASS] alignPositionsRowAvx512I16, boltzGapFreeRowAvx512I16, boltzFullRowAvx512I16 direct row parity\n";
    testAlignmentEndToEndParity();
    std::cout << "[PASS] alignPositions & boltzLocalStarts end-to-end parity (L=1..1600, ties, gaps, 2500/2900 boundary)\n";
    testAll5GeometryKernels0Ulp();
    std::cout << "[PASS] All 5 O(T^2) geometry & sparse kernels 0-ULP memcmp parity (T=1..1024, -0.0f, bin edges, multi-slot)\n";
    std::cout << "All " << gChecks << " 0-ULP parity assertions PASSED!\n";
  }

  if (runBench) {
    runBenchmarks();
  }
  return 0;
}
