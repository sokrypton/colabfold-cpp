// Standalone 0-ULP bit-exact parity, adversarial edge-case, and 7-round interleaved ABBA benchmark
// for AVX-512BW / AVX-512VBMI2 + 4-table STLF-free histogram optimizations in featurise/chai_msa.h.
//
// Compile & run:
//   c++ -std=c++17 -O3 -ffp-contract=off -Wall -Wextra -Werror -pthread -I. featurise/chai_msa_avx512_perf_parity_test.cpp -o /tmp/chai_msa_build_test/chai_msa_avx512_test && /tmp/chai_msa_build_test/chai_msa_avx512_test --bench
#include "featurise/chai_msa.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <map>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;

int gChecks = 0;

void require(bool cond, const char* msg) {
  ++gChecks;
  if (!cond) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    std::exit(1);
  }
}

uint64_t fnv1a(uint64_t h, const void* data, size_t n) noexcept {
  const auto* p = static_cast<const uint8_t*>(data);
  for (size_t i = 0; i < n; ++i) {
    h ^= p[i];
    h *= 0x100000001b3ULL;
  }
  return h;
}

uint64_t hashBatch(const lf::Batch& b) noexcept {
  uint64_t h = 0xcbf29ce484222325ULL;
  h = fnv1a(h, &b.sequences, sizeof(b.sequences));
  h = fnv1a(h, &b.tokens, sizeof(b.tokens));
  h = fnv1a(h, &b.pairedRows, sizeof(b.pairedRows));
  h = fnv1a(h, b.profile.data(), b.profile.size() * sizeof(float));
  h = fnv1a(h, b.deletionMean.data(), b.deletionMean.size() * sizeof(float));
  h = fnv1a(h, b.msa.data(), b.msa.size() * sizeof(int8_t));
  h = fnv1a(h, b.msaMask.data(), b.msaMask.size() * sizeof(uint8_t));
  h = fnv1a(h, b.deletionMatrix.data(), b.deletionMatrix.size() * sizeof(uint8_t));
  h = fnv1a(h, b.msaSource.data(), b.msaSource.size() * sizeof(int));
  h = fnv1a(h, b.msaPaired.data(), b.msaPaired.size() * sizeof(int));
  return h;
}

void requireBatchesBitExact(const lf::Batch& got, const lf::Batch& ref, const char* label) {
  require(got.sequences == ref.sequences, label);
  require(got.tokens == ref.tokens, label);
  require(got.pairedRows == ref.pairedRows, label);
  require(got.profile.size() == ref.profile.size(), label);
  require(got.deletionMean.size() == ref.deletionMean.size(), label);
  require(got.msa == ref.msa, label);
  require(got.msaMask == ref.msaMask, label);
  require(got.deletionMatrix == ref.deletionMatrix, label);
  require(got.msaSource == ref.msaSource, label);
  require(got.msaPaired == ref.msaPaired, label);
  if (!got.profile.empty()) {
    require(std::memcmp(got.profile.data(), ref.profile.data(), got.profile.size() * sizeof(float)) == 0, label);
  }
  if (!got.deletionMean.empty()) {
    require(std::memcmp(got.deletionMean.data(), ref.deletionMean.data(),
                        got.deletionMean.size() * sizeof(float)) == 0,
            label);
  }
}

// Byte-by-byte ground-truth reference oracle for chaiTokeniseExactBytes.
void refTokeniseExactBytes(std::string_view row, size_t width, uint8_t* tokOut, uint8_t* delOut) {
  if (width == 0) return;
  const int8_t* lut = lf::chai_detail::chaiAaLut().data();
  size_t out = 0;
  int lower = 0;
  for (unsigned char ch : row) {
    const int8_t code = lut[ch];
    if (code >= 0) {
      if (out >= width) return;
      tokOut[out] = (uint8_t)code;
      delOut[out] = (uint8_t)(lower > 255 ? 255 : lower);
      ++out;
      lower = 0;
    } else if (ch >= 'a' && ch <= 'z') {
      ++lower;
    }
  }
  if (out < width) {
    std::memset(tokOut + out, lf::MSA_GAP, width - out);
    std::memset(delOut + out, 0, width - out);
  }
}

// Unoptimized 1-table histogram oracle (mod 256).
void refAccumTokTileMod256(const uint8_t* tokBase, const int* keptPtr, size_t nKeptSz,
                           size_t w, int k0, int len, uint8_t (&out)[64][32]) {
  if (len <= 0) return;
  std::memset(out, 0, (size_t)len * 32);
  for (size_t ri = 0; ri < nKeptSz; ++ri) {
    const uint8_t* tRow = tokBase + (size_t)keptPtr[ri] * w + (size_t)k0;
    for (int kk = 0; kk < len; ++kk) ++out[kk][tRow[kk]];
  }
}

// Unoptimized scalar deletion sum oracle.
void refAccumDelTile(const uint8_t* delBase, const int* keptPtr, size_t nKeptSz,
                     size_t w, int k0, int len, int64_t* tileDel) {
  if (len <= 0) return;
  std::memset(tileDel, 0, (size_t)len * sizeof(int64_t));
  for (size_t ri = 0; ri < nKeptSz; ++ri) {
    const uint8_t* dRow = delBase + (size_t)keptPtr[ri] * w + (size_t)k0;
    for (int kk = 0; kk < len; ++kk) tileDel[kk] += (int64_t)dRow[kk];
  }
}

// Pre-optimization baseline oracle for applyChaiMsaImpl:
// - PureScalarOracle=true: 100% SIMD-free scalar ground-truth reference for 0-ULP parity testing;
// - PureScalarOracle=false: verbatim upstream/faster (AVX2 tokeniser + 1-table histogram + <2-tile scalar deletions) for ABBA benchmarking.
template <bool Flat, bool PureScalarOracle, typename TableVec>
bool baselineApplyChaiMsaImpl(lf::Batch& b, const std::vector<lf::ChaiChain>& chains,
                              const TableVec& tables, bool coversNucleic,
                              const lf::chai_detail::ChaiPrepackAlloc& prepack = {}) {
  using namespace lf;
  using namespace lf::chai_detail;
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

  auto baseTokeniseExact = [](std::string_view row, size_t width, uint8_t* tokOut, uint8_t* delOut) {
    if (width == 0) return;
    if constexpr (PureScalarOracle) {
      refTokeniseExactBytes(row, width, tokOut, delOut);
      return;
    }
#if LF_CHAI_X86_AVX2
    if (width >= 32 && row.size() >= 32 && chaiHasAvx2()) {
      chaiTokeniseExactBytesAvx2(row, width, tokOut, delOut);
      return;
    }
#endif
    chaiTokeniseExactBytesScalar(row, width, tokOut, delOut);
  };

  auto dedupChain = [&](size_t c, bool intraPar) {
    const ChaiCompactContext& m = contexts[c];
    if (!m.width) return;
    const uint8_t* tokBase = m.tokens.get();
    auto& hashes = chainHashes[c];
    hashes.resize((size_t)m.depth);
    if (intraPar && (size_t)m.depth * (size_t)m.width >= (size_t)262144 && m.depth >= 256) {
      lf::detail::parallelFor((size_t)m.depth, 128, [&](size_t lo, size_t hi, size_t) {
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
      if (seqLen > 0) {
        queryTok.resize(seqLen);
        queryDel.resize(seqLen);
        // Unbounded scalar query tokenise
        ChaiRow qr = chaiTokenise(chains[c].sequence, -1);
        queryTok.resize(qr.tokens.size());
        queryDel.resize(qr.deletions.size());
        for (size_t i = 0; i < qr.tokens.size(); ++i) {
          queryTok[i] = (uint8_t)qr.tokens[i];
          queryDel[i] = (uint8_t)qr.deletions[i];
        }
      }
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
            baseTokeniseExact(rowSeq(idx), w, tDst, dDst);
            if (!localAny && (!querySameLen || (w > 0 && std::memcmp(tDst, queryTok.data(), w) != 0))) {
              localAny = true;
              anyFound.store(1, std::memory_order_relaxed);
            }
            m.rowSource[ru] = rowSrc(idx);
          }
        };
        if (usePar) lf::detail::parallelFor((size_t)m.depth, 128, tokRange);
        else tokRange(0, (size_t)m.depth, 0);
      } else {
        auto tokRange = [&](size_t lo, size_t hi, size_t) {
          std::vector<uint8_t> wTok((size_t)seqLen), wDel((size_t)seqLen);
          bool localAny = anyFound.load(std::memory_order_relaxed) != 0;
          for (size_t ru = lo; ru < hi; ++ru) {
            const size_t idx = (size_t)order[ru];
            baseTokeniseExact(rowSeq(idx), (size_t)seqLen, wTok.data(), wDel.data());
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
        if (usePar) lf::detail::parallelFor((size_t)m.depth, 128, tokRange);
        else tokRange(0, (size_t)m.depth, 0);
      }
    } else {
      ChaiRow qr = chaiTokenise(chains[c].sequence, -1);
      m.depth = 1;
      if (m.width > 0) {
        m.tokens.reset(new uint8_t[(size_t)m.width]);
        m.deletions.reset(new uint8_t[(size_t)m.width]);
      }
      m.rowKey.assign(1, -1);
      m.rowSource.assign(1, (uint8_t)chaiSourceInt("query"));
      const int64_t rowLen = (int64_t)qr.tokens.size();
      uint8_t* tokBase = m.tokens.get();
      uint8_t* delBase = m.deletions.get();
      for (int k = 0; k < m.width; ++k) {
        const int64_t col = std::min((int64_t)b.residueIndex[tokenOf[c][k]] - 1, rowLen - 1);
        tokBase[(size_t)k] = col >= 0 ? (uint8_t)qr.tokens[(size_t)col] : (uint8_t)MSA_GAP;
        delBase[(size_t)k] = col >= 0 ? (uint8_t)qr.deletions[(size_t)col] : (uint8_t)0;
      }
    }
    dedupChain(c, intraPar);
  };

  if constexpr (!Flat) {
    if (alignedChains.size() >= 2 && totalTableRows >= 4096) {
      lf::detail::parallelFor(alignedChains.size(), 1, [&](size_t lo, size_t hi, size_t) {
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
    lf::detail::parallelFor(nChains, 1, [&](size_t lo, size_t hi, size_t) {
      for (size_t c = lo; c < hi; ++c) buildChainContext(c, false, Flat);
    });
  } else {
    for (size_t c = 0; c < nChains; ++c) buildChainContext(c, true, Flat);
  }
  if (!anyFound.load(std::memory_order_relaxed)) return false;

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

  // Unoptimized baseline profile + deletionMean (1-table STLF-prone tileCounts + <2-tile scalar deletion fallback).
  size_t totalProfWork = 0;
  for (size_t c = 0; c < nChains; ++c) totalProfWork += keptPerChain[c].size() * (size_t)contexts[c].width;
  constexpr int TILE = 64;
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
#if LF_CHAI_X86_AVX2
    const bool useAvx2 = !PureScalarOracle && chaiHasAvx2();
#endif
    lf::detail::parallelFor(tileTasks.size(), 1, [&](size_t tLo, size_t tHi, size_t) {
      uint8_t tileCounts[TILE][32];
      int64_t tileDel[TILE];
      for (size_t ti = tLo; ti < tHi; ++ti) {
        const size_t c = tileTasks[ti].chain;
        const int k0 = tileTasks[ti].k0;
        const int len = tileTasks[ti].len;
        const ChaiCompactContext& m = contexts[c];
        const uint8_t* tokBase = m.tokens.get();
        const uint8_t* delBase = m.deletions.get();
        const int* tokMap = tokenOf[c].data();
        const int* keptPtr = keptPerChain[c].data();
        const size_t nKeptSz = keptPerChain[c].size();
        const double nKept = (double)nKeptSz;
        const size_t w = (size_t)m.width;
        std::memset(tileCounts, 0, (size_t)len * 32);
        auto accumTokRow = [&](const uint8_t* tRow) {
          uint8_t (*tc)[32] = tileCounts;
          int kk = 0;
          for (; kk + 4 <= len; kk += 4, tc += 4) {
            ++tc[0][tRow[kk + 0]]; ++tc[1][tRow[kk + 1]];
            ++tc[2][tRow[kk + 2]]; ++tc[3][tRow[kk + 3]];
          }
          for (; kk < len; ++kk, ++tc) ++tc[0][tRow[kk]];
        };
#if LF_CHAI_X86_AVX2
        if (useAvx2 && len >= 32) {
          for (size_t ri = 0; ri < nKeptSz; ++ri)
            accumTokRow(tokBase + (size_t)keptPtr[ri] * w + (size_t)k0);
          chaiAccumDelTileAvx2(delBase, keptPtr, nKeptSz, w, k0, len, tileDel);
        } else
#endif
        {
          std::memset(tileDel, 0, (size_t)len * sizeof(int64_t));
          for (size_t ri = 0; ri < nKeptSz; ++ri) {
            const size_t off = (size_t)keptPtr[ri] * w + (size_t)k0;
            accumTokRow(tokBase + off);
            const uint8_t* dRow = delBase + off;
            for (int kk = 0; kk < len; ++kk) tileDel[kk] += (int64_t)dRow[kk];
          }
        }
        for (int kk = 0; kk < len; ++kk) {
          const uint8_t* col = tileCounts[kk];
          long total = 0;
          for (int q = 0; q < RESTYPES; ++q) total += (long)col[q];
          const int t = tokMap[k0 + kk];
          const double denom = (double)std::max(total, 1L);
          float* pDst = b.profile.data() + (size_t)t * RESTYPES;
          for (int q = 0; q < RESTYPES; ++q) pDst[q] = (float)((double)col[q] / denom);
          b.deletionMean[t] = (float)((double)tileDel[kk] / nKept);
        }
      }
    });
  } else {
    std::vector<uint8_t> counts;
    std::vector<int64_t> deletions;
    for (size_t c = 0; c < nChains; ++c) {
      const ChaiCompactContext& m = contexts[c];
      if (!m.width) continue;
      const uint8_t* tokBase = m.tokens.get();
      const uint8_t* delBase = m.deletions.get();
      const auto& kept = keptPerChain[c];
      const size_t w = (size_t)m.width;
      const double nKept = (double)kept.size();
      counts.assign(w * 32, 0);
      deletions.assign(w, 0);
      uint8_t* const cntBase = counts.data();
      int64_t* const delSumBase = deletions.data();
      for (int r : kept) {
        const size_t off = (size_t)r * w;
        const uint8_t* tRow = tokBase + off;
        const uint8_t* dRow = delBase + off;
        size_t k = 0;
        for (; k + 4 <= w; k += 4) {
          ++cntBase[(k + 0) * 32 + tRow[k + 0]];
          ++cntBase[(k + 1) * 32 + tRow[k + 1]];
          ++cntBase[(k + 2) * 32 + tRow[k + 2]];
          ++cntBase[(k + 3) * 32 + tRow[k + 3]];
          delSumBase[k + 0] += (int64_t)dRow[k + 0];
          delSumBase[k + 1] += (int64_t)dRow[k + 1];
          delSumBase[k + 2] += (int64_t)dRow[k + 2];
          delSumBase[k + 3] += (int64_t)dRow[k + 3];
        }
        for (; k < w; ++k) {
          ++cntBase[k * 32 + tRow[k]];
          delSumBase[k] += (int64_t)dRow[k];
        }
      }
      for (size_t k = 0; k < w; ++k) {
        const uint8_t* col = cntBase + k * 32;
        long total = 0;
        for (int q = 0; q < RESTYPES; ++q) total += (long)col[q];
        const int t = tokenOf[c][k];
        const double denom = (double)std::max(total, 1L);
        float* pDst = b.profile.data() + (size_t)t * RESTYPES;
        for (int q = 0; q < RESTYPES; ++q) pDst[q] = (float)((double)col[q] / denom);
        b.deletionMean[t] = (float)((double)delSumBase[k] / nKept);
      }
    }
  }
  for (int t = 0; t < tokens; ++t) {
    if (t >= (int)b.isLigand.size() || !b.isLigand[t] || !b.seqMask[t]) continue;
    for (int k = 0; k < RESTYPES; ++k) b.profile[(size_t)t * RESTYPES + k] = k == 20 ? 1.f : 0.f;
  }
  return true;
}

void verifyAllTokenisers(std::string_view row, size_t width, const char* label) {
  constexpr size_t GUARD = 16;
  const size_t alloc = width + 2 * GUARD;
  std::vector<uint8_t> refT(alloc, 0xA5), refD(alloc, 0x5A);
  refTokeniseExactBytes(row, width, refT.data() + GUARD, refD.data() + GUARD);

  auto checkFn = [&](auto&& fn, const char* sub) {
    std::vector<uint8_t> gotT(alloc, 0xA5), gotD(alloc, 0x5A);
    fn(row, width, gotT.data() + GUARD, gotD.data() + GUARD);
    if (gotT != refT || gotD != refD) {
      std::fprintf(stderr, "FAIL (%s / %s): width=%zu rowLen=%zu\n", label, sub, width, row.size());
      std::exit(1);
    }
    ++gChecks;
  };

  checkFn([](std::string_view r, size_t w, uint8_t* t, uint8_t* d) {
    lf::chai_detail::chaiTokeniseExactBytesScalar(r, w, t, d);
  }, "Scalar");
  checkFn([](std::string_view r, size_t w, uint8_t* t, uint8_t* d) {
    lf::chai_detail::chaiTokeniseExactBytes(r, w, t, d);
  }, "Dispatched");

#if LF_CHAI_X86_AVX2
  if (lf::chai_detail::chaiHasAvx2()) {
    checkFn([](std::string_view r, size_t w, uint8_t* t, uint8_t* d) {
      lf::chai_detail::chaiTokeniseExactBytesAvx2(r, w, t, d);
    }, "Avx2");
  }
#endif
#if LF_CHAI_MSA_AVX512
  if (lf::chai_detail::chaiHasAvx512BwMsa()) {
    checkFn([](std::string_view r, size_t w, uint8_t* t, uint8_t* d) {
      lf::chai_detail::chaiTokeniseExactBytesAvx512Bw(r, w, t, d);
    }, "Avx512Bw");
  }
  if (lf::chai_detail::chaiHasAvx512Vbmi2()) {
    checkFn([](std::string_view r, size_t w, uint8_t* t, uint8_t* d) {
      lf::chai_detail::chaiTokeniseExactBytesAvx512(r, w, t, d);
    }, "Avx512Vbmi2");
  }
#endif
}

void testTokeniseParity() {
  const std::initializer_list<size_t> kWidths = {0, 1, 15, 31, 32, 33, 63, 64, 65, 127, 128, 129, 512, 1024};

  // 1. Exhaustive ASCII bytes 0..255 across offsets straddling 8B, 32B, and 64B chunk boundaries.
  for (size_t off : {0UL, 1UL, 7UL, 8UL, 15UL, 16UL, 31UL, 32UL, 33UL, 63UL, 64UL, 65UL, 127UL, 128UL}) {
    for (int b = 0; b < 256; ++b) {
      std::string row(off, 'A');
      row.push_back((char)(unsigned char)b);
      row.append("ARNDCQEGHILKMFPSTWYV-BJOUXZacdefghiklmnpqrstvwy");
      for (size_t w : {0UL, 1UL, 15UL, 31UL, 32UL, 33UL, 63UL, 64UL, 65UL, off + 32UL, off + 64UL}) {
        verifyAllTokenisers(row, w, "ascii256");
      }
    }
  }

  // 2. Clean conserved, all-gap, dense insertions across 32B/64B boundaries, and >255 consecutive lowercase runs.
  std::mt19937_64 rng(20270102ULL);
  const std::string kAligned = "ARNDCQEGHILKMFPSTWYVBJOUXZ-";
  const std::string kLower = "abcdefghijklmnopqrstuvwxyz";
  for (size_t w : kWidths) {
    // 100% conserved 'A', all-gap '-', and mixed aligned
    verifyAllTokenisers(std::string(w, 'A'), w, "conserved_A");
    verifyAllTokenisers(std::string(w, '-'), w, "all_gap");
    verifyAllTokenisers("", w, "empty_row");

    // Alternating lowercase/uppercase straddling 32B and 64B boundaries
    std::string alt;
    alt.reserve(w * 2 + 16);
    for (size_t i = 0; i < w + 8; ++i) {
      alt.push_back(kLower[i % 26]);
      alt.push_back(kAligned[i % kAligned.size()]);
    }
    verifyAllTokenisers(alt, w, "alternating_ins");

    // Exact 254, 255, 256, 257, and 400 consecutive lowercase letters spanning multiple 64B chunks
    for (size_t runLen : {254UL, 255UL, 256UL, 257UL, 400UL}) {
      for (size_t lead : {0UL, 1UL, 31UL, 32UL, 63UL, 64UL, 65UL}) {
        std::string s(lead, 'R');
        s.append(runLen, 'g');
        s.append(w > lead ? (w - lead) : 8UL, 'W');
        s.append(runLen, 'z');  // trailing >255 lowercase run
        verifyAllTokenisers(s, w, "long_lower_saturation");
      }
    }
  }

  // 3. 1,500 randomized adversarial trials with junk bytes, boundary insertions, truncation, and padding.
  for (int trial = 0; trial < 1500; ++trial) {
    const size_t w = (trial < 140) ? (size_t)trial : (size_t)(rng() % 1050);
    const size_t rawLen = (size_t)(rng() % 1400);
    std::string row;
    row.reserve(rawLen);
    const int mode = trial % 5;
    for (size_t i = 0; i < rawLen; ++i) {
      if (mode == 0) {
        row.push_back(kAligned[rng() % kAligned.size()]);
      } else if (mode == 1) {
        row.push_back((rng() % 4 == 0) ? kLower[rng() % 26] : kAligned[rng() % kAligned.size()]);
      } else if (mode == 2) {
        // Dense lowercase blocks spanning 64B chunks
        row.push_back(((i / 48) % 3 != 0) ? kLower[rng() % 26] : kAligned[rng() % kAligned.size()]);
      } else if (mode == 3) {
        // Insertions specifically around 31/32/63/64/127/128 boundaries
        const size_t m = i & 63u;
        row.push_back((m == 0 || m == 31 || m == 32 || m == 63) ? 'm' : kAligned[rng() % kAligned.size()]);
      } else {
        // Full 0..255 byte alphabet mix
        const uint32_t r = (uint32_t)(rng() % 10);
        if (r < 5) row.push_back(kAligned[rng() % kAligned.size()]);
        else if (r < 8) row.push_back(kLower[rng() % 26]);
        else row.push_back((char)(unsigned char)(rng() & 0xFFu));
      }
    }
    verifyAllTokenisers(row, w, "random_fuzz");
  }
}

void testTileAccumulatorsParity() {
  std::mt19937_64 rng(987654321ULL);
  const std::initializer_list<size_t> kRowCounts = {
      0, 1, 2, 3, 4, 5, 7, 254, 255, 256, 257, 510, 511, 512, 4096, 16384};
  const std::initializer_list<int> kLengths = {
      1, 15, 31, 32, 33, 63, 64, 65, 127, 128, 129, 512, 1024};

  // 1. Direct deletion tile accumulation across all N and L (Scalar vs AVX2 vs AVX-512BW).
  for (int len : kLengths) {
    const int k0 = (len % 5);
    const size_t w = (size_t)(k0 + len + (len % 3));
    std::vector<uint8_t> delBuf(16400 * w);
    for (size_t i = 0; i < delBuf.size(); ++i) {
      // Heavy 255 saturation values to stress 255*255 = 65025 uint16 batch boundary
      delBuf[i] = ((i % 4) == 0) ? 255u : (uint8_t)(rng() & 0xFFu);
    }
    std::vector<int> perm(16384);
    for (size_t i = 0; i < perm.size(); ++i) perm[i] = (int)((i * 7 + 3) % 16395);

    for (size_t nKept : kRowCounts) {
      std::vector<int64_t> ref((size_t)len, -1), gotS((size_t)len, -2);
      refAccumDelTile(delBuf.data(), perm.data(), nKept, w, k0, len, ref.data());
      lf::chai_detail::chaiAccumDelTileScalar(delBuf.data(), perm.data(), nKept, w, k0, len, gotS.data());
      require(gotS == ref, "chaiAccumDelTileScalar parity");

#if LF_CHAI_X86_AVX2
      if (lf::chai_detail::chaiHasAvx2()) {
        std::vector<int64_t> gotA2((size_t)len, -3);
        lf::chai_detail::chaiAccumDelTileAvx2(delBuf.data(), perm.data(), nKept, w, k0, len, gotA2.data());
        require(gotA2 == ref, "chaiAccumDelTileAvx2 parity");
      }
#endif
#if LF_CHAI_MSA_AVX512
      if (lf::chai_detail::chaiHasAvx512BwMsa()) {
        std::vector<int64_t> gotA512((size_t)len, -4);
        lf::chai_detail::chaiAccumDelTileAvx512(delBuf.data(), perm.data(), nKept, w, k0, len, gotA512.data());
        require(gotA512 == ref, "chaiAccumDelTileAvx512 parity");
      }
#endif
    }
  }

  // 2. Direct 4-table uint8_t wrapping histogram across all N (verifying 255->0 wrap!) and tile lengths 1..64.
  for (int tileLen : {1, 2, 3, 4, 7, 15, 16, 31, 32, 33, 48, 63, 64}) {
    const int k0 = tileLen % 4;
    const size_t w = (size_t)(k0 + tileLen + 2);
    std::vector<uint8_t> tokBuf(16400 * w);
    for (size_t r = 0; r < 16400; ++r) {
      for (size_t k = 0; k < w; ++k) {
        // Col 0: 100% conserved token 0 (wraps every 256 rows!).
        // Col 1: all-gap token MSA_GAP (21).
        // Other cols: semi-conserved mix in [0, 21].
        if (k == (size_t)k0) tokBuf[r * w + k] = 0;
        else if (k == (size_t)(k0 + 1)) tokBuf[r * w + k] = (uint8_t)lf::MSA_GAP;
        else tokBuf[r * w + k] = (rng() % 4 != 0) ? (uint8_t)(k % 20) : (uint8_t)(rng() % 22);
      }
    }
    std::vector<int> kept(16384);
    for (size_t i = 0; i < kept.size(); ++i) kept[i] = (int)i;

    for (size_t nKept : kRowCounts) {
      alignas(64) uint8_t ref[64][32], tc0[64][32], tc1[64][32], tc2[64][32], tc3[64][32];
      refAccumTokTileMod256(tokBuf.data(), kept.data(), nKept, w, k0, tileLen, ref);
      require(ref[0][0] == (uint8_t)(nKept & 0xFFu), "oracle 255->0 wrap sanity");

      // Scalar reduction
      lf::chai_detail::chaiAccumTokTileMod256<64>(
          tokBuf.data(), kept.data(), nKept, w, k0, tileLen, tc0, tc1, tc2, tc3, false, false);
      require(std::memcmp(tc0, ref, (size_t)tileLen * 32) == 0, "chaiAccumTokTileMod256 scalar parity");

#if LF_CHAI_X86_AVX2
      if (lf::chai_detail::chaiHasAvx2()) {
        lf::chai_detail::chaiAccumTokTileMod256<64>(
            tokBuf.data(), kept.data(), nKept, w, k0, tileLen, tc0, tc1, tc2, tc3, false, true);
        require(std::memcmp(tc0, ref, (size_t)tileLen * 32) == 0, "chaiAccumTokTileMod256 AVX2 parity");
      }
#endif
#if LF_CHAI_MSA_AVX512
      if (lf::chai_detail::chaiHasAvx512BwMsa()) {
        lf::chai_detail::chaiAccumTokTileMod256<64>(
            tokBuf.data(), kept.data(), nKept, w, k0, tileLen, tc0, tc1, tc2, tc3, true, true);
        require(std::memcmp(tc0, ref, (size_t)tileLen * 32) == 0, "chaiAccumTokTileMod256 AVX-512BW parity");
      }
#endif
    }
  }
}

lf::Batch makeTestBatch(const std::vector<int>& chainWidths, int ligTokens = 0) {
  lf::Batch b;
  int total = 0;
  for (int w : chainWidths) total += w;
  total += ligTokens;
  b.tokens = total;
  b.asymId.reserve((size_t)total);
  b.residueIndex.reserve((size_t)total);
  b.isLigand.assign((size_t)total, 0);
  b.seqMask.assign((size_t)total, 1.0f);
  b.sequences = 1;
  b.msa.assign((size_t)total, 0);
  b.msaMask.assign((size_t)total, 1);
  b.deletionMatrix.assign((size_t)total, 0);
  b.profile.assign((size_t)total * (size_t)lf::RESTYPES, 0.0f);
  b.deletionMean.assign((size_t)total, 0.0f);
  for (size_t c = 0; c < chainWidths.size(); ++c) {
    for (int k = 0; k < chainWidths[c]; ++k) {
      b.asymId.push_back((int)c + 1);
      b.residueIndex.push_back(k + 1);
    }
  }
  for (int k = 0; k < ligTokens; ++k) {
    b.asymId.push_back((int)chainWidths.size() + 1);
    b.residueIndex.push_back(1);
    b.isLigand[(size_t)(total - ligTokens + k)] = 1;
  }
  return b;
}

std::string makeProteinSeq(int len, uint64_t seed) {
  std::mt19937_64 rng(seed);
  const char* kAa = "ARNDCQEGHILKMFPSTWYV";
  std::string s((size_t)len, 'A');
  for (int i = 0; i < len; ++i) s[(size_t)i] = kAa[rng() % 20];
  return s;
}

// Builds distinct rows (so deduplication keeps exact count N when desired) with conserved columns,
// all-gap rows, boundary insertions, >255 insertion runs, paired keys, and multi-source slots.
lf::ChaiFlatTable buildSyntheticFlatMsa(const std::string& query, size_t nRows, double insProb,
                                        bool conservedCol0, bool multiSource, int pairedCount, uint64_t seed) {
  lf::ChaiFlatTable tbl;
  if (nRows == 0) return tbl;
  std::mt19937_64 rng(seed);
  const char* kAa = "ARNDCQEGHILKMFPSTWYV-";
  const char* kLo = "arndcqeghilkmfpstwyv";
  tbl.rows.reserve(nRows);

  auto pushRow = [&](std::string seq, uint8_t srcSlot, int keyInt) {
    tbl.storage.push_back(std::move(seq));
    lf::ChaiFlatRow fr;
    fr.seq = tbl.storage.back();
    fr.sourceSlot = srcSlot;
    fr.keyInt = keyInt;
    tbl.rows.push_back(fr);
  };

  pushRow(query, 0, -1);  // row 0: query
  const size_t L = query.size();
  for (size_t r = 1; r < nRows; ++r) {
    std::string s;
    s.reserve(L + 24);
    if (r == 2 && L >= 4) {
      // Adversarial all-gap row
      s.assign(L, '-');
    } else {
      for (size_t k = 0; k < L; ++k) {
        if (conservedCol0 && k == 0) {
          // 255 -> 0 wrap verification: conserved 'A' except every 257th row
          s.push_back((r % 257 == 0) ? 'R' : query[0]);
        } else {
          s.push_back(((rng() % 4) == 0) ? kAa[rng() % 21] : query[k]);
        }
        if (insProb > 0.0 && (rng() % 1000) < (uint64_t)(insProb * 1000.0)) {
          const size_t nIns = (r == 3 && k == L / 2) ? 275UL : (size_t)(1 + (rng() % 3));
          for (size_t j = 0; j < nIns; ++j) s.push_back(kLo[rng() % 20]);
        }
      }
      // Stamp deterministic base-20 row signature when L >= 5 so kept count exercises exact high row depths
      if (L >= 5) {
        size_t v = r;
        for (size_t pos = 1; pos <= 4; ++pos, v /= 20) {
          if (insProb == 0.0) s[pos] = kAa[v % 20];
        }
      }
    }
    const uint8_t srcSlot = multiSource ? (uint8_t)(1 + (r % 4)) : (uint8_t)1;
    const int keyInt = ((int)r <= pairedCount) ? (int)r : -1;
    pushRow(std::move(s), srcSlot, keyInt);
  }
  return tbl;
}

std::vector<lf::ChaiTableRow> flatToTableRows(const lf::ChaiFlatTable& ft) {
  static constexpr const char* kSlotNames[6] = {
      "query", "uniref90", "bfd_uniref_hits", "mgnify_hits", "exo", "pdb_hits"};
  std::vector<lf::ChaiTableRow> out;
  out.reserve(ft.rows.size());
  for (const auto& r : ft.rows) {
    out.push_back({std::string(r.seq), kSlotNames[r.sourceSlot],
                   r.keyInt < 0 ? std::string() : std::to_string(r.keyInt)});
  }
  return out;
}

void verifyEndToEndCase(const std::vector<int>& widths, int ligTokens,
                        const std::vector<lf::ChaiFlatTable>& flatTables,
                        bool alsoTestNonFlat, const char* label) {
  std::vector<lf::ChaiChain> chains;
  chains.reserve(widths.size());
  for (size_t c = 0; c < widths.size(); ++c) {
    const std::string q = (!flatTables[c].rows.empty())
                              ? std::string(flatTables[c].rows[0].seq)
                              : makeProteinSeq(widths[c], 700 + c);
    chains.push_back({q, "protein"});
  }

  lf::Batch bOpt = makeTestBatch(widths, ligTokens);
  lf::Batch bRef = bOpt;
  const bool okOpt = lf::applyChaiMsaFlat(bOpt, chains, flatTables, true);
  const bool okRef = baselineApplyChaiMsaImpl<true, true>(bRef, chains, flatTables, true);
  require(okOpt == okRef, label);
  requireBatchesBitExact(bOpt, bRef, label);

  if (alsoTestNonFlat) {
    std::vector<std::vector<lf::ChaiTableRow>> strTables;
    strTables.reserve(flatTables.size());
    for (const auto& ft : flatTables) strTables.push_back(flatToTableRows(ft));

    lf::Batch bStrOpt = makeTestBatch(widths, ligTokens);
    lf::Batch bStrRef = bStrOpt;
    const bool okSO = lf::applyChaiMsa(bStrOpt, chains, strTables, true);
    const bool okSR = baselineApplyChaiMsaImpl<false, true>(bStrRef, chains, strTables, true);
    require(okSO == okSR, label);
    requireBatchesBitExact(bStrOpt, bStrRef, label);
  }
}

void testEndToEndParity() {
  // 1. Sweep row counts N across all wrap & 255-batch boundaries (both <2 tiles L=48 and >=2 tiles L=129).
  const std::initializer_list<size_t> kRowCounts = {
      0, 1, 2, 3, 4, 5, 7, 254, 255, 256, 257, 510, 511, 512, 4096, 16384};
  for (int L : {48, 129}) {
    const std::string q = makeProteinSeq(L, (uint64_t)(1000 + L));
    for (size_t N : kRowCounts) {
      std::vector<lf::ChaiFlatTable> tbls;
      tbls.push_back(buildSyntheticFlatMsa(q, N, (N <= 512 ? 0.08 : 0.03), true, true, 0, 2000 + N));
      verifyEndToEndCase({L}, 2, tbls, N <= 512, "sweep_N_end_to_end");
    }
  }

  // 2. Sweep chain lengths L across all SIMD & tile boundaries (at N=257 to force uint8 wrap + 255-batch flush!).
  const std::initializer_list<int> kLengths = {
      1, 15, 31, 32, 33, 63, 64, 65, 127, 128, 129, 512, 1024};
  for (int L : kLengths) {
    const std::string q = makeProteinSeq(L, (uint64_t)(3000 + L));
    std::vector<lf::ChaiFlatTable> tbls;
    tbls.push_back(buildSyntheticFlatMsa(q, 257, 0.06, true, true, 0, (uint64_t)(4000 + L)));
    verifyEndToEndCase({L}, 1, tbls, L <= 129, "sweep_L_end_to_end");
  }

  // 3. Multi-chain paired + unpaired blocks + multi-source + unaligned chain + ligand + non-identity residueIndex.
  {
    const std::string qA = makeProteinSeq(65, 5001);
    const std::string qB = makeProteinSeq(33, 5002);
    const std::string qC = makeProteinSeq(15, 5003);  // unaligned protein chain (empty table)
    std::vector<lf::ChaiFlatTable> tbls;
    tbls.push_back(buildSyntheticFlatMsa(qA, 300, 0.07, true, true, 120, 6001));
    tbls.push_back(buildSyntheticFlatMsa(qB, 260, 0.10, true, true, 120, 6002));
    tbls.emplace_back();  // chain C has no MSA rows
    verifyEndToEndCase({65, 33, 15}, 3, tbls, true, "multichain_paired_unpaired_multisource");

    // Also test non-identity residueIndex (gapped numbering + out-of-range col clamping)
    lf::Batch bOpt = makeTestBatch({65, 33, 15}, 2);
    for (int i = 0; i < 65; ++i) bOpt.residueIndex[(size_t)i] = (i % 7 == 0) ? 0 : (i * 2 + 1);
    lf::Batch bRef = bOpt;
    const std::vector<lf::ChaiChain> chains = {{qA, "protein"}, {qB, "protein"}, {qC, "protein"}};
    require(lf::applyChaiMsaFlat(bOpt, chains, tbls, true) ==
                baselineApplyChaiMsaImpl<true, true>(bRef, chains, tbls, true),
            "non_identity_residueIndex_ret");
    requireBatchesBitExact(bOpt, bRef, "non_identity_residueIndex_parity");
  }
}

template <typename FnBase, typename FnOpt>
void runAbba7(const char* label, FnBase&& fnBase, FnOpt&& fnOpt) {
  uint64_t hBase = fnBase();
  uint64_t hOpt = fnOpt();
  require(hBase == hOpt, label);

  constexpr int ROUNDS = 7;
  std::vector<double> baseSamples, optSamples;
  baseSamples.reserve(ROUNDS);
  optSamples.reserve(ROUNDS);
  for (int r = 0; r < ROUNDS; ++r) {
    auto t0 = Clock::now();
    const uint64_t ha1 = fnBase();
    auto t1 = Clock::now();
    const uint64_t hb1 = fnOpt();
    auto t2 = Clock::now();
    const uint64_t hb2 = fnOpt();
    auto t3 = Clock::now();
    const uint64_t ha2 = fnBase();
    auto t4 = Clock::now();
    require(ha1 == hBase && ha2 == hBase && hb1 == hBase && hb2 == hBase, label);
    const double aMs = 0.5 * (std::chrono::duration<double, std::milli>(t1 - t0).count() +
                              std::chrono::duration<double, std::milli>(t4 - t3).count());
    const double bMs = 0.5 * (std::chrono::duration<double, std::milli>(t2 - t1).count() +
                              std::chrono::duration<double, std::milli>(t3 - t2).count());
    baseSamples.push_back(aMs);
    optSamples.push_back(bMs);
  }
  std::sort(baseSamples.begin(), baseSamples.end());
  std::sort(optSamples.begin(), optSamples.end());
  const double medBase = baseSamples[ROUNDS / 2];
  const double medOpt = optSamples[ROUNDS / 2];
  std::printf("%-42s base=%8.3f ms  opt=%8.3f ms  speedup=%5.2fx  hash=%016llx\n",
              label, medBase, medOpt, medBase / medOpt, (unsigned long long)hOpt);
}

void runBenchmarks() {
  std::printf("\n=== 7-ROUND INTERLEAVED ABBA BENCHMARKS (0-ULP VERIFIED) ===\n");
  std::printf("SIMD capabilities: AVX2=%d  AVX512BW=%d  AVX512VBMI2=%d  LF_CHAI_MSA_AVX512=%d\n",
              (int)lf::detail::hasAvx2Popcnt(),
              (int)lf::detail::hasAvx512Bw(),
              (int)lf::detail::hasAvx512Vbmi2(),
              (int)LF_CHAI_MSA_AVX512);

  // Microbenchmark 1: Tokenisation (4096 x 512, clean & 5% insertions)
  {
    const std::string q512 = makeProteinSeq(512, 8101);
    const auto tblClean = buildSyntheticFlatMsa(q512, 4096, 0.0, false, false, 0, 8102);
    const auto tblIns05 = buildSyntheticFlatMsa(q512, 4096, 0.05, false, false, 0, 8103);
    std::vector<uint8_t> tok(512), del(512);

    auto benchTok = [&](const char* name, const lf::ChaiFlatTable& tbl) {
      runAbba7(
          name,
          [&]() -> uint64_t {
            uint64_t acc = 0;
            for (const auto& r : tbl.rows) {
#if LF_CHAI_X86_AVX2
              if (lf::chai_detail::chaiHasAvx2())
                lf::chai_detail::chaiTokeniseExactBytesAvx2(r.seq, 512, tok.data(), del.data());
              else
#endif
                lf::chai_detail::chaiTokeniseExactBytesScalar(r.seq, 512, tok.data(), del.data());
              acc += tok[0] + tok[511] + del[0] + del[256];
            }
            return acc;
          },
          [&]() -> uint64_t {
            uint64_t acc = 0;
            for (const auto& r : tbl.rows) {
              lf::chai_detail::chaiTokeniseExactBytes(r.seq, 512, tok.data(), del.data());
              acc += tok[0] + tok[511] + del[0] + del[256];
            }
            return acc;
          });
    };
    benchTok("tokeniseExact clean (4096x512)", tblClean);
    benchTok("tokeniseExact 5% ins (4096x512)", tblIns05);
  }

  // Microbenchmark 2: Deletion Tile Accumulation (16384 x 512, AVX2 vs AVX-512BW)
  {
    constexpr size_t N = 16384, W = 512;
    std::vector<uint8_t> delBuf(N * W);
    std::mt19937_64 rng(8200);
    for (size_t i = 0; i < N * W; ++i) delBuf[i] = (uint8_t)(rng() & 31u);
    std::vector<int> kept(N);
    for (size_t i = 0; i < N; ++i) kept[i] = (int)i;
    int64_t tileDel[64];

    runAbba7(
        "accumDelTile (16384x512, AVX2 vs AVX512)",
        [&]() -> uint64_t {
          uint64_t h = 0xcbf29ce484222325ULL;
          for (int k0 = 0; k0 < (int)W; k0 += 64) {
#if LF_CHAI_X86_AVX2
            if (lf::chai_detail::chaiHasAvx2())
              lf::chai_detail::chaiAccumDelTileAvx2(delBuf.data(), kept.data(), N, W, k0, 64, tileDel);
            else
#endif
              lf::chai_detail::chaiAccumDelTileScalar(delBuf.data(), kept.data(), N, W, k0, 64, tileDel);
            h = fnv1a(h, tileDel, sizeof(tileDel));
          }
          return h;
        },
        [&]() -> uint64_t {
          uint64_t h = 0xcbf29ce484222325ULL;
          for (int k0 = 0; k0 < (int)W; k0 += 64) {
#if LF_CHAI_MSA_AVX512
            if (lf::chai_detail::chaiHasAvx512BwMsa())
              lf::chai_detail::chaiAccumDelTileAvx512(delBuf.data(), kept.data(), N, W, k0, 64, tileDel);
            else
#endif
              lf::chai_detail::chaiAccumDelTileScalar(delBuf.data(), kept.data(), N, W, k0, 64, tileDel);
            h = fnv1a(h, tileDel, sizeof(tileDel));
          }
          return h;
        });
  }

  // Microbenchmark 3: Profile + Deletion Tile Kernel on N=16384, L=48 (<2-tile case!)
  {
    constexpr size_t N = 16384, W = 48;
    std::vector<uint8_t> tokBuf(N * W), delBuf(N * W);
    std::mt19937_64 rng(8201);
    for (size_t i = 0; i < N * W; ++i) {
      tokBuf[i] = (rng() % 8 == 0) ? (uint8_t)(rng() % 22) : (uint8_t)((i % W) % 20);
      delBuf[i] = (uint8_t)(rng() & 15u);
    }
    std::vector<int> kept(N);
    for (size_t i = 0; i < N; ++i) kept[i] = (int)i;

    runAbba7(
        "prof+del kernel <2-tile (16384x48)",
        [&]() -> uint64_t {
          std::vector<uint8_t> counts(W * 32, 0);
          std::vector<int64_t> dels(W, 0);
          for (int r : kept) {
            const size_t off = (size_t)r * W;
            const uint8_t* tRow = tokBuf.data() + off;
            const uint8_t* dRow = delBuf.data() + off;
            size_t k = 0;
            for (; k + 4 <= W; k += 4) {
              ++counts[(k + 0) * 32 + tRow[k + 0]];
              ++counts[(k + 1) * 32 + tRow[k + 1]];
              ++counts[(k + 2) * 32 + tRow[k + 2]];
              ++counts[(k + 3) * 32 + tRow[k + 3]];
              dels[k + 0] += (int64_t)dRow[k + 0];
              dels[k + 1] += (int64_t)dRow[k + 1];
              dels[k + 2] += (int64_t)dRow[k + 2];
              dels[k + 3] += (int64_t)dRow[k + 3];
            }
            for (; k < W; ++k) {
              ++counts[k * 32 + tRow[k]];
              dels[k] += (int64_t)dRow[k];
            }
          }
          uint64_t h = fnv1a(0xcbf29ce484222325ULL, counts.data(), counts.size());
          return fnv1a(h, dels.data(), dels.size() * sizeof(int64_t));
        },
        [&]() -> uint64_t {
          alignas(64) uint8_t tc0[64][32], tc1[64][32], tc2[64][32], tc3[64][32];
          int64_t tileDel[64];
          lf::chai_detail::chaiAccumTokTileMod256<64>(
              tokBuf.data(), kept.data(), N, W, 0, (int)W, tc0, tc1, tc2, tc3,
              lf::detail::hasAvx512Bw(), lf::detail::hasAvx2Popcnt());
#if LF_CHAI_MSA_AVX512
          if (lf::chai_detail::chaiHasAvx512BwMsa())
            lf::chai_detail::chaiAccumDelTileAvx512(delBuf.data(), kept.data(), N, W, 0, (int)W, tileDel);
          else
#endif
            lf::chai_detail::chaiAccumDelTileScalar(delBuf.data(), kept.data(), N, W, 0, (int)W, tileDel);
          uint64_t h = fnv1a(0xcbf29ce484222325ULL, &tc0[0][0], W * 32);
          return fnv1a(h, tileDel, W * sizeof(int64_t));
        });
  }

  // Microbenchmark 4: Parallel Profile + Deletion Tiles on N=16384, L=384 (6 tiles across threads)
  {
    constexpr size_t N = 16384, W = 384;
    std::vector<uint8_t> tokBuf(N * W), delBuf(N * W);
    std::mt19937_64 rng(8202);
    for (size_t i = 0; i < N * W; ++i) {
      tokBuf[i] = (rng() % 10 == 0) ? (uint8_t)(rng() % 22) : (uint8_t)((i % W) % 20);
      delBuf[i] = (uint8_t)(rng() & 15u);
    }
    std::vector<int> kept(N);
    for (size_t i = 0; i < N; ++i) kept[i] = (int)i;
    std::vector<uint8_t> outHistBase(W * 32), outHistOpt(W * 32);
    std::vector<int64_t> outDelBase(W), outDelOpt(W);

    runAbba7(
        "prof+del parallel >=2-tile (16384x384)",
        [&]() -> uint64_t {
          lf::detail::parallelFor(W / 64, 1, [&](size_t tLo, size_t tHi, size_t) {
            uint8_t tileCounts[64][32];
            int64_t tileDel[64];
            for (size_t ti = tLo; ti < tHi; ++ti) {
              const int k0 = (int)(ti * 64);
              std::memset(tileCounts, 0, sizeof(tileCounts));
              for (size_t ri = 0; ri < N; ++ri) {
                const uint8_t* tRow = tokBuf.data() + (size_t)kept[ri] * W + (size_t)k0;
                for (int kk = 0; kk < 64; kk += 4) {
                  ++tileCounts[kk + 0][tRow[kk + 0]];
                  ++tileCounts[kk + 1][tRow[kk + 1]];
                  ++tileCounts[kk + 2][tRow[kk + 2]];
                  ++tileCounts[kk + 3][tRow[kk + 3]];
                }
              }
#if LF_CHAI_X86_AVX2
              if (lf::chai_detail::chaiHasAvx2())
                lf::chai_detail::chaiAccumDelTileAvx2(delBuf.data(), kept.data(), N, W, k0, 64, tileDel);
              else
#endif
                lf::chai_detail::chaiAccumDelTileScalar(delBuf.data(), kept.data(), N, W, k0, 64, tileDel);
              std::memcpy(outHistBase.data() + (size_t)k0 * 32, tileCounts, sizeof(tileCounts));
              std::memcpy(outDelBase.data() + (size_t)k0, tileDel, sizeof(tileDel));
            }
          });
          uint64_t h = fnv1a(0xcbf29ce484222325ULL, outHistBase.data(), outHistBase.size());
          return fnv1a(h, outDelBase.data(), outDelBase.size() * sizeof(int64_t));
        },
        [&]() -> uint64_t {
          lf::detail::parallelFor(W / 64, 1, [&](size_t tLo, size_t tHi, size_t) {
            alignas(64) uint8_t tc0[64][32], tc1[64][32], tc2[64][32], tc3[64][32];
            int64_t tileDel[64];
            for (size_t ti = tLo; ti < tHi; ++ti) {
              const int k0 = (int)(ti * 64);
              lf::chai_detail::chaiAccumTokTileMod256<64>(
                  tokBuf.data(), kept.data(), N, W, k0, 64, tc0, tc1, tc2, tc3,
                  lf::detail::hasAvx512Bw(), lf::detail::hasAvx2Popcnt());
#if LF_CHAI_MSA_AVX512
              if (lf::chai_detail::chaiHasAvx512BwMsa())
                lf::chai_detail::chaiAccumDelTileAvx512(delBuf.data(), kept.data(), N, W, k0, 64, tileDel);
              else
#endif
                lf::chai_detail::chaiAccumDelTileScalar(delBuf.data(), kept.data(), N, W, k0, 64, tileDel);
              std::memcpy(outHistOpt.data() + (size_t)k0 * 32, tc0, sizeof(tc0));
              std::memcpy(outDelOpt.data() + (size_t)k0, tileDel, sizeof(tileDel));
            }
          });
          uint64_t h = fnv1a(0xcbf29ce484222325ULL, outHistOpt.data(), outHistOpt.size());
          return fnv1a(h, outDelOpt.data(), outDelOpt.size() * sizeof(int64_t));
        });
  }

  // End-to-End Benchmark Cases: (N=4096, L=512), (N=16384, L=384), and (N=16384, L=48 <2-tile)
  struct Case {
    const char* name;
    size_t nRows;
    int width;
  };
  const Case cases[] = {
      {"applyChaiMsaFlat e2e (4096x512)", 4096, 512},
      {"applyChaiMsaFlat e2e (16384x384)", 16384, 384},
      {"applyChaiMsaFlat e2e <2-tile (16384x48)", 16384, 48},
  };
  for (size_t ci = 0; ci < sizeof(cases) / sizeof(cases[0]); ++ci) {
    const auto& c = cases[ci];
    const std::string q = makeProteinSeq(c.width, 9000 + ci);
    std::vector<lf::ChaiFlatTable> tbls;
    tbls.push_back(buildSyntheticFlatMsa(q, c.nRows, 0.04, true, false, 0, 9100 + ci));
    const std::vector<lf::ChaiChain> chains = {{q, "protein"}};
    const lf::Batch tmpl = makeTestBatch({c.width}, 2);

    // Pre-verify full 0-ULP bit-exactness across every Batch tensor before timing.
    uint64_t fullHash = 0;
    {
      lf::Batch bBase = tmpl, bOpt = tmpl;
      require(baselineApplyChaiMsaImpl<true, false>(bBase, chains, tbls, true), c.name);
      require(lf::applyChaiMsaFlat(bOpt, chains, tbls, true), c.name);
      requireBatchesBitExact(bOpt, bBase, c.name);
      fullHash = hashBatch(bOpt);
      require(fullHash == hashBatch(bBase), c.name);
    }

    auto quickSig = [&](const lf::Batch& b) -> uint64_t {
      uint32_t p0 = 0, pLast = 0, d0 = 0, dLast = 0;
      std::memcpy(&p0, &b.profile[0], 4);
      std::memcpy(&pLast, &b.profile[(size_t)(c.width - 1) * lf::RESTYPES], 4);
      std::memcpy(&d0, &b.deletionMean[0], 4);
      std::memcpy(&dLast, &b.deletionMean[(size_t)(c.width - 1)], 4);
      return fullHash ^ ((uint64_t)p0 << 32) ^ pLast ^ ((uint64_t)d0 << 16) ^ dLast ^ (uint64_t)b.sequences;
    };

    lf::Batch bWorkBase = tmpl, bWorkOpt = tmpl;
    runAbba7(
        c.name,
        [&]() -> uint64_t {
          (void)baselineApplyChaiMsaImpl<true, false>(bWorkBase, chains, tbls, true);
          return quickSig(bWorkBase);
        },
        [&]() -> uint64_t {
          (void)lf::applyChaiMsaFlat(bWorkOpt, chains, tbls, true);
          return quickSig(bWorkOpt);
        });
  }
}

}  // namespace

int main(int argc, char** argv) {
  bool bench = false;
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--bench") == 0) bench = true;
  }

  testTokeniseParity();
  std::printf("Tokenise parity (Scalar vs AVX2 vs AVX-512BW vs AVX-512VBMI2, ASCII 0..255, >255 runs): OK\n");

  testTileAccumulatorsParity();
  std::printf("Tile accumulators parity (4-table mod-256 wrap + uint16->uint32->int64 deletions): OK\n");

  testEndToEndParity();
  std::printf("End-to-end applyChaiMsa / applyChaiMsaFlat 0-ULP parity (%d checks): OK\n", gChecks);

  if (bench) {
    runBenchmarks();
  }
  std::printf("chai_msa_avx512_perf_parity_test: OK\n");
  return 0;
}
