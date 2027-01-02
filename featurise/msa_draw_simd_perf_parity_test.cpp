// Standalone bit-exact parity test and benchmark for the run-time-dispatched AVX2 paths of featurise/msa_draw.h
// (unpackPackedSpan, unpackedSpanHasResidue, and unpackMsaRow / unpackSlotRow / msaChainOccupancy over them).
//
// Compile & run:
//   g++ -std=c++17 -O3 -ffp-contract=off -frounding-math -Wall -Wextra -Werror -D_USE_MATH_DEFINES -I . featurise/msa_draw_simd_perf_parity_test.cpp -o msa_draw_simd_perf_parity_test
//   ./msa_draw_simd_perf_parity_test             # parity, in all four rounding modes
//   ./msa_draw_simd_perf_parity_test --bench     # and the timings against the scalar code they replaced
//
// The expected values come from this file's own per-cell references, not from the header's scalar functions, and every
// buffer is a heap block of exactly the cells it holds, so AddressSanitizer sees a read or store one element past it.
#include <algorithm>
#include <cfenv>
#include <cfloat>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

#include "featurise/msa_draw.h"

namespace {

namespace dt = lf::msa_draw_detail;

long long gChecks = 0;

void check(bool ok, const std::string& msg) {
  ++gChecks;
  if (!ok) {
    std::fprintf(stderr, "FAIL: %s\n", msg.c_str());
    std::exit(1);
  }
}

bool avx2Here() {
#if LF_MSA_DRAW_X86_AVX2
  return dt::hasAvx2();
#else
  return false;
#endif
}

// the implementations under test: the scalar one always, AVX2 where it is compiled in and the CPU has it
std::vector<bool> paths() {
  if (avx2Here()) return {false, true};
  return {false};
}

template <class T>
bool sameBits(const std::vector<T>& a, const std::vector<T>& b) {
  return a.size() == b.size() && (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(T)) == 0);
}

struct Rng {
  uint64_t s;
  uint32_t next() {
    s = s * 6364136223846793005ULL + 1442695040888963407ULL;
    return (uint32_t)(s >> 32);
  }
};

float fromBits(uint32_t u) {
  float f;
  std::memcpy(&f, &u, sizeof f);
  return f;
}

int32_t asWord(uint32_t u) {
  int32_t v;
  std::memcpy(&v, &u, sizeof v);
  return v;
}

enum PairedMode { kNoPaired, kPairedBits, kPairedZero };
const PairedMode kModes[] = {kNoPaired, kPairedBits, kPairedZero};

struct Cells {
  std::vector<int> codes, paired;
  std::vector<float> deletion, mask;
  // poisoned, so a cell never written is seen
  explicit Cells(size_t n) : codes(n, 0x5a5a5a5a), paired(n, 0x5a5a5a5a), deletion(n, -7.5f), mask(n, -7.5f) {}
};

bool sameCells(const Cells& a, const Cells& b) {
  return sameBits(a.codes, b.codes) && sameBits(a.deletion, b.deletion) && sameBits(a.mask, b.mask) &&
         sameBits(a.paired, b.paired);
}

// one cell by unsigned arithmetic on its bytes
void refCell(int32_t word, bool bits, Cells& out, size_t k) {
  const uint32_t u = (uint32_t)word;
  const int code = (int)(u % 256u);
  out.codes[k] = code >= 128 ? code - 256 : code;
  out.deletion[k] = (float)(int)(u / 256u % 256u);
  out.mask[k] = (u & 0x10000u) ? 1.0f : 0.0f;
  out.paired[k] = (bits && (u & 0x20000u)) ? 1 : 0;
}

Cells refUnpack(const std::vector<int32_t>& p, PairedMode mode) {
  Cells want(p.size());
  for (size_t k = 0; k < p.size(); ++k) refCell(p[k], mode == kPairedBits, want, k);
  if (mode == kNoPaired) want.paired.assign(p.size(), 0x5a5a5a5a);   // left alone
  return want;
}

void checkUnpack(const std::vector<int32_t>& p, const char* what) {
  for (PairedMode mode : kModes) {
    const Cells want = refUnpack(p, mode);
    for (bool simd : paths()) {
      Cells got(p.size());
      dt::unpackPackedSpan(p.data(), p.size(), got.codes.data(), got.deletion.data(), got.mask.data(),
                           mode == kNoPaired ? nullptr : got.paired.data(), mode == kPairedZero, simd);
      check(sameCells(got, want), std::string(what) + (simd ? " avx2" : " scalar") + " mode " + std::to_string(mode) +
                                      " cnt " + std::to_string(p.size()));
    }
  }
}

// every value of the 18 bits a cell uses, under several fillings of the 14 it does not (bit 31 set in three of them)
void testUnpackExhaustive() {
  const uint32_t low = 1u << 18;
  const uint32_t highs[] = {0u, 0x80000000u, 0xfffc0000u, 0x7ffc0000u};
  std::vector<int32_t> p(low);
  for (uint32_t h : highs) {
    for (uint32_t u = 0; u < low; ++u) p[u] = asWord(u | h);
    checkUnpack(p, "exhaustive");
  }
  for (uint32_t u = 0; u < low; ++u) p[u] = asWord(u | (lf::msaMix32(u + 1u) & 0x7ffc0000u) | ((u & 1u) << 31));
  checkUnpack(p, "exhaustive, mixed high bits");
}

std::vector<size_t> spanLengths() {
  std::vector<size_t> v;
  for (size_t n = 0; n <= 65; ++n) v.push_back(n);
  v.insert(v.end(), {1023, 1024, 1025});
  return v;
}

void testUnpackLengths() {
  Rng rng{0x5eed};
  for (size_t n : spanLengths()) {
    for (int rep = 0; rep < 4; ++rep) {
      std::vector<int32_t> p(n);
      for (int32_t& v : p) v = asWord(rng.next());
      checkUnpack(p, "length");
    }
  }
}

// A span inside a longer row, at every alignment: the cells on either side stay as they were.
void testUnpackNeighbours() {
  Rng rng{0xa11};
  const size_t total = 96;
  std::vector<int32_t> p(total);
  for (int32_t& v : p) v = asWord(rng.next());
  for (size_t beg = 0; beg < 16; ++beg) {
    for (size_t cnt = 0; cnt <= 65; ++cnt) {
      for (PairedMode mode : kModes) {
        Cells want(total);
        for (size_t k = beg; k < beg + cnt; ++k) {
          refCell(p[k], mode == kPairedBits, want, k);
          if (mode == kNoPaired) want.paired[k] = 0x5a5a5a5a;
        }
        for (bool simd : paths()) {
          Cells got(total);
          dt::unpackPackedSpan(p.data() + beg, cnt, got.codes.data() + beg, got.deletion.data() + beg,
                               got.mask.data() + beg, mode == kNoPaired ? nullptr : got.paired.data() + beg,
                               mode == kPairedZero, simd);
          check(sameCells(got, want), "span inside a row, beg " + std::to_string(beg) + " cnt " + std::to_string(cnt));
        }
      }
    }
  }
}

bool refLive(int32_t code, float mask) {
  // mask > 0 by its bits: sign clear, not zero, not past +INF
  uint32_t u;
  std::memcpy(&u, &mask, sizeof u);
  return u != 0u && u <= 0x7f800000u && code != 21 && code != 31;
}

bool hasResidue(bool simd, const std::vector<int32_t>& c, const std::vector<float>& m) {
#if LF_MSA_DRAW_X86_AVX2
  if (simd) return dt::unpackedSpanHasResidueAvx2(c.data(), m.data(), c.size());
#else
  (void)simd;
#endif
  return dt::unpackedSpanHasResidueScalar(c.data(), m.data(), c.size());
}

void testUnpackedHasResidue() {
  const float inf = std::numeric_limits<float>::infinity();
  const float offMasks[] = {std::numeric_limits<float>::quiet_NaN(), fromBits(0xffc00000u), -0.0f, 0.0f,
                            -FLT_TRUE_MIN, -inf, -1.0f, -FLT_MAX};
  const float onMasks[] = {FLT_TRUE_MIN, FLT_MIN, 1.0f, FLT_MAX, inf};
  // 277 and -235 hold 21 in their low byte, and 287 holds 31: an unpacked code is compared whole
  const int32_t codes[] = {-128, -1, 0, 20, 21, 22, 30, 31, 32, 277, 287, -235, INT32_MIN, INT32_MAX};
  const size_t nOff = sizeof offMasks / sizeof *offMasks, nCodes = sizeof codes / sizeof *codes;

  for (size_t n = 0; n <= 65; ++n) {
    std::vector<int32_t> c(n);
    std::vector<float> m(n);
    // no residue anywhere: a masked-off cell under any code, or a gap code under a mask that is on
    for (size_t k = 0; k < n; ++k) {
      if (k % 3 == 2) {
        c[k] = (k & 1) ? 21 : 31;
        m[k] = onMasks[k % 5];
      } else {
        c[k] = codes[k % nCodes];
        m[k] = offMasks[k % nOff];
      }
      check(!refLive(c[k], m[k]), "background cell is off");
    }
    for (bool simd : paths()) check(!hasResidue(simd, c, m), "all off, len " + std::to_string(n));

    // one cell of every mask and code at every offset
    for (size_t at = 0; at < n; ++at) {
      const int32_t c0 = c[at];
      const float m0 = m[at];
      for (int32_t code : codes) {
        for (int on = 0; on < 2; ++on) {
          for (float mask : on ? std::vector<float>(onMasks, onMasks + 5) : std::vector<float>(offMasks, offMasks + nOff)) {
            c[at] = code;
            m[at] = mask;
            const bool want = on && code != 21 && code != 31;
            check(refLive(code, mask) == want, "reference cell");
            for (bool simd : paths())
              check(hasResidue(simd, c, m) == want, std::string(simd ? "avx2" : "scalar") + " cell at " +
                                                        std::to_string(at) + " of " + std::to_string(n) + " code " +
                                                        std::to_string(code));
          }
        }
      }
      c[at] = c0;
      m[at] = m0;
    }
  }
}

struct Pool {
  int rows;
  size_t n;
  std::vector<int32_t> packed, codes;
  std::vector<float> deletion, mask;
  Pool(int r, size_t cols) : rows(r), n(cols), packed((size_t)r * cols), codes(packed.size()),
                             deletion(packed.size()), mask(packed.size()) {}
  void set(size_t at, int code, int del, int on, int pairedBit) {
    packed[at] = (code & 0xff) | (del << 8) | (on << 16) | (pairedBit << 17);
    codes[at] = code;
    deletion[at] = (float)del;
    mask[at] = (float)on;
  }
  lf::MsaPoolView packedView() const { return {packed.data(), nullptr, nullptr, nullptr}; }
  lf::MsaPoolView entriesView() const { return {nullptr, codes.data(), deletion.data(), mask.data()}; }
};

// The public functions over rows cut into chains of every length 1..40, and one that comes back in a second span.
void testPublicFunctions() {
  Rng rng{0xfeedULL};
  std::vector<int> chainOf;
  int chains = 0;
  for (int len = 1; len <= 40; ++len, ++chains) chainOf.insert(chainOf.end(), (size_t)len, chains);
  chainOf.insert(chainOf.end(), 19, 3);
  const size_t n = chainOf.size();
  Pool pool(64, n);
  for (int r = 0; r < pool.rows; ++r) {
    for (size_t k = 0; k < n; ++k) {
      const uint32_t u = rng.next();
      // mostly gaps, so that a chain's only residue falls at any offset of its span, or nowhere
      const bool residue = u % 29u == 0;
      const int code = residue ? (int)(int8_t)(u >> 24) : ((u & 64u) ? 21 : 31);
      pool.set((size_t)r * n + k, code, (int)((u >> 8) & 0xffu), residue ? 1 : (int)((u >> 7) & 1u), (int)((u >> 17) & 1u));
    }
  }

  std::vector<uint8_t> want((size_t)pool.rows * (size_t)chains, 0);
  for (int r = 0; r < pool.rows; ++r)
    for (size_t k = 0; k < n; ++k)
      if (refLive(pool.codes[(size_t)r * n + k], pool.mask[(size_t)r * n + k]))
        want[(size_t)r * (size_t)chains + (size_t)chainOf[k]] = 1;
  const size_t held = (size_t)std::count(want.begin(), want.end(), (uint8_t)1);
  check(held > 0 && held < want.size(), "the pool has chains with and without residues");
  check(lf::msaChainOccupancy(pool.packedView(), pool.rows, n, chainOf, chains) == want, "occupancy, packed");
  check(lf::msaChainOccupancy(pool.entriesView(), pool.rows, n, chainOf, chains) == want, "occupancy, three entries");

  std::vector<int> src((size_t)chains);
  for (int r = 0; r < pool.rows; ++r) {
    for (int& s : src) s = (rng.next() & 1u) ? r : (int)(rng.next() % (uint32_t)pool.rows);
    Cells wantRow(n), wantSlot(n);
    for (size_t k = 0; k < n; ++k) {
      const int s = src[(size_t)chainOf[k]];
      refCell(pool.packed[(size_t)r * n + k], true, wantRow, k);
      refCell(pool.packed[(size_t)s * n + k], s == r, wantSlot, k);
    }
    for (bool paired : {false, true}) {
      Cells row(n), slot(n);
      lf::unpackMsaRow(pool.packedView(), (size_t)r, n, row.codes.data(), row.deletion.data(), row.mask.data(),
                       paired ? row.paired.data() : nullptr);
      lf::unpackSlotRow(pool.packedView(), r, src.data(), chainOf, chains, n, slot.codes.data(), slot.deletion.data(),
                        slot.mask.data(), nullptr, nullptr, nullptr, paired ? slot.paired.data() : nullptr);
      if (!paired) {
        row.paired = wantRow.paired;
        slot.paired = wantSlot.paired;
      }
      check(sameCells(row, wantRow), "unpackMsaRow, row " + std::to_string(r));
      check(sameCells(slot, wantSlot), "unpackSlotRow, row " + std::to_string(r));
    }
  }
}

void testAllRoundingModes() {
  const struct { int mode; const char* name; } modes[] = {{FE_TONEAREST, "nearest"}, {FE_DOWNWARD, "down"},
                                                          {FE_UPWARD, "up"}, {FE_TOWARDZERO, "toward zero"}};
  const int saved = std::fegetround();
  for (const auto& m : modes) {
    check(std::fesetround(m.mode) == 0, "fesetround");
    testUnpackExhaustive();
    testUnpackLengths();
    testUnpackNeighbours();
    testUnpackedHasResidue();
    testPublicFunctions();
    check(std::fegetround() == m.mode, "the rounding mode is as it was set");
    std::printf("rounding %-12s ok\n", m.name);
  }
  std::fesetround(saved);
}

// The code the AVX2 paths replaced, as it was before them: the benchmark's baseline.
namespace before {

void unpackMsaRow(const lf::MsaPoolView& pool, size_t row, size_t n, int* codes, float* deletion, float* mask,
                  int* paired) {
  const int32_t* const p = pool.packed + row * n;
  if (!paired) {
    for (size_t k = 0; k < n; ++k) {
      const int32_t v = p[k];
      codes[k] = (int8_t)(v & 0xff);
      deletion[k] = (float)((v >> 8) & 0xff);
      mask[k] = (float)((v >> 16) & 1);
    }
  } else {
    for (size_t k = 0; k < n; ++k) {
      const int32_t v = p[k];
      codes[k] = (int8_t)(v & 0xff);
      deletion[k] = (float)((v >> 8) & 0xff);
      mask[k] = (float)((v >> 16) & 1);
      paired[k] = (v >> 17) & 1;
    }
  }
}

void unpackSlotRow(const lf::MsaPoolView& pool, int row, const int* src, const std::vector<int>& chainOf, size_t n,
                   int* codes, float* deletion, float* mask, int* paired) {
  const int* const co = chainOf.data();
  for (size_t i = 0; i < n;) {
    const int c = co[i];
    const int sr = src[c];
    size_t j = i + 1;
    while (j < n && co[j] == c) ++j;
    dt::unpackPackedSpanScalar(pool.packed + (size_t)sr * n + i, j - i, codes + i, deletion + i, mask + i,
                               paired ? paired + i : nullptr, sr != row);
    i = j;
  }
}

std::vector<uint8_t> msaChainOccupancy(const lf::MsaPoolView& pool, int rows, size_t n, const std::vector<int>& chainOf,
                                       int chains) {
  struct Span { int chain; size_t beg, len; };
  std::vector<Span> spans;
  for (size_t i = 0; i < n;) {
    size_t j = i + 1;
    while (j < n && chainOf[j] == chainOf[i]) ++j;
    spans.push_back({chainOf[i], i, j - i});
    i = j;
  }
  std::vector<uint8_t> occ((size_t)rows * (size_t)chains, 0);
  for (int r = 0; r < rows; ++r) {
    const int32_t* const cRow = pool.codes + (size_t)r * n;
    const float* const mRow = pool.mask + (size_t)r * n;
    uint8_t* const occRow = occ.data() + (size_t)r * (size_t)chains;
    for (const Span& s : spans) {
      if (occRow[s.chain]) continue;
      if (dt::unpackedSpanHasResidueScalar(cRow + s.beg, mRow + s.beg, s.len)) occRow[s.chain] = 1;
    }
  }
  return occ;
}

}  // namespace before

volatile uint64_t gSink = 0;

template <class F>
double msOf(int reps, F&& f) {
  const auto t0 = std::chrono::steady_clock::now();
  for (int i = 0; i < reps; ++i) f();
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / reps;
}

double median(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}

// Seven rounds, each before-after-after-before, so a drift in clock speed falls on both alike.
template <class A, class B>
void abba(const char* name, int reps, A&& a, B&& b) {
  msOf(1, a);
  msOf(1, b);
  std::vector<double> ta, tb, ratio;
  for (int round = 0; round < 7; ++round) {
    const double a1 = msOf(reps, a), b1 = msOf(reps, b), b2 = msOf(reps, b), a2 = msOf(reps, a);
    ta.push_back((a1 + a2) / 2);
    tb.push_back((b1 + b2) / 2);
    ratio.push_back((a1 + a2) / (b1 + b2));
  }
  const auto span = std::minmax_element(ratio.begin(), ratio.end());
  std::printf("  %-34s before %8.4f ms  after %8.4f ms  speedup %5.2fx (%.2f-%.2f)\n", name, median(ta), median(tb),
              median(ratio), *span.first, *span.second);
}

// An alignment of four chains merged unpaired, as AF3 stacks it: the first eighth of the rows is whole, and each of the
// others holds one chain's residues (the span's ends deleted in some) and gaps in the other three.
void benchPool(int rows, size_t n) {
  const int chains = 4;
  Pool pool(rows, n);
  std::vector<int> chainOf(n);
  for (size_t k = 0; k < n; ++k) chainOf[k] = (int)(k * (size_t)chains / n);
  Rng rng{0xbe7cULL};
  for (int r = 0; r < rows; ++r) {
    const bool whole = r < rows / 8;
    const int own = (int)(rng.next() % (uint32_t)chains);
    for (size_t k = 0; k < n; ++k) {
      const uint32_t u = rng.next();
      const bool residue = (whole || chainOf[k] == own) && u % 8u != 0;
      pool.set((size_t)r * n + k, residue ? (int)((u >> 3) % 20u) : 21, (u >> 8) % 16u == 0 ? (int)((u >> 12) & 0xffu) : 0,
               (whole || chainOf[k] == own) ? 1 : 0, whole ? 1 : 0);
    }
  }
  const lf::MsaPoolView packed = pool.packedView(), entries = pool.entriesView();
  const auto occ = lf::msaChainOccupancy(packed, rows, n, chainOf, chains);
  const std::vector<int> chosen = lf::msaDraw(7, 0, rows, std::min(rows, 1024) / 2);
  const std::vector<int> src = lf::msaSlotSources(chosen, occ, rows, chains, 7, 0, true);
  Cells out(n);
  auto sink = [&] { gSink = gSink + (uint64_t)out.codes[n / 2] + (uint64_t)out.mask[n - 1]; };

  std::printf("%d rows x %zu tokens, %d chains (%zu rows drawn)\n", rows, n, chains, chosen.size());
  for (bool paired : {false, true}) {
    int* const pr = paired ? out.paired.data() : nullptr;
    abba(paired ? "unpackMsaRow, all rows, paired" : "unpackMsaRow, all rows", 10,
         [&] {
           for (int r = 0; r < rows; ++r)
             before::unpackMsaRow(packed, (size_t)r, n, out.codes.data(), out.deletion.data(), out.mask.data(), pr);
           sink();
         },
         [&] {
           for (int r = 0; r < rows; ++r)
             lf::unpackMsaRow(packed, (size_t)r, n, out.codes.data(), out.deletion.data(), out.mask.data(), pr);
           sink();
         });
    abba(paired ? "unpackSlotRow, drawn rows, paired" : "unpackSlotRow, drawn rows", 20,
         [&] {
           for (size_t k = 0; k < chosen.size(); ++k)
             before::unpackSlotRow(packed, chosen[k], src.data() + k * (size_t)chains, chainOf, n, out.codes.data(),
                                   out.deletion.data(), out.mask.data(), pr);
           sink();
         },
         [&] {
           for (size_t k = 0; k < chosen.size(); ++k)
             lf::unpackSlotRow(packed, chosen[k], src.data() + k * (size_t)chains, chainOf, chains, n, out.codes.data(),
                               out.deletion.data(), out.mask.data(), nullptr, nullptr, nullptr, pr);
           sink();
         });
  }
  check(before::msaChainOccupancy(entries, rows, n, chainOf, chains) == occ &&
            lf::msaChainOccupancy(entries, rows, n, chainOf, chains) == occ,
        "benchmark occupancy");
  abba("msaChainOccupancy, three entries", 10,
       [&] { gSink = gSink + before::msaChainOccupancy(entries, rows, n, chainOf, chains).back(); },
       [&] { gSink = gSink + lf::msaChainOccupancy(entries, rows, n, chainOf, chains).back(); });
}

}  // namespace

int main(int argc, char** argv) {
  bool bench = false;
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--bench") == 0) {
      bench = true;
    } else {
      std::fprintf(stderr, "usage: %s [--bench]\n", argv[0]);
      return 2;
    }
  }
  std::printf("paths: scalar%s\n", avx2Here() ? ", avx2" : " only");
  testAllRoundingModes();
  if (bench) {
    benchPool(1024, 1024);
    benchPool(4096, 1000);
  }
  std::printf("ALL CHECKS PASSED (%lld checks)\n", gChecks);
  return 0;
}
