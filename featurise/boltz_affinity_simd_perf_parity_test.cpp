// Bit-exact parity of boltz_affinity.h's AVX2 nearest-binder distances and sorted residue windows with the scalar crop
// they replace (kept below as the reference), and a paired ABBA benchmark of both (--bench).
// Compile & run:
//   g++ -std=c++17 -O3 -ffp-contract=off -frounding-math -Wall -Wextra -pthread -I. -Ifeaturise featurise/boltz_affinity_simd_perf_parity_test.cpp -o /tmp/ba_simd && /tmp/ba_simd --bench
#include "featurise/boltz_affinity.h"

#include <algorithm>
#include <cfenv>
#include <cfloat>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

// the references keep the separate roundings of the source they were copied from under -mfma too
#if defined(__GNUC__) && !defined(__clang__)
#  define REF_FN __attribute__((optimize("fp-contract=off"), noinline))
#  define REF_BLOCK
#elif defined(__clang__)
#  define REF_FN __attribute__((noinline))
#  define REF_BLOCK _Pragma("clang fp contract(off)")
#else
#  define REF_FN
#  define REF_BLOCK
#endif

namespace {

namespace bad = lf::boltz_affinity_detail;

#define CHECK(cond, ...)                                          \
  do {                                                            \
    if (!(cond)) {                                                \
      std::fprintf(stderr, "FAIL %s:%d %s: ", __FILE__, __LINE__, #cond); \
      std::fprintf(stderr, __VA_ARGS__);                          \
      std::fprintf(stderr, "\n");                                 \
      std::exit(1);                                               \
    }                                                             \
  } while (0)

const int ROUNDINGS[4] = {FE_TONEAREST, FE_DOWNWARD, FE_UPWARD, FE_TOWARDZERO};

// ---- the references: the crop as it was before the fast paths ---------------------------------------------------------

REF_FN void refNearest(const float* cPtr, int T, const float* bPtr, size_t nBinder, float* dist) {
  REF_BLOCK
  for (int t = 0; t < T; ++t) {
    const float tx = cPtr[(size_t)t * 3 + 0];
    const float ty = cPtr[(size_t)t * 3 + 1];
    const float tz = cPtr[(size_t)t * 3 + 2];
    float bestSq = INFINITY;
    for (size_t i = 0; i < nBinder; ++i) {
      const float dx = tx - bPtr[i * 3 + 0];
      const float dy = ty - bPtr[i * 3 + 1];
      const float dz = tz - bPtr[i * 3 + 2];
      float xx = dx * dx, yy = dy * dy, zz = dz * dz;
      LF_BOLTZ_AFFINITY_NO_CONTRACT(xx); LF_BOLTZ_AFFINITY_NO_CONTRACT(yy); LF_BOLTZ_AFFINITY_NO_CONTRACT(zz);
      float s = 0;
      s += xx;
      s += yy;
      s += zz;
      bestSq = std::min(bestSq, s);
    }
    dist[(size_t)t] = std::sqrt(bestSq);
  }
}

enum Stop { ALL_KEPT, MAX_TOKENS_HIT, MAX_ATOMS_HIT, MAX_PROTEIN_HIT, STOPS };
struct StopInfo { Stop why = ALL_KEPT; size_t fresh = 0; };

// boltzAffinityCrop's body without its input validation; `info` says which limit ended the loop
std::vector<int> refCrop(const lf::Batch& b, const std::vector<float>& coords, int binderAsym, StopInfo* info = nullptr) {
  const int T = b.tokens, D = b.dense;
  const std::vector<int>& asym = b.outputAsymId.size() == (size_t)T ? b.outputAsymId : b.asymId;
  std::vector<int> binderIdx;
  for (int t = 0; t < T; ++t) if (asym[t] == binderAsym) binderIdx.push_back(t);
  const int* nameChars = b.refAtomNameChars.data();
  const float* maskPtr = b.refMask.data();
  auto matchAtomName = [nameChars](size_t flat, const char* want) noexcept {
    const int* ch = nameChars + flat * 4;
    int wi = 0;
    for (int c = 0; c < 4; ++c) {
      const int v = ch[c];
      if (!v) continue;
      if (want[wi] == '\0' || (char)(v + 32) != want[wi]) return false;
      ++wi;
    }
    return want[wi] == '\0';
  };
  std::vector<float> centre((size_t)T * 3);
  std::vector<int> atoms((size_t)T, 0);
  const float* coordPtr = coords.data();
  for (int t = 0; t < T; ++t) {
    int at = -1, live = 0;
    const bool firstAtom = b.isLigand[t] || (!b.isModified.empty() && b.isModified[t]);
    const char* want = firstAtom ? nullptr : (b.isDna[t] || b.isRna[t]) ? "C1'" : "CA";
    const size_t base = (size_t)t * (size_t)D;
    for (int a = 0; a < D; ++a) {
      const size_t flat = base + (size_t)a;
      if (!(maskPtr[flat] > 0)) continue;
      ++live;
      if (at < 0 && (!want || matchAtomName(flat, want))) at = a;
    }
    CHECK(at >= 0, "token %d has no centre atom", t);
    atoms[(size_t)t] = live;
    std::memcpy(centre.data() + (size_t)t * 3, coordPtr + (base + (size_t)at) * 3, 3 * sizeof(float));
  }
  const size_t nBinder = binderIdx.size();
  std::vector<float> binderPos(nBinder * 3);
  for (size_t i = 0; i < nBinder; ++i)
    std::memcpy(binderPos.data() + i * 3, centre.data() + (size_t)binderIdx[i] * 3, 3 * sizeof(float));
  std::vector<float> dist((size_t)T);
  refNearest(centre.data(), T, binderPos.data(), nBinder, dist.data());
  std::vector<int> order((size_t)T);
  for (int t = 0; t < T; ++t) order[(size_t)t] = t;
  std::stable_sort(order.begin(), order.end(), [&](int x, int y) { return dist[(size_t)x] < dist[(size_t)y]; });
  std::vector<std::pair<int, int>> asymTok((size_t)T);
  for (int t = 0; t < T; ++t) asymTok[(size_t)t] = {asym[(size_t)t], t};
  std::sort(asymTok.begin(), asymTok.end());
  std::vector<int> chainOfTok((size_t)T, 0);
  std::vector<int> chainOff;
  std::vector<int> chainTok((size_t)T);
  chainOff.push_back(0);
  int nChains = 0;
  for (int i = 0; i < T; ++i) {
    if (i > 0 && asymTok[(size_t)i].first != asymTok[(size_t)i - 1].first) {
      chainOff.push_back(i);
      ++nChains;
    }
    const int t = asymTok[(size_t)i].second;
    chainTok[(size_t)i] = t;
    chainOfTok[(size_t)t] = nChains;
  }
  chainOff.push_back(T);
  const int NEIGHBOURHOOD = 10, MAX_TOKENS = 256, MAX_ATOMS = 2048, MAX_PROTEIN = 200;
  std::vector<uint8_t> inCropped((size_t)T, 0);
  int croppedCount = 0, croppedProteinCount = 0;
  int64_t totalAtoms = 0;
  std::vector<int> take, fresh;
  take.reserve(64);
  fresh.reserve(64);
  const int* resIdx = b.residueIndex.data();
  for (int idx : order) {
    const int ch = chainOfTok[(size_t)idx];
    const int cLo = chainOff[(size_t)ch], cHi = chainOff[(size_t)ch + 1];
    const int cLen = cHi - cLo;
    const int* chPtr = chainTok.data() + cLo;
    const int* takePtr = chPtr;
    int takeLen = cLen;
    if (cLen > NEIGHBOURHOOD) {
      const int64_t r = resIdx[idx];
      auto fillWindow = [&](int64_t lo, int64_t hi) {
        take.clear();
        for (int i = 0; i < cLen; ++i) {
          const int t = chPtr[i];
          const int64_t ri = resIdx[t];
          if (ri >= lo && ri <= hi) take.push_back(t);
        }
      };
      int64_t step = 0;
      fillWindow(r, r);
      while ((int)take.size() < NEIGHBOURHOOD) {
        if (step >= NEIGHBOURHOOD)
          throw std::runtime_error("the affinity crop finds fewer than 10 tokens within 10 residues of token " + std::to_string(idx));
        ++step;
        fillWindow(r - step, r + step);
      }
      takePtr = take.data();
      takeLen = (int)take.size();
    }
    fresh.clear();
    int64_t freshAtoms = 0;
    int freshProtein = 0;
    for (int i = 0; i < takeLen; ++i) {
      const int t = takePtr[i];
      if (!inCropped[(size_t)t]) {
        fresh.push_back(t);
        freshAtoms += atoms[(size_t)t];
        if (!b.isLigand[(size_t)t]) ++freshProtein;
      }
    }
    if ((int)fresh.size() > MAX_TOKENS - croppedCount || totalAtoms + freshAtoms > MAX_ATOMS ||
        croppedProteinCount + freshProtein > MAX_PROTEIN) {
      if (info) {
        info->why = (int)fresh.size() > MAX_TOKENS - croppedCount ? MAX_TOKENS_HIT
                    : totalAtoms + freshAtoms > MAX_ATOMS         ? MAX_ATOMS_HIT
                                                                  : MAX_PROTEIN_HIT;
        info->fresh = fresh.size();
      }
      break;
    }
    for (int t : fresh) inCropped[(size_t)t] = 1;
    croppedCount += (int)fresh.size();
    totalAtoms += freshAtoms;
    croppedProteinCount += freshProtein;
  }
  for (int t : binderIdx)
    if (!inCropped[(size_t)t])
      throw std::runtime_error("the binder does not fit Boltz-2's affinity crop (256 tokens, 2,048 atoms)");
  std::vector<int> out;
  out.reserve((size_t)croppedCount);
  for (int t = 0; t < T; ++t) if (inCropped[(size_t)t]) out.push_back(t);
  return out;
}

// ---- the distance kernels -----------------------------------------------------------------------------------------------

struct Soa { std::vector<float> x, y, z; };
Soa soaOf(const std::vector<float>& xyz) {
  const size_t n = xyz.size() / 3;
  Soa s{std::vector<float>(n), std::vector<float>(n), std::vector<float>(n)};
  for (size_t i = 0; i < n; ++i) { s.x[i] = xyz[i * 3]; s.y[i] = xyz[i * 3 + 1]; s.z[i] = xyz[i * 3 + 2]; }
  return s;
}

enum Values { ORDINARY, COINCIDENT, SUBNORMAL, EXTREME, SIGNED_ZERO, VALUE_KINDS };
float drawCoord(Values kind, std::mt19937& rng) {
  const float u = (float)(rng() % 2000001) * 1e-6f - 1.f;   // [-1, 1]
  switch (kind) {
    case SUBNORMAL: return rng() % 2 ? (float)((int)(rng() % 65) - 32) * FLT_TRUE_MIN : u * 1e-20f;   // x, or only x*x
    case EXTREME: {
      const float big[6] = {1e38f, -1e38f, 3e38f, -3e38f, FLT_MAX, -FLT_MAX};
      const unsigned k = rng() % 12;
      return k < 6 ? big[k] : k < 9 ? u * 1e19f : u * 50.f;
    }
    case SIGNED_ZERO: return rng() % 3 == 0 ? u : rng() % 2 ? -0.f : 0.f;
    default: return u * 50.f;
  }
}

void testKernels() {
  std::vector<int> nBinders, Ts;
  for (int i = 1; i <= 33; ++i) { nBinders.push_back(i); Ts.push_back(i); }
  nBinders.push_back(64); nBinders.push_back(128);
  Ts.push_back(513);
#if LF_SIMD_X86_AVX2_CAPABLE
  const bool avx2 = lf::detail::hasAvx2();
#else
  const bool avx2 = false;
#endif
  std::mt19937 rng(20270102);
  size_t zeros = 0, infs = 0, tiny = 0, fusedDiffers = 0, compared = 0;
  for (int kind = 0; kind < VALUE_KINDS; ++kind)
    for (int nb : nBinders)
      for (int T : Ts) {
        // every buffer exactly as long as its contents, so a read past the end is ASan's to report
        std::vector<float> binder((size_t)nb * 3), centre((size_t)T * 3);
        for (float& v : binder) v = drawCoord((Values)kind, rng);
        for (float& v : centre) v = drawCoord((Values)kind, rng);
        if (kind == COINCIDENT)
          for (int t = 0; t < T; t += 2)
            std::memcpy(centre.data() + (size_t)t * 3, binder.data() + (size_t)(rng() % (unsigned)nb) * 3, 3 * sizeof(float));
        const Soa s = soaOf(binder);
        const size_t bytes = (size_t)T * sizeof(float);
        for (int mode : ROUNDINGS) {
          std::vector<float> ref((size_t)T, -1.f), scalar((size_t)T, -2.f), simd((size_t)T, -3.f), any((size_t)T, -4.f);
          CHECK(std::fesetround(mode) == 0, "rounding mode %d", mode);
          refNearest(centre.data(), T, binder.data(), (size_t)nb, ref.data());
          bad::nearestBinderDistScalar(centre.data(), T, s.x.data(), s.y.data(), s.z.data(), (size_t)nb, scalar.data());
#if LF_SIMD_X86_AVX2_CAPABLE
          if (avx2) bad::nearestBinderDistAvx2(centre.data(), T, s.x.data(), s.y.data(), s.z.data(), (size_t)nb, simd.data());
#endif
          bad::nearestBinderDist(centre.data(), T, s.x.data(), s.y.data(), s.z.data(), (size_t)nb, any.data());
          std::fesetround(FE_TONEAREST);
          CHECK(std::memcmp(ref.data(), scalar.data(), bytes) == 0, "scalar: kind %d nb %d T %d mode %d", kind, nb, T, mode);
          CHECK(std::memcmp(ref.data(), any.data(), bytes) == 0, "dispatched: kind %d nb %d T %d mode %d", kind, nb, T, mode);
          if (avx2) CHECK(std::memcmp(ref.data(), simd.data(), bytes) == 0, "avx2: kind %d nb %d T %d mode %d", kind, nb, T, mode);
          ++compared;
          if (mode != FE_TONEAREST) continue;
          for (int t = 0; t < T; ++t) {
            const float d = ref[(size_t)t];
            zeros += d == 0.f;
            infs += std::isinf(d);
            tiny += d > 0.f && d < 1e-19f;   // (the square was subnormal)
            if (kind != ORDINARY || nb != 1) continue;
            const float dx = centre[(size_t)t * 3] - binder[0], dy = centre[(size_t)t * 3 + 1] - binder[1],
                        dz = centre[(size_t)t * 3 + 2] - binder[2];
            fusedDiffers += std::sqrt(std::fma(dz, dz, std::fma(dy, dy, dx * dx))) != d;
          }
        }
      }
  // the inputs reach what they are for, and a contracted kernel could not have passed
  CHECK(zeros && infs && tiny, "zeros %zu infs %zu tiny %zu", zeros, infs, tiny);
  CHECK(fusedDiffers, "no input tells a fused multiply-add from two roundings");
  // no binder atoms: the same +Inf from each; no tokens: nothing written
  const float c[3] = {1, 2, 3};
  float one = 0;
  bad::nearestBinderDist(c, 1, nullptr, nullptr, nullptr, 0, &one);
  CHECK(std::isinf(one) && one > 0, "no binder atoms: %g", (double)one);
  bad::nearestBinderDist(nullptr, 0, c, c, c, 1, nullptr);
  std::printf("kernels: %zu comparisons (AVX2 %s), %zu zero, %zu infinite, %zu tiny distances\n", compared,
              avx2 ? "run" : "NOT RUN: no CPU support", zeros, infs, tiny);
}

// ---- the crop -----------------------------------------------------------------------------------------------------------

struct Case {
  lf::Batch b;
  std::vector<float> xyz;
  explicit Case(int dense) { b.dense = dense; }

  // kind: 'p' protein, 'r' RNA, 'l' ligand; the first atom is the centre
  void add(int asym, int residue, char kind, int atoms, float x, float y, float z) {
    const size_t base = (size_t)b.tokens * (size_t)b.dense;
    ++b.tokens;
    b.asymId.push_back(asym);
    b.outputAsymId.push_back(asym);
    b.residueIndex.push_back(residue);
    b.isLigand.push_back(kind == 'l');
    b.isRna.push_back(kind == 'r');
    b.isDna.push_back(0);
    b.isModified.push_back(0);
    b.refMask.resize(base + (size_t)b.dense, 0.f);
    b.refAtomNameChars.resize((base + (size_t)b.dense) * 4, 0);
    xyz.resize((base + (size_t)b.dense) * 3, 0.f);
    std::fill_n(b.refMask.begin() + (std::ptrdiff_t)base, atoms, 1.f);
    const char* name = kind == 'p' ? "CA" : kind == 'r' ? "C1'" : "C1";
    for (size_t c = 0; name[c]; ++c) b.refAtomNameChars[base * 4 + c] = name[c] - 32;
    xyz[base * 3] = x;
    xyz[base * 3 + 1] = y;
    xyz[base * 3 + 2] = z;
  }
};

struct Outcome {
  std::vector<int> kept;
  std::string error;
  bool operator==(const Outcome& o) const { return kept == o.kept && error == o.error; }
};
template <class Fn> Outcome outcomeOf(Fn&& fn) {
  Outcome o;
  try { o.kept = fn(); } catch (const std::exception& e) { o.error = e.what(); }
  return o;
}

Outcome checkCrop(const Case& c, int binder, const char* label, StopInfo* info = nullptr) {
  const Outcome want = outcomeOf([&] { return refCrop(c.b, c.xyz, binder, info); });
  const Outcome got = outcomeOf([&] { return lf::boltzAffinityCrop(c.b, c.xyz, binder); });
  CHECK(got == want, "%s: kept %zu (%s), reference %zu (%s)", label, got.kept.size(), got.error.c_str(),
        want.kept.size(), want.error.c_str());
  return got;
}

// Chains of 11 tokens, each nearest the binder at its middle residue, so every chain is wanted whole and at once. The
// chain that breaks a limit must leave nothing behind: the expected crops are counted by hand, not by the reference.
void testLimits() {
  struct Limit { const char* name; char kind; int atoms; Stop why; int chains; };
  const Limit limits[3] = {
      {"MAX_PROTEIN", 'p', 1, MAX_PROTEIN_HIT, 18},   // 18 x 11 = 198 of 200
      {"MAX_TOKENS", 'l', 1, MAX_TOKENS_HIT, 22},     // 5 binder + 22 x 11 = 247 of 256
      {"MAX_ATOMS", 'p', 20, MAX_ATOMS_HIT, 9},       // 5 + 9 x 220 = 1985 of 2048
  };
  for (const Limit& l : limits) {
    Case c(20);
    for (int i = 0; i < 5; ++i) c.add(1, 1, 'l', 1, 0.f, (float)i * 0.1f, 0.f);
    for (int chain = 0; chain < 30; ++chain)
      for (int r = 1; r <= 11; ++r)   // (the first chain is protein: the crop wants a receptor)
        c.add(chain + 2, r, chain ? l.kind : 'p', l.atoms, 100.f * (float)(chain + 1) + (float)std::abs(r - 6), 0.f, 0.f);
    StopInfo info;
    const Outcome got = checkCrop(c, 1, l.name, &info);
    CHECK(info.why == l.why && info.fresh == 11, "%s: stopped for %d with %zu fresh", l.name, (int)info.why, info.fresh);
    std::vector<int> want((size_t)(5 + 11 * l.chains));
    for (size_t i = 0; i < want.size(); ++i) want[i] = (int)i;
    CHECK(got.kept == want, "%s: kept %zu tokens, want %zu", l.name, got.kept.size(), want.size());
  }
}

// One protein chain with the given residue numbers, in a line away from a two-atom binder
Case lineCase(const std::vector<int>& residues) {
  Case c(4);
  for (size_t i = 0; i < residues.size(); ++i) c.add(1, residues[i], 'p', 2, 3.f + (float)i, 0.f, 0.f);
  c.add(2, 1, 'l', 1, 0.f, 0.f, 0.f);
  c.add(2, 1, 'l', 1, 0.f, 1.f, 0.f);
  return c;
}

void testResidueNumbers() {
  std::vector<int> low, high, both, duplicate, descending, sparse;
  for (int i = 0; i < 12; ++i) {
    low.push_back(INT_MIN + i);
    high.push_back(INT_MAX - 11 + i);
    both.push_back(INT_MIN + i);
    duplicate.push_back(7);
    descending.push_back(12 - i);
    sparse.push_back(i * 5);
  }
  both.insert(both.end(), high.begin(), high.end());
  const std::pair<const char*, const std::vector<int>*> whole[] = {
      {"INT_MIN", &low}, {"INT_MAX", &high}, {"INT_MIN and INT_MAX", &both}, {"duplicate", &duplicate}, {"descending", &descending}};
  for (const auto& w : whole) {
    const Outcome o = checkCrop(lineCase(*w.second), 2, w.first);
    CHECK(o.error.empty() && o.kept.size() == w.second->size() + 2, "%s: kept %zu (%s)", w.first, o.kept.size(), o.error.c_str());
  }
  const Outcome o = checkCrop(lineCase(sparse), 2, "sparse");
  CHECK(o.error == "the affinity crop finds fewer than 10 tokens within 10 residues of token 0", "%s", o.error.c_str());
}

void testRandomCrops() {
  std::mt19937 rng(55);
  auto upTo = [&](int n) { return (int)(rng() % (unsigned)n); };
  int stops[STOPS] = {0}, refused = 0, multiFresh = 0;
  const int CASES = 1500;
  for (int it = 0; it < CASES; ++it) {
    const int denses[3] = {1, 8, 24};
    const int dense = denses[upTo(3)];
    const bool lattice = upTo(3) == 0;   // whole-number coordinates: many equal distances
    const bool ligands = upTo(3) == 0;   // mostly ligand chains: the token limit before the protein one
    const bool fullTokens = upTo(2) == 0;
    Case c(dense);
    auto place = [&](int asym, int residue, char kind, const float* o, float spread) {
      float p[3];
      for (int k = 0; k < 3; ++k) {
        p[k] = o[k] + spread * ((float)upTo(20001) * 1e-4f - 1.f);
        if (lattice) p[k] = std::floor(p[k]);
      }
      c.add(asym, residue, kind, fullTokens ? dense : 1 + upTo(dense), p[0], p[1], p[2]);
    };
    const int chains = 1 + upTo(8), binder = chains + 1;
    for (int ch = 0; ch < chains; ++ch) {
      const char kind = ch == 0 ? 'p' : upTo(6) < (ligands ? 5 : 1) ? 'l' : upTo(4) == 0 ? 'r' : 'p';
      const int len = upTo(4) == 0 ? 1 + upTo(12) : 20 + upTo(120);
      std::vector<int> res;
      const int numbering = upTo(40);
      int r = upTo(50) - 20;
      for (int i = 0; i < len; ++i) {
        if (numbering == 0) r += 5;                                    // sparse: refused if the crop gets there
        else if (numbering < 8) r += upTo(3) == 0;                     // modified residues: several tokens a number
        else if (numbering < 14) r += 1 + (upTo(6) == 0);              // gaps
        else ++r;
        res.push_back(r);
      }
      if (numbering >= 14 && numbering < 17) for (int i = 0; i < len; ++i) res[(size_t)i] = INT_MIN + i;
      if (numbering >= 17 && numbering < 20) for (int i = 0; i < len; ++i) res[(size_t)i] = INT_MAX - i;
      if (numbering >= 20 && numbering < 23 && len >= 22)
        for (int i = 0; i < len; ++i) res[(size_t)i] = i < len / 2 ? INT_MAX - i : INT_MIN + (i - len / 2);
      if (upTo(3) == 0) std::shuffle(res.begin(), res.end(), rng);
      const float origin[3] = {(float)upTo(60) - 30.f, (float)upTo(60) - 30.f, (float)upTo(60) - 30.f};
      for (int v : res) place(ch + 1, v, kind, origin, 25.f);
    }
    const float origin[3] = {0.f, 0.f, 0.f};
    const int nb = 1 + upTo(upTo(20) == 0 ? 300 : 40);
    for (int i = 0; i < nb; ++i) place(binder, 1, 'l', origin, 4.f);
    StopInfo info;
    const std::string label = "random crop " + std::to_string(it);
    std::fesetround(ROUNDINGS[it % 4]);
    const Outcome o = checkCrop(c, binder, label.c_str(), &info);
    std::fesetround(FE_TONEAREST);
    if (o.error.empty()) {
      ++stops[info.why];
      multiFresh += info.fresh > 1;
    } else {
      ++refused;
    }
  }
  CHECK(stops[ALL_KEPT] && stops[MAX_TOKENS_HIT] && stops[MAX_ATOMS_HIT] && stops[MAX_PROTEIN_HIT] && refused && multiFresh,
        "the random crops miss an ending: %d %d %d %d, %d refused, %d with several fresh tokens", stops[0], stops[1],
        stops[2], stops[3], refused, multiFresh);
  std::printf("crops: %d random; kept whole %d, token limit %d, atom limit %d, protein limit %d (%d breaks with several "
              "fresh tokens), refused %d\n", CASES, stops[ALL_KEPT], stops[MAX_TOKENS_HIT], stops[MAX_ATOMS_HIT],
              stops[MAX_PROTEIN_HIT], multiFresh, refused);
}

// ---- the benchmark ------------------------------------------------------------------------------------------------------

double median(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}

// Seven rounds of A B B A, each leg `reps` calls: a drift in the clock falls on both sides alike
template <class A, class B> void abba(const char* what, const std::string& size, int reps, A&& a, B&& b) {
  using Clock = std::chrono::steady_clock;
  auto leg = [reps](auto& fn) {
    const auto t0 = Clock::now();
    for (int i = 0; i < reps; ++i) fn();
    return std::chrono::duration<double, std::micro>(Clock::now() - t0).count() / reps;
  };
  leg(a); leg(b);
  std::vector<double> as, bs, ratio;
  for (int round = 0; round < 7; ++round) {
    const double a0 = leg(a), b0 = leg(b), b1 = leg(b), a1 = leg(a);
    as.push_back((a0 + a1) / 2);
    bs.push_back((b0 + b1) / 2);
    ratio.push_back((a0 + a1) / (b0 + b1));
  }
  std::printf("%-18s %-18s before %9.2f us  after %9.2f us  speedup %5.2fx (rounds %.2f-%.2f)\n", what, size.c_str(),
              median(as), median(bs), median(ratio), *std::min_element(ratio.begin(), ratio.end()),
              *std::max_element(ratio.begin(), ratio.end()));
}

volatile float floatSink;
volatile size_t sizeSink;

void runBench() {
  struct Size { int tokens, chains, binder; };
  for (const Size& z : {Size{1590, 6, 30}, Size{3000, 6, 64}, Size{4000, 4, 128}}) {
    Case c(8);
    std::mt19937 rng(901);
    const int prot = z.tokens - z.binder, perChain = (prot + z.chains - 1) / z.chains;
    for (int t = 0; t < prot; ++t) {
      const int ch = t / perChain;
      const float angle = (float)(t % 120) * 0.08f, r = 4.f + (float)(t % 47) * 0.9f + (float)ch * 2.5f;
      c.add(ch + 1, t % perChain + 1, 'p', 5, r * std::cos(angle), r * std::sin(angle), (float)((int)(rng() % 400) - 200) * 0.05f);
    }
    for (int i = 0; i < z.binder; ++i) c.add(z.chains + 1, 1, 'l', 1, (float)i * 0.2f, 0.f, 0.f);
    std::vector<float> centre, binder;
    for (int t = 0; t < z.tokens; ++t) {
      const float* p = c.xyz.data() + (size_t)t * (size_t)c.b.dense * 3;
      centre.insert(centre.end(), p, p + 3);
      if (t >= prot) binder.insert(binder.end(), p, p + 3);
    }
    const Soa s = soaOf(binder);
    std::vector<float> da((size_t)z.tokens), db((size_t)z.tokens);
    const std::string size = std::to_string(z.tokens) + "t, " + std::to_string(z.chains) + "c, " + std::to_string(z.binder) + "b";
    abba("nearestBinderDist", size, 40,
         [&] { bad::nearestBinderDistScalar(centre.data(), z.tokens, s.x.data(), s.y.data(), s.z.data(), (size_t)z.binder, da.data()); floatSink = da[0]; },
         [&] { bad::nearestBinderDist(centre.data(), z.tokens, s.x.data(), s.y.data(), s.z.data(), (size_t)z.binder, db.data()); floatSink = db[0]; });
    CHECK(std::memcmp(da.data(), db.data(), da.size() * sizeof(float)) == 0, "benchmark distances %s", size.c_str());
    (void)checkCrop(c, z.chains + 1, size.c_str());
    abba("boltzAffinityCrop", size, 10,
         [&] { sizeSink = refCrop(c.b, c.xyz, z.chains + 1).size(); },
         [&] { sizeSink = lf::boltzAffinityCrop(c.b, c.xyz, z.chains + 1).size(); });
  }
}

}  // namespace

int main(int argc, char** argv) {
  testKernels();
  testLimits();
  testResidueNumbers();
  testRandomCrops();
  for (int i = 1; i < argc; ++i) if (std::string(argv[i]) == "--bench") runBench();
  std::printf("boltz_affinity_simd_perf_parity_test: OK\n");
  return 0;
}
