// Offline ASan/UBSan regression test for bounds and UB hardening in featurise/af2_export.h:
//   1. checkAf2Bonds: rejects residue < 1, INT_MAX residue/asym overflow, OOB residue against
//      modelResidueNumbering, and INT_MAX model numbering + 1 overflow cleanly without UB or
//      raw std::out_of_range.
//   2. applyAf2ResidueNumbering: rejects INT_MIN - 1 signed overflow and short model/output/residueIndex
//      vectors cleanly with std::runtime_error instead of UB or raw std::out_of_range.
//   3. isColabFoldComplexA3mHeader & exportAf2: overflow-safe parsing of crafted "#<huge>,1" and
//      "#10\t<huge>" headers without sscanf("%d") signed overflow UB, while preserving monomer "#10\t1".
//   4. argmaxBitplanes64 / eqBitplanes64 (and AVX2 variants on x86-64): nPlanes == 32 (b == 31)
//      and nPlanes > 32 avoid signed (1 << 31) / shift-width UB.
//
// Build & run:
//   g++ -std=c++17 -O2 -ffp-contract=off -Wall -Wextra -Werror -fsanitize=address,undefined -fno-sanitize-recover=all -D_USE_MATH_DEFINES -pthread -I featurise featurise/af2_export_bounds_and_ub_test.cpp -ldl -o /tmp/af2_export_bounds_and_ub_test && /tmp/af2_export_bounds_and_ub_test
#include "af2_export.h"

#include <climits>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <functional>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <vector>

namespace fs = std::filesystem;

namespace {

int gFailed = 0;

void check(bool cond, const char* msg) {
  if (!cond) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    ++gFailed;
  }
}

void expectRuntimeError(const std::function<void()>& fn, const char* substr, const char* label) {
  try {
    fn();
  } catch (const std::out_of_range& e) {
    std::fprintf(stderr, "FAIL (%s): threw raw std::out_of_range: %s\n", label, e.what());
    ++gFailed;
    return;
  } catch (const std::runtime_error& e) {
    const std::string what = e.what();
    if (!substr || what.find(substr) != std::string::npos) return;
    std::fprintf(stderr, "FAIL (%s): unexpected error \"%s\" (expected \"%s\")\n", label, what.c_str(), substr);
    ++gFailed;
    return;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL (%s): wrong exception type: %s\n", label, e.what());
    ++gFailed;
    return;
  }
  std::fprintf(stderr, "FAIL (%s): expected exception containing \"%s\" but succeeded\n", label, substr ? substr : "");
  ++gFailed;
}

void writeFile(const fs::path& p, const std::string& s) {
  std::ofstream out(p, std::ios::binary);
  if (!out) throw std::runtime_error("cannot write " + p.string());
  out.write(s.data(), static_cast<std::streamsize>(s.size()));
  if (!out) throw std::runtime_error("failed writing " + p.string());
}

void testCheckAf2BondsBoundsAndOverflow() {
  using namespace lf;

  const Json topoJob = parseJson(R"({
    "_bondsAreTopology": true,
    "sequences": [{"protein": {"id": "A", "sequence": "ACG"}}],
    "modelResidueNumbering": {"A": [1, 2, 3]}
  })");

  // 1a. Negative / zero residue (from.residue = 0, to.residue = 1) must be rejected cleanly.
  {
    Expanded req;
    req.bonds.push_back({{0, 0, true, "C"}, {0, 1, true, "N"}, 1});
    expectRuntimeError([&] { checkAf2Bonds(req, topoJob); },
                       "adjacent peptide bonds", "checkAf2Bonds residue 0->1");
  }
  {
    Expanded req;
    req.bonds.push_back({{0, INT_MIN, true, "C"}, {0, INT_MIN + 1, true, "N"}, 1});
    expectRuntimeError([&] { checkAf2Bonds(req, topoJob); },
                       "adjacent peptide bonds", "checkAf2Bonds INT_MIN residue");
  }

  // 1b. from.residue == INT_MAX, to.residue == INT_MAX must not trigger signed INT_MAX + 1 UB.
  {
    Expanded req;
    req.bonds.push_back({{0, INT_MAX, true, "C"}, {0, INT_MAX, true, "N"}, 1});
    expectRuntimeError([&] { checkAf2Bonds(req, topoJob); },
                       "adjacent peptide bonds", "checkAf2Bonds INT_MAX residue");
  }

  // 1c. Negative asym must be rejected; INT_MAX asym must not trigger signed INT_MAX + 1 UB.
  {
    Expanded req;
    req.bonds.push_back({{-1, 1, true, "C"}, {-1, 2, true, "N"}, 1});
    expectRuntimeError([&] { checkAf2Bonds(req, topoJob); },
                       "adjacent peptide bonds", "checkAf2Bonds negative asym");
  }
  {
    Expanded req;
    req.bonds.push_back({{INT_MAX, 1, true, "C"}, {INT_MAX, 2, true, "N"}, 1});
    // No modelResidueNumbering entry for asym INT_MAX+1; should not overflow or crash.
    checkAf2Bonds(req, topoJob);
  }

  // 1d. Out-of-bounds residue (3->4 on 3-residue modelResidueNumbering) must throw runtime_error, not out_of_range.
  {
    Expanded req;
    req.bonds.push_back({{0, 3, true, "C"}, {0, 4, true, "N"}, 1});
    expectRuntimeError([&] { checkAf2Bonds(req, topoJob); },
                       "exceeds modelResidueNumbering length", "checkAf2Bonds OOB residue");
  }

  // 1e. Positive control: valid adjacent peptide bond 1->2 succeeds.
  {
    Expanded req;
    req.bonds.push_back({{0, 1, true, "C"}, {0, 2, true, "N"}, 1});
    checkAf2Bonds(req, topoJob);
  }
}

void testApplyResidueNumberingGuards() {
  using namespace lf;

  // 2a. INT_MIN in model numbering must throw cleanly instead of INT_MIN - 1 UB.
  {
    ResidueNumbering num;
    num.model[1] = {INT_MIN, 2};
    std::vector<int> resIdx = {0, 1};
    std::vector<int> outIdx;
    expectRuntimeError([&] {
      af2_detail::applyAf2ResidueNumbering({"AC"}, num, resIdx, outIdx);
    }, "modelResidueNumbering value out of int range", "applyResidueNumbering model INT_MIN");
  }

  // 2b. INT_MIN in output numbering must throw cleanly instead of INT_MIN - 1 UB.
  {
    ResidueNumbering num;
    num.output[1] = {1, INT_MIN};
    std::vector<int> resIdx = {0, 1};
    std::vector<int> outIdx;
    expectRuntimeError([&] {
      af2_detail::applyAf2ResidueNumbering({"AC"}, num, resIdx, outIdx);
    }, "residueNumbering value out of int range", "applyResidueNumbering output INT_MIN");
  }

  // 2c. Short model / output / residueIndex vectors must throw runtime_error, not std::out_of_range.
  {
    ResidueNumbering num;
    num.model[1] = {1};
    std::vector<int> resIdx = {0, 1};
    std::vector<int> outIdx;
    expectRuntimeError([&] {
      af2_detail::applyAf2ResidueNumbering({"AC"}, num, resIdx, outIdx);
    }, "modelResidueNumbering length differs", "applyResidueNumbering short model");
  }
  {
    ResidueNumbering num;
    num.output[1] = {1};
    std::vector<int> resIdx = {0, 1};
    std::vector<int> outIdx;
    expectRuntimeError([&] {
      af2_detail::applyAf2ResidueNumbering({"AC"}, num, resIdx, outIdx);
    }, "residueNumbering length differs", "applyResidueNumbering short output");
  }
  {
    ResidueNumbering num;
    std::vector<int> resIdx = {0};
    std::vector<int> outIdx;
    expectRuntimeError([&] {
      af2_detail::applyAf2ResidueNumbering({"AC"}, num, resIdx, outIdx);
    }, "exceeds alignment length", "applyResidueNumbering short residueIndex");
  }

  // 2d. Positive control: valid numbering populates residueIndex and outputResidueIndex.
  {
    ResidueNumbering num;
    num.model[1] = {10, 12};
    num.output[1] = {-5, 100};
    std::vector<int> resIdx = {0, 1};
    std::vector<int> outIdx;
    af2_detail::applyAf2ResidueNumbering({"AC"}, num, resIdx, outIdx);
    check(resIdx.size() == 2 && resIdx[0] == 9 && resIdx[1] == 11, "applyResidueNumbering positive model");
    check(outIdx.size() == 2 && outIdx[0] == -6 && outIdx[1] == 99, "applyResidueNumbering positive output");
  }
}

void testComplexA3mHeaderParser() {
  using namespace lf;

  // 3a. Direct unit checks (overflowing integers must not trigger sscanf UB).
  check(af2_detail::isColabFoldComplexA3mHeader("#100,200\t1,1\n>q\nAAA\n"), "standard heteromer header");
  check(af2_detail::isColabFoldComplexA3mHeader("#100\t2\n>q\nAAA\n"), "standard homomer header");
  check(!af2_detail::isColabFoldComplexA3mHeader("#100\t1\n>q\nAAA\n"), "monomer #100\\t1 is not complex");
  check(!af2_detail::isColabFoldComplexA3mHeader(">query\nGSA\n"), "plain FASTA is not complex");
  check(!af2_detail::isColabFoldComplexA3mHeader(""), "empty string is not complex");
  check(!af2_detail::isColabFoldComplexA3mHeader("#abc,1\n"), "non-numeric header is not complex");
  check(af2_detail::isColabFoldComplexA3mHeader("#99999999999999999999999,1\n>q\nAAA\n"),
        "overflowing first int with comma detected as complex");
  check(af2_detail::isColabFoldComplexA3mHeader("#10\t99999999999999999999999\n>q\nAAA\n"),
        "overflowing copies int with tab detected as complex");
  check(!af2_detail::isColabFoldComplexA3mHeader("#10\t-99999999999999999999999\n>q\nAAA\n"),
        "overflowing negative copies is not > 1");

  // 3b. End-to-end exportAf2 with crafted overflowing complex header and valid monomer "#3\t1" header.
  const fs::path origCwd = fs::current_path();
  const fs::path tmp = fs::temp_directory_path() / ("af2_export_bounds_ub_" + std::to_string(getpid()));
  fs::remove_all(tmp);
  fs::create_directories(tmp / "w_mono");
  fs::current_path(tmp);
  struct Cleanup {
    fs::path cwd, dir;
    ~Cleanup() {
      std::error_code ec;
      fs::current_path(cwd, ec);
      fs::remove_all(dir, ec);
    }
  } cleanup{origCwd, tmp};

  writeFile("w_mono/model.idx", "m meta/multimer 0\n");
  writeFile("w_mono/model.bin", "");
  writeFile("overflow_comma.a3m", "#99999999999999999999,1\n>q\nGSA\n");
  writeFile("overflow_tab.a3m", "#3\t99999999999999999999\n>q\nGSA\n");
  writeFile("mono_header.a3m", "#3\t1\n>q\nGSA\n>h\nGTA\n");

  expectRuntimeError([&] {
    (void)lf::exportAf2(lf::Args({"out", "--weights=w_mono", "--recycles=0", "--a3m=overflow_comma.a3m"}));
  }, "ColabFold complex", "exportAf2 overflowing comma header");

  expectRuntimeError([&] {
    (void)lf::exportAf2(lf::Args({"out", "--weights=w_mono", "--recycles=0", "--a3m=overflow_tab.a3m"}));
  }, "ColabFold complex", "exportAf2 overflowing tab header");

  const auto okMono = lf::exportAf2(lf::Args({"out", "--weights=w_mono", "--recycles=0", "--a3m=mono_header.a3m"}));
  check(!okMono.entries.list.empty(), "exportAf2 accepts monomer #3\\t1 A3M header");
}

void testBitplaneShiftSafety() {
  using namespace lf::af2_detail;

  // 4a. Scalar 64-wide bitplanes with nPlanes == 32 (bit 31 set) previously triggered (1 << 31) UB.
  {
    std::vector<uint64_t> planes(32, 0ULL);
    planes[31] = (1ULL << 5);
    planes[0] = (1ULL << 5);
    int score = 0;
    uint64_t mask = 0;
    const int idx = argmaxBitplanes64(planes.data(), 32, ~0ULL, score, mask);
    check(idx == 5, "argmaxBitplanes64 idx with b==31");
    check(mask == (1ULL << 5), "argmaxBitplanes64 mask with b==31");
    check(static_cast<uint32_t>(score) == ((1u << 31) | 1u), "argmaxBitplanes64 score with b==31");

    const uint64_t eq = eqBitplanes64(planes.data(), 32, ~0ULL, score);
    check(eq == (1ULL << 5), "eqBitplanes64 matches b==31 score");
  }

  // 4b. nPlanes == 33 (b == 32) must not trigger shift-width >= 32 UB.
  {
    std::vector<uint64_t> planes(33, 0ULL);
    planes[32] = (1ULL << 3);
    planes[2] = (1ULL << 3);
    int score = 0;
    uint64_t mask = 0;
    const int idx = argmaxBitplanes64(planes.data(), 33, ~0ULL, score, mask);
    check(idx == 3 && mask == (1ULL << 3), "argmaxBitplanes64 nPlanes=33 no UB");
    (void)eqBitplanes64(planes.data(), 33, ~0ULL, score);
  }

  // 4c. Zero-length fillFloatVal with null dst must not invoke std::memset(nullptr, 0, 0) UB.
  fillFloatVal(nullptr, 0, 0.0f, true);
  fillFloatVal(nullptr, 0, 1.0f, true);

#if LF_AF2_X86_AVX2
  if (af2HasAvx2()) {
    alignas(32) uint64_t planes256[32 * 4] = {0};
    planes256[31 * 4 + 2] = (1ULL << 7);
    planes256[0 * 4 + 2] = (1ULL << 7);
    const uint64_t valid[4] = {~0ULL, ~0ULL, ~0ULL, ~0ULL};
    uint64_t outMask[4] = {0};
    int score = 0;
    const int idx = argmaxBitplanes256(planes256, 32, valid, score, outMask);
    check(idx == 128 + 7, "argmaxBitplanes256 idx with b==31");
    check(static_cast<uint32_t>(score) == ((1u << 31) | 1u), "argmaxBitplanes256 score with b==31");

    uint64_t eqMask[4] = {0};
    eqBitplanes256(planes256, 32, valid, score, eqMask);
    check(eqMask[0] == 0 && eqMask[1] == 0 && eqMask[2] == (1ULL << 7) && eqMask[3] == 0,
          "eqBitplanes256 matches b==31 score");
  }
#endif
}

}  // namespace

int main() {
  lf::search::msaServer() = "http://offline test";
  testCheckAf2BondsBoundsAndOverflow();
  testApplyResidueNumberingGuards();
  testComplexA3mHeaderParser();
  testBitplaneShiftSafety();

  if (gFailed) {
    std::fprintf(stderr, "af2_export_bounds_and_ub_test: %d failure(s)\n", gFailed);
    return 1;
  }
  std::printf("af2_export_bounds_and_ub_test: ok\n");
  return 0;
}
