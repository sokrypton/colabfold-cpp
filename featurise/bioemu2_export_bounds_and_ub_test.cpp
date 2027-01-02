// Standalone ASan/UBSan regression test for bounds, overflow, and validation hardening in featurise/bioemu2_export.h.
// Compile:
//   g++ -std=c++17 -O2 -g -ffp-contract=off -fsanitize=address,undefined,float-cast-overflow \
//       -fno-sanitize-recover=all -Ifeaturise featurise/bioemu2_export_bounds_and_ub_test.cpp -ldl -o /tmp/bioemu2_export_ub_test
#include "bioemu2_export.h"

#include <chrono>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;

static void require(bool ok, const char* what) {
  if (!ok) {
    std::fprintf(stderr, "bioemu2_export_bounds_and_ub_test FAIL: %s\n", what);
    std::exit(1);
  }
}

template <class Fn>
static void expectRuntimeError(Fn&& fn, const char* substr, const char* label) {
  try {
    fn();
  } catch (const std::runtime_error& e) {
    if (substr && substr[0] != '\0' && std::string(e.what()).find(substr) == std::string::npos) {
      std::fprintf(stderr, "bioemu2_export_bounds_and_ub_test FAIL [%s]: got '%s', expected substring '%s'\n",
                   label, e.what(), substr);
      std::exit(1);
    }
    return;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "bioemu2_export_bounds_and_ub_test FAIL [%s]: expected std::runtime_error, got %s\n",
                 label, e.what());
    std::exit(1);
  }
  std::fprintf(stderr, "bioemu2_export_bounds_and_ub_test FAIL [%s]: did not throw\n", label);
  std::exit(1);
}

static fs::path writeTempFile(const fs::path& p, const std::string& content) {
  std::ofstream f(p);
  require(static_cast<bool>(f), "write temp file");
  f << content;
  return p;
}

int main() {
  const uint64_t nonce =
      (uint64_t)std::chrono::steady_clock::now().time_since_epoch().count() ^ ((uint64_t)std::random_device{}() << 32);
  const fs::path tmpRoot = fs::temp_directory_path() / ("bioemu2_export_ub_" + std::to_string(nonce));
  fs::create_directories(tmpRoot);
  struct Cleanup {
    fs::path dir;
    ~Cleanup() {
      std::error_code ec;
      fs::remove_all(dir, ec);
    }
  } cleanup{tmpRoot};

  // 1. splitA3mByChains: negative and INT_MIN lengths must not trigger signed-int underflow UB.
  {
    const std::string a3m = ">q\nACDEF\n>s1\nACDEF\n";
    const auto negSplit = lf::bioemu2x::splitA3mByChains(a3m, {INT_MIN, 2, -5, 3});
    require(negSplit.size() == 4, "splitA3mByChains neg lengths count");
    require(negSplit[0] == ">q\n\n>s1\n\n", "splitA3mByChains INT_MIN chain stays empty");
    require(negSplit[1] == ">q\nAC\n>s1\nAC\n", "splitA3mByChains chain 1 gets 2 cols");
    require(negSplit[2] == ">q\n\n>s1\n\n", "splitA3mByChains negative chain 2 stays empty");
    require(negSplit[3] == ">q\nDEF\n>s1\nDEF\n", "splitA3mByChains chain 3 gets tail");

    // Zero-length chains preserve exact legacy behavior.
    const auto zeroSplit = lf::bioemu2x::splitA3mByChains(">q\nabAC.deF\n", {0, 2, 0, 1});
    require(zeroSplit.size() == 4, "splitA3mByChains zero lengths count");
    require(zeroSplit[0] == ">q\nab\n", "splitA3mByChains zero chain 0 leading insertions");
    require(zeroSplit[1] == ">q\nAC.de\n", "splitA3mByChains chain 1");
    require(zeroSplit[3] == ">q\nF\n", "splitA3mByChains chain 3");
  }

  // 2. modelSeeds: reject boolean, null, empty/whitespace string, array, and object seeds cleanly.
  {
    const char* badSeeds[] = {
        "[true]",
        "[false]",
        "[null]",
        "[\"\"]",
        "[\"   \"]",
        "[\"NaN\"]",
        "[\"Infinity\"]",
        "[\"42abc\"]",
        "[[]]",
        "[{}]",
        "true",
        "false",
        "\"\"",
        "{}",
        "[-1]",
    };
    int idx = 0;
    for (const char* seedVal : badSeeds) {
      const fs::path jobPath = writeTempFile(
          tmpRoot / ("bad_seed_" + std::to_string(idx++) + ".json"),
          std::string(R"({"name":"badseed","modelSeeds":)") + seedVal +
              R"(,"sequences":[{"protein":{"id":"A","sequence":"ACDE"}}]})");
      expectRuntimeError([&] {
        (void)lf::exportBioemu2(lf::Args({(tmpRoot / "out").string(), "--job=" + jobPath.string()}));
      }, "modelSeeds", seedVal);
    }

    auto findMeta = [](const lf::Entries& entries, const char* key) -> std::string {
      for (const auto& e : entries.list)
        if (e.isMeta() && e.name == key) return e.value;
      return {};
    };

    // Positive controls: numeric and numeric-string seeds still work identically.
    const fs::path okNum = writeTempFile(
        tmpRoot / "ok_seed_num.json",
        R"({"name":"oknum","modelSeeds":[42],"sequences":[{"protein":{"id":"A","sequence":"ACDE"}}]})");
    const auto expNum = lf::exportBioemu2(lf::Args({(tmpRoot / "out").string(), "--job=" + okNum.string()}));
    require(findMeta(expNum.entries, "job.seed") == "42", "numeric modelSeed 42");

    const fs::path okStr = writeTempFile(
        tmpRoot / "ok_seed_str.json",
        R"({"name":"okstr","modelSeeds":["101"],"sequences":[{"protein":{"id":"A","sequence":"ACDE"}}]})");
    const auto expStr = lf::exportBioemu2(lf::Args({(tmpRoot / "out").string(), "--job=" + okStr.string()}));
    require(findMeta(expStr.entries, "job.seed") == "101", "string modelSeed 101");
  }

  // 3. residueNumbering & modelResidueNumbering: short, empty, and int32-overflowing maps throw std::runtime_error cleanly (no UB, no std::out_of_range).
  {
    const fs::path shortOut = writeTempFile(
        tmpRoot / "short_out_num.json",
        R"({"name":"s1","modelSeeds":[1],"sequences":[{"protein":{"id":"A","sequence":"ACDE"}}],"residueNumbering":{"A":[10,11]}})");
    expectRuntimeError([&] {
      (void)lf::exportBioemu2(lf::Args({(tmpRoot / "out").string(), "--job=" + shortOut.string()}));
    }, "residueNumbering", "short residueNumbering");

    const fs::path emptyModel = writeTempFile(
        tmpRoot / "empty_model_num.json",
        R"({"name":"s2","modelSeeds":[1],"sequences":[{"protein":{"id":"A","sequence":"ACDE"}}],"modelResidueNumbering":{"A":[]}})");
    expectRuntimeError([&] {
      (void)lf::exportBioemu2(lf::Args({(tmpRoot / "out").string(), "--job=" + emptyModel.string()}));
    }, "modelResidueNumbering", "empty modelResidueNumbering");

    const fs::path shortModel = writeTempFile(
        tmpRoot / "short_model_num.json",
        R"({"name":"s3","modelSeeds":[1],"sequences":[{"protein":{"id":"A","sequence":"ACDE"}}],"modelResidueNumbering":{"A":[1,2]}})");
    expectRuntimeError([&] {
      (void)lf::exportBioemu2(lf::Args({(tmpRoot / "out").string(), "--job=" + shortModel.string()}));
    }, "modelResidueNumbering", "short modelResidueNumbering");

    const fs::path overflowModel = writeTempFile(
        tmpRoot / "overflow_model_num.json",
        R"({"name":"s4","modelSeeds":[1],"sequences":[{"protein":{"id":"A","sequence":"ACDE"}}],"modelResidueNumbering":{"A":[-2000000000,2000000000,2000000001,2000000002]}})");
    expectRuntimeError([&] {
      (void)lf::exportBioemu2(lf::Args({(tmpRoot / "out").string(), "--job=" + overflowModel.string()}));
    }, "modelResidueNumbering", "out-of-range modelResidueNumbering");

    // Positive control: valid crop numbering still succeeds.
    const fs::path validCrop = writeTempFile(
        tmpRoot / "valid_crop_num.json",
        R"({"name":"okcrop","modelSeeds":[1],"sequences":[{"protein":{"id":"A","sequence":"ACDE"}}],"residueNumbering":{"A":[10,11,15,16]},"modelResidueNumbering":{"A":[10,11,15,16]}})");
    const auto expCrop = lf::exportBioemu2(lf::Args({(tmpRoot / "out").string(), "--job=" + validCrop.string()}));
    require(!expCrop.pdb.empty(), "valid residueNumbering/modelResidueNumbering succeeds");
  }

  // 4. propagationFrame: mismatched F.labels length throws std::runtime_error (not raw std::out_of_range),
  //    and non-finite / overflowing coordinates are rejected cleanly.
  {
    const fs::path cifPath = writeTempFile(
        tmpRoot / "frame_short_labels.cif",
        "data_test\nloop_\n"
        "_atom_site.group_PDB\n_atom_site.label_atom_id\n_atom_site.label_comp_id\n"
        "_atom_site.auth_asym_id\n_atom_site.auth_seq_id\n"
        "_atom_site.Cartn_x\n_atom_site.Cartn_y\n_atom_site.Cartn_z\n"
        "ATOM CA ALA A 1 1.0 2.0 3.0\n"
        "ATOM CB ALA A 1 2.0 3.0 4.0\n");
    lf::bioemu2::Features F;
    F.atomKeys = {{"A", 1, "CA"}, {"A", 1, "CB"}};
    F.labels = {"ALA"};  // shorter than atomKeys
    expectRuntimeError([&] {
      (void)lf::bioemu2x::propagationFrame(cifPath.string(), F, [](const std::string&, int r) { return r; });
    }, "shorter than atomKeys", "propagationFrame short labels");

    const fs::path nanCif = writeTempFile(
        tmpRoot / "frame_nan.cif",
        "data_test\nloop_\n"
        "_atom_site.group_PDB\n_atom_site.label_atom_id\n_atom_site.label_comp_id\n"
        "_atom_site.auth_asym_id\n_atom_site.auth_seq_id\n"
        "_atom_site.Cartn_x\n_atom_site.Cartn_y\n_atom_site.Cartn_z\n"
        "ATOM CA ALA A 1 nan 2.0 3.0\n");
    lf::bioemu2::Features F2;
    F2.atomKeys = {{"A", 1, "CA"}};
    F2.labels = {"ALA"};
    expectRuntimeError([&] {
      (void)lf::bioemu2x::propagationFrame(nanCif.string(), F2, [](const std::string&, int r) { return r; });
    }, "invalid Cartn_x", "propagationFrame NaN coord");
  }

  std::printf("bioemu2_export_bounds_and_ub_test: PASS\n");
  return 0;
}
