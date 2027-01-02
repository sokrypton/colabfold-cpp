// Offline ASan/UBSan regression test for residueNumbering/modelResidueNumbering guards in featurise/folding_output.h:
//   1. numbered() and numberedFromMap() reject non-array chain values with std::runtime_error,
//      and reject position < 1 (including INT32_MIN) and OOB with std::out_of_range without negative->size_t wrap.
//   2. publishCif() rejects non-array or truncated residueNumbering arrays cleanly.
//   3. prepareFinalizeOne() rejects non-array modelResidueNumbering / residueNumbering, ignores non-numeric
//      entries in modelResidueNumbering (preventing string/null matching residue 0), and rejects OOB positions.
//
// Build & run:
//   g++ -std=c++17 -O2 -ffp-contract=off -Wall -Wextra -Werror -fsanitize=address,undefined -fno-sanitize-recover=all -I featurise featurise/folding_output_numbered_safety_test.cpp -o /tmp/folding_output_numbered_safety_test && /tmp/folding_output_numbered_safety_test
#include "folding_output.h"

#include <climits>
#include <cstdio>
#include <filesystem>
#include <functional>
#include <stdexcept>
#include <string>
#include <unistd.h>

namespace {

int gFailed = 0;

void check(bool cond, const char* msg) {
  if (!cond) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    ++gFailed;
  }
}

template <class Ex>
void expectThrows(const std::function<void()>& fn, const char* substr, const char* label) {
  try {
    fn();
  } catch (const Ex& e) {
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
  std::fprintf(stderr, "FAIL (%s): expected exception \"%s\" but succeeded\n", label, substr ? substr : "");
  ++gFailed;
}

lf::input::Block makeTwoResBlock() {
  lf::input::Block b;
  auto& sites = b["atom_site"];
  auto add = [&](int id, int res, const char* atom, const char* comp, const char* elem) {
    sites["id"].push_back(std::to_string(id));
    sites["label_asym_id"].push_back("A");
    sites["label_seq_id"].push_back(std::to_string(res));
    sites["auth_seq_id"].push_back(std::to_string(res));
    sites["label_atom_id"].push_back(atom);
    sites["label_comp_id"].push_back(comp);
    sites["type_symbol"].push_back(elem);
    sites["pdbx_PDB_ins_code"].push_back("?");
    sites["Cartn_x"].push_back("0.0");
    sites["Cartn_y"].push_back("0.0");
    sites["Cartn_z"].push_back("0.0");
    sites["B_iso_or_equiv"].push_back("90.0");
  };
  add(1, 1, "C", "ALA", "C");
  add(2, 2, "N", "GLY", "N");
  auto& conn = b["struct_conn"];
  conn["id"].push_back("c1");
  conn["conn_type_id"].push_back("covale");
  conn["pdbx_value_order"].push_back("sing");
  conn["ptnr1_label_asym_id"].push_back("A");
  conn["ptnr1_auth_seq_id"].push_back("1");
  conn["ptnr1_label_atom_id"].push_back("C");
  conn["ptnr2_label_asym_id"].push_back("A");
  conn["ptnr2_auth_seq_id"].push_back("2");
  conn["ptnr2_label_atom_id"].push_back("N");
  return b;
}

void testNumberedAndNumberedFromMap() {
  using namespace lf::input;

  // Non-object (non-null) top-level residueNumbering map must throw std::runtime_error (not silently fallback).
  for (const char* badMap : {R"("oops")", "[1,2]", "42", "true"}) {
    const auto job = json(std::string(R"({"residueNumbering":)") + badMap + "}");
    const auto* rn = job.get("residueNumbering");
    expectThrows<std::runtime_error>([&] { (void)numbered(job, "residueNumbering", "A", 1); },
                                     "expected object", "numbered non-object map");
    expectThrows<std::runtime_error>([&] { (void)out_detail::numberedFromMap(rn, "residueNumbering", "A", 1); },
                                     "expected object", "numberedFromMap non-object map");
  }
  // Explicit null top-level residueNumbering is treated as absent.
  {
    const auto jobNull = json(R"({"residueNumbering":null})");
    check(numbered(jobNull, "residueNumbering", "A", 5) == 5, "numbered null map fallback");
    check(out_detail::numberedFromMap(jobNull.get("residueNumbering"), "residueNumbering", "A", 5) == 5,
          "numberedFromMap null map fallback");
  }

  // Non-array chain values must throw std::runtime_error (not misleading vector::_M_range_check).
  for (const char* badVal : {R"("bad")", "42", "{}", "null", "true"}) {
    const auto job = json(std::string(R"({"residueNumbering":{"A":)") + badVal + "}}");
    const auto* rn = job.get("residueNumbering");
    expectThrows<std::runtime_error>([&] { (void)numbered(job, "residueNumbering", "A", 1); },
                                     "expected array", "numbered non-array");
    expectThrows<std::runtime_error>([&] { (void)out_detail::numberedFromMap(rn, "residueNumbering", "A", 1); },
                                     "expected array", "numberedFromMap non-array");
  }

  // position < 1 (including INT32_MIN) and OOB must throw std::out_of_range cleanly.
  const auto job = json(R"({"residueNumbering":{"A":[101,102]}})");
  const auto* rn = job.get("residueNumbering");
  for (int bad : {INT32_MIN, -100, -1, 0, 3, INT32_MAX}) {
    expectThrows<std::out_of_range>([&] { (void)numbered(job, "residueNumbering", "A", bad); },
                                    "out of range", "numbered OOB");
    expectThrows<std::out_of_range>([&] { (void)out_detail::numberedFromMap(rn, "residueNumbering", "A", bad); },
                                    "out of range", "numberedFromMap OOB");
  }

  // Positive controls.
  check(numbered(job, "residueNumbering", "A", 1) == 101, "numbered valid pos 1");
  check(numbered(job, "residueNumbering", "B", 7) == 7, "numbered absent chain fallback");
  check(out_detail::numberedFromMap(rn, "residueNumbering", "A", 2) == 102, "numberedFromMap valid pos 2");
  check(out_detail::numberedFromMap(nullptr, "residueNumbering", "A", 5) == 5, "numberedFromMap null map fallback");
}

void testPublishCifAndFinalizeGuards() {
  using namespace lf::input;

  // publishCif with non-array or truncated residueNumbering.
  {
    Block b = makeTwoResBlock();
    const auto jobBadType = json(R"({"sequences":[{"protein":{"id":"A","sequence":"AG"}}],"residueNumbering":{"A":"oops"}})");
    expectThrows<std::runtime_error>([&] { publishCif(b, jobBadType, {{"A", "A"}}); },
                                     "expected array", "publishCif non-array residueNumbering");

    Block b2 = makeTwoResBlock();
    const auto jobShort = json(R"({"sequences":[{"protein":{"id":"A","sequence":"AG"}}],"residueNumbering":{"A":[101]}})");
    expectThrows<std::out_of_range>([&] { publishCif(b2, jobShort, {{"A", "A"}}); },
                                    "length shorter than sequence", "publishCif short residueNumbering");
  }

  // prepareFinalizeOne with non-array modelResidueNumbering, non-array residueNumbering,
  // and non-numeric entry in modelResidueNumbering (must not falsely match token residue 0).
  namespace fs = std::filesystem;
  const fs::path tmpDir = fs::temp_directory_path() / ("folding_output_numbered_safety_" + std::to_string(getpid()));
  fs::remove_all(tmpDir);
  fs::create_directories(tmpDir);
  struct Cleanup {
    fs::path dir;
    ~Cleanup() { std::error_code ec; fs::remove_all(dir, ec); }
  } cleanup{tmpDir};

  const fs::path cifPath = tmpDir / "sample.cif";
  const fs::path confPath = tmpDir / "sample_confidences.json";
  const fs::path sumPath = tmpDir / "sample_summary_confidences.json";
  write(cifPath,
        "data_S\nloop_\n"
        "_atom_site.group_PDB\n_atom_site.id\n_atom_site.type_symbol\n_atom_site.label_atom_id\n"
        "_atom_site.label_alt_id\n_atom_site.label_comp_id\n_atom_site.label_asym_id\n"
        "_atom_site.label_entity_id\n_atom_site.label_seq_id\n_atom_site.pdbx_PDB_ins_code\n"
        "_atom_site.Cartn_x\n_atom_site.Cartn_y\n_atom_site.Cartn_z\n_atom_site.occupancy\n"
        "_atom_site.B_iso_or_equiv\n_atom_site.auth_seq_id\n_atom_site.auth_comp_id\n"
        "_atom_site.auth_asym_id\n_atom_site.pdbx_PDB_model_num\n"
        "ATOM 1 N N . ALA A 1 1 ? 0.0 0.0 0.0 1.0 90.0 1 ALA A 1\n");
  write(confPath, R"({"token_chain_ids":["A"],"token_res_ids":[0],"pae":[[0.0]]})");
  write(sumPath, R"({"ranking_score":0.5})");

  // Non-numeric "x" in modelResidueNumbering has .n == 0.0; must NOT match token_res_id 0!
  {
    const auto jobStrModel = json(R"({"sequences":[{"protein":{"id":"A","sequence":"A"}}],"modelResidueNumbering":{"A":["x"]}})");
    expectThrows<std::runtime_error>([&] {
      (void)prepareFinalizeOne(jobStrModel, nullptr, nullptr, cifPath, "af3");
    }, "Token residue absent", "prepareFinalizeOne non-numeric modelResidueNumbering must not match 0");
  }

  // Non-array modelResidueNumbering and residueNumbering.
  {
    const auto jobBadModel = json(R"({"sequences":[{"protein":{"id":"A","sequence":"A"}}],"modelResidueNumbering":{"A":123}})");
    expectThrows<std::runtime_error>([&] {
      (void)prepareFinalizeOne(jobBadModel, nullptr, nullptr, cifPath, "af3");
    }, "expected array", "prepareFinalizeOne non-array modelResidueNumbering");

    write(confPath, R"({"token_chain_ids":["A"],"token_res_ids":[1],"pae":[[0.0]]})");
    const auto jobBadOut = json(R"({"sequences":[{"protein":{"id":"A","sequence":"A"}}],"residueNumbering":{"A":"bad"}})");
    expectThrows<std::runtime_error>([&] {
      (void)prepareFinalizeOne(jobBadOut, nullptr, nullptr, cifPath, "af3");
    }, "expected array", "prepareFinalizeOne non-array residueNumbering");
  }
}

}  // namespace

int main() {
  testNumberedAndNumberedFromMap();
  testPublishCifAndFinalizeGuards();

  if (gFailed) {
    std::fprintf(stderr, "folding_output_numbered_safety_test: %d failure(s)\n", gFailed);
    return 1;
  }
  std::printf("folding_output_numbered_safety_test: ok\n");
  return 0;
}
