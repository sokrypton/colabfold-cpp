// Offline ASan/UBSan regression test for validation, overflow, and lifted-template atomicity in featurise/job.h:
//   1. bondedAtomPairs rejects non-string chain IDs / atom names and empty/blank atom names.
//   2. modelSeeds rejects booleans, null elements, empty/whitespace strings, arrays, and objects,
//      while preserving numeric seeds, FoldBench text seeds ("42"), and top-level modelSeeds: null.
//   3. asymChainLabel uses unsigned size_t arithmetic (no narrowing to signed long on large indices).
//   4. implicitBackboneLink uses 64-bit adjacency check (no INT_MAX + 1 signed overflow UB).
//   5. Lifted template validation throws Refusal (not plain std::runtime_error) and mutates neither
//      *lifted nor parsed when template validation or any later jobFromJson check fails.
//
// Build & run:
//   g++ -std=c++17 -O2 -ffp-contract=off -Wall -Wextra -Werror -fsanitize=address,undefined -fno-sanitize-recover=all -pthread -I featurise featurise/job_validation_and_atomicity_test.cpp -ldl -o /tmp/job_validation_and_atomicity_test && /tmp/job_validation_and_atomicity_test
#include "job.h"

#include <climits>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

int gFailed = 0;

void check(bool cond, const char* msg) {
  if (!cond) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    ++gFailed;
  }
}

void expectRefusal(const std::function<void()>& fn, const char* substr, const char* label) {
  try {
    fn();
  } catch (const lf::Refusal& r) {
    const std::string what = r.what();
    if (!substr || what.find(substr) != std::string::npos) return;
    std::fprintf(stderr, "FAIL (%s): unexpected Refusal \"%s\" (expected \"%s\")\n", label, what.c_str(), substr);
    ++gFailed;
    return;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL (%s): threw non-Refusal std::exception: %s\n", label, e.what());
    ++gFailed;
    return;
  }
  std::fprintf(stderr, "FAIL (%s): expected Refusal containing \"%s\" but succeeded\n", label, substr ? substr : "");
  ++gFailed;
}

void testBondedAtomPairsTypes() {
  using namespace lf;

  // Non-string chain ID (null, number, bool, array) and non-string / empty atom name must be refused.
  const char* badPairs[] = {
      R"([[[null, 1, "CA"], ["A", 2, "CA"]]])",
      R"([[[123, 1, "CA"], ["A", 2, "CA"]]])",
      R"([[[true, 1, "CA"], ["A", 2, "CA"]]])",
      R"([[["A", 1, null], ["A", 2, "CA"]]])",
      R"([[["A", 1, 42], ["A", 2, "CA"]]])",
      R"([[["A", 1, true], ["A", 2, "CA"]]])",
      R"([[["A", 1, ""], ["A", 2, "CA"]]])",
      R"([[["A", 1, "   "], ["A", 2, "CA"]]])",
      R"([[["A", 1, "CA"], ["A", 2, ""]]])",
      R"([[["A", 1, "CA"], ["A", 2, []]]])",
  };
  for (const char* pairs : badPairs) {
    const std::string text = std::string(R"({
      "name": "bad_bond",
      "sequences": [{"protein": {"id": "A", "sequence": "ACDE"}}],
      "bondedAtomPairs": )") + pairs + "}";
    expectRefusal([&] { (void)jobFromJson(text); }, "an atom is [chain, residue, atom]", pairs);
  }

  // Positive control: valid bondedAtomPairs continues to work.
  {
    const std::string ok = R"({
      "name": "ok_bond",
      "sequences": [{"protein": {"id": "A", "sequence": "ACDE"}}],
      "bondedAtomPairs": [[["A", 1, "C"], ["A", 2, "N"]]]
    })";
    const Job job = jobFromJson(ok);
    const Expanded ex = expandEntities(job.entities);
    check(ex.bonds.size() == 1 && ex.bonds[0].from.hasAtom && ex.bonds[0].from.atom == "C"
              && ex.bonds[0].to.hasAtom && ex.bonds[0].to.atom == "N",
          "valid bondedAtomPairs positive control");
  }
}

void testModelSeedsValidation() {
  using namespace lf;

  // Coerced non-numeric JSON types must be refused (previously jsToNumber turned them into 0 or 1).
  for (const char* badSeed : {"[true]", "[false]", "[null]", R"([""])", R"(["   "])", "[[]]", "[{}]",
                              "true", "false", R"("")", R"("  ")", "{}"}) {
    const std::string text = std::string(R"({
      "name": "bad_seed",
      "modelSeeds": )") + badSeed + R"(,
      "sequences": [{"protein": {"id": "A", "sequence": "ACDE"}}]
    })";
    expectRefusal([&] { (void)jobFromJson(text); }, "seed ", badSeed);
  }

  // Positive controls: integer, fractional (floored), FoldBench numeric string ("42"), top-level null, empty [].
  {
    const Job j1 = jobFromJson(R"({"name":"s1","modelSeeds":[42,66],"sequences":[{"protein":{"id":"A","sequence":"ACDE"}}]})");
    check(j1.hasSeed && j1.seed == 42.0, "modelSeeds [42,66]");

    const Job j2 = jobFromJson(R"({"name":"s2","modelSeeds":["42","66"],"sequences":[{"protein":{"id":"A","sequence":"ACDE"}}]})");
    check(j2.hasSeed && j2.seed == 42.0, "modelSeeds FoldBench string array [\"42\",\"66\"]");

    const Job j3 = jobFromJson(R"({"name":"s3","modelSeeds":"42","sequences":[{"protein":{"id":"A","sequence":"ACDE"}}]})");
    check(j3.hasSeed && j3.seed == 42.0, "modelSeeds scalar string \"42\"");

    const Job j4 = jobFromJson(R"({"name":"s4","modelSeeds":[0],"sequences":[{"protein":{"id":"A","sequence":"ACDE"}}]})");
    check(j4.hasSeed && j4.seed == 0.0, "modelSeeds [0]");

    const Job j5 = jobFromJson(R"({"name":"s5","modelSeeds":[1.5],"sequences":[{"protein":{"id":"A","sequence":"ACDE"}}]})");
    check(j5.hasSeed && j5.seed == 1.0, "modelSeeds fractional floored");

    const Job j6 = jobFromJson(R"({"name":"s6","modelSeeds":null,"sequences":[{"protein":{"id":"A","sequence":"ACDE"}}]})");
    check(!j6.hasSeed, "top-level modelSeeds: null treated as absent");

    const Job j7 = jobFromJson(R"({"name":"s7","modelSeeds":[],"sequences":[{"protein":{"id":"A","sequence":"ACDE"}}]})");
    check(!j7.hasSeed, "modelSeeds: [] treated as no seed");
  }
}

void testAsymChainLabelAndBackboneOverflow() {
  using namespace lf;

  check(asymChainLabel(0) == "A", "asymChainLabel(0) == A");
  check(asymChainLabel(25) == "Z", "asymChainLabel(25) == Z");
  check(asymChainLabel(26) == "AA", "asymChainLabel(26) == AA");
  check(asymChainLabel(701) == "ZZ", "asymChainLabel(701) == ZZ");
  check(asymChainLabel(702) == "AAA", "asymChainLabel(702) == AAA");

  // Large size_t values > INT32_MAX and > LONG_MAX must produce non-empty uppercase A-Z labels without wrapping.
  for (size_t idx : {static_cast<size_t>(0x80000000ULL),
                     static_cast<size_t>(std::numeric_limits<long>::max()) + 1u,
                     std::numeric_limits<size_t>::max()}) {
    const std::string lbl = asymChainLabel(idx);
    bool allAZ = !lbl.empty();
    for (char c : lbl) if (c < 'A' || c > 'Z') allAZ = false;
    check(allAZ, "asymChainLabel large size_t yields non-empty A-Z label");
  }

  // implicitBackboneLink with INT_MAX must not trigger signed INT_MAX + 1 UB.
  check(!implicitBackboneLink("protein", 'A', 'C', false, false, INT_MAX, "C", INT_MAX, "N"),
        "implicitBackboneLink INT_MAX no UB");
  check(implicitBackboneLink("protein", 'A', 'C', false, false, 1, "C", 2, "N"),
        "implicitBackboneLink positive control");
}

void testLiftedTemplateRefusalAndAtomicity() {
  using namespace lf;

  // 5a. Malformed template in second chain must throw Refusal and leave both *lifted and parsed untouched.
  {
    const std::string text = R"({
      "dialect": "alphafold3",
      "version": 2,
      "name": "partial_tpl_fail",
      "modelSeeds": [1],
      "sequences": [
        {"protein": {"id": "A", "sequence": "ACDEF", "templates": [{"mmcif": "data_T\n_atom_site.id 1\n"}]}},
        {"protein": {"id": "B", "sequence": "GHIKL", "templates": [{"mmcif": ""}]}}
      ]
    })";
    Json doc = parseJobJson(text);
    std::vector<std::vector<JobTemplate>> lifted;
    expectRefusal([&] { (void)jobFromJson(doc, &lifted); }, "give the mmCIF inline",
                  "lifted empty mmcif throws Refusal");
    check(lifted.empty(), "lifted remains empty after template validation failure");
    const Json* seq0Body = &doc.get("sequences")->a[0].o[0].second;
    check(seq0Body->get("templates") != nullptr, "parsed chain A templates preserved after template failure");
  }

  // 5b. Non-boolean coordinateTarget and mismatched queryIndices/templateIndices throw Refusal.
  {
    Json doc1 = parseJobJson(R"({
      "dialect": "alphafold3", "version": 2, "name": "bad_ct", "modelSeeds": [1],
      "sequences": [{"protein": {"id": "A", "sequence": "ACDEF",
        "templates": [{"mmcif": "data_T\n_atom_site.id 1\n", "coordinateTarget": "yes"}]}}]
    })");
    std::vector<std::vector<JobTemplate>> lifted;
    expectRefusal([&] { (void)jobFromJson(doc1, &lifted); }, "coordinateTarget must be boolean",
                  "lifted bad coordinateTarget throws Refusal");
    check(lifted.empty(), "lifted empty after bad coordinateTarget");

    Json doc2 = parseJobJson(R"({
      "dialect": "alphafold3", "version": 2, "name": "bad_idx", "modelSeeds": [1],
      "sequences": [{"protein": {"id": "A", "sequence": "ACDEF",
        "templates": [{"mmcif": "data_T\n_atom_site.id 1\n", "queryIndices": [0], "templateIndices": [0, 1]}]}}]
    })");
    expectRefusal([&] { (void)jobFromJson(doc2, &lifted); }, "two lists of one length",
                  "lifted mismatched indices throws Refusal");
    check(lifted.empty(), "lifted empty after mismatched indices");
  }

  // 5c. Later jobFromJson refusal (e.g. bad modelSeeds) must ALSO leave both *lifted and parsed untouched!
  {
    const std::string text = R"({
      "dialect": "alphafold3",
      "version": 2,
      "name": "later_fail",
      "modelSeeds": [false],
      "sequences": [
        {"protein": {"id": "A", "sequence": "ACDEF", "templates": [{"mmcif": "data_T\n_atom_site.id 1\n"}]}}
      ]
    })";
    Json doc = parseJobJson(text);
    std::vector<std::vector<JobTemplate>> lifted;
    expectRefusal([&] { (void)jobFromJson(doc, &lifted); }, "seed false",
                  "later refusal after valid lifted template");
    check(lifted.empty(), "lifted remains empty after later jobFromJson refusal");
    const Json* seq0Body = &doc.get("sequences")->a[0].o[0].second;
    check(seq0Body->get("templates") != nullptr, "parsed templates preserved after later jobFromJson refusal");
  }

  // 5d. Positive control: valid job commits *lifted and strips templates from parsed body.
  {
    const std::string text = R"({
      "dialect": "alphafold3",
      "version": 2,
      "name": "lifted_ok",
      "modelSeeds": [7],
      "sequences": [
        {"protein": {"id": "A", "sequence": "ACDEF", "templates": [
          {"mmcif": "data_T0\n_atom_site.id 1\n"},
          {"mmcif": "data_T1\n_atom_site.id 1\n"}
        ]}}
      ]
    })";
    Json doc = parseJobJson(text);
    std::vector<std::vector<JobTemplate>> lifted;
    const Job job = jobFromJson(doc, &lifted);
    check(job.entities.size() == 1 && !job.entities[0].templ.has_value(), "lifted_ok entity has no inline templ");
    check(lifted.size() == 2 && lifted[0].size() == 1 && lifted[1].size() == 1, "lifted_ok committed both templates");
    const Json* seq0Body = &doc.get("sequences")->a[0].o[0].second;
    check(seq0Body->get("templates") == nullptr, "lifted_ok erased templates from parsed body on success");
  }
}

}  // namespace

int main() {
  testBondedAtomPairsTypes();
  testModelSeedsValidation();
  testAsymChainLabelAndBackboneOverflow();
  testLiftedTemplateRefusalAndAtomicity();

  if (gFailed) {
    std::fprintf(stderr, "job_validation_and_atomicity_test: %d failure(s)\n", gFailed);
    return 1;
  }
  std::printf("job_validation_and_atomicity_test: ok\n");
  return 0;
}
