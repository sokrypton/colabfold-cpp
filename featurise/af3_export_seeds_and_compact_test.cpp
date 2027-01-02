// Standalone regression test for lf::af3_export_detail::RawSparseSink::compact and exportAf3's modelSeeds reading in
// featurise/af3_export.h.
//
// Build & run:
//   g++ -std=c++17 -O1 -g -Wall -Wextra -fsanitize=address,undefined,float-cast-overflow -fno-sanitize-recover=all -DLF_PHYS_GUIDE=1 -Ifeaturise featurise/af3_export_seeds_and_compact_test.cpp -pthread -ldl -o /tmp/af3_export_seeds_and_compact_test && /tmp/af3_export_seeds_and_compact_test
#ifndef LF_PHYS_GUIDE
#define LF_PHYS_GUIDE 1
#endif
#include "af3_export.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <system_error>
#include <unistd.h>
#include <utility>
#include <vector>

namespace {

using lf::af3_export_detail::RawSparseSink;
using lf::af3_export_detail::SparseScratchPool;

int gChecks = 0;

// (thrown, not std::exit: exit would skip TempDir's destructor and leave the directory behind)
struct Failure : std::logic_error { using std::logic_error::logic_error; };

void check(bool ok, const std::string& what) {
  ++gChecks;
  if (!ok) throw Failure(what);
}

// The refusal must name its own guard: a throw alone would also pass on some other refusal further on.
template <class Fn>
void expectRefusal(Fn&& fn, const std::string& needle, const std::string& label) {
  std::string got;
  bool threw = false;
  try {
    fn();
  } catch (const std::exception& e) {
    threw = true;
    got = e.what();
  }
  check(threw, label + ": expected a refusal naming \"" + needle + "\", but nothing was thrown");
  check(got.find(needle) != std::string::npos, label + ": expected a refusal naming \"" + needle + "\", got \"" + got + "\"");
}

template <class Fn>
void expectRefusalAny(Fn&& fn, const std::string& needleA, const std::string& needleB, const std::string& label) {
  std::string got;
  bool threw = false;
  try {
    fn();
  } catch (const std::exception& e) {
    threw = true;
    got = e.what();
  }
  check(threw, label + ": expected a refusal naming \"" + needleA + "\" or \"" + needleB + "\", but nothing was thrown");
  check(got.find(needleA) != std::string::npos || got.find(needleB) != std::string::npos,
        label + ": expected a refusal naming \"" + needleA + "\" or \"" + needleB + "\", got \"" + got + "\"");
}

struct TempDir {
  std::filesystem::path path;
  TempDir() {
    std::string tmpl = (std::filesystem::temp_directory_path() /
                        ("af3_seeds_compact_" + std::to_string(getpid()) + "_XXXXXX")).string();
    if (::mkdtemp(tmpl.data()) == nullptr) throw std::runtime_error("mkdtemp failed for " + tmpl);
    path = tmpl;
  }
  ~TempDir() {
    std::error_code ec;
    std::filesystem::remove_all(path, ec);
  }
  TempDir(const TempDir&) = delete;
  TempDir& operator=(const TempDir&) = delete;
};

// ---------------------------------------------------------------- RawSparseSink::compact

int idxAt(size_t i) { return (int)i * 3 + 1; }
float valAt(size_t i) { return (float)i * 0.5f + 0.25f; }

void fillSink(RawSparseSink& s, size_t idxCount, size_t valCount) {
  s.idx.allocate(idxCount);
  s.val.allocate(valCount);
  for (size_t i = 0; i < idxCount; ++i) s.idx.asInt()[i] = idxAt(i);
  for (size_t i = 0; i < valCount; ++i) s.val.asFloat()[i] = valAt(i);
}

void expectCompactRefusal(size_t idxCount, size_t valCount, size_t rows, int maxNz, int K,
                          const std::string& needle, const std::string& label) {
  RawSparseSink s;
  fillSink(s, idxCount, valCount);
  expectRefusal([&]() { s.compact(rows, maxNz, K); }, needle, label);
  check(s.idx.size() == idxCount && s.val.size() == valCount, label + ": a refused compact leaves the buffers alone");
}

void expectCompacted(size_t rows, int maxNz, int K) {
  const std::string label = "compact rows=" + std::to_string(rows) + " maxNz=" + std::to_string(maxNz) +
                            " K=" + std::to_string(K);
  const size_t before = rows * (size_t)maxNz, after = rows * (size_t)K;
  SparseScratchPool pool;
  RawSparseSink s;
  s.pool = &pool;
  fillSink(s, before, before);
  const int* oldIdx = s.idx.asInt();
  const float* oldVal = s.val.asFloat();
  s.compact(rows, maxNz, K);

  check(s.idx.size() == after && s.val.size() == after, label + ": compacted sizes");
  bool same = true;
  for (size_t r = 0; r < rows; ++r)
    for (size_t k = 0; k < (size_t)K; ++k) {
      const size_t from = r * (size_t)maxNz + k, to = r * (size_t)K + k;
      same = same && s.idx.asInt()[to] == idxAt(from) && s.val.asFloat()[to] == valAt(from);
    }
  check(same, label + ": each row keeps its first K indices and values");
  check(pool.idx.size() == before && pool.val.size() == before, label + ": old buffers' sizes in the pool");
  check(pool.idx.asInt() == oldIdx && pool.val.asFloat() == oldVal, label + ": the old buffers themselves move to the pool");
}

void testCompact() {
  const std::string negative = "negative K or maxNz", overflow = "size overflow", tooShort = "source buffer shorter";
  expectCompactRefusal(8, 8, 2, 4, -1, negative, "compact K=-1");
  expectCompactRefusal(8, 8, 2, -1, 0, negative, "compact maxNz=-1 K=0");
  expectCompactRefusal(8, 8, 2, -2, -1, negative, "compact maxNz=-2 K=-1");
  expectCompactRefusal(8, 8, std::numeric_limits<size_t>::max() / 2, 4, 1, overflow, "compact rows * maxNz overflow");
  expectCompactRefusal(8, 8, std::numeric_limits<size_t>::max() / 2, 4, 4, overflow,
                       "compact rows * maxNz overflow when K == maxNz");
  expectCompactRefusal(4, 8, 2, 4, 2, tooShort, "compact short idx");
  expectCompactRefusal(8, 4, 2, 4, 2, tooShort, "compact short val");
  expectCompactRefusal(4, 8, 2, 4, 4, tooShort, "compact short idx when K == maxNz");
  expectCompactRefusal(8, 4, 2, 4, 4, tooShort, "compact short val when K == maxNz");

  // K == 0 with rows: both destinations are null, and memcpy to null is undefined even for no bytes.
  expectCompacted(2, 4, 0);
  expectCompacted(0, 4, 2);

  // K = 1..7 have a fixed-width copy each; 9 takes the general one.
  for (int K : {1, 2, 3, 4, 5, 6, 7, 9}) expectCompacted(5, 12, K);
  // ...and past 65536 words in 1024 rows or more, the same copies over several threads.
  expectCompacted(40000, 4, 2);
  expectCompacted(40000, 12, 9);

  // K == maxNz: nothing to drop, so the buffers stay where they are and the pool stays empty.
  {
    SparseScratchPool pool;
    RawSparseSink s;
    s.pool = &pool;
    fillSink(s, 8, 8);
    const int* oldIdx = s.idx.asInt();
    const float* oldVal = s.val.asFloat();
    s.compact(2, 4, 4);
    check(s.idx.asInt() == oldIdx && s.val.asFloat() == oldVal && s.idx.size() == 8 && s.val.size() == 8,
          "compact K == maxNz keeps the buffers");
    check(pool.idx.size() == 0 && pool.val.size() == 0, "compact K == maxNz leaves the pool empty");
    bool same = true;
    for (size_t i = 0; i < 8; ++i) same = same && s.idx.asInt()[i] == idxAt(i) && s.val.asFloat()[i] == valAt(i);
    check(same, "compact K == maxNz keeps the contents");
  }
}

// ---------------------------------------------------------------- exportAf3 modelSeeds

// The job's `"modelSeeds": <seeds>,` - or no such key, for an empty `seeds`.
lf::Af3Export exportSeeds(const TempDir& dir, const std::string& seeds) {
  const std::string path = (dir.path / "job.json").string();
  {
    std::ofstream out(path, std::ios::trunc);
    out << "{\"name\":\"s\",\"dialect\":\"alphafold3\",\"version\":1,"
        << (seeds.empty() ? std::string() : "\"modelSeeds\":" + seeds + ",")
        << "\"sequences\":[{\"protein\":{\"id\":\"A\",\"sequence\":\"ACDE\",\"unpairedMsa\":\"\",\"pairedMsa\":\"\","
           "\"templates\":[]}}]}";
    out.close();
    if (!out) throw std::runtime_error("cannot write " + path);
  }
  return lf::exportAf3(lf::Args({"--no-weights", "--family=af3", "--job=" + path}));
}

// Every job.seed* entry, in order, as "name=value;".
std::string seedMeta(const lf::Af3Export& e) {
  std::string out;
  for (const auto& entry : e.entries.list)
    if (entry.name.rfind("job.seed", 0) == 0) out += entry.name + "=" + entry.value + ";";
  return out;
}

void testModelSeeds() {
  TempDir dir;

  // Read first, so a refusal below is about the seed and not about the rest of the job.
  const std::pair<const char*, const char*> valid[] = {
      {"[42]", "job.seed=42;"},
      {"[\"42\"]", "job.seed=42;"},
      {"[\" 42 \"]", "job.seed=42;"},
      {"42", "job.seed=42;"},
      {"[0]", "job.seed=0;"},
      {"[1, 2]", "job.seeds.count=2;job.seeds.0=1;job.seeds.1=2;job.seed=1;"},
      {"[1, \"2\"]", "job.seeds.count=2;job.seeds.0=1;job.seeds.1=2;job.seed=1;"},
      {"null", ""},
      {"", ""},
  };
  for (const auto& [seeds, expected] : valid) {
    const std::string got = seedMeta(exportSeeds(dir, seeds));
    check(got == expected, std::string("modelSeeds ") + (*seeds ? seeds : "(absent)") + ": expected \"" + expected +
                               "\", got \"" + got + "\"");
  }

  // Direct parseModelSeed unit coverage: independent of whether jobFromJson rejects index-0 entries first.
  const std::string wrongType = "modelSeeds: seed must be a non-negative integer";
  {
    lf::Json n; n.kind = lf::Json::Number; n.n = 42.0;
    check(lf::parseModelSeed(n) == 42.0, "parseModelSeed number 42");
    lf::Json s; s.kind = lf::Json::String; s.s = " 42 ";
    check(lf::parseModelSeed(s) == 42.0, "parseModelSeed numeric string");
    lf::Json nulStr; nulStr.kind = lf::Json::String; nulStr.s = std::string("42\0junk", 7);
    check(std::isnan(lf::parseModelSeed(nulStr)), "parseModelSeed embedded NUL returns NaN");
    lf::Json onlyNul; onlyNul.kind = lf::Json::String; onlyNul.s = std::string("\0", 1);
    check(std::isnan(lf::parseModelSeed(onlyNul)), "parseModelSeed single NUL returns NaN");
    for (const char* raw : {"true", "false", "null", "\"\"", "\"  \"", "[]", "[1]", "{}"}) {
      lf::Json bad = lf::JsonReader(raw, true).parse();
      expectRefusal([&]() { (void)lf::parseModelSeed(bad); }, wrongType, std::string("parseModelSeed ") + raw);
    }
  }

  // Index >= 1 invalid-type entries always reach exportAf3's parseModelSeed (jobFromJson only inspects list[0]).
  for (const char* seeds : {"[1, true]", "[1, false]", "[1, null]", "[1, \"\"]", "[1, \"  \"]", "[1, []]", "[1, [1]]",
                            "[1, {}]"})
    expectRefusal([&]() { (void)exportSeeds(dir, seeds); }, wrongType, std::string("modelSeeds ") + seeds);

  // Index-0 / scalar invalid-type entries are refused either by jobFromJson ("seed ...") or by exportAf3 ("modelSeeds: ...").
  for (const char* seeds : {"[true]", "[false]", "[null]", "[\"\"]", "[\"  \"]", "[[]]", "[[1]]", "true", "false", "\"\"",
                            "{}"})
    expectRefusalAny([&]() { (void)exportSeeds(dir, seeds); }, wrongType, "seed ", std::string("modelSeeds ") + seeds);

  // A number, and not a seed (including embedded NUL in JSON numeric string).
  const std::pair<const char*, const char*> wrongValue[] = {
      {"[1, -1]", "modelSeeds: -1 is not a seed"},
      {"[1, 1.5]", "modelSeeds: 1.5 is not a seed"},
      {"[1.5]", "modelSeeds: 1.5 is not a seed"},
      {"[1, \"x\"]", "modelSeeds: NaN is not a seed"},
      {"[\"42\\u0000junk\"]", "modelSeeds: NaN is not a seed"},
      {"[1, \"42\\u0000junk\"]", "modelSeeds: NaN is not a seed"},
  };
  for (const auto& [seeds, needle] : wrongValue) {
    const char* job = seeds;
    expectRefusal([&]() { (void)exportSeeds(dir, job); }, needle, std::string("modelSeeds ") + seeds);
  }
}

}  // namespace

int main() {
  try {
    testCompact();
    testModelSeeds();
  } catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL: %s\n", e.what());
    return 1;
  }
  std::printf("af3_export_seeds_and_compact_test: ok (%d checks)\n", gChecks);
  return 0;
}
