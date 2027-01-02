// species_pairing.h's hash tables refuse a capacity, index or fill they cannot hold (rather than wrap, or probe a full
// table forever), and the guards leave what valid alignments pair to unchanged.
// c++ -std=c++20 -O2 -Wall -Wextra -ffp-contract=off -pthread -Ifeaturise featurise/species_pairing_bounds_test.cpp -ldl -o /tmp/species_pairing_bounds_test && /tmp/species_pairing_bounds_test
#include "species_pairing.h"

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

#if defined(__unix__) || defined(__APPLE__)
#include <unistd.h>
#endif

namespace sp = lf::pairing;
namespace det = lf::pairing::detail;

static int checks = 0;

#define CHECK(cond)                                                          \
  do {                                                                       \
    ++checks;                                                                \
    if (!(cond)) {                                                           \
      std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);   \
      std::exit(1);                                                          \
    }                                                                        \
  } while (0)

// fn must throw an Ex whose message holds `want`, the guard's own name
template <class Ex, class Fn>
static void refuses(const char* want, Fn&& fn) {
  ++checks;
  try {
    fn();
  } catch (const Ex& e) {
    if (std::string(e.what()).find(want) != std::string::npos) return;
    std::fprintf(stderr, "FAIL: wanted \"%s\", got \"%s\"\n", want, e.what());
    std::exit(1);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL: wanted \"%s\", got another exception type: \"%s\"\n", want, e.what());
    std::exit(1);
  }
  std::fprintf(stderr, "FAIL: wanted \"%s\", nothing was thrown\n", want);
  std::exit(1);
}

using Key = std::array<uint8_t, 4>;
static std::vector<Key> distinctKeys(size_t n) {
  std::vector<Key> keys(n);
  for (size_t i = 0; i < n; ++i) keys[i] = {(uint8_t)(i % 20), (uint8_t)(i / 20 % 20), (uint8_t)(i / 400), 7};
  return keys;
}

static void bijectiveAlignedSet() {
  const std::vector<det::CompactRow> noRows;
  const Key code = {0, 1, 2, 3};
  {
    det::BijectiveAlignedSet s;
    refuses<std::overflow_error>("BijectiveAlignedSet::init: capacity overflow", [&] { s.init(SIZE_MAX >> 1); });
    refuses<std::overflow_error>("BijectiveAlignedSet::init: capacity overflow", [&] { s.init(SIZE_MAX); });
    refuses<std::overflow_error>("BijectiveAlignedSet::init: capacity overflow", [&] { s.init((SIZE_MAX >> 2) + 1); });
  }
  {
    det::BijectiveAlignedSet s;
    s.prefetchSlot(1);  // uninitialized prefetch must be a safe no-op
    refuses<std::runtime_error>("BijectiveAlignedSet::findOrPrepare: uninitialized",
                                [&] { s.findOrPrepare(1, "ACDE", code.data(), 4, 0, false, noRows, 4); });
    refuses<std::runtime_error>("BijectiveAlignedSet::commit: slot index out of range",
                                [&] { s.commit(0, 1, 0, "ACDE", 4, 0); });
    refuses<std::overflow_error>("BijectiveAlignedSet::rehash: capacity overflow", [&] { s.rehash(noRows); });
  }
  {
    // one row past the 31 bits used to lose its top bit and name row 0; OOB slot indices must also be refused
    det::BijectiveAlignedSet s;
    s.init(1);
    refuses<std::runtime_error>("BijectiveAlignedSet::commit: slot index out of range",
                                [&] { s.commit(s.slots.size(), 1, 0, "ACDE", 4, 0); });
    refuses<std::runtime_error>("BijectiveAlignedSet::commit: slot index out of range",
                                [&] { s.commit(SIZE_MAX, 1, 0, "ACDE", 4, 0); });
    const size_t at = s.findOrPrepare(1, "ACDE", code.data(), 4, 0, false, noRows, 4);
    refuses<std::overflow_error>("BijectiveAlignedSet::commit: index exceeds 31-bit slot encoding",
                                 [&] { s.commit(at, 1, (UINT32_MAX >> 1) + 1u, "ACDE", 4, 0); });
    CHECK(s.count == 0 && s.slots[at].tag == 0);
    s.commit(at, 1, UINT32_MAX >> 1, "ACDE", 4, 0);
    CHECK(s.count == 1 && (s.slots[at].refAndFlag >> 1) == (UINT32_MAX >> 1) && (s.slots[at].refAndFlag & 1u) == 0);
  }

  // insert, rehash and dedup: no aliases, all aliases, and the two mixed
  for (int mode = 0; mode < 3; ++mode) {
    const size_t n = 300;
    const auto keys = distinctKeys(n);
    std::vector<std::string> aligned(n);
    std::vector<uint64_t> hashes(n);
    std::vector<uint8_t> alias(n);
    for (size_t i = 0; i < n; ++i) {
      alias[i] = mode == 1 || (mode == 2 && i % 2) ? 1 : 0;
      for (uint8_t b : keys[i]) aligned[i] += (char)('A' + b);
      hashes[i] = alias[i] ? det::hashBytes(aligned[i].data(), 4) : det::hashBytes(keys[i].data(), 4);
    }
    det::BijectiveAlignedSet s;
    s.init(1);
    CHECK(s.slots.size() == 64);
    std::vector<det::CompactRow> rows;
    for (size_t i = 0; i < n; ++i) {
      const size_t at = s.findOrPrepare(hashes[i], aligned[i].data(), keys[i].data(), 4, alias[i], false, rows, 4);
      CHECK(at != SIZE_MAX);
      if (i == 31) CHECK(s.slots.size() == 64);   // half full is still allowed
      if (i == 32) CHECK(s.slots.size() == 128);  // past half grows
      det::CompactRow r;
      r.codePtr = keys[i].data();
      r.codeHash = det::hashBytes(keys[i].data(), 4);
      rows.push_back(r);
      s.commit(at, hashes[i], (uint32_t)i, aligned[i].data(), 4, alias[i]);
    }
    CHECK(s.count == n && s.slots.size() == 1024);
    for (size_t i = 0; i < n; ++i)
      CHECK(s.findOrPrepare(hashes[i], aligned[i].data(), keys[i].data(), 4, alias[i], false, rows, 4) == SIZE_MAX);
    CHECK(s.count == n);
  }
}

static void labelTable() {
  // SIZE_MAX used to shift the capacity to 0 and loop forever
  refuses<std::overflow_error>("LabelTable: capacity overflow", [] { det::LabelTable t(SIZE_MAX); });
  refuses<std::overflow_error>("LabelTable: capacity overflow", [] { det::LabelTable t((SIZE_MAX >> 1) + 1); });
  {
    det::LabelTable t(64);
    std::vector<det::LabelTable::Slot>{}.swap(t.slots);
    CHECK(t.find("HUMAN") == UINT32_MAX);
    refuses<std::overflow_error>("LabelTable::rehash: capacity overflow", [&] { t.rehash(); });
    refuses<std::overflow_error>("LabelTable::rehash: capacity overflow", [&] { t.intern("HUMAN"); });
  }

  std::vector<std::string> labels;
  for (int i = 0; i < 500; ++i) labels.push_back(std::to_string(1234567890 + i));
  det::LabelTable t(1);
  CHECK(t.slots.size() == 64);
  for (size_t i = 0; i < labels.size(); ++i) {
    CHECK(t.find(labels[i]) == UINT32_MAX);
    CHECK(t.intern(labels[i]) == (uint32_t)i);
  }
  CHECK(t.slots.size() == 1024);
  for (size_t i = 0; i < labels.size(); ++i) {
    CHECK(t.find(labels[i]) == (uint32_t)i);
    CHECK(t.intern(labels[i]) == (uint32_t)i);
  }
  CHECK(t.views.size() == labels.size());
  CHECK(t.find("absent") == UINT32_MAX);
}

static void codeRowSet() {
  const auto keys = distinctKeys(200);
  {
    det::CodeRowSet s;
    refuses<std::overflow_error>("CodeRowSet::init: capacity overflow", [&] { s.init(4, SIZE_MAX >> 1); });
    refuses<std::overflow_error>("CodeRowSet::init: capacity overflow", [&] { s.init(4, SIZE_MAX); });
  }
  {
    det::CodeRowSet s;
    refuses<std::runtime_error>("CodeRowSet::insertPtrWithHash: uninitialized",
                                [&] { s.insertPtrWithHash(keys[0].data(), 1); });
    CHECK(!s.containsWithHash(keys[0].data(), 1));
    // hash == 0 must not corrupt the empty-slot sentinel (0) or break deduplication
    s.init(4, 1);
    for (int rep = 0; rep < 70; ++rep) s.insertPtrWithHash(keys[0].data(), 0);
    CHECK(s.count == 1);
    CHECK(s.containsWithHash(keys[0].data(), 0));
    CHECK(!s.containsWithHash(keys[1].data(), 0));
  }
  {
    // the 64th key used to take the last empty slot, and the next probe for an absent key never ended
    det::CodeRowSet s;
    s.init(4, 1);
    CHECK(s.slots.size() == 64);
    for (size_t i = 0; i < 63; ++i) s.insertPtr(keys[i].data());
    CHECK(s.count == 63);
    for (size_t i = 0; i < 63; ++i) s.insertPtr(keys[i].data());
    CHECK(s.count == 63);
    refuses<std::runtime_error>("CodeRowSet::insertPtrWithHash: table full", [&] { s.insertPtr(keys[63].data()); });
    CHECK(s.count == 63);
    for (size_t i = 0; i < 63; ++i) CHECK(s.contains(keys[i].data()));
    for (size_t i = 63; i < keys.size(); ++i) CHECK(!s.contains(keys[i].data()));
    s.init(4, 1);
    CHECK(s.count == 0 && !s.contains(keys[0].data()));
  }
  // maxEntries is the paired rows; the query's row may come on top of it
  for (size_t maxEntries : {(size_t)10, (size_t)31, (size_t)32, (size_t)127, (size_t)128}) {
    det::CodeRowSet s;
    s.init(4, maxEntries);
    for (size_t i = 0; i <= maxEntries; ++i) s.insertPtr(keys[i].data());
    CHECK(s.count == maxEntries + 1);
    for (size_t i = 0; i <= maxEntries; ++i) CHECK(s.contains(keys[i].data()));
    CHECK(!s.contains(keys[maxEntries + 1].data()));
  }
}

static void checkedMul() {
  CHECK(det::checkedMulSize(6, 7, "unused") == 42);
  CHECK(det::checkedMulSize(0, SIZE_MAX, "unused") == 0);
  CHECK(det::checkedMulSize(SIZE_MAX, 0, "unused") == 0);
  CHECK(det::checkedMulSize(SIZE_MAX, 1, "unused") == SIZE_MAX);
  CHECK(det::checkedMulSize(SIZE_MAX / 2, 2, "unused") == SIZE_MAX - 1);
  refuses<std::overflow_error>("the named table", [] { det::checkedMulSize(SIZE_MAX / 2 + 1, 2, "the named table"); });
  refuses<std::overflow_error>("the named table", [] { det::checkedMulSize(2, SIZE_MAX, "the named table"); });
}

static std::string hit(const std::string& id, const std::string& taxid, const std::string& species, const std::string& seq) {
  return ">UniRef100_" + id + " TaxID=" + taxid + " RepID=" + id + "_" + species + "\n" + seq + "\n";
}

static constexpr size_t PARALLEL_BYTES = 131072;  // pairBySpecies reads inputs at least this long in parallel chunks

static size_t bytesOf(const std::vector<std::string>& a3ms) {
  size_t n = 0;
  for (const auto& a : a3ms) n += a.size();
  return n;
}

// The same alignment past PARALLEL_BYTES: a comment line, which the parser drops, after every line.
static std::vector<std::string> padded(const std::vector<std::string>& a3ms, size_t commentLen) {
  const std::string comment = "#" + std::string(commentLen, 'x') + "\n";
  std::vector<std::string> out;
  for (const auto& a : a3ms) {
    std::string p;
    for (char c : a) {
      p += c;
      if (c == '\n') p += comment;
    }
    out.push_back(p);
  }
  return out;
}

static void sameEitherPath(const std::vector<std::string>& a3ms, size_t commentLen, const std::string& key) {
  const auto big = padded(a3ms, commentLen);
  CHECK(bytesOf(a3ms) < PARALLEL_BYTES && bytesOf(big) >= PARALLEL_BYTES);
  const auto a = sp::pairBySpecies(a3ms, key), b = sp::pairBySpecies(big, key);
  CHECK(a.pairs == b.pairs);
  CHECK(a.paired == b.paired);
  CHECK(a.unpaired == b.unpaired);
}

static void pairsEndToEnd() {
  // Aliased residues make emitChain compare codes (needCodeSet). Worked by hand, for short taxids and for two that
  // differ only past the eight bytes a packed label holds.
  for (const auto& tax : {std::array<std::string, 2>{"10", "11"}, std::array<std::string, 2>{"1234567890", "1234567891"}}) {
    const std::string q0 = ">q0\nACDEFG\n", q1 = ">q1\nGHIKLM\n";
    const std::string a1 = hit("A1", tax[0], "SP010", "ACBEFG");  // B is D: the query's codes, another sequence
    const std::string a2 = ">env2\nACJEFG\n";                     // J is X, as A3's O is: dropped, for A3 is paired
    const std::string a3 = hit("A3", tax[1], "SP011", "ACOEFG");
    const std::string a4 = ">env4\nACDZFG\n";                     // Z is E: the query's codes, dropped
    const std::string a5 = ">env5\nACUEFG\n";                     // U is C: no paired row's codes, kept
    const std::string a6 = ">env6\nWWWWWW\n";
    const std::string b1 = hit("B1", tax[0], "SP010", "GHIKLA");
    const std::string b2 = hit("B2", tax[1], "SP011", "GHIKLC");
    const std::string b3 = ">env3\nGHIKLD\n";
    const std::vector<std::string> a3ms = {q0 + a1 + a2 + a3 + a4 + a5 + a6, q1 + b1 + b2 + b3};
    for (const char* key : {"species", "taxid"}) {
      const auto got = sp::pairBySpecies(a3ms, key);
      CHECK(got.pairs == 2);
      CHECK(got.paired == (std::vector<std::string>{q0 + a1 + a3, q1 + b1 + b2}));
      CHECK(got.unpaired == (std::vector<std::string>{q0 + a5 + a6, q1 + b3}));
      sameEitherPath(a3ms, 16384, key);
    }
  }

  // A deeper pair of chains: taxids past eight digits that share their first eight, aliases, insertions, wrapped rows
  // and repeats, read sequentially and in parallel chunks.
  const std::string letters = "ACDEFGHIKLMNPQRSTVWYBZUJO-";
  std::vector<std::string> a3ms;
  uint32_t state = 12345;
  const auto next = [&state](size_t n) {
    state = state * 1664525u + 1013904223u;
    return (size_t)(state >> 8) % n;
  };
  for (size_t c = 0; c < 2; ++c) {
    const size_t width = 40 + 27 * c;
    std::string q;
    for (size_t i = 0; i < width; ++i) q += letters[next(20)];
    std::string a = ">q" + std::to_string(c) + "\n" + q + "\n";
    for (size_t r = 1; r <= 240; ++r) {
      std::string s = q;
      for (size_t m = 0; m < r % 5; ++m) s[next(width)] = letters[next(letters.size())];
      if (r % 4 == 0) s.insert(next(width), "ab.c");
      if (r % 6 == 0) s.insert(s.size() / 2, "\n");
      const size_t organism = next(40);
      const std::string id = "C" + std::to_string(c) + "R" + std::to_string(r);
      if (r % 7 == 0) a += ">env" + std::to_string(r) + "\n" + s + "\n";
      else a += hit(id, std::to_string(1234567800 + organism), "S" + std::to_string(organism), s);
    }
    a3ms.push_back(a);
  }
  CHECK(sp::pairBySpecies(a3ms, "taxid").pairs > 20);
  sameEitherPath(a3ms, 1500, "taxid");
  sameEitherPath(a3ms, 1500, "species");
}

static void readRowsInputs() {
  CHECK(sp::readRows("").empty());
  CHECK(sp::readRows("# one\n\n  \t\r\n#two").empty());
  const auto headers = sp::readRows(">a\n>b");
  CHECK(headers.size() == 2);
  CHECK(headers[0].header == "a" && headers[0].text.empty() && headers[0].aligned.empty());
  CHECK(headers[1].header == "b" && headers[1].text.empty() && headers[1].aligned.empty());
  const auto lines = sp::readRows("#c\n>q one\r\nACde\r\n# mid\n.FG-\n>r\nLM");
  CHECK(lines.size() == 2);
  CHECK(lines[0].header == "q one" && lines[0].text == "ACde.FG-" && lines[0].aligned == "ACFG-");
  CHECK(lines[1].header == "r" && lines[1].text == "LM" && lines[1].aligned == "LM");
  refuses<std::runtime_error>("an alignment has residues before its first '>' header", [] { sp::readRows("ACDE\n>q\n"); });
}

int main() {
#if defined(__unix__) || defined(__APPLE__)
  alarm(100);  // a probe that never ends fails the test rather than hanging it
#endif
  bijectiveAlignedSet();
  labelTable();
  codeRowSet();
  checkedMul();
  pairsEndToEnd();
  readRowsInputs();
  std::printf("species_pairing_bounds_test: %d checks passed (%zu threads)\n", checks, lf::detail::maxParallelThreads());
  return 0;
}
