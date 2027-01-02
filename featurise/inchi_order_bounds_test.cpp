// Standalone regression test for the bounds checks and JSON escaping in featurise/inchi_order.h
// (roundtrip_detail::stereo0DOf, roundTripSummaryJson).
// Build and run:
//   g++ -std=c++17 -O1 -g -Wall -Wextra -fsanitize=address,undefined,float-cast-overflow -fno-sanitize-recover=all -Ifeaturise featurise/inchi_order_bounds_test.cpp -o /tmp/inchi_order_bounds_test && /tmp/inchi_order_bounds_test
#include "inchi_order.h"

#include <cstdint>
#include <cstdio>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace lf::chem::inchi;
using lf::chem::inchi::roundtrip_detail::stereo0DOf;

int gFailed = 0;

void check(bool cond, const char* msg) {
  if (!cond) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    ++gFailed;
  }
}

void checkEq(const char* label, const std::string& got, const std::string& want) {
  if (got == want) return;
  std::fprintf(stderr, "FAIL (%s):\n  got  %s\n  want %s\n", label, got.c_str(), want.c_str());
  ++gFailed;
}

// Each case names the guard it is for, so deleting that guard fails the case even if another one throws.
void expectThrow(const char* label, const char* needle, const std::function<void()>& fn) {
  try {
    fn();
  } catch (const std::runtime_error& ex) {
    const std::string message = ex.what();
    if (message.find(needle) != std::string::npos) return;
    std::fprintf(stderr, "FAIL (%s): expected a throw naming \"%s\", got \"%s\"\n", label, needle, message.c_str());
    ++gFailed;
    return;
  }
  std::fprintf(stderr, "FAIL (%s): expected a throw naming \"%s\" but it succeeded\n", label, needle);
  ++gFailed;
}

// "t0[0,1,2,3]odd b0[0,1,2,3]even"
std::string show(const std::vector<Stereo0D>& entries) {
  std::string s;
  for (const auto& e : entries) {
    if (!s.empty()) s += ' ';
    s += e.type + std::to_string(e.central) + '[';
    for (size_t i = 0; i < e.neighbor.size(); ++i) s += (i ? "," : "") + std::to_string(e.neighbor[i]);
    s += ']' + e.parity;
  }
  return s;
}

lf::chem::canon::RBond rbond(int a, int b, int stereo = 0) {
  lf::chem::canon::RBond x;
  x.a = a;
  x.b = b;
  x.stereo = stereo;
  return x;
}

lf::chem::Bond gbond(int from, int to, char direction = 0) {
  lf::chem::Bond x{};
  x.from = from;
  x.to = to;
  x.order = 1;
  x.direction = direction;
  return x;
}

// Atom 0 tagged CCW/CW with neighbours 1..4; heavyCount 5, so all four count.
InchiInput tetrahedral() {
  InchiInput in;
  auto& m = in.view.m;
  m.atoms.resize(5);
  m.atomBonds.resize(5);
  m.atoms[0].tag = 1;
  for (int x = 1; x <= 4; ++x) {
    m.atomBonds[0].push_back((int)m.bonds.size());
    m.atomBonds[x].push_back((int)m.bonds.size());
    m.bonds.push_back(rbond(0, x));
  }
  in.view.heavyCount = 5;
  return in;
}

// A chain of `ng` graph atoms, 0/1=2/3-4-..., with the E/Z bond 1=2 in a molecule of `n` heavy atoms.
InchiInput ezChain(int ng, int n) {
  InchiInput in;
  in.graph.atoms.resize((size_t)ng);
  for (int i = 0; i + 1 < ng; ++i) in.graph.bonds.push_back(gbond(i, i + 1, i == 0 || i == 2 ? '/' : 0));
  in.view.m.atoms.resize((size_t)n);
  in.view.m.atomBonds.resize((size_t)n);
  in.view.m.bonds.push_back(rbond(1, 2, 2));
  in.view.heavyCount = n;
  return in;
}

void testHeavyCount() {
  expectThrow("heavyCount negative", "stereo0DOf: heavyCount", [] {
    InchiInput in = tetrahedral();
    in.view.heavyCount = -1;
    (void)stereo0DOf(in);
  });
  expectThrow("heavyCount past atoms", "stereo0DOf: heavyCount", [] {
    InchiInput in = tetrahedral();
    in.view.m.atoms.resize(4);
    (void)stereo0DOf(in);
  });
  expectThrow("heavyCount past atomBonds", "stereo0DOf: heavyCount", [] {
    InchiInput in = tetrahedral();
    in.view.m.atomBonds.resize(4);
    (void)stereo0DOf(in);
  });
  checkEq("empty molecule", show(stereo0DOf(InchiInput{})), "");
}

void testTetrahedral() {
  InchiInput in = tetrahedral();
  checkEq("four heavy neighbours", show(stereo0DOf(in)), "t0[1,2,3,4]even");
  // atom 4 becomes an explicit hydrogen past heavyCount: skipped, never refused
  in.view.heavyCount = 4;
  checkEq("explicit H neighbour", show(stereo0DOf(in)), "t0[0,1,2,3]odd");
  in.view.m.atoms[0].tag = 2;
  checkEq("explicit H neighbour, other tag", show(stereo0DOf(in)), "t0[0,1,2,3]even");

  for (int bad : {-1, 4}) {
    expectThrow("bond index", "stereo0DOf: bond index", [bad] {
      InchiInput x = tetrahedral();
      x.view.m.atomBonds[0][2] = bad;
      (void)stereo0DOf(x);
    });
  }
  expectThrow("negative b", "stereo0DOf: negative bond endpoint", [] {
    InchiInput x = tetrahedral();
    x.view.m.bonds[2] = rbond(0, -1);
    (void)stereo0DOf(x);
  });
  expectThrow("negative a", "stereo0DOf: negative bond endpoint", [] {
    InchiInput x = tetrahedral();
    x.view.m.bonds[2] = rbond(-1, 0);
    (void)stereo0DOf(x);
  });
}

void testDoubleBonds() {
  // 6 atoms take the small scan, 60 the CSR one
  for (int ng : {6, 60}) {
    InchiInput in = ezChain(ng, ng);
    checkEq("trans", show(stereo0DOf(in)), "b0[0,1,2,3]even");
    in.graph.bonds[2].direction = '\\';
    checkEq("cis", show(stereo0DOf(in)), "b0[0,1,2,3]odd");
    in.graph.bonds[2] = gbond(3, 2, '\\');   // the same mark as 2/3, written from the other end
    checkEq("trans, reversed mark", show(stereo0DOf(in)), "b0[0,1,2,3]even");

    for (int stereo : {2, 3}) {
      for (bool first : {true, false}) {
        // alone it is the scan that meets the bond; behind a good E/Z bond it is the loop
        for (const auto& bad : {rbond(-1, 1, stereo), rbond(1, -1, stereo), rbond(-1, ng, stereo)}) {
          expectThrow("negative E/Z endpoint", "stereo0DOf: negative E/Z bond endpoint", [&] {
            InchiInput x = ezChain(ng, ng);
            if (first) x.view.m.bonds.clear();
            x.view.m.bonds.push_back(bad);
            (void)stereo0DOf(x);
          });
        }
      }
    }
    // an end past heavyCount is skipped, as before
    InchiInput skipped = ezChain(ng, ng);
    skipped.view.m.bonds.push_back(rbond(1, ng, 2));
    checkEq("E/Z end past heavyCount", show(stereo0DOf(skipped)), "b0[0,1,2,3]even");
  }

  // Both the small scan (ng=6) and the CSR path (ng=60) must reject OOB graph bond endpoints and E/Z atoms >= ng.
  for (int ng : {6, 60}) {
    for (const auto& bad : {gbond(-1, 1, '/'), gbond(ng, 1, '/'), gbond(100, 1, '/'), gbond(1, -1, '/'), gbond(1, ng, '/')}) {
      expectThrow("graph bond endpoint", "stereo0DOf: graph bond endpoint", [&] {
        InchiInput x = ezChain(ng, ng);
        x.graph.bonds.push_back(bad);
        (void)stereo0DOf(x);
      });
    }
    const int n = ng + 5;
    for (const auto& bad : {rbond(ng - 1, ng + 2, 2), rbond(ng + 2, ng - 1, 2), rbond(ng + 1, ng + 2, 2), rbond(ng - 1, ng, 2)}) {
      expectThrow("E/Z atom past graph", "stereo0DOf: E/Z bond atom exceeds graph atoms", [&] {
        InchiInput x = ezChain(ng, n);
        x.view.m.bonds[0] = bad;
        (void)stereo0DOf(x);
      });
    }
  }

  // CSR trigger via gb.size() > 96 even when ng <= 48.
  {
    InchiInput x = ezChain(20, 20);
    while (x.graph.bonds.size() <= 96) x.graph.bonds.push_back(gbond(4, 5, 0));
    checkEq("small ng high bond count CSR trans", show(stereo0DOf(x)), "b0[0,1,2,3]even");
    x.graph.bonds.push_back(gbond(0, 20, 0));
    expectThrow("small ng high bond count CSR OOB", "stereo0DOf: graph bond endpoint", [&] {
      (void)stereo0DOf(x);
    });
  }
}

std::string namesJson(const std::vector<std::string>& names) {
  RoundTrip x;
  x.bioemu2.names = names;
  return roundTripSummaryJson(x);
}
std::string wrapNames(const std::string& inside) {
  return "{\"atoms\":[],\"bonds\":[],\"order\":[],\"bioemu2\":{\"names\":[" + inside +
         "],\"element\":[],\"charge\":[],\"bonds\":[]}}";
}

void testSummaryJson() {
  expectThrow("mol.atoms short", "roundTripSummaryJson: mol.atoms shorter than atoms", [] {
    RoundTrip x;
    x.atoms.resize(3);
    x.mol.atoms.resize(2);
    (void)roundTripSummaryJson(x);
  });

  checkEq("plain names", namesJson({"C1", "", "CL12"}), wrapNames("\"C1\",\"\",\"CL12\""));
  checkEq("escapes", namesJson({"a\"b\\c", "\b\f\n\r\t\x01\x1f", "\x7f\xc3\xa9 /"}),
          wrapNames("\"a\\\"b\\\\c\",\"\\b\\f\\n\\r\\t\\u0001\\u001f\",\"\x7f\xc3\xa9 /\""));
  // Embedded NUL byte and every ASCII control code 0x00..0x1f.
  checkEq("embedded NUL", namesJson({std::string("a\0b", 3)}), wrapNames("\"a\\u0000b\""));
  {
    std::string allCtrl;
    std::string wantCtrl;
    for (int c = 0; c < 0x20; ++c) {
      allCtrl.push_back((char)c);
      switch (c) {
        case '\b': wantCtrl += "\\b"; break;
        case '\f': wantCtrl += "\\f"; break;
        case '\n': wantCtrl += "\\n"; break;
        case '\r': wantCtrl += "\\r"; break;
        case '\t': wantCtrl += "\\t"; break;
        default: {
          char esc[8];
          std::snprintf(esc, sizeof esc, "\\u00%02x", c);
          wantCtrl += esc;
        }
      }
    }
    checkEq("all 0x00..0x1f controls", namesJson({allCtrl}), wrapNames("\"" + wantCtrl + "\""));
  }

  // 120 control characters are 720 bytes escaped, more than JsonBuf::buf holds; the clean prefix moves the run
  // across every buffer offset
  std::string run;
  for (int i = 0; i < 120; ++i) run += "\\u0001";
  for (size_t pad = 0; pad <= 520; ++pad) {
    const std::string prefix(pad, 'a');
    const std::string got = namesJson({prefix + std::string(120, '\x01'), "C1"});
    if (got != wrapNames("\"" + prefix + run + "\",\"C1\"")) {
      check(false, "a run of control characters");
      break;
    }
  }
}

// Recorded from inchi_order.h before its bounds checks (92112d112).
void testRoundTripParity() {
  struct Golden { const char* smiles; const char* stereo; const char* json; };
  // the summary carries no stereo, so cis and trans share one
  const char* const haloethene =
      R"({"atoms":[[6,0,1],[6,0,1],[17,0,0],[9,0,0]],"bonds":[[0,1,2],[0,2,1],[1,3,1]],"order":[2,1,3,0],)"
      R"("bioemu2":{"names":["C2","C1","CL1","F1"],"element":[6,6,17,9],"charge":[0,0,0,0],"bonds":[[0,1],[0,2],[1,3]]}})";
  const Golden golden[] = {
    {"C[C@H](N)C(=O)O", "t1[1,0,2,3]even",
     R"({"atoms":[[6,0,3],[6,0,1],[6,0,0],[7,0,2],[8,0,0],[8,0,1]],"bonds":[[0,1,1],[1,2,1],[1,3,1],[2,4,2],[2,5,1]],"order":[0,1,3,2,4,5],)"
     R"("bioemu2":{"names":["C3","C1","C2","N1","O1","O2"],"element":[6,6,6,7,8,8],"charge":[0,0,0,0,0,0],"bonds":[[0,1],[1,2],[1,3],[2,4],[2,5]]}})"},
    {"[H][C@](C)(N)C(=O)O", "t0[0,1,2,3]odd",
     R"({"atoms":[[6,0,3],[6,0,1],[6,0,0],[7,0,2],[8,0,0],[8,0,1]],"bonds":[[0,1,1],[1,2,1],[1,3,1],[2,4,2],[2,5,1]],"order":[1,0,3,2,4,5],)"
     R"("bioemu2":{"names":["C3","C1","C2","N1","O1","O2"],"element":[6,6,6,7,8,8],"charge":[0,0,0,0,0,0],"bonds":[[0,1],[1,2],[1,3],[2,4],[2,5]]}})"},
    {"F/C=C/Cl", "b0[0,1,2,3]even", haloethene},
    {"F/C=C\\Cl", "b0[0,1,2,3]odd", haloethene},
  };
  for (const auto& g : golden) {
    checkEq(g.smiles, show(stereo0DOf(inchiInput(g.smiles))), g.stereo);
    checkEq(g.smiles, roundTripSummaryJson(inchiRoundTrip(g.smiles)), g.json);
  }

  // over 48 atoms stereo0DOf takes its CSR path
  const std::string large = "C[C@H](O)/C=C/" + std::string(50, 'C') + "/C=C\\C";
  const InchiInput in = inchiInput(large);
  check(in.graph.atoms.size() > 50, "the large molecule has over 50 heavy atoms");
  checkEq("large stereo0D", show(stereo0DOf(in)), "t1[1,0,2,3]even b0[1,3,4,5]even b0[54,55,56,57]odd");
  const std::string json = roundTripSummaryJson(inchiRoundTrip(large));
  uint64_t h = 14695981039346656037ULL;
  for (unsigned char c : json) h = (h ^ c) * 1099511628211ULL;
  char digest[40];
  std::snprintf(digest, sizeof digest, "%zu:%016llx", json.size(), (unsigned long long)h);
  checkEq("large round trip", digest, "2274:aa26e05dc0953886");
}

}  // namespace

int main() {
  testRoundTripParity();
  testHeavyCount();
  testTetrahedral();
  testDoubleBonds();
  testSummaryJson();
  if (gFailed) {
    std::fprintf(stderr, "inchi_order_bounds_test: %d check(s) failed\n", gFailed);
    return 1;
  }
  std::puts("inchi_order_bounds_test: ok");
  return 0;
}
