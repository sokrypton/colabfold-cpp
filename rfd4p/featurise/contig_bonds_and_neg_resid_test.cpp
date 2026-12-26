// Offline ASan/UBSan regression for negative res_id contig tokens and inter-segment/inter-chain bond preservation.
// c++ -std=c++17 -O1 -g -fsanitize=address,undefined rfd4p/featurise/contig_bonds_and_neg_resid_test.cpp -o /tmp/contig_test && /tmp/contig_test
#include "contig.h"
#include <cassert>
#include <iostream>
#include <sys/wait.h>
#include <unistd.h>

using namespace rfd4p;

static bool exitsNonZero(const std::string& spec) {
  pid_t pid = fork();
  if (pid == 0) {
    contig::parseContig(spec);
    _exit(0);
  }
  int status = 0;
  assert(waitpid(pid, &status, 0) == pid);
  return WIFEXITED(status) && WEXITSTATUS(status) != 0;
}

int main() {
  // 1. Negative residue indices in preserved contig tokens must parse cleanly.
  {
    auto toks = contig::parseContig("A-5--1,A-5-10,B-3,A1-4");
    assert(toks.size() == 4);
    assert(toks[0].kind == contig::Token::PRESERVED && toks[0].chainId == "A" && toks[0].start == -5 && toks[0].end == -1);
    assert(toks[1].kind == contig::Token::PRESERVED && toks[1].chainId == "A" && toks[1].start == -5 && toks[1].end == 10);
    assert(toks[2].kind == contig::Token::PRESERVED && toks[2].chainId == "B" && toks[2].start == -3 && toks[2].end == -3);
    assert(toks[3].kind == contig::Token::PRESERVED && toks[3].chainId == "A" && toks[3].start == 1 && toks[3].end == 4);
    assert(exitsNonZero("A-1--5"));  // end < start
    assert(exitsNonZero("A-"));      // empty number
    assert(exitsNonZero("A1-"));     // trailing dash
    assert(exitsNonZero("A1--"));    // malformed end
  }

  // 2. applyContig must preserve covalent bonds across preserved segments and chains.
  {
    atoms::AtomArray a;
    auto pushAtom = [&](const char* chain, int resId, const char* resName, const char* atomName,
                        const char* elem, int chainType, double x) {
      a.site.chainId.push_back(chain);
      a.site.resId.push_back(resId);
      a.site.authSeqId.push_back(resId);
      a.site.atomId.push_back((int)a.site.n + 1);
      a.site.labelEntityId.push_back(chain[0] == 'A' ? 1 : 2);
      a.site.resName.push_back(resName);
      a.site.atomName.push_back(atomName);
      a.site.element.push_back(elem);
      a.site.insCode.push_back("");
      a.site.labelAltId.push_back("");
      a.site.chemCompType.push_back(chainType == tables::CT_NON_POLYMER ? "NON-POLYMER" : "L-PEPTIDE LINKING");
      a.site.hetero.push_back(chainType == tables::CT_NON_POLYMER ? 1 : 0);
      a.site.isPolymer.push_back(chainType == tables::CT_NON_POLYMER ? 0 : 1);
      a.site.isAromatic.push_back(0);
      a.site.isLeavingAtom.push_back(0);
      a.site.occupancy.push_back(1.0);
      a.site.bFactor.push_back(0.0);
      a.site.charge.push_back(0);
      a.site.atomicNumber.push_back(elem[0] == 'S' ? 16 : 6);
      a.site.chainType.push_back(chainType);
      a.site.x.push_back(x);
      a.site.y.push_back(0.0);
      a.site.z.push_back(0.0);
      ++a.site.n;
    };
    pushAtom("A", -2, "CYS", "CA", "C", tables::CT_POLYPEPTIDE_L, 0.0);
    pushAtom("A", -2, "CYS", "SG", "S", tables::CT_POLYPEPTIDE_L, 1.8);
    pushAtom("A", -1, "ALA", "CA", "C", tables::CT_POLYPEPTIDE_L, 3.8);
    pushAtom("A", 5,  "CYS", "CA", "C", tables::CT_POLYPEPTIDE_L, 7.6);
    pushAtom("A", 5,  "CYS", "SG", "S", tables::CT_POLYPEPTIDE_L, 9.4);
    pushAtom("B", 1,  "LIG", "C1", "C", tables::CT_NON_POLYMER, 11.2);
    // Intra-segment bond (0-1), inter-segment disulfide (1-4), and inter-chain motif-ligand bond (4-5).
    a.bonds.push_back({0, 1, tables::BT_SINGLE});
    a.bonds.push_back({1, 4, tables::BT_SINGLE});
    a.bonds.push_back({4, 5, tables::BT_SINGLE});

    auto res = contig::applyContig(a, "A-2--2,2-2,A5-5,/0,B1-1");
    int sg1 = -1, sg2 = -1, lig = -1;
    for (size_t i = 0; i < res.atomArray.n(); ++i) {
      if (res.atomArray.site.chainId[i] == "A" && res.atomArray.site.atomName[i] == "SG") {
        if (sg1 < 0) sg1 = (int)i; else sg2 = (int)i;
      }
      if (res.atomArray.site.chainId[i] == "B" && res.atomArray.site.atomName[i] == "C1") lig = (int)i;
    }
    assert(sg1 >= 0 && sg2 >= 0 && lig >= 0);
    bool hasDisulfide = false, hasLigandLink = false;
    for (const auto& b : res.atomArray.bonds) {
      if ((b.u == sg1 && b.v == sg2) || (b.u == sg2 && b.v == sg1)) hasDisulfide = true;
      if ((b.u == sg2 && b.v == lig) || (b.u == lig && b.v == sg2)) hasLigandLink = true;
    }
    assert(hasDisulfide);
    assert(hasLigandLink);
  }

  // 3. Backbone C-N bonds must NOT be restored when contig separates or reorders residues,
  //    but MUST still be restored when two preserved segments stay consecutive in order.
  {
    atoms::AtomArray a;
    auto pushAtom = [&](const char* chain, int resId, const char* resName, const char* atomName,
                        const char* elem, double x) {
      a.site.chainId.push_back(chain);
      a.site.resId.push_back(resId);
      a.site.authSeqId.push_back(resId);
      a.site.atomId.push_back((int)a.site.n + 1);
      a.site.labelEntityId.push_back(1);
      a.site.resName.push_back(resName);
      a.site.atomName.push_back(atomName);
      a.site.element.push_back(elem);
      a.site.insCode.push_back("");
      a.site.labelAltId.push_back("");
      a.site.chemCompType.push_back("L-PEPTIDE LINKING");
      a.site.hetero.push_back(0);
      a.site.isPolymer.push_back(1);
      a.site.isAromatic.push_back(0);
      a.site.isLeavingAtom.push_back(0);
      a.site.occupancy.push_back(1.0);
      a.site.bFactor.push_back(0.0);
      a.site.charge.push_back(0);
      a.site.atomicNumber.push_back(elem[0] == 'S' ? 16 : elem[0] == 'N' ? 7 : 6);
      a.site.chainType.push_back(tables::CT_POLYPEPTIDE_L);
      a.site.x.push_back(x);
      a.site.y.push_back(0.0);
      a.site.z.push_back(0.0);
      ++a.site.n;
    };
    // Residue A1 (0:N, 1:CA, 2:C, 3:SG) and Residue A2 (4:N, 5:CA, 6:C, 7:SG)
    pushAtom("A", 1, "CYS", "N",  "N", 0.0);
    pushAtom("A", 1, "CYS", "CA", "C", 1.5);
    pushAtom("A", 1, "CYS", "C",  "C", 3.0);
    pushAtom("A", 1, "CYS", "SG", "S", 2.0);
    pushAtom("A", 2, "CYS", "N",  "N", 4.3);
    pushAtom("A", 2, "CYS", "CA", "C", 5.8);
    pushAtom("A", 2, "CYS", "C",  "C", 7.3);
    pushAtom("A", 2, "CYS", "SG", "S", 6.0);
    // Input peptide bond A1:C (2) -- A2:N (4) plus sidechain bond A1:SG (3) -- A2:SG (7)
    a.bonds.push_back({2, 4, tables::BT_SINGLE});
    a.bonds.push_back({3, 7, tables::BT_SINGLE});

    auto hasBond = [](const atoms::AtomArray& arr, int u, int v) {
      for (const auto& b : arr.bonds) {
        if ((b.u == u && b.v == v) || (b.u == v && b.v == u)) return true;
      }
      return false;
    };
    auto findAtom = [](const contig::Applied& res, int origRes, const char* name) {
      for (size_t i = 0; i < res.atomArray.n(); ++i) {
        if (res.originalResId[i] == origRes && res.atomArray.site.atomName[i] == name) return (int)i;
      }
      return -1;
    };

    // (a) Insertion between A1 and A2: false peptide bond A1:C -- A2:N must be omitted;
    //     disulfide A1:SG -- A2:SG and sentinel bonds must remain.
    {
      auto res = contig::applyContig(a, "A1-1,3-3,A2-2");
      int c1 = findAtom(res, 1, "C"), n2 = findAtom(res, 2, "N");
      int sg1 = findAtom(res, 1, "SG"), sg2 = findAtom(res, 2, "SG");
      int sent = findAtom(res, contig::EXPANDABLE_SEGMENT_RES_ID, "UNK");
      assert(c1 >= 0 && n2 >= 0 && sg1 >= 0 && sg2 >= 0 && sent >= 0);
      assert(!hasBond(res.atomArray, c1, n2));
      assert(hasBond(res.atomArray, sg1, sg2));
      assert(hasBond(res.atomArray, c1, sent));
      assert(hasBond(res.atomArray, sent, n2));
    }

    // (b) Reordered segments A2-2,A1-1: false peptide bond A1:C -- A2:N must be omitted;
    //     disulfide A1:SG -- A2:SG must remain.
    {
      auto res = contig::applyContig(a, "A2-2,A1-1");
      int c1 = findAtom(res, 1, "C"), n2 = findAtom(res, 2, "N");
      int sg1 = findAtom(res, 1, "SG"), sg2 = findAtom(res, 2, "SG");
      assert(c1 >= 0 && n2 >= 0 && sg1 >= 0 && sg2 >= 0);
      assert(!hasBond(res.atomArray, c1, n2));
      assert(hasBond(res.atomArray, sg1, sg2));
    }

    // (c) Consecutive preserved segments A1-1,A2-2: backbone A1:C -- A2:N IS restored.
    {
      auto res = contig::applyContig(a, "A1-1,A2-2");
      int c1 = findAtom(res, 1, "C"), n2 = findAtom(res, 2, "N");
      int sg1 = findAtom(res, 1, "SG"), sg2 = findAtom(res, 2, "SG");
      assert(c1 >= 0 && n2 >= 0 && sg1 >= 0 && sg2 >= 0);
      assert(hasBond(res.atomArray, c1, n2));
      assert(hasBond(res.atomArray, sg1, sg2));
    }
  }

  std::cout << "rfd4p contig negative res_id and cross-segment bond tests passed\n";
  return 0;
}
