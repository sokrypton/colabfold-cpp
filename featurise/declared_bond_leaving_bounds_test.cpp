// Standalone ASan/UBSan regression test for declaredBondLeaving, declaredLigandLeavingAtoms,
// and glycanO1Leaving bounds in featurise/featurise.h.
// Build and run from repository root:
//   g++ -O1 -g -std=c++17 -fsanitize=address,undefined -fno-omit-frame-pointer -Ifeaturise featurise/declared_bond_leaving_bounds_test.cpp -o /tmp/declared_bond_leaving_bounds_test && /tmp/declared_bond_leaving_bounds_test
#include <featurise.h>

#include <climits>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void require(bool cond, const char* msg) {
  if (!cond) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    std::exit(1);
  }
}

lf::Component makeDisaccharide() {
  lf::Component c;
  c.code = "NAG";
  c.glycan = true;
  auto addAtom = [&](const char* name, int elem, bool leaving) {
    lf::CompAtom a;
    a.name = name;
    a.element = elem;
    a.leaving = leaving;
    c.atoms.push_back(a);
  };
  addAtom("C1", 6, false);
  addAtom("O1", 8, true);
  addAtom("C2", 6, false);
  addAtom("C1", 6, false);
  addAtom("O1", 8, true);
  addAtom("C2", 6, false);
  c.bonds.push_back({0, 1, 1, 0});
  c.bonds.push_back({0, 2, 1, 0});
  c.bonds.push_back({3, 4, 1, 0});
  c.bonds.push_back({3, 5, 1, 0});
  c.residues.push_back({"NAG", 0, 3, true});
  c.residues.push_back({"NAG", 3, 3, true});
  return c;
}

lf::DeclaredBond makeBond(int a0, int r0, const char* at0, int a1, int r1, const char* at1) {
  lf::DeclaredBond b;
  b.from.asym = a0; b.from.residue = r0; b.from.atom = at0; b.from.hasAtom = true;
  b.to.asym = a1; b.to.residue = r1; b.to.atom = at1; b.to.hasAtom = true;
  return b;
}

}  // namespace

int main() {
  // 1. Empty polymer chains and INT_MIN residue must not emit terminalDropped entries or overflow.
  {
    std::vector<std::string> chains = {"ACDE", "", ""};
    std::vector<std::string> kinds = {"protein", "protein", "rna"};
    lf::FeaturiseOptions o;
    o.bonds.push_back(makeBond(1, 0, "C", 0, 1, "N"));
    o.bonds.push_back(makeBond(2, 1, "P", 0, 1, "N"));
    o.bonds.push_back(makeBond(0, INT_MIN, "C", 0, 1, "N"));
    o.bonds.push_back(makeBond(-1, INT_MIN, "C", 0, 1, "N"));
    std::set<std::pair<int, int>> dropped;
    (void)lf::declaredBondLeaving(chains, kinds, o, dropped);
    require(dropped.empty(), "empty chains and INT_MIN residue must not populate terminalDropped");

    // Positive control: valid C-term protein and 5' RNA endpoints still drop.
    std::vector<std::string> validChains = {"ACDE", "ACGU"};
    std::vector<std::string> validKinds = {"protein", "rna"};
    lf::FeaturiseOptions vo;
    vo.bonds.push_back(makeBond(0, 4, "C", 0, 1, "N"));
    vo.bonds.push_back(makeBond(1, 1, "P", 1, 4, "O3'"));
    std::set<std::pair<int, int>> vdropped;
    (void)lf::declaredBondLeaving(validChains, validKinds, vo, vdropped);
    require(vdropped.size() == 2 && vdropped.count({0, 3}) == 1 && vdropped.count({1, 0}) == 1,
            "valid terminal polymer endpoints must drop OXT/OP3");
  }

  // 2. bondedLigandLeavingAll must validate residue bounds on multi-residue ligands (and INT_MIN).
  {
    std::vector<std::string> chains = {"ACDE"};
    std::vector<std::string> kinds = {"protein"};
    for (int badRes : {INT_MIN, -1, 0, 3}) {
      lf::FeaturiseOptions o;
      o.ligands = {makeDisaccharide()};
      o.bondedLigandLeavingAll = true;
      o.bonds.push_back(makeBond(0, 1, "ND2", 1, badRes, "C1"));
      std::set<std::pair<int, int>> dropped;
      auto res = lf::declaredBondLeaving(chains, kinds, o, dropped);
      require(res[0].atoms.size() == 6,
              "bondedLigandLeavingAll must ignore out-of-range residue on explicit ligand.residues");
    }
    // Positive control: valid residue=2 drops all leaving atoms.
    lf::FeaturiseOptions vo;
    vo.ligands = {makeDisaccharide()};
    vo.bondedLigandLeavingAll = true;
    vo.bonds.push_back(makeBond(0, 1, "ND2", 1, 2, "C1"));
    std::set<std::pair<int, int>> dropped;
    auto res = lf::declaredBondLeaving(chains, kinds, vo, dropped);
    require(res[0].atoms.size() == 4, "bondedLigandLeavingAll must drop all leaving atoms for valid residue");
  }

  // 3. declaredLigandLeavingAtoms must handle asym=INT_MIN and residue=INT_MIN without signed overflow.
  {
    std::vector<lf::Component> ligands = {makeDisaccharide()};
    lf::FeaturiseOptions o;
    o.bonds.push_back(makeBond(INT_MIN, 1, "C1", 1, INT_MIN, "C1"));
    auto out = lf::declaredLigandLeavingAtoms(1, ligands, o);
    require(out.size() == 1 && out[0].empty(),
            "declaredLigandLeavingAtoms must ignore INT_MIN asym/residue cleanly");

    lf::FeaturiseOptions vo;
    vo.bonds.push_back(makeBond(0, 1, "ND2", 1, 2, "C1"));
    auto vout = lf::declaredLigandLeavingAtoms(1, ligands, vo);
    require(vout.size() == 1 && vout[0].size() == 1 && vout[0].count(4) == 1,
            "declaredLigandLeavingAtoms positive control must mark second residue O1");
  }

  // 4. glycanO1Leaving must reject out-of-bounds residue atom ranges cleanly instead of reading OOB.
  {
    lf::Component bad = makeDisaccharide();
    bad.residues[1].from = 4;
    bad.residues[1].count = 5;  // 4 + 5 > 6 atoms
    lf::FeaturiseOptions o;
    bool threw = false;
    try {
      (void)lf::glycanO1Leaving(1, {bad}, o);
    } catch (const std::runtime_error& e) {
      threw = std::string(e.what()).find("glycanO1Leaving: residue atom range out of bounds") != std::string::npos;
    }
    require(threw, "glycanO1Leaving must throw on out-of-bounds residue atom range");

    // Positive control: valid glycan drops both unbonded O1s.
    auto good = lf::glycanO1Leaving(1, {makeDisaccharide()}, o);
    require(good[0].atoms.size() == 4, "glycanO1Leaving positive control must drop both O1 atoms");
  }

  // 5. Single-part ligand (residues.size() == 1) keeps distinct residue indices as separate
  //    multiplicity keys (matching JS/JAX declared-leaving.js) while aggregating repeated keys.
  {
    lf::Component singlePart;
    singlePart.code = "CAC";
    auto add = [&](const char* name, int elem, bool leaving) {
      lf::CompAtom a; a.name = name; a.element = elem; a.leaving = leaving;
      singlePart.atoms.push_back(a);
    };
    add("AS", 33, false);
    add("O1", 8, true);
    add("O2", 8, true);
    add("C1", 6, false);
    singlePart.bonds.push_back({0, 1, 1, 0});
    singlePart.bonds.push_back({0, 2, 1, 0});
    singlePart.bonds.push_back({0, 3, 1, 0});
    singlePart.residues.push_back({"CAC", 0, 4, false});

    std::vector<std::string> chains = {"ACDE"};
    std::vector<std::string> kinds = {"protein"};
    // Distinct residue indices [1, 9] on a single-part ligand stay separate keys (matching JS/JAX
    // declared-leaving.js), so each counts as 1 bond and drops only the first leaving group.
    lf::FeaturiseOptions oDistinct;
    oDistinct.ligands = {singlePart};
    oDistinct.bonds.push_back(makeBond(0, 1, "SG", 1, 1, "AS"));
    oDistinct.bonds.push_back(makeBond(0, 2, "SG", 1, 9, "AS"));
    std::set<std::pair<int, int>> droppedDistinct;
    auto resDistinct = lf::declaredBondLeaving(chains, kinds, oDistinct, droppedDistinct);
    require(resDistinct[0].atoms.size() == 3,
            "distinct residue indices [1, 9] on single-part ligand keep separate multiplicity counts (JS/JAX parity)");
    auto unplacedDistinct = lf::declaredLigandLeavingAtoms(1, {singlePart}, oDistinct);
    require(unplacedDistinct[0].size() == 1 && unplacedDistinct[0].count(1) == 1,
            "declaredLigandLeavingAtoms keeps distinct residue indices [1, 9] as separate counts (JS/JAX parity)");

    // Repeated bonds with the same residue index on a single-part ligand aggregate multiplicity to 2.
    lf::FeaturiseOptions oSame;
    oSame.ligands = {singlePart};
    oSame.bonds.push_back(makeBond(0, 1, "SG", 1, 9, "AS"));
    oSame.bonds.push_back(makeBond(0, 2, "SG", 1, 9, "AS"));
    std::set<std::pair<int, int>> droppedSame;
    auto resSame = lf::declaredBondLeaving(chains, kinds, oSame, droppedSame);
    require(resSame[0].atoms.size() == 2,
            "two bonds on single-part ligand with same residue index drop both leaving oxygens");
    auto unplacedSame = lf::declaredLigandLeavingAtoms(1, {singlePart}, oSame);
    require(unplacedSame[0].size() == 2 && unplacedSame[0].count(1) == 1 && unplacedSame[0].count(2) == 1,
            "declaredLigandLeavingAtoms aggregates multiplicity for repeated residue index on single-part ligand");

    // INT_MIN residue index in featuriseProtein tokenOfEndpoint on multi-part ligand throws without UB.
    lf::FeaturiseOptions oIntMin;
    oIntMin.ligands = {makeDisaccharide()};
    oIntMin.bonds.push_back(makeBond(0, 1, "CA", 1, INT_MIN, "C1"));
    bool threwIntMin = false;
    try {
      (void)lf::featuriseProtein("ACDE", oIntMin);
    } catch (const std::runtime_error& e) {
      threwIntMin = std::string(e.what()).find("has no residue") != std::string::npos;
    }
    require(threwIntMin, "featuriseProtein tokenOfEndpoint rejects INT_MIN residue on multi-part ligand without signed overflow");

    // Negative part.count is rejected by validateCompPartRange.
    lf::Component negCount = singlePart;
    negCount.residues[0].count = -1;
    bool threwNegCount = false;
    try {
      (void)lf::withoutAtoms(negCount, {});
    } catch (const std::runtime_error& e) {
      threwNegCount = std::string(e.what()).find("withoutAtoms: residue atom range out of bounds") != std::string::npos;
    }
    require(threwNegCount, "withoutAtoms rejects negative part.count");
  }

  // 6. Negative chainCount, INT_MAX chainCount, and INT_MAX residue index must be rejected or handled without UB.
  {
    lf::FeaturiseOptions o;
    o.bonds.push_back(makeBond(0, 1, "ND2", INT_MAX, 1, "C1"));
    for (int badChainCount : {-1, INT_MIN}) {
      bool threwDecl = false;
      try {
        (void)lf::declaredLigandLeavingAtoms(badChainCount, {makeDisaccharide()}, o);
      } catch (const std::runtime_error& e) {
        threwDecl = std::string(e.what()).find("negative chainCount") != std::string::npos;
      }
      require(threwDecl, "declaredLigandLeavingAtoms must reject negative chainCount");

      bool threwGlycan = false;
      try {
        (void)lf::glycanO1Leaving(badChainCount, {makeDisaccharide()}, o);
      } catch (const std::runtime_error& e) {
        threwGlycan = std::string(e.what()).find("negative chainCount") != std::string::npos;
      }
      require(threwGlycan, "glycanO1Leaving must reject negative chainCount");
    }

    // INT_MAX chainCount with 2 ligands throws cleanly without signed overflow on chainCount + k.
    lf::FeaturiseOptions maxO;
    maxO.bonds.push_back(makeBond(INT_MAX, 1, "O1", 0, 1, "ND2"));
    bool threwMaxGlycan = false;
    try {
      (void)lf::glycanO1Leaving(INT_MAX, {makeDisaccharide(), makeDisaccharide()}, maxO);
    } catch (const std::runtime_error& e) {
      threwMaxGlycan = std::string(e.what()).find("glycanO1Leaving: chainCount + ligands.size() overflows int") != std::string::npos;
    }
    require(threwMaxGlycan, "glycanO1Leaving with INT_MAX chainCount and 2 ligands must reject overflow cleanly");

    // INT_MAX residue index on multi-part ligand must be ignored cleanly without overflow.
    lf::FeaturiseOptions oMax;
    oMax.ligands = {makeDisaccharide()};
    oMax.bonds.push_back(makeBond(0, 1, "ND2", 1, INT_MAX, "C1"));
    std::set<std::pair<int, int>> dropped;
    auto rMax = lf::declaredBondLeaving({"ACDE"}, {"protein"}, oMax, dropped);
    require(rMax[0].atoms.size() == 6, "declaredBondLeaving must ignore INT_MAX residue index");
    auto lMax = lf::declaredLigandLeavingAtoms(1, {makeDisaccharide()}, oMax);
    require(lMax[0].empty(), "declaredLigandLeavingAtoms must ignore INT_MAX residue index");
  }

  // 7. Malformed CompPart ranges (including non-glycan parts, withoutAtoms with empty or non-empty drop,
  //    from + count > INT_MAX, leavingGroups overflow, and bondedLigandLeavingAll) must throw cleanly.
  {
    lf::Component badNonGlycan = makeDisaccharide();
    badNonGlycan.residues[0].glycan = false;
    badNonGlycan.residues[0].from = INT_MAX;
    badNonGlycan.residues[0].count = 2;
    lf::FeaturiseOptions o;
    bool threwNonGlycan = false;
    try {
      (void)lf::glycanO1Leaving(1, {badNonGlycan}, o);
    } catch (const std::runtime_error& e) {
      threwNonGlycan = std::string(e.what()).find("glycanO1Leaving: residue atom range out of bounds") != std::string::npos;
    }
    require(threwNonGlycan, "glycanO1Leaving must validate non-glycan part ranges before withoutAtoms");

    // Direct withoutAtoms call with overflowing part range (both non-empty and empty drop sets)
    for (const std::set<int>& dropSet : {std::set<int>{4}, std::set<int>{}}) {
      bool threwWithout = false;
      try {
        (void)lf::withoutAtoms(badNonGlycan, dropSet);
      } catch (const std::runtime_error& e) {
        threwWithout = std::string(e.what()).find("withoutAtoms: residue atom range out of bounds") != std::string::npos;
      }
      require(threwWithout, "withoutAtoms must reject out-of-bounds residue atom ranges even when drop is empty");
    }

    // Negative CompPart fields in withoutAtoms with empty drop set
    lf::Component badNeg = makeDisaccharide();
    badNeg.residues[1].from = -1;
    bool threwNeg = false;
    try {
      (void)lf::withoutAtoms(badNeg, {});
    } catch (const std::runtime_error& e) {
      threwNeg = std::string(e.what()).find("withoutAtoms: residue atom range out of bounds") != std::string::npos;
    }
    require(threwNeg, "withoutAtoms must reject negative residue atom range when drop is empty");

    // leavingGroups with from + length > INT_MAX must throw cleanly without signed overflow.
    bool threwLg = false;
    try {
      (void)lf::leavingGroups(makeDisaccharide(), INT_MAX, 1, "C1", 1);
    } catch (const std::runtime_error& e) {
      threwLg = std::string(e.what()).find("leavingGroups: atom range out of bounds") != std::string::npos;
    }
    require(threwLg, "leavingGroups must reject from + length > INT_MAX");

    // bondedLigandLeavingAll with bad part range in declaredBondLeaving
    lf::Component badAll = makeDisaccharide();
    badAll.residues[1].from = 4;
    badAll.residues[1].count = 10;
    lf::FeaturiseOptions allO;
    allO.ligands = {badAll};
    allO.bondedLigandLeavingAll = true;
    allO.bonds.push_back(makeBond(0, 1, "ND2", 1, 2, "C1"));
    std::set<std::pair<int, int>> dropped;
    bool threwAll = false;
    try {
      (void)lf::declaredBondLeaving({"ACDE"}, {"protein"}, allO, dropped);
    } catch (const std::runtime_error& e) {
      threwAll = std::string(e.what()).find("declaredBondLeaving: residue atom range out of bounds") != std::string::npos;
    }
    require(threwAll, "declaredBondLeaving(bondedLigandLeavingAll) must validate part ranges");
  }

  // 8. v5 regressions: leavingGroups count <= 0, declaredLigandLeavingAtoms chainCount == 0 & INT_MAX,
  //    resolveCompPart residues.size() == 1 with INT_MIN & bondedLigandLeavingAll, describe INT_MIN,
  //    keepLigandLeavingAtoms && !declaredBondLeavingAtoms validation, resolveBondAtoms bounds, and bond index bounds.
  {
    const auto dis = makeDisaccharide();
    // leavingGroups with count <= 0 returns empty without UB.
    require(lf::leavingGroups(dis, 0, 3, "C1", 0).empty(), "leavingGroups count == 0 returns empty");
    require(lf::leavingGroups(dis, 0, 3, "C1", -5).empty(), "leavingGroups count < 0 returns empty");
    require(lf::leavingGroups(dis, 0, 3, "C1", INT_MIN).empty(), "leavingGroups count == INT_MIN returns empty");

    // declaredLigandLeavingAtoms with chainCount == 0 and chainCount == INT_MAX.
    {
      lf::FeaturiseOptions oZero;
      oZero.bonds.push_back(makeBond(0, 1, "C1", 0, 2, "O4"));
      auto rZero = lf::declaredLigandLeavingAtoms(0, {dis}, oZero);
      require(rZero.size() == 1 && rZero[0].size() == 1 && rZero[0].count(1) == 1,
              "declaredLigandLeavingAtoms works with chainCount == 0");

      lf::FeaturiseOptions oMax;
      oMax.bonds.push_back(makeBond(INT_MAX, 1, "C1", 0, 1, "ND2"));
      auto rMax = lf::declaredLigandLeavingAtoms(INT_MAX, {dis, dis}, oMax);
      require(rMax.size() == 2 && rMax[0].size() == 1 && rMax[0].count(1) == 1 && rMax[1].empty(),
              "declaredLigandLeavingAtoms works with chainCount == INT_MAX without signed overflow");
    }

    // Single-part ligand (residues.size() == 1) with INT_MIN residue and bondedLigandLeavingAll.
    {
      lf::Component singlePart;
      singlePart.code = "CAC";
      auto add = [&](const char* name, int elem, bool leaving) {
        lf::CompAtom a; a.name = name; a.element = elem; a.leaving = leaving;
        singlePart.atoms.push_back(a);
      };
      add("AS", 33, false);
      add("O1", 8, true);
      add("O2", 8, true);
      singlePart.bonds.push_back({0, 1, 1, 0});
      singlePart.bonds.push_back({0, 2, 1, 0});
      singlePart.residues.push_back({"CAC", 0, 3, false});
      singlePart.residues[0].graph.names = {"AS", "O1", "O2"};
      singlePart.residues[0].graph.elements = {"As", "O", "O"};
      singlePart.residues[0].graph.charges = {0, 0, 0};
      singlePart.residues[0].graph.leaving = {false, true, true};
      singlePart.residues[0].graph.bonds = {{"AS", "O1", "SING"}, {"AS", "O2", "SING"}};
      singlePart.residues[0].graph.aromatic = {false, false};

      lf::FeaturiseOptions oSingle;
      oSingle.ligands = {singlePart};
      oSingle.bondedLigandLeavingAll = true;
      oSingle.bonds.push_back(makeBond(0, 1, "SG", 1, INT_MIN, "AS"));
      std::set<std::pair<int, int>> dropped;
      auto res = lf::declaredBondLeaving({"ACDE"}, {"protein"}, oSingle, dropped);
      require(res[0].atoms.size() == 1 && res[0].atoms[0].name == "AS",
              "resolveCompPart handles residues.size() == 1 with INT_MIN and bondedLigandLeavingAll");

      // describe() inside featuriseProtein with INT_MIN residue on single-part ligand must not UB on number - 1.
      lf::FeaturiseOptions oDesc;
      oDesc.ligands = {singlePart};
      oDesc.declaredBondCharge = true;
      oDesc.bonds.push_back(makeBond(0, 2, "SG", 1, INT_MIN, "AS"));
      auto batch = lf::featuriseProtein("ACDE", oDesc);
      require(batch.tokens > 0, "featuriseProtein describe() handles INT_MIN residue on single-part ligand without UB");
    }

    // featuriseProtein with keepLigandLeavingAtoms && !declaredBondLeavingAtoms must still validate CompPart ranges.
    {
      lf::Component bad = makeDisaccharide();
      bad.residues[1].from = 4;
      bad.residues[1].count = 10;
      lf::FeaturiseOptions oKeep;
      oKeep.keepLigandLeavingAtoms = true;
      oKeep.declaredBondLeavingAtoms = false;
      oKeep.ligands = {bad};
      bool threwKeep = false;
      try {
        (void)lf::featuriseProtein("ACDE", oKeep);
      } catch (const std::runtime_error& e) {
        threwKeep = std::string(e.what()).find("featuriseProtein: residue atom range out of bounds") != std::string::npos;
      }
      require(threwKeep, "featuriseProtein validates CompPart ranges when keepLigandLeavingAtoms && !declaredBondLeavingAtoms");
    }

    // resolveBondAtoms throws cleanly on malformed multi-part residue atom range.
    {
      lf::Component bad = makeDisaccharide();
      bad.residues[1].from = 5;
      bad.residues[1].count = 10;
      lf::FeaturiseOptions oRes;
      oRes.ligands = {bad};
      lf::Expanded req;
      req.bonds.push_back(makeBond(0, 1, "CA", 1, 2, "c1"));
      bool threwRes = false;
      try {
        lf::resolveBondAtoms(req, 1, oRes, {});
      } catch (const std::runtime_error& e) {
        threwRes = std::string(e.what()).find("resolveBondAtoms: component residue atom range out of bounds") != std::string::npos;
      }
      require(threwRes, "resolveBondAtoms rejects malformed CompPart range");
    }

    // featuriseProtein rejects out-of-bounds intra-ligand bond endpoints cleanly,
    // including cross-ligand OOB (g.base + bd.to < tokens) and INT_MIN on multi-part spans.
    {
      lf::Component badBond = makeDisaccharide();
      badBond.bonds.push_back({0, 99, 1, 0});
      lf::FeaturiseOptions oBadBond;
      oBadBond.keepLigandLeavingAtoms = true;
      oBadBond.declaredBondLeavingAtoms = false;
      oBadBond.ligands = {badBond};
      bool threwBond = false;
      try {
        (void)lf::featuriseProtein("ACDE", oBadBond);
      } catch (const std::runtime_error& e) {
        threwBond = std::string(e.what()).find("featuriseProtein: bond endpoint out of bounds") != std::string::npos;
      }
      require(threwBond, "featuriseProtein rejects out-of-bounds intra-ligand bond endpoints");

      // Cross-ligand OOB: lig0 has 2 atoms with bond {0, 3}, lig1 has 4 atoms, so g.base + 3 < tokens.
      lf::Component lig0;
      lig0.code = "LG0";
      for (const char* name : {"C1", "C2"}) {
        lf::CompAtom a; a.name = name; a.element = 6;
        lig0.atoms.push_back(a);
      }
      lig0.bonds.push_back({0, 3, 1, 0});
      lf::Component lig1;
      lig1.code = "LG1";
      for (const char* name : {"C1", "C2", "C3", "C4"}) {
        lf::CompAtom a; a.name = name; a.element = 6;
        lig1.atoms.push_back(a);
      }
      lf::FeaturiseOptions oCross;
      oCross.keepLigandLeavingAtoms = true;
      oCross.declaredBondLeavingAtoms = false;
      oCross.ligands = {lig0, lig1};
      bool threwCross = false;
      try {
        (void)lf::featuriseProtein("ACDE", oCross);
      } catch (const std::runtime_error& e) {
        threwCross = std::string(e.what()).find("featuriseProtein: bond endpoint out of bounds") != std::string::npos;
      }
      require(threwCross, "featuriseProtein rejects cross-ligand OOB bond even when g.base + endpoint < tokens");

      // Multi-part ligand with INT_MIN bond endpoint must throw upfront without UBSan signed overflow at span.bonds.
      lf::Component badMin = makeDisaccharide();
      badMin.bonds.push_back({3, INT_MIN, 1, 0});
      lf::FeaturiseOptions oMin;
      oMin.keepLigandLeavingAtoms = true;
      oMin.declaredBondLeavingAtoms = false;
      oMin.ligands = {badMin};
      bool threwMin = false;
      try {
        (void)lf::featuriseProtein("ACDE", oMin);
      } catch (const std::runtime_error& e) {
        threwMin = std::string(e.what()).find("featuriseProtein: bond endpoint out of bounds") != std::string::npos;
      }
      require(threwMin, "featuriseProtein rejects INT_MIN bond endpoint on multi-part ligand before span.bonds subtraction");

      // Default options (keepLigandLeavingAtoms = false): glycanO1Leaving calls withoutAtoms(l, {1, 4});
      // withoutAtoms must reject OOB bonds rather than silently dropping them during renumbering.
      {
        lf::FeaturiseOptions oDef;
        oDef.ligands = {badBond};
        bool threwDef = false;
        try {
          (void)lf::featuriseProtein("ACDE", oDef);
        } catch (const std::runtime_error& e) {
          threwDef = std::string(e.what()).find("withoutAtoms: bond endpoint out of bounds") != std::string::npos;
        }
        require(threwDef, "default featuriseProtein rejects OOB ligand bond instead of silently stripping it in withoutAtoms");
      }

      // ESMFold2 path (declaredBondLeavingAtoms = true, bondedLigandLeavingAll = true, keepLigandLeavingAtoms = true):
      // declaredBondLeaving skips leavingGroups and calls withoutAtoms directly.
      {
        lf::FeaturiseOptions oAll;
        oAll.keepLigandLeavingAtoms = true;
        oAll.declaredBondLeavingAtoms = true;
        oAll.bondedLigandLeavingAll = true;
        oAll.ligands = {badMin};
        oAll.bonds.push_back(makeBond(0, 1, "CA", 1, 1, "C1"));
        bool threwAll = false;
        try {
          (void)lf::featuriseProtein("ACDE", oAll);
        } catch (const std::runtime_error& e) {
          threwAll = std::string(e.what()).find("withoutAtoms: bond endpoint out of bounds") != std::string::npos;
        }
        require(threwAll, "bondedLigandLeavingAll featuriseProtein rejects INT_MIN ligand bond in withoutAtoms");
      }

      // Direct withoutAtoms must reject OOB bonds for both empty and non-empty drop sets.
      for (const std::set<int>& drop : {std::set<int>{}, std::set<int>{1}}) {
        bool threwDirect = false;
        try {
          (void)lf::withoutAtoms(badBond, drop);
        } catch (const std::runtime_error& e) {
          threwDirect = std::string(e.what()).find("withoutAtoms: bond endpoint out of bounds") != std::string::npos;
        }
        require(threwDirect, "withoutAtoms rejects OOB ligand bond for empty and non-empty drop sets");
      }

      // Atomized modified residue with OOB bond endpoint reaching into following tokens must also throw.
      lf::Component badMod;
      badMod.code = "MXY";
      for (const char* name : {"N", "CA"}) {
        lf::CompAtom a; a.name = name; a.element = 6;
        badMod.atoms.push_back(a);
      }
      badMod.bonds.push_back({0, 3, 1, 0});
      lf::FeaturiseOptions oMod;
      oMod.keepLigandLeavingAtoms = true;
      oMod.declaredBondLeavingAtoms = false;
      oMod.modifications.push_back({0, 1, badMod});
      bool threwMod = false;
      try {
        (void)lf::featuriseProtein("ACDE", oMod);
      } catch (const std::out_of_range& e) {
        threwMod = std::string(e.what()).find("polymerResidue: bond atom index out of range") != std::string::npos;
      }
      require(threwMod, "featuriseProtein rejects OOB bond on modified span even when g.base + endpoint < tokens");

      // Negative polymerChains in remapSmilesBondAtoms must not overflow INT_MAX - (-1).
      lf::Expanded reqNeg;
      reqNeg.bonds.push_back(makeBond(INT_MAX, 1, "c1", 0, 1, "CA"));
      lf::FeaturiseOptions oNeg;
      oNeg.ligands = {makeDisaccharide()};
      std::map<int, std::map<std::string, std::string>> renames{{0, {{"c1", "C1"}}}};
      bool threwNegRes = false;
      try {
        lf::resolveBondAtoms(reqNeg, -1, oNeg, renames);
      } catch (const std::runtime_error& e) {
        threwNegRes = std::string(e.what()).find("resolveBondAtoms: negative polymerChains") != std::string::npos;
      }
      require(threwNegRes, "resolveBondAtoms rejects negative polymerChains");
      lf::remapSmilesBondAtoms(reqNeg.bonds, -1, renames);
      require(reqNeg.bonds[0].from.atom == "c1", "remapSmilesBondAtoms negative polymerChains is a safe no-op without signed overflow");
    }
  }

  std::printf("declared_bond_leaving_bounds_test: ok\n");
  return 0;
}
