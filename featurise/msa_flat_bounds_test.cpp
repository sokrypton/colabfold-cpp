// Regression tests for FlatA3m bounds/overflow validation, depth==0 query-row guards,
// and zero-length memcpy/memcmp UBSan safety in featurise/msa.h.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "featurise/msa.h"

namespace {

int gChecks = 0;

void check(bool cond, const char* msg) {
  ++gChecks;
  if (!cond) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    std::exit(1);
  }
}

template <class Fn>
void expectThrowsRuntime(Fn&& fn, const char* label) {
  try {
    fn();
  } catch (const std::runtime_error&) {
    ++gChecks;
    return;
  }
  std::fprintf(stderr, "FAIL: expected std::runtime_error for %s\n", label);
  std::exit(1);
}

lf::detail::FlatA3m makeFlat(const std::vector<std::string>& rows,
                             const std::vector<std::vector<int>>& dels = {}) {
  lf::detail::FlatA3m f;
  f.depth = (int)rows.size();
  f.length = rows.empty() ? 0 : (int)rows[0].size();
  const size_t n = (size_t)f.depth * (size_t)f.length;
  f.seq.reserve(n);
  f.del8.reserve(n);
  for (int r = 0; r < f.depth; ++r) {
    if (f.length > 0) std::memcpy(f.seq.data() + (size_t)r * (size_t)f.length, rows[r].data(), (size_t)f.length);
    for (int c = 0; c < f.length; ++c) {
      const int d = (r < (int)dels.size() && c < (int)dels[r].size()) ? dels[r][c] : 0;
      f.del8.data()[(size_t)r * (size_t)f.length + (size_t)c] = (uint8_t)std::min(d, 255);
      if (d >= 255) f.delOverflow.emplace_back((size_t)r * (size_t)f.length + (size_t)c, d);
    }
  }
  f.seq.setSize(n);
  f.del8.setSize(n);
  return f;
}

void testEndToEndRnaProtenixAndAllGapIf2() {
  // 1. Public af3MsaFromA3mFlat with protenixUnpairedMsa=true, RNA-only paired block, no unpaired block,
  //    mainMsaCap > 0: pairedIntoUnpairedFlat produces depth==0 for RNA-only paired; must not crash on row 0.
  {
    lf::Alignment aln;
    aln.blocks = true;
    aln.hasPaired = true;
    aln.paired = ">q\nACGU\n>h1\nACGA\n";
    aln.hasUnpaired = false;
    std::vector<std::string> kinds(4, "rna");
    std::vector<int> chains(4, 0);
    lf::FlatMsaRows fm = lf::af3MsaFromA3mFlat(
        aln, &kinds, /*mainMsaCap=*/512, &chains,
        /*protenixUnpairedMsa=*/true, /*rf3ProfileMsa=*/false, /*if2ProfileMsa=*/false,
        /*pairing=*/-1);
    check(fm.rows == 2 && fm.width == 4, "RNA protenix paired-only MSA shape");
    check(fm.profileRows == 0 && fm.profileWidth == 4, "RNA protenix empty unpaired profile shape");
    lf::MsaRows mm = lf::unpackFlatMsaRows(fm);
    check(mm.msa.size() == 2 && mm.profileMsa.empty(), "RNA protenix unpacked shape");
  }

  // 2. Public af3MsaFromA3mFlat with if2ProfileMsa=true (dedupe==2) and duplicate all-gap protein rows:
  //    previously hit UBSan memcmp(nullptr, ..., 0) in ArenaStringSet::insertWithHash.
  {
    lf::Alignment aln;
    aln.blocks = true;
    aln.hasPaired = true;
    aln.paired = ">q\nACDE\n>g1\n----\n>g2\n----\n";
    aln.hasUnpaired = true;
    aln.unpaired = ">q\nACDE\n>h1\nA-DE\n";
    std::vector<std::string> kinds(4, "protein");
    std::vector<int> chains(4, 0);
    lf::FlatMsaRows fm = lf::af3MsaFromA3mFlat(
        aln, &kinds, /*mainMsaCap=*/0, &chains,
        /*protenixUnpairedMsa=*/false, /*rf3ProfileMsa=*/false, /*if2ProfileMsa=*/true,
        /*pairing=*/-1);
    check(fm.width == 4 && fm.profileWidth == 4, "IF2 all-gap dedupe width");
    // Query ACDE + one all-gap row + A-DE (strips to ADE != ACDE) = 3 unique stripped keys.
    check(fm.profileRows == 3, "IF2 all-gap dedupe keeps single empty stripped key");
  }
}

void testFlatValidationRejectsMalformed() {
  // Negative depth / length
  {
    lf::detail::FlatA3m bad;
    bad.depth = -1;
    bad.length = 4;
    expectThrowsRuntime([&] { (void)lf::detail::copyFlatA3m(bad); }, "copyFlatA3m negative depth");
    expectThrowsRuntime([&] { (void)lf::detail::capMainMsaFlat(bad, 8, nullptr); }, "capMainMsaFlat negative depth");
    expectThrowsRuntime([&] { (void)lf::detail::pairedIntoUnpairedFlat(&bad, nullptr, nullptr, nullptr); },
                        "pairedIntoUnpairedFlat negative depth");
    expectThrowsRuntime([&] {
      (void)lf::af3MsaFromPreparsedFlat(false, {}, true, std::move(bad), false, {}, nullptr);
    }, "af3MsaFromPreparsedFlat negative depth");
  }
  {
    lf::detail::FlatA3m bad;
    bad.depth = 1;
    bad.length = -2;
    expectThrowsRuntime([&] { (void)lf::detail::copyFlatA3m(bad); }, "copyFlatA3m negative length");
    expectThrowsRuntime([&] { (void)lf::detail::capMainMsaFlat(bad, 8, nullptr); }, "capMainMsaFlat negative length");
  }

  // Truncated seq / del8
  {
    lf::detail::FlatA3m bad = makeFlat({"ACDE", "ACDF"});
    bad.seq.setSize(7);  // need 8
    expectThrowsRuntime([&] { (void)lf::detail::copyFlatA3m(bad); }, "copyFlatA3m truncated seq");
    expectThrowsRuntime([&] { (void)lf::detail::capMainMsaFlat(bad, 8, nullptr); }, "capMainMsaFlat truncated seq");
    expectThrowsRuntime([&] { (void)lf::detail::pairedIntoUnpairedFlat(&bad, nullptr, nullptr, nullptr); },
                        "pairedIntoUnpairedFlat truncated seq");
    expectThrowsRuntime([&] {
      const auto& luts = lf::detail::af3CodeLuts();
      std::vector<uint8_t> ck;
      lf::detail::encodeFlatInPlace(bad, ck, luts.prot, luts.rna, luts.dna);
    }, "encodeFlatInPlace truncated seq");
    expectThrowsRuntime([&] {
      (void)lf::af3MsaFromPreparsedFlat(true, std::move(bad), false, {}, false, {}, nullptr);
    }, "af3MsaFromPreparsedFlat truncated paired seq");
  }
  {
    lf::detail::FlatA3m bad = makeFlat({"ACDE", "ACDF"});
    bad.del8.setSize(4);  // need 8
    expectThrowsRuntime([&] { (void)lf::detail::copyFlatA3m(bad); }, "copyFlatA3m truncated del8");
    expectThrowsRuntime([&] {
      (void)lf::af3MsaFromPreparsedFlat(false, {}, false, {}, true, std::move(bad), nullptr);
    }, "af3MsaFromPreparsedFlat truncated profile del8");
  }

  // Out-of-bounds and unsorted delOverflow
  {
    lf::detail::FlatA3m bad = makeFlat({"ACDE"});
    bad.delOverflow.push_back({4, 300});  // cells == 4, so index 4 is OOB
    expectThrowsRuntime([&] { (void)lf::detail::copyFlatA3m(bad); }, "copyFlatA3m OOB delOverflow");
    expectThrowsRuntime([&] {
      (void)lf::af3MsaFromPreparsedFlat(false, {}, true, std::move(bad), false, {}, nullptr);
    }, "af3MsaFromPreparsedFlat OOB delOverflow");
  }
  {
    lf::detail::FlatA3m bad = makeFlat({"ACDE"});
    bad.delOverflow.push_back({3, 300});
    bad.delOverflow.push_back({1, 260});  // unsorted
    expectThrowsRuntime([&] { (void)lf::detail::copyFlatA3m(bad); }, "copyFlatA3m unsorted delOverflow");
    expectThrowsRuntime([&] { (void)lf::detail::capMainMsaFlat(bad, 8, nullptr); }, "capMainMsaFlat unsorted delOverflow");
  }
  {
    lf::detail::FlatA3m bad = makeFlat({"ACDE"});
    bad.delOverflow.push_back({1, -5});  // negative overflow value
    expectThrowsRuntime([&] { (void)lf::detail::copyFlatA3m(bad); }, "copyFlatA3m negative delOverflow");
    expectThrowsRuntime([&] { (void)lf::detail::capMainMsaFlat(bad, 8, nullptr); }, "capMainMsaFlat negative delOverflow");
    expectThrowsRuntime([&] { (void)lf::detail::pairedIntoUnpairedFlat(&bad, nullptr, nullptr, nullptr); },
                        "pairedIntoUnpairedFlat negative delOverflow");
    expectThrowsRuntime([&] {
      (void)lf::af3MsaFromPreparsedFlat(false, {}, true, std::move(bad), false, {}, nullptr);
    }, "af3MsaFromPreparsedFlat negative delOverflow");
  }

  // encodeFlatInPlace short non-empty colKind
  {
    lf::detail::FlatA3m f = makeFlat({"ACDE"});
    const auto& luts = lf::detail::af3CodeLuts();
    std::vector<uint8_t> shortCk = {0, 0};
    expectThrowsRuntime([&] {
      lf::detail::encodeFlatInPlace(f, shortCk, luts.prot, luts.rna, luts.dna);
    }, "encodeFlatInPlace short colKind");
  }

  // flatOf rejects malformed A3m
  {
    lf::A3m bad;
    bad.depth = 2;
    bad.length = 4;
    bad.sequences = {"ACDE"};  // too few rows
    bad.deletions = {{0, 0, 0, 0}, {0, 0, 0, 0}};
    expectThrowsRuntime([&] { (void)lf::detail::flatOf(bad); }, "flatOf truncated sequences");
  }
  {
    lf::A3m bad;
    bad.depth = 1;
    bad.length = 4;
    bad.sequences = {"AC"};  // short row
    bad.deletions = {{0, 0, 0, 0}};
    expectThrowsRuntime([&] { (void)lf::detail::flatOf(bad); }, "flatOf short sequence row");
  }
}

void testDepthZeroAndZeroLengthEdgeCases() {
  // 1. depth==0 with expectedQuery must throw cleanly instead of dereferencing rowSeq(0)
  {
    lf::detail::FlatA3m empty;
    empty.depth = 0;
    empty.length = 4;
    std::string q = "ACDE";
    expectThrowsRuntime([&] {
      (void)lf::af3MsaFromPreparsedFlat(false, {}, true, std::move(empty), false, {}, nullptr,
                                        0, nullptr, false, false, false, -1, &q);
    }, "af3MsaFromPreparsedFlat depth==0 with expectedQuery");
  }

  // 2. depth==0 with pairing==1 (resolved==true): both paired and unpaired empty -> no OOB row 0 access
  {
    lf::detail::FlatA3m pEmpty, uEmpty;
    pEmpty.depth = 0; pEmpty.length = 4;
    uEmpty.depth = 0; uEmpty.length = 4;
    std::vector<int> chains = {0, 0, 1, 1};
    lf::FlatMsaRows fm = lf::af3MsaFromPreparsedFlat(
        true, std::move(pEmpty), true, std::move(uEmpty), false, {}, nullptr,
        0, &chains, false, false, false, /*pairing=*/1);
    check(fm.rows == 0 && fm.width == 4 && fm.profileRows == 0, "resolved depth==0 paired+unpaired");
  }

  // 3. depth==0 paired with non-empty unpaired under pairing==1 (resolved==true)
  {
    lf::detail::FlatA3m pEmpty;
    pEmpty.depth = 0; pEmpty.length = 4;
    lf::detail::FlatA3m u = makeFlat({"ACDE", "ACDF"});
    std::vector<int> chains = {0, 0, 1, 1};
    lf::FlatMsaRows fm = lf::af3MsaFromPreparsedFlat(
        true, std::move(pEmpty), true, std::move(u), false, {}, nullptr,
        0, &chains, false, false, false, /*pairing=*/1);
    check(fm.rows == 1 && fm.width == 4 && fm.profileRows == 2, "resolved depth==0 paired + non-empty unpaired");
  }

  // 4. depth==0 with mainMsaCap > 0 and paired.ok == true
  {
    lf::detail::FlatA3m pEmpty, uEmpty;
    pEmpty.depth = 0; pEmpty.length = 4;
    uEmpty.depth = 0; uEmpty.length = 4;
    lf::FlatMsaRows fm = lf::af3MsaFromPreparsedFlat(
        true, std::move(pEmpty), true, std::move(uEmpty), false, {}, nullptr,
        /*mainMsaCap=*/16, nullptr, false, false, false, /*pairing=*/-1);
    check(fm.rows == 0 && fm.width == 4 && fm.profileRows == 0, "mainMsaCap depth==0 paired+unpaired");
  }

  // 5. length==0 with depth > 0 (null seq/del8 buffers): UBSan-clean across all flat helpers & af3MsaFromPreparsedFlat
  {
    lf::A3m zeroLenA3m;
    zeroLenA3m.depth = 2;
    zeroLenA3m.length = 0;
    zeroLenA3m.sequences = {"", ""};
    zeroLenA3m.deletions = {{}, {}};
    lf::detail::FlatA3m z = lf::detail::flatOf(zeroLenA3m);
    check(z.depth == 2 && z.length == 0, "flatOf zero-length");

    lf::detail::FlatA3m zc = lf::detail::copyFlatA3m(z);
    check(zc.depth == 2 && zc.length == 0, "copyFlatA3m zero-length");

    lf::detail::FlatA3m zcap = lf::detail::capMainMsaFlat(z, 1, nullptr);
    check(zcap.depth == 2 && zcap.length == 0, "capMainMsaFlat zero-length");

    lf::detail::FlatA3m zpu = lf::detail::pairedIntoUnpairedFlat(&z, &zc, nullptr, nullptr, 1);
    check(zpu.depth == 0 && zpu.length == 0, "pairedIntoUnpairedFlat zero-length");

    lf::detail::FlatA3m zp, zu, zprof;
    zp.depth = 2; zp.length = 0;
    zu.depth = 3; zu.length = 0;
    zprof.depth = 2; zprof.length = 0;
    lf::FlatMsaRows fm1 = lf::af3MsaFromPreparsedFlat(
        true, lf::detail::copyFlatA3m(zp), true, lf::detail::copyFlatA3m(zu), true, lf::detail::copyFlatA3m(zprof),
        nullptr, 0, nullptr, false, false, false, /*pairing=*/-1, nullptr, false, false, /*preEncodedMask=*/7u);
    check(fm1.width == 0 && fm1.profileWidth == 0 && fm1.profileRows == 2, "preEncoded zero-length");

    lf::FlatMsaRows fm2 = lf::af3MsaFromPreparsedFlat(
        true, std::move(zp), true, std::move(zu), true, std::move(zprof),
        nullptr, /*mainMsaCap=*/4, nullptr, false, false, false, /*pairing=*/-1);
    check(fm2.width == 0 && fm2.profileWidth == 0 && fm2.profileRows == 2, "mainMsaCap zero-length");
  }

  // 6. Direct low-level zero-length UBSan checks
  {
    const auto& luts = lf::detail::af3CodeLuts();
    lf::detail::encodeRowCharsToCodes(nullptr, 0, nullptr, luts.prot, luts.rna, luts.dna, nullptr);
    lf::detail::writeDelClippedRow(nullptr, 0, 255, nullptr);
    lf::detail::writeDelClippedRow(nullptr, -1, 127, nullptr);

    lf::detail::FlatA3m empty;
    std::vector<std::pair<size_t, int>> ov;
    lf::detail::copyFlatRow(empty, 0, 0, 0, nullptr, nullptr, 0, ov);

    lf::detail::FixedSliceSet fss;
    fss.init(4, nullptr, 0, nullptr, 0, 0, 0);
    check(fss.insert(1, 0), "FixedSliceSet zero-width insert first");
    check(!fss.insert(2, 0), "FixedSliceSet zero-width insert duplicate");
    check(fss.contains(nullptr), "FixedSliceSet zero-width contains");

    // Non-zero offset with null base and width==0 must not perform nullptr + off pointer arithmetic (UBSan).
    lf::detail::FixedSliceSet fssOff;
    fssOff.init(4, nullptr, 16, nullptr, 16, 8, 0);
    check(fssOff.insert(1, 3), "FixedSliceSet zero-width non-zero off insert first");
    check(!fssOff.insert(2, 5), "FixedSliceSet zero-width non-zero off insert duplicate");

    lf::detail::ArenaStringSet ass;
    ass.init(4, 0);
    check(ass.insert(nullptr, 0), "ArenaStringSet zero-len insert first");
    check(!ass.insert(nullptr, 0), "ArenaStringSet zero-len insert duplicate");
  }
}

void testV2HardeningAndParity() {
  // 1. copyFlatA3m / validation rejects RawByteBuf with size > cap / null data and duplicate delOverflow indices.
  {
    lf::detail::FlatA3m f;
    f.depth = 1;
    f.length = 4;
    f.seq.setSize(4);   // cap == 0, ptr == nullptr
    f.del8.reserve(4);
    f.del8.setSize(4);
    expectThrowsRuntime([&] { (void)lf::detail::copyFlatA3m(f); },
                        "copyFlatA3m seq size > cap / null data");
  }
  {
    lf::detail::FlatA3m f;
    f.depth = 1;
    f.length = 4;
    f.seq.reserve(4);
    f.seq.setSize(4);
    f.del8.setSize(4);  // cap == 0, ptr == nullptr
    expectThrowsRuntime([&] { (void)lf::detail::copyFlatA3m(f); },
                        "copyFlatA3m del8 size > cap / null data");
  }
  {
    lf::detail::FlatA3m f = makeFlat({"ACDE"});
    f.delOverflow = {{1, 300}, {1, 301}};
    expectThrowsRuntime([&] { (void)lf::detail::copyFlatA3m(f); },
                        "copyFlatA3m duplicate delOverflow index");
  }

  // 2. unpackFlatMsaRows rejects inconsistent FlatByteVec (sz > cap / null ptr).
  {
    lf::FlatMsaRows bad;
    bad.rows = 1;
    bad.width = 4;
    bad.msa.sz = 4;
    bad.deletionMatrix.resize(4);
    expectThrowsRuntime([&] { (void)lf::unpackFlatMsaRows(bad); },
                        "unpackFlatMsaRows inconsistent msa FlatByteVec");
  }
  {
    lf::FlatMsaRows bad;
    bad.profileRows = 1;
    bad.profileWidth = 4;
    bad.profileMsa.resize(4);
    bad.profileDel8.sz = 4;
    expectThrowsRuntime([&] { (void)lf::unpackFlatMsaRows(bad); },
                        "unpackFlatMsaRows inconsistent profileDel8 FlatByteVec");
  }
  {
    lf::FlatMsaRows bad;
    bad.profileRows = 1;
    bad.profileWidth = 4;
    bad.profileMsa.resize(4);
    bad.profileDel8.resize(4);
    bad.profileDel8.data()[1] = 255;
    bad.profileDelOverflow.push_back({1, -7});
    expectThrowsRuntime([&] { (void)lf::unpackFlatMsaRows(bad); },
                        "unpackFlatMsaRows negative profileDelOverflow");
  }

  // 3. flatOf rejects negative deletion counts.
  {
    lf::A3m neg;
    neg.depth = 1;
    neg.length = 3;
    neg.sequences = {"ACD"};
    neg.deletions = {{0, -1, 0}};
    expectThrowsRuntime([&] { (void)lf::detail::flatOf(neg); }, "flatOf negative deletion");
  }

  // 4. encodeFlatInPlace validates colKind length even when depth == 0.
  {
    lf::detail::FlatA3m empty;
    empty.depth = 0;
    empty.length = 4;
    std::vector<uint8_t> shortColKind = {0, 1};
    const auto& luts = lf::detail::af3CodeLuts();
    expectThrowsRuntime([&] {
      lf::detail::encodeFlatInPlace(empty, shortColKind, luts.prot, luts.rna, luts.dna);
    }, "encodeFlatInPlace depth==0 short colKind");
  }

  // 5. profFromUnp with profL == 0 and nProf > 0 (profileOk == false) must not read empty profileBlock.
  {
    lf::detail::FlatA3m zu;
    zu.depth = 3;
    zu.length = 0;
    lf::FlatMsaRows fm = lf::af3MsaFromPreparsedFlat(
        false, {}, true, std::move(zu), false, {}, nullptr,
        0, nullptr, false, false, false, /*pairing=*/-1);
    check(fm.width == 0 && fm.rows == 3 && fm.profileRows == 3 && fm.profileWidth == 0,
          "profFromUnp zero-length pEnd guard");
  }

  // 6. pairedOk=true with pairedA.depth==0 matches pairedOk=false across unresolved, resolved,
  // mainMsaCap>0, rf3ProfileMsa, if2ProfileMsa, and direct pairedIntoUnpaired/pairedIntoUnpairedFlat.
  {
    lf::detail::FlatA3m u1 = makeFlat({"ACDE", "ACDF", "ACDG"});
    lf::detail::FlatA3m u2 = lf::detail::copyFlatA3m(u1);
    lf::detail::FlatA3m pEmpty;
    pEmpty.depth = 0;
    pEmpty.length = 4;
    lf::FlatMsaRows withEmptyPaired = lf::af3MsaFromPreparsedFlat(
        true, std::move(pEmpty), true, std::move(u1), false, {}, nullptr,
        0, nullptr, false, false, false, /*pairing=*/-1);
    lf::FlatMsaRows withoutPaired = lf::af3MsaFromPreparsedFlat(
        false, {}, true, std::move(u2), false, {}, nullptr,
        0, nullptr, false, false, false, /*pairing=*/-1);
    check(withEmptyPaired.rows == withoutPaired.rows && withEmptyPaired.rows == 3,
          "unresolved empty paired preserves query row");
    check(withEmptyPaired.unpairedFrom == withoutPaired.unpairedFrom &&
          withEmptyPaired.msa == withoutPaired.msa &&
          withEmptyPaired.deletionMatrix == withoutPaired.deletionMatrix,
          "unresolved empty paired matches no-paired exactly");
  }
  {
    lf::detail::FlatA3m u1 = makeFlat({"ACDE", "ACDF", "ACDG"});
    lf::detail::FlatA3m u2 = lf::detail::copyFlatA3m(u1);
    lf::detail::FlatA3m pEmpty;
    pEmpty.depth = 0;
    pEmpty.length = 4;
    std::vector<int> chains = {0, 0, 1, 1};
    lf::FlatMsaRows withEmptyPaired = lf::af3MsaFromPreparsedFlat(
        true, std::move(pEmpty), true, std::move(u1), false, {}, nullptr,
        0, &chains, false, false, false, /*pairing=*/1);
    lf::FlatMsaRows withoutPaired = lf::af3MsaFromPreparsedFlat(
        false, {}, true, std::move(u2), false, {}, nullptr,
        0, &chains, false, false, false, /*pairing=*/1);
    check(withEmptyPaired.rows == withoutPaired.rows &&
          withEmptyPaired.unpairedFrom == withoutPaired.unpairedFrom &&
          withEmptyPaired.msa == withoutPaired.msa &&
          withEmptyPaired.deletionMatrix == withoutPaired.deletionMatrix,
          "resolved empty paired matches no-paired exactly");
  }
  {
    // mainMsaCap > 0 + rf3ProfileMsa / if2ProfileMsa with empty paired matches pairedOk=false.
    std::vector<int> chains = {0, 0, 1, 1};
    for (int pairing : {-1, 1}) {
      for (int mode = 0; mode < 3; ++mode) {
        const bool rf3Prof = (mode == 1);
        const bool if2Prof = (mode == 2);
        lf::detail::FlatA3m u1 = makeFlat({"ACDE", "ACDF", "ACDG"});
        lf::detail::FlatA3m u2 = lf::detail::copyFlatA3m(u1);
        lf::detail::FlatA3m pEmpty;
        pEmpty.depth = 0;
        pEmpty.length = 4;
        lf::FlatMsaRows withEmptyPaired = lf::af3MsaFromPreparsedFlat(
            true, std::move(pEmpty), true, std::move(u1), false, {}, nullptr,
            /*mainMsaCap=*/8, &chains, false, rf3Prof, if2Prof, pairing);
        lf::FlatMsaRows withoutPaired = lf::af3MsaFromPreparsedFlat(
            false, {}, true, std::move(u2), false, {}, nullptr,
            /*mainMsaCap=*/8, &chains, false, rf3Prof, if2Prof, pairing);
        check(withEmptyPaired.rows == withoutPaired.rows &&
                  withEmptyPaired.rows == (pairing == 1 ? 2 : 3),
              "mainMsaCap/profile empty paired matches no-paired row count");
        check(withEmptyPaired.unpairedFrom == withoutPaired.unpairedFrom &&
              withEmptyPaired.msa == withoutPaired.msa &&
              withEmptyPaired.deletionMatrix == withoutPaired.deletionMatrix &&
              withEmptyPaired.profileRows == withoutPaired.profileRows &&
              withEmptyPaired.profileMsa == withoutPaired.profileMsa &&
              withEmptyPaired.profileDel8 == withoutPaired.profileDel8,
              "mainMsaCap/profile empty paired matches no-paired exactly");
      }
    }
  }
  {
    // Direct pairedIntoUnpaired / pairedIntoUnpairedFlat with dedupe=0 and empty paired preserves row 0.
    std::vector<int> chains = {0, 0, 1, 1};
    lf::detail::FlatA3m uFlat = makeFlat({"ACDE", "ACDF"});
    lf::detail::FlatA3m pEmptyFlat;
    pEmptyFlat.depth = 0;
    pEmptyFlat.length = 4;
    lf::detail::FlatA3m flatWithEmpty =
        lf::detail::pairedIntoUnpairedFlat(&uFlat, &pEmptyFlat, &chains, nullptr, /*dedupe=*/0);
    lf::detail::FlatA3m flatWithout =
        lf::detail::pairedIntoUnpairedFlat(&uFlat, nullptr, &chains, nullptr, /*dedupe=*/0);
    check(flatWithEmpty.depth == 2 && flatWithEmpty.depth == flatWithout.depth &&
          flatWithEmpty.seq.size() == flatWithout.seq.size() &&
          std::memcmp(flatWithEmpty.seq.data(), flatWithout.seq.data(), flatWithout.seq.size()) == 0 &&
          flatWithEmpty.del8.size() == flatWithout.del8.size() &&
          std::memcmp(flatWithEmpty.del8.data(), flatWithout.del8.data(), flatWithout.del8.size()) == 0,
          "pairedIntoUnpairedFlat dedupe=0 empty paired matches nullptr paired");

    lf::A3m uA3m;
    uA3m.depth = 2;
    uA3m.length = 4;
    uA3m.sequences = {"ACDE", "ACDF"};
    uA3m.deletions = {{0, 0, 0, 0}, {0, 0, 0, 0}};
    lf::A3m pEmptyA3m;
    pEmptyA3m.depth = 0;
    pEmptyA3m.length = 4;
    lf::A3m a3mWithEmpty = lf::pairedIntoUnpaired(&uA3m, &pEmptyA3m, &chains, nullptr, /*dedupe=*/0);
    lf::A3m a3mWithout = lf::pairedIntoUnpaired(&uA3m, nullptr, &chains, nullptr, /*dedupe=*/0);
    check(a3mWithEmpty.depth == 2 && a3mWithEmpty.sequences == a3mWithout.sequences &&
          a3mWithEmpty.deletions == a3mWithout.deletions,
          "pairedIntoUnpaired dedupe=0 empty paired matches nullptr paired");
  }

  // 7. Parallel bigWork paths (depth * length >= 512 KiB, depth >= 256) under ASan+UBSan,
  // including pairedIntoUnpairedFlat dedupe==1 and dedupe==2 parity against pairedIntoUnpaired.
  {
    const int depth = 520;
    const int len = 1024;
    std::vector<std::string> pSeqs((size_t)depth);
    std::vector<std::string> uSeqs((size_t)depth);
    for (int r = 0; r < depth; ++r) {
      std::string s((size_t)len, 'A');
      s[0] = (char)('A' + (r % 20));
      s[1] = (char)('A' + ((r / 20) % 20));
      s[2] = (char)('A' + (r / 400));
      s[512] = (char)('A' + (r % 20));
      s[513] = (char)('A' + ((r / 20) % 20));
      s[514] = (char)('A' + (r / 400));
      pSeqs[(size_t)r] = s;
      std::string u = s;
      if (r > 0) {
        u[3] = (r % 3 == 0) ? 'A' : 'C';
        u[515] = (r % 2 == 0) ? 'A' : 'D';
      }
      uSeqs[(size_t)r] = u;
    }
    std::vector<int> chains((size_t)len, 0);
    for (int c = 512; c < len; ++c) chains[(size_t)c] = 1;
    std::vector<std::string> kinds((size_t)len, "protein");

    lf::detail::FlatA3m pA = makeFlat(pSeqs);
    lf::detail::FlatA3m uA = makeFlat(uSeqs);
    lf::A3m pRef, uRef;
    pRef.depth = depth; pRef.length = len; pRef.sequences = pSeqs;
    pRef.deletions.assign((size_t)depth, std::vector<int>((size_t)len, 0));
    uRef.depth = depth; uRef.length = len; uRef.sequences = uSeqs;
    uRef.deletions.assign((size_t)depth, std::vector<int>((size_t)len, 0));
    for (int dedupe : {1, 2}) {
      lf::detail::FlatA3m fOut = lf::detail::pairedIntoUnpairedFlat(&uA, &pA, &chains, &kinds, dedupe);
      lf::A3m rOut = lf::pairedIntoUnpaired(&uRef, &pRef, &chains, &kinds, dedupe);
      check(fOut.depth == rOut.depth && fOut.length == rOut.length,
            "parallel pairedIntoUnpairedFlat depth/length parity");
      bool rowsMatch = true;
      for (int r = 0; r < rOut.depth && rowsMatch; ++r) {
        if (std::memcmp(fOut.rowSeq(r), rOut.sequences[(size_t)r].data(), (size_t)len) != 0) rowsMatch = false;
      }
      check(rowsMatch, "parallel pairedIntoUnpairedFlat dedupe==1/2 sequence parity");
    }

    lf::FlatMsaRows fmResolved = lf::af3MsaFromPreparsedFlat(
        true, lf::detail::copyFlatA3m(pA), true, lf::detail::copyFlatA3m(uA), false, {}, nullptr,
        0, &chains, false, false, false, /*pairing=*/1);
    check(fmResolved.width == len && fmResolved.rows > depth && fmResolved.profileRows == depth,
          "parallel resolved bigWork path");
    lf::MsaRows unpacked = lf::unpackFlatMsaRows(fmResolved);
    check((int)unpacked.msa.size() == fmResolved.rows && (int)unpacked.profileMsa.size() == depth,
          "parallel unpackFlatMsaRows");

    lf::FlatMsaRows fmCap = lf::af3MsaFromPreparsedFlat(
        true, std::move(pA), true, std::move(uA), false, {}, nullptr,
        /*mainMsaCap=*/600, &chains, false, false, false, /*pairing=*/-1);
    check(fmCap.width == len && fmCap.rows >= depth && fmCap.profileRows == depth,
          "parallel mainMsaCap bigWork path");
  }
}

void testValidOverflowAndOversizedBuffersPreserved() {
  // Valid FlatA3m with >255 deletions and oversized seq/del8 buffers preserves exact values.
  lf::detail::FlatA3m f = makeFlat({"ACDE", "ACDF"}, {{0, 300, 0, 0}, {5, 0, 400, 0}});
  f.seq.reserve(16);
  f.seq.setSize(16);
  f.del8.reserve(16);
  f.del8.setSize(16);

  lf::detail::FlatA3m copied = lf::detail::copyFlatA3m(f);
  check(copied.depth == 2 && copied.length == 4, "copyFlatA3m dims");
  check(copied.seq.size() == 8 && copied.del8.size() == 8, "copyFlatA3m trims oversized buffer to depth*length");
  check(copied.delOverflow.size() == 2 && copied.delOverflow[0].second == 300 && copied.delOverflow[1].second == 400,
        "copyFlatA3m preserves sorted delOverflow");

  lf::FlatMsaRows fm = lf::af3MsaFromPreparsedFlat(false, {}, true, std::move(f), false, {}, nullptr);
  lf::MsaRows mm = lf::unpackFlatMsaRows(fm);
  check(mm.profileDeletionMatrix.size() == 2, "profile rows");
  check(mm.profileDeletionMatrix[0][1] == 300.0f && mm.profileDeletionMatrix[1][2] == 400.0f,
        "profile >255 deletion overflow preserved with oversized input buffers");
  check(mm.deletionMatrix[0][1] == 127 && mm.deletionMatrix[1][2] == 127,
        "MSA deletion matrix clipped to 127");
}

}  // namespace

int main() {
  testEndToEndRnaProtenixAndAllGapIf2();
  testFlatValidationRejectsMalformed();
  testDepthZeroAndZeroLengthEdgeCases();
  testV2HardeningAndParity();
  testValidOverflowAndOversizedBuffersPreserved();
  std::printf("PASS: msa_flat_bounds_test (%d checks)\n", gChecks);
  return 0;
}
