// Regression test: BioEmu2 refuses a protein sequence letter it cannot type, instead of substituting an alanine.
// protCodeLut maps '-' to the MSA gap token (GAP), which is >= 0 and so passed the residue walk's `p < 0` guard and
// became an alanine whose res_type was the gap id; any other unmapped letter fell back to "ALA" as well. The nucleic
// branch already refused an unknown base. Complements #341 (af3 --sequence letters) for BioEmu2's own job reader.
// g++ -std=c++17 -O1 -g -ffp-contract=off -fsanitize=address,undefined -fno-omit-frame-pointer -Ifeaturise featurise/bioemu2_sequence_letters_test.cpp -ldl -o /tmp/bioemu2_sequence_letters_test && /tmp/bioemu2_sequence_letters_test
#include "bioemu2_features.h"
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>

static std::string jobWith(const std::string& sequence) {
  return "{\"name\":\"t\",\"sequences\":[{\"protein\":{\"id\":\"A\",\"sequence\":\"" + sequence + "\"}}]}";
}

static void accepts(const std::string& sequence, const char* label) {
  try {
    (void)lf::bioemu2::jobFromAf3Json(lf::parseJson(jobWith(sequence)));
  } catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL %s: %s was refused: %s\n", label, sequence.c_str(), e.what());
    std::exit(1);
  }
}

static void refuses(const std::string& sequence, const char* label) {
  try {
    (void)lf::bioemu2::jobFromAf3Json(lf::parseJson(jobWith(sequence)));
  } catch (const std::runtime_error& e) {
    if (std::string(e.what()).find("is not one of the twenty amino acids") != std::string::npos) return;
    std::fprintf(stderr, "FAIL %s: refused with the wrong message: %s\n", label, e.what());
    std::exit(1);
  }
  std::fprintf(stderr, "FAIL %s: %s was accepted\n", label, sequence.c_str());
  std::exit(1);
}

int main() {
  // The twenty, together and one at a time.
  accepts("ARNDCEQGHILKMFPSTWYV", "the twenty");
  for (char c : std::string("ARNDCEQGHILKMFPSTWYV")) accepts(std::string("AA") + c + "AA", "single residue");

  // This reader deliberately maps XJBZOU to UNK_PROT: that policy is kept.
  for (char c : std::string("XJBZOU")) accepts(std::string("AA") + c + "AA", "unknown-residue policy letter");

  // The gap. This is the defect: GAP == 1 is >= 0, so it passed as a residue type.
  refuses("ACDEFG-HIK", "an aligned sequence pasted in");
  refuses("-", "a lone gap");
  refuses("AA-AA", "a gap mid-chain");

  // Everything else the LUT leaves at -1.
  refuses("mkvlaa", "lowercase");
  refuses("ACD5EFG", "a digit");
  refuses("ACD*EFG", "a stop codon");
  refuses("ACD.EFG", "a Stockholm pad");
  refuses("ACD EFG", "a space");

  // Exactly 26 of the 256 bytes are acceptable: the twenty plus XJBZOU.
  int ok = 0;
  for (int b = 1; b < 256; ++b) {
    const int code = lf::bioemu2::protCode((char)(unsigned char)b);
    if (code >= 0 && code != lf::bioemu2::GAP) ++ok;
  }
  if (ok != 26) {
    std::fprintf(stderr, "FAIL: %d acceptable bytes, expected 26\n", ok);
    std::exit(1);
  }

  std::printf("bioemu2 sequence letters: ok\n");
  return 0;
}
