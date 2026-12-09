#include "templates.h"

#include <exception>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

std::string cifWithRows(const std::string& rows) {
  return "data_occupancy_test\n"
         "loop_\n"
         "_atom_site.group_PDB\n"
         "_atom_site.label_atom_id\n"
         "_atom_site.label_comp_id\n"
         "_atom_site.label_asym_id\n"
         "_atom_site.label_seq_id\n"
         "_atom_site.Cartn_x\n"
         "_atom_site.Cartn_y\n"
         "_atom_site.Cartn_z\n"
         "_atom_site.occupancy\n" +
         rows;
}

void require(bool condition, const char* message) {
  if (!condition) throw std::runtime_error(message);
}

lf::Built build(std::string text, bool af3Policy, bool mapped) {
  const std::vector<std::pair<int, int>> mapping{{0, 0}};
  lf::BuildOptions options;
  options.text = std::move(text);
  options.query = "A";
  options.tokens = 1;
  options.mapping = mapped ? &mapping : nullptr;
  options.policy.seqres = af3Policy;
  return lf::buildTemplate(options);
}

void expectUnreadable(const std::string& text, bool af3Policy, bool mapped) {
  try {
    build(text, af3Policy, mapped);
  } catch (const std::runtime_error& error) {
    require(std::string(error.what()).find("no protein chain") != std::string::npos,
            "Unexpected rejection for the occupancy control");
    return;
  }
  throw std::runtime_error("An unsupported occupancy control was accepted");
}

}  // namespace

int main() {
  try {
    const auto zero = cifWithRows("ATOM CA ALA A 1 11 12 13 0.00\n");
    const auto unknown = cifWithRows("ATOM CA ALA A 1 11 12 13 ?\n");
    const auto mixed = cifWithRows(
        "ATOM CA ALA A 1 11 12 13 1.00\n"
        "ATOM CB ALA A 1 14 15 16 0.00\n");
    require(build(zero, true, true).slot.atoms == 0,
            "Skipped template should not supply coordinates");
    require(build(mixed, true, true).slot.atoms == 1,
            "Mixed-occupancy template lost its positive-occupancy atom");
    expectUnreadable(zero, false, true);
    expectUnreadable(zero, true, false);
    expectUnreadable(unknown, true, true);
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
