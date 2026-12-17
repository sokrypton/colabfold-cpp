// The one declaration a port's .cu needs to run as a standalone command (cpp/featurise/standalone.cpp, compiled by
// g++ exactly as the featuriser binary is and linked in): `port` is "af3", "af2", "ef2" or "bioemu2", `fold` the port's
// own main over a featurised input directory. See cpp/featurise/standalone.h.
#pragma once
#include <functional>
#include <string>
namespace lf::standalone {
int main(const char* port, int argc, char** argv, int (*fold)(int, char**));
inline bool AF2_DROPOUT = false;   // set by an AF2 port that implements inference-time dropout
inline bool WIDE_TOKENS = false;
// Boltz-2's affinity pass (cpp/featurise/boltz_affinity.h): set by the job front end, which holds the input's flags -
// featurises the input again, cropped around `binder` from the first fold's best sample (`coords`, float32 tokens x
// dense x 3), and returns the directory it wrote. Unset when the fold was handed a featurised directory.
inline std::function<std::string(const std::string& coords, const std::string& binder)> AFFINITY_FEATURISE;   // set by an af3 port that folds tokens of over 24 atoms: the featuriser gets --wide-tokens
}
