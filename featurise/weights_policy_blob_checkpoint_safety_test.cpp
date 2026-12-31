// Standalone offline regression test for annotated_policy.h, checkpoint.h,
// af2_weights.h, af3_weights.h, and fetch.h hardening fixes.
// c++ -O2 -std=c++20 -Wall -Wextra -D_USE_MATH_DEFINES -D_GLIBCXX_DEBUG -Ifeaturise featurise/weights_policy_blob_checkpoint_safety_test.cpp -o weights_policy_blob_checkpoint_safety_test
#include "af2_weights.h"
#include "af3_weights.h"
#include "annotated_policy.h"
#include "checkpoint.h"
#include "fetch.h"

#include <chrono>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <type_traits>
#include <vector>

namespace {

namespace fs = std::filesystem;

void check(bool ok, const char* msg) {
  if (!ok) throw std::runtime_error(msg);
}

template <typename Fn>
void expectThrows(Fn&& fn, const char* msg) {
  try {
    fn();
  } catch (const std::runtime_error&) {
    return;
  }
  throw std::runtime_error(msg);
}

bool policyEqual(const lf::AnnotatedPolicy& a, const lf::AnnotatedPolicy& b) {
  return a.polymerLinks == b.polymerLinks && a.atomizeLinks == b.atomizeLinks &&
         a.oneResiduePairEdge == b.oneResiduePairEdge &&
         a.singleInterResidue == b.singleInterResidue &&
         a.templates == b.templates &&
         a.fixedLigandReference == b.fixedLigandReference;
}

void writeBytes(const fs::path& p, const std::string& bytes) {
  std::ofstream f(p, std::ios::binary);
  check(static_cast<bool>(f), "cannot open temp file for writing");
  f.write(bytes.data(), (std::streamsize)bytes.size());
  check(static_cast<bool>(f), "failed writing temp file");
}

void testAnnotatedPolicyAliases() {
  for (const auto& [alias, canonical] : lf::familyAliases()) {
    check(policyEqual(lf::annotatedPolicy(alias), lf::annotatedPolicy(canonical)),
          "annotatedPolicy alias diverged from canonical policy");
  }
  check(lf::annotatedPolicy("af3").polymerLinks, "af3 policy");
  check(lf::annotatedPolicy("chai").oneResiduePairEdge, "chai policy");
  check(lf::annotatedPolicy("if2").polymerLinks, "if2 policy");
  check(lf::annotatedPolicy("intellifold").polymerLinks, "intellifold policy");
  check(lf::annotatedPolicy("openbind").atomizeLinks, "openbind policy");
  check(policyEqual(lf::annotatedPolicy("rf3"), lf::annotatedPolicy("rosettafold3")), "rf3 policy");
  check(policyEqual(lf::annotatedPolicy("mol-1"), lf::annotatedPolicy("mol1")), "mol-1 policy");
}

void testCheckpointPaths(const fs::path& root) {
  const fs::path multi = root / "ckpt_multi";
  fs::create_directories(multi);
  writeBytes(multi / "a.bin.zst", "");
  writeBytes(multi / "b.int8.bin.zst", "");
  for (const std::string& src : {
           std::string("https://example.invalid/b.int8.bin.zst\n"),
           std::string("https://example.invalid/b.int8.bin.zst\r\n"),
           std::string("C:\\weights\\af3am\\b.int8.bin.zst\r\n"),
           std::string("dir\\sub/b.int8.bin.zst"),
       }) {
    writeBytes(multi / ".source", src);
    check(lf::checkpointName(multi.string()) == "b", "checkpointName mismatch on .source variant");
  }

  const fs::path single = root / "ckpt_single";
  fs::create_directories(single);
  writeBytes(single / "model_1_multimer_v3.fp16.bin.zst", "");
  check(lf::checkpointName(single.string()) == "model_1_multimer_v3", "single checkpoint stem");
}

void testAf2WeightsGuards() {
  using namespace lf::weights;

  // 1. Monomer IPA divisibility and source-extent checks.
  auto makeValidIpa = [] {
    Shapes s;
    // H=2, Pq=2, Pkv=4, S=3, C=5
    s.shape["tw"] = {2};
    s.shape["qpb"] = {12};      // 3 * H * Pq = 12
    s.shape["qpw"] = {5, 12};   // C * 12 = 60
    s.shape["kvpb"] = {24};     // 3 * H * Pkv = 24
    s.shape["kvpw"] = {5, 24};  // C * 24 = 120
    s.shape["qsb"] = {6};       // H * S = 6
    s.shape["qsw"] = {5, 6};    // C * 6 = 30
    s.shape["kvsb"] = {12};     // 2 * H * S = 12
    s.shape["kvsw"] = {5, 12};  // C * 12 = 60
    const std::vector<Af2Leaf> leaves = {
        {"structureModule", "invariant_point_attention/trainable_point_weights", "tw"},
        {"structureModule", "invariant_point_attention/q_point_local/bias", "qpb"},
        {"structureModule", "invariant_point_attention/q_point_local/weights", "qpw"},
        {"structureModule", "invariant_point_attention/kv_point_local/bias", "kvpb"},
        {"structureModule", "invariant_point_attention/kv_point_local/weights", "kvpw"},
        {"structureModule", "invariant_point_attention/q_scalar/bias", "qsb"},
        {"structureModule", "invariant_point_attention/q_scalar/weights", "qsw"},
        {"structureModule", "invariant_point_attention/kv_scalar/bias", "kvsb"},
        {"structureModule", "invariant_point_attention/kv_scalar/weights", "kvsw"},
    };
    return std::pair{s, leaves};
  };

  {
    auto [s, leaves] = makeValidIpa();
    check(!af2LeafLines(leaves, s, false).empty(), "valid monomer IPA");
  }
  for (const auto& [badTensor, badShape, label] : std::vector<std::tuple<std::string, std::vector<long long>, const char*>>{
           {"qpb", {13}, "non-divisible q_point_local/bias"},
           {"kvpb", {25}, "non-divisible kv_point_local/bias"},
           {"qsb", {7}, "non-divisible q_scalar/bias"},
           {"qpw", {5, 4}, "truncated q_point_local/weights"},
           {"kvpw", {5, 4}, "truncated kv_point_local/weights"},
           {"qsw", {5, 4}, "truncated q_scalar/weights"},
           {"kvsb", {4}, "truncated kv_scalar/bias"},
           {"kvsw", {5, 4}, "truncated kv_scalar/weights"},
       }) {
    auto [s, leaves] = makeValidIpa();
    s.shape[badTensor] = badShape;
    expectThrows([&] { af2LeafLines(leaves, s, false); }, label);
  }

  // 2. Monomer pair_activiations/weights refuses >73 rows.
  {
    Shapes s;
    s.shape["pa"] = {65, 16};
    const std::vector<Af2Leaf> leaves = {{"embedding", "pair_activiations/weights", "pa"}};
    check(!af2LeafLines(leaves, s, false).empty(), "65-row pair_activiations valid");

    s.shape["pa"] = {73, 16};
    check(!af2LeafLines(leaves, s, false).empty(), "73-row pair_activiations valid");

    s.shape["pa"] = {74, 16};
    expectThrows([&] { af2LeafLines(leaves, s, false); }, "74-row pair_activiations must throw");
  }
}

void testAf3WeightsGuards() {
  using namespace lf::weights;

  // 1. affinityModuleWeights rejects 1-D tensors instead of OOB vector indexing.
  {
    Shapes s;
    s.shape[AFFINITY_STACK1 + "/triangle_multiplication_outgoing/left_norm_input/scale"] = {2};
    s.shape["diffuser/affinity/affinity_module1/s_to_z_prod_in1/weights"] = {8, 16};
    Walk w(s);
    expectThrows([&] {
      affinityModuleWeights(w, "affinity.m1", "diffuser/affinity/affinity_module1", AFFINITY_STACK1);
    }, "affinity 1-D scale must throw");

    Shapes s2;
    s2.shape[AFFINITY_STACK1 + "/triangle_multiplication_outgoing/left_norm_input/scale"] = {2, 16};
    s2.shape["diffuser/affinity/affinity_module1/s_to_z_prod_in1/weights"] = {8};
    Walk w2(s2);
    expectThrows([&] {
      affinityModuleWeights(w2, "affinity.m1", "diffuser/affinity/affinity_module1", AFFINITY_STACK1);
    }, "affinity 1-D in1 must throw");
  }

  // 2. trunkWeights (Mol-1 PairMixer) rejects 1-D trunk_pair_in/weights.
  {
    Shapes s;
    s.shape[PAIRMIXER + "/single_attention_q_projection/bias"] = {0};
    s.shape[PAIRFORMER_AFTER_MIXER + "/single_attention_q_projection/bias"] = {0};
    s.shape[MSA_STACK + "/outer_product_mean/output_b"] = {0};
    s.shape[EVO + "/~_relative_encoding/position_activations/weights"] = {10, 16};
    s.shape[EVO + "/single_activations/weights"] = {10, 8};
    s.shape[EVO + "/extra_msa_target_feat/weights"] = {10, 8};
    for (const char* nm : {"left_single/weights", "right_single/weights",
                           "prev_embedding_layer_norm/scale", "prev_embedding_layer_norm/offset",
                           "prev_embedding/weights", "msa_activations/weights",
                           "prev_single_embedding_layer_norm/scale", "prev_single_embedding_layer_norm/offset",
                           "prev_single_embedding/weights"}) {
      s.shape[EVO + "/" + nm] = {8};
    }
    s.shape[TEMPLATE + "/z_norm/scale"] = {16};
    s.shape[TEMPLATE + "/z_norm/offset"] = {16};
    s.shape[TEMPLATE + "/z_proj/weights"] = {16, 16};
    s.shape[TEMPLATE + "/a_proj/weights"] = {16, 16};
    s.shape[TEMPLATE + "/v_norm/scale"] = {16};
    s.shape[TEMPLATE + "/v_norm/offset"] = {16};
    s.shape[TEMPLATE + "/u_proj/weights"] = {16, 16};
    for (const char* dir : {"outgoing", "incoming"}) {
      const std::string p = TEMPLATE_FUSED_STACK + "/triangle_multiplication_" + dir + "/";
      for (const char* lf : {"left_norm_input/scale", "left_norm_input/offset", "projection/weights",
                             "gate/weights", "center_norm/scale", "center_norm/offset",
                             "output_projection/weights", "gating_linear/weights"}) {
        s.shape[p + lf] = {2, 16};
      }
    }
    for (const char* which : {"1", "2"}) {
      const std::string p = TEMPLATE_FUSED_STACK + "/pair_attention" + which + "/";
      s.shape[p + "q_projection/weights"] = {2, 4, 4, 16};
      for (const char* lf : {"act_norm/scale", "act_norm/offset", "pair_bias_projection/weights",
                             "k_projection/weights", "v_projection/weights",
                             "gating_query/weights", "output_projection/weights"}) {
        s.shape[p + lf] = {2, 16};
      }
    }
    for (const char* lf : {"pair_transition/input_layer_norm/scale", "pair_transition/input_layer_norm/offset",
                           "pair_transition/transition1/weights", "pair_transition/transition2/weights"}) {
      s.shape[TEMPLATE_FUSED_STACK + "/" + lf] = {2, 16};
    }
    s.shape[EVO + "/trunk_pair_in/weights"] = {16};  // 1-D malformed
    Walk w(s);
    bool dw = false;
    expectThrows([&] { trunkWeights(w, dialectNamed("mol1"), dw); },
                 "1-D trunk_pair_in/weights must throw");
  }

  // 3. atomPairNorm, fold2, fold3, and pairNormProjections guards.
  {
    Shapes s;
    s.shape["r/pair_input_layer_norm/scale"] = {3, 16};
    s.shape["r/pair_logits_projection/weights"] = {3, 16, 4};
    Walk w(s);
    const PairNorm ok = atomPairNorm(w, "r", true);
    check(ok.C == 16 && ok.H == 4 && ok.blocks == 3, "valid atomPairNorm");
    pairNormProjection(w, "p", ok);
    pairNormProjections(w, "ps", ok);

    Shapes sBadB0;
    sBadB0.shape["r/pair_input_layer_norm/scale"] = {3, 16};
    sBadB0.shape["r/pair_logits_projection/weights"] = {1, 16, 4};
    Walk wBadB0(sBadB0);
    expectThrows([&] { atomPairNorm(wBadB0, "r", true); }, "atomPairNorm b0!=3 must throw");

    Shapes sShortScale;
    sShortScale.shape["r/pair_input_layer_norm/scale"] = {1, 16};
    sShortScale.shape["r/pair_logits_projection/weights"] = {3, 16, 4};
    Walk wShortScale(sShortScale);
    expectThrows([&] { atomPairNorm(wShortScale, "r", true); }, "atomPairNorm short scale must throw");

    Shapes sNonDiv;
    sNonDiv.shape["r/pair_input_layer_norm/scale"] = {3, 16};
    sNonDiv.shape["r/pair_logits_projection/weights"] = {3, 17};
    Walk wNonDiv(sNonDiv);
    expectThrows([&] { atomPairNorm(wNonDiv, "r", true); }, "atomPairNorm non-divisible proj must throw");

    expectThrows([&] { w.fold2("f2", LLONG_MAX / 2, 4, "s", 0, "p", 0); }, "fold2 overflow must throw");
    expectThrows([&] { w.fold3("f3", LLONG_MAX / 2, 3, 2, "s", 0, "p", 0); }, "fold3 overflow must throw");

    PairNorm huge{true, "s", "p", LLONG_MAX / 4, 4, 3};
    expectThrows([&] { pairNormProjections(w, "ps", huge); }, "pairNormProjections overflow must throw");
  }

  // 4. diffusionWeights perBlockPairLayerNorm shape consistency checks.
  auto makeDiffShapes = [](long long scaleSuperBlocks, long long scaleB, long long scaleC) {
    Shapes s;
    const std::string sn = stackName(true);
    const std::string tx = txStackFor(true);
    s.shape[ENCODER + "/pair_input_layer_norm/scale"] = {16};
    s.shape[ENCODER + "/pair_logits_projection/weights"] = {16, 4};
    s.shape[DECODER + "/pair_input_layer_norm/scale"] = {16};
    s.shape[DECODER + "/pair_logits_projection/weights"] = {16, 4};
    s.shape[TX + "/" + sn + "/" + sn + "/pair_logits_projection/weights"] = {2, 4, 16, 4};
    s.shape[TX + "/" + sn + "/" + sn + "/pair_input_layer_norm/scale"] = {scaleSuperBlocks, scaleB, scaleC};
    s.shape[tx + "q_projection/weights"] = {2, 4, 8, 2, 4};
    s.shape[tx + "ffw_transition1/weights"] = {2, 4, 8, 32};
    s.shape[HEAD + "/single_cond_initial_projection/weights"] = {8, 8};
    s.shape[HEAD + "/single_cond_embedding_norm/scale"] = {8};
    s.shape[HEAD + "/single_cond_embedding_projection/weights"] = {8, 8};
    s.shape[HEAD + "/output_norm/scale"] = {8};
    s.shape[HEAD + "/pair_cond_initial_projection/weights"] = {155, 16};
    s.shape["diffuser/evoformer/single_activations/weights"] = {10, 8};
    s.shape[HEAD + "/pair_cond_initial_norm/scale"] = {155};
    for (int i = 0; i < 2; ++i) {
      const std::string p = HEAD + "/pair_transition_" + std::to_string(i);
      s.shape[p + "ffw_layer_norm/scale"] = {16};
      s.shape[p + "ffw_layer_norm/offset"] = {16};
      s.shape[p + "ffw_transition1/weights"] = {16, 32};
      s.shape[p + "ffw_transition2/weights"] = {32, 16};
      const std::string sp = HEAD + "/single_transition_" + std::to_string(i);
      s.shape[sp + "ffw_layer_norm/scale"] = {8};
      s.shape[sp + "ffw_layer_norm/offset"] = {8};
      s.shape[sp + "ffw_transition1/weights"] = {8, 16};
      s.shape[sp + "ffw_transition2/weights"] = {16, 8};
    }
    s.shape[HEAD + "/single_cond_initial_norm/scale"] = {8};
    s.shape[HEAD + "/fourier_embedding_weight"] = {8};
    s.shape[HEAD + "/fourier_embedding_bias"] = {8};
    s.shape[HEAD + "/noise_embedding_initial_norm/scale"] = {8};
    s.shape[HEAD + "/noise_embedding_initial_projection/weights"] = {8, 8};
    return s;
  };
  for (const auto& [sb, b, c, label] : std::vector<std::tuple<long long, long long, long long, const char*>>{
           {1, 4, 16, "scale superBlocks < proj superBlocks"},
           {2, 8, 16, "scale B != projShape[1]"},
           {2, 4, 32, "scale C != projShape[2]"},
       }) {
    Shapes s = makeDiffShapes(sb, b, c);
    Walk w(s);
    bool threwMismatched = false;
    try {
      diffusionWeights(w, "diffusion", dialectNamed("openfold3"), false);
    } catch (const std::runtime_error& e) {
      const std::string msg = e.what();
      threwMismatched = (msg.find("mismatched") != std::string::npos ||
                         msg.find("too small") != std::string::npos);
    }
    check(threwMismatched, label);
  }
}

void testFetchHardening(const fs::path& root) {
  static_assert(!std::is_copy_constructible_v<lf::fetch::Lock>);
  static_assert(!std::is_copy_assignable_v<lf::fetch::Lock>);

  // Normal Lock acquisition/release on a temp directory.
  const fs::path lockDir = root / "lock_dir";
  fs::create_directories(lockDir);
  {
    lf::fetch::Lock lk(lockDir.string());
    check(lk.fd >= 0, "Lock opened fd");
  }

  // Strict Content-Length parsing.
  check(lf::fetch::parseContentLength("HTTP/1.1 200 OK\r\nContent-Length: 12345\r\n\r\n") == 12345,
        "valid Content-Length");
  check(lf::fetch::parseContentLength(
            "HTTP/1.1 302 Found\r\nContent-Length: 0\r\n\r\n"
            "HTTP/1.1 200 OK\r\ncontent-length:   9876543210 \t\r\n\r\n") == 9876543210LL,
        "redirect then valid Content-Length");
  check(lf::fetch::parseContentLength(
            "HTTP/1.1 302 Found\r\nContent-Length: 100\r\n\r\n"
            "HTTP/1.1 200 OK\r\nContent-Length: 123junk\r\n") == -1,
        "trailing junk after redirect must fail");
  check(lf::fetch::parseContentLength("Content-Length: abc\r\n") == -1, "non-numeric Content-Length");
  check(lf::fetch::parseContentLength("Content-Length: 0\r\n") == -1, "zero Content-Length");
  check(lf::fetch::parseContentLength("Content-Length: -5\r\n") == -1, "negative Content-Length");
  check(lf::fetch::parseContentLength("Content-Length: +5\r\n") == -1, "plus-signed Content-Length");
  check(lf::fetch::parseContentLength("Content-Length: 99999999999999999999999999999\r\n") == -1,
        "overflowing Content-Length");
  check(lf::fetch::parseContentLength(std::string("Content-Length: 42") + '\0' + "junk\r\n") == -1,
        "embedded NUL Content-Length");

  // Strict .source stale blob name extraction.
  check(lf::fetch::sourceBlobName("https://huggingface.co/x/af3.int8.bin.zst\n") == "af3.int8.bin.zst",
        "valid URL .source");
  check(lf::fetch::sourceBlobName("C:\\cache\\model_1_ptm.int8.bin.zst\r\n") == "model_1_ptm.int8.bin.zst",
        "valid Windows .source");
  for (const std::string& bad : {
           std::string(""),
           std::string("   \r\n"),
           std::string("https://example.invalid/"),
           std::string(".fetch.lock"),
           std::string(".."),
           std::string("."),
           std::string(".bin.zst"),
           std::string("foo.txt"),
           std::string("foo.bin.zst.bak"),
           std::string("bad") + '\0' + "x.bin.zst",
       }) {
    check(lf::fetch::sourceBlobName(bad).empty(), "malformed .source must be ignored");
  }

  // Overflow-safe byte range partitioning.
  {
    const auto r100 = lf::fetch::computeByteRanges(100, 8);
    check(r100.size() == 8 && r100.front().first == 0 && r100.back().second == 99, "100-byte ranges");
    for (size_t i = 1; i < r100.size(); ++i)
      check(r100[i].first == r100[i - 1].second + 1, "100-byte contiguous");

    const auto r1 = lf::fetch::computeByteRanges(1, 8);
    check(r1.size() == 1 && r1[0].first == 0 && r1[0].second == 0, "1-byte range");

    const auto rMax = lf::fetch::computeByteRanges(LLONG_MAX, 8);
    check(rMax.size() == 8 && rMax.front().first == 0 && rMax.back().second == LLONG_MAX - 1,
          "LLONG_MAX 8-part ranges");
    for (size_t i = 1; i < rMax.size(); ++i)
      check(rMax[i].first == rMax[i - 1].second + 1, "LLONG_MAX contiguous");

    const auto rMax1 = lf::fetch::computeByteRanges(LLONG_MAX, 1);
    check(rMax1.size() == 1 && rMax1[0].first == 0 && rMax1[0].second == LLONG_MAX - 1,
          "LLONG_MAX 1-part range");

    expectThrows([] { (void)lf::fetch::computeByteRanges(0, 8); }, "size 0 range must throw");
    expectThrows([] { (void)lf::fetch::computeByteRanges(-10, 8); }, "negative size range must throw");
    expectThrows([] { (void)lf::fetch::computeByteRanges(100, 0); }, "parts 0 range must throw");
  }
}

}  // namespace

int main() {
  const fs::path root = fs::temp_directory_path() /
      ("lf_weights_policy_blob_test_" +
       std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
  fs::create_directories(root);
  struct Cleanup {
    fs::path p;
    ~Cleanup() { std::error_code ec; fs::remove_all(p, ec); }
  } guard{root};

  testAnnotatedPolicyAliases();
  testCheckpointPaths(root);
  testAf2WeightsGuards();
  testAf3WeightsGuards();
  testFetchHardening(root);

  std::cout << "weights_policy_blob_checkpoint_safety_test: ok\n";
  return 0;
}
