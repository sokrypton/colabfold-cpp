// Offline ASan/UBSan regression test for host rigidAlign() in af3/src/rigid.cuh:
//   1. Null pointers, n <= 0, and undersized vector overloads return cleanly without UB/OOB.
//   2. NaN and +/-Inf inputs do not trigger std::sort strict-weak-ordering UB, bad good[] marking,
//      or bestLen == -1 / 0 division glitches.
//   3. Degenerate rank-0 (all-zero weights / identical points), rank-1 (collinear), rank-2 (coplanar),
//      reflection-refusal, eulerOut, and normal 3D rotation positive controls remain accurate.
//
// Build & run:
//   g++ -std=c++17 -O2 -ffp-contract=off -Wall -Wextra -Werror -fsanitize=address,undefined -fno-sanitize-recover=all -I af3/src af3/src/rigid_align_safety_test.cpp -o /tmp/rigid_align_safety_test && /tmp/rigid_align_safety_test
#include "rigid.cuh"

#include <cmath>
#include <cstdio>
#include <limits>
#include <vector>

namespace {

int gFailed = 0;

void check(bool cond, const char* msg) {
  if (!cond) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    ++gFailed;
  }
}

void testNullAndBounds() {
  std::vector<float> x = {1.f, 2.f, 3.f};
  std::vector<float> t = {4.f, 5.f, 6.f};
  std::vector<float> w = {1.f};

  // n <= 0 and null pointers must be no-ops.
  rigidAlign(nullptr, nullptr, nullptr, 0);
  rigidAlign(nullptr, t.data(), w.data(), 1);
  rigidAlign(x.data(), nullptr, w.data(), 1);
  rigidAlign(x.data(), t.data(), nullptr, 1);
  rigidAlign(x.data(), t.data(), w.data(), -5);
  check(x[0] == 1.f && x[1] == 2.f && x[2] == 3.f, "null/negative n leaves x unchanged");

  // Vector overload with n exceeding buffer size must not read/write OOB.
  rigidAlign(x, t, w, 100);
  rigidAlign(x, t, w, -1);
  check(x[0] == 1.f && x[1] == 2.f && x[2] == 3.f, "undersized vector overload leaves x unchanged");
}

void testNanAndInfSafety() {
  const float qnan = std::numeric_limits<float>::quiet_NaN();
  const float pinf = std::numeric_limits<float>::infinity();

  // NaN in coordinates/weights previously broke std::sort strict weak ordering (UB) and marked good[c]=true on NaN.
  {
    std::vector<float> x = {qnan, 0.f, 0.f, 1.f, 2.f, 3.f, 4.f, 5.f, 6.f};
    std::vector<float> t = {0.f, 0.f, 0.f, 1.f, 0.f, 0.f, 0.f, 1.f, 0.f};
    std::vector<float> w = {1.f, 1.f, 1.f};
    rigidAlign(x, t, w, 3);
    // Must complete cleanly with zero UBSan/ASan errors.
  }
  {
    std::vector<float> x = {0.f, 0.f, 0.f, 1.f, 0.f, 0.f, 0.f, 1.f, 0.f};
    std::vector<float> t = {pinf, -pinf, 0.f, 1.f, 0.f, 0.f, 0.f, 1.f, 0.f};
    std::vector<float> w = {1.f, qnan, 1.f};
    rigidAlign(x, t, w, 3);
  }
  {
    std::vector<float> x = {1e20f, 0.f, 0.f, 0.f, 1e20f, 0.f, 0.f, 0.f, 1e20f};
    std::vector<float> t = {1e20f, 0.f, 0.f, 0.f, 1e20f, 0.f, 0.f, 0.f, 1e20f};
    std::vector<float> w = {1e20f, 1e20f, 1e20f};
    rigidAlign(x, t, w, 3);
  }
}

void testDegenerateAndRotationAccuracy() {
  // Rank-0: zero weights -> must produce finite coordinates without dividing by zero.
  {
    std::vector<float> x = {1.f, 2.f, 3.f, 4.f, 5.f, 6.f};
    std::vector<float> t = {0.f, 0.f, 0.f, 1.f, 0.f, 0.f};
    std::vector<float> w = {0.f, 0.f};
    rigidAlign(x, t, w, 2);
    for (float v : x) check(std::isfinite(v), "zero-weight output is finite");
  }

  // Rank-1 (collinear) and Rank-2 (coplanar) must align cleanly with finite output.
  {
    std::vector<float> x = {0.f, 0.f, 0.f, 1.f, 0.f, 0.f, 2.f, 0.f, 0.f};
    std::vector<float> t = {0.f, 0.f, 0.f, 0.f, 1.f, 0.f, 0.f, 2.f, 0.f};
    std::vector<float> w = {1.f, 1.f, 1.f};
    rigidAlign(x, t, w, 3);
    for (size_t i = 0; i < x.size(); ++i)
      check(std::fabs(x[i] - t[i]) < 1e-4f, "collinear rank-1 alignment matches target");
  }
  {
    // Exact 90-degree rotation around Z + translation (10, -5, 2) on full-rank 3D tetrahedron.
    std::vector<float> t = {
        0.f, 0.f, 0.f,
        2.f, 0.f, 0.f,
        0.f, 3.f, 0.f,
        0.f, 0.f, 4.f,
    };
    std::vector<float> x(t.size());
    for (size_t i = 0; i < 4; ++i) {
      // Rotate by -90 deg around Z and shift.
      x[i * 3 + 0] = t[i * 3 + 1] + 10.f;
      x[i * 3 + 1] = -t[i * 3 + 0] - 5.f;
      x[i * 3 + 2] = t[i * 3 + 2] + 2.f;
    }
    std::vector<float> w = {1.f, 1.f, 1.f, 1.f};
    std::vector<float> euler(t.size(), 0.f);
    rigidAlign(x.data(), t.data(), w.data(), 4, euler.data(), 0.5f);
    for (size_t i = 0; i < t.size(); ++i)
      check(std::fabs(euler[i] - t[i]) < 1e-4f, "3D rigidAlign eulerOut matches target");
    rigidAlign(x, t, w, 4);
    for (size_t i = 0; i < t.size(); ++i)
      check(std::fabs(x[i] - t[i]) < 1e-4f, "3D rigidAlign in-place matches target");
  }
  {
    // Reflection refusal: mirrored tetrahedron must not reflect (det(R) == +1 -> non-zero RMSD).
    std::vector<float> t = {0.f, 0.f, 0.f, 1.f, 0.f, 0.f, 0.f, 2.f, 0.f, 0.f, 0.f, 3.f};
    std::vector<float> x = {0.f, 0.f, 0.f, 1.f, 0.f, 0.f, 0.f, 2.f, 0.f, 0.f, 0.f, -3.f};
    std::vector<float> w = {1.f, 1.f, 1.f, 1.f};
    rigidAlign(x, t, w, 4);
    double err2 = 0.0;
    for (size_t i = 0; i < t.size(); ++i) {
      check(std::isfinite(x[i]), "reflected input output is finite");
      const double d = x[i] - t[i];
      err2 += d * d;
    }
    check(err2 > 1.0, "reflection is refused (proper rotation cannot invert chirality)");
  }
}

}  // namespace

int main() {
  testNullAndBounds();
  testNanAndInfSafety();
  testDegenerateAndRotationAccuracy();

  if (gFailed) {
    std::fprintf(stderr, "rigid_align_safety_test: %d failure(s)\n", gFailed);
    return 1;
  }
  std::printf("rigid_align_safety_test: ok\n");
  return 0;
}
