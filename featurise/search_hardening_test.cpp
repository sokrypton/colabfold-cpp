// Offline regression for lf::search protocol, URL, retry, tar size, ticket, and A3M assembly hardening.
// c++ -std=c++20 -O2 -Wall -Wextra -Werror -fsanitize=address,undefined -fno-sanitize-recover=all -pthread featurise/search_hardening_test.cpp -o /tmp/search_hardening_test && /tmp/search_hardening_test
#include <cstring>
#include <functional>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "search.h"

namespace {

std::string makeTarHeader(const char* name, const char* sizeField, char type = '0') {
  std::string h(512, '\0');
  std::memcpy(&h[0], name, std::strlen(name));
  std::memcpy(&h[124], sizeField, std::strlen(sizeField));
  h[156] = type;
  std::memcpy(&h[257], "ustar", 5);
  return h;
}

std::string makeTarFile(const std::string& name, const std::string& body) {
  char oct[12];
  std::snprintf(oct, sizeof(oct), "%011llo", (unsigned long long)body.size());
  std::string out = makeTarHeader(name.c_str(), oct);
  out += body;
  const size_t rem = body.size() % 512;
  if (rem != 0) out.append(512 - rem, '\0');
  return out;
}

bool throwsRuntime(const std::function<void()>& fn) {
  try {
    fn();
    return false;
  } catch (const std::runtime_error&) {
    return true;
  }
}

}  // namespace

int main() {
  int failed = 0;
  auto check = [&](bool ok, const char* msg) {
    if (!ok) {
      std::cerr << "FAIL: " << msg << "\n";
      ++failed;
    }
  };

  // 1. URL validation in isHttpUrl and setMsaServer.
  check(lf::search::isHttpUrl("https://api.colabfold.com"), "isHttpUrl accepts https");
  check(lf::search::isHttpUrl("HTTP://localhost:8080/v1"), "isHttpUrl accepts uppercase HTTP");
  check(lf::search::isHttpUrl("https://example.com/a?x=1"), "isHttpUrl accepts query after host");
  for (const std::string& bad : std::vector<std::string>{
           "", "http://", "https://", "http:///path", "https://?q=1", "https://#frag",
           "file:///etc/passwd", "ftp://example.com", "https://example.com/a b",
           "https://example.com/a\nb", std::string("https://example.com/\0x", 22)}) {
    check(!lf::search::isHttpUrl(bad), ("isHttpUrl rejects " + bad).c_str());
    check(throwsRuntime([&] { lf::search::setMsaServer(bad); }),
          ("setMsaServer rejects " + bad).c_str());
  }
  check(throwsRuntime([] { lf::search::setMsaServer("https://api.colabfold.com?a=1"); }),
        "setMsaServer rejects query string");
  check(throwsRuntime([] { lf::search::setMsaServer("https://api.colabfold.com#frag"); }),
        "setMsaServer rejects fragment");
  {
    const std::string saved = lf::search::msaServer();
    lf::search::setMsaServer("HTTPS://msa.example.org/api");
    check(lf::search::apiUrl() == "HTTPS://msa.example.org/api/", "apiUrl appends trailing slash");
    lf::search::msaServer() = saved;
  }

  // 2. requestImpl skips sleeping after the final attempt, retries 408/429/5xx/0, and stops on 4xx.
  {
    std::vector<int> sleeps;
    int calls = 0;
    check(throwsRuntime([&] {
      (void)lf::search::search_detail::requestImpl(
          "https://api.colabfold.com/ticket/msa", "test",
          [&] {
            ++calls;
            return lf::search::Response{503, ""};
          },
          [&](int ms) { sleeps.push_back(ms); });
    }),
          "requestImpl throws after 5 consecutive 503 responses");
    check(calls == 5, "requestImpl makes exactly 5 attempts");
    check(sleeps == std::vector<int>({500, 1000, 2000, 4000}),
          "requestImpl sleeps 4 times and skips sleeping after the final attempt");
  }
  {
    std::vector<int> sleeps;
    int calls = 0;
    const std::string body = lf::search::search_detail::requestImpl(
        "https://api.colabfold.com/ticket/msa", "test",
        [&] {
          static const int kStatuses[] = {408, 429, 507, 0, 200};
          const int s = kStatuses[calls++];
          return lf::search::Response{s, s == 200 ? "ok" : ""};
        },
        [&](int ms) { sleeps.push_back(ms); });
    check(body == "ok" && calls == 5 && sleeps.size() == 4,
          "requestImpl retries 408, 429, 507, and 0 and returns body on 200");
  }
  {
    std::vector<int> sleeps;
    int calls = 0;
    check(throwsRuntime([&] {
      (void)lf::search::search_detail::requestImpl(
          "https://api.colabfold.com/ticket/msa", "test",
          [&] {
            ++calls;
            return lf::search::Response{404, ""};
          },
          [&](int ms) { sleeps.push_back(ms); });
    }),
          "requestImpl throws immediately on 404");
    check(calls == 1 && sleeps.empty(), "requestImpl does not retry or sleep on 404");
  }

  // 3. readTarFiles rejects empty/whitespace-only octal size field.
  for (const char* emptySize : {"", "            "}) {
    std::string tar = makeTarHeader("blank.a3m", emptySize);
    tar.append(1024, '\0');
    check(throwsRuntime([&] { (void)lf::search::readTarFiles(tar); }),
          "readTarFiles rejects empty octal size field");
  }

  // 4. gunzip roundtrips a valid gzip stream and rejects corrupt bytes.
  {
    // Standard gzip stream for "hello\n"
    static const unsigned char kHelloGz[] = {
        0x1f, 0x8b, 0x08, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x03, 0xcb, 0x48, 0xcd,
        0xc9, 0xc9, 0xe7, 0x02, 0x00, 0x20, 0x30, 0x3a, 0x36, 0x06, 0x00, 0x00, 0x00};
    const std::string gz(reinterpret_cast<const char*>(kHelloGz), sizeof(kHelloGz));
    check(lf::search::gunzip(gz) == "hello\n", "gunzip decompresses valid gzip bytes");
    check(throwsRuntime([] { (void)lf::search::gunzip("not a gzip stream"); }),
          "gunzip rejects invalid gzip bytes");
  }

  // 5. runJobWith validates ticket IDs and bounds submit/poll retries.
  for (const std::string& badId : std::vector<std::string>{
           "../secret", "a/b", "id?x=1", "id#frag", ".", "..", "id with space",
           std::string(257, 'a')}) {
    check(throwsRuntime([&] {
      (void)lf::search::search_detail::runJobWith(
          "https://api.colabfold.com/", ">101\nACDE\n", "msa", "env", {},
          [&](const std::string&, const auto*, const std::string&) {
            return "{\"id\":\"" + badId + "\",\"status\":\"PENDING\"}";
          },
          [] {}, [](const std::string& b) { return b; });
    }),
          ("runJobWith rejects unsafe ticket id '" + badId + "'").c_str());
  }
  {
    int pauses = 0;
    check(throwsRuntime([&] {
      (void)lf::search::search_detail::runJobWith(
          "https://api.colabfold.com/", ">101\nACDE\n", "msa", "env", {},
          [](const std::string&, const auto*, const std::string&) {
            return std::string("{\"status\":\"RATELIMIT\"}");
          },
          [&] { ++pauses; }, [](const std::string& b) { return b; },
          /*maxSubmitRetries=*/2, /*maxWaitRetries=*/2, /*maxPollAttempts=*/5);
    }),
          "runJobWith throws when submission RATELIMIT retries exceed cap");
    check(pauses == 2, "runJobWith pauses exactly maxSubmitRetries times before failing");
  }
  {
    int step = 0;
    int pauses = 0;
    std::string errMsg;
    try {
      (void)lf::search::search_detail::runJobWith(
          "https://api.colabfold.com/", ">101\nACDE\n", "msa", "env", {},
          [&](const std::string&, const auto*, const std::string&) {
            if (step++ == 0) return std::string("{\"id\":\"ok_1\",\"status\":\"PENDING\"}");
            return std::string("{\"status\":\"UNKNOWN\"}");
          },
          [&] { ++pauses; }, [](const std::string& b) { return b; },
          /*maxSubmitRetries=*/2, /*maxWaitRetries=*/2, /*maxPollAttempts=*/10);
    } catch (const std::runtime_error& e) {
      errMsg = e.what();
    }
    check(!errMsg.empty() && errMsg.find("ticket/ok_1") != std::string::npos,
          "runJobWith throws with ticket resume URL when consecutive UNKNOWN polls exceed maxWaitRetries");
    check(pauses == 3, "runJobWith stops after 1 initial poll + 2 UNKNOWN wait retries");
  }
  {
    int step = 0;
    int pauses = 0;
    std::string errMsg;
    try {
      (void)lf::search::search_detail::runJobWith(
          "https://api.colabfold.com/", ">101\nACDE\n", "msa", "env", {},
          [&](const std::string&, const auto*, const std::string&) {
            if (step++ == 0) return std::string("{\"id\":\"ok_2\",\"status\":\"PENDING\"}");
            return std::string("{\"status\":\"RUNNING\"}");
          },
          [&] { ++pauses; }, [](const std::string& b) { return b; },
          /*maxSubmitRetries=*/2, /*maxWaitRetries=*/2, /*maxPollAttempts=*/3);
    } catch (const std::runtime_error& e) {
      errMsg = e.what();
    }
    check(!errMsg.empty() &&
              errMsg.find("https://api.colabfold.com/ticket/ok_2") != std::string::npos &&
              errMsg.find("https://api.colabfold.com/result/download/ok_2") != std::string::npos,
          "runJobWith throws with ticket and download URLs when explicit maxPollAttempts is exceeded");
    check(pauses == 3, "runJobWith pauses exactly maxPollAttempts times");
  }
  {
    int step = 0;
    int pauses = 0;
    const std::string longOut = lf::search::search_detail::runJobWith(
        "https://api.colabfold.com/", ">101\nACDE\n", "msa", "env", {},
        [&](const std::string&, const auto*, const std::string&) {
          const int cur = step++;
          if (cur == 0) return std::string("{\"id\":\"long_job\",\"status\":\"PENDING\"}");
          if (cur <= 800) return std::string(cur <= 400 ? "{\"status\":\"PENDING\"}" : "{\"status\":\"RUNNING\"}");
          if (cur == 801) return std::string("{\"status\":\"COMPLETE\"}");
          return std::string("LONG_TAR");
        },
        [&] { ++pauses; }, [](const std::string& b) { return b; });
    check(longOut == "LONG_TAR" && pauses == 801,
          "runJobWith default keeps waiting through long PENDING/RUNNING queues (>720 polls)");
  }
  {
    std::vector<std::string> urls;
    int step = 0;
    const std::string out = lf::search::search_detail::runJobWith(
        "https://api.colabfold.com/", ">101\nACDE\n", "msa", "env", {},
        [&](const std::string& url, const auto*, const std::string&) {
          urls.push_back(url);
          if (step == 0) { ++step; return std::string("{\"id\":\"job-1_a.2\",\"status\":\"PENDING\"}"); }
          if (step == 1) { ++step; return std::string("{\"status\":\"RUNNING\"}"); }
          if (step == 2) { ++step; return std::string("{\"status\":\"COMPLETE\"}"); }
          return std::string("TAR_BYTES");
        },
        [] {}, [](const std::string& b) { return "UNZIP:" + b; });
    check(out == "UNZIP:TAR_BYTES" && urls.size() == 4 &&
              urls[0] == "https://api.colabfold.com/ticket/msa" &&
              urls[1] == "https://api.colabfold.com/ticket/job-1_a.2" &&
              urls[3] == "https://api.colabfold.com/result/download/job-1_a.2",
          "runJobWith completes valid ticket lifecycle and passes payload through decompress");
  }

  // 6. assembleSearchOne validates environmental A3M query sequence (even when length matches).
  {
    const std::string badEnvTar =
        makeTarFile("uniref.a3m", ">101\nACDEFG\n>h1\nACDEFG\n") +
        makeTarFile("bfd.mgnify30.metaeuk30.smag30.a3m", ">101\nGGGGGG\n>h2\nGGGGGG\n") +
        std::string(1024, '\0');
    check(throwsRuntime([&] { (void)lf::search::search_detail::assembleSearchOne("ACDEFG", badEnvTar); }),
          "assembleSearchOne rejects mismatched environmental A3M query sequence of identical length");

    const std::string goodTar =
        makeTarFile("uniref.a3m", ">101\nACDEFG\n>h1\nACDEFA\n") +
        makeTarFile("bfd.mgnify30.metaeuk30.smag30.a3m", ">101\nACDEFG\n>h2\nACDEFL\n") +
        std::string(1024, '\0');
    const auto res = lf::search::search_detail::assembleSearchOne("ACDEFG", goodTar);
    check(lf::parseA3m(res.a3m).sequences.size() == 4,
          "assembleSearchOne accepts matching uniref and environmental blocks");
  }

  // 7. searchPaired handles empty input and rejects FASTA injection; assembleSearchPaired checks alignment.
  {
    const auto emptyRes = lf::search::searchPaired({}, {});
    check(emptyRes.empty(), "searchPaired({}) returns empty without network call");
    check(throwsRuntime([] { (void)lf::search::searchPaired({"ACDE\n>102\nFGHI"}, {}); }),
          "searchPaired rejects FASTA header injection");
  }
  {
    std::string pairBody = ">101\nACDE\n>h1\nACDA\n";
    pairBody.push_back('\0');
    pairBody += ">102\nFGHI\n";
    const std::string badDepthTar = makeTarFile("pair.a3m", pairBody) + std::string(1024, '\0');
    check(throwsRuntime([&] {
      (void)lf::search::search_detail::assembleSearchPaired({"ACDE", "FGHI"}, badDepthTar);
    }),
          "assembleSearchPaired rejects mismatched paired row counts");

    pairBody += ">h2\nFGHL\n";
    const std::string goodPairTar = makeTarFile("pair.a3m", pairBody) + std::string(1024, '\0');
    const auto paired = lf::search::search_detail::assembleSearchPaired({"ACDE", "FGHI"}, goodPairTar);
    check(paired.size() == 2 && lf::parseA3m(paired[0]).sequences.size() == 2 &&
              lf::parseA3m(paired[1]).sequences.size() == 2,
          "assembleSearchPaired accepts aligned paired blocks");
  }

  if (failed) return 1;
  std::cout << "PASS: search.h hardening tests passed\n";
  return 0;
}
