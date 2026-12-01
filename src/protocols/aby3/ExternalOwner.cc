// Standalone external model or token input party. It holds no MPC session keys.
#include "src/protocols/aby3/ExternalInput.h"
#include "src/protocols/aby3/Encode.h"
#include <cstdlib>
#ifdef GPU_MPC_OPENSSL_RAND
#include <openssl/rand.h>
#endif
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>

namespace {
using namespace gpu_mpc;
namespace fs = std::filesystem;
using plan::U;
using Raw = std::vector<plan::Bytes>;

void generateShares(const plan::Tensor &tensor, const plan::Bytes &raw,
                    size_t words, U *a, U *b, U *c) {
  // Independent CSPRNG output for each additive mask, on every replay.
  constexpr size_t chunk = 32768;
  int failed = 0;
#pragma omp parallel for if(words >= 4 * chunk) num_threads(8) reduction(|:failed)
  for (size_t offset = 0; offset < words; offset += chunk) {
    size_t n = std::min(chunk, words - offset);
#ifdef GPU_MPC_OPENSSL_RAND
    if (RAND_bytes(reinterpret_cast<unsigned char *>(a + offset), n * sizeof(U)) != 1 ||
        RAND_bytes(reinterpret_cast<unsigned char *>(b + offset), n * sizeof(U)) != 1) {
      failed = 1;
      continue;
    }
#else
    arc4random_buf(a + offset, n * sizeof(U));
    arc4random_buf(b + offset, n * sizeof(U));
#endif
    auto store = [&](size_t i, U x) { c[i] = x - a[i] - b[i]; };
    if (tensor.type == "float32") {
      for (size_t i = offset; i < offset + n; ++i) {
        float x;
        std::memcpy(&x, raw.data() + 4*i, sizeof(x));
        store(i, aby3::encodeFloat(x));
      }
    } else if (tensor.type == "int32") {
      for (size_t i = offset; i < offset + n; ++i) {
        int32_t x;
        std::memcpy(&x, raw.data() + 4*i, sizeof(x));
        store(i, static_cast<U>(x));
      }
    } else {
      for (size_t i = offset; i < offset + n; ++i) {
        U x;
        std::memcpy(&x, raw.data() + 8*i, sizeof(x));
        store(i, x);
      }
    }
  }
  if (failed) throw std::runtime_error("external share CSPRNG failed");
}

void run(char **argv) {
  unsigned owner = std::stoul(argv[1]);
  std::ifstream planFile(argv[2], std::ios::binary);
  auto length = fs::file_size(argv[2]);
  char header[8];
  if (length < 8 || !planFile.read(header, 8) ||
      std::memcmp(header, "MPLAN\1", 6) || !(header[7] & 4))
    throw std::runtime_error("expected an external-input plan");
  std::string protocol, target;
  std::vector<plan::Tensor> tensors;
  plan::Reader reader{planFile, length - 8};
  reader(protocol, target, tensors);
  if (protocol != "aby3" || target != "FM64/fxp18")
    throw std::runtime_error("unsupported external owner encoding");
  ingress::Layout layout(tensors);
  std::array<std::unique_ptr<ingress::Mapping>, 3> memory;
  std::array<int, 3> sockets;
  for (size_t i = 0; i < 3; ++i) {
    sockets[i] = std::stoi(argv[4+i]);
    memory[i] = std::make_unique<ingress::Mapping>(std::stoi(argv[7+i]),
                                                  layout.words.at(owner), true);
    std::memset(memory[i]->data(), 0, memory[i]->bytes());
  }
  std::map<std::string, Raw> resident;
  std::vector<std::string> schedule;
  std::ifstream jobs(argv[3], std::ios::binary);
  std::string dir;
  while (std::getline(jobs, dir, '\0')) {
    schedule.push_back(dir);
    if (resident.count(dir)) continue;
    auto &raw = resident[dir];
    raw.resize(tensors.size());
    for (size_t j = 0; j < tensors.size(); ++j) {
      const auto &t = tensors[j];
      if (t.owner != owner) continue;
      if (t.name.empty() || fs::path(t.name).filename() != t.name ||
          (t.type != "float32" && t.type != "int32" && t.type != "int64"))
        throw std::runtime_error("invalid external input binding");
      auto path = fs::path(dir) / (t.name + ".bin");
      size_t bytes = layout.counts[j] * (t.type == "int64" ? 8 : 4);
      if (fs::file_size(path) != bytes) throw std::runtime_error("wrong size: " + path.string());
      raw[j].resize(bytes);
      std::ifstream file(path, std::ios::binary);
      if (!file.read(reinterpret_cast<char *>(raw[j].data()), bytes))
        throw std::runtime_error("cannot read " + path.string());
    }
  }
  if (!jobs.eof() || schedule.empty()) throw std::runtime_error("invalid owner job schedule");
  char signal = 'R';
  for (int fd : sockets) ingress::transfer(fd, &signal, 1, true);
  for (const auto &path : schedule) {
    for (int fd : sockets) {
      ingress::transfer(fd, &signal, 1, false);
      if (signal != 'G') throw std::runtime_error("unexpected worker request");
    }
    const auto &raw = resident.at(path);
    ingress::Times times{ingress::timestamp(), 0};
    for (size_t j = 0; j < tensors.size(); ++j) {
      if (tensors[j].owner != owner) continue;
      auto offset = layout.offsets[j];
      generateShares(tensors[j], raw[j], layout.counts[j], memory[0]->data()+offset,
                     memory[1]->data()+offset, memory[2]->data()+offset);
    }
    times.finish = ingress::timestamp();
    for (int fd : sockets) ingress::transfer(fd, &times, sizeof(times), true);
  }
}
}
int main(int argc, char **argv) {
  try {
    if (argc != 10) throw std::runtime_error("start external input owner with me");
    run(argv);
  } catch (const std::exception &e) {
    std::cerr << "external owner: " << e.what() << "\n";
    return 1;
  }
}
