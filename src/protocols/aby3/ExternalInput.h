#pragma once

#include "src/protocols/aby3/Plan.h"
#include <algorithm>
#include <cerrno>
#include <chrono>
#include <limits>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <unistd.h>

namespace gpu_mpc::ingress {
using plan::U;

inline U timestamp() {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(
      std::chrono::steady_clock::now().time_since_epoch()).count();
}

inline void transfer(int fd, void *data, size_t size, bool sending) {
  auto *p = static_cast<unsigned char *>(data);
  while (size) {
    auto n = sending ? ::send(fd, p, size, 0) : ::recv(fd, p, size, 0);
    if (n < 0 && errno == EINTR) continue;
    if (n <= 0) throw std::runtime_error("external input channel closed");
    p += n;
    size -= n;
  }
}

struct Layout {
  std::array<size_t, 2> words{};
  std::vector<size_t> offsets, counts;
  explicit Layout(const std::vector<plan::Tensor> &inputs) {
    for (const auto &tensor : inputs) {
      auto &total = words.at(tensor.owner);
      size_t n = 1;
      for (auto dim : tensor.shape) {
        if (dim && n > SIZE_MAX / dim) throw std::overflow_error("external input shape");
        n *= dim;
      }
      if (n > SIZE_MAX / sizeof(U) - total) throw std::overflow_error("external input bytes");
      offsets.push_back(total);
      counts.push_back(n);
      total += n;
    }
  }
};

// The launcher gives each worker only the two file descriptors for its slots.
// Each external owner maps all three of its own share components for writing.
class Mapping {
 public:
  Mapping(int fd, size_t words, bool producer) : length_(std::max<size_t>(words * sizeof(U), 1)) {
    if (producer && ::ftruncate(fd, length_) != 0)
      throw std::runtime_error("resize external share memory");
    struct stat status;
    if (::fstat(fd, &status) != 0 || static_cast<size_t>(status.st_size) != length_)
      throw std::runtime_error("external share size mismatch");
    void *address = ::mmap(nullptr, length_, PROT_READ | (producer ? PROT_WRITE : 0),
                           MAP_SHARED, fd, 0);
    if (address == MAP_FAILED) throw std::runtime_error("map external share memory");
    data_ = static_cast<U *>(address);
  }
  Mapping(const Mapping &) = delete;
  ~Mapping() { ::munmap(data_, length_); }
  U *data() const { return data_; }
  size_t bytes() const { return length_; }
 private:
  size_t length_;
  U *data_;
};

struct Times { U start, finish; };
}  // namespace gpu_mpc::ingress
