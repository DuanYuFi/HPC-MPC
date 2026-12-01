// Share only the edge allocation with the peer through a Unix descriptor.
#pragma once
#include <cuda.h>
#include <sys/socket.h>
#include <unistd.h>
#include <stdexcept>
#include <string>
#include <cstring>

namespace gpu_mpc::aby3 {
inline void checkDriver(CUresult result, const char *operation) {
  if (result != CUDA_SUCCESS) {
    const char *detail = nullptr;
    cuGetErrorString(result, &detail);
    throw std::runtime_error(std::string(operation) + ": " + (detail ? detail : "CUDA driver error"));
  }
}

struct VmmRegion {
  CUdeviceptr address{};
  CUmemGenericAllocationHandle allocation{};
  size_t bytes{};
  bool mapped = false;
  void map(CUdevice device) {
    checkDriver(cuMemAddressReserve(&address, bytes, 0, 0, 0), "reserve mailbox VA");
    checkDriver(cuMemMap(address, bytes, 0, allocation, 0), "map VMM mailbox");
    mapped = true;
    CUmemAccessDesc access{};
    access.location = {CU_MEM_LOCATION_TYPE_DEVICE, device};
    access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    checkDriver(cuMemSetAccess(address, bytes, &access, 1), "grant local GPU mailbox access");
  }
  void close() {
    if (mapped) cuMemUnmap(address, bytes);
    if (address) cuMemAddressFree(address, bytes);
    if (allocation) cuMemRelease(allocation);
    mapped = false;
    address = 0;
    allocation = 0;
  }
  ~VmmRegion() { close(); }
};

inline void sendAllocation(int sock, int fd, size_t bytes) {
  iovec iov{&bytes, sizeof(bytes)};
  alignas(cmsghdr) char control[CMSG_SPACE(sizeof(fd))]{};
  msghdr message{};
  message.msg_iov = &iov;
  message.msg_iovlen = 1;
  message.msg_control = control;
  message.msg_controllen = sizeof(control);
  auto *c = CMSG_FIRSTHDR(&message);
  c->cmsg_level = SOL_SOCKET;
  c->cmsg_type = SCM_RIGHTS;
  c->cmsg_len = CMSG_LEN(sizeof(fd));
  std::memcpy(CMSG_DATA(c), &fd, sizeof(fd));
  if (sendmsg(sock, &message, MSG_NOSIGNAL) != sizeof(bytes))
    throw std::runtime_error("send CUDA allocation descriptor");
}

inline int receiveAllocation(int sock, size_t &bytes) {
  iovec iov{&bytes, sizeof(bytes)};
  alignas(cmsghdr) char control[CMSG_SPACE(sizeof(int))]{};
  msghdr message{};
  message.msg_iov = &iov;
  message.msg_iovlen = 1;
  message.msg_control = control;
  message.msg_controllen = sizeof(control);
  auto n = recvmsg(sock, &message, MSG_WAITALL | MSG_CMSG_CLOEXEC);
  auto *c = CMSG_FIRSTHDR(&message);
  if (n != sizeof(bytes) || (message.msg_flags & MSG_CTRUNC) || !c ||
      c->cmsg_level != SOL_SOCKET || c->cmsg_type != SCM_RIGHTS || c->cmsg_len != CMSG_LEN(sizeof(int)))
    throw std::runtime_error("receive CUDA allocation descriptor");
  int fd;
  std::memcpy(&fd, CMSG_DATA(c), sizeof(fd));
  return fd;
}

struct VmmMailbox {
  VmmRegion owned, imported;
  void open(int socket, size_t bytes) {
    CUdevice device;
    checkDriver(cuCtxGetDevice(&device), "get assigned CUDA device");
    CUmemAllocationProp prop{};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location = {CU_MEM_LOCATION_TYPE_DEVICE, device};
    prop.requestedHandleTypes = CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR;
    size_t granularity;
    checkDriver(cuMemGetAllocationGranularity(&granularity, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM),
                "query shareable allocation granularity");
    owned.bytes = ((std::max<size_t>(1, bytes) - 1) / granularity + 1) * granularity;
    checkDriver(cuMemCreate(&owned.allocation, owned.bytes, &prop, 0), "allocate shareable GPU mailbox");
    owned.map(device);
    int fd;
    checkDriver(cuMemExportToShareableHandle(&fd, owned.allocation, prop.requestedHandleTypes, 0),
                "export CUDA allocation descriptor");
    try {
      sendAllocation(socket, fd, owned.bytes);
    } catch (...) {
      close(fd);
      throw;
    }
    close(fd);
    fd = receiveAllocation(socket, imported.bytes);
    auto result = cuMemImportFromShareableHandle(&imported.allocation,
        reinterpret_cast<void *>(static_cast<intptr_t>(fd)), prop.requestedHandleTypes);
    close(fd);
    checkDriver(result, "import CUDA allocation descriptor");
    imported.map(device);
  }
};
} // namespace gpu_mpc::aby3
