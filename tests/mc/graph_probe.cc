// Test-only preload library. CUPTI observes runtime calls independently of the
// executor. Interpose the two socket entry points used by Party on these workers.
#include <cupti.h>
#include <dlfcn.h>
#include <fcntl.h>
#include <sys/socket.h>
#include <time.h>
#include <unistd.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace {
int output = -1;
int launches = 0;
bool delayed = false, fail = false;
CUpti_SubscriberHandle subscriber;

void record(const char *name) {
  if (output < 0) return;
  timespec now;
  clock_gettime(CLOCK_MONOTONIC, &now);
  char line[256];
  auto n = snprintf(line, sizeof(line), "%lld %s\n",
                    1000000000LL * now.tv_sec + now.tv_nsec, name);
  if (n < 0 || size_t(n) >= sizeof(line) || write(output, line, n) != n) _exit(120);
}
void CUPTIAPI observe(void *, CUpti_CallbackDomain, CUpti_CallbackId, const void *event) {
  const auto *call = static_cast<const CUpti_CallbackData *>(event);
  if (call->callbackSite != CUPTI_API_ENTER) return;
  record(call->functionName);
  if (!strncmp(call->functionName, "cudaGraphLaunch", 15)) {
    ++launches;
    if (delayed && launches == 2) usleep(50000);
    if (fail && launches == 3) _exit(42);
  }
}
__attribute__((constructor)) void start() {
  const char *dir = getenv("ABY3_TEST_TRACE");
  if (!dir) return;
  char exe[4096]{}, path[4096];
  if (readlink("/proc/self/exe", exe, sizeof(exe)-1) < 0) return;
  const auto *base = strrchr(exe, '/');
  if (!base || strcmp(base+1, "plan-worker")) return;
  snprintf(path, sizeof(path), "%s/%d.trace", dir, getpid());
  output = open(path, O_WRONLY | O_CREAT | O_EXCL, 0600);
  if (output < 0) _exit(121);
  // argv[1] is the zero-based rank.
  FILE *args = fopen("/proc/self/cmdline", "rb");
  if (!args) _exit(122);
  int c;
  while ((c = fgetc(args)) != 0 && c != EOF) {}
  bool p2 = fgetc(args) == '1';
  fclose(args);
  delayed = p2 && getenv("ABY3_TEST_DELAY");
  fail = p2 && getenv("ABY3_TEST_EXIT");
  if (cuptiSubscribe(&subscriber, observe, nullptr) != CUPTI_SUCCESS ||
      cuptiEnableDomain(1, subscriber, CUPTI_CB_DOMAIN_RUNTIME_API) != CUPTI_SUCCESS) _exit(123);
}
}
extern "C" ssize_t send(int fd, const void *buf, size_t n, int flags) {
  using Fn = ssize_t (*)(int, const void *, size_t, int);
  static auto real = reinterpret_cast<Fn>(dlsym(RTLD_NEXT, "send"));
  record("socket.send");
  return real(fd, buf, n, flags);
}
extern "C" ssize_t recv(int fd, void *buf, size_t n, int flags) {
  using Fn = ssize_t (*)(int, void *, size_t, int);
  static auto real = reinterpret_cast<Fn>(dlsym(RTLD_NEXT, "recv"));
  record("socket.recv");
  return real(fd, buf, n, flags);
}
