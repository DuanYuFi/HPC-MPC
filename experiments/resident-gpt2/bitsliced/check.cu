#include "MaskExchange.cuh"
#include <array>
#include <cstdio>
#include <vector>
using namespace gpu_mpc::aby3;

template<class T> T *managed(size_t count) {
  T *p;
  checkCuda(cudaMallocManaged(&p, sizeof(T) * count), "allocate test buffer");
  return p;
}

int main() {
  constexpr size_t size = 33001;
  auto *tiles = managed<MaskTile>(3);
  auto *key = managed<aes::RoundKeys>(1);
  auto *base = managed<uint64_t>(1);
  auto *local = managed<ulonglong2>(size + 1);
  auto *remote = managed<ulonglong2>(size + 1);
  // Use non-contiguous draws and cross a 32-bit counter carry.
  size_t offsets[] = {0, 37, 1001, size};
  for (size_t j=0; j<3; ++j) {
    tiles[j].wordOffset = 2 * offsets[j];
    tiles[j].firstBlock = offsets[j] + 1000 * j;
    tiles[j].blocks = offsets[j+1] - offsets[j];
  }
  for (unsigned seed : {0u, 71u}) {
    uint8_t raw[16]{};
    if(seed) for(unsigned j=0;j<16;++j) raw[j]=seed+j*13;
    *key=aes::expandKey(raw);
    *base=seed ? (uint64_t(1)<<32)-71 : 0;
    for(size_t first : {size_t(0),size_t(13)}) {
      size_t n=size-first;
      const auto guard=make_ulonglong2(123,456);
      std::fill(local,local+size+1,guard);
      std::fill(remote,remote+size+1,guard);
      generateAndSendMasks<<<3,128>>>(local,remote,tiles,3,first,n,base,key);
      checkCuda(cudaDeviceSynchronize(),"bitsliced kernel");
      for(size_t i=0;i<n;++i) {
        size_t pos=first+i, region=pos<37 ? 0 : pos<1001 ? 1 : 2;
        uint64_t ctr=*base+pos+1000*region;
        uint8_t ref[16]{};
        for(int j=0;j<8;++j) ref[j]=uint8_t(ctr>>(8*j));
        for(int j=0;j<16;++j) ref[j]^=raw[j];
        for(int r=1;r<=10;++r) aes::encryptRound(ref,key->bytes[r],r==10);
        if(memcmp(local+pos,ref,16) || memcmp(remote+i,ref,16)) return 1;
      }
      if(memcmp(local+size,&guard,16) || memcmp(remote+n,&guard,16) ||
         (first && memcmp(local+first-1,&guard,16))) return 2;
    }
  }
  puts("131,978 counter blocks checked; both stores match");
}
