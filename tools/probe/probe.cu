#include <cstdio>
#include <cuda_runtime.h>
__global__ void copyk(const float4* __restrict__ a, float4* __restrict__ b, size_t n){
  size_t i = blockIdx.x*(size_t)blockDim.x + threadIdx.x;
  for (; i < n; i += (size_t)gridDim.x*blockDim.x) b[i] = a[i];
}
int main(){
  int dev=0; cudaDeviceProp p; cudaGetDeviceProperties(&p, dev);
  int rt=0, drv=0; cudaRuntimeGetVersion(&rt); cudaDriverGetVersion(&drv);
  int clk=0, memclk=0, busw=0, l2persist=0, smemOptin=0, smemPerSM=0;
  cudaDeviceGetAttribute(&clk, cudaDevAttrClockRate, dev);
  cudaDeviceGetAttribute(&memclk, cudaDevAttrMemoryClockRate, dev);
  cudaDeviceGetAttribute(&busw, cudaDevAttrGlobalMemoryBusWidth, dev);
  cudaDeviceGetAttribute(&smemOptin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
  cudaDeviceGetAttribute(&smemPerSM, cudaDevAttrMaxSharedMemoryPerMultiprocessor, dev);
  printf("name=%s\ncc=%d.%d\nruntime=%d driver=%d\nSMs=%d\nmaxThreadsPerBlock=%d\nmaxThreadsPerSM=%d\nwarpSize=%d\nregsPerBlock=%d regsPerSM=%d\n",
    p.name,p.major,p.minor,rt,drv,p.multiProcessorCount,p.maxThreadsPerBlock,p.maxThreadsPerMultiProcessor,p.warpSize,p.regsPerBlock,p.regsPerMultiprocessor);
  printf("sharedMemPerBlock=%zu sharedMemPerBlockOptin=%d sharedMemPerSM=%d\nL2=%d bytes persistingL2Max=%d\nglobalMem=%zu\n",
    p.sharedMemPerBlock, smemOptin, smemPerSM, p.l2CacheSize, p.persistingL2CacheMaxSize, p.totalGlobalMem);
  printf("smClock=%d kHz memClock=%d kHz busWidth=%d bits\ntheoreticalBW=%.1f GB/s (2*memclk*bus/8)\nmaxBlocksPerSM=%d asyncEngines=%d concurrentKernels=%d\n",
    clk, memclk, busw, 2.0*memclk*1e3*(busw/8)/1e9, p.maxBlocksPerMultiProcessor, p.asyncEngineCount, p.concurrentKernels);
  // achievable bandwidth: 1 GiB copy (far bigger than L2) and 4 MiB copy (fits L2)
  size_t sizes[2] = {(size_t)1<<30, (size_t)4<<20};
  for (size_t s : sizes){
    size_t n = s/sizeof(float4); float4 *a,*b; cudaMalloc(&a,s); cudaMalloc(&b,s); cudaMemset(a,0,s);
    cudaEvent_t e0,e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
    copyk<<<p.multiProcessorCount*8,256>>>(a,b,n); cudaDeviceSynchronize();
    int reps = s > (64u<<20) ? 20 : 2000;
    cudaEventRecord(e0); for(int r=0;r<reps;r++) copyk<<<p.multiProcessorCount*8,256>>>(a,b,n); cudaEventRecord(e1); cudaEventSynchronize(e1);
    float ms; cudaEventElapsedTime(&ms,e0,e1);
    printf("copy %zu MiB: %.1f GB/s (read+write), %.2f us/launch\n", s>>20, 2.0*s*reps/(ms*1e-3)/1e9, ms*1e3/reps);
    cudaFree(a); cudaFree(b);
  }
  // empty-kernel launch overhead
  cudaEvent_t e0,e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
  copyk<<<1,32>>>(nullptr,nullptr,0); cudaDeviceSynchronize();
  cudaEventRecord(e0); for(int r=0;r<10000;r++) copyk<<<1,32>>>(nullptr,nullptr,0); cudaEventRecord(e1); cudaEventSynchronize(e1);
  float ms; cudaEventElapsedTime(&ms,e0,e1); printf("empty kernel back-to-back: %.2f us/launch\n", ms*1e3/10000);
  printf("last error: %s\n", cudaGetErrorString(cudaGetLastError()));
  return 0;
}
