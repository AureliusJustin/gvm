// Trigger a GPU illegal-address fault in this process only (fault-containment
// probe). A co-running process must keep making progress.
// Usage: fault [delay_seconds]
#include <cstdio>
#include <cstdlib>
#include <unistd.h>
#include <cuda_runtime.h>

__global__ void bad_write(int *p) { p[threadIdx.x] = 42; }

int main(int argc, char **argv) {
    int delay = argc > 1 ? atoi(argv[1]) : 2;
    void *ok;
    cudaMalloc(&ok, 1 << 20);
    cudaDeviceSynchronize();
    printf("READY pid=%d\n", getpid());
    fflush(stdout);
    sleep(delay);
    bad_write<<<1, 32>>>((int *)0xdeadbeef000ULL);  // unmapped GPU VA
    cudaError_t e = cudaDeviceSynchronize();
    printf("FAULTED err=%s\n", cudaGetErrorString(e));
    fflush(stdout);
    return e == cudaSuccess ? 1 : 0;  // exit 0 when the fault was observed
}
