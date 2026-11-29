// Launch exactly N empty kernels (in bursts) so gcgroup.stat counters can be
// checked against a known count.
//
// The GVM shim reports submitted kernels to the driver only at "event points"
// (at most every CUDA_EVENT_INTERVAL_MS = 8 ms, piggy-backed on a launch), so
// launches after the last event point are not yet visible. We therefore sleep
// > 8 ms between bursts and finish with one sentinel launch after a pause,
// which flushes the count of the final burst.
//
// Usage: launch_count <total_launches> <burst_size>
//   prints: READY pid=<pid>   then   DONE launched=<N+1> (includes sentinel)
#include <cstdio>
#include <cstdlib>
#include <unistd.h>
#include <cuda_runtime.h>

__global__ void empty_kernel() {}

static void check(cudaError_t e, const char *what) {
    if (e != cudaSuccess) {
        fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(e));
        exit(1);
    }
}

int main(int argc, char **argv) {
    long total = argc > 1 ? atol(argv[1]) : 100000;
    long burst = argc > 2 ? atol(argv[2]) : 1000;
    void *p;
    check(cudaMalloc(&p, 1 << 20), "cudaMalloc");  // initializes the shim's UVM fd
    check(cudaDeviceSynchronize(), "sync");
    printf("READY pid=%d\n", getpid());
    fflush(stdout);
    sleep(2);  // let the controller find the debugfs dir

    long launched = 0;
    while (launched < total) {
        long n = (total - launched) < burst ? (total - launched) : burst;
        for (long i = 0; i < n; i++)
            empty_kernel<<<1, 1>>>();
        launched += n;
        check(cudaDeviceSynchronize(), "sync");
        usleep(20 * 1000);
    }
    usleep(50 * 1000);
    empty_kernel<<<1, 1>>>();  // sentinel: flushes the count of the last burst
    launched += 1;
    check(cudaDeviceSynchronize(), "sync");
    printf("DONE launched=%ld\n", launched);
    fflush(stdout);
    sleep(3);  // stay alive so the controller can read gcgroup.stat
    return 0;
}
