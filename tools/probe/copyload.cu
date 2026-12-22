// copyload SECONDS [PAUSE_US]: copies 3.3 MB pieces of 1 GB of pinned memory to card 0 again and again, to see what else the RAM can do meanwhile.
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <unistd.h>
int main(int c, char **v) {
    double seconds = atof(v[1]); int pause = c > 2 ? atoi(v[2]) : 0;
    const size_t piece = 3342336, all = piece * 320;
    char *from; void *to; cudaMallocHost((void **)&from, all); memset(from, 1, all); cudaMalloc(&to, piece);
    printf("copying\n"); fflush(stdout);
    auto now = [] { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); };
    double start = now(), busy = 0; size_t done = 0;
    while (now() - start < seconds) { double t = now(); cudaMemcpy(to, from + done % 320 * piece, piece, cudaMemcpyHostToDevice); busy += now() - t; done++; if (pause) usleep(pause); }
    printf("%.1f GB/s while copying, %.1f GB/s over all\n", done * piece / busy / 1e9, done * piece / (now() - start) / 1e9);
}
