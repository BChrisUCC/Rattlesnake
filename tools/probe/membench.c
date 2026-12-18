// Streaming AVX2 read bandwidth. Usage: membench THREADS CPUSTRIDE GIB  (pins thread i to cpu i*stride)
#define _GNU_SOURCE
#include <immintrin.h>
#include <pthread.h>
#include <sched.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/mman.h>
#include <time.h>
static char*buf;static size_t per;static int stride;static pthread_barrier_t bar;static uint64_t sink;
static double now(void){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return t.tv_sec+t.tv_nsec*1e-9;}
#define PASSES 6
static void*run(void*p){long i=(long)p;cpu_set_t s;CPU_ZERO(&s);CPU_SET(i*stride,&s);sched_setaffinity(0,sizeof s,&s);
 char*b=buf+i*per;for(size_t k=0;k<per;k+=4096)b[k]=k>>12;
 pthread_barrier_wait(&bar);pthread_barrier_wait(&bar);__m256i a=_mm256_setzero_si256();
 for(int r=0;r<PASSES;r++)for(size_t k=0;k<per;k+=128){__m256i x=_mm256_xor_si256(_mm256_load_si256((void*)(b+k)),_mm256_load_si256((void*)(b+k+32)));
  __m256i y=_mm256_xor_si256(_mm256_load_si256((void*)(b+k+64)),_mm256_load_si256((void*)(b+k+96)));a=_mm256_add_epi64(a,_mm256_xor_si256(x,y));}
 uint64_t o[4];_mm256_storeu_si256((void*)o,a);__atomic_fetch_add(&sink,o[0]^o[1]^o[2]^o[3],__ATOMIC_RELAXED);
 pthread_barrier_wait(&bar);return 0;}
int main(int c,char**v){if(c!=4)return 1;int t=atoi(v[1]);stride=atoi(v[2]);size_t total=atol(v[3])<<30;per=total/t/4096*4096;
 buf=mmap(0,total,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0);if(buf==MAP_FAILED)return 1;madvise(buf,total,MADV_HUGEPAGE);
 pthread_barrier_init(&bar,0,t+1);pthread_t h[64];for(long i=0;i<t;i++)pthread_create(h+i,0,run,(void*)i);
 pthread_barrier_wait(&bar);double s=now();pthread_barrier_wait(&bar);pthread_barrier_wait(&bar);double e=now()-s;
 for(int i=0;i<t;i++)pthread_join(h[i],0);printf("read threads=%d stride=%d %.1f GB/s (sink %lu)\n",t,stride,(double)per*t*PASSES/e/1e9,sink&1);}
