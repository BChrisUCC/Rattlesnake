// Read-only O_DIRECT benchmark (fio is not installed). Usage: diskbench FILE BLOCK THREADS SECONDS seq|rand
#define _GNU_SOURCE
#include <fcntl.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
static int fd, seq; static size_t bs; static double secs; static int64_t blocks; static int64_t cursor;
static double now(void){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return t.tv_sec+t.tv_nsec*1e-9;}
typedef struct{uint64_t seed,n;float*lat;size_t cap;int err;}W;
static double start;
static void*run(void*p){W*w=p;void*b;if(posix_memalign(&b,4096,bs))exit(2);uint64_t x=w->seed;
 while(now()-start<secs){int64_t k;if(seq)k=__atomic_fetch_add(&cursor,1,__ATOMIC_RELAXED)%blocks;
  else{x^=x<<13;x^=x>>7;x^=x<<17;k=x%blocks;}
  double a=now();ssize_t r=pread(fd,b,bs,k*(int64_t)bs);double d=now()-a;
  if(r!=(ssize_t)bs){w->err=1;break;}
  if(w->n<w->cap)w->lat[w->n]=d*1e6;w->n++;}
 return 0;}
static int cmp(const void*a,const void*b){float x=*(float*)a,y=*(float*)b;return(x>y)-(x<y);}
int main(int c,char**v){if(c!=6)return 1;fd=open(v[1],O_RDONLY|O_DIRECT);if(fd<0){perror("open");return 1;}
 bs=atol(v[2]);int t=atoi(v[3]);secs=atof(v[4]);seq=!strcmp(v[5],"seq");blocks=lseek(fd,0,SEEK_END)/bs;
 pthread_t h[256];W w[256];for(int i=0;i<t;i++){w[i]=(W){0x9E3779B97F4A7C15ull*(i+1),0,malloc(4000000),1000000,0};}
 start=now();for(int i=0;i<t;i++)pthread_create(h+i,0,run,w+i);
 uint64_t n=0;size_t m=0;for(int i=0;i<t;i++){pthread_join(h[i],0);if(w[i].err){fprintf(stderr,"read error\n");return 1;}n+=w[i].n;m+=w[i].n<w[i].cap?w[i].n:w[i].cap;}
 double e=now()-start;float*l=malloc(m*4);size_t o=0;for(int i=0;i<t;i++){size_t q=w[i].n<w[i].cap?w[i].n:w[i].cap;memcpy(l+o,w[i].lat,q*4);o+=q;}
 qsort(l,m,4,cmp);printf("%-4s bs=%-8zu threads=%-3d %8.1f MB/s %9.0f IOPS  lat p50=%.0fus p99=%.0fus\n",v[5],bs,t,n*(double)bs/e/1e6,n/e,l[m/2],l[m*99/100]);}
