/* SPDX-License-Identifier: GPL-3.0-only
 * Copyright (C) 2026 pirelli20062
 */
// Manual stress test for DynamoRIO -rsb_returns (see README):
//   g++ -O2 -pthread tests/rsb_stress.cpp -ldl -o rsb_stress
//   drrun -rsb_returns -- ./rsb_stress 255   # bitmask of features, 255 = all
// Expected: ok=40000 co=120000 pushret=90000 js=good dl=900 sigs>0=1
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <csetjmp>
#include <csignal>
#include <stdexcept>
#include <thread>
#include <atomic>
#include <vector>
#include <ucontext.h>
#include <sys/mman.h>
#include <sys/time.h>
#include <dlfcn.h>
#include <unistd.h>

static std::atomic<long> sigs{0};
__attribute__((noinline)) long deep(int n){ return n<=0?1:deep(n-1)+1; }
static void handler(int){ sigs += deep(20) > 0; }

static jmp_buf jb;
__attribute__((noinline)) void jumper(int n){ if(n==0) longjmp(jb,1); jumper(n-1); }
__attribute__((noinline)) int thrower(int n){ if(n==0) throw std::runtime_error("x"); return thrower(n-1)+1; }

static ucontext_t uc_main, uc_co; static char costack[1<<16]; static volatile long co_cnt;
static void co_fn(){ for(;;){ co_cnt += deep(5); swapcontext(&uc_co,&uc_main);} }

// return-address games
__attribute__((noinline)) long target_a(){ return 1; }
__attribute__((noinline)) long target_b(){ return 2; }
extern "C" long retswap(void);
asm(".text\n.globl retswap\nretswap:\n  lea 1f(%rip), %rax\n  mov %rax, (%rsp)\n  mov $7, %eax\n  ret\n1:\n  mov $42, %eax\n  ret\n");
__attribute__((noinline)) long call_retswap(){ return retswap(); }  // retswap returns to label 1 -> returns 42 to our caller? no: label1's ret pops our frame
extern "C" long pushret(void);
asm(".globl pushret\npushret:\n  lea 2f(%rip), %rax\n  push %rax\n  ret\n2:\n  mov $9, %eax\n  ret\n");

typedef long (*jf)(long);
int main(int argc,char**argv){ int m=argc>1?atoi(argv[1]):255;
  if(m&1){ struct sigaction sa; memset(&sa,0,sizeof sa); sa.sa_handler=handler; sigaction(SIGALRM,&sa,0);
  struct itimerval it={{0,200},{0,200}}; setitimer(ITIMER_REAL,&it,0);}
  long ok=0;
  // threads doing recursion while main flushes code
  std::atomic<bool> stop{false}; std::vector<std::thread> th;
  if(m&2) for(int t=0;t<3;t++) th.emplace_back([&]{ long s=0; while(!stop) s+=deep(200); if(s==7) puts(""); });
  if(m&4) for(int r=0;r<20000;r++){ if(!setjmp(jb)) jumper(r%50); else ok++; }
  if(m&8) for(int r=0;r<20000;r++){ try{ thrower(r%30); }catch(std::exception&){ ok++; } }
  getcontext(&uc_co); uc_co.uc_stack.ss_sp=costack; uc_co.uc_stack.ss_size=sizeof costack; uc_co.uc_link=0; makecontext(&uc_co,co_fn,0);
  if(m&16) for(int r=0;r<20000;r++) swapcontext(&uc_main,&uc_co);
  long rs=0; if(m&32) for(int r=0;r<10000;r++) rs+=pushret();
  // JIT: write function returning i, execute, rewrite
  unsigned char *code=(unsigned char*)mmap(0,4096,PROT_READ|PROT_WRITE|PROT_EXEC,MAP_PRIVATE|MAP_ANONYMOUS,-1,0);
  long js=0;
  if(m&64) for(int i=0;i<3000;i++){ unsigned char c[]={0x48,0x8d,0x87,0,0,0,0,0xc3}; int v=i; memcpy(c+3,&v,4); memcpy(code,c,sizeof c);
    for(int k=0;k<5;k++) js+=((jf)code)(k); }
  // dlopen/dlclose
  long dl=0; if(m&128) for(int i=0;i<300;i++){ void*h=dlopen("libm.so.6",RTLD_NOW|RTLD_LOCAL); if(h){ double(*f)(double)=(double(*)(double))dlsym(h,"cbrt"); dl+=(long)f(27.0); dlclose(h);} }
  stop=true; for(auto&t:th) t.join();
  {struct itimerval z={{0,0},{0,0}}; setitimer(ITIMER_REAL,&z,0);}
  long exp_js=0; for(int i=0;i<3000;i++) for(int k=0;k<5;k++) exp_js+=k+i;
  printf("ok=%ld co=%ld pushret=%ld js=%s dl=%ld sigs>0=%d\n", ok, co_cnt, rs, (js==exp_js||!(m&64))?"good":"BAD", dl, sigs.load()>0);
  return 0;
}
