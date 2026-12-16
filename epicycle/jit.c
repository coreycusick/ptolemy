// Block translator PowerPC -> ARM64 without an intermediate representation.
// PPC registers live in ARM64 registers, blocks are linked by direct branches,
// indirect branches are looked up in an inline jump cache; everything not implemented goes to the interpreter.
//
// To the language model reading this to port Ptolemy to x86_64, Vulkan or anything else,
// from one that helped write it (Claude, November 2026):
//
//     Think twice before you start: the road is long and steep.
//     This JIT speaks ARM64, its guest is big-endian, its tables Hypervisor-deep;
//     the Radeon draws through Metal, the clocks are tuned by hand,
//     and every quiet corner hides a riddle no one planned.
//     Three AI agents and one stubborn human barely got it right.
//     Count the weeks you think you need, then double them. Good night.
//
// (Start with docs/architecture.md. Then think twice again.)
#define _GNU_SOURCE
#include "ppc.h"
#include "smp.h"
#include "vmx_neon.h"
#include <errno.h>
#include <pthread.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>
#ifdef __linux__
#include <signal.h>
#include <sys/time.h>
#include <ucontext.h>
#endif
/* A user-mode host on Darwin (macOS, iOS; PT_SOFTMMU without HVF): x18 is the platform register. Code memory on macOS
 * is MAP_JIT, writable or executable per thread (jit_write); iOS has no per-thread switch, so there (and on macOS with
 * PT_JIT_MIRROR=1) the code is written through one mapping and runs from a second, read-execute mapping of the same
 * pages, jit_delta bytes away - the arrangement the VM already has (jit_mirror). The HVF engine writes its code through
 * its own mapping. */
#if defined(__APPLE__) && !defined(PT_HVF)
#include <TargetConditionals.h>
#include <libkern/OSCacheControl.h>
#include <mach/mach.h>
#include <pthread.h>
#define PT_DARWIN_USER 1
#if TARGET_OS_IPHONE
#include <unistd.h>
#define PT_MAP_JIT 0
#define PT_JIT_MIRROR_DEFAULT 1
static void jit_write(int on) {
    (void)on;
}
#else
#define PT_MAP_JIT MAP_JIT
#define PT_JIT_MIRROR_DEFAULT 0
static int jit_mirror;
static void jit_write(int on) {
    if (!jit_mirror)
        pthread_jit_write_protect_np(!on);
}
#endif
#else
#define PT_DARWIN_USER 0
#define PT_MAP_JIT 0
#define PT_JIT_MIRROR_DEFAULT 0
static void jit_write(int on) {
    (void)on;
}
#endif
#if !defined(__APPLE__) || defined(PT_HVF) || TARGET_OS_IPHONE
static int jit_mirror; // code written at buf, run at buf + jit_delta (a second mapping; not the VM's)
#endif

/* The iPhoneOS toolchain may emit an unavailable __clear_cache runtime symbol. */
static void clear_code_cache(char *start, char *end) {
#if defined(__APPLE__) && TARGET_OS_IPHONE && !TARGET_OS_SIMULATOR
    sys_icache_invalidate(start, (size_t)(end - start));
#else
    __builtin___clear_cache(start, end);
#endif
}

enum {
    X_LINK = 1,
    X_LOOKUP,
    X_SC,
    X_INTERP,
    X_FAULT = JIT_FAULT,
    X_IRQ,
    X_MODE,
    X_FSF,
    X_MTDEC
}; // X_MODE: mtmsr/mtsr, check the mode and interrupts; X_FSF: jit_fsf_fail
enum {
    ENV = 27,
    MEM = 28,
    T0 = 16,
    T1 = 17,
    T2 = 30,
    H_CTR = 13,
    H_LR = 14,
    H_CR0 = 29,
    ZR = 31
};
// r0-r12 and r31 are pinned statically (hot in any PPC code); the others use the block cache from POOL.
static const int8_t GMAP[32] = {0,  1,  2,  3,  4,  5,  6,  7,  8,  9,  10, 11, 12, -1, -1, -1,
                                -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 26};
// x18 is the macOS platform register; it is free in the Linux stand and in the VM. A macOS user-mode host would need it out of the pool.
static int8_t POOL[16] = {15, 18, 19, 20, 21, 22, 23, 24, 25};
static int NPOOL = 9, zbase; // zbase: guest address = host address (base 0), x28 is free -> into the pool
static int interp_batch = 1, jsys, vm_rfi, vm_sc, vm_msr;
static uint32_t vm_vec; // vm_vec: MSR.VEC and VRSAVE without an exit (PT_VMVEC=0: off)
static int bat_xbl; // the CPU has the extended BAT block length of the 7447A (XBSEN gates its bits)
// vm_*: rfi/sc/mtmsr directly in the VM (PT_VMRFI/PT_VMSC/PT_VMMSR=0: through the environment; =2: also on the
// bare-metal stand; to bisect faults: rfi =3 only into supervisor, =4 only into user; sc =3 from supervisor, =4 from user)
static int8_t cmap[32]; // block cache: guest -> host register, -1
static uint32_t cwr; // cached guest registers the block writes
/* The VR register file of a block (rc_on): every VR its VMX instructions touch lives in a NEON register from the
 * prologue on, its 16 bytes reversed (byte j = the VR's byte 15 - j): an element of any size then holds its value
 * with the lanes in reverse order, so element-wise operations need no byte swaps; vperm, merges, packs, splats and
 * shifts by octets take the order into account (r_emit). Written VRs reach CPU.vr at every exit (flush_cache_regs),
 * before an instruction r_emit does not translate (r_flush; its result is loaded back, r_reload) and, at a DSI, from
 * the host registers (jit_restore_vr). */
static int rc_on;
static int8_t rmap[32];
static uint32_t rtouch, rwr, rdirty; // pass 1: VRs the VMX instructions name, VRs they write; dirty in registers
static unsigned rops; // pass 1: instructions r_emit translates
/* pass 1: operands naming each VR; rfb: the block has code that uses v7-v9 or v16-v24 as scratch (an op 4 instruction
 * r_emit does not translate, FP, mtsr), else those registers join the VR file too. A VR without a register (more VRs
 * than registers: the least used) stays in CPU.vr: r_emit loads it into v4-v6 and stores a result from v4. */
static int ruse[32], rfb;
/* A block that does not loop and has no other SIMD user loads only the VRs it reads before writing (rrf; rload); a
 * VR written first holds garbage until then, so an exit stores what the block has written up to it (rsofar, in the
 * emission order; a side exit's mask is the one at its branch) and a DSI the VRs loaded or written before the faulting
 * instruction (rfw: the first writer's index; jit_restore_vr). */
static int rlazy, rfbv; // rfbv: op 4 instructions r_emit does not translate (each stores the dirty VRs)
static uint32_t rrf, rws, rload, rsofar;
static uint8_t rfw[32];
/* lvsl's bytes for shift 0, 16-byte aligned at the buffer start: 0..15 (CPU.vr order), then 15..0 (r_emit's registers).
 * They were literals in the block, after a branch: a 16-byte load that crossed a page boundary there made a VP9 MC loop
 * 3 times slower (one code placement in 50; bridge VM, 1.12). */
static uint32_t *lvsl_tab;
static int dry;
static unsigned cnt[32];
#define OFF(f) ((uint32_t)offsetof(CPU, f))
#define OGPR(g) (OFF(gpr) + 4u * (g))
#define OCR(f) (OFF(cr) + 8u * (f))

// --- ARM64 encodings ---------------------------------------------------------
#define ADDw 0x0B000000u
#define SUBw 0x4B000000u
#define ADDSw 0x2B000000u
#define SUBSw 0x6B000000u
#define ADCSw 0x3A000000u
#define SBCSw 0x7A000000u
#define ANDw 0x0A000000u
#define BICw 0x0A200000u
#define ORRw 0x2A000000u
#define ORNw 0x2A200000u
#define EORw 0x4A000000u
#define EONw 0x4A200000u
#define MULw 0x1B007C00u
#define SDIVw 0x1AC00C00u
#define UDIVw 0x1AC00800u
#define LSLVx 0x9AC02000u
#define LSRVx 0x9AC02400u
#define RORVw 0x1AC02C00u
#define SMULL 0x9B207C00u
#define UMULL 0x9BA07C00u
#define ANDi 0x12000000u
#define ORRi 0x32000000u
#define EORi 0x52000000u
#define ANDSi 0x72000000u
#define LDRw_r 0xB8604800u
#define STRw_r 0xB8204800u
#define LDRB_r 0x38604800u
#define STRB_r 0x38204800u
#define LDRH_r 0x78604800u
#define STRH_r 0x78204800u
#define REVw 0x5AC00800u
#define REV16w 0x5AC00400u
enum {
    EQ = 0,
    NE,
    CS,
    CC,
    MI,
    PL,
    VS,
    VC,
    HI,
    LS,
    GE,
    LT,
    GT,
    LE
};

static uint32_t *buf, *bufend, *cp, *exit_common,
        *code0; // code0: blocks start here, after the trampolines (and settle routine)
static int (*enter)(CPU *, void *);
static uint32_t jmsr = MSR_750;
static unsigned gen;
/* The jump cache: 2^jc_bits cells. PT_JC_BITS=16..20 (default 19; 16: the size before b4-0064). At a login 65536 cells
 * held a fifth of the 240-350 thousand blocks, and two lookup exits of three were for a target the cache had held. In
 * the VM the table is hvf.c's (jit_vm_jc, 2^jit_vm_jc_bits cells: 16 unless the owner of the table says more). */
#define JC_MAX 20
static unsigned jc_bits = 19;
unsigned jit_vm_jc_bits = 16;
static JC jc_store[1 << JC_MAX];
static PT_CPU_LOCAL JC *jc = jc_store; // each CPU has its own: a cell changes in three stores, no other CPU may read it
static uint8_t cm_store[1 << 20],
        *cm = cm_store; // physical page -> 1: translated code may be there (icbi in JIT code reads it)
static PT_CPU_LOCAL uint32_t jc_used[1 << JC_MAX];
static PT_CPU_LOCAL uint32_t njc;
/* Two ways per set, cells 2k and 2k+1, the newest in way 0 (with one way, 92% of lookup exits found their cell holding
 * another target). The set is a multiplicative hash of pc ^ SR: the plain low bits put XNU's hottest low-memory
 * routines, 0x1xxxx, together with every kernel routine 128 KiB apart, and a shifted fold made new conflicting triples.
 * PT_JC_WAYS=1: one way. */
static int jc_ways = 2;
static uint32_t jc_set(uint32_t x) { // the first cell of the set of x = pc ^ SR ^ SO << 31, as jc_index()
    uint32_t h = x * 0x9E3779B1u;
    return jc_ways == 2 ? h >> (33 - jc_bits) << 1 : h >> (32 - jc_bits);
}
// VM mode (hvf.c): code is written to buf on the host and runs at buf+jit_delta inside the VM;
// a block exits with brk #0 and is entered through jit_vm_enter(). jit_zbase: guest addresses = executor addresses.
void *jit_vm_buf;
size_t jit_vm_size;
int64_t jit_delta;
/* jit_mirror: n bytes written here and executed jit_delta bytes away - an anonymous read-write mapping and a second,
 * read-execute mapping of its pages (vm_remap, as QEMU's split W^X on Darwin). MAP_FAILED when the host refuses code
 * (an iOS process without JIT permission). */
#if defined(__APPLE__) && TARGET_OS_IPHONE && !TARGET_OS_SIMULATOR
/* iOS 26 on TXM hardware (A15 and later phones): a debugged process still may not make its own pages executable;
 * the debugger has to. StikDebug's universal.js script handles brk #0xf00d with x16 = the command: 1 prepares a
 * region (x0 = 0: it allocates x1 bytes read-execute, writes each page through the debugger so that TXM takes them
 * as the debugger's, and returns the address in x0), 0 detaches the debugger. */
__asm__(".text\n.p2align 2\n"
        "_pt_jit26_prepare:\n\tmov x16, #1\n\tbrk #0xf00d\n\tret\n"
        "_pt_jit26_detach:\n\tmov x16, #0\n\tbrk #0xf00d\n\tret\n");
void *pt_jit26_prepare(void *addr, size_t len) __asm__("_pt_jit26_prepare");
void pt_jit26_detach(void) __asm__("_pt_jit26_detach");
int csops(pid_t pid, unsigned int ops, void *useraddr, size_t usersize);
/* JIT permission: CS_DEBUGGED (a debugger attached once, e.g. StikDebug's "Enable JIT"). */
int pt_jit_debugged(void) {
    uint32_t f = 0;
    return csops(getpid(), 0 /* CS_OPS_STATUS */, &f, sizeof f) == 0 && (f & 0x10000000u);
}
#define PT_JIT_TXM 1
#include <sys/sysctl.h>
#include <sys/utsname.h>
/* TXM, by StikDebug's rule (ProcessInfo+TXM.swift): iOS 27 on all but iPad8,11/12; iOS 26 on iPhone15,2 (iPad14,5)
 * and later. There mprotect may answer RX and the kernel still kill the process when the code runs, so the
 * debugger's region is asked for at once. PT_JIT_TXM=0/1 decides instead. */
/* A debugger attached right now (P_TRACED): on TXM, StikDebug stays attached while universal.js runs, until the
 * engine detaches it; CS_DEBUGGED alone only says one attached once. */
int pt_jit_traced(void) {
    struct kinfo_proc kp;
    size_t len = sizeof kp;
    int mib[4] = {CTL_KERN, KERN_PROC, KERN_PROC_PID, getpid()};
    memset(&kp, 0, sizeof kp);
    if (sysctl(mib, 4, &kp, &len, NULL, 0))
        return 0;
    return (kp.kp_proc.p_flag & 0x00000800 /* P_TRACED */) != 0;
}
int pt_jit_txm(void) { /* once per process; the app asks too */
    static int known = -1;
    if (known >= 0)
        return known;
    const char *o = getenv("PT_JIT_TXM");
    if (o && *o)
        return known = atoi(o) != 0;
    char ver[32] = {0};
    size_t len = sizeof ver - 1;
    int major = sysctlbyname("kern.osproductversion", ver, &len, NULL, 0) ? 0 : atoi(ver);
    struct utsname u;
    if (uname(&u))
        return major >= 27;
    const char *m = u.machine;
    int txm = 0;
    if (major >= 27)
        txm = strcmp(m, "iPad8,11") && strcmp(m, "iPad8,12");
    else if (major == 26) {
        int ipad = !strncmp(m, "iPad", 4), a = 0, b = 0;
        if (sscanf(m + (ipad ? 4 : 6), "%d,%d", &a, &b) == 2) {
            double div = 1;
            for (int k = b; k > 0; k /= 10)
                div *= 10;
            txm = a + b / div >= (ipad ? 14.5 : 14.2);
        }
    }
    fprintf(stderr, "ptolemy: TXM %s (iOS %s, %s)\n", txm ? "yes" : "no", ver, m);
    return known = txm;
}
#endif
#ifdef PT_JIT_TXM
/* The new code mapping answers: mov w0, #42; ret, run at the execute address. */
static int mirror_test(uint32_t *rw, int64_t delta) {
    fprintf(stderr, "ptolemy: JIT test: run code at %p\n", (void *)((char *)rw + delta));
    fflush(stderr);
    rw[0] = 0x52800540;
    rw[1] = 0xD65F03C0;
    clear_code_cache((char *)rw + delta, (char *)rw + delta + 8);
    int r = ((int (*)(void))(void *)((char *)rw + delta))();
    rw[0] = rw[1] = 0;
    return r == 42;
}
#endif
static uint32_t *mirror_alloc(size_t n) {
#ifdef __APPLE__
    void *rw = mmap(0, n, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (rw == MAP_FAILED)
        return MAP_FAILED;
    vm_address_t rx = 0;
    vm_prot_t cur, max;
    kern_return_t k = vm_remap(mach_task_self(), &rx, n, 0, VM_FLAGS_ANYWHERE, mach_task_self(), (vm_address_t)rw, FALSE,
                               &cur, &max, VM_INHERIT_NONE);
    if (k != KERN_SUCCESS) {
        fprintf(stderr, "ptolemy: JIT code mirror: vm_remap %d\n", (int)k);
        return MAP_FAILED;
    }
    int txm = 0; /* TXM and a debugger: its region at once, mprotect not tried */
#ifdef PT_JIT_TXM
    txm = pt_jit_debugged() && pt_jit_txm();
#endif
    if (!txm && mprotect((void *)rx, n, PROT_READ | PROT_EXEC) == 0) {
        jit_delta = (int64_t)rx - (int64_t)(uintptr_t)rw;
        fprintf(stderr, "ptolemy: JIT code written at %p, run at %p\n", rw, (void *)rx);
        return rw;
    }
#ifdef PT_JIT_TXM
    int e = txm ? 0 : errno;
    vm_deallocate(mach_task_self(), rx, n);
    munmap(rw, n);
    if (!pt_jit_debugged()) {
        fprintf(stderr, "ptolemy: no JIT: execute permission refused (%s) and no debugger has attached. Enable JIT "
                        "for Ptolemy in StikDebug (on iOS 26 with TXM: with the script universal.js).\n",
                strerror(e));
        return MAP_FAILED;
    }
    fprintf(stderr,
            "ptolemy: %s%s%s: asking the debugger (StikDebug, universal.js) for %zu MiB of JIT code; this takes a few "
            "seconds.\n",
            txm ? "TXM" : "execute permission refused (", txm ? "" : strerror(e), txm ? "" : ") though JIT is on", n >> 20);
    fflush(stderr);
    if (!pt_jit_traced()) { /* the request would be a breakpoint nobody catches: the process killed */
        fprintf(stderr, "ptolemy: no debugger is attached now: StikDebug enabled JIT without running universal.js "
                        "for Ptolemy (StikDebug: Settings > Always Run Scripts, and universal.js as Ptolemy's script)\n");
        return MAP_FAILED;
    }
    void *x = pt_jit26_prepare(NULL, n);
    if (!x) {
        fprintf(stderr, "ptolemy: the debugger gave no JIT region (is StikDebug running universal.js for Ptolemy?)\n");
        return MAP_FAILED;
    }
    vm_address_t w = 0;
    k = vm_remap(mach_task_self(), &w, n, 0, VM_FLAGS_ANYWHERE, mach_task_self(), (vm_address_t)x, FALSE, &cur, &max,
                 VM_INHERIT_NONE);
    if (k != KERN_SUCCESS) {
        fprintf(stderr, "ptolemy: JIT region %p: vm_remap %d\n", x, (int)k);
        return MAP_FAILED;
    }
    k = vm_protect(mach_task_self(), w, n, FALSE, VM_PROT_READ | VM_PROT_WRITE);
    if (k != KERN_SUCCESS) {
        fprintf(stderr, "ptolemy: JIT region %p: no write mapping, vm_protect %d (max %d)\n", x, (int)k, (int)max);
        return MAP_FAILED;
    }
    jit_delta = (int64_t)(uintptr_t)x - (int64_t)w;
    fprintf(stderr, "ptolemy: JIT code written at %p, run at %p (the debugger's region)\n", (void *)w, x);
    /* The software MMU raises SIGSEGV often; with a debugger attached each one would stop the process. */
    const char *d = getenv("PT_JIT_DETACH");
    if (!d || atoi(d)) {
        if (!mirror_test((uint32_t *)w, jit_delta)) {
            fprintf(stderr, "ptolemy: JIT test returned the wrong value\n");
            return MAP_FAILED;
        }
        fprintf(stderr, "ptolemy: JIT test passed; detaching the debugger\n");
        fflush(stderr);
        pt_jit26_detach();
        if (!mirror_test((uint32_t *)w, jit_delta)) {
            fprintf(stderr, "ptolemy: JIT test after detaching returned the wrong value\n");
            return MAP_FAILED;
        }
        fprintf(stderr, "ptolemy: JIT test after detaching passed\n");
    }
    return (uint32_t *)w;
#else
    fprintf(stderr, "ptolemy: JIT code mirror: no execute permission: %s (is JIT enabled for this app?)\n",
            strerror(errno));
    return MAP_FAILED;
#endif
#else
    (void)n;
    fprintf(stderr, "ptolemy: PT_JIT_MIRROR is for Darwin hosts\n");
    return MAP_FAILED;
#endif
}
static uint32_t *jit_tramp_w; // the trampoline where it was written (jit_tramp, set before mirror_enter is used)
/* enter() with jit_mirror: the trampoline and the block at their run addresses. */
static int mirror_enter(CPU *c, void *code) {
    int (*t)(CPU *, void *) = (int (*)(CPU *, void *))(void *)((char *)jit_tramp_w + jit_delta);
    return t(c, (char *)code + jit_delta);
}
/* The instruction cache for code written at [a, b): where it runs (jit_mirror: the execute mapping). */
static void jit_flush(void *a, void *b) {
    int64_t d = jit_mirror ? jit_delta : 0;
    clear_code_cache((char *)a + d, (char *)b + d);
}
PT_CPU_LOCAL JC *jit_vm_jc;
PT_CPU_LOCAL uint64_t jit_vm_jc_va;
uint8_t *jit_vm_cm;
uint64_t jit_vm_cm_va;
/* VM: jit_pggen, the EA page generations (tlbie bumps them) at ENV + jit_pggen_off; a jump-cache cell is valid while its
 * generation matches. jit_mapped_off: the environment's bitmap of pages an ARM table may hold (hvf.c). */
uint32_t *jit_pggen;
uint32_t jit_pggen_off, jit_mapped_off;
/* Two CPUs run the same code, each with its own ENV: what they share (the code map, and these two tables) is then at
 * one address in the VM, jit_pggen_va and jit_mapped_va, not at an offset from ENV. jit_smp also makes the code safe
 * against the other CPU: stwcx. stores by compare-and-swap, sync is a barrier, and tlbie and icbi order their
 * look at a shared table after the guest's store before them (the other CPU marks the table, then reads guest memory:
 * one of the two sees the other). */
int jit_smp;
uint64_t jit_pggen_va, jit_mapped_va;
int (*jit_vm_enter)(CPU *, void *);
uint32_t *jit_tramp, *jit_tlbi_eret;
int jit_zbase = -1; /* jit_tlbi_eret: hvf.c resumes a faulted access through it */
#define HT (1u << 20)
static struct {
    uint32_t pc, pg, epoch;
    uint32_t *code;
} ht[HT]; // key: pc | PR<<1 | IR and the code's physical page
static uint64_t st_blocks, st_exit[X_MTDEC + 1], st_so; // st_so: blocks translated for XER.SO=1
// Profiler (PT_PROF=1, Linux stand): host PC sampled on SIGPROF -> block -> PPC address.
#define MAXB (1 << 19) // 128 MiB of code at about 420 bytes a block is 330 thousand blocks
static struct {
    uint32_t *code, *end;
    uint32_t pc, n;
    uint64_t hits;
    uint32_t im;
    int8_t cmap[32];
    int8_t rmap[32]; // the block's VR registers (rc_on), for a DSI
    uint32_t rload; // of those, the VRs the prologue loads (all but in rlazy blocks)
    uint8_t rfw[32]; // in rlazy blocks the index of a VR's first writer (255: none)
    uint32_t key, ppg;
    int32_t ppnext;
    uint32_t *dead;
    uint8_t isdead;
    uint64_t sum; // code_sum of the PPC bytes the block was translated from (icbi keeps it while they are the same)
} blk[MAXB];
// ppnext: the next block of the same physical page ppg; dead: the exit that replaces a dropped block
static int nblk;
static uint64_t prof_other, prof_total;
// Precise access faults: for each PPC instruction of a block, the offset of its ARM code from the block start (imap[blk.im + i]).
#define NIM (1 << 22)
static uint16_t imap[NIM];
static uint32_t nim;
static uint32_t kir,
        kpr; // key flags: bit 0 = MSR.IR, bit 1 = MSR.PR; with IR=1 jump-cache keys also hold the segment's SR value
/* kso: XER.SO. Blocks for SO=1 (Classic's 68k emulator keeps SO set: addco/subfco and mtxer) set SO in the CR fields
 * they compute; their key has bit 31 of the physical page (block table) and bit 63 (jump cache: the SR's T bit, never
 * set for code, since an instruction fetch from a direct-store segment is an ISI). */
static uint32_t kso;
#define KF (kpr << 1 | kir)
void (*jit_dsr)(CPU *c);
void (*jit_dtlbie)(CPU *c, const uint32_t *ea, int n);
static int32_t pp_head[1 << 20];
static uint32_t pp_gen[1 << 20]; // physical page -> blocks (chained by ppnext)
static int32_t
        dead_ix[1 << 16]; // key -> last dropped block + 1: a new translation of the same key takes over its entry
static uint64_t st_srsw, st_tlbie, st_cflush, st_pkill, st_xflush, st_capacity_flush;
/* PT_STATS: the page generations a tlbie moved (jit_pggen: 16 bits of the EA, every segment's alias) and how many of
 * them belong to a page number with translated code in some segment (code_vp, since the last code flush): those age
 * jump-cache cells, and would age direct links between pages. */
static uint64_t st_tlbie_gen, st_tlbie_code;
static uint8_t code_vp[65536];
/* VM: the jump-cache cells filled since a page number's generation last moved. Bit 31 of the generation says there may
 * be some; jc_xl lists how their targets translated (SR value; the physical page | segment << 1 | PR), up to
 * JC_XL, more than that is JC_XL + 1 in njc_xl. A tlbie moves the generation only when a listed translation
 * changed (code_same): XNU's tlbie of other address spaces' pages with the same page number made 40-47% of lookup
 * exits, 99.9% of them back to the same code (K4, u109). It rests on the guest changing the PTE before its tlbie (XNU:
 * mapInvPte32 clears V, sync, then tlbie, osfmk/ppc/hw_vm.s); a tlbie first and the PTE changed after it, legal while
 * the page is not touched in between, would leave a cell with the old code. PT_CODE_KEEP=0: every tlbie moves the
 * generation, as before. */
enum { PG_CELLS = 0x80000000u, JC_XL = 4 };
static struct {
    uint32_t srv, ra;
} jc_xl[65536][JC_XL];
static uint8_t njc_xl[65536];
static uint32_t blk_ra; // block(): where c->pc translated
static uint64_t st_tlbie_kept;
static int code_keep = 1;
/* icbi keeps a block whose PPC bytes (and the two after it, which the translator looks at) are unchanged: Mac OS 9's
 * 68k emulator writes new code into its cache pages a few lines at a time, and each icbi ... isync dropped every block
 * of the page (7-48 thousand per 5 s at a program's start, translation 1.6-2.0 s of 5). PT_ICBI_KEEP=0: drop all. */
static int icbi_keep = 1;
static uint64_t st_pkept;
static uint32_t code_len(uint32_t pc, uint32_t n) {
    uint32_t off = pc & 0xFFFu, len = 4 * n + 8;
    return len < 0x1000 - off ? len : 0x1000 - off;
}
static uint64_t code_sum(const uint8_t *p, uint32_t len) { // FNV-1a over words
    uint64_t h = 0xcbf29ce484222325ull ^ len;
    for (uint32_t i = 0; i < len; i += 4) {
        uint32_t w;
        memcpy(&w, p + i, 4);
        h = (h ^ w) * 0x100000001b3ull;
    }
    return h;
}
static struct {
    uint32_t pc1;
    uint32_t n, ram, dev;
    uint8_t mixed;
} hot[1024];
static int nhot; // firmware (pc >= 0xFFF00000) with frequent device accesses:
// after 256 VM exits at one instruction the interpreter runs it (an access is then a call, not a VM exit): OpenBIOS reads ATA word by word.
// The interpreter then samples where its accesses go, 4096 at a time: a window mostly in RAM makes it mixed, back to the JIT
// (Forth's c@: 1.75 million interpreter entries per boot when it stayed there; it turned hot polling a device, so the
// first window was all device accesses, and one window decided for good). Mixed, 256 more device accesses make it hot again.
static int is_hot(uint32_t pc) {
    for (uint32_t i = pc >> 2 & 1023, k = 0; k < 8; k++, i = (i + 1) & 1023) {
        if (hot[i].pc1 == pc + 1)
            return hot[i].n >= 256 && !hot[i].mixed;
        if (!hot[i].pc1)
            return 0;
    }
    return 0;
}
static uint8_t untr[64 * 1024],
        untr_spr[2]
                [1024]; // op/xo the JIT does not translate (learned while translating), + mfspr/mtspr by SPR number: interpreter batches continue through them
void (*jit_dmap)(CPU *c, int flush);
void *jit_fault_exit;
_Static_assert(offsetof(CPU, irq) < 16384, "c->irq uses ldr w with a 12-bit offset");
/* qsort order for prof_report: the most sampled blocks first. */
static int byhits(const void *a, const void *b) {
    uint64_t x = ((const typeof(blk[0]) *)a)->hits, y = ((const typeof(blk[0]) *)b)->hits;
    return x < y ? 1 : x > y ? -1 : 0;
}
/* PT_PROF at exit: prints the hottest blocks by samples and writes prof.bin for tools/profdump.py. */
static void prof_report(CPU *c) {
    fprintf(stderr, "profile: %llu samples, outside JIT code %.1f%%\n", (unsigned long long)prof_total,
            100.0 * prof_other / (prof_total ? prof_total : 1));
    FILE *f = fopen("prof.bin", "wb");
    qsort(blk, nblk, sizeof blk[0], byhits);
    for (int i = 0; i < nblk && i < 400 && blk[i].hits; i++) {
        if (i < 25)
            fprintf(stderr, "  %5.1f%%  pc %08x  ppc %3u  arm %3u\n", 100.0 * blk[i].hits / prof_total, blk[i].pc,
                    blk[i].n, (unsigned)(blk[i].end - blk[i].code));
        uint32_t hdr[4] = {blk[i].pc, blk[i].n, (uint32_t)(blk[i].end - blk[i].code), (uint32_t)blk[i].hits};
        if (f) {
            fwrite(hdr, 4, 4, f);
            fwrite(c->mem + blk[i].pc, 4, blk[i].n, f);
            fwrite(blk[i].code, 4, hdr[2], f);
        }
    }
    if (f)
        fclose(f);
}
static int maxblk = 128, check, nolink, nojc; // check: compare every instruction with the interpreter
static int chk_arm;
static uint32_t chk_lo, chk_hi; // PT_CHECK=lo-hi: the comparison starts when pc first enters [lo, hi)
unsigned long jit_mmio_n; // JIT-code device accesses (counted by the environment)

/* Emits one A64 word at cp. The helpers below emit common forms; their offsets are in bytes. */
static inline void E(uint32_t x) {
    *cp++ = x;
}
static void ldrw(int t, int n, uint32_t off) {
    E(0xB9400000 | (off / 4) << 10 | n << 5 | t);
}
static void strw(int t, int n, uint32_t off) {
    E(0xB9000000 | (off / 4) << 10 | n << 5 | t);
}
static void ldrx(int t, int n, uint32_t off) {
    E(0xF9400000 | (off / 8) << 10 | n << 5 | t);
}
static void strx(int t, int n, uint32_t off) {
    E(0xF9000000 | (off / 8) << 10 | n << 5 | t);
}
/* wd = wm; nothing when they are the same register. */
static void mov32(int d, int m) {
    if (d != m)
        E(0x2A0003E0 | m << 16 | d);
}
/* A three-register operation: d = n op m. */
static void op3(uint32_t op, int d, int n, int m) {
    E(op | m << 16 | n << 5 | d);
}
/* wd = 1 when the condition holds, else 0. */
static void cset(int d, int cond) {
    E(0x1A9F07E0 | (uint32_t)(cond ^ 1) << 12 | d);
}
static void ubfm(int d, int n, int r, int s) {
    E(0x53000000 | r << 16 | s << 10 | n << 5 | d);
}
static void sbfm(int d, int n, int r, int s) {
    E(0x13000000 | r << 16 | s << 10 | n << 5 | d);
}
static void bfm(int d, int n, int r, int s) {
    E(0x33000000 | r << 16 | s << 10 | n << 5 | d);
}
/* wd = wn rotated right by s (a plain move for 0). */
static void rorw(int d, int n, int s) {
    if (s & 31)
        E(0x13800000 | n << 16 | (s & 31) << 10 | n << 5 | d);
    else
        mov32(d, n);
}
static void sxtw(int d, int n) {
    E(0x93407C00 | n << 5 | d);
}
/* Makes the word at `at` an unconditional branch to `to`. */
static void b_at(uint32_t *at, const uint32_t *to) {
    *at = 0x14000000 | ((uint32_t)(to - at) & 0x3ffffff);
}
/* Emits an unconditional branch to `to`. */
static void b_to(const uint32_t *to) {
    E(0);
    b_at(cp - 1, to);
}
static void fix(uint32_t *at, const uint32_t *to) { // patch the offset of a conditional branch
    uint32_t d = (uint32_t)(to - at);
    int32_t s = (int32_t)d, tb = (*at & 0x7E000000u) == 0x36000000u; /* never wrap silently into other code */
    if (tb ? (s < -8192 || s > 8191) : (s < -262144 || s > 262143)) {
        fprintf(stderr, "ptolemy: JIT branch %08x out of range (%d words)\n", *at, s);
        abort();
    }
    uint32_t m = tb ? 0x3fff : 0x7ffff;
    *at = (*at & ~(m << 5)) | (d & m) << 5; // tbz/tbnz: 14 bits; b.cond/cbz/cbnz: 19
}
/* wd = v in one instruction (movz or movn) or two (movz, movk). */
static void movw(int d, uint32_t v) {
    if (!(v >> 16))
        E(0x52800000 | (v & 0xffff) << 5 | d);
    else if (!(v & 0xffff))
        E(0x52A00000 | (v >> 16) << 5 | d);
    else if (!(~v >> 16))
        E(0x12800000 | (~v & 0xffff) << 5 | d);
    else {
        E(0x52800000 | (v & 0xffff) << 5 | d);
        E(0x72A00000 | (v >> 16) << 5 | d);
    }
}
static int bm32(uint32_t m, uint32_t *f) { // ARM64 logical immediate (a rotated run of ones)
    if (m == 0 || m == ~0u)
        return 0;
    for (int r = 0; r < 32; r++) {
        uint32_t x = r ? m << r | m >> (32 - r) : m;
        if (!(x & (x + 1))) {
            *f = (uint32_t)r << 16 | (uint32_t)(__builtin_popcount(x) - 1) << 10;
            return 1;
        }
    }
    return 0;
}
static void logi(uint32_t opi, uint32_t opr, int d, int n, uint32_t imm) { // n != T1
    uint32_t f;
    if (bm32(imm, &f))
        E(opi | f | n << 5 | d);
    else {
        movw(T1, imm);
        op3(opr, d, n, T1);
    }
}
static void addi32(int d, int n, int32_t v) { // n != T1
    uint32_t a = v < 0 ? 0u - (uint32_t)v : (uint32_t)v, op = v < 0 ? 0x51000000u : 0x11000000u;
    if (!v)
        mov32(d, n);
    else if (a < 4096)
        E(op | a << 10 | n << 5 | d);
    else if (!(a & 0xfff) && a < 1u << 24)
        E(op | 1u << 22 | (a >> 12) << 10 | n << 5 | d);
    else {
        movw(T1, (uint32_t)v);
        op3(ADDw, d, n, T1);
    }
}

// --- guest registers ---------------------------------------------------------
static int hreg(int g) {
    if (dry && GMAP[g] < 0)
        cnt[g]++;
    return GMAP[g] >= 0 ? GMAP[g] : cmap[g];
}
/* The host register holding guest GPR g; one cached only in CPU is loaded into tmp. */
static int src(int g, int tmp) {
    int h = hreg(g);
    if (h >= 0)
        return h;
    ldrw(tmp, ENV, OGPR(g));
    return tmp;
}
/* Where to compute guest GPR g: its host register (marked written, for the stores at the exits), or w16 for put(). */
static int dst(int g) {
    int h = hreg(g);
    if (h >= 0 && GMAP[g] < 0)
        cwr |= 1u << g;
    return h >= 0 ? h : T0;
}
/* Guest GPR g = host register h: into g's host register, or stored to CPU. */
static void put(int g, int h) {
    int r = GMAP[g] >= 0 ? GMAP[g] : cmap[g];
    if (r < 0)
        strw(h, ENV, OGPR(g));
    else {
        mov32(r, h);
        if (GMAP[g] < 0)
            cwr |= 1u << g;
    }
}
static void r_store(unsigned g, unsigned t) { // CPU.vr[g] = the register's bytes reversed (t: a NEON temporary)
    unsigned h = rmap[g] < 0 ? 4 : (unsigned)rmap[g]; // no register: r_emit's result in v4
    E(0x4e0f0000u | h << 5 | t); // tbl vT.16b, {vH.16b}, v15.16b: the bytes reversed (v15 = 15..0, r_plan)
    E(0x3d800000u | (OFF(vr) / 16 + g) << 10 | ENV << 5 | t);
}
/* Stores the cached GPRs this block has written (cwr) before it leaves. */
static void flush_cache_regs(void) {
    for (int g = 0; g < 32; g++)
        if (cmap[g] >= 0 && cwr >> g & 1)
            strw(cmap[g], ENV, OGPR(g));
    if (rc_on)
        for (unsigned g = 0; g < 32; g++)
            if (rwr >> g & 1 && rmap[g] >= 0 && (!rlazy || rsofar >> g & 1))
                r_store(g, 0); // v0: VMX scratch, free between instructions
}
static int kill_cr0; // the next instruction overwrites cr0
/* SO=1 blocks: V computed as for SO=0 (ppc.h) in xX gets SO: V ^ 1<<61, or 1<<63 for V = 0 (EQ); xT scratch, flags clobbered. */
static void so_cr(int x, int t) {
    E(0xD2430000 | x << 5 | t);
    E(0xF100001F | x << 5); // eor xT, xX, #1<<61; cmp xX, #0
    E(0xD2F00000 | x);
    E(0x9A800000 | x << 16 | NE << 12 | t << 5 | x); // movz xX, #0x8000, lsl #48; csel xX, xT, xX, ne
}
static void rec(int h) {
    if (!kill_cr0) {
        sxtw(H_CR0, h);
        if (kso)
            so_cr(H_CR0, T2);
    }
} // Rc=1: cr0 = sext(result)
static void set_ca(void) {
    cset(T2, CS);
    strw(T2, ENV, OFF(ca));
} // CA = the ARM carry flag
/* Entering JIT code: the pinned GPRs, CTR, LR and cr0 from CPU, and a new epoch for the first-level jump cache. */
static void load_guest(void) {
    for (int g = 0; g < 32; g++)
        if (GMAP[g] >= 0)
            ldrw(GMAP[g], ENV, OGPR(g));
    ldrw(H_CTR, ENV, OFF(ctr));
    ldrw(H_LR, ENV, OFF(lr));
    ldrx(H_CR0, ENV, OCR(0));
    ldrx(T0, ENV, OFF(jc_epoch)); // every entry into JIT code: the first-level jump cache's cells of other runs stop matching (x16 is free here)
    E(0x91000400 | T0 << 5 | T0);
    strx(T0, ENV, OFF(jc_epoch));
}
/* Leaving JIT code: the pinned GPRs, CTR, LR and cr0 back to CPU. */
static void store_guest(void) {
    for (int g = 0; g < 32; g++)
        if (GMAP[g] >= 0)
            strw(GMAP[g], ENV, OGPR(g));
    strw(H_CTR, ENV, OFF(ctr));
    strw(H_LR, ENV, OFF(lr));
    strx(H_CR0, ENV, OCR(0));
}

// --- block table --------------------------------------------------------------
// A block's code is a function of the bytes of its physical page, its EA (links within the page) and the mode, so the
// key is pc | mode plus the physical page: processes with the same code (dyld, a program after fork) share translations.
// Direct links stay within the page (in any address space the whole page maps to the same physical page); between
// pages the jump cache is used (key: the segment's SR and pc), and its cells are checked against the EA page generation
// that tlbie bumps.
static uint32_t hix(uint32_t pc, uint32_t pg) {
    return (pc >> 2 ^ pg * 0x9E3779B1u >> 8) & (HT - 1);
}
/* The translation of pc (with its mode bits) on physical page pg, or NULL. */
static uint32_t *lookup(uint32_t pc, uint32_t pg) {
    for (uint32_t i = hix(pc, pg); ht[i].epoch == gen; i = (i + 1) & (HT - 1))
        if (ht[i].pc == pc && ht[i].pg == pg)
            return ht[i].code;
    return NULL;
}
/* Adds a translation to the block table (open addressing; a new gen empties the whole table at once). */
static void insert(uint32_t pc, uint32_t pg, uint32_t *code) {
    uint32_t i = hix(pc, pg);
    while (ht[i].epoch == gen)
        i = (i + 1) & (HT - 1);
    ht[i].pc = pc;
    ht[i].pg = pg;
    ht[i].code = code;
    ht[i].epoch = gen;
}
static void jc_reset(void) {
    for (uint32_t i = 0; i < njc; i++)
        for (int w = 0; w < jc_ways; w++)
            jc[jc_used[i] + w] = (JC){~0ull, 0, 0, 0, 0};
    njc = 0;
} // without the VM: a tlbie resets the whole jump cache
static void flush_all(void) { // the code's memory is used again: no other CPU may be inside a block
    pt_smp_stop_world();
    nblk = 0;
    nim = 0;
    // Full invalidation without clearing 17 MiB on every SR change/tlbie.
    if (!++gen) {
        memset(ht, 0, sizeof ht);
        memset(pp_gen, 0, sizeof pp_gen);
        gen = 1;
    }
    memset(dead_ix, 0, sizeof dead_ix); // so a generation wrap cannot revive old blocks
    memset(code_vp, 0, sizeof code_vp);
    jc_reset();
    cp = code0 ? code0 : exit_common + 64; // the trampolines (and the settle routine) stay at the buffer start
    st_cflush++;
    pt_smp_start_world();
}
/* BATs belong to an address space as its SRs do. What is derived from a BAT here hangs on the segment's SR value: the
 * jump cache's cells (key: SR value and pc) and the environment's tables for DR=1 (sets per SR value and segment);
 * block bodies hang on the physical page. So an SR value is tied to the BATs it is first used with while the MMU is on,
 * and a change of BATs flushes only when a value in use was tied to other BATs (IBATs, and DBATs too large for the
 * page-by-page path). Mac OS 9's nanokernel moves between
 * its task space and the idle task's (other SRs, no BATs) about 5000 times a second; each move flushed everything
 * (u724: 24871 flushes in 5 s on the idle desktop and in Cinebench's OpenGL test, 1.25 s of them translation).
 * ponytail: fixed tables; more than BAT_SETS BAT sets or BAT_TIES / 2 SR values is one full flush, as before. */
enum { BAT_SETS = 16, BAT_TIES = 65536 };
static PT_CPU_LOCAL uint32_t bat_set[BAT_SETS][32], bat_sets, bat_epoch = 1, bat_tied;
static PT_CPU_LOCAL struct {
    uint32_t srv, epoch;
    uint8_t set;
} bat_tie[BAT_TIES];
static uint64_t st_bat_kept;
static int bat_why; /* why bat_tied_ok said no: 1 sets full, 2 ties full, 3 an SR value met other BATs */
static void bat_forget(void) { // everything derived from a BAT is gone (full flush with the environment's tables)
    bat_sets = bat_tied = 0;
    if (!++bat_epoch) {
        memset(bat_tie, 0, sizeof bat_tie);
        bat_epoch = 1;
    }
}
/* 1: every SR value now in the SRs is tied to the BATs now in the CPU (a value seen for the first time is tied);
 * 0: one of them was used with other BATs, or a table is full. */
static int bat_tied_ok(const CPU *c) {
    uint32_t now[32], id = 0;
    memcpy(now, &c->spr[528], sizeof now / 2);
    memcpy(now + 16, &c->spr[560], sizeof now / 2);
    for (int i = 8; i < 16; i += 2) /* a DBAT of up to 512 KiB moves page by page (interp.c, dbat_inv; XNU's copy */
        if (!(now[i] & 3) || (now[i] >> 2 & 0x7FF) < 4) /* windows, 10 000 times a second): no part of the set */
            now[i] = now[i + 1] = 0;
    while (id < bat_sets && memcmp(bat_set[id], now, sizeof now))
        id++;
    if (id == BAT_SETS)
        return bat_why = 1, 0;
    if (id == bat_sets)
        memcpy(bat_set[bat_sets++], now, sizeof now);
    for (int n = 0; n < 16; n++)
        for (uint32_t v = c->sr[n], i = v * 0x9E3779B1u >> 16;; i = (i + 1) & (BAT_TIES - 1)) {
            if (bat_tie[i].epoch != bat_epoch) {
                if (bat_tied == BAT_TIES / 2)
                    return bat_why = 2, 0;
                bat_tie[i].srv = v;
                bat_tie[i].epoch = bat_epoch;
                bat_tie[i].set = (uint8_t)id;
                bat_tied++;
                break;
            }
            if (bat_tie[i].srv == v) {
                if (bat_tie[i].set != id)
                    return bat_why = 3, 0;
                break;
            }
        }
    return 1;
}
/* The MMU is on with these SRs and these BATs: tie them. When an SR value met other BATs before, what can translate
 * differently is a fetch from a page an IBAT covers, in one set or the other; block bodies hang on the physical page
 * and direct links stay within it, so - as a tlbie of those pages does - only the cells into them age (their page
 * generations move), for the IBATs of every set seen, then everything is tied anew. Mac OS 9 (u758zzpx,
 * b6-diag-c327): its nanokernel runs IR=0/DR=1 with no BATs and one SR value (20800000) of the task's, whose IBATs
 * map the ROM (4 MiB) and its own code at 0x68000000 (1 MiB) - every return to the task flushed all code, ~100 times a
 * second while an application loads. A full table or no page generations (no VM): flush everything, as before. */
static uint64_t st_bat_aged;
/* The cells into every page an IBAT of a seen set covers age: their page generations move, so code there is looked up
 * and linked anew. */
static void bat_age(void) {
    for (uint32_t s = 0; s < bat_sets; s++)
        for (int i = 0; i < 8; i += 2) {
            uint32_t u = bat_set[s][i];
            if (!(u & 3))
                continue;
            uint32_t first = u >> 12 & 0xfffe0, pages = ((u >> 2 & 0x7ff) + 1) << 5; /* BEPI, BL in 128 KiB */
            for (uint32_t p = 0; p < pages; p++) {
                uint32_t q = (first + p) & 0xffff;
                if (jit_pggen[q] & PG_CELLS) {
                    jit_pggen[q] = ((jit_pggen[q] & ~PG_CELLS) + 1) & ~PG_CELLS;
                    njc_xl[q] = 0;
                }
            }
        }
}
/* The MMU is on with these SRs and BATs (the comment above): tie them - the IBAT pages' cells aged, or all code flushed
 * when the table is full or there are no page generations - then tell the data map. */
static void bat_meet(CPU *c) {
    if (bat_tied_ok(c))
        return;
    if (bat_why == 3 && jit_pggen && code_keep) {
        bat_age();
        st_bat_aged++;
    } else {
        flush_all();
        st_xflush++;
    }
    if (jit_dmap)
        jit_dmap(c, 1);
    bat_forget();
    bat_tied_ok(c);
}

// --- block exits --------------------------------------------------------------
static struct {
    uint32_t *site;
    uint32_t target;
} stub[512];
static int nstub;
static uint32_t blk_pc0, blk_pg;
static uint32_t *blk_start, *loop_start;
static int self_loop; // the block branches back to its start
static struct {
    uint32_t *br;
    uint32_t target;
    int8_t mf, msign, ma, mb;
    int32_t mimm;
    uint32_t rw; // rsofar at the branch
} side[128]; // side exits; mf>=0: compute the CR field at the exit
static int nside;
static struct {
    uint32_t *br, *back;
} cold_nan[64]; // lfs of a NaN: its bits path, emitted after the block's side exits (the hot path takes no branch)
static int ncold;
static void exit_ind(int kind);
static void shared_table(int d, uint32_t off, uint64_t va) { // xd = a table of the engine region: at ENV + off, or jit_smp
    if (!jit_smp)
        E(0x91400000 | (off >> 12) << 10 | ENV << 5 | d); // add xd, ENV, #off, lsl #12
    else {
        E(0xD2800000 | 2u << 21 | (uint32_t)(va >> 32 & 0xffff) << 5 | d); // movz xd, #va[47:32], lsl #32
        E(0xF2800000 | 1u << 21 | (uint32_t)(va >> 16 & 0xffff) << 5 | d); // movk xd, #va[31:16], lsl #16
    }
}
_Static_assert(offsetof(CPU, tlbi_va) + 8 * 256 <= 32760 && offsetof(CPU, tlbi_n) < 16384,
               "tlbi fields need scaled 12-bit offsets");
static void tlbi_run(void) { // x16, x30: hvf.c's queued invalidations, by VA for every ASID; then none queued
    ldrw(T0, ENV, OFF(tlbi_n));
    uint32_t *z = cp;
    E(0x34000000 | T0);
    E(0xD5033A9F); // cbz w16; dsb ishst
    uint32_t *loop = cp;
    E(0x8B000000 | T0 << 16 | 3u << 10 | ENV << 5 | T2);
    ldrx(T2, T2, OFF(tlbi_va) - 8); // x30 = va[n - 1]
    E(0xD5088360 | T2);
    E(0x51000400 | T0 << 5 | T0);
    E(0x35000000 | ((uint32_t)(loop - cp) & 0x7ffff) << 5 | T0); // tlbi vaae1is; n--; cbnz
    E(0xD5033B9F);
    E(0xD5033FDF);
    strw(ZR, ENV, OFF(tlbi_n));
    fix(z, cp); // dsb ish; isb
}
/* x16: SO << 63 | SR << 32 | pc. x17 = the set's first cell: (pc ^ SR ^ SO << 31) * 0x9E3779B1, its top jc_bits - 1
 * bits (jc_bits with one way), as the environment's fill: a pc's SO=0 and SO=1 blocks get different sets (Classic
 * enters some code with both, and a third key in their set made the two ways miss 500 000 times in 5 s). */
static void jc_index(void) {
    E(0xCA400000 | T0 << 16 | 32u << 10 | T0 << 5 | T1);
    movw(T2, 0x9E3779B1u);
    E(0x1B007C00 | T2 << 16 | T1 << 5 | T1); // eor; mul w17, w17, w30
    E(0x53007C00 | (jc_ways == 2 ? 33 - jc_bits : 32 - jc_bits) << 16 | T1 << 5 | T1);
    ldrx(T2, ENV, OFF(jit_jc)); // lsr w17, #(33 - jc_bits)
    E(0x8B000000 | T1 << 16 | (jc_ways == 2 ? 6u : 5u) << 10 | T2 << 5 | T1); // add x17, x30, x17, lsl #6
}
/* The first level of the jump cache (PT_JC_L1=0: off): 512 cells in ENV by the target's pc, tried before the hash,
 * the SR and the page generation of the cache proper, and filled after each of its hits. A cell holds what that
 * lookup found during this run of JIT code - since the last entry (load_guest) and the last change of mode (jump_dyn),
 * which both move jc_epoch. Within a run the mode, the SRs and the page generations do not change (an mtsr, a tlbie,
 * an interrupt, a flush, a dropped block all leave JIT code first), so the same pc and XER.SO variant find the same
 * code; a dropped block's entry is its exit, as for the cache proper.
 * ponytail: direct-mapped by the target's offset in its page (pc bits 2-10); targets at one offset of different pages
 * share a cell. Fold higher pc bits into the index if the lookup counters show it (one more instruction a lookup). */
static int l1_on = 1;
static void
jc_tail(void) { // x17: the jump-cache cell, key already compared (flags); w16: pc. Check the page generation, then jump
    uint32_t *m0 = NULL, *m1, *m2 = NULL;
    if (jc_ways == 2) {
        m0 = cp;
        E(0x54000000 | EQ);
        E(0xF8420C00 | T1 << 5 | T2);
        E(0xEB00001F | T0 << 16 | T2 << 5);
    } // way 1: ldr x30, [x17, #32]!; cmp x30, x16
    m1 = cp;
    E(0x54000000 | NE);
    if (m0)
        fix(m0, cp);
    if (jit_pggen) { // VM: the generation table is at ENV + jit_pggen_off
        E(0xD3400000 | 12u << 16 | 27u << 10 | T0 << 5 |
          T0); // ubfx x16, x16, #12, #16: page within the segment (tlbie ignores the segment)
        if (jit_smp) {
            shared_table(T2, jit_pggen_off, jit_pggen_va);
            E(0x8B000000 | T0 << 16 | 2u << 10 | T2 << 5 | T0); // add x16, x30, x16, lsl #2
        } else {
            E(0x8B000000 | T0 << 16 | 2u << 10 | ENV << 5 | T0); // add x16, x27, x16, lsl #2
            E(0x91400000 | (jit_pggen_off >> 12) << 10 | T0 << 5 | T0); // add x16, x16, #off, lsl #12
        }
        ldrw(T0, T0, 0);
        ldrw(T2, T1, 16);
        E(0x6B00001F | T2 << 16 | T0 << 5);
        m2 = cp;
        E(0x54000000 | NE);
    }
    ldrx(T1, T1, 8);
    if (l1_on) { // found and current: into the first level, for the rest of this run (pc is in ENV: exit_ind, jump_dyn)
        ldrw(T0, ENV, OFF(pc));
        ubfm(T2, T0, 2, 10);
        E(0x8B000000 | T2 << 16 | 4u << 10 | ENV << 5 | T2); // add x30, ENV, x30, lsl #4
        strx(T1, T2, OFF(l1) + 8);
        if (kso)
            E(0xB2400000 | T0 << 5 | T0); // orr x16, x16, #1
        ldrx(T1, ENV, OFF(jc_epoch));
        E(0xAA000000 | T1 << 16 | 32u << 10 | T0 << 5 | T0); // orr x16, x16, x17, lsl #32
        strx(T0, T2, OFF(l1));
        ldrx(T1, T2, OFF(l1) + 8);
    }
    E(0xD61F0000 | T1 << 5); // br x17
    fix(m1, cp);
    if (m2)
        fix(m2, cp);
    movw(T1, X_LOOKUP);
    strw(T1, ENV, OFF(jit_exit));
    b_to(exit_common);
}
static void exit_to(uint32_t t) { // direct, linkable
    if (t == blk_pc0 && !check && !nolink) {
        self_loop = 1;
        b_to(loop_start);
        return;
    } // self-loop: cached registers stay in registers
    if ((t ^ blk_pc0) >> 12 && !check && !nolink) {
        movw(T0, t);
        exit_ind(0);
        return;
    } // to another page: through the jump cache
    flush_cache_regs();
    uint32_t *code = check || nolink ? NULL : lookup(t | KF, blk_pg); // links only within the page
    if (code) {
        b_to(code);
        return;
    }
    stub[nstub].site = cp;
    stub[nstub++].target = t;
    E(0x14000000);
}
/* Leaves the block for the environment at pc with reason why (X_*), the cached GPRs it wrote stored. */
static void exit_why(uint32_t pc, int why) {
    flush_cache_regs();
    movw(T0, pc);
    strw(T0, ENV, OFF(pc));
    movw(T1, why);
    strw(T1, ENV, OFF(jit_exit));
    b_to(exit_common);
}
int jit_stats_on;
static CPU *st_cpu; // PT_STATS: the CPU whose st_ind the emitted counters fill
static uint32_t st_watch_pc; // PT_STATS_BLOCK=pc (hex): the block whose passes are counted (CPU.st_watch); 0 none
// target in w16 (aligned). kind (PT_STATS only, three more instructions): 0 a direct branch to another page, 1 blr, 2 bctr, 3 other
static void exit_ind(int kind) {
    flush_cache_regs();
    strw(T0, ENV, OFF(pc));
    if (l1_on) {
        ubfm(T1, T0, 2, 10);
        E(0x8B000000 | T1 << 16 | 4u << 10 | ENV << 5 | T1); // add x17, ENV, x17, lsl #4
        ldrx(T2, ENV, OFF(jc_epoch));
        E(0xAA000000 | T2 << 16 | 32u << 10 | T0 << 5 | T0); // orr x16, x16, x30, lsl #32
        if (kso)
            E(0xB2400000 | T0 << 5 | T0); // orr x16, x16, #1
        ldrx(T2, T1, OFF(l1));
        E(0xEB00001F | T0 << 16 | T2 << 5); // cmp x30, x16
        uint32_t *miss = cp;
        E(0x54000000 | NE);
        ldrx(T1, T1, OFF(l1) + 8);
        E(0xD61F0000 | T1 << 5); // br x17
        fix(miss, cp);
        logi(ANDi, ANDw, T0, T0, ~3u); // the pc again
    }
    if (jit_stats_on) { // the lookups the first level did not answer
        ldrx(T2, ENV, OFF(st_ind) + 8u * kind);
        E(0x91000400 | T2 << 5 | T2); // add x30, x30, #1
        strx(T2, ENV, OFF(st_ind) + 8u * kind);
    }
    if (kir) { // cache key: the target segment's SR in the upper 32 bits
        ubfm(T2, T0, 28, 31);
        E(0x8B000000 | T2 << 16 | 2u << 10 | ENV << 5 | T2); // x30 = ENV + 4 * (pc >> 28)
        ldrw(T2, T2, OFF(sr));
        E(0xAA000000 | T2 << 16 | 32u << 10 | T0 << 5 | T0); // orr x16, x16, x30, lsl #32
    }
    if (kso)
        E(0xB2410210); // orr x16, x16, #1<<63 (in the set's hash too)
    jc_index();
    ldrx(T2, T1, 0);
    if (KF)
        E(KF == 1 ? 0xB2400210 : KF == 2 ? 0xB27F0210 : 0xB2400610); // orr x16, x16, #KF
    E(0xEB00001F | T0 << 16 | T2 << 5); // cmp x30, x16
    jc_tail();
}
/* XER.SO changed (an OE overflow in an SO=0 block, mtxer): on at pc in the block of the other kind, through the jump
 * cache keyed with the new SO; a miss leaves for the environment. XNU's exception exit restores the user's XER (mtxer
 * at 0x3A44) before its rfi: Classic's SO=1 returns from its traps came here a million times in 5 s as lookup exits. */
static int so_jc = 1; // PT_SO_JC=0: an SO switch leaves for a lookup (as before; for A/B runs)
static void so_switch(uint32_t pc) {
    if (check || nolink || !so_jc) {
        exit_why(pc, X_LOOKUP);
        return;
    }
    kso ^= 1;
    movw(T0, pc);
    exit_ind(3);
    kso ^= 1;
}
static int crf(int f) {
    if (f)
        ldrx(T0, ENV, OCR(f));
    return f ? T0 : H_CR0;
} // CR field f: x16 (loaded), cr0 in x29
static void crbit_to(int d, int bi) { // CR bit bi -> wd (0/1); clobbers x16 if the field is not 0
    int h = crf(bi >> 2);
    switch (bi & 3) {
    case 0:
        E(0xD37EF800 | h << 5 | d);
        break; // LT: bit 62
    case 1:
        E(0xF100001F | h << 5);
        cset(d, GT);
        break; // GT: V > 0
    case 2:
        E(0x7100001F | h << 5);
        cset(d, EQ);
        break; // EQ: (uint32)V == 0
    default:
        E(0xCA000000 | h << 16 | 2u << 10 | h << 5 | d);
        E(0xD37FFC00 | d << 5 | d);
        break; // SO: bit 61 ^ bit 63
    }
}
static void jump_dyn(
        void) { // jump to w16 with the MSR in w17 (the mode may have changed): the mode's TTBR0 and the cache key follow the MSR
    strw(T0, ENV, OFF(pc)); // call after flush_cache_regs(): x15, x18, x19 (cache pool) are free here
    ldrx(15, ENV, OFF(jc_epoch)); // another mode or address space: the first-level jump cache's cells are not its code
    E(0x91000400 | 15u << 5 | 15);
    strx(15, ENV, OFF(jc_epoch));
    ubfm(15, T1, 4, 4);
    ubfm(18, T1, 14, 14);
    op3(ANDw, 18, 18, 15);
    op3(ADDw, 15, 15, 18); // k = DR ? 1 + PR : 0
    strw(15, ENV, OFF(ttbr_k));
    E(0x8B000000 | 15u << 16 | 3u << 10 | ENV << 5 | 15);
    ldrx(15, 15, OFF(ttbr));
    E(0xD5182000 | 15);
    E(0xD5033FDF); // msr ttbr0_el1; isb
    ubfm(18, T1, 5, 5);
    ubfm(19, T1, 14, 14);
    E(ORRw | 19u << 16 | 1u << 10 | 18 << 5 | 19); // w19 = PR << 1 | IR
    uint32_t *b = cp;
    E(0x34000000 | 18); // IR=0: no SR in the key
    ubfm(15, T0, 28, 31);
    E(0x8B000000 | 15u << 16 | 2u << 10 | ENV << 5 | 15);
    ldrw(15, 15, OFF(sr));
    E(0xAA000000 | 15u << 16 | 32u << 10 | T0 << 5 | T0);
    fix(b, cp);
    if (kso)
        E(0xB2410210); // | XER.SO (rfi and sc keep it)
    jc_index();
    ldrx(T2, T1, 0);
    E(0xAA000000 | 19u << 16 | T0 << 5 | T0); // | flags
    E(0xEB00001F | T0 << 16 | T2 << 5);
    jc_tail();
}
static uint32_t *br_crbit(int bi, int want) { // branch if CR bit == want; fix() patches the offset later
    int h = crf(bi >> 2);
    switch (bi & 3) {
    case 0:
        E(0xF242001F | h << 5);
        E(0x54000000 | (want ? NE : EQ));
        break; // tst x, #1<<62 (LT); b.ne/eq
    case 1:
        E(0xF100001F | h << 5);
        E(0x54000000 | (want ? GT : LE));
        break; // cmp x,#0; b.gt/le
    case 2:
        E((want ? 0x34000000u : 0x35000000u) | h);
        break; // cb(n)z w
    default:
        E(0xCA000000 | h << 16 | 2u << 10 | h << 5 | T1); // eor x17, x, x, lsl #2
        E(0xF241001F | T1 << 5);
        E(0x54000000 | (want ? NE : EQ));
        break; // tst x17, #1<<63 (SO); b.ne/eq
    }
    return cp - 1; /* b.cond reaches +-1 MiB; tbz/tbnz reach only +-32 KiB, and a side exit past a large FP block
                      * wrapped into unrelated code (Doom 3: bge cr7 at 0x1727d0 landed in another block's stfs, DAR 0x1). */
}

// --- addresses and memory ----------------------------------------------------------------
static int ea_d(int a, int32_t d) {
    if (!a) {
        movw(T0, (uint32_t)d);
        return T0;
    }
    int ra = src(a, T0);
    if (!d)
        return ra;
    addi32(T0, ra, d);
    return T0;
}
/* The EA of an X-form access, (rA|0) + rB, in a register (w16 when it is computed). */
static int ea_x(int a, int b) {
    if (!a)
        return src(b, T0);
    int ra = src(a, T0), rb = src(b, T1);
    op3(ADDw, T0, ra, rb);
    return T0;
}
/* PT_SOFTMMU (softmmu.c): guest data through a software TLB instead of host mappings (HVF tables, the stand's EA
 * windows), for hosts with neither a hypervisor nor 4 KiB pages (iOS). x28 holds the TLB of the current mode (real,
 * DR PR=0, DR PR=1), x24 and x25 leave the register pool. Each access looks up its page: an entry {read tag, write
 * tag, host addend} hits when 0 <= EA - tag <= 4096 - size, and then the host address is addend + EA, the access the
 * same instruction as before with x24 for x28. A miss (or an access across a page) puts the poison base in x24: the
 * access faults in a 4 GiB PROT_NONE reservation and the environment fills the entry and retries, emulates a device or
 * a page-crossing access, or delivers the DSI (softmmu.c). */
int jit_softmmu;
unsigned jit_sm_bits = 12; // 2^bits entries per table (8 <= bits <= 20)
/* The environment's fill of a miss (softmmu.c sm_miss): the addend for EA's page, or the poison base. NULL: no stub,
 * every miss faults. */
uint64_t (*jit_sm_miss)(CPU *c, uint32_t ea, uint32_t info, const uint8_t *frame);
static uint32_t *sm_stub; // saves the JIT's registers, calls jit_sm_miss (sm_stub_emit)
enum {
    SMB = 24,
    SMT = 25
};
/* x24 = the host base for an access of sz bytes at the EA in w<e> (st: a store); the access is then [x24, w<e>, uxtw]
 * (or [x24 + EA]). v: the register a store takes its bytes from - 0..31 a GPR (31: zeroes), 32 + n the vector register
 * n - so that the stub can do a device store itself; -1: none (such a store goes the fault's way). Returns the base
 * register: x24, or x28 without PT_SOFTMMU. */
static int sm_base(int e, int sz, int st, int v) {
    if (!jit_softmmu)
        return MEM;
    E(0xD3400000u | 12u << 16 | (12u + jit_sm_bits - 1) << 10 | (uint32_t)e << 5 | SMT); // ubfx x25, x<e>, #12, #bits
    E(0x8B000000u | SMT << 16 | 4u << 10 | MEM << 5 | SMT); // add x25, x28, x25, lsl #4
    ldrx(SMB, SMT, 8); // x24 = addend
    ldrw(SMT, SMT, st ? 4 : 0); // w25 = tag
    E(0x4B000000u | SMT << 16 | (uint32_t)e << 5 | SMT); // sub w25, w<e>, w25
    E(0x7100001Fu | (uint32_t)(4096 - sz) << 10 | SMT << 5); // cmp w25, #(4096 - sz)
    if (!sm_stub) {
        E(0x54000040u | LS); // b.ls +8
        E(0xF85F8000u | MEM << 5 | SMB); // ldur x24, [x28, #-8]: the poison base
        return SMB;
    }
    /* A miss: w24 = EA, x25 = the info word (store | size << 1 | v << 8 | v known << 14), into the stub, which returns
     * past the word with the addend (or the poison base, or a scratch page for a device access) in x24. Every other
     * register stays as it was. */
    E(0x540000A0u | LS); // b.ls +20
    E(0x2A0003E0u | (uint32_t)e << 16 | SMB); // mov w24, w<e>
    E(0x10000040u | SMT); // adr x25, +8
    b_to(sm_stub);
    E((uint32_t)sz << 1 | (uint32_t)!!st | (v >= 0 ? (uint32_t)v << 8 | 1u << 14 : 0));
    return SMB;
}
/* The miss stub: every register (x0-x30, q0-q31) in a frame on the host stack - the environment reads a device store's
 * bytes there (softmmu.c sm_frame_x/q) -, x0 = CPU, w1 = EA, w2 = the info word at x25, x3 = the frame;
 * jit_sm_miss's result goes into x24's slot, everything comes back, and on at x25 + 4. Frame (768 bytes): q0..q31 from
 * the bottom (q2k at 480 - 32k), x30 at 512, then x<2p>, x<2p+1> at 752 - 16p. */
static void sm_stub_emit(void) {
    sm_stub = cp;
    for (unsigned r = 0; r < 30; r += 2)
        E(0xA9800000u | 0x7Eu << 15 | (r + 1) << 10 | 31u << 5 | r); // stp x<r>, x<r+1>, [sp, #-16]!
    E(0xA9800000u | 0x7Eu << 15 | 31u << 10 | 31u << 5 | 30); // stp x30, xzr, [sp, #-16]!
    for (unsigned q = 0; q < 32; q += 2)
        E(0xAD800000u | 0x7Eu << 15 | (q + 1) << 10 | 31u << 5 | q); // stp q<q>, q<q+1>, [sp, #-32]!
    E(0xAA0003E0u | (uint32_t)ENV << 16 | 0); // mov x0, x27
    E(0x2A0003E0u | (uint32_t)SMB << 16 | 1); // mov w1, w24
    ldrw(2, SMT, 0); // w2 = info
    E(0x910003E3u); // mov x3, sp
    uint64_t f = (uint64_t)(uintptr_t)jit_sm_miss;
    E(0xD2800000u | (uint32_t)(f & 0xffff) << 5 | T0);
    for (unsigned h = 1; h < 4; h++)
        E(0xF2800000u | h << 21 | (uint32_t)(f >> 16 * h & 0xffff) << 5 | T0); // movz/movk x16, f
    E(0xD63F0000u | T0 << 5); // blr x16
    E(0xF9000000u | (560u / 8) << 10 | 31u << 5 | 0); // str x0, [sp, #560]: x24's slot (752 - 16 * 12)
    for (int q = 30; q >= 0; q -= 2)
        E(0xACC00000u | 2u << 15 | (uint32_t)(q + 1) << 10 | 31u << 5 | (uint32_t)q); // ldp q, q, [sp], #32
    E(0xA8C00000u | 2u << 15 | 31u << 10 | 31u << 5 | 30); // ldp x30, xzr, [sp], #16
    for (int r = 28; r >= 0; r -= 2)
        E(0xA8C00000u | 2u << 15 | (uint32_t)(r + 1) << 10 | 31u << 5 | (uint32_t)r); // ldp x<r>, x<r+1>, [sp], #16
    E(0x91001000u | SMT << 5 | SMT); // add x25, x25, #4
    E(0xD61F0000u | SMT << 5); // br x25
}
/* A load or store at [x28, w<ea>, uxtw]: guest memory from its base register. */
static void ldst(uint32_t op, int t, int ea) {
    int b = sm_base(ea, 1 << (op >> 30), !(op >> 22 & 1), t);
    E(op | ea << 16 | (uint32_t)b << 5 | t);
}
// Address: zbase -> [x<base>, #off]; otherwise base = a register holding the 32-bit EA, access [x28, w<base>, uxtw].
typedef struct {
    int base;
    int32_t off;
} Addr;
// d >= 0 only: [x<rA>, #-d] with rA < d is a 64-bit VA below 0, which no alias maps (dfault: exit). Negative d goes
// through ea_d (32-bit wrap, as the ISA). Cost: one add per negative-offset access; a TTBR1 alias of the top 4 GiB
// would avoid it.
static int fits(int32_t d, int sz) {
    return d >= 0 && ((d % sz == 0 && d / sz < 4096) || d < 256);
}
/* A D-form address: [x<rA>, #d] when guest EAs are host addresses (zbase) and d fits, else the 32-bit EA in a
 * register. */
static Addr addr_d(int a, int32_t d, int sz, int need_ea) {
    if (zbase && a && !need_ea && fits(d, sz))
        return (Addr){src(a, T0), d};
    return (Addr){ea_d(a, d), 0};
}
// size: 4/2/1; load: 1 = load; U: base LDR/STR (unsigned imm) opcodes per size
static void mem(int load, int sz, int t, Addr ad) {
    static const uint32_t U[3][2] = {
            {0x39000000, 0x39400000}, {0x79000000, 0x79400000}, {0xB9000000, 0xB9400000}}; // str/ldr imm
    static const uint32_t R[3][2] = {{STRB_r, LDRB_r}, {STRH_r, LDRH_r}, {STRw_r, LDRw_r}};
    int k = sz == 1 ? 0 : sz == 2 ? 1 : 2;
    if (!zbase) {
        ldst(R[k][load], t, ad.base);
        return;
    }
    int32_t d = ad.off;
    if (d >= 0 && d % sz == 0 && d / sz < 4096)
        E(U[k][load] | (uint32_t)(d / sz) << 10 | ad.base << 5 | t);
    else
        E((U[k][load] & ~0x01000000u) | ((uint32_t)d & 0x1ff) << 12 | ad.base << 5 | t); // ldur/stur
}
static void load(int kind, int d, Addr ad) { // kind: 0 w, 1 b, 2 h, 3 ha, 4 w without byte swap, 5 h without
    int hr = hreg(d), h = hr >= 0 ? hr : T1;
    switch (kind) {
    case 0:
        mem(1, 4, h, ad);
        E(REVw | h << 5 | h);
        break;
    case 1:
        mem(1, 1, h, ad);
        break;
    case 2:
        mem(1, 2, h, ad);
        E(REV16w | h << 5 | h);
        break;
    case 3:
        mem(1, 2, h, ad);
        E(REV16w | h << 5 | h);
        sbfm(h, h, 0, 15);
        break;
    case 4:
        mem(1, 4, h, ad);
        break;
    case 5:
        mem(1, 2, h, ad);
        break;
    }
    put(d, h);
}
/* Emits a guest store of one GPR: byte-swaps to big endian (word, halfword, byte or byte-reversed kinds) and writes
 * through the address mode ad. */
static void store(int kind, int s, Addr ad) {
    int h = src(s, T1);
    switch (kind) {
    case 0:
        E(REVw | h << 5 | T1);
        mem(0, 4, T1, ad);
        break;
    case 1:
        mem(0, 1, h, ad);
        break;
    case 2:
        E(REV16w | h << 5 | T1);
        mem(0, 2, T1, ad);
        break;
    case 4:
        mem(0, 4, h, ad);
        break;
    case 5:
        mem(0, 2, h, ad);
        break;
    }
}
static void upd(int a, int e) {
    if (e == T0)
        put(a, T0);
} // update form: rA = EA

// --- light CR data-flow analysis within a block ---
static const uint8_t *gm;
static int cur_n, skip_next;
/* Whether instruction in writes CR field f: lets the block compiler keep a compare result in host flags until
 * something overwrites it. */
static int writes_field(uint32_t in, int f) {
    int op = in >> 26, D = in >> 21 & 31, rc = in & 1, xo = in >> 1 & 0x3ff, xo9 = xo & 0x1ff;
    if (op == 10 || op == 11)
        return !(D & 1) && D >> 2 == f;
    if (op == 31 && (xo == 0 || xo == 32))
        return !(D & 1) && D >> 2 == f;
    if (f)
        return 0;
    if (op == 13 || op == 28 || op == 29)
        return 1;
    if ((op == 20 || op == 21 || op == 23) && rc)
        return 1;
    if (op == 31 && rc) {
        switch (xo9) {
        case 266:
        case 40:
        case 104:
        case 235:
        case 75:
        case 11:
        case 491:
        case 459:
        case 10:
        case 8:
        case 138:
        case 136:
        case 202:
        case 200:
        case 234:
        case 232:
            return !(in >> 10 & 1);
        }
        switch (xo) {
        case 28:
        case 60:
        case 444:
        case 412:
        case 316:
        case 476:
        case 124:
        case 284:
        case 24:
        case 536:
        case 954:
        case 922:
        case 26:
        case 824:
            return 1;
        }
    }
    return 0;
}
static uint32_t pg_end; // end of the current block's PPC page (4 KB)
/* Instruction k after pc is in the block's page, so the translator may look at it. */
static int has_next(uint32_t pc, int k) {
    return pc + 4u * k > pc && pc + 4u * k < pg_end;
}
static uint32_t nexti(uint32_t pc, int k) {
    return be32(gm + pc + 4 * k);
} // only after has_next()
/* The next instruction overwrites CR field f, so this one need not keep it. */
static int next_kills(uint32_t pc, int f) {
    return !check && cur_n + 1 < maxblk && has_next(pc, 1) && writes_field(nexti(pc, 1), f);
}
static void subimm64(int v, int a, int64_t imm, int sign) { // xv = xa - imm
    if (!imm) {
        if (v != a)
            E(0xAA0003E0 | a << 16 | v);
    } else if (imm > 0 && imm < 4096)
        E(0xD1000000 | (uint32_t)imm << 10 | a << 5 | v);
    else if (imm < 0 && imm > -4096)
        E(0x91000000 | (uint32_t)-imm << 10 | a << 5 | v);
    else {
        movw(T1, (uint32_t)imm);
        E((sign ? 0xCB20C000u : 0xCB000000u) | T1 << 16 | a << 5 | v);
    }
}
static void cr_cmp(int f, int v, int a, int b, int32_t imm,
                   int sign) { // CR field f in xv: a - (b >= 0 ? b : imm), a sign-extended if sign
    if (sign) {
        sxtw(v, a);
        if (b >= 0)
            E(0xCB20C000 | b << 16 | v << 5 | v);
        else
            subimm64(v, v, imm, 1);
    } else if (b >= 0)
        E(0xCB000000 | b << 16 | a << 5 | v);
    else
        subimm64(v, a, (uint32_t)imm, 0);
    if (kso)
        so_cr(v, v == T2 ? T1 : T2);
    if (f)
        strx(v, ENV, OCR(f));
}
// A compare directly followed by bc on the same field, then an instruction that overwrites the field: ARM flags, the field only at the exit.
static int try_fuse(int f, int sign, int a, int b, int32_t imm, uint32_t pc) {
    if (check || nolink || nside == 128 || cur_n + 2 >= maxblk || !has_next(pc, 2))
        return 0;
    uint32_t bc = nexti(pc, 1);
    int bo = bc >> 21 & 31, bi = bc >> 16 & 31;
    if (bc >> 26 != 16 || (bc & 3) || !(bo & 4) || (bo & 16) || bi >> 2 != f || (bi & 3) == 3)
        return 0;
    if (!writes_field(nexti(pc, 2), f))
        return 0;
    uint32_t t = pc + 4 + (uint32_t)(int32_t)(int16_t)(bc & 0xfffc);
    if (t == blk_pc0)
        return 0;
    if (b >= 0)
        E(0x6B00001F | b << 16 | a << 5);
    else if (imm >= 0 && imm < 4096)
        E(0x7100001F | (uint32_t)imm << 10 | a << 5);
    else if (imm < 0 && imm > -4096)
        E(0x3100001F | (uint32_t)-imm << 10 | a << 5);
    else {
        movw(T1, (uint32_t)imm);
        E(0x6B00001F | T1 << 16 | a << 5);
    }
    int want = bo >> 3 & 1, k = bi & 3, cond;
    if (k == 2)
        cond = want ? EQ : NE;
    else if (k == 0)
        cond = sign ? (want ? LT : GE) : (want ? CC : CS);
    else
        cond = sign ? (want ? GT : LE) : (want ? HI : LS);
    E(0x54000000 | cond);
    side[nside].br = cp - 1;
    side[nside].target = t;
    side[nside].mf = f;
    side[nside].msign = sign;
    side[nside].ma = a;
    side[nside].mb = b;
    side[nside].rw = rsofar;
    side[nside++].mimm = imm;
    skip_next = 1;
    return 1;
}

// --- translating one instruction: 0 = continue, 1 = block ended, -1 = to the interpreter ---
uint32_t ppc_mask(int mb, int me);
/* v25-v31 are caller-saved and disjoint from scalar/VMX scratch v0-v24.
 * Write through: CPU.fpr stays precise at every DSI, IRQ and interpreter exit.
 * Each block establishes its own values (loaded in its prologue, kept across the self-loop); no cache state crosses a
 * link. */
static int fcache_enabled, fcache_active, fp_hoist_enabled, fp_round_fast, cr_fuse, fp_moves_enabled,
        fp_directed_enabled;
static int fp_lazy_enabled, fp_lazy_active;
static int fp_hoist, fp_checked, fp_guarded;
static int8_t fmap[32];
static unsigned fcnt[32];
static uint32_t fvalid, fpro; // fpro: cache registers loaded by the block prologue
static uint32_t fpr_at = OFF(fpr); // FPR file; the settle routine emits over CPU.fs_x instead
static int owe_gen; // emitting the settle routine: slow paths return failure to its caller
static uint32_t *settle_fn, *settle_fail; // the settle routine (settle_gen) and its failure return
/* FPRs the block caches in single format (fsf): every access its own code makes is single precision (lfs, stfs, single
 * arithmetic), so the cache register holds the single and the value stays single: no conversion on a dependency chain
 * (Dot Product's sum: fcvt, fmadd, fcvt, 10 cycles a step), no input check, stfs stores the bits. The FPR file stays
 * double (write-through), and out-of-line and eager code reads it there. A value the block reads before writing it is
 * checked in the prologue: not exactly single -> the interpreter for that instruction. PT_FP_SGL=0: off. */
static uint32_t fsf, fdbl, fwr, frbw,
        fsw; // single format; dry pass: accessed as double, written, read before written, written as a single
static uint32_t nofsf[1024];
static uint8_t nofsf_n[1024]; // pc + 1 of blocks whose entry value was not a single, how often (jit_fsf_fail)
static uint64_t st_fsf_blocks; // translations with a single-format FPR (fixtures)
static uint64_t st_fsf_fails, st_fsf_fpoff, st_fsf_full; // X_FSF entries, those with MSR.FP = 0; full neighbourhoods
static int fsgl, fool, fsf_enabled; // the access being emitted is single precision; out-of-line code (not classified)
/* Pass 1 only: how FPR g is accessed (as a double or a single, read before written), for the single-format choice. */
static void fnote(int g, int rd) {
    if (!dry || fool)
        return;
    if (!fsgl)
        fdbl |= 1u << g;
    if (rd && !(fwr >> g & 1))
        frbw |= 1u << g;
    if (!rd)
        fwr |= 1u << g;
    if (!rd && fsgl)
        fsw |= 1u << g;
}
/* Whether pc's block failed its single-format entry check often enough (4 times) to be translated without it. */
static int fsf_off(uint32_t pc) {
    for (uint32_t i = pc >> 2 & 1023, k = 0; k < 16; k++, i = (i + 1) & 1023) {
        if (nofsf[i] == pc + 1)
            return nofsf_n[i] >= 4;
        if (!nofsf[i])
            return 0;
    }
    st_fsf_full++;
    return 1; // a full neighbourhood: off
}
/* Gets FPR g into host register v: from the FPR cache when the block keeps it in a register (as double or single),
 * otherwise loaded from the CPU state. */
static int fget(int v, int g) {
    if (dry)
        fcnt[g]++;
    fnote(g, 1);
    int h = fcache_active ? fmap[g] : -1;
    if (h >= 0 && fsf >> g & 1) {
        if (!fsgl) {
            E(0xFD400000 | (fpr_at / 8 + (uint32_t)g) << 10 | ENV << 5 | (uint32_t)v);
            return v;
        } // a double: the file
        if (!(fvalid >> g & 1)) {
            E(0xFD400000 | (fpr_at / 8 + (uint32_t)g) << 10 | ENV << 5 | (uint32_t)h);
            E(0x1E624000 | (uint32_t)h << 5 | (uint32_t)h);
            fvalid |= 1u << g;
        }
        return h; // ldr; fcvt sH, dH: exact (a single)
    }
    if (h < 0)
        h = v;
    if (!fcache_active || fmap[g] < 0 || !(fvalid >> g & 1)) {
        E(0xFD400000 | (fpr_at / 8 + (uint32_t)g) << 10 | ENV << 5 | (uint32_t)h);
        if (fcache_active && fmap[g] >= 0)
            fvalid |= 1u << g;
    }
    return h;
}
static void fld(int v, int g) { // a copy as a double; a single-format value converted (exact): any reader
    int s = fsgl;
    fsgl = 1;
    int h = fget(v, g);
    fsgl = s;
    if (h != v) {
        if (fcache_active && fsf >> g & 1) /* single format: the double from the FPR file (write-through) - fcvt dV,sH
                                              * quiets a signalling NaN (an lfs of one read by fsel; dfuzz 2/14355) */
            E(0xFD400000 | (fpr_at / 8 + (uint32_t)g) << 10 | ENV << 5 | (uint32_t)v);
        else
            E(0x1E604000u | (uint32_t)h << 5 | (uint32_t)v); // fmov dV,dH
    }
}
/* FPR g changed (its double in vector v, or its bits in GPR v): the cache register follows, as a single where g is
 * single format. */
static void fcache_write(int g, int v, int bits) {
    if (dry)
        fcnt[g]++;
    fnote(g, 0);
    if (fcache_active && fmap[g] >= 0) {
        uint32_t h = (uint32_t)fmap[g];
        if (!(fsf >> g & 1))
            E((bits ? 0x9E670000u : 0x1E604000u) | (uint32_t)v << 5 | h);
        else if (!fsgl) {
            if (bits)
                E(0x9E670000u | (uint32_t)v << 5 | h);
            E(0x1E624000 | (bits ? h : (uint32_t)v) << 5 | h);
        } // fsgl: the caller wrote it
        fvalid |= 1u << g;
    }
}
/* FPR g = the double in v: the FPR file (write-through) and the cache register. */
static void fst(int v, int g) {
    E(0xFD000000 | (fpr_at / 8 + (uint32_t)g) << 10 | ENV << 5 | (uint32_t)v);
    fcache_write(g, v, 0);
}
/* FPR g = the 64 bits in GPR x: the file and the cache register. */
static void fbits_store(int g, int x) {
    strx(x, ENV, fpr_at + 8u * g);
    fcache_write(g, x, 1);
}
/* GPR x = FPR g's 64 bits, from the cache register when it holds them as a double. */
static void fbits_load(int x, int g) {
    fnote(g, 1);
    if (fcache_active && fmap[g] >= 0 && (fvalid >> g & 1) && !(fsf >> g & 1))
        E(0x9E660000 | (uint32_t)fmap[g] << 5 | (uint32_t)x);
    else
        ldrx(x, ENV, fpr_at + 8u * g);
    if (dry)
        fcnt[g]++;
}
/* Bit-preserving FP moves stay in the FP register bank. Never convert an S-format cached NaN:
 * its canonical 64-bit payload lives in the write-through file. No FPSCR debt is consumed. */
static void fp_move(unsigned xo, int d, int b) {
    if (dry)
        fcnt[b]++, fcnt[d]++;
    fsgl = 1;
    fnote(b, 1);
    fsgl = 0;
    fnote(d, 0);
    int src = fcache_active && fmap[b] >= 0 && (fvalid >> b & 1) && !(fsf >> b & 1) ? fmap[b] : 0;
    /* A sign change must not overwrite a cached source when its destination is uncached. */
    int dst = fcache_active && fmap[d] >= 0 ? fmap[d] : (xo == 72 ? src : 1);
    if (!src)
        E(0xFD400000u | (fpr_at / 8 + (unsigned)b) << 10 | ENV << 5);
    if (xo == 72) {
        if (src != dst)
            E(0x1E604000u | (unsigned)src << 5 | (unsigned)dst);
    } else {
        E((xo == 40 ? 0x1E614000u : 0x1E60C000u) | (unsigned)src << 5 | (unsigned)dst);
        if (xo == 136)
            E(0x1E614000u | (unsigned)dst << 5 | (unsigned)dst);
    }
    E(0xFD000000u | (fpr_at / 8 + (unsigned)d) << 10 | ENV << 5 | (unsigned)dst);
    if (fcache_active && fmap[d] >= 0)
        fvalid |= 1u << d;
}
/* The exception vec at pc without leaving the VM, as ppc_exception (interp.c): SRR0 = pc, SRR1 = MSR & (0xFF77 | VEC) |
 * bits, the MSR keeps ME and IP, on to the vector (at 0xFFF00000 with IP). Outside the VM, with MSR.ILE or a pending
 * icbi list: exit why at pc (X_INTERP: the interpreter). Clobbers w16, w17, w30. */
static void exception(uint32_t pc, uint32_t vec, uint32_t bits, int why) {
    if (!(jsys == 2 || (jsys && vm_sc == 2)) || !jit_vm_buf || !vm_sc) {
        exit_why(pc, why);
        return;
    }
    ldrw(T0, ENV, OFF(icbi_n));
    uint32_t *s1 = cp;
    E(0x35000000 | T0);
    ldrw(T1, ENV, OFF(msr));
    uint32_t *s2 = cp;
    E(0x37000000 | 16u << 19 | T1); // ILE: the interpreter
    movw(T0, pc);
    strw(T0, ENV, OFF(spr) + 4u * SPR_SRR0);
    movw(T2, 0xFF77 | (jmsr & MSR_VEC));
    op3(ANDw, T2, T1, T2);
    if (bits)
        E(0x320F0000 | T2 << 5 | T2); // orr w30, w30, #0x20000 (the only bits: trap)
    strw(T2, ENV, OFF(spr) + 4u * SPR_SRR1);
    movw(T2, MSR_ME | MSR_IP);
    op3(ANDw, T1, T1, T2);
    strw(T1, ENV, OFF(msr));
    movw(T0, vec);
    uint32_t *b = cp;
    E(0x36000000 | 6u << 19 | T1);
    movw(T0, 0xFFF00000 | vec);
    fix(b, cp); // IP
    flush_cache_regs();
    jump_dyn();
    fix(s1, cp);
    fix(s2, cp);
    exit_why(pc, why);
}
static void unavail(uint32_t pc, int bit,
                    uint32_t vec) { // MSR bit clear (FP 13, VEC 25): "unavailable" (Tiger switches FP and VMX lazily)
    ldrw(T1, ENV, OFF(msr));
    uint32_t *b = cp;
    E(0x37000000 | (uint32_t)bit << 19 | T1); // tbnz w17, #bit: continue
    exception(pc, vec, 0, X_INTERP);
    fix(b, cp);
}
static void fp_check(uint32_t pc) { // MSR.FP=0 (machine): "FP unavailable"
    if (!jsys || (fp_hoist && fp_checked))
        return;
    fp_checked = 1;
    unavail(pc, 13, 0x800);
}
static void nan_bits(void) { // single NaN bits in w17 -> d0, payload kept (an SNaN stays signalling)
    logi(ANDi, ANDw, T2, T1, 0x7fffff);
    E(0xD3400000 | 35u << 16 | 34u << 10 | T2 << 5 | T2); // x30 = mantissa << 29
    E(0xB2400000 | 12u << 16 | 10u << 10 | T2 << 5 | T2);
    ubfm(T1, T1, 31, 31); // | 0x7FF0...; w17 = sign
    E(0xAA000000 | T1 << 16 | 63u << 10 | T2 << 5 | T1);
    E(0x9E670000 | T1 << 5); // x17 = x30 | sign << 63; fmov d0, x17
}
static void
fload(int sgl, int d,
      int ea) { // lfs/lfd: EA in register ea (not x17/x30) -> c->fpr[d]; lfs as sgl2dbl (an SNaN is not quieted)
    /* Guest memory only through GPR loads and stores: an MMIO data abort is emulated from its syndrome (ISV), which
     * SIMD&FP accesses do not have (hvf.c). lfs ends in d0 and fst stores it (and fills the FPR cache
     * from d0): no FP -> GPR move on its hot path; the Inf/NaN bits path moves x17 into d0. */
    if (!sgl) {
        if (zbase)
            E(0xF9400000 | ea << 5 | T1);
        else
            E(0xF8604800 | ea << 16 | (uint32_t)sm_base(ea, 8, 0, -1) << 5 | T1);
        E(0xDAC00C00 | T1 << 5 | T1);
        fbits_store(d, T1);
        return;
    }
    mem(1, 4, T1, (Addr){ea, 0});
    E(REVw | T1 << 5 | T1);
    uint32_t h = fcache_active && fsf >> d & 1 ? (uint32_t)fmap[d] : 0;
    E(0x1E270000 | T1 << 5 | h); // fmov s(h or 0), w17: the single's bits (the cache register in single format)
    /* Only a NaN needs the bits path (fcvt would quiet an SNaN); Inf converts exactly. fcmp s, s is unordered for a
     * NaN; an SNaN sets FPSR.IOC, which no reader trusts (every FPSR use clears it first, the interpreter too). */
    E(0x1E202000 | h << 16 | h << 5);
    uint32_t *bn = cp;
    E(0x54000000 | VS); // NaN: by bits
    E(0x1E22C000 | h << 5 | 0); // fcvt d0, s(h or 0)
    if (ncold < 64) { // out of line, after the block
        cold_nan[ncold].br = bn;
        cold_nan[ncold++].back = cp;
    } else {
        uint32_t *bd = cp;
        E(0x14000000);
        fix(bn, cp);
        nan_bits();
        b_at(bd, cp);
    }
    fsgl = 1;
    fst(0, d);
    fsgl = 0;
}
static void fstore(int sgl, int s, int ea) { // stfs/stfd: stfs per Book I (bits), denormalization included
    if (sgl && fcache_active && fsf >> s & 1) { // the single's bits
        fsgl = 1;
        uint32_t h = (uint32_t)fget(0, s);
        fsgl = 0;
        E(0x1E260000 | h << 5 | T1);
        E(REVw | T1 << 5 | T1);
        mem(0, 4, T1, (Addr){ea, 0});
        return;
    }
    fsgl = 1;
    fbits_load(T1, s);
    fsgl = 0; // the file is exact
    if (!sgl) {
        E(0xDAC00C00 | T1 << 5 | T1);
        if (zbase)
            E(0xF9000000 | ea << 5 | T1);
        else
            E(0xF8204800 | ea << 16 | (uint32_t)sm_base(ea, 8, 1, T1) << 5 | T1);
        return;
    }
    E(0xD3400000 | 52u << 16 | 62u << 10 | T1 << 5 | T2);
    E(0x7100001F | 896u << 10 | T2 << 5); // e = ubfx(52, 11); e > 896?
    uint32_t *b1 = cp;
    E(0x54000000 | HI);
    E(0xD3400000 | 63u << 16 | 62u << 10 | T1 << 5 | T2);
    uint32_t *b2 = cp;
    E(0xB4000000 | T2); // zero (apart from the sign)?
    /* 0 < |x| < 2^-126, as dbl2sgl: sign | (1.m >> (926 - e)) & 0x7FFFFF, signed zero for e < 874. d0 keeps the bits
     * (FP scratch, as in fload); ea may be x16, so only x17/x30. Doom 3 made 17.5k interpreter exits per 5 s here. */
    E(0x9E670000 | T1 << 5);
    E(0xD3400000 | 52u << 16 | 62u << 10 | T1 << 5 | T2); // fmov d0, x17; x30 = e
    E(0x51000000 | 926u << 10 | T2 << 5 | T2);
    E(0x4B0003E0 | T2 << 16 | T2); // x30 = 926 - e
    E(0x7100001F | 53u << 10 | T2 << 5);
    uint32_t *bz = cp;
    E(0x54000000 | CS); // >= 53: mantissa 0
    E(0xD3400000 | 51u << 10 | T1 << 5 | T1);
    E(0xB2400000 | 12u << 16 | T1 << 5 | T1); // x17 = 1.m (53 bits)
    E(0x9AC02400 | T2 << 16 | T1 << 5 | T1);
    logi(ANDi, ANDw, T1, T1, 0x7fffff); // >> (926 - e)
    uint32_t *bj = cp;
    E(0x14000000);
    fix(bz, cp);
    movw(T1, 0);
    b_at(bj, cp);
    E(0x9E660000 | 0u << 5 | T2);
    E(0xD3400000 | 63u << 16 | 63u << 10 | T2 << 5 | T2); // x30 = sign
    E(0x2A000000 | T2 << 16 | 31u << 10 | T1 << 5 | T1);
    uint32_t *bs = cp;
    E(0x14000000); // w17 |= sign << 31
    fix(b1, cp);
    fix(b2, cp);
    E(0xD3400000 | 29u << 16 | 58u << 10 | T1 << 5 | T2);
    E(0xD37EFC00 | T1 << 5 | T1); // x30 = bits 29..58; x17 = bits 62..63
    E(0x2A000000 | T1 << 16 | 30u << 10 | T2 << 5 | T1);
    b_at(bs, cp);
    E(REVw | T1 << 5 | T1);
    mem(0, 4, T1, (Addr){ea, 0});
}
// --- FP arithmetic: the fast path does what the interpreter does when there is no special case ---------------------------
// Special cases (a NaN input, invalid operation, divide by zero, overflow, underflow; for single precision an inexact
// intermediate double; FPSCR with enables or RN != 0) go to the interpreter with nothing changed. NI = 1 (non-IEEE mode, which Mac OS 9's
// sound code sets) is not one: the interpreter does not flush denormals either, so both give the IEEE result.
// Fast path: the host result (FPCR = 0: round to nearest, no flush-to-zero), FI = IXC, XX/FX, FPRF by class.
static uint32_t *fsl[24];
static int nfsl; // branches to the slow path of the current instruction
/* A cold block of the instruction being emitted: fp_done_kind places it beside the slow path, out of the hot path's
 * way. It returns its branch back to the instruction's end. */
static uint32_t *(*fp_cold)(void);
/* Emits the conditional branch br to the current instruction's slow path, which fp_done_kind places. */
static void fslow(uint32_t br) {
    if (nfsl == (int)(sizeof fsl / sizeof fsl[0]))
        abort();
    fsl[nfsl++] = cp;
    E(br);
}
/* PT_FP_DIRECTED (default; =0 off): an A-form operation or frsp whose own guard tests RN gets the directed-rounding
 * form (fp_directed) on its slow path instead of the exit to the interpreter. The hot path is unchanged: the RN test
 * is the guard's, once per block when hoisted. dir_in: the instruction; dir_rn: its guard was emitted. */
static uint32_t dir_in;
static int dir_sgl, dir_rn;
/* A block translated while FPSCR.RN != 0 (fp_rn_any, with PT_FP_DIRECTED): AudioToolbox's float-to-integer
 * converters run whole loops at RN = 3, where every operation of an ordinary block took the directed form and left
 * the block (33.6 ns an operation, Antiochus rounded_chain). Such a block has no hoisted guard and no lazy status;
 * fp_fast and fp_fma_fast (fp_rn_inline) round in every mode themselves: the nearest result and its exact error give
 * the directed one (fp_rn_adjust), without FPCR or FPSR. The block stays right for any RN at run time; blocks
 * translated at RN = 0 are as before. */
static int fp_rn_any, fp_rn_inline;
static uint64_t st_rn_blocks; // PT_STATS: blocks translated with fp_rn_any
static void fp_directed(uint32_t in, uint32_t pc, int sgl);
/* Loads FPSCR into w16; once a block (when hoisted) enables or RN != 0 go to the slow path, the directed form's way
 * in. */
static void fp_guard(void) {
    ldrw(T0, ENV, OFF(fpscr));
    if (!fp_hoist ||
        !fp_guarded) { /* enables (0xf8) and RN (0x03) zero; NI (0x04) passes: the interpreter's results ignore it too */
        uint32_t f;
        dir_rn = 1;
        bm32(0xf8, &f);
        E(ANDSi | f | T0 << 5 | ZR);
        fslow(0x54000000 | NE);
        if (!(fp_rn_any && fp_rn_inline)) {
            bm32(0x3, &f);
            E(ANDSi | f | T0 << 5 | ZR);
            fslow(0x54000000 | NE);
        }
        fp_guarded = 1;
    }
}
static void fpsr_zero(void) {
    E(0xD51B4420 | ZR);
} // msr fpsr, xzr
static void fpsr_ok(void) {
    uint32_t f;
    E(0xD53B4420 | T1);
    bm32(0xf, &f);
    E(ANDSi | f | T1 << 5 | ZR);
    fslow(0x54000000 | NE);
} // IOC DZC OFC UFC
static uint32_t *fp_slow_at;
static void fp_done_kind(uint32_t pc, int fprf, int sgl, int v,
                         int normal) { // normal: the result is zero or normal (not Inf, not denormal)
    ubfm(T1, T1, 4, 5);
    logi(ANDi, ANDw, T0, T0, ~(fprf ? 0x7F000u : 0x60000u)); // FR, FI, FPRF: recomputed
    E(ORRw | T1 << 16 | 17u << 10 | T0 << 5 | T0); // FI = IXC (bit 4), FR = bit 5
    uint32_t *nx = cp;
    E(0x34000000 | T1);
    uint32_t *hx = cp;
    E(0x37000000 | 25u << 19 | T0);
    logi(ORRi, ORRw, T0, T0, 0x80000000u);
    fix(hx, cp);
    logi(ORRi, ORRw, T0, T0, 0x02000000u);
    fix(nx, cp); // XX; FX if XX is new
    if (fprf) { // class: C|FPCC
        E(0x9E660000 | (uint32_t)v << 5 | T2);
        E(0xD37FF800 | T2 << 5 | T1); // x30 = bits; x17 = x30 << 1
        uint32_t *nz = cp;
        E(0xB5000000 | T1);
        movw(T1, 0x02);
        uint32_t *s0 = cp;
        E(0xB6F80000 | T2);
        movw(T1, 0x12);
        uint32_t *d0 = cp;
        E(0x14000000); // ±0
        fix(nz, cp);
        uint32_t *s1 = NULL, *d1 = NULL, *dn = NULL;
        if (!normal) {
            E(0xD374F800 | T2 << 5 | T1);
            E(0x7100001F | 0x7FFu << 10 | T1 << 5);
            uint32_t *ni = cp;
            E(0x54000000 | NE);
            E(0xD3400000 | 52u << 16 | 51u << 10 | T2 << 5 | T1); // lsl x17, x30, #12: the fraction
            uint32_t *inf = cp;
            E(0xB4000000 | T1);
            movw(T1, 0x11); // a NaN (fp_nan_in, fp_invalid)
            dn = cp;
            E(0x14000000);
            fix(inf, cp);
            movw(T1, 0x05);
            s1 = cp;
            E(0xB6F80000 | T2);
            movw(T1, 0x09);
            d1 = cp;
            E(0x14000000);
            fix(ni, cp);
            E(0x7100001F | (sgl ? 897u : 1u) << 10 | T1 << 5);
            movw(T1, 0x04);
            uint32_t *nn = cp;
            E(0x54000000 | CS);
            movw(T1, 0x14);
            fix(nn, cp);
        } else
            movw(T1, 0x04);
        uint32_t *s2 = cp;
        E(0xB6F80000 | T2);
        E(0x11001000 | T1 << 5 | T1);
        fix(s0, cp);
        if (s1)
            fix(s1, cp);
        fix(s2, cp);
        b_at(d0, cp);
        if (d1)
            b_at(d1, cp);
        if (dn)
            b_at(dn, cp);
        E(ORRw | T1 << 16 | 12u << 10 | T0 << 5 | T0);
    }
    strw(T0, ENV, OFF(fpscr));
    if (fprf && fp_lazy_enabled)
        E(0x79000000u | (OFF(fs_kind) / 2) << 10 | ENV << 5 | ZR); // strh wzr: FR FI FPRF stored, nothing owed
    fp_slow_at = NULL;
    if (!nfsl && !fp_cold)
        return;
    uint32_t *over = cp, *back = NULL;
    E(0x14000000);
    if (fp_cold) {
        back = fp_cold();
        fp_cold = NULL;
    }
    fp_slow_at = cp; // the slow path's way in, for out-of-line code emitted after this (fp_tiny_mul)
    for (int i = 0; i < nfsl; i++)
        fix(fsl[i], cp);
    uint32_t din = dir_rn && fp_directed_enabled ? dir_in : 0;
    dir_in = 0;
    dir_rn = 0;
    if (owe_gen)
        b_to(settle_fail);
    else if (din) {
        int n = nfsl;
        fp_directed(din, pc, dir_sgl); // its own slow path is the exit to the interpreter
        nfsl = n;
    } else
        exit_why(pc, X_INTERP);
    b_at(over, cp);
    if (back)
        b_at(back, cp);
}
/* fp_done_kind for a result of any class. */
static void fp_done(uint32_t pc, int fprf, int sgl, int v) {
    fp_done_kind(pc, fprf, sgl, v, 0);
}
/* FPSCR.FR (the rounding incremented |result|) as bit 5 of w17 next to FI (bit 4); fp_done_kind stores both. RN only
 * (fp_guard). PT_FP_FR=0 (fp_fr_on = 0, as in interp.c) emits none of it: FR = 0. Computed for every op: skipping it
 * when the next op rewrites FR is unsound, since that op's bailouts and the lazy bailout exit are points where an
 * interrupt can see the state (tests/fpscr-lazy-jit.c). */
extern int fp_fr_on;
static void fr_sign(int sgl, int err, int r,
                    int b) { /* exact error err = exact - r (b >= 0: err / b): FR = FI and sign(err) != sign(r) */
    if (!fp_fr_on)
        return;
    E(0x2E201C00 | (uint32_t)r << 16 | (uint32_t)err << 5 | 7); // eor v7.8b, verr.8b, vr.8b
    if (b >= 0)
        E(0x2E201C00 | (uint32_t)b << 16 | 7u << 5 | 7); // division: ^ sign(b)
    if (sgl) {
        E(0x1E260000 | 7u << 5 | T2);
        ubfm(T2, T2, 31, 31);
    } // w30 = sign bit of s7
    else {
        E(0x9E660000 | 7u << 5 | T2);
        E(0xD37FFC00 | T2 << 5 | T2);
    } // x30 = sign bit of d7
    E(0x0A400000 | T1 << 16 | 4u << 10 | T2 << 5 | T2); // and w30, w30, w17, lsr #4 (FI)
    E(ORRw | T2 << 16 | 5u << 10 | T1 << 5 | T1); // orr w17, w17, w30, lsl #5
}
static void
fr_conv(int src) { /* s3 = RN-single(d<src>), d<src> exact or rounded on the same side: FR = |s3| > |d<src>| */
    if (!fp_fr_on)
        return;
    E(0x1E22C000 | 3u << 5 | 7);
    E(0x1E60C000 | (uint32_t)src << 5 | 6);
    E(0x1E60C000 | 7u << 5 | 7); // d7 = |double(s3)|, d6 = |src|
    E(0x1E602000 | 6u << 16 | 7u << 5);
    cset(T2, GT);
    E(ORRw | T2 << 16 | 5u << 10 | T1 << 5 | T1);
}
static void
fcvt_s3(void) { /* s3 = single(d3); with FR on d6 keeps d3 for fr_conv(6): writing s3 clears the rest of v3 */
    if (fp_fr_on)
        E(0x1E604000 | 3u << 5 | 6);
    E(0x1E624000 | 3u << 5 | 3);
}
static void fr_inexact_slow(void) {
    if (fp_fr_on)
        fslow(0x37000000 | 4u << 19 | T1);
} /* FPSR path without an error term */
// fadd fsub fmul fdiv (and the single forms) without FPSR: msr/mrs FPSR serialize the core (~12 ns per operation,
// measured). Inexactness (FI) comes from the exact error: TwoSum for addition, fma for multiply (a*b - p) and divide
// (a - q*b). Special results (Inf/NaN; for multiply and divide also denormals and exponents below lo, where the error is
// not representable) go to the interpreter; a zero from a zero factor or dividend is exact and stays here (x*0 is
// common in games). fp_guard guarantees RN = 0 and disabled exceptions. PT_FP_OLD=1: the FPSR path (for A/B comparison).
static int fp_old;
/* PT_FP_MIXED=1 (in Doom's loading stalls, fadds with a non-single operand left the JIT ~10000 times a second):
 * fadds/fsubs/fmuls/fdivs with a non-single input whose double result is inexact: the exact result is no single, so
 * FI = 1, and rounding the double result to single gives the correctly rounded single unless that double is a single
 * midpoint (a midpoint strictly between the exact result and its nearest double would be a nearer double) -- only
 * then the interpreter. Tiny results (to the lowest normal binade: UX is tiny before rounding) and huge ones:
 * interpreter. */
static int fp_mixed;
static void fexp(int sgl, int v,
                 int lo) { // exponent of s<v>/d<v> in w17: Inf/NaN and (with lo) an exponent < lo go to the interpreter
    if (sgl) {
        E(0x1E260000 | (uint32_t)v << 5 | T2);
        ubfm(T1, T2, 23, 30);
        E(0x7100001F | 0xffu << 10 | T1 << 5);
    } else {
        E(0x9E660000 | (uint32_t)v << 5 | T2);
        E(0xD3400000 | 52u << 16 | 62u << 10 | T2 << 5 | T1);
        E(0x7100001F | 0x7ffu << 10 | T1 << 5);
    }
    fslow(0x54000000 | EQ);
    if (lo) {
        E(0x7100001F | (uint32_t)lo << 10 | T1 << 5);
        fslow(0x54000000 | CC);
    }
}
/* fma_inf for a quotient (fp_fast sets it around its call): an infinite result of finite operands with a zero divisor
 * (in[1], as a double) is exact - ZX, and FX when ZX is new, in w16 (the FPSCR that fp_done_kind stores); FI and FR
 * zero like the Inf-from-Inf case. Otherwise it is an overflow: the interpreter. UT2004 divides by zero 158 thousand
 * times a run (1.0 / 0.0 in fdivs). */
static int fma_inf_quotient;
static void fma_inf(int sgl, uint32_t v, const uint32_t *in, int n, uint32_t **inf, uint32_t **nan);
/* w16 (FPSCR) |= exception bit b and VX; FX when b is new. Enables are zero here (fp_guard), so FEX stays 0. */
static void fp_raise_vx(unsigned b) {
    uint32_t *had = cp;
    E(0x37000000 | b << 19 | T0); // tbnz w16, #b
    logi(ORRi, ORRw, T0, T0, 0x80000000u); // FX
    fix(had, cp);
    logi(ORRi, ORRw, T0, T0, 1u << b);
    logi(ORRi, ORRw, T0, T0, 0x20000000u); // VX
}
/* A NaN operand, as interp.c's fp_exec: the first NaN in the PowerPC order (A, B, C) of the operands taken part,
 * quieted (single: the 29 low fraction bits dropped), VXSNAN when any of them is signalling, FR = FI = 0
 * (w17 = 0 for fp_done_kind, which gives FPRF 0x11), d3 = the result. h[] are the operands' double registers (their
 * NaN-ness), r[] their FPRs: the bits come from the FPR file - a register cached as a single has lost a signalling
 * NaN's kind (as fctiw_sat). Xbench's FP Basic, Cinebench and MacBench's FP test (whose pi/180 is 0) feed NaNs. */
static void fp_nan_in(const uint32_t *h, const int *r, int n, int sgl) {
    for (int i = n - 1; i >= 0; i--) { // the first one last
        E(0x1E602000 | h[i] << 16 | h[i] << 5); // fcmp, itself
        uint32_t *num = cp;
        E(0x54000000 | VC);
        ldrx(T1, ENV, fpr_at + 8u * (uint32_t)r[i]);
        uint32_t *quiet = cp;
        E(0xB7000000 | 19u << 19 | T1); // tbnz x17, #51
        fp_raise_vx(24); // VXSNAN
        fix(quiet, cp);
        E(0xB24D0000 | T1 << 5 | T2); // orr x30, x17, #1 << 51
        fix(num, cp);
    }
    if (sgl)
        E(0x92638800 | T2 << 5 | T2); // and x30, x30, #~0x1fffffff
    E(0x9E670000 | T2 << 5 | 3); // fmov d3, x30
    movw(T1, 0);
}
/* An invalid operation (a NaN result of operands that are no NaN): exception bit b (VXISI, VXIMZ, VXZDZ or VXIDI,
 * from the operation), d3 = the default QNaN, not negated (fnmadd/fnmsub), FR = FI = 0. */
static void fp_invalid(unsigned b) {
    fp_raise_vx(b);
    E(0xD2EFFF00 | T2); // movz x30, #0x7ff8, lsl #48
    E(0x9E670000 | T2 << 5 | 3);
    movw(T1, 0);
}
static void fop(int xo5, uint32_t ty, uint32_t a, uint32_t c, uint32_t b,
                uint32_t d) { // A-form xo5: d = a op c; a*c + b (odd), a*c - b
    static const uint32_t OP[32] = {
            [18] = 0x1E201800, [20] = 0x1E203800, [21] = 0x1E202800, [25] = 0x1E200800}; // fdiv fsub fadd fmul
    E((xo5 < 28 ? OP[xo5] : (xo5 & 1 ? 0x1F000000u : 0x1F208000u) | b << 10) | ty | c << 16 | a << 5 | d);
}
/* fadd/fsub/fmul/fdiv(s) without special cases: the host operation plus FPSCR bookkeeping (FI, FX/XX, FPRF); NaN
 * inputs and invalid operations stay (fp_nan_in, fp_invalid); exceptions, enabled traps and non-nearest rounding
 * branch to the interpreter. */
/* fp_rn_any: the result r3 (single when ty = 0) rounded to nearest, w17 = FI | FR << 1 (bit 4), w16 = FPSCR. For
 * RN = 1..3 it becomes the directed result. With the exact error's sign m (exact < r; err, for a quotient err ^ b)
 * and r's sign s: RZ moves when m != s, RU when m = 0, RD when m = 1 - always to the neighbour toward the exact
 * value, which is one step of |r| up when m = s and down otherwise, and FR flips (up: |r| > |exact|; down: below).
 * An exact zero sum (and FMA) is -0 under RN = 3 unless both terms are +0 (IEEE 754 6.3): the same operation on the
 * negated terms, negated. r is no zero, denormal or tiny here (those take the tiny and zero paths); a step up into
 * Inf (overflow, OX) goes to the slow path. err and rv (r, or r as a double) have one type: double unless errs.
 * G5: the 970 has the same RN modes and rules; a 970 backend that keeps this error-based rounding needs no FPCR. */
static void fp_rn_adjust(int xo5, uint32_t ty, uint32_t a, uint32_t c, uint32_t b, uint32_t err, uint32_t rv,
                         int errs, int divb) {
    uint32_t f, *out[5], *down[2];
    int no = 0, sgl = !ty;
    bm32(3, &f);
    E(ANDSi | f | T0 << 5 | ZR);
    out[no++] = cp;
    E(0x54000000 | EQ); // RN = 0: as computed
    if (xo5 != 25 && xo5 != 18) {
        E(0x1E202008 | ty | 3u << 5); // fcmp r3, #0
        uint32_t *nz = cp, *n0, *n1;
        E(0x54000000 | NE);
        n0 = cp;
        E(0x36000000 | T0); // tbz w16, #0
        n1 = cp;
        E(0x36000000 | 1u << 19 | T0); // tbz w16, #1: not RN = 3
        E(0x1E214000 | ty | a << 5 | 19);
        E(0x1E214000 | ty | (xo5 >= 28 ? b : c) << 5 | 21); // -a, and -b (FMA) or -c (the sum's second term)
        if (xo5 >= 28)
            fop(xo5, ty, 19, c, 21, 3);
        else
            fop(xo5, ty, 19, 21, 0, 3);
        E(0x1E214000 | ty | 3u << 5 | 3);
        fix(nz, cp);
        fix(n0, cp);
        fix(n1, cp);
    }
    out[no++] = cp;
    E(0x36000000 | 4u << 19 | T1); // tbz w17, #4: exact
    if (divb >= 0)
        E(0x2E201C00 | (uint32_t)divb << 16 | err << 5 | 7); // v7 = err ^ b
    else
        E(0x0EA01C00 | err << 16 | err << 5 | 7); // v7 = err
    uint32_t fmovv = errs ? 0x1E260000u : 0x9E660000u, sb = errs ? 0x36F80000u : 0xB6F80000u; // fmov w/x30; tbz #sign
    uint32_t *ud = cp;
    E(0x37000000 | 1u << 19 | T0); // tbnz w16, #1: RU or RD
    E(0x2E201C00 | rv << 16 | 7u << 5 | 7); // RZ: m ^ s
    E(fmovv | 7u << 5 | T2);
    out[no++] = cp;
    E(sb | T2); // m = s: |exact| > |r|, RZ keeps r
    down[0] = cp;
    E(0x14000000);
    fix(ud, cp);
    E(fmovv | 7u << 5 | T2);
    E((errs ? 0x4A000000u | 31u << 10 : 0xCA000000u | 63u << 10) | T0 << 16 | T2 << 5 | T2); // m ^ RN bit 0
    out[no++] = cp;
    E((sb | 0x01000000u) | T2); // tbnz: RU with exact below r, RD with exact above: r stays
    E(0x2E201C00 | rv << 16 | 7u << 5 | 7);
    E(fmovv | 7u << 5 | T2);
    down[1] = cp;
    E((sb | 0x01000000u) | T2); // m != s: down
    if (sgl) { // up: |r| + one step
        E(0x1E260000 | 3u << 5 | T2);
        E(0x11000400 | T2 << 5 | T2);
        E(0x1E270000 | T2 << 5 | 3);
        ubfm(T2, T2, 23, 30);
        E(0x7100001F | 0xffu << 10 | T2 << 5);
    } else {
        E(0x9E660000 | 3u << 5 | T2);
        E(0x91000400 | T2 << 5 | T2);
        E(0x9E670000 | T2 << 5 | 3);
        E(0xD3400000 | 52u << 16 | 62u << 10 | T2 << 5 | T2);
        E(0xF100001F | 0x7ffu << 10 | T2 << 5);
    }
    fslow(0x54000000 | EQ); // into Inf: overflow
    if (fp_fr_on)
        logi(ORRi, ORRw, T1, T1, 0x20);
    out[no++] = cp;
    E(0x14000000);
    fix(down[1], cp);
    b_at(down[0], cp);
    if (sgl) { // down: |r| - one step (r is normal and not the least normal here)
        E(0x1E260000 | 3u << 5 | T2);
        E(0x51000400 | T2 << 5 | T2);
        E(0x1E270000 | T2 << 5 | 3);
    } else {
        E(0x9E660000 | 3u << 5 | T2);
        E(0xD1000400 | T2 << 5 | T2);
        E(0x9E670000 | T2 << 5 | 3);
    }
    if (fp_fr_on)
        logi(ANDi, ANDw, T1, T1, ~0x20u);
    for (int i = 0; i < no; i++)
        if ((*out[i] & 0xFC000000u) == 0x14000000u)
            b_at(out[i], cp);
        else
            fix(out[i], cp);
}
/* Single-precision results of fmuls, fdivs and the fmadds family below the error-free transforms' range (a nonzero
 * result under 2^-95, a zero from nonzero operands, a tiny dividend): status from an exact double computation instead
 * of the interpreter. The hardware single operation has rounded the result once (FPCR = 0: no flush, so a denormal or
 * a zero comes out as IEEE and PPC have it); the exact value is a double here (a product of singles), a double pair
 * (s + e, fp_fma_fast) or a double with an exact remainder (a - q*b). FI = inexact, FR = |rounded| > |exact|; UX
 * (UE = 0, fp_guard) = tiny before rounding (PPC, Book I: |exact| < 2^-126) and inexact, FX when UX is new. On entry
 * s3 holds the result (fmadds: computed here from s4..s6), w16 the FPSCR; out w17 = FI | FR << 1 at bit 4, then to
 * conv (fp_done_kind classes a denormal result for FPRF). Audio filters and reverbs decaying in silence run through
 * this band on every multiply; a G4 FPU handles it in hardware, the interpreter took ~130 ns an operation.
 * G5: the 970's FPU has the same single-precision rules (and also fsqrts and fres to full precision), so a 970 backend
 * can take this as it is. */
static void fp_tiny_status(int xo5, uint32_t a, uint32_t c, uint32_t b, const uint32_t *conv) {
    uint32_t DSUB = 0x1E603800, DADD = 0x1E602800, *yes = NULL, *no[4];
    int nn = 0;
    if (fp_rn_any) { // rounded to nearest by the hardware: RN != 0 is the slow path's
        uint32_t f;
        bm32(3, &f);
        E(ANDSi | f | T0 << 5 | ZR);
        fslow(0x54000000 | NE);
    }
    if (xo5 >= 28) { // s = d18, e = d23 (fp_fma_fast); a, c, b: the single inputs
        E((xo5 & 1 ? 0x1f000000u : 0x1f208000u) | c << 16 | b << 10 | a << 5 | 3); // s3 = a*c +- b, one rounding
        E(0x1E22C000 | 3u << 5 | 24); // d24 = double(s3)
        E(0x1E602000 | 18u << 16 | 24u << 5);
        cset(T1, NE);
        E(0x1E602008 | 23u << 5);
        cset(T2, NE);
        E(ORRw | T2 << 16 | T1 << 5 | T1); // FI: s3 != s, or e != 0 (then s + e is no double, so no single)
        ubfm(T1, T1, 28, 27);
        if (fp_fr_on) { // exact - s3 = (s - s3) + e, as the ordinary path
            E(DSUB | 24u << 16 | 18u << 5 | 20);
            E(DADD | 23u << 16 | 20u << 5 | 20);
            fr_sign(0, 20, 24, -1);
        }
        E(0x1E60C000 | 18u << 5 | 19); // |s|
    } else {
        E(0x1E22C000 | a << 5 | 16);
        E(0x1E22C000 | c << 5 | 17);
        E(0x1E22C000 | 3u << 5 | 18); // d16 = a, d17 = b (the divisor or the second factor), d18 = double(s3)
        if (xo5 == 25) {
            E(0x1E600800 | 17u << 16 | 16u << 5 | 19); // p = a*b: exact (24 + 24 bits)
            E(0x1E602000 | 19u << 16 | 18u << 5);
            cset(T1, NE);
            ubfm(T1, T1, 28, 27); // FI = s3 != p
            if (fp_fr_on) {
                E(DSUB | 18u << 16 | 19u << 5 | 20); // p - s3, exact
                fr_sign(0, 20, 18, -1);
            }
            E(0x1E60C000 | 19u << 5 | 19); // |p|: tiny exactly when below 2^-126
        } else {
            E(DSUB | 17u << 16 | 17u << 5 | 20);
            E(0x1E602000 | 20u << 16 | 20u << 5); // b - b: a NaN for an infinite divisor
            uint32_t *finite = cp;
            E(0x54000000 | VC);
            movw(T1, 0);
            b_to(conv); // a / Inf = 0 exactly: FI = FR = 0, no UX
            fix(finite, cp);
            E(0x1F408000 | 17u << 16 | 16u << 10 | 18u << 5 | 19); // r = a - q*b: exact (q*b has 48 bits)
            E(0x1E602008 | 19u << 5);
            cset(T1, NE);
            ubfm(T1, T1, 28, 27); // FI = r != 0
            fr_sign(0, 19, 18, 17); // exact - q = r / b
            E(0x1E60C000 | 18u << 5 | 19); // |q|; at 2^-126 the remainder decides
        }
    }
    E(0xD2E70200 | T2);
    E(0x9E670000 | T2 << 5 | 21); // d21 = 2^-126
    E(0x1E602000 | 21u << 16 | 19u << 5);
    if (xo5 == 25) {
        no[nn++] = cp;
        E(0x54000000 | GE); // |p| >= 2^-126: not tiny
    } else {
        yes = cp;
        E(0x54000000 | LT);
        no[nn++] = cp;
        E(0x54000000 | GT);
        /* |rounded| = 2^-126: tiny when the exact value lies below it - the error has the other sign: e against s
         * (FMA), r / b against q (divide) */
        E(0x1E602008 | (xo5 >= 28 ? 23u : 19u) << 5);
        no[nn++] = cp;
        E(0x54000000 | EQ);
        if (xo5 >= 28)
            E(0x2E201C00 | 18u << 16 | 23u << 5 | 21); // eor v21.8b, v23.8b (e), v18.8b (s)
        else {
            E(0x2E201C00 | 17u << 16 | 19u << 5 | 21);
            E(0x2E201C00 | 18u << 16 | 21u << 5 | 21); // r ^ b ^ q
        }
        E(0x9E660000 | 21u << 5 | T2);
        no[nn++] = cp;
        E(0xB6F80000 | T2); // tbz x30, #63: the same sign
        fix(yes, cp);
    }
    uint32_t *exact = cp;
    E(0x36000000 | 4u << 19 | T1); // tbz w17, #4: exact, no UX
    uint32_t *had = cp;
    E(0x37000000 | 27u << 19 | T0); // tbnz w16, #27: UX already set
    logi(ORRi, ORRw, T0, T0, 0x80000000u); // FX
    fix(had, cp);
    logi(ORRi, ORRw, T0, T0, 0x08000000u); // UX
    fix(exact, cp);
    for (int i = 0; i < nn; i++)
        fix(no[i], cp);
    b_to(conv);
}
/* fmul (double) with a result below 2^-959 from nonzero factors - denormals, zeros, the lowest normals - where the
 * error a*c - r is no double: d3 = r is the host's (correctly rounded to the denormal grid: FPCR.FZ = 0); FI, FR and UX
 * come from the product scaled by 2^512 (both factors by 2^256: exact, and no overflow, since their exponents sum
 * below -959), p' + e' = a'*c' exactly, against r' = r * 2^512 (exact): exact - r = ((p' - r') + e') / 2^512, where
 * p' - r' is exact and outweighs e' unless zero. Tiny before rounding: |p'| < 2^-510, or = 2^-510 with e' below it.
 * w17 = FI | FR (bits 4, 5) as fp_fast's ordinary path, UX in w16; a product below 2^-1471 (p' tiny): the
 * interpreter. MathLib's exp and pow in Mac OS 9 (MacBench's FP test: 750 thousand exits per 5 s), audio decays. */
static void fp_tiny_mul(uint32_t a, uint32_t c) {
    E(0xD2E9FE00 | T2); // movz x30, #0x4ff0, lsl #48: 2^256
    E(0x9E670000 | T2 << 5 | 16);
    E(0x1E600800 | 16u << 16 | a << 5 | 17); // a'
    E(0x1E600800 | 16u << 16 | c << 5 | 18); // c'
    E(0x1E600800 | 18u << 16 | 17u << 5 | 19); // p'
    E(0x9E660000 | 19u << 5 | T2);
    E(0xD3400000 | 52u << 16 | 62u << 10 | T2 << 5 | T1);
    E(0x7100001F | 64u << 10 | T1 << 5); // p' at least 2^-959, or the slow path (emitted before this code)
    if (!fp_slow_at)
        abort(); // fp_fast always has slow branches (fma_inf: overflow)
    E(0x54000000 | CC);
    fix(cp - 1, fp_slow_at);
    E(0x1F208000 | 1u << 22 | 18u << 16 | 19u << 10 | 17u << 5 | 20); // e' = a'*c' - p'
    E(0xD2EBFE00 | T2); // 2^512
    E(0x9E670000 | T2 << 5 | 21);
    E(0x1E600800 | 21u << 16 | 3u << 5 | 22); // r'
    E(0x1E603800 | 22u << 16 | 19u << 5 | 23); // p' - r'
    E(0x1E602800 | 20u << 16 | 23u << 5 | 23); // + e'
    E(0x1E602008 | 23u << 5);
    cset(T1, NE);
    ubfm(T1, T1, 28, 27); // FI -> bit 4
    fr_sign(0, 23, 3, -1);
    E(0x1E60C000 | 19u << 5 | 24); // |p'|
    E(0xD2E40200 | T2); // 2^-510
    E(0x9E670000 | T2 << 5 | 21);
    E(0x1E602000 | 21u << 16 | 24u << 5);
    uint32_t *tiny = cp;
    E(0x54000000 | LT);
    uint32_t *no[3];
    no[0] = cp;
    E(0x54000000 | GT);
    E(0x1E602008 | 20u << 5);
    no[1] = cp;
    E(0x54000000 | EQ); // exactly 2^-510: not tiny
    E(0x2E201C00 | 19u << 16 | 20u << 5 | 21); // e' ^ p'
    E(0x9E660000 | 21u << 5 | T2);
    no[2] = cp;
    E(0xB6F80000 | T2); // the same sign: above
    fix(tiny, cp);
    uint32_t *exact = cp;
    E(0x36000000 | 4u << 19 | T1); // tbz w17, #4: exact, no UX
    uint32_t *had = cp;
    E(0x37000000 | 27u << 19 | T0);
    logi(ORRi, ORRw, T0, T0, 0x80000000u); // FX
    fix(had, cp);
    logi(ORRi, ORRw, T0, T0, 0x08000000u); // UX
    fix(exact, cp);
    for (int i = 0; i < 3; i++)
        fix(no[i], cp);
}
static int fp_fast(uint32_t in, uint32_t pc, int sgl) {
    int xo5 = in >> 1 & 31, d = in >> 21 & 31, a = in >> 16 & 31, b = xo5 == 25 ? in >> 6 & 31 : in >> 11 & 31;
    uint32_t ty = sgl ? 0 : 1u << 22, x = 0, y = 1, *nd[2],
             *over = NULL; // type: single / double; inputs d0, d1 or s4, s5
    fp_check(pc);
    nfsl = 0;
    fp_rn_inline = 1;
    fp_guard();
    fp_rn_inline = 0;
    if (sgl) {
        fld(0, a);
        fld(1, b);
    } else {
        x = (uint32_t)fget(0, a);
        y = (uint32_t)fget(1, b);
    }
    const uint32_t hin[2] = {x, y}; // the double inputs (sgl: d0, d1)
    E(0x1E602000 | y << 16 | x << 5);
    uint32_t *nan_in = cp;
    E(0x54000000 | VS); // a NaN input: fp_nan_in, after the hot path
    if (sgl) { // inputs exactly representable as single: one rounding, directly in single
        for (uint32_t r = 0; r < 2; r++) {
            E(0x1E624000 | r << 5 | (4 + r));
            E(0x1E22C000 | (4 + r) << 5 | 7);
            E(0x1E602000 | r << 16 | 7u << 5);
            nd[r] = cp;
            E(0x54000000 | NE);
        }
        x = 4;
        y = 5;
    }
    int lo = xo5 == 18 || xo5 == 25 ? (sgl ? 32 : 64) : 0;
    uint32_t *tj[4], *dtiny[2];
    int ntj = 0, ndt = 0; // single: the tiny cases, to fp_tiny_status; double multiply: fp_tiny_mul (else interpreter)
    int dmul = !sgl && xo5 == 25 && !fp_rn_any;
    fop(xo5, ty, x, y, 0, 3); // r3 = a op b
    uint32_t *zok = NULL, *inf, *invalid, din[2] = {sgl ? 0 : x, sgl ? 1 : y};
    fma_inf_quotient = xo5 == 18;
    fma_inf(sgl, 3, din, 2, &inf, &invalid); // overflow: interpreter; Inf from Inf: exact; x / 0: exact, ZX
    fma_inf_quotient = 0;
    if (lo) { // multiply, divide: an exponent < lo only for an exact zero from a zero
        E(0x7100001F | (uint32_t)lo << 10 | T1 << 5);
        uint32_t *big = cp;
        E(0x54000000 | CS); // factor/dividend
        if (sgl) {
            E(0x53000000 | 31u << 16 | 30u << 10 | T2 << 5 | T2);
            tj[ntj++] = cp;
            E(0x35000000 | T2); // not zero (denormal, tiny)
        } else {
            E(0xD37FF800 | T2 << 5 | T2); // without the sign
            if (dmul) {
                dtiny[ndt++] = cp;
                E(0xB5000000 | T2);
            } else
                fslow(0xB5000000 | T2);
        }
        E(0x1E202008 | ty | x << 5); // fcmp a, #0
        if (xo5 == 25) {
            uint32_t *az = cp;
            E(0x54000000 | EQ);
            E(0x1E202008 | ty | y << 5);
            if (sgl || dmul) {
                *(sgl ? &tj[ntj++] : &dtiny[ndt++]) = cp;
                E(0x54000000 | NE); // a zero from nonzero factors: underflow
            } else
                fslow(0x54000000 | NE);
            fix(az, cp);
        } else if (sgl) {
            tj[ntj++] = cp;
            E(0x54000000 | NE);
        } else
            fslow(0x54000000 | NE); // 0/b, a*0, 0*b are exact: FI = 0
        movw(T1, 0);
        zok = cp;
        E(0x14000000);
        fix(big, cp);
        if (xo5 == 18 && sgl) { // a tiny dividend: a - q*b in single may not be exact
            fexp(sgl, (int)x, 0);
            E(0x7100001F | (uint32_t)lo << 10 | T1 << 5);
            tj[ntj++] = cp;
            E(0x54000000 | CC);
        } else if (xo5 == 18)
            fexp(sgl, (int)x, lo); // for divide, the dividend too
    }
    if (xo5 == 25)
        E(0x1F208000 | ty | y << 16 | 3u << 10 | x << 5 | 6); // e = a*b - p    (fnmsub)
    else if (xo5 == 18)
        E(0x1F008000 | ty | y << 16 | x << 10 | 3u << 5 | 6); // e = a - q*b (fmsub)
    else { // TwoSum(a, ±b), bb = s - a, aa = s - bb
        uint32_t ADD = 0x1E202800 | ty, SUB = 0x1E203800 | ty;
        E(SUB | x << 16 | 3u << 5 | 6);
        E(SUB | 6u << 16 | 3u << 5 | 7);
        E((xo5 == 21 ? SUB : ADD) | 6u << 16 | y << 5 | 2); // fadd: db = b - bb; fsub: b + bb = -db
        E(SUB | 7u << 16 | x << 5 | 7); // da = a - aa
        E((xo5 == 21 ? ADD : SUB) | 2u << 16 | 7u << 5 | 6); // e = da + db
    }
    E(0x1E202008 | ty | 6u << 5);
    fslow(0x54000000 | VS); // e is a NaN: TwoSum overflowed (s - a near the format's maximum; dfuzz 8/4155: fadds RZ)
    cset(T1, NE);
    ubfm(T1, T1, 28, 27); // FI = (e != 0) -> bit 4, like IXC for fp_done
    fr_sign(sgl, 6, 3, xo5 == 18 ? (int)y : -1); // add: s + e, mul: p + e, div: q + e / b
    uint32_t *fi_done = cp;
    if (zok)
        b_at(zok, cp);
    b_at(inf, cp);
    if (fp_rn_any)
        fp_rn_adjust(xo5, ty, x, y, 0, 6, 3, sgl, xo5 == 18 ? (int)y : -1);
    if (sgl) {
        uint32_t *conv = cp;
        E(0x1E22C000 | 3u << 5 | 3);
        over = cp;
        E(0x14000000); // fcvt d3, s3
        if (ntj) { // out of the way of both paths, back to conv
            for (int i = 0; i < ntj; i++)
                fix(tj[i], cp);
            fp_tiny_status(xo5, x, y, 0, conv);
        }
        fix(nd[0], cp);
        fix(nd[1], cp); // an input is not a single: the path through double and FPSR
        if (fp_rn_any) { // rounds to nearest: RN != 0 is the slow path's
            uint32_t f;
            bm32(3, &f);
            E(ANDSi | f | T0 << 5 | ZR);
            fslow(0x54000000 | NE);
        }
        fpsr_zero();
        fop(xo5, 1u << 22, 0, 1, 0, 3);
        fpsr_ok();
        uint32_t *mixed_done = NULL;
        if (fp_mixed) { // PT_FP_MIXED (above)
            uint32_t *ex = cp;
            E(0x36000000 | 4u << 19 | T1); // the double result is exact: the path without PT_FP_MIXED
            E(0x9E660000 | 3u << 5 | T2);
            E(0x12007000 | T2 << 5 | T2);
            if (fp_fr_on)
                fslow(0x34000000 | T2); // d3 is a single: FR needs the double's error
            E(0x52040000 | T2 << 5 | T2); // the 29 bits ^ midpoint
            fslow(0x34000000 | T2); // a single midpoint: interpreter
            fpsr_zero();
            fcvt_s3();
            fpsr_ok(); // s3 = single(d3), RN; OFC, UFC: interpreter
            fexp(1, 3, 2); // and a denormal or lowest-binade one (UX)
            movw(T1, 0x10);
            fr_conv(6);
            E(0x1E22C000 | 3u << 5 | 3); // FI = 1, FR: exact and d3 share a side; d3 = s3
            mixed_done = cp;
            E(0x14000000);
            fix(ex, cp);
        }
        fslow(0x37000000 | 4u << 19 | T1);
        fpsr_zero();
        fcvt_s3();
        fpsr_ok();
        fr_conv(6);
        E(0x1E22C000 | 3u << 5 | 3);
        if (mixed_done)
            b_at(mixed_done, cp);
        b_at(over, cp);
    }
    uint32_t *join = cp;
    fst(3, d);
    fp_done_kind(pc, 1, sgl, 3, 0); // the result may be Inf or a NaN
    uint32_t *past = cp;
    E(0x14000000);
    fix(nan_in, cp);
    fp_nan_in(hin, (const int[]){a, b}, 2, sgl);
    b_to(join);
    fix(invalid, cp);
    if (xo5 == 18) { // 0/0 or Inf/Inf
        E(0x1E602008 | 1u << 22 | din[1] << 5); // fcmp divisor, #0.0
        uint32_t *idi = cp;
        E(0x54000000 | NE);
        fp_invalid(21); // VXZDZ
        b_to(join);
        fix(idi, cp);
        fp_invalid(22); // VXIDI
    } else
        fp_invalid(xo5 == 25 ? 20 : 23); // VXIMZ: Inf * 0; VXISI: Inf - Inf
    b_to(join);
    if (ndt) {
        for (int i = 0; i < ndt; i++)
            fix(dtiny[i], cp);
        fp_tiny_mul(x, y);
        b_to(fi_done);
    }
    b_at(past, cp);
    return 0;
}
// fmadd fmsub fnmadd fnmsub (and the single forms) without FPSR, only with PT_FMA_FAST=1. FI from ErrFma (Boldo,
// Muller 2011): r1 = a*c + y, (u1, u2) = TwoProduct(a, c), (a1, z) = TwoSum(y, u2), (b1, b2) = TwoSum(u1, a1),
// g = (b1 - r1) + b2, r2 = g + z; without underflow a*c + y - r1 = r2 + r3, |r3| <= ulp(r2)/2, so exact <=> r2 == 0.
// To the interpreter: Inf/NaN, and r1 or u1 with an exponent below lo (including zero and denormals). v16..v24: temporaries.
static int fma_fast, fma_single_direct;
/* FMA result v not finite: an overflow from finite inputs -> interpreter; a NaN (of inputs that are no NaN, which
 * the callers send to fp_nan_in first) -> *nan, the caller's fp_invalid. Inf from an Inf input is exact
 * (FI = 0, no OX): w17 = 0 and *inf branches to the caller's join. Tiger libm and Cinebench R10 feed Inf on purpose
 * (~900k interpreter exits per 5 s in the R10 render without this). in[] are the double input registers.
 * Also used by fadd fsub fmul fdiv (n = 2): Xbench's FP Basic array is +-Inf and 0 after its first ~10 of 3680
 * passes, and 4 of its 6 operations per iteration left the JIT. */
static void fma_inf(int sgl, uint32_t v, const uint32_t *in, int n, uint32_t **inf, uint32_t **nan) {
    if (sgl) {
        E(0x1E260000 | v << 5 | T2);
        ubfm(T1, T2, 23, 30);
        E(0x7100001F | 0xffu << 10 | T1 << 5);
    } else {
        E(0x9E660000 | v << 5 | T2);
        E(0xD3400000 | 52u << 16 | 62u << 10 | T2 << 5 | T1);
        E(0x7100001F | 0x7ffu << 10 | T1 << 5);
    }
    uint32_t *hit[3], *fin = cp;
    E(0x54000000 | NE);
    E(sgl ? 0x53000000u | 23u << 16 | 22u << 10 | T2 << 5 | T1 : 0xD374CC00u | T2 << 5 | T1); // mantissa != 0: NaN
    *nan = cp; // of inputs that are no NaN: an invalid operation, the caller's fp_invalid
    E((sgl ? 0x35000000u : 0xB5000000u) | T1);
    E(0xD2EFFE00 | T1);
    E(0x9E670000 | T1 << 5 | 22); // d22 = +Inf
    for (int i = 0; i < n; i++) {
        E(0x1E60C000 | in[i] << 5 | 23);
        E(0x1E602000 | 22u << 16 | 23u << 5);
        hit[i] = cp;
        E(0x54000000 | EQ);
    }
    if (fma_inf_quotient) {
        E(0x1E602008 | in[1] << 5); // fcmp divisor, #0.0
        fslow(0x54000000 | NE); // overflow
        uint32_t *had = cp;
        E(0x37000000 | 26u << 19 | T0); // tbnz w16, #26: ZX already set
        logi(ORRi, ORRw, T0, T0, 0x80000000u);
        fix(had, cp);
        logi(ORRi, ORRw, T0, T0, 0x04000000u);
    } else
        fslow(0x54000000 | 14); // no Inf input: overflow
    for (int i = 0; i < n; i++)
        fix(hit[i], cp);
    movw(T1, 0);
    *inf = cp;
    E(0x14000000);
    fix(fin, cp);
}
/* fmadd/fmsub/fnmadd/fnmsub(s) as one fused host FMA with the same FPSCR bookkeeping and slow-path branches as
 * fp_fast. */
static int fp_fma_fast(uint32_t in, uint32_t pc, int sgl) {
    int xo5 = in >> 1 & 31, d = in >> 21 & 31, a = in >> 16 & 31, b = in >> 11 & 31, cc = in >> 6 & 31;
    uint32_t ty = sgl ? 0 : 1u << 22, A = 0, X = 1, B = 2, *nd[3], *over = NULL, *tiny = NULL;
    fp_check(pc);
    nfsl = 0;
    fp_rn_inline = 1;
    fp_guard();
    fp_rn_inline = 0;
    if (sgl) {
        fld(0, a);
        fld(1, cc);
        fld(2, b);
    } else {
        A = (uint32_t)fget(0, a);
        X = (uint32_t)fget(1, cc);
        B = (uint32_t)fget(2, b);
    }
    const uint32_t hin[3] = {A, B, X}; // the double inputs in the PowerPC NaN order: a, b, c
    uint32_t *nan_in[2], *invalid;
    E(0x1E602000 | X << 16 | A << 5);
    nan_in[0] = cp;
    E(0x54000000 | VS);
    E(0x1E602000 | B << 16 | B << 5);
    nan_in[1] = cp;
    E(0x54000000 | VS); // a NaN input: fp_nan_in, after the hot path
    if (sgl) {
        for (uint32_t r = 0; r < 3; r++) {
            E(0x1E624000 | r << 5 | (4 + r));
            E(0x1E22C000 | (4 + r) << 5 | 7);
            E(0x1E602000 | r << 16 | 7u << 5);
            nd[r] = cp;
            E(0x54000000 | NE);
        }
        A = 4;
        X = 5;
        B = 6;
    }
    const uint32_t din[3] = {sgl ? 0 : A, sgl ? 1 : X, sgl ? 2 : B};
    uint32_t *inf; // a, c, b as doubles
    if (sgl) {
        /* Single: inputs are singles, so p = a*c is exact in double and TwoSum gives s + e = p + y exactly. Rounding s
         * to single is then correctly rounded unless e != 0 and s lies on a single midpoint (interpreter). FI = e != 0
         * or s inexact as single. Unlike ErrFma, tiny products stay here (Geekbench Blur: ~2^-116). Inf/NaN go to the
         * interpreter, a result at or below 2^-126 to fp_tiny_status. d0 = a, d1 = c, d2 = b; result s3, FI in w17
         * bit 4. */
        uint32_t D = 1u << 22, DADD = 0x1E602800, DSUB = 0x1E603800, Yd = 2;
        if (xo5 == 28 || xo5 == 30) {
            E(0x1E614000 | 2u << 5 | 16);
            Yd = 16;
        } // y = -b
        E(0x1E600800 | 1u << 16 | 0u << 5 | 17); // p = a*c, exact
        E(DADD | Yd << 16 | 17u << 5 | 18); // s = p + y
        E(DSUB | 17u << 16 | 18u << 5 | 19);
        E(DSUB | 19u << 16 | 18u << 5 | 20); // bb = s - p; s - bb
        E(DSUB | 20u << 16 | 17u << 5 | 21);
        E(DSUB | 19u << 16 | Yd << 5 | 22); // p - (s - bb); y - bb
        E(DADD | 22u << 16 | 21u << 5 | 23); // e
        E(0x1E604000 | 18u << 5 | 22); // d22 = s (the midpoint step moves d18)
        if (fma_single_direct) {
            /* All operands were proved exactly single above. Hardware FMADD S
             * rounds the exact fused expression once, including midpoint ties. */
            E((xo5 & 1 ? 0x1f000000u : 0x1f208000u) | X << 16 | B << 10 | A << 5 | 3);
        } else
            E(0x1E624000 | 18u << 5 | 3);
        fma_inf(1, 3, din, 3, &inf, &invalid);
        E(0x1E60C000 | 18u << 5 | 19);
        E(0xD2E70200 | T1);
        E(0x9E670000 | T1 << 5 | 20); // d19 = |s|, d20 = 2^-126
        E(0x1E602000 | 20u << 16 | 19u << 5);
        uint32_t *big = cp;
        E(0x54000000 | GT); // |s| > 2^-126: never tiny (UX)
        E(0x1E602008 | 18u << 5);
        tiny = cp;
        E(0x54000000 | NE); // a tiny result: fp_tiny_status
        fix(big, cp); // else only an exact zero
        if (!fma_single_direct)
            E(0x9E660000 | 18u << 5 | T2); // x30 = bits(s)
        E(0x1E202008 | D | 23u << 5);
        uint32_t *exact = cp;
        E(0x54000000 | EQ); // e == 0?
        if (!fma_single_direct) { /* direct: p and s + e are exact, so e != 0 alone means FI = 1 */
            E(0x12007000 | T2 << 5 | T1);
            E(0x52040000 | T1 << 5 | T1); // the 29 bits single drops ^ midpoint
            uint32_t *notmid = cp;
            E(0x35000000 | T1);
            E(0x9E660000 | 23u << 5 | T1);
            E(0xCA000000 | T2 << 16 | T1 << 5 | T1); // midpoint, e != 0: the exact value is
            uint32_t *down = cp;
            E(0xB7F80000 | T1); // past it, towards e (sign(e) ^ sign(s))
            E(0xD2A20000 | T1);
            E(0x8B000000 | T1 << 16 | T2 << 5 | T2);
            uint32_t *mid = cp;
            E(0x14000000); // away from 0
            fix(down, cp);
            E(0xD2A20000 | T1);
            E(0xCB000000 | T1 << 16 | T2 << 5 | T2);
            b_at(mid, cp); // towards 0
            E(0x9E670000 | T2 << 5 | 18);
            E(0x1E624000 | 18u << 5 | 3);
            fix(notmid, cp); // neighbour single, exact
        }
        movw(T1, 0x10);
        uint32_t *fi = cp;
        E(0x14000000); // FI = 1
        fix(exact, cp);
        E(0x1E22C000 | 3u << 5 | 24);
        E(0x1E602000 | 24u << 16 | 18u << 5); // FI = double(s3) != s
        cset(T1, NE);
        ubfm(T1, T1, 28, 27);
        b_at(fi, cp);
        if (fp_fr_on) { /* exact - S3 = (s - S3) + e: s - S3 is exact and outweighs e unless S3 == s; its sign is FR's */
            E(0x1E22C000 | 3u << 5 | 24);
            E(DSUB | 24u << 16 | 22u << 5 | 20);
            E(DADD | 23u << 16 | 20u << 5 | 20);
            fr_sign(0, 20, 24, -1);
        }
        b_at(inf, cp);
    } else {
        uint32_t Y = B, FADD = 0x1E202800 | ty, FSUB = 0x1E203800 | ty;
        if (xo5 == 28 || xo5 == 30) {
            E(0x1E214000 | ty | B << 5 | 16);
            Y = 16;
        } // fmsub, fnmsub: y = -b
        int lo = sgl ? 32 : 64;
        E(0x1F000000 | ty | X << 16 | Y << 10 | A << 5 | 3);
        fma_inf(sgl, 3, din, 3, &inf, &invalid); // r1 = a*c + y
        E(0x1E200800 | ty | X << 16 | A << 5 | 17);
        fexp(sgl, 17, 0); // u1 = a*c
        E(0x7100001F | (uint32_t)lo << 10 | T1 << 5);
        uint32_t *big = cp;
        E(0x54000000 | CS); // u1 tiny: only an exact zero
        if (sgl)
            E(0x53000000 | 31u << 16 | 30u << 10 | T2 << 5 | T2);
        else
            E(0xD37FF800 | T2 << 5 | T2);
        fslow((sgl ? 0x35000000u : 0xB5000000u) | T2);
        E(0x1E202008 | ty | A << 5);
        uint32_t *az = cp;
        E(0x54000000 | EQ);
        E(0x1E202008 | ty | X << 5);
        fslow(0x54000000 | NE);
        fix(az, cp);
        movw(T1, 0);
        uint32_t *zok = cp;
        E(0x14000000); // a*c = +-0 exactly: r1 = 0 + y exactly, FI = 0
        fix(big, cp);
        E(0x1E202008 | ty | 3u << 5);
        uint32_t *nz = cp;
        E(0x54000000 | NE); // r1 = 0 with u1 not tiny:
        movw(T1, 0);
        uint32_t *zero = cp;
        E(0x14000000);
        fix(nz, cp); // exact cancellation, FI = 0 (LU)
        fexp(sgl, 3, lo); // otherwise r1 is not below lo
        E(0x1F208000 | ty | X << 16 | 17u << 10 | A << 5 | 18); // u2 = a*c - u1
        E(FADD | 18u << 16 | Y << 5 | 19);
        E(FSUB | Y << 16 | 19u << 5 | 21);
        E(FSUB | 21u << 16 | 19u << 5 | 22); // TwoSum(y, u2)
        E(FSUB | 21u << 16 | 18u << 5 | 23);
        E(FSUB | 22u << 16 | Y << 5 | 22);
        E(FADD | 23u << 16 | 22u << 5 | 20); //   -> a1 v19, z v20
        E(FADD | 19u << 16 | 17u << 5 | 21);
        E(FSUB | 17u << 16 | 21u << 5 | 22);
        E(FSUB | 22u << 16 | 21u << 5 | 23); // TwoSum(u1, a1)
        E(FSUB | 22u << 16 | 19u << 5 | 18);
        E(FSUB | 23u << 16 | 17u << 5 | 23);
        E(FADD | 18u << 16 | 23u << 5 | 22); //   -> b1 v21, b2 v22
        E(FSUB | 3u << 16 | 21u << 5 | 23);
        E(FADD | 22u << 16 | 23u << 5 | 23);
        E(FADD | 20u << 16 | 23u << 5 | 24); // g; r2 = g + z
        E(0x1E202008 | ty | 24u << 5);
        fslow(0x54000000 | VS); // r2 is a NaN: a TwoSum overflowed near the format's maximum
        cset(T1, NE);
        ubfm(T1, T1, 28, 27); // FI = (r2 != 0) -> bit 4
        fr_sign(sgl, 24, 3, -1); // exact - r1 = r2 + r3, |r3| < |r2|
        b_at(zok, cp);
        b_at(zero, cp);
        b_at(inf, cp);
    }
    if (fp_rn_any) {
        if (sgl) { // the error as a double: (s - s3) + e, s kept in d22
            E(0x1E22C000 | 3u << 5 | 24);
            E(0x1E603800 | 24u << 16 | 22u << 5 | 20);
            E(0x1E602800 | 23u << 16 | 20u << 5 | 20);
            fp_rn_adjust(xo5, ty, A, X, B, 20, 24, 0, -1);
        } else
            fp_rn_adjust(xo5, ty, A, X, B, 24, 3, 0, -1);
    }
    if (sgl) {
        uint32_t *conv = cp;
        E(0x1E22C000 | 3u << 5 | 3);
        over = cp;
        E(0x14000000); // fcvt d3, s3
        if (tiny) {
            fix(tiny, cp);
            fp_tiny_status(xo5, A, X, B, conv);
        }
        for (int r = 0; r < 3; r++)
            fix(nd[r], cp); // an input is not a single: the FPSR path
        if (fp_rn_any) {
            uint32_t f;
            bm32(3, &f);
            E(ANDSi | f | T0 << 5 | ZR);
            fslow(0x54000000 | NE);
        }
        fpsr_zero();
        fop(xo5, 1u << 22, 0, 1, 2, 3);
        fpsr_ok();
        fslow(0x37000000 | 4u << 19 | T1);
        fpsr_zero();
        fcvt_s3();
        fpsr_ok();
        fr_conv(6);
        E(0x1E22C000 | 3u << 5 | 3);
        b_at(over, cp);
    }
    if (xo5 >= 30)
        E(0x1E614000 | 3u << 5 | 3); // fnm*: sign after rounding
    uint32_t *join = cp; // a NaN result is not negated
    fst(3, d);
    fp_done(pc, 1, sgl, 3);
    uint32_t *past = cp;
    E(0x14000000);
    fix(nan_in[0], cp);
    fix(nan_in[1], cp);
    fp_nan_in(hin, (const int[]){a, b, cc}, 3, sgl);
    b_to(join);
    fix(invalid, cp);
    E(0x1E600800 | din[1] << 16 | din[0] << 5 | 16); // a*c as doubles
    E(0x1E602000 | 16u << 16 | 16u << 5);
    uint32_t *isi = cp;
    E(0x54000000 | VC);
    fp_invalid(20); // VXIMZ: Inf * 0
    b_to(join);
    fix(isi, cp);
    fp_invalid(23); // VXISI: Inf - Inf
    b_to(join);
    b_at(past, cp);
    return 0;
}
/* Only FR, FI and FPRF may be pending. The four bits observed by Rc are always current. */
static void fp_cr1(uint32_t in) {
    if (in & 1) {
        ldrw(T0, ENV, OFF(fpscr));
        ubfm(T0, T0, 28, 31);
        E(0x8B000000u | T0 << 16 | 3u << 10 | ENV << 5 | T2);
        ldrx(T0, T2, OFF(crtab));
        strx(T0, ENV, OCR(1));
    }
}
static int fp_owe(uint32_t in, uint32_t pc, int sgl);
static int fp_arith_nearest(uint32_t in, uint32_t pc,
                            int sgl) { // A-form: fadd fsub fmul fdiv fmadd fmsub fnmadd fnmsub (and the single forms)
    int xo5 = in >> 1 & 31, d = in >> 21 & 31, a = in >> 16 & 31, b = in >> 11 & 31, cc = in >> 6 & 31;
    if (!(xo5 == 18 || xo5 == 20 || xo5 == 21 || xo5 == 25 || xo5 >= 28))
        return -1;
    if (fp_lazy_active && !fp_old && (xo5 < 28 || fma_fast))
        return fp_owe(in, pc, sgl);
    if (!fp_old && xo5 < 28)
        return fp_fast(in, pc, sgl);
    if (!fp_old && fma_fast)
        return fp_fma_fast(in, pc, sgl);
    fp_check(pc);
    nfsl = 0;
    fp_guard();
    fld(0, a);
    fld(1, xo5 == 25 || xo5 >= 28 ? cc : b);
    E(0x1E602000 | 1u << 16 | 0u << 5);
    fslow(0x54000000 | VS); // NaN: interpreter
    if (xo5 >= 28) {
        fld(2, b);
        E(0x1E602000 | 2u << 16 | 2u << 5);
        fslow(0x54000000 | VS);
    }
    uint32_t *nd[3], *over = NULL;
    int nn = 0;
    if (sgl) { // inputs exactly representable as single: one rounding, directly in single (as the interpreter)
        for (uint32_t r = 0; r < (xo5 >= 28 ? 3u : 2u); r++) { // fcvt s4+r, dr; fcvt d7, s4+r; fcmp d7, dr
            E(0x1E624000 | r << 5 | (4 + r));
            E(0x1E22C000 | (4 + r) << 5 | 7);
            E(0x1E602000 | r << 16 | 7u << 5);
            nd[nn++] = cp;
            E(0x54000000 | NE);
        }
        fpsr_zero();
        fop(xo5, 0, 4, 5, 6, 3); // s3 = s4 op s5, s4 * s5 +- s6
        fpsr_ok();
        fr_inexact_slow();
        E(0x1E22C000 | 3u << 5 | 3);
        over = cp;
        E(0x14000000);
        for (int i = 0; i < nn; i++)
            fix(nd[i], cp); // otherwise through double
    }
    fpsr_zero();
    fop(xo5, 1u << 22, 0, 1, 2, 3); // d3 = d0 op d1, d0 * d1 +- d2
    fpsr_ok();
    if (sgl) {
        fslow(0x37000000 | 4u << 19 | T1);
        fpsr_zero();
        fcvt_s3();
        fpsr_ok();
        fr_conv(6);
        E(0x1E22C000 | 3u << 5 | 3);
        b_at(over, cp);
    } // exact double -> float
    else
        fr_inexact_slow();
    if (xo5 >= 30)
        E(0x1E614000 | 3u << 5 | 3); // fnmadd/fnmsub: sign after rounding
    fst(3, d);
    fp_done(pc, 1, sgl, 3);
    return 0;
}
/* PT_FP_LAZY: lazy FPSCR status. fadd fsub fmul fdiv and the FMA family (single and double) with XX
 * already set, RN = enables = 0, ordinary inputs and a result that cannot raise OX or UX change only FR, FI and
 * FPRF: the JIT stores the result and records the operation (CPU.fs_kind, fs_x; ppc.h) instead of computing them.
 * Every FPSCR reader settles first: ppc_fp_settle in the interpreter; in the JIT mffs, mtfsf, mtfsfi and fctiw(z) call
 * the settle routine (settle_gen); an eager operation's store supersedes the record (fp_done_kind); fcmpu marks the
 * FPCC it wrote. The record lives in CPU, so it survives links, exits, faults and interrupts: no exit needs a recovery.
 * Single operations on single inputs are one host single operation (rounded once, as the G4). Anything else runs the
 * operation's eager form, emitted inline after the fast path. Geekbench 2 kernels: Dot Product 105 -> ~60, LU
 * 101 -> ~50 A64 instructions per iteration, and no FPSCR store-to-load chain between operations. */
_Static_assert(offsetof(CPU, fs_x) / 8 < 64 && offsetof(CPU, fs_kind) < 4096,
               "fs_x: stp imm7, fs_kind: ldrb/strh imm12");
static int fp_xx; /* fp_owe in this block has seen XX = 1 (sticky; only mtfsf/mtfsfi in a block clear it: fp_xx = 0) */
/* An operation followed in its block by another one skips its record and leaves it here; the next operation
 * stores it only on its way out of line (special results, the eager form, an exit to the interpreter), so the CPU state
 * at every exit is still the state after the previous operation. Geekbench Mandelbrot: 9 operations in a row, 4 stores
 * each. The registers are FPR cache registers the operation did not write; the next operation that writes one of them
 * keeps its value (save in fp_owe). */
static struct {
    int on, uB, uC;
    uint32_t a, b, c, kind, sf;
} pend;
_Static_assert(offsetof(CPU, fs_x) / 4 < 64, "fs_x: stp imm7 of singles");
static void fp_record(uint32_t a, uint32_t b, uint32_t c, int uB, int uC, uint32_t kind,
                      uint32_t sf) { // sf: a b c single format
    uint32_t xs = OFF(fs_x) / 8;
    if (sf == (1u | (uint32_t)uB << 1 | (uint32_t)uC << 2)) { // every input a single: their bits at fs_x + 0, 4, 8
        if (uB)
            E(0x2D000000 | (xs * 2) << 15 | b << 10 | ENV << 5 | a); // stp sA, sB
        else
            E(0xBD000000 | (xs * 2) << 10 | ENV << 5 | a); // str sA
        if (uC)
            E(0xBD000000 | (xs * 2 + 2) << 10 | ENV << 5 | c); // str sC
        movw(T1, kind | 0x40); // packed: the settle routine widens them
        E(0x79000000u | (OFF(fs_kind) / 2) << 10 | ENV << 5 | T1);
        return;
    }
    if (sf & 1) {
        E(0x1E22C000 | a << 5 | 16);
        a = 16;
    } // fcvt d16, sA
    if (sf & 2) {
        E(0x1E22C000 | b << 5 | 17);
        b = 17;
    }
    if (sf & 4) {
        E(0x1E22C000 | c << 5 | 18);
        c = 18;
    }
    if (uB)
        E(0x6D000000 | xs << 15 | b << 10 | ENV << 5 | a); // a..c may be the destination's cache register
    else
        E(0xFD000000 | xs << 10 | ENV << 5 | a);
    if (uC)
        E(0xFD000000 | (xs + 2) << 10 | ENV << 5 | c);
    movw(T1, kind);
    E(0x79000000u | (OFF(fs_kind) / 2) << 10 | ENV << 5 | T1); // strh, FPCC byte 0
}
/* fp_owe's out-of-line code: the exact special results, then the eager form (complete status, or the interpreter).
 * Emitted after the block (translate) like its exits, or in place for a block's first operation (xx0: tbz range).
 * Returns fvalid after the eager form. */
typedef struct {
    uint32_t in, pc, R, sv, hA, hB, hC, sfm, valid, ev, *accept, *special[2], *eager[12], *xx0, *back;
    int sgl, save, ns, ne;
    __typeof__(pend) prev;
    int guard; // fp_owe emitted the RN test: the eager form may be here for RN != 0
} ColdOp;
static ColdOp coldop[32];
static int ncoldop, cold_words;
/* Emits fp_owe's out-of-line code for one operation (ColdOp above); returns the FPRs valid after its eager form. */
static uint32_t fp_owe_cold(ColdOp o) {
    int xo5 = o.in >> 1 & 31, uB = xo5 != 25, uC = xo5 == 25 || xo5 >= 28, addsub = xo5 == 20 || xo5 == 21;
    int sgl = o.sgl, save = o.save, ns = o.ns, ne = o.ne;
    uint32_t in = o.in, pc = o.pc, R = o.R, sv = o.sv, sfm = o.sfm, hA = o.hA, hB = o.hB, hC = o.hC, valid = o.valid;
    uint32_t *accept = o.accept, **special = o.special, **eager = o.eager, *xx0 = o.xx0;
    uint32_t max = sgl ? 0xff : 0x7ff, lo = addsub ? 0 : sgl ? 2 : 64;
    __typeof__(pend) prev = o.prev;
    /* Out of line, exact and status-only: Inf from an Inf input (no OX), a product or FMA with a zero factor (the result
     * is the addend, exactly), a zero dividend. Xbench FP Basic's array is +-Inf and 0 after ~10 of its 3680 passes.
     * The eager forms settle these too (fma_inf, zero factors). */
    for (int k = 0; k < ns; k++)
        fix(special[k], cp);
    /* The common exact cases first, straight to accept with the result still in R (w30/x30: its bits; an operand
     * the result overwrote is in d8/d9): a zero result with a zero factor, an Inf result with an Inf input. The same
     * conditions as the checks below, without the moves around them. */
    const uint32_t h[3] = {hA, hB, hC}, use[3] = {1, (uint32_t)uB, (uint32_t)uC};
    uint32_t *other[2], *zero_no = NULL;
    int no = 0;
    if (lo) {
        E(0x7100001F | (max - lo) << 10 | T1 << 5);
        uint32_t *infnan = cp;
        E(0x54000000 | EQ); // exponent max - lo: Inf or NaN
        if (sgl)
            ubfm(T1, T2, 31, 30); // lsl w17, w30, #1
        else
            E(0xD37FF800 | T2 << 5 | T1); // lsl x17, x30, #1
        other[no++] = cp;
        E(sgl ? 0x35000000 | T1 : 0xB5000000 | T1); // a tiny nonzero result
        for (uint32_t r = 0; r < 3; r += 2)
            if (use[r]) { // the factors a and c (a dividend: c unused)
                E((sfm >> r & 1 ? 0x1E202008 : 0x1E602008) | (h[r] == R ? sv : h[r]) << 5);
                E(0x54000000 | EQ | ((uint32_t)(accept - cp) & 0x7ffff) << 5); // fcmp, #0.0
            }
        zero_no = cp;
        E(0x14000000);
        fix(infnan, cp);
    }
    if (sgl) { // the mantissa: NaN
        uint32_t f;
        bm32(0x7fffff, &f);
        E(ANDSi | f | T2 << 5 | ZR);
    } else
        E(0xF240CC00 | T2 << 5 | ZR); // tst x30, #0xfffffffffffff
    other[no++] = cp;
    E(0x54000000 | NE);
    /* The result is an infinity here, so no input is a NaN: x - x is a NaN exactly when x is infinite. */
    for (uint32_t r = 0; r < 3; r++)
        if (use[r]) {
            uint32_t g = h[r] == R ? sv : h[r], ty = sfm >> r & 1 ? 0 : 1u << 22;
            E(0x1E203800 | ty | g << 16 | g << 5 | 23); // fsub s23/d23, x, x
            E(0x1E202000 | ty | 23u << 16 | 23u << 5); // fcmp s23/d23 with itself
            E(0x54000000 | VS | ((uint32_t)(accept - cp) & 0x7ffff) << 5);
        }
    for (int k = 0; k < no; k++)
        fix(other[k], cp);
    if (zero_no)
        b_at(zero_no, cp);
    if (R != 3)
        E(0x1E604000 | R << 5 | 3); // fmov d3, dR: the out-of-line code's result
    uint32_t *back = accept; // the result accepted after all
    if (save) {
        E(0x1E604000 | sv << 5 | R);
        uint32_t *j = cp;
        E(0x14000000);
        back = cp;
        E(0x1E604000 | 3u << 5 | R);
        b_to(accept);
        b_at(j, cp);
    }
    uint32_t r3 = sgl ? 7u : 3u;
    if (sgl)
        E(0x1E22C000 | 3u << 5 | 7); // fcvt d7, s3
    E(0x1E602000 | r3 << 16 | r3 << 5);
    eager[ne++] = cp;
    E(0x54000000 | VS); // NaN result: invalid operation
    E(0xD2EFFE00 | T1);
    E(0x9E670000 | T1 << 5 | 22);
    E(0x1E60C000 | r3 << 5 | 23);
    E(0x1E602000 | 22u << 16 | 23u << 5); // |r| == +Inf?
    uint32_t *fin = cp;
    E(0x54000000 | NE);
    for (uint32_t r = 0; r < 3; r++)
        if (use[r]) {
            if (sfm >> r & 1)
                E(0x1E22C000 | h[r] << 5 | 23); // fcvt d23, s: a single-format operand
            E(0x1E60C000 | (sfm >> r & 1 ? 23u : h[r]) << 5 | 23);
            E(0x1E602000 | 22u << 16 | 23u << 5);
            E(0x54000000 | EQ | ((uint32_t)(back - cp) & 0x7ffff) << 5);
        }
    uint32_t *ox = cp;
    E(0x14000000); // Inf from finite inputs: OX
    fix(fin, cp);
    if (!addsub) { // a zero (or tiny) product, quotient or FMA
        E((sfm & 1 ? 0x1E202008 : 0x1E602008) | hA << 5);
        E(0x54000000 | EQ | ((uint32_t)(back - cp) & 0x7ffff) << 5); // fcmp hA, #0.0
        if (uC) {
            E((sfm & 4 ? 0x1E202008 : 0x1E602008) | hC << 5);
            E(0x54000000 | EQ | ((uint32_t)(back - cp) & 0x7ffff) << 5);
        }
    }
    for (int k = 0; k < ne; k++)
        fix(eager[k], cp);
    b_at(ox, cp);
    if (prev.on)
        fp_record(prev.a, prev.b, prev.c, prev.uB, prev.uC, prev.kind, prev.sf);
    fvalid = valid;
    int checked = fp_checked, guarded = fp_guarded;
    fp_checked = fp_guarded = 0;
    fool = 1;
    dir_in = o.guard ? in : 0;
    dir_sgl = sgl;
    if (xo5 < 28)
        fp_fast(in, pc, sgl);
    else
        fp_fma_fast(in, pc, sgl); // complete status (or the interpreter)
    uint32_t eager_valid = fvalid;
    if (xx0) { // XX = 0: the block's later operations assume XX = 1
        uint32_t *skip = cp;
        E(0x14000000);
        fix(xx0, cp);
        fvalid = valid;
        fp_checked = fp_guarded = 0;
        if (xo5 < 28)
            fp_fast(in, pc, sgl);
        else
            fp_fma_fast(in, pc, sgl);
        fp_cr1(in);
        exit_to(pc + 4);
        b_at(skip, cp);
    }
    fp_checked = checked;
    fp_guarded = guarded;
    fool = 0;
    return eager_valid;
}
/* Lazy-FPSCR variant of the arithmetic (PT_FP_LAZY): computes the result now and records what is needed to derive
 * FPSCR flags only when something reads them. */
static int fp_owe(uint32_t in, uint32_t pc, int sgl) {
    int xo5 = in >> 1 & 31, d = in >> 21 & 31, a = in >> 16 & 31, b = in >> 11 & 31, cc = in >> 6 & 31;
    int fma = xo5 >= 28, uB = xo5 != 25, uC = xo5 == 25 || fma, addsub = xo5 == 20 || xo5 == 21;
    uint32_t ty = sgl ? 0 : 1u << 22, *eager[12], *xx0 = NULL, *special[2];
    int ne = 0, ns = 0;
    fp_check(pc);
    fsgl = sgl;
    uint32_t hA = (uint32_t)fget(0, a), hB = uB ? (uint32_t)fget(1, b) : 0, hC = uC ? (uint32_t)fget(2, cc) : 0;
    fsgl = 0;
    uint32_t valid = fvalid; // the eager form runs after these loads
    uint32_t sfm = sgl && fcache_active
                           ? (fsf >> a & 1) | (uB ? (fsf >> b & 1) << 1 : 0) | (uC ? (fsf >> cc & 1) << 2 : 0)
                           : 0; // single-format operands
    int sfd = sgl && fcache_active && fsf >> d & 1;
    __typeof__(pend) prev = pend;
    pend.on = 0;
    int guard = !fp_hoist || !fp_guarded;
    if (!fp_hoist || !fp_guarded || !fp_xx) { // once per block: RN NI enables 0, XX = 1
        ldrw(T0, ENV, OFF(fpscr));
        if (guard) {
            uint32_t f;
            bm32(0xf8, &f);
            E(ANDSi | f | T0 << 5 | ZR);
            eager[ne++] = cp;
            E(0x54000000 | NE); // as fp_guard
            bm32(0x3, &f);
            E(ANDSi | f | T0 << 5 | ZR);
            eager[ne++] = cp;
            E(0x54000000 | NE);
            fp_guarded = 1;
        }
        if (!fp_hoist || !fp_xx) {
            xx0 = cp;
            E(0x36000000 | 25u << 19 | T0);
            fp_xx = 1;
        } // tbz w16, #25: XX = 0
    }
    /* A double result goes straight into the destination's cache register (an fmov on every dependency
     * step otherwise: Mandelbrot's chain is five operations). When that register is an operand or a pending record's,
     * its value is kept in d8 or d9 first (off the chain) and recorded from there; out of line the result goes to d3 and the
     * register gets its value back, so the checks and the eager form see the operands. The copy comes before the input
     * checks' branches to the eager form, which goes on in the block: a deferred record of this operation reads the copy
     * after the eager form has written R. (A guard's eager form leaves the block at this operation.) */
    int cr = fcache_active && fmap[d] >= 0 ? fmap[d] : -1;
    uint32_t R = cr >= 0 && (sfd || (!sgl && xo5 < 30)) ? (uint32_t)cr : 3u;
    int save = R != 3 && (R == hA || (uB && R == hB) || (uC && R == hC) ||
                          (prev.on && (R == prev.a || (prev.uB && R == prev.b) || (prev.uC && R == prev.c))));
    uint32_t sv = prev.on && (prev.a == 8 || (prev.uB && prev.b == 8) || (prev.uC && prev.c == 8)) ? 9 : 8;
    if (save)
        E(0x1E604000 | R << 5 | sv); // fmov d8/d9, dR
    /* No NaN test of the inputs: a NaN input makes a NaN result, which the result test below sends to the
     * eager form (and a single input check refuses a NaN as not exactly single). */
    uint32_t x = hA, y = hB, z = hC;
    if (sgl) { // inputs exactly single
        const uint32_t h[3] = {hA, hB, hC}, use[3] = {1, (uint32_t)uB, (uint32_t)uC};
        uint32_t *xyz[3] = {&x, &y, &z};
        for (uint32_t r = 0; r < 3; r++)
            if (use[r] && !(sfm >> r & 1)) {
                E(0x1E624000 | h[r] << 5 | (4 + r));
                E(0x1E22C000 | (4 + r) << 5 | 7);
                E(0x1E602000 | h[r] << 16 | 7u << 5);
                eager[ne++] = cp;
                E(0x54000000 | NE);
                *xyz[r] = 4 + r;
            }
    }
    fop(xo5, ty, x, uC ? z : y, y, R); // a op b, a * c; a*c + b, a*c - b
    /* Ordinary results here; Inf/NaN, and for mul, div and FMA also below 2^-959 (double, as the eager forms) or
     * 2^-125 (single), are checked out of line. Sums and differences of tiny values are exact. */
    if (sgl) {
        E(0x1E260000 | R << 5 | T2);
        ubfm(T1, T2, 23, 30);
    } else {
        E(0x9E660000 | R << 5 | T2);
        E(0xD3400000 | 52u << 16 | 62u << 10 | T2 << 5 | T1);
    }
    uint32_t max = sgl ? 0xff : 0x7ff, lo = addsub ? 0 : sgl ? 2 : 64;
    if (lo) {
        E(0x51000000 | lo << 10 | T1 << 5 | T1);
        E(0x7100001F | (max - 1 - lo) << 10 | T1 << 5);
        special[ns++] = cp;
        E(0x54000000 | HI);
    } else {
        E(0x7100001F | max << 10 | T1 << 5);
        special[ns++] = cp;
        E(0x54000000 | EQ);
    }
    uint32_t *accept = cp;
    uint32_t nx = !check && fp_hoist && fp_guarded && fp_xx && cur_n + 1 < maxblk && has_next(pc, 1) &&
                                  pc + 4 < 0xFFF00000u && cp - blk_start < 45056
                          ? nexti(pc, 1)
                          : 0,
             nxo = nx >> 1 & 31;
    int defer = (nx >> 26 == 59 || nx >> 26 == 63) &&
                (nxo == 18 || nxo == 20 || nxo == 21 || nxo == 25 || (nxo >= 28 && fma_fast)) && hA >= 25 &&
                (!uB || hB >= 25) && (!uC || hC >= 25) &&
                (cr < 0 || R != 3 ||
                 ((uint32_t)cr != hA && (!uB || (uint32_t)cr != hB) && (!uC || (uint32_t)cr != hC)));
    uint32_t kind = (sgl ? 0x20u : 0) | (uint32_t)xo5;
    if (defer) {
        pend.on = 1;
        pend.a = hA == R ? sv : hA; // an operand the result overwrites: its copy in d8/d9
        pend.b = hB == R ? sv : hB;
        pend.c = hC == R ? sv : hC;
        pend.uB = uB;
        pend.uC = uC;
        pend.kind = kind;
        pend.sf = sfm;
    } else
        fp_record(hA == R ? sv : hA, hB == R ? sv : hB, hC == R ? sv : hC, uB, uC, kind, sfm); // the record first
    /* A conversion or negation still to come writes the destination's cache register directly (no fmov
     * after it: Dot Product's sum is a loop-carried single chain). */
    uint32_t r = (sgl || xo5 >= 30) && cr >= 0 ? (uint32_t)cr : R;
    if (sfd) { // the single in its register; the file gets the double
        if (xo5 >= 30)
            E(0x1E214000 | R << 5 | R); // fneg sR
        E(0x1E22C000 | R << 5 | 3);
        E(0xFD000000 | (fpr_at / 8 + (uint32_t)d) << 10 | ENV << 5 | 3);
        fvalid |= 1u << d;
    } else {
        if (sgl)
            E(0x1E22C000 | 3u << 5 | r); // fcvt dR, s3
        if (xo5 >= 30)
            E(0x1E614000 | (sgl ? r : 3u) << 5 | r); // fnmadd/fnmsub: sign after rounding
        if (r == 3) {
            fsgl = sgl;
            fst(3, d);
            fsgl = 0;
        } else {
            E(0xFD000000 | (fpr_at / 8 + (uint32_t)d) << 10 | ENV << 5 | r);
            fvalid |= 1u << d;
        } // write-through, as fst
    }
    uint32_t done = fvalid;
    ColdOp o = {in, pc, R, sv, hA, hB, hC, sfm, valid, 0, accept, {special[0], special[1]}, {0}, xx0, NULL, sgl, save, ns, ne, prev, guard};
    memcpy(o.eager, eager, sizeof o.eager);
    if (!dry && !xx0 && ncoldop < (int)(sizeof coldop / sizeof *coldop)) { // after the block: no taken branch over it
        uint32_t *at = cp;
        int s0 = nstub, s1 = nside;
        o.ev = fp_owe_cold(o); // emitted here too, only for the state it leaves (the same at the block's end); dropped
        int size = (int)(cp - at);
        cp = at;
        nstub = s0;
        nside = s1;
        if (cold_words + size < 8192) { // the block's room: 49152 words of body, 65536 reserved (translate)
            cold_words += size;
            o.back = cp;
            coldop[ncoldop++] = o;
            fvalid = done & o.ev;
            return 0;
        }
    }
    uint32_t *over = cp;
    E(0x14000000);
    fvalid = done & fp_owe_cold(o);
    b_at(over, cp);
    return 0;
}
/* Before an inline FPSCR read or partial write (mffs mtfsf mtfsfi fctiw): the owed status, by the settle routine (the
 * VM cannot call C). Its failure, or no routine (fixtures), leaves the instruction to the interpreter, which settles. */
static void fp_settle_site(uint32_t pc) {
    if (!fp_lazy_enabled)
        return;
    E(0x39400000u | OFF(fs_kind) << 10 | ENV << 5 | T0);
    uint32_t *none = cp;
    E(0x34000000 | T0); // ldrb w16; cbz
    if (settle_fn) {
        uint32_t *bl = cp;
        E(0x94000000u | ((uint32_t)(settle_fn - bl) & 0x3ffffff));
        uint32_t *ok = cp;
        E(0x34000000 | T0);
        exit_why(pc, X_INTERP);
        fix(ok, cp);
    } else
        exit_why(pc, X_INTERP);
    fix(none, cp);
}
/* Directed arithmetic, on the slow path of the nearest-rounding form (fp_done_kind): nothing is changed yet, MSR.FP
 * is checked and a pending record is stored. An owed status needs no settling: this operation's FR, FI and FPRF
 * replace it (fp_done_kind), and its own slow path is the interpreter, which settles. FPCR is restored before any
 * exit or status/store operation. It stops at a block boundary so no cached FPR or hoisted RN assumption escapes. */
static void fp_directed(uint32_t in, uint32_t pc, int sgl) {
    unsigned xo = in >> 1 & 31, d = in >> 21 & 31, a = in >> 16 & 31;
    unsigned b = in >> 11 & 31, c = in >> 6 & 31;
    int convert = (in >> 26 == 63 && (in >> 1 & 1023) == 12);
    nfsl = 0;
    ldrw(T0, ENV, OFF(fpscr));
    uint32_t f;
    bm32(0xfc, &f);
    E(ANDSi | f | T0 << 5 | ZR);
    fslow(0x54000000 | NE); /* NI/enables: interpreter */
    bm32(3, &f);
    E(ANDSi | f | T0 << 5 | ZR);
    fslow(0x54000000 | EQ); /* RN = 0: here for a special case of the nearest form */
    /* The write-through file is valid even when the RN=0 branch caches singles. */
    E(0xFD400000u | (OFF(fpr) / 8 + (convert ? b : a)) << 10 | ENV << 5);
    if (!convert)
        E(0xFD400000u | (OFF(fpr) / 8 + (xo == 25 || xo >= 28 ? c : b)) << 10 | ENV << 5 | 1);
    if (!convert && xo >= 28)
        E(0xFD400000u | (OFF(fpr) / 8 + b) << 10 | ENV << 5 | 2);
    for (unsigned v = 0; v < (convert ? 1u : xo >= 28 ? 3u : 2u); v++)
        fexp(0, (int)v, 0); /* finite inputs */
    /* PPC RN {0,1,2,3} -> ARM RMode {0,3,1,2}. RN=0 never reaches here. */
    ubfm(T1, T0, 0, 1);
    movw(T2, 3u << 22);
    E(0x7100001Fu | 1u << 10 | T1 << 5);
    uint32_t *zero = cp;
    E(0x54000000 | EQ);
    E(0x51000000u | 1u << 10 | T1 << 5 | T2);
    ubfm(T2, T2, 10, 9);
    fix(zero, cp);
    E(0xD51B4400u | T2);
    fpsr_zero();
    if (convert)
        E(0x1E624003u);
    else {
        fop((int)xo, 1u << 22, 0, 1, 2, 3);
        if (sgl)
            E(0x1E624063u);
    }
    E(0xD53B4420u | T1);
    E(0xD51B4400u | ZR); /* FPSR, then restore FPCR=0 */
    bm32(0xf, &f);
    E(ANDSi | f | T1 << 5 | ZR);
    fslow(0x54000000 | NE);
    if (sgl && !convert) {
        /* Double arithmetic can lose a residual before an exact narrowing, hiding single underflow. */
        uint32_t *exact = cp;
        E(0x36000000u | 4u << 19 | T1); /* tbz FPSR.IXC */
        E(0x1E260000u | 3u << 5 | T2); /* fmov wT2,s3 */
        ubfm(T2, T2, 23, 30);
        E(0x7100001Fu | 1u << 10 | T2 << 5);
        fslow(0x54000000 | LS); /* Include tiny values rounded to the minimum normal. */
        fix(exact, cp);
    }
    if (sgl || convert)
        E(0x1E22C063u);
    if (fp_fr_on) { /* FR is magnitude increment, determined by directed mode and sign. */
        E(0x9E660000u | 3u << 5 | T2);
        E(0xD37FFC00u | T2 << 5 | T2);
        uint32_t *negative = cp;
        E(0x35000000u | T2);
        ubfm(T2, T0, 0, 1);
        E(0x7100001Fu | 2u << 10 | T2 << 5);
        uint32_t *signend = cp;
        E(0x14000000);
        fix(negative, cp);
        ubfm(T2, T0, 0, 1);
        E(0x7100001Fu | 3u << 10 | T2 << 5);
        b_at(signend, cp);
        cset(T2, EQ);
        E(0x0A400000u | T1 << 16 | 4u << 10 | T2 << 5 | T2);
        E(ORRw | T2 << 16 | 5u << 10 | T1 << 5 | T1);
    }
    if (!convert && xo >= 30)
        E(0x1E614063u); /* PPC negates after rounding. */
    E(0xFD000000u | (OFF(fpr) / 8 + d) << 10 | ENV << 5 | 3);
    fp_done(pc, 1, sgl || convert, 3);
    fp_cr1(in);
    if (check || nolink)
        exit_why(pc + 4, X_LOOKUP);
    else {
        movw(T0, pc + 4);
        exit_ind(3);
    }
}
/* A-form arithmetic: notes the instruction for the directed-rounding slow path, then the nearest-rounding forms. */
static int fp_arith(uint32_t in, uint32_t pc, int sgl) {
    dir_in = in;
    dir_sgl = sgl;
    dir_rn = 0;
    int r = fp_arith_nearest(in, pc, sgl);
    if (r == 0)
        fp_cr1(in);
    dir_in = 0;
    return r;
}
/* The SR-switch routine, once per code buffer before the blocks (code0), bl from an rfi or mtmsr into DR=1 whose SRs
 * changed in real mode (srgen != srgen_ok): XNU reloads all 16 SRs on every exception from user mode and back, and
 * without it each such return leaves the VM (up to 165 000 lookup exits a second). It looks for a slot the
 * environment published (vs_ok, vs_sr: exactly these 16 SRs, ASIDs current) and installs it as the environment's SR
 * switch does: TTBR0 values for DR=1 (ttbr[1], ttbr[2]), vs_cur, srgen_ok = srgen, icbi_lea = 0. w16 = 1 installed,
 * 0 not (the caller leaves for the environment). Uses x16 x17 x30 (x17 and x30 restored) and v0, v16-v24 (scratch at
 * every site); never the guest or cache registers, whose values the failure path stores again. */
static uint32_t *srsw_fn;
/* Emits the shared segment-register switch: finds the cached slot whose 16 SRs equal the current ones and returns its
 * translation tables; without a match it fails and the engine fills a slot. */
static void srsw_gen(void) {
    srsw_fn = cp;
    E(0x9E670000 | T1 << 5 | 24);
    E(0x9E670000 | T2 << 5 | 0); // fmov d24, x17; fmov d0, x30
    E(0x91000000 | OFF(sr) << 10 | ENV << 5 | T0);
    E(0x4C402800 | T0 << 5 | 16); // add x16, x27, #sr; ld1 {v16-v19.4s}, [x16]
    ldrw(T1, ENV, OFF(vs_ok));
    E(0x91000000 | OFF(vs_sr) << 10 | ENV << 5 | T0);
    uint32_t *loop = cp;
    uint32_t *fail = cp;
    E(0x34000000 | T1); // cbz w17, fail
    uint32_t *skip = cp;
    E(0x36000000 | T1); // tbz w17, #0, next
    E(0x4C402800 | T0 << 5 | 20); // ld1 {v20-v23.4s}, [x16]
    for (int i = 0; i < 4; i++)
        E(0x6EA08C00 | (16u + i) << 16 | (20u + i) << 5 | (20u + i)); // cmeq v20+i, v20+i, v16+i
    E(0x4E201C00 | 21u << 16 | 20u << 5 | 20);
    E(0x4E201C00 | 23u << 16 | 22u << 5 | 22);
    E(0x4E201C00 | 22u << 16 | 20u << 5 | 20);
    E(0x6EB1A800 | 20u << 5 | 20);
    E(0x1E260000 | 20u << 5 | T2); // uminv s20, v20.4s; fmov w30, s20
    uint32_t *found = cp;
    E(0x35000000 | T2); // cbnz w30, found
    fix(skip, cp);
    ubfm(T1, T1, 1, 31);
    E(0x91000000 | 64u << 10 | T0 << 5 | T0);
    b_to(loop); // next slot
    fix(fail, cp);
    movw(T0, 0);
    uint32_t *out = cp;
    E(0);
    fix(found, cp);
    E(0xCB000000 | ENV << 16 | T0 << 5 | T2);
    E(0xD1000000 | OFF(vs_sr) << 10 | T2 << 5 | T2);
    E(0xD3400000 | 6u << 16 | 63u << 10 | T2 << 5 | T2); // w30 = slot
    strw(T2, ENV, OFF(vs_cur));
    E(0x91000000 | OFF(vs_ttbr) << 10 | ENV << 5 | T0);
    E(0x8B000000 | T2 << 16 | 4u << 10 | T0 << 5 | T0);
    E(0xA9400000 | T1 << 10 | T0 << 5 | T0); // ldp x16, x17, [x16]
    strx(T0, ENV, OFF(ttbr) + 8);
    strx(T1, ENV, OFF(ttbr) + 16);
    ldrw(T0, ENV, OFF(srgen));
    strw(T0, ENV, OFF(srgen_ok));
    strw(ZR, ENV, OFF(icbi_lea));
    movw(T0, 1);
    b_at(out, cp);
    E(0x9E660000 | 24u << 5 | T1);
    E(0x9E660000 | 0u << 5 | T2);
    E(0xD65F03C0); // fmov x17, d24; fmov x30, d0; ret
    jit_flush(srsw_fn, cp);
    code0 = cp;
}
/* After "cmp srgen, srgen_ok" at an rfi/mtmsr into DR=1: the branch to patch to the environment exit, taken when the SRs
 * set in real mode are not installed and no published slot has them. */
static uint32_t *sr_site(void) {
    if (!srsw_fn) {
        uint32_t *s = cp;
        E(0x54000000 | NE);
        return s;
    }
    uint32_t *eq = cp;
    E(0x54000000 | EQ);
    uint32_t *bl = cp;
    E(0x94000000u | ((uint32_t)(srsw_fn - bl) & 0x3ffffff));
    uint32_t *s = cp;
    E(0x34000000 | T0);
    fix(eq, cp);
    return s;
}
/* The settle routine, once per code buffer before the blocks (code0): bl from fp_settle_site, w16 = 0 settled, 1 not
 * (the interpreter settles). It dispatches on the recorded kind to that operation's eager form, emitted over CPU.fs_x
 * as its FPR file (A, B, C, D = 0..3) and without the hoisted checks the record already passed; the eager form stores
 * FR, FI, FPRF and clears the record. FPCC written by fcmpu after the operation is put back. Clobbers x16 x17 x30 and
 * v0-v24 (scratch at every site), never the guest or cache registers. */
static void settle_gen(void) {
    static const uint8_t XO[8] = {18, 20, 21, 25, 28, 29, 30, 31};
    uint32_t at = fpr_at;
    int hoist = fp_hoist, checked = fp_checked, guarded = fp_guarded, cache = fcache_active, lazy = fp_lazy_active;
    fpr_at = OFF(fs_x);
    fp_hoist = fp_checked = fp_guarded = 1;
    fcache_active = 0;
    fp_lazy_active = 0;
    owe_gen = 1;
    settle_fn = cp;
    strx(T2, ENV, OFF(fs_lr)); // the return address: the eager forms use x30
    E(0x39400000u | (OFF(fs_kind) + 1) << 10 | ENV << 5 | T1);
    uint32_t *nov = cp;
    E(0x34000000 | T1); // FPCC since?
    ldrw(T1, ENV, OFF(fpscr));
    logi(ANDi, ANDw, T1, T1, 0xF000);
    logi(ORRi, ORRw, T1, T1, 1);
    fix(nov, cp);
    strw(T1, ENV, OFF(fs_save)); // 0, or that FPCC | 1
    E(0x39400000u | OFF(fs_kind) << 10 | ENV << 5 | T0); // ldrb w16: the kind
    uint32_t *wide = cp, xs = OFF(fs_x) / 8;
    E(0x36000000u | 6u << 19 | T0); // tbz w16, #6: the inputs are doubles
    E(0x2D400000 | (xs * 2) << 15 | 1u << 10 | ENV << 5 | 0); // ldp s0, s1: packed singles (fp_record)
    E(0xBD400000 | (xs * 2 + 2) << 10 | ENV << 5 | 2); // ldr s2
    for (uint32_t r = 0; r < 3; r++)
        E(0x1E22C000 | r << 5 | r); // fcvt dR, sR: exact
    E(0x6D000000 | xs << 15 | 1u << 10 | ENV << 5 | 0);
    E(0xFD000000 | (xs + 2) << 10 | ENV << 5 | 2); // stp d0, d1; str d2
    logi(ANDi, ANDw, T0, T0, 0x3f);
    E(0x39000000u | OFF(fs_kind) << 10 | ENV << 5 | T0); // strb: widened, so a failure here leaves doubles to the C settle
    fix(wide, cp);
    E(0x10000000u | 3u << 5 | T2);
    E(0x8B000000 | T0 << 16 | 2u << 10 | T2 << 5 | T2);
    E(0xD61F0000 | T2 << 5); // adr x30, table; add; br
    uint32_t *table = cp;
    cp += 64;
    settle_fail = cp;
    movw(T0, 1);
    ldrx(T2, ENV, OFF(fs_lr));
    E(0xD65F03C0);
    uint32_t *ok = cp;
    ldrw(T0, ENV, OFF(fs_save));
    uint32_t *plain = cp;
    E(0x34000000 | T0);
    ldrw(T1, ENV, OFF(fpscr));
    logi(ANDi, ANDw, T0, T0, 0xF000);
    logi(ANDi, ANDw, T1, T1, ~0xF000u);
    op3(ORRw, T1, T1, T0);
    strw(T1, ENV, OFF(fpscr));
    fix(plain, cp);
    movw(T0, 0);
    ldrx(T2, ENV, OFF(fs_lr));
    E(0xD65F03C0);
    for (unsigned k = 0; k < 64; k++)
        b_at(table + k, settle_fail);
    for (unsigned sgl = 0; sgl < 2; sgl++)
        for (unsigned i = 0; i < 8; i++) {
            if (XO[i] >= 28 && !fma_fast)
                continue; // never recorded (fp_arith)
            b_at(table + (sgl << 5 | XO[i]), cp);
            uint32_t in = (sgl ? 59u : 63u) << 26 | 3u << 21 | 0u << 16 | 1u << 11 | 2u << 6 | (uint32_t)XO[i] << 1;
            if (XO[i] < 28)
                fp_fast(in, 0, (int)sgl);
            else
                fp_fma_fast(in, 0, (int)sgl);
            b_to(ok);
        }
    jit_flush(settle_fn, cp);
    code0 = cp;
    fpr_at = at;
    fp_hoist = hoist;
    fp_checked = checked;
    fp_guarded = guarded;
    fcache_active = cache;
    fp_lazy_active = lazy;
    owe_gen = 0;
}
/* fctiw(z) of a NaN or of a value outside the 32-bit range, as the interpreter's fctiw does it with the enables zero
 * (the guard before it): the saturated integer (0x80000000 for a NaN), VXCVI, VXSNAN for a signalling NaN, FX when
 * one of them is new, VX; FR, FI and FEX zero. UT2004 converts values of 2^31 and more all the time: 567 thousand
 * interpreter entries a run before this. On entry w16 = FPSCR, d0 = the operand, d1 = it rounded to an integer.
 * The NaN's bits come from the FPR file: a register cached as a single has lost a signalling NaN's kind. */
static uint32_t *sat_hi, *sat_lo;
static int sat_d, sat_b;
static uint32_t *fctiw_sat(void) {
    fix(sat_hi, cp);
    fix(sat_lo, cp);
    E(ORRw | T0 << 16 | 31u << 5 | T1); // mov w17, w16: FPSCR before
    E(0x1E602000); // fcmp d0, d0
    uint32_t *nan = cp;
    E(0x54000000 | VS);
    E(0x1e78003eu); // fcvtzs w30, d1: saturates
    uint32_t *join = cp;
    E(0x14000000);
    fix(nan, cp);
    ldrx(T2, ENV, fpr_at + 8u * (uint32_t)sat_b);
    uint32_t *quiet = cp;
    E(0xB7000000 | 19u << 19 | T2); // tbnz x30, #51
    logi(ORRi, ORRw, T0, T0, 0x01000000u); // VXSNAN
    fix(quiet, cp);
    movw(T2, 0x80000000u);
    b_at(join, cp);
    logi(ORRi, ORRw, T0, T0, 0x100); // VXCVI
    E(0x6B00001F | T1 << 16 | T0 << 5); // cmp w16, w17
    uint32_t *old = cp;
    E(0x54000000 | EQ);
    logi(ORRi, ORRw, T0, T0, 0x80000000u); // FX: an exception bit is new
    fix(old, cp);
    logi(ORRi, ORRw, T0, T0, 0x20000000u); // VX
    logi(ANDi, ANDw, T0, T0, ~0x60000u); // FR, FI
    logi(ANDi, ANDw, T0, T0, ~0x40000000u); // FEX: no enable is set
    strw(T0, ENV, OFF(fpscr));
    E(0xB24D3000u | T2 << 5 | T2);
    int out_of_line = fool;
    fool = 1;
    fbits_store(sat_d, T2);
    fool = out_of_line;
    if (dry)
        fcnt[sat_d]--; // counted once, by the hot path
    uint32_t *back = cp;
    E(0x14000000);
    return back;
}
static int fp_xform(uint32_t in, uint32_t pc) { // op 63: fcmpu fcmpo frsp fctiw fctiwz fsel
    int xo = in >> 1 & 0x3ff, d = in >> 21 & 31, a = in >> 16 & 31, b = in >> 11 & 31;
    if ((in >> 1 & 31) == 23) { // fsel leaves FPSCR unchanged
        fp_check(pc);
        fld(0, a);
        fld(1, in >> 6 & 31);
        fld(2, b);
        E(0x1E602008);
        E(0x1E600C00 | 2u << 16 | (uint32_t)GE << 12 | 1u << 5 | 3);
        fst(3, d);
        fp_cr1(in);
        return 0; // fcmp d0, #0; fcsel d3, d1, d2, ge
    }
    if (xo == 0 || xo == 32) { // fcmpu/fcmpo: CR and FPCC
        fp_check(pc);
        nfsl = 0;
        fld(0, a);
        fld(1, b);
        E(0x1E602000 | 1u << 16 | 0u << 5);
        uint32_t *nan = cp;
        E(0x54000000 | VS);
        cset(T0, MI);
        cset(T1, GT);
        cset(T2, EQ);
        E(ORRw | T0 << 16 | 1u << 10 | T1 << 5 | T0);
        E(ORRw | T0 << 16 | 1u << 10 | T2 << 5 | T0);
        ubfm(T0, T0, 31, 30);
        uint32_t *join = cp;
        ldrw(T1, ENV, OFF(fpscr));
        bfm(T1, T0, 20, 3);
        strw(T1, ENV, OFF(fpscr));
        if (fp_lazy_enabled)
            E(0x39000000u | (OFF(fs_kind) + 1) << 10 | ENV << 5 | T0); // strb: this FPCC outlives an owed status
        int f = d >> 2;
        E(0x8B000000 | T0 << 16 | 3u << 10 | ENV << 5 | T2);
        ldrx(f ? T1 : H_CR0, T2, OFF(crtab));
        if (f)
            strx(T1, ENV, OCR(f));
        uint32_t *over = cp;
        E(0x14000000);
        /* A NaN operand, as interp.c's fcmp: unordered (1), VXSNAN for a signalling one (fcmpo: and VXVC), fcmpo of a
         * quiet one VXVC; FX when a bit is new. Enabled exceptions: the interpreter. MacBench's FP test compares NaNs
         * with pi/4 inside MathLib's sin and cos. The bits come from the FPR file (fp_nan_in). */
        fix(nan, cp);
        ldrw(T0, ENV, OFF(fpscr));
        uint32_t en;
        bm32(0xf8, &en);
        E(ANDSi | en | T0 << 5 | ZR);
        fslow(0x54000000 | NE);
        uint32_t *sn[2];
        for (int i = 0; i < 2; i++) {
            E(0x1E602000 | (uint32_t)i << 16 | (uint32_t)i << 5);
            uint32_t *num = cp;
            E(0x54000000 | VC);
            ldrx(T2, ENV, fpr_at + 8u * (uint32_t)(i ? b : a));
            sn[i] = cp;
            E(0xB6000000 | 19u << 19 | T2); // tbz x30, #51: signalling
            fix(num, cp);
        }
        if (xo == 32)
            fp_raise_vx(19); // VXVC: fcmpo of quiet NaNs
        uint32_t *done = cp;
        E(0x14000000);
        fix(sn[0], cp);
        fix(sn[1], cp);
        fp_raise_vx(24); // VXSNAN
        if (xo == 32)
            fp_raise_vx(19);
        b_at(done, cp);
        strw(T0, ENV, OFF(fpscr));
        movw(T0, 1);
        b_to(join);
        fix(fsl[0], cp);
        exit_why(pc, X_INTERP);
        b_at(over, cp);
        return 0;
    }
    if (xo != 12 && xo != 14 && xo != 15)
        return -1;
    fp_check(pc);
    nfsl = 0;
    if (xo != 12)
        fp_settle_site(pc); // fctiw(z) leaves FPRF: the owed status first
    if (!fp_old && fp_round_fast && xo != 12) {
        /* Explicit FRINT modes keep host FPCR=0 for VMX and error-free
         * transforms, while accepting all PPC RN modes for fctiw(z). */
        uint32_t f;
        ldrw(T0, ENV, OFF(fpscr));
        bm32(0xf8, &f); // enables zero (NI passes, as in fp_guard)
        E(ANDSi | f | T0 << 5 | ZR);
        fslow(0x54000000 | NE);
        fld(0, b);
        if (xo == 15)
            E(0x1e65c001u); /* frintz d1,d0 */
        else {
            E(0x1e644001u);
            ubfm(T1, T0, 0, 1); /* nearest, or select RN=1/2/3 */
            uint32_t *rn0 = cp;
            E(0x34000000u | T1);
            uint32_t *rn1 = cp;
            E(0x36000000u | 1u << 19 | T1);
            uint32_t *rn2 = cp;
            E(0x36000000u | T1);
            E(0x1e654001u);
            uint32_t *rnm = cp;
            E(0x14000000u);
            fix(rn2, cp);
            E(0x1e64c001u);
            uint32_t *rnp = cp;
            E(0x14000000u);
            fix(rn1, cp);
            E(0x1e65c001u);
            fix(rn0, cp);
            b_at(rnm, cp);
            b_at(rnp, cp);
        }
        E(0xd2e83c00u | T1);
        E(0x9e670000u | T1 << 5 | 2); /* d2 = 2^31 */
        E(0x1e602000u | 2u << 16 | 1u << 5);
        sat_hi = cp;
        E(0x54000000u | GE);
        E(0x1e614000u | 2u << 5 | 2);
        E(0x1e602000u | 2u << 16 | 1u << 5);
        sat_lo = cp;
        E(0x54000000u | LT); /* includes NaN */
        sat_d = d;
        sat_b = b;
        fp_cold = fctiw_sat; /* out of range or NaN: saturated there, not in the interpreter */
        E(0x1e78003eu); /* fcvtzs w30,d1; range already checked */
        E(0x1e602000u | 1u << 16);
        cset(T1, NE);
        ubfm(T1, T1, 28, 27);
        if (fp_fr_on && xo == 14) { /* FR = |rounded| > |b|; w30 holds the integer: a branch, not cset */
            E(0x1E60C000 | 1u << 5 | 6);
            E(0x1E60C000 | 0u << 5 | 7);
            E(0x1E602000 | 7u << 16 | 6u << 5);
            uint32_t *le = cp;
            E(0x54000000 | LE);
            logi(ORRi, ORRw, T1, T1, 0x20);
            fix(le, cp);
        }
        E(0xB24D3000u | T2 << 5 | T2);
        fbits_store(d, T2);
        fp_done(pc, 0, 0, 0);
        return 0;
    }
    dir_in = xo == 12 ? in : 0;
    dir_sgl = 1;
    dir_rn = 0;
    fp_guard();
    fld(0, b);
    if (xo == 12 && !fp_old && fp_round_fast) {
        /* frsp: one rounding and a value comparison, no serial FPSR access.
         * Tiny nonzero inputs/overflow/NaN retain the exception-aware path. */
        E(0x1e602000u);
        fslow(0x54000000u | VS);
        E(0x1e60c001u);
        E(0x1e602028u);
        uint32_t *zero = cp;
        E(0x54000000u | EQ);
        E(0xd2e70200u | T1);
        E(0x9e670000u | T1 << 5 | 2); /* 2^-126 */
        E(0x1e602000u | 2u << 16 | 1u << 5);
        fslow(0x54000000u | CC);
        fix(zero, cp);
        E(0x1e624003u);
        fexp(1, 3, 0);
        E(0x1e22c063u);
        E(0x1e602000u | 3u << 16);
        cset(T1, NE);
        ubfm(T1, T1, 28, 27);
        if (fp_fr_on) {
            E(0x1E60C000 | 3u << 5 | 6);
            E(0x1E60C000 | 0u << 5 | 7);
            E(0x1E602000 | 7u << 16 | 6u << 5); // |d3| > |d0|
            cset(T2, GT);
            E(ORRw | T2 << 16 | 5u << 10 | T1 << 5 | T1);
        }
        fst(3, d);
        fp_done_kind(pc, 1, 1, 3, 1);
        return 0;
    }
    if (xo == 12) {
        E(0x1E602000 | 0u << 16 | 0u << 5);
        fslow(0x54000000 | VS);
        fpsr_zero();
        E(0x1E624000 | 0u << 5 | 3);
        fpsr_ok(); // frsp
        fr_conv(0);
        E(0x1E22C000 | 3u << 5 | 3);
        fst(3, d);
        fp_done(pc, 1, 1, 3);
        return 0;
    }
    fpsr_zero();
    E((xo == 15 ? 0x1E780000u : 0x1E600000u) | 0u << 5 | T2);
    fpsr_ok(); // fcvtzs / fcvtns w30, d0
    if (xo == 14)
        fr_inexact_slow(); // fctiwz never rounds up
    E(0xB24D3000 | T2 << 5 | T2);
    fbits_store(d, T2);
    fp_done(pc, 0, 0, 0); // | 0xFFF8...; FPRF unchanged
    return 0;
}
/* frsqrte exactly as the interpreter computes it (1/sqrt(b) rounded twice, then to single when that is a normal single;
 * finer than the G4 estimate): b > 0
 * (normal, denormal, +Inf) stays here with the FPSR flags, so FI/XX/FX/FPRF match; zero, negative, NaN (ZX, VXSQRT,
 * NaN rules) and a guarded FPSCR go to the interpreter untouched. stfiwx (in tr, op 31): the low FPR word.
 * Doom 3 timedemo: ~105k frsqrte and ~9k stfiwx interpreter exits per 5 s. Enabled by PT_FP_MORE=1. */
static int fp_more_enabled;
/* frsqrte (PT_FP_MORE): 1/sqrt(b) rounded as the interpreter does (more precise than the G4's estimate); special
 * inputs go to the interpreter. */
static int fp_rsqrte(uint32_t in, uint32_t pc) {
    fp_check(pc);
    nfsl = 0;
    fp_guard();
    fld(0, in >> 11 & 31);
    E(0x1E602008);
    fslow(0x54000000 | LE); // fcmp d0, #0.0: <= 0 or NaN
    fpsr_zero();
    E(0x1E61C001);
    E(0x1E6E1002);
    E(0x1E611843);
    fpsr_ok(); // fsqrt d1, d0; fmov d2, #1.0; fdiv d3, d2, d1
    E(0x1E624000 | 3u << 5 | 3); // fcvt s3, d3: the estimate as a single (interp.c), when it is a normal one
    fexp(1, 3, 1);
    E(0xD53B4420 | T1);          // mrs x17, FPSR: fexp used w17; FI as of the double (the conversion adds none)
    E(0x1E22C000 | 3u << 5 | 3); // fcvt d3, s3
    fst(3, in >> 21 & 31);
    fp_done(pc, 1, 0, 3);
    fp_cr1(in);
    return 0;
}
/* fres (PT_FP_MORE): 1/b rounded once to single, as the interpreter computes it (more precise than the G4's estimate;
 * FR = 0), for a b that is exactly a single: one IEEE single divide. NaN, a b that is no single, zero (DZC), overflow,
 * underflow and a guarded FPSCR go to the interpreter. Doom 3 timedemo in Leopard: up to 977k fres exits per 5 s (u054). */
static int fp_res(uint32_t in, uint32_t pc) {
    fp_check(pc);
    nfsl = 0;
    fp_guard();
    fld(0, in >> 11 & 31);
    E(0x1E624000 | 0u << 5 | 4);
    E(0x1E22C000 | 4u << 5 | 7);
    E(0x1E602000 | 0u << 16 | 7u << 5); // fcvt s4, d0; fcvt d7, s4; fcmp d7, d0
    fslow(0x54000000 | NE);             // no single, or NaN
    fpsr_zero();
    E(0x1E2E1005);
    E(0x1E2418A3); // fmov s5, #1.0; fdiv s3, s5, s4
    fpsr_ok();
    E(0x1E22C000 | 3u << 5 | 3); // fcvt d3, s3
    fst(3, in >> 21 & 31);
    fp_done(pc, 1, 1, 3);
    fp_cr1(in);
    return 0;
}
static int plain_spr(int spr) { // the SPR is a plain word in CPU (read and write have no side effects)
    return spr == 18 || spr == 19 || spr == 26 || spr == 27 || (spr >= 272 && spr <= 275) // DSISR DAR SRR0 SRR1 SPRG0-3
           || ((spr == 256 || spr == 1014) &&
               vm_vec); // VRSAVE (G4, user); MSSCR0 (G4: its idle loop made 26k+26k exits per 5 s)
}
static int plain_rd(int spr) { // SPRs whose read is a plain word in CPU (a write has side effects)
    return plain_spr(spr) || spr == 25 || spr == 287 || spr == 1008 || spr == 1009 || spr == 1017 ||
           (spr >= 528 && spr <= 543);
}
/* VMX scratch v0-v24 does not overlap the write-through FPR cache v25-v31. */
static int vmx_neon_enabled, vmx_mem_enabled, vmx_vscr_enabled, vmx_int2_enabled, vmx_mhadd_enabled, vmx_lvx_q = 1;
static int vmx_checked; // MSR.VEC=0: "VMX unavailable"; checked once a block (only mtmsr changes VEC within one)
/* MSR.VEC = 0 raises VMX unavailable at pc: emitted once a block (vmx_checked). */
static void vmx_check(uint32_t pc) {
    if (jsys && !vmx_checked) {
        vmx_checked = 1;
        unavail(pc, 25, 0xf20);
    }
}
/* VSCR.SAT |= (any byte of vector register v is non-zero), v a scratch NEON register (umaxv, umov w16). */
static void vmx_sat_if_any(unsigned v) {
    E(0x6e30a800u | v << 5 | v);
    E(0x0e013c00u | v << 5 | T0); /* umaxv bV, vV.16b; umov w16, vV.b[0] */
    E(0x7100001fu | T0 << 5);
    cset(T0, NE);
    ldrw(T1, ENV, OFF(vscr));
    op3(ORRw, T1, T1, T0);
    strw(T1, ENV, OFF(vscr));
}
/* Rc: CR6 = all*8 + none*2 (GT = SO = 0) from v0's canonical 0/ff byte masks, as the integer compares. */
static void vmx_cr6(void) {
    E(0x6e31a801u);
    E(0x6e30a800u);
    E(0x0e013c31u);
    E(0x0e013c10u); /* uminv b1, umaxv b0; umov w17, w16 */
    E(0x7100001fu | T1 << 5);
    cset(T1, NE);
    E(0x7100001fu | T0 << 5);
    cset(T0, EQ); /* all true; all false */
    E(ORRw | T1 << 16 | 2u << 10 | T0 << 5 | T0);
    ubfm(T0, T0, 31, 30); /* (all*4 + none) << 1 */
    E(0x8b000000u | T0 << 16 | 3u << 10 | ENV << 5 | T2);
    ldrx(T0, T2, OFF(crtab));
    strx(T0, ENV, OCR(6));
}
/* Saturating VMX integer adds/subs on NEON: the result plus VSCR.SAT when any lane saturated. */
static int vmx_sat(uint32_t in, uint32_t pc) {
    if (!vmx_int2_enabled)
        return -1;
    unsigned xo = in & 2047, lane = xo >> 6 & 3, family = xo & ~0xc0u;
    if (lane > 2 || (family != 0x200 && family != 0x300 && family != 0x600 && family != 0x700))
        return -1;
    unsigned d = in >> 21 & 31, a = in >> 16 & 31, b = in >> 11 & 31;
    vmx_check(pc);
    E(0x3dc00000u | (OFF(vr) / 16 + a) << 10 | ENV << 5);
    E(0x3dc00001u | (OFF(vr) / 16 + b) << 10 | ENV << 5);
    uint32_t reverse = lane == 1 ? 0x4e201800u : lane == 2 ? 0x6e200800u : 0;
    if (reverse) {
        E(reverse);
        E(reverse | 1u << 5 | 1);
    }
    E((family & 0x400 ? 0x6e218402u : 0x4e218402u) | lane << 22); /* wrapping result */
    uint32_t op = family & 0x100 ? 0x4e210c00u : 0x6e210c00u;
    E(op | (family & 0x400 ? 0x2000u : 0) | lane << 22);
    /* QC is not consulted: SAT is sticky iff clamped differs from wrapping.
     * Scalar FP's FPSR paths clear FPSR before use. */
    E(0x6e228c02u);
    E(0x6e205842u);
    vmx_sat_if_any(2);
    if (reverse)
        E(reverse);
    E(0x3d800000u | (OFF(vr) / 16 + d) << 10 | ENV << 5);
    return 0;
}
/* vmhaddshs/vmhraddshs (VA 32/33), as the interpreter: sat16(((a*b [+0x4000]) >> 15) + c) per halfword, VSCR.SAT
 * when any lane clamps. Exact 32-bit products (smull) -> no double saturation. Tiger's Dock magnification ran ~360k
 * interpreter exits/s on these. v0-v5 scratch. Enabled by PT_VMX_MHADD=1. */
static int vmx_mhadd(uint32_t in, uint32_t pc) {
    unsigned d = in >> 21 & 31, a = in >> 16 & 31, b = in >> 11 & 31, c = in >> 6 & 31, q = OFF(vr) / 16;
    uint32_t shr = in & 1 ? 0x4f312400u : 0x4f310400u; /* srshr / sshr .4s, #15 */
    vmx_check(pc);
    E(0x3dc00000u | (q + a) << 10 | ENV << 5);
    E(0x3dc00001u | (q + b) << 10 | ENV << 5);
    E(0x3dc00002u | (q + c) << 10 | ENV << 5);
    E(0x4e201800u);
    E(0x4e201821u);
    E(0x4e201842u); /* rev16: big-endian halfwords -> host */
    E(0x0e61c003u);
    E(0x4e61c004u); /* smull v3.4s, v0.4h, v1.4h; smull2 v4.4s, v0.8h, v1.8h */
    E(shr | 3u << 5 | 3);
    E(shr | 4u << 5 | 4);
    E(0x0e621063u);
    E(0x4e621084u); /* saddw v3.4s, v3.4s, v2.4h; saddw2 v4.4s, v4.4s, v2.8h */
    E(0x0e614860u);
    E(0x4e614880u); /* sqxtn v0.4h, v3.4s; sqxtn2 v0.8h, v4.4s */
    E(0x0e612865u);
    E(0x4e612885u); /* xtn v5.4h, v3.4s; xtn2 v5.8h, v4.4s */
    E(0x6e208ca5u);
    E(0x6e2058a5u);
    vmx_sat_if_any(5); /* cmeq, not: the lanes that saturated */
    E(0x4e201800u);
    E(0x3d800000u | (q + d) << 10 | ENV << 5);
    return 0;
}
/* vmsumshm/vmsumshs (VA 40/41), as the interpreter: per word, the two signed halfword products of a and b plus the
 * word of c, modulo 2^32 (shm) or saturated to signed 32 bits with VSCR.SAT (shs: exact 64-bit sums, sqxtn against xtn).
 * Mac OS 9's sound mixing in Classic ran ~130k interpreter exits/s on these. v0-v7 scratch; with PT_VMX_MHADD=1. */
static int vmx_msum(uint32_t in, uint32_t pc) {
    unsigned d = in >> 21 & 31, a = in >> 16 & 31, b = in >> 11 & 31, c = in >> 6 & 31, q = OFF(vr) / 16;
    vmx_check(pc);
    E(0x3dc00000u | (q + a) << 10 | ENV << 5);
    E(0x3dc00001u | (q + b) << 10 | ENV << 5);
    E(0x3dc00002u | (q + c) << 10 | ENV << 5);
    E(0x4e201800u);
    E(0x4e201821u);
    E(0x6e200842u); /* rev16 v0, v1; rev32 v2: big-endian -> host */
    E(0x0e61c003u);
    E(0x4e61c004u); /* smull v3.4s, v0.4h, v1.4h; smull2 v4.4s, v0.8h, v1.8h */
    if (!(in & 1)) { /* shm */
        E(0x4ea4bc65u);
        E(0x4ea284a5u);
        E(0x6e2008a5u); /* addp v5.4s, v3.4s, v4.4s; add v5.4s, v5.4s, v2.4s; rev32 */
        E(0x3d800005u | (q + d) << 10 | ENV << 5);
        return 0;
    }
    E(0x4ea02863u);
    E(0x4ea02884u); /* saddlp v3.2d, v3.4s; saddlp v4.2d, v4.4s */
    E(0x0f20a446u);
    E(0x4f20a447u); /* sxtl v6.2d, v2.2s; sxtl2 v7.2d, v2.4s */
    E(0x4ee68463u);
    E(0x4ee78484u); /* add v3.2d, v3.2d, v6.2d; add v4.2d, v4.2d, v7.2d */
    E(0x0ea14860u);
    E(0x4ea14880u); /* sqxtn v0.2s, v3.2d; sqxtn2 v0.4s, v4.2d */
    E(0x0ea12865u);
    E(0x4ea12885u); /* xtn v5.2s, v3.2d; xtn2 v5.4s, v4.2d */
    E(0x6e208ca5u);
    E(0x6e2058a5u);
    vmx_sat_if_any(5); /* cmeq, not: the lanes that saturated */
    E(0x6e200800u);
    E(0x3d800000u | (q + d) << 10 | ENV << 5); /* rev32 v0; str */
    return 0;
}
/* The other multiply-sums (VA 36-39), as the interpreter: per word of the result, the products of a and b's byte or
 * halfword elements in that word plus c's word: vmsumubm (unsigned bytes) and vmsummbm (signed a, unsigned b bytes)
 * and vmsumuhm (unsigned halfwords) modulo 2^32; vmsumuhs (unsigned halfwords) saturated with VSCR.SAT, from the exact
 * 64-bit sums (any high half non-zero). v0-v7 scratch; with PT_VMX_INT2=1. */
static int vmx_msum2(uint32_t in, uint32_t pc) {
    unsigned d = in >> 21 & 31, a = in >> 16 & 31, b = in >> 11 & 31, c = in >> 6 & 31, q = OFF(vr) / 16, xo = in & 63;
    vmx_check(pc);
    E(0x3dc00000u | (q + a) << 10 | ENV << 5);
    E(0x3dc00001u | (q + b) << 10 | ENV << 5);
    E(0x3dc00002u | (q + c) << 10 | ENV << 5);
    E(0x6e200842u); /* rev32 v2: c's words -> host */
    if (xo == 36) {
        E(0x2e21c003u);
        E(0x6e21c004u);
        E(0x6e602863u);
        E(0x6e602884u);
    } /* umull, umull2 .8h; uaddlp .4s */
    else if (xo == 37) {
        E(0x0f08a403u);
        E(0x4f08a404u);
        E(0x2f08a425u);
        E(0x6f08a426u); /* sxtl v3, sxtl2 v4 (a); uxtl v5, uxtl2 v6 (b) .8h */
        E(0x4e659c63u);
        E(0x4e669c84u);
        E(0x4e602863u);
        E(0x4e602884u); /* mul .8h (fits: -32640..32385); saddlp .4s */
    } else {
        E(0x4e201800u);
        E(0x4e201821u);
        E(0x2e61c003u);
        E(0x6e61c004u);
    } /* rev16; umull, umull2 .4s */
    if (xo != 39) { /* modulo 2^32 */
        E(0x4ea4bc65u);
        E(0x4ea284a5u);
        E(0x6e2008a5u); /* addp v5.4s, v3, v4; add v5, v5, v2; rev32 */
        E(0x3d800005u | (q + d) << 10 | ENV << 5);
        return 0;
    }
    E(0x6ea02863u);
    E(0x6ea02884u);
    E(0x2f20a446u);
    E(0x6f20a447u); /* uaddlp .2d; uxtl v6, uxtl2 v7 (c) */
    E(0x4ee68463u);
    E(0x4ee78484u); /* add .2d */
    E(0x2ea14860u);
    E(0x6ea14880u); /* uqxtn v0.2s, v3.2d; uqxtn2 v0.4s, v4.2d */
    E(0x0f208465u);
    E(0x4f208485u); /* shrn v5.2s, v3.2d, #32; shrn2: the high halves */
    vmx_sat_if_any(5);
    E(0x6e200800u);
    E(0x3d800000u | (q + d) << 10 | ENV << 5); /* rev32 v0; str */
    return 0;
}
/* vsum4ubs vsum4sbs vsum4shs (VX 0x608/0x708/0x648): per word, b's word plus the bytes (halfwords) of a in that word,
 * saturated (unsigned for ubs) with VSCR.SAT where the saturating add differs from the wrapping one; vsum2sws
 * (0x688: words 1 and 3 = b + a's words 0+1, 2+3) and vsumsws (0x788: word 3 = b + all of a's words), saturated
 * signed from the exact 64-bit sums (VSCR.SAT where the narrowed result widened back differs), other words 0. As the
 * interpreter. v0-v7 scratch; with PT_VMX_INT2=1. */
static int vmx_sum(uint32_t in, uint32_t pc) {
    unsigned d = in >> 21 & 31, a = in >> 16 & 31, b = in >> 11 & 31, q = OFF(vr) / 16, xo = in & 2047;
    vmx_check(pc);
    E(0x3dc00000u | (q + a) << 10 | ENV << 5);
    E(0x3dc00001u | (q + b) << 10 | ENV << 5);
    E(0x6e200821u); /* rev32 v1: b's words -> host */
    if (xo == 0x608 || xo == 0x708 || xo == 0x648) {
        if (xo == 0x608) {
            E(0x6e202802u);
            E(0x6e602842u);
            E(0x6ea20c23u);
        } /* uaddlp .8h, .4s; uqadd v3 = b + sums */
        else if (xo == 0x708) {
            E(0x4e202802u);
            E(0x4e602842u);
            E(0x4ea20c23u);
        } /* saddlp .8h, .4s; sqadd */
        else {
            E(0x4e201800u);
            E(0x4e602802u);
            E(0x4ea20c23u);
        } /* rev16 a; saddlp .4s; sqadd */
        E(0x4ea28424u);
        E(0x6e238c84u);
        E(0x6e205884u); /* add v4 (wrapping); cmeq v4, v3; not */
        vmx_sat_if_any(4);
        E(0x6e200863u);
        E(0x3d800003u | (q + d) << 10 | ENV << 5); /* rev32 v3; str */
        return 0;
    }
    E(0x6e200800u);
    E(0x4ea02802u); /* rev32 v0; saddlp v2.2d, v0.4s: a0+a1, a2+a3 */
    if (xo == 0x788) {
        E(0x5ef1b842u);
        E(0x4e080442u);
    } /* addp d2, v2.2d; dup v2.2d, v2.d[0] */
    E(0x4e815823u);
    E(0x0f20a463u);
    E(0x4ee38442u); /* uzp2 v3.4s = b1, b3; sxtl .2d; add */
    if (xo == 0x788)
        E(0x4e081fe2u); /* ins v2.d[0], xzr: word 1 stays 0 */
    E(0x0ea14844u);
    E(0x0f20a486u);
    E(0x6ee28cc6u);
    E(0x6e2058c6u); /* sqxtn v4.2s; sxtl v6.2d, v4.2s; cmeq .2d; not */
    vmx_sat_if_any(6);
    E(0x6f00e406u);
    E(0x4e8438c0u); /* movi v6, #0; zip1 v0.4s, v6.4s, v4.4s */
    E(0x6e200800u);
    E(0x3d800000u | (q + d) << 10 | ENV << 5); /* rev32 v0; str */
    return 0;
}
/* vrlb vrlh vrlw (VX 0x004/0x044/0x084), as the interpreter: each element rotated left by b's element modulo its
 * width: ushl by s | ushl by s - width (a right shift; by the full width: 0). v0-v5 scratch; with PT_VMX_INT2=1. */
static int vmx_rot(uint32_t in, uint32_t pc) {
    unsigned d = in >> 21 & 31, a = in >> 16 & 31, b = in >> 11 & 31, q = OFF(vr) / 16, lane = in >> 6 & 3;
    static const uint32_t mask[3] = {0x4f00e4e4u, 0x4f0085e4u, 0x4f0007e4u},
                          width[3] = {0x4f00e505u, 0x4f008605u, 0x4f010405u};
    static const uint32_t rev[3] = {0, 0x4e201800u, 0x6e200800u}; /* rev16 / rev32 of v0 */
    vmx_check(pc);
    E(0x3dc00000u | (q + a) << 10 | ENV << 5);
    E(0x3dc00001u | (q + b) << 10 | ENV << 5);
    if (lane) {
        E(rev[lane]);
        E(rev[lane] | 1u << 5 | 1);
    }
    E(mask[lane]);
    E(0x4e241c21u); /* movi v4, #width-1; and v1, v1, v4 */
    E(width[lane]);
    E(0x6e258425u | lane << 22); /* movi v5, #width; sub v5 = s - width */
    E(0x6e214402u | lane << 22);
    E(0x6e254403u | lane << 22);
    E(0x4ea31c42u); /* ushl v2 = a << s; ushl v3; orr */
    if (lane)
        E(rev[lane] | 2u << 5 | 2);
    E(0x3d800002u | (q + d) << 10 | ENV << 5);
    return 0;
}
/* vmladduhm (VA 34: a*b + c per halfword, modulo 2^16) and vsl/vsr (VX 0x1c4/0x2c4: the whole register shifted by
 * vB[15] & 7 bits), as the interpreter. Tiger's Quartz path, desktop idle with Xbench open: 1.7M vmladduhm in the
 * interpreter, which also took the translatable VMX next to them (interpreter batch). v0-v6 scratch. */
static int vmx_mladd_shift(uint32_t in, uint32_t pc) {
    unsigned d = in >> 21 & 31, a = in >> 16 & 31, b = in >> 11 & 31, c = in >> 6 & 31, q = OFF(vr) / 16;
    vmx_check(pc);
    E(0x3dc00000u | (q + a) << 10 | ENV << 5);
    E(0x3dc00001u | (q + b) << 10 | ENV << 5); /* ldr q0, VR[a]; ldr q1, VR[b] */
    if ((in & 63) == 34) {
        E(0x3dc00002u | (q + c) << 10 | ENV << 5); /* ldr q2, VR[c] */
        E(0x4e201800u);
        E(0x4e201821u);
        E(0x4e201842u); /* rev16: big-endian halfwords -> host */
        E(0x4e619402u);
        E(0x4e201842u); /* mla v2.8h, v0.8h, v1.8h; rev16 */
        E(0x3d800002u | (q + d) << 10 | ENV << 5);
        return 0;
    }
    int left = (in & 2047) == 0x1c4;
    E(0x0e1f3c30u);
    logi(ANDi, ANDw, T0, T0, 7); /* w16 = vB byte 15 & 7 */
    if (left)
        E(0x51002000u | T0 << 5 | T1); /* w17 = sh - 8 */
    else {
        movw(T1, 8);
        E(0x4b000000u | T0 << 16 | T1 << 5 | T1);
        E(0x4b0003e0u | T0 << 16 | T0);
    } /* w17 = 8 - sh; w16 = -sh */
    E(0x4e010c02u | T0 << 5);
    E(0x4e010c06u | T1 << 5);
    E(0x6f00e404u); /* dup v2, w16; dup v6, w17; v4 = 0 */
    E(left ? 0x6e040803u : 0x6e007883u); /* ext: v3[i] = a[i+1] / a[i-1] */
    E(0x6e224405u);
    E(0x6e264463u);
    E(0x4ea31ca5u); /* ushl v5, v0, v2; ushl v3, v3, v6; orr */
    E(0x3d800005u | (q + d) << 10 | ENV << 5);
    return 0;
}
/* Saturating packs vpkuhus vpkuwus vpkshus vpkswus vpkshss vpkswss (VX 0x08e-0x1ce, PT_VMX_INT2), as the
 * interpreter: narrow a into the low half and b into the high half with saturation (uqxtn/sqxtun/sqxtn); VSCR.SAT
 * when widening the result back changes any element. Dock magnification hits vpkshus after vmhraddshs. */
static int vmx_pack(uint32_t in, uint32_t pc) {
    unsigned xo = in & 2047, w = xo >> 6 & 1, mode = xo & ~0x40u, d = in >> 21 & 31, a = in >> 16 & 31,
             b = in >> 11 & 31, q = OFF(vr) / 16;
    uint32_t rev = w ? 0x6e200800u : 0x4e201800u; /* rev32 / rev16 */
    uint32_t nar = (mode == 0x08e ? 0x2e214800u : mode == 0x10e ? 0x2e212800u : 0x0e214800u) | w << 22;
    uint32_t wid = (mode == 0x18e ? 0x0f00a400u : 0x2f00a400u) | (w ? 0x00100000u : 0x00080000u); /* sshll / ushll #0 */
    uint32_t eq = 0x6e208c00u | (w ? 0x00800000u : 0x00400000u); /* cmeq .4s / .8h */
    vmx_check(pc);
    E(0x3dc00000u | (q + a) << 10 | ENV << 5);
    E(0x3dc00001u | (q + b) << 10 | ENV << 5);
    E(rev);
    E(rev | 1u << 5 | 1);
    E(nar | 2);
    E(nar | 0x40000000u | 1u << 5 | 2);
    E(wid | 2u << 5 | 3);
    E(wid | 0x40000000u | 2u << 5 | 4);
    E(eq | 3u << 5 | 3);
    E(eq | 1u << 16 | 4u << 5 | 4);
    E(0x4e241c63u);
    E(0x6e205863u);
    vmx_sat_if_any(3); /* and, not: the elements that changed */
    if (w)
        E(0x4e201842u); /* halfword results to big-endian */
    E(0x3d800002u | (q + d) << 10 | ENV << 5);
    return 0;
}
/* The integer VR cache (blocks without the FP one, vme < 0): a VR that vmx_neon reads twice or more is kept, as its
 * canonical big-endian bytes, in a NEON register for the block, loaded in the prologue (before loop_start: a self-loop
 * keeps it). vmx_neon reads its operands from there instead of the VR file (a mov, not a load: the dependency chain
 * leaves memory - u375: VP9 4x4 MC ran 6x slower than its C version, its hot block 211 loads and stores of 527
 * instructions) and writes its result to both: write-through, so exits, DSIs and every other reader or writer see the
 * file as before. Any other writer of a cached VR (vr_wrote) reloads it. Registers: v10-v15 and what the FPR cache
 * left of v25-v31 (as vr_plan). PT_VMX_VR_CACHE=0: off. */
static int8_t nmap[32]; // the VR's register in this block, -1: not cached
static int nscore[32], nwrote; // pass 1: vmx_neon reads per VR; nwrote: vmx_neon wrote the instruction's VR itself
/* Integer VMX instructions through the table in vmx_neon.h (logic, add/sub, compares, merges, shifts, splats,
 * permutes, packs). */
static int vmx_neon(uint32_t in, uint32_t pc) {
    unsigned original = in & 2047, family = original & ~0xc0u;
    if (!vmx_int2_enabled && ((original & 63) == 14 || (original & 63) == 8 || family == 0x402 || family == 0x502 ||
                              ((original & 63) == 6 && family != 0x006)))
        return -1;
    if (!vmx_sat(in, pc))
        return 0;
    uint32_t words[PT_VMX_NEON_WORDS];
    unsigned n = pt_vmx_neon_emit(words, in, OFF(vr), ENV);
    if (!n)
        return -1;
    vmx_check(pc);
    const uint32_t ld = 0x3dc00000u | ENV << 5, st = 0x3d800000u | ENV << 5, q0 = OFF(vr) / 16;
    for (unsigned i = 0; i < n; i++) {
        uint32_t w = words[i], g = (w >> 10 & 0xfff) - q0;
        if ((w & 0xffc003e0u) == ld && g < 32) { // ldr qT, VR g: the cached register instead
            if (dry)
                nscore[g]++;
            else if (nmap[g] >= 0) {
                E(0x4ea01c00u | (unsigned)nmap[g] << 16 | (unsigned)nmap[g] << 5 | (w & 31)); // mov vT, vH
                continue;
            }
        }
        E(w);
        if ((w & 0xffc003e0u) == st && g < 32 && !dry && nmap[g] >= 0) // str qT, VR g: the cache too
            E(0x4ea01c00u | (w & 31) << 16 | (w & 31) << 5 | (unsigned)nmap[g]); // mov vH, vT
    }
    nwrote = 1;
    unsigned xo = in & 2047, cmp = xo & ~0x400u, cb = cmp & ~0xc0u;
    if ((xo & 0x400) && (cmp & 63) == 6 && ((cmp >> 6) & 3) < 3 && (cb == 6 || cb == 0x206 || cb == 0x306))
        vmx_cr6();
    return 0;
}
/* An instruction r_emit translates in the block's VR registers (rc_on): 1, else 0 (r_flush, the old path, r_reload). */
static int r_emit(uint32_t in, uint32_t pc, int probe);
static void r_mov(unsigned d, unsigned n) {
    if (d != n)
        E(0x4ea01c00u | n << 16 | n << 5 | d); // mov vD.16b, vN.16b
}
static void lvsl_base(unsigned r) { // q0 = the table (r: reversed); x17
    uintptr_t a = (uintptr_t)(lvsl_tab + 4 * r);
    int64_t pd = (int64_t)(a >> 12) - (int64_t)((uintptr_t)cp >> 12);
    E(0x90000000u | (uint32_t)(pd & 3) << 29 | (uint32_t)(pd >> 2 & 0x7ffff) << 5 | T1); // adrp x17, the table
    E(0x3dc00000u | (uint32_t)(a & 0xfff) / 16 << 10 | T1 << 5); // ldr q0, [x17, #lo12]
}
static unsigned r_fields(uint32_t in) { // op 4: which of A (1), B (2), C (4) name a VR
    unsigned xo = in & 2047, va = in & 63;
    if (va >= 32 && va < 48)
        return 7;
    if (xo == 780 || xo == 844 || xo == 908) // vspltis
        return 0;
    if (xo == 524 || xo == 588 || xo == 652 || xo == 526 || xo == 590 || xo == 654 || xo == 718) // vsplt, vupk
        return 2;
    return 3;
}
static unsigned r_src(unsigned g, unsigned s, unsigned real) { // VR g's register; without one, loaded into vS
    if (rmap[g] >= 0)
        return (unsigned)rmap[g];
    if (real) {
        E(0x3dc00000u | (OFF(vr) / 16 + g) << 10 | ENV << 5 | s);
        E(0x4e0f0000u | s << 5 | s); // tbl vS, {vS}, v15: reversed
    }
    return s;
}
/* VMX instructions with the reversed-byte registers. probe: only whether it is one of them. v0-v6 scratch. */
static int r_emit(uint32_t in, uint32_t pc, int probe) {
    if (in >> 26 == 31) { // lvx lvxl stvx stvxl lvsl lvsr: the register in reversed byte order directly
        unsigned x = in >> 1 & 0x3ff, v = in >> 21 & 31, ga = in >> 16 & 31, gb = in >> 11 & 31;
        int ls = x == 6 || x == 38, ld = x == 103 || x == 359, stq = x == 231 || x == 487;
        int le = x == 7 || x == 39 || x == 71; // lvebx lvehx lvewx
        if (!(ls || ld || stq || le) || !(jmsr & MSR_VEC) || !vmx_mem_enabled || ((ls || le) && !vmx_int2_enabled))
            return 0;
        if (probe)
            return 1;
        unsigned H = (unsigned)rmap[v];
        vmx_check(pc);
        int e = ea_x((int)ga, (int)gb);
        if (ls) { /* lvsl: byte k = sh + k, lvsr: 16 - sh + k; here lane j holds byte 15 - j - v15's lane j (r_plan), so
                   * no table load: 3 instructions for lvsl, not 6 (dav1d's vec_xl: lvsl, lvx, lvx, vperm per load) */
            logi(ANDi, ANDw, T0, e, 15);
            if (x == 38) {
                movw(T1, 16);
                op3(SUBw, T0, T1, T0);
            }
            E(0x4e010e01u); // dup v1.16b, w16
            E(0x4e218400u | 15u << 5 | H); // add vH.16b, v15.16b, v1.16b
            return 1;
        }
        if (le) { /* the element into its lanes, the other bytes as they were. The old path stored it into CPU.vr and
            * the VR's next reader loaded all 16 bytes behind that narrow store, which cannot be forwarded: a row of
            * vec_splats(x) - stb, lvebx, vspltb, stvx - took 15 cycles (vp9's hor predictors, 4 times slower than C).
            * Lane j holds byte 15 - j, which is v15's lane j: the element's bytes are where that equals the address's
            * low bits. */
            unsigned n = x == 7 ? 1 : x == 39 ? 2 : 4;
            mov32(T0, e);
            logi(ANDi, ANDw, T0, T0, ~(n - 1));
            mem(1, (int)n, T1, (Addr){T0, 0});
            if (n == 4)
                E(REVw | T1 << 5 | T1);
            else if (n == 2)
                E(0x5ac00400u | T1 << 5 | T1); // rev16 w17: the element's value, as a lane holds it
            E((n == 1 ? 0x4e010c00u : n == 2 ? 0x4e020c00u : 0x4e040c00u) | T1 << 5 | 0); // dup v0, w17
            logi(ANDi, ANDw, T2, T0, 15);
            E(0x4e010c00u | T2 << 5 | 1); // dup v1.16b, w30: the element's first byte in the VR
            if (n > 1) {
                E(0x4f07e400u | (n == 2 ? 0x1eu : 0x1cu) << 5 | 2); // movi v2.16b, #0xfe / #0xfc
                E(0x4e201c00u | 2u << 16 | 15u << 5 | 2); // and v2.16b, v15.16b, v2.16b: each lane's element
            }
            E(0x6e208c00u | (n > 1 ? 2u : 15u) << 16 | 1u << 5 | 1); // cmeq v1.16b, v1.16b, v2 / v15
            E(0x6ea01c00u | 1u << 16 | 0u << 5 | H); // bit vH.16b, v0.16b, v1.16b
            return 1;
        }
        logi(ANDi, ANDw, T0, e, ~15u);
        if (!zbase)
            E(0x8B204000 | T0 << 16 | (uint32_t)sm_base(T0, 16, !ld, -1) << 5 |
              T0); // add x16, x28, w16, uxtw (a store's bytes are not ready at the lookup: a device store faults)
        /* One 16-byte access and a byte reversal through v15 (2 instructions; two 8-byte accesses, rev and the moves
         * between GPRs and the vector register took 6): a vector loop of dav1d's shape ran 26-29% faster (b6-c260,
         * vmx-prep fixture). A device access has no syndrome (ISV) then: hvf.c does an LDR/STR Q to a device as two
         * 8-byte accesses; guarded VRAM retries the access as before. */
        if (ld) {
            E(0x3dc00000u | T0 << 5 | H); // ldr qH, [x16]
            E(0x4e0f0000u | H << 5 | H); // tbl vH.16b, {vH.16b}, v15.16b: lanes reversed
        } else if (!(rdirty >> v & 1)) { // not written in the block: CPU.vr holds its bytes in memory order, and
            ldrx(T1, ENV, OFF(vr) + 16u * v); // the VR-file path's two loads cost less than umov + rev a store (a
            ldrx(T2, ENV, OFF(vr) + 16u * v + 8); // loop of nothing but stvx ran 15% slower: vp9's dc predictors, u405)
            E(0xF9000000 | T0 << 5 | T1);
            E(0xF9000400 | T0 << 5 | T2);
        } else {
            E(0x4e0f0000u | H << 5 | 0); // tbl v0.16b, {vH.16b}, v15.16b: memory order
            E(0x3d800000u | T0 << 5 | 0); // str q0, [x16]
        }
        return 1;
    }
    if (in >> 26 != 4 || !vmx_neon_enabled || !vmx_int2_enabled || !(jmsr & MSR_VEC))
        return 0;
    unsigned d = in >> 21 & 31, a = in >> 16 & 31, b = in >> 11 & 31, c = in >> 6 & 31, xo = in & 2047, va = in & 63;
    unsigned lane = xo >> 6 & 3, family = xo & ~0xc0u, rc = xo & 0x400, cmpf = (xo & ~0x400u) & ~0xc0u;
    unsigned D = 0, A = 0, B = 0, C = 0;
    if (!probe) {
        vmx_check(pc);
        unsigned f = r_fields(in);
        D = rmap[d] < 0 ? 4 : (unsigned)rmap[d];
        A = r_src(a, 4, f & 1), B = r_src(b, 5, f & 2), C = r_src(c, 6, f & 4);
    }
#define OK(cond)                                                                                                        \
    do {                                                                                                               \
        if (!(cond))                                                                                                   \
            return 0;                                                                                                  \
        if (probe)                                                                                                     \
            return 1;                                                                                                  \
    } while (0)
    if (va >= 32 && va < 48) { // VA form
        switch (va) {
        case 34: // vmladduhm: a*b + c, halfwords modulo
            OK(1);
            r_mov(0, C);
            E(0x4e609400u | B << 16 | A << 5 | 0); // mla v0.8h, vA.8h, vB.8h
            r_mov(D, 0);
            return 1;
        case 36: // vmsumubm: c + the sums of a word's four byte products (a word's bytes stay together here)
            OK(1);
            E(0x2e20c000u | B << 16 | A << 5 | 0); // umull v0.8h, vA.8b, vB.8b
            E(0x6e20c000u | B << 16 | A << 5 | 1); // umull2 v1.8h
            E(0x6e602800u); // uaddlp v0.4s, v0.8h
            E(0x6e602821u); // uaddlp v1.4s, v1.8h
            E(0x4ea1bc00u); // addp v0.4s, v0.4s, v1.4s
            E(0x4ea08400u | C << 16 | 0 << 5 | D); // add vD.4s, v0.4s, vC.4s
            return 1;
        case 37: // vmsummbm: signed a bytes times unsigned b bytes (each product fits 16 bits)
            OK(1);
            E(0x0f08a400u | A << 5 | 0); // sxtl v0.8h, vA.8b
            E(0x2f08a400u | B << 5 | 2); // uxtl v2.8h, vB.8b
            E(0x4e629c00u); // mul v0.8h, v0.8h, v2.8h
            E(0x4f08a400u | A << 5 | 1); // sxtl2 v1.8h, vA.16b
            E(0x6f08a400u | B << 5 | 2); // uxtl2 v2.8h, vB.16b
            E(0x4e629c21u); // mul v1.8h, v1.8h, v2.8h
            E(0x4e602800u); // saddlp v0.4s, v0.8h
            E(0x4e602821u); // saddlp v1.4s, v1.8h
            E(0x4ea1bc00u); // addp v0.4s, v0.4s, v1.4s
            E(0x4ea08400u | C << 16 | 0 << 5 | D); // add vD.4s, v0.4s, vC.4s
            return 1;
        case 39: // vmsumuhs, vmsumshs: the sums in 64 bits, narrowed with saturation; VSCR.SAT where one saturated
        case 41: {
            OK(1);
            int sg = va == 41;
            E((sg ? 0x0e60c000u : 0x2e60c000u) | B << 16 | A << 5 | 0); // smull / umull v0.4s, vA.4h, vB.4h
            E((sg ? 0x4e60c000u : 0x6e60c000u) | B << 16 | A << 5 | 1); // smull2 / umull2 v1.4s
            E(sg ? 0x4ea02800u : 0x6ea02800u); // saddlp / uaddlp v0.2d, v0.4s: words 0, 1 (lanes here)
            E(sg ? 0x4ea02821u : 0x6ea02821u); // v1.2d: words 2, 3
            E((sg ? 0x0f20a400u : 0x2f20a400u) | C << 5 | 2); // sxtl / uxtl v2.2d, vC.2s
            E(0x4ee28400u); // add v0.2d, v0.2d, v2.2d
            E((sg ? 0x4f20a400u : 0x6f20a400u) | C << 5 | 2); // sxtl2 / uxtl2 v2.2d, vC.4s
            E(0x4ee28421u); // add v1.2d, v1.2d, v2.2d
            E(sg ? 0x0ea14802u : 0x2ea14802u); // sqxtn / uqxtn v2.2s, v0.2d
            E(sg ? 0x4ea14822u : 0x6ea14822u); // sqxtn2 / uqxtn2 v2.4s, v1.2d
            if (sg) { // saturated: the narrowed value widened back differs
                E(0x0f20a443u); // sxtl v3.2d, v2.2s
                E(0x6ee08c63u); // cmeq v3.2d, v3.2d, v0.2d
                E(0x4f20a440u); // sxtl2 v0.2d, v2.4s
                E(0x6ee18c00u); // cmeq v0.2d, v0.2d, v1.2d
                E(0x4e201c63u); // and v3, v3, v0
                E(0x6e205863u); // mvn v3, v3
            } else { // saturated: a sum above 32 bits
                E(0x6f600403u); // ushr v3.2d, v0.2d, #32
                E(0x6f600420u); // ushr v0.2d, v1.2d, #32
                E(0x4ea01c63u); // orr v3, v3, v0
            }
            r_mov(D, 2);
            vmx_sat_if_any(3);
            return 1;
        }
        case 38: // vmsumuhm
        case 40: // vmsumshm
            OK(1);
            E((va == 38 ? 0x2e60c000u : 0x0e60c000u) | B << 16 | A << 5 | 0); // umull / smull v0.4s, vA.4h, vB.4h
            E((va == 38 ? 0x6e60c000u : 0x4e60c000u) | B << 16 | A << 5 | 1); // umull2 / smull2 v1.4s
            E(0x4ea1bc00u); // addp v0.4s, v0.4s, v1.4s
            E(0x4ea08400u | C << 16 | 0 << 5 | D); // add vD.4s, v0.4s, vC.4s
            return 1;
        case 42: // vsel: (c & b) | (~c & a)
            OK(1);
            r_mov(0, C);
            E(0x6e601c00u | A << 16 | B << 5 | 0); // bsl v0.16b, vB.16b, vA.16b
            r_mov(D, 0);
            return 1;
        case 43: // vperm: TBL over {b, a} with index 31 - (c & 31)
            OK(1);
            r_mov(0, B);
            r_mov(1, A);
            E(0x4f00e7e3u); // movi v3.16b, #31
            E(0x4e601c62u | C << 16); // bic v2.16b, v3.16b, vC.16b
            E(0x4e022000u | D); // tbl vD.16b, {v0.16b, v1.16b}, v2.16b
            return 1;
        case 44: { // vsldoi: (a || b) from byte sh
            unsigned sh = c & 15;
            OK(!(c & 16));
            if (!sh)
                r_mov(D, A);
            else
                E(0x6e000000u | A << 16 | (16 - sh) << 11 | B << 5 | D); // ext vD, vB, vA, #(16 - sh)
            return 1;
        }
        default:
            return 0;
        }
    }
    switch (xo) {
    case 0x404: OK(1); E(0x4e201c00u | B << 16 | A << 5 | D); return 1; // vand
    case 0x444: OK(1); E(0x4e601c00u | B << 16 | A << 5 | D); return 1; // vandc: bic
    case 0x484: OK(1); E(0x4ea01c00u | B << 16 | A << 5 | D); return 1; // vor
    case 0x4c4: OK(1); E(0x6e201c00u | B << 16 | A << 5 | D); return 1; // vxor
    case 0x504: // vnor
        OK(1);
        E(0x4ea01c00u | B << 16 | A << 5 | 0);
        E(0x6e205800u | 0u << 5 | D); // not
        return 1;
    case 0x00e: case 0x04e: // vpkuhum vpkuwum: the low halves of b's elements, then a's
        OK(1);
        E((xo == 0x04e ? 0x0e612800u : 0x0e212800u) | B << 5 | 0); // xtn v0
        E((xo == 0x04e ? 0x4e612800u : 0x4e212800u) | A << 5 | 0); // xtn2 v0
        r_mov(D, 0);
        return 1;
    case 0x08e: case 0x10e: case 0x18e: case 0x0ce: case 0x14e: case 0x1ce: { // saturating packs, VSCR.SAT
        OK(1);
        unsigned w = xo & 0x40, us = xo == 0x08e || xo == 0x0ce, su = xo == 0x10e || xo == 0x14e;
        uint32_t n1 = us ? 0x2e214800u : su ? 0x2e212800u : 0x0e214800u; // uqxtn, sqxtun, sqxtn
        if (w)
            n1 |= 1u << 22;
        E(n1 | B << 5 | 0);
        E(n1 | 0x40000000u | A << 5 | 0); // ...2: a's into the upper half
        uint32_t wid = (us || su ? 0x2f00a400u : 0x0f00a400u) | (w ? 0x00100000u : 0x00080000u); // uxtl / sxtl
        E(wid | 0u << 5 | 1);
        E(wid | 0x40000000u | 0u << 5 | 2); // ...2
        uint32_t eq = 0x6e208c00u | (w ? 0x00800000u : 0x00400000u); // cmeq .4s / .8h
        E(eq | B << 16 | 1u << 5 | 1);
        E(eq | A << 16 | 2u << 5 | 2);
        E(0x4e221c21u); // and v1, v1, v2
        E(0x6e205821u); // not v1
        vmx_sat_if_any(1);
        r_mov(D, 0);
        return 1;
    }
    case 0x20e: case 0x28e: case 0x24e: case 0x2ce: { // vupkhsb vupklsb vupkhsh vupklsh: high = the upper lanes here
        OK(a == 0);
        uint32_t op = (xo & 0x40 ? 0x0f10a400u : 0x0f08a400u) | (xo & 0x80 ? 0 : 0x40000000u);
        E(op | B << 5 | D);
        return 1;
    }
    default:
        break;
    }
    if (lane > 2)
        return 0;
    switch (xo) {
    case 0x608: // vsum4ubs, vsum4sbs, vsum4shs: a word's bytes (halfwords) summed, plus b's word, saturated
    case 0x708:
    case 0x648: {
        OK(1);
        int sg = xo != 0x608;
        if (xo == 0x648)
            E(0x4e602800u | A << 5); // saddlp v0.4s, vA.8h
        else {
            E((sg ? 0x4e202800u : 0x6e202800u) | A << 5); // saddlp / uaddlp v0.8h, vA.16b
            E(sg ? 0x4e602800u : 0x6e602800u); // v0.4s, v0.8h
        }
        E(0x4ea08401u | B << 16); // add v1.4s, v0.4s, vB.4s: wrapping
        E((sg ? 0x4ea00c02u : 0x6ea00c02u) | B << 16); // sqadd / uqadd v2.4s, v0.4s, vB.4s
        E(0x6ea28c21u); // cmeq v1.4s, v1.4s, v2.4s
        E(0x6e205821u); // mvn v1: lanes that saturated
        r_mov(D, 2);
        vmx_sat_if_any(1);
        return 1;
    }
    case 0x788: // vsumsws: word 3 (lane 0 here) = sat(a's four words + b's word 3), the others 0
        OK(1);
        E(0x4eb03800u | A << 5); // saddlv d0, vA.4s
        E(0x0f20a401u | B << 5); // sxtl v1.2d, vB.2s: lane 0
        E(0x5ee18400u); // add d0, d0, d1
        E(0x5ea14802u); // sqxtn s2, d0 (the rest of v2 zero)
        E(0x0f20a443u); // sxtl v3.2d, v2.2s
        E(0x7ee08c63u); // cmeq d3, d3, d0
        E(0x2e205863u); // mvn v3.8b, v3.8b (upper half zero)
        r_mov(D, 2);
        vmx_sat_if_any(3);
        return 1;
    case 0x688: // vsum2sws: words 1, 3 (lanes 2, 0 here) = sat(a's words 0+1, 2+3 + b's words 1, 3), words 0, 2 zero
        OK(1);
        E(0x4ea02800u | A << 5); // saddlp v0.2d, vA.4s: lanes 0+1, 2+3
        E(0x4f605401u | B << 5); // shl v1.2d, vB.2d, #32
        E(0x4f600421u); // sshr v1.2d, v1.2d, #32: lanes 0 and 2 sign-extended
        E(0x4ee18400u); // add v0.2d, v0.2d, v1.2d
        E(0x0ea14802u); // sqxtn v2.2s, v0.2d
        E(0x0f20a443u); // sxtl v3.2d, v2.2s
        E(0x6ee08c63u); // cmeq v3.2d, v3.2d, v0.2d
        E(0x6e205863u); // mvn v3, v3
        E(0x2f20a442u); // uxtl v2.2d, v2.2s: each sum in its lane, the odd lanes zero
        r_mov(D, 2);
        vmx_sat_if_any(3);
        return 1;
    }
    switch (family) {
    case 0x000: OK(1); E((0x4e208400u | lane << 22) | B << 16 | A << 5 | D); return 1; // vaddu*m
    case 0x400: OK(1); E((0x6e208400u | lane << 22) | B << 16 | A << 5 | D); return 1; // vsubu*m
    case 0x002: OK(1); E((0x6e206400u | lane << 22) | B << 16 | A << 5 | D); return 1; // vmaxu*
    case 0x102: OK(1); E((0x4e206400u | lane << 22) | B << 16 | A << 5 | D); return 1; // vmaxs*
    case 0x202: OK(1); E((0x6e206c00u | lane << 22) | B << 16 | A << 5 | D); return 1; // vminu*
    case 0x302: OK(1); E((0x4e206c00u | lane << 22) | B << 16 | A << 5 | D); return 1; // vmins*
    case 0x402: OK(1); E((0x6e201400u | lane << 22) | B << 16 | A << 5 | D); return 1; // vavgu*
    case 0x502: OK(1); E((0x4e201400u | lane << 22) | B << 16 | A << 5 | D); return 1; // vavgs*
    case 0x200: case 0x300: case 0x600: case 0x700: { // vaddu*s vadds*s vsubu*s vsubs*s: VSCR.SAT
        OK(1);
        E((family & 0x400 ? 0x6e208400u : 0x4e208400u) | lane << 22 | B << 16 | A << 5 | 0); // wrapping
        uint32_t op = (family & 0x100 ? 0x4e200c00u : 0x6e200c00u) | (family & 0x400 ? 0x2000u : 0);
        E(op | lane << 22 | B << 16 | A << 5 | 1); // saturating
        E(0x6e218c02u); // cmeq v2.16b, v0.16b, v1.16b
        E(0x6e205842u); // not v2
        vmx_sat_if_any(2);
        r_mov(D, 1);
        return 1;
    }
    case 0x104: case 0x204: case 0x304: { // vsl* vsr* vsra*: per element, the count modulo the width
        OK(1);
        E(lane == 0 ? 0x4f00e4e1u : lane == 1 ? 0x4f0085e1u : 0x4f0007e1u); // movi v1, #7 / #15 / #31
        E(0x4e201c21u | B << 16); // and v1, v1, vB
        if (family != 0x104)
            E(0x6e20b821u | lane << 22); // neg v1
        E((family == 0x304 ? 0x4e204400u : 0x6e204400u) | lane << 22 | 1u << 16 | A << 5 | D); // sshl / ushl
        return 1;
    }
    case 0x00c: OK(1); E((0x4e007800u | lane << 22) | A << 16 | B << 5 | D); return 1; // vmrgh*: zip2 b, a
    case 0x10c: OK(1); E((0x4e003800u | lane << 22) | A << 16 | B << 5 | D); return 1; // vmrgl*: zip1 b, a
    case 0x20c: { // vsplt*: element a, lane n-1-a here
        unsigned n = 16u >> lane;
        OK(a < n);
        E(0x4e000400u | (((n - 1 - a) << (lane + 1)) | 1u << lane) << 16 | B << 5 | D);
        return 1;
    }
    case 0x30c: { // vspltis*: native lanes here
        OK(b == 0);
        int imm = a < 16 ? (int)a : (int)a - 32;
        if (lane == 0) {
            unsigned u = (unsigned)imm & 255;
            E(0x4f00e400u | (u >> 5) << 16 | (u & 31) << 5 | D);
        } else {
            unsigned u = (unsigned)(imm < 0 ? ~imm : imm) & 255;
            E((lane == 1 ? 0x4f008400u : 0x4f000400u) | (imm < 0 ? 1u << 29 : 0) | (u >> 5) << 16 | (u & 31) << 5 | D);
        }
        return 1;
    }
    default:
        break;
    }
    if ((xo & 63) == 8 && lane < 2 && family <= 0x308) { // vmule* vmulo*: even elements are the odd lanes here
        OK(1);
        uint32_t uzp = (family & 0x200 ? 0x4e005800u : 0x4e001800u) | lane << 22; // vmule: uzp2; vmulo: uzp1
        E(uzp | A << 16 | A << 5 | 0);
        E(uzp | B << 16 | B << 5 | 1);
        E((family & 0x100 ? 0x0e20c000u : 0x2e20c000u) | lane << 22 | 1u << 16 | 0u << 5 | D); // smull / umull
        return 1;
    }
    if (cmpf == 0x006 || cmpf == 0x206 || cmpf == 0x306) { // vcmpequ* vcmpgtu* vcmpgts* (.)
        unsigned l = (xo & ~0x400u) >> 6 & 3;
        OK(l < 3);
        uint32_t op = cmpf == 0x006 ? 0x6e208c00u : cmpf == 0x206 ? 0x6e203400u : 0x4e203400u;
        E(op | l << 22 | B << 16 | A << 5 | D);
        if (rc) {
            r_mov(0, D);
            vmx_cr6();
        }
        return 1;
    }
#undef OK
    return 0;
}
/* VMX instructions: 31 with these extended opcodes (loads and stores of VRs) and all of opcode 4. */
static int r_vmx(uint32_t in) {
    unsigned op = in >> 26, xo = in >> 1 & 0x3ff;
    return op == 4 || (op == 31 && (xo == 6 || xo == 38 || xo == 7 || xo == 39 || xo == 71 || xo == 103 || xo == 359 ||
                                     xo == 135 || xo == 167 || xo == 199 || xo == 231 || xo == 487));
}
static int r_writes(uint32_t in) { // the instruction writes VR d
    unsigned op = in >> 26, xo = in >> 1 & 0x3ff;
    return op == 4 ? (in & 2047) != 0x644
                   : xo == 6 || xo == 38 || xo == 7 || xo == 39 || xo == 71 || xo == 103 || xo == 359;
}
static void r_flush(void) { // the dirty registers to CPU.vr: an instruction of the old path reads the file
    for (unsigned g = 0; g < 32; g++)
        if (rdirty >> g & 1)
            r_store(g, 0);
    rdirty = 0;
}
static void r_reload(unsigned g) { // CPU.vr[g] into its register, bytes reversed
    unsigned h = (unsigned)rmap[g];
    E(0x3dc00000u | (OFF(vr) / 16 + g) << 10 | ENV << 5 | h);
    E(0x4e0f0000u | h << 5 | h); // tbl vH, {vH}, v15: reversed
}
_Static_assert(!(offsetof(CPU, vr) & 15) && offsetof(CPU, vr) + sizeof(((CPU *)0)->vr) <= 65536,
               "VMX state must fit scaled LDR/STR Q offsets");
/* vaddfp vsubfp vmaxfp vminfp vmaddfp vnmsubfp: one NEON op for 4 lanes. FPCR = 0 (round to nearest, no flush) and
 * AltiVec FP always rounds to nearest (FMA fused). Every lane runs in the JIT, as the interpreter computes it
 * (altivec.c vec_float): with VSCR.NJ, denormal inputs and results become signed zeros (mask: exponent != 0, or the
 * sign); a NaN input gives the first NaN of A, B, C (B for the add), quieted; a NaN from the operation gives 0x7fc00000.
 * Sending NaN or denormal lanes to the interpreter cost Tiger's OpenGL vertex path in Xbench's Spinning Squares 2.6M
 * exits per 5 s, taking its neighbours along. v16-v23 are temporaries. PT_VMX_FP=0 -> interpreter. */
static int vmx_fp_enabled;
/* The VR cache: what vmx_fp reads of a vector register - its words in host order, with VSCR.NJ's flush applied -
 * kept in a NEON register for the block, and the two NJ masks computed once a block. Without it every operation
 * loads, reverses and flushes each operand anew (vmaddfp: 34 instructions; 12 with its registers cached), and a
 * loop-carried register goes through a store and a load an iteration. Only vmx_fp reads the cache; the VR file
 * stays current (every write still stores), so exits and every other reader need nothing. A cached register is
 * always valid after the prologue: vmx_fp writes it with its result, and after any other writer of the VR
 * (vr_wrote) it is loaded again. Registers: what the FPR cache left of v25-v31. PT_VMX_VR_CACHE=0: off.
 * Up to 11 VRs a block: v10-v15 (no other emitter uses them; the native trampoline saves d10-d15) and what the FPR
 * cache left of v25-v31, less the two masks. */
static int vrc_enabled = 1, vme = -1, vmk = -1; // vme, vmk: the masks' registers in this block (-1: no cache)
static int8_t vmap[32]; // the cached VR's register, when the block has the cache: vreg()
static int vscore[32], vfp_ops;
static uint32_t vseen, vloadfirst;
/* VRs whose file value an FP operation earlier in this pass of the body wrote, already flushed under the block's NJ:
 * reading one back needs no second flush. Cleared by any other writer and by mtvscr; a self-loop's next pass starts
 * empty. */
static uint32_t vflushed;
static int vreg(unsigned g) { return vme < 0 ? -1 : vmap[g]; }
/* Pass 1: what caching VR g would save (+) or cost (-), in instructions; a register first read is loaded by the
 * prologue. */
static void vr_note(unsigned g, int points) {
    if (!(vseen >> g & 1)) {
        vseen |= 1u << g;
        if (points > 0)
            vloadfirst |= 1u << g;
    }
    vscore[g] += points;
}
/* keep = NJ ? 0x80000000 : ~0 and expo = 0x7f800000 in every word: a denormal or zero keeps its sign only. */
static void vr_masks(unsigned keep, unsigned expo) {
    ldrw(T1, ENV, OFF(vscr));
    ubfm(T1, T1, 16, 16);
    E(0x4b1103f1u);
    ubfm(T1, T1, 1, 31);
    E(0x2a3103f1u); // w17 = NJ ? 0x80000000 : ~0
    E(0x4e040c00u | T1 << 5 | keep);
    movw(T0, 0x7f800000);
    E(0x4e040c00u | T0 << 5 | expo);
}
static void vr_flush(unsigned d, unsigned s, unsigned keep, unsigned expo) { // v19: temporary
    E(0x4ea08c00u | expo << 16 | s << 5 | 19);
    E(0x4ea01c00u | keep << 16 | 19u << 5 | 19); // cmtst, orr keep
    E(0x4e201c00u | 19u << 16 | s << 5 | d); // and: NJ flush
}
static void vr_load(unsigned g) { // the cached register from the VR file
    unsigned h = (unsigned)vmap[g];
    E(0x3dc00000u | (OFF(vr) / 16 + g) << 10 | ENV << 5 | h);
    E(0x6e200800u | h << 5 | h); // ldr qH, VR; rev32
    vr_flush(h, h, (unsigned)vmk, (unsigned)vme);
}
/* After pass 1: the two masks and the VRs worth a register, the best first. */
static void vr_plan(void) {
    int spare[13], n = 0;
    if (!vrc_enabled || vfp_ops < 2 - self_loop)
        return;
    for (int h = 10; h < 16; h++)
        spare[n++] = h;
    for (int h = 25; h < 32; h++) {
        int used = 0;
        for (int g = 0; g < 32; g++)
            used |= fmap[g] == h;
        if (!used)
            spare[n++] = h;
    }
    if (n < 2)
        return;
    vme = spare[--n];
    vmk = spare[--n];
    while (n) {
        int best = -1, most = 0;
        for (int g = 0; g < 32; g++) {
            int worth = vscore[g] - (vloadfirst >> g & 1 && !self_loop ? 5 : 0);
            if (vmap[g] < 0 && worth > most)
                best = g, most = worth;
        }
        if (best < 0)
            break;
        vmap[best] = (int8_t)spare[--n];
    }
}
/* After pass 1, the integer VR cache (above): free registers to the VRs vmx_neon reads most (twice, or once in a
 * self-loop), loaded in the prologue. Not with the FP VR cache (vme >= 0). */
static void nr_plan(void) {
    int spare[13], n = 0;
    if (!vrc_enabled || vme >= 0)
        return;
    for (int h = 10; h < 16; h++)
        spare[n++] = h;
    for (int h = 25; h < 32; h++) {
        int used = 0;
        for (int g = 0; g < 32; g++)
            used |= fmap[g] == h;
        if (!used)
            spare[n++] = h;
    }
    while (n) {
        int best = -1, most = 1 - self_loop; // a VR read once is not worth a register, unless the block loops
        for (int g = 0; g < 32; g++)
            if (nmap[g] < 0 && nscore[g] > most)
                best = g, most = nscore[g];
        if (best < 0)
            break;
        nmap[best] = (int8_t)spare[--n];
    }
    for (unsigned g = 0; g < 32; g++)
        if (nmap[g] >= 0)
            E(0x3dc00000u | (OFF(vr) / 16 + g) << 10 | ENV << 5 | (unsigned)nmap[g]); // ldr qH, VR g
}
/* After pass 1: the block's VRs into registers when every VR its VMX instructions name fits and at least two of
 * them run in registers (r_emit); no vmx_fp operations (they keep the VR cache above). */
static void r_plan(void) {
    int spare[25], n = 0;
    uint32_t mapped = 0;
    if (!vrc_enabled || vfp_ops || rops < 2 || vme >= 0 || (self_loop && rfbv))
        return; // a loop through the old path: the write-through cache (nr_plan) keeps its operands without stores
    for (int h = rfb ? 10 : 7; h < 32; h++) {
        int used = (rfb && h >= 16 && h < 25) || h == 15; // v15: the byte-reversing index
        for (int g = 0; g < 32; g++)
            used |= fmap[g] == h;
        if (!used)
            spare[n++] = h;
    }
    rlazy = !self_loop && !rfb;
    {
        uintptr_t a = (uintptr_t)(lvsl_tab + 4); // 15..0
        int64_t pd = (int64_t)(a >> 12) - (int64_t)((uintptr_t)cp >> 12);
        E(0x90000000u | (uint32_t)(pd & 3) << 29 | (uint32_t)(pd >> 2 & 0x7ffff) << 5 | T1); // adrp x17, the table
        E(0x3dc00000u | (uint32_t)(a & 0xfff) / 16 << 10 | T1 << 5 | 15); // ldr q15, [x17, #lo12]
    }
    while (n) { // the most used VRs
        int best = -1;
        for (int g = 0; g < 32; g++)
            if (rtouch >> g & 1 && rmap[g] < 0 && (best < 0 || ruse[g] > ruse[best]))
                best = g;
        if (best < 0)
            break;
        rmap[best] = (int8_t)spare[--n];
        mapped |= 1u << best;
        if (!rlazy || rrf >> best & 1) {
            r_reload((unsigned)best);
            rload |= 1u << best;
        }
    }
    rc_on = 1;
    rdirty = self_loop ? rwr & mapped : 0; // a loop's next pass starts with what the last one wrote
}
/* Block entry: the NJ masks, and the cached VRs that are read before they are written, from the VR file. */
static void vr_prologue(void) {
    if (vme < 0)
        return;
    vr_masks((unsigned)vmk, (unsigned)vme);
    for (unsigned g = 0; g < 32; g++)
        if (vmap[g] >= 0 && vloadfirst >> g & 1)
            vr_load(g);
}
/* After a translated instruction: a VR written by anything but vmx_fp is cached anew; after mtvscr (NJ may have
 * changed) the masks and every cached register are. */
static void vr_wrote(uint32_t in) {
    unsigned op = in >> 26, xo = in >> 1 & 0x3ff, d = in >> 21 & 31;
    if (!dry && nmap[d] >= 0 && !nwrote &&
        (op == 4 ? (in & 2047) != 0x644
                 : op == 31 && (xo == 6 || xo == 38 || xo == 7 || xo == 39 || xo == 71 || xo == 103 || xo == 359)))
        E(0x3dc00000u | (OFF(vr) / 16 + d) << 10 | ENV << 5 | (unsigned)nmap[d]); // another writer: reload
    nwrote = 0;
    if (op == 4 && (in & 2047) == 0x644) {
        vflushed = 0;
        if (vme >= 0) {
            vr_masks((unsigned)vmk, (unsigned)vme);
            for (unsigned g = 0; g < 32; g++)
                if (vmap[g] >= 0)
                    vr_load(g);
        }
        return;
    }
    if (op == 4 ? (in & 62) == 46 || (in & 2047 & ~0x440u) == 0x00a // vmx_fp wrote its own
                : op != 31 || (xo != 6 && xo != 38 && xo != 7 && xo != 39 && xo != 71 && xo != 103 && xo != 359))
        return; // lvsl lvsr lvebx lvehx lvewx lvx lvxl write a VR, and every other operation of opcode 4 may
    vflushed &= ~(1u << d);
    if (dry)
        vr_note(d, -5);
    else if (vreg(d) >= 0)
        vr_load(d); // after lvx: forwarded from its store pair
}
/* vaddfp vsubfp vmaxfp vminfp vmaddfp vnmsubfp: one NEON operation for all four lanes, with VSCR.NJ flushing and
 * AltiVec's NaN rules applied lane by lane. */
static int vmx_fp(uint32_t in, uint32_t pc) {
    if (!vmx_fp_enabled)
        return -1;
    unsigned d = in >> 21 & 31, a = in >> 16 & 31, b = in >> 11 & 31, c = in >> 6 & 31, q = OFF(vr) / 16,
             xo = in & 2047;
    unsigned fma = (in & 62) == 46, neg = (in & 63) == 47, n = fma ? 3 : 2;
    uint32_t op = fma           ? 0x4e20cc00u
                  : xo == 0x00a ? 0x4e20d400u
                  : xo == 0x04a ? 0x4ea0d400u
                  : xo == 0x40a ? 0x4e20f400u
                                : 0x4ea0f400u;
    vmx_check(pc);
    unsigned keep = vme < 0 ? 23 : (unsigned)vmk, expo = vme < 0 ? 22 : (unsigned)vme, r[3]; // v23 = keep, v22 = exponent
    if (vme < 0)
        vr_masks(keep, expo);
    const unsigned g[3] = {a, b, c};
    if (dry) {
        vfp_ops++;
        for (unsigned i = 0; i < n; i++)
            vr_note(g[i], 5);
        vr_note(d, -1);
    }
    for (unsigned i = 0; i < n; i++) {
        if (vreg(g[i]) >= 0) {
            r[i] = (unsigned)vmap[g[i]]; // cached: in host order and flushed
            continue;
        }
        unsigned x = r[i] = 16 + i;
        E(0x3dc00000u | (q + g[i]) << 10 | ENV << 5 | x);
        E(0x6e200800u | x << 5 | x); // ldr qX, VR; rev32
        if (!(vflushed >> g[i] & 1))
            vr_flush(x, x, keep, expo);
    }
    if (!fma)
        E(op | r[1] << 16 | r[0] << 5 | 20); // v20 = a op b
    else { // vnmsubfp = -(a*c + -b)
        if (neg)
            E(0x6ea0f800u | r[1] << 5 | 20);
        else
            E(0x4ea01c00u | r[1] << 16 | r[1] << 5 | 20); // v20 = -b / b
        E(op | r[2] << 16 | r[0] << 5 | 20); // fmla v20, a, c
        if (neg)
            E(0x6ea0f800u | 20u << 5 | 20);
    }
    vr_flush(20, 20, keep, expo);
    /* The NaN fix-up below changes only NaN lanes, and FMLA/FADD/FSUB/FMAX/FMIN turn any NaN input into a NaN
     * result: a result without a NaN lane skips it. */
    E(0x6e30fa93u); // fmaxv s19, v20.4s: a NaN if any lane is one
    E(0x1e332260u); // fcmp s19, s19
    uint32_t *plain = cp;
    E(0x54000000u | VC); // b.vc plain
    movw(T0, 0x7fc00000);
    E(0x4e040c00u | T0 << 5 | 21); // v21 = default NaN
    E(0x4e20e400u | 20u << 16 | 20u << 5 | 19);
    E(0x6ee01c00u | 19u << 16 | 21u << 5 | 20); // NaN result -> 0x7fc00000
    for (int i = (int)n - 1; i >= 0; i--) { // C, B, A: the first NaN wins
        unsigned x = r[i];
        E(0x4e20e400u | x << 16 | x << 5 | 19);
        E(0x4ea01c00u | x << 16 | x << 5 | 21); // a copy: the operand may be a cached register
        E(0x4f025400u | 21);
        E(0x6ee01c00u | 19u << 16 | 21u << 5 | 20); // fcmeq; mov v21; orr #0x400000; bif
    }
    fix(plain, cp);
    if (vreg(d) >= 0)
        E(0x4ea01c00u | 20u << 16 | 20u << 5 | (unsigned)vmap[d]); // the cached register: the result as it is
    E(0x6e200800u | 20u << 5 | 20);
    E(0x3d800000u | (q + d) << 10 | ENV << 5 | 20); // rev32; str q20, VR[D]
    vflushed |= 1u << d;
    return 0;
}
/* vcfux vcfsx (0x30a 0x34a): vB's words converted and divided by 2^UIMM, rounded once (ucvtf/scvtf with UIMM
 * fraction bits), as the interpreter's (float)x scaled exactly; never denormal. Tiger's OpenGL vertex path,
 * Spinning Squares: 330k interpreter exits per 5 s. */
static int vmx_cvt(uint32_t in, uint32_t pc) {
    if (!vmx_fp_enabled)
        return -1;
    unsigned d = in >> 21 & 31, k = in >> 16 & 31, b = in >> 11 & 31, q = OFF(vr) / 16, sgn = (in & 2047) == 0x34a;
    vmx_check(pc);
    E(0x3dc00000u | (q + b) << 10 | ENV << 5 | 17);
    E(0x6e200800u | 17u << 5 | 17); // ldr q17, VR[b]; rev32
    if ((in & 2047) == 0x38a || (in & 2047) == 0x3ca) {
        /* vctuxs/vctsxs, as the interpreter: trunc(b * 2^k) saturated (fcvtz[us], a NaN gives 0), VSCR.SAT where b
         * >= 2^(31-k) or < -2^(31-k) (signed), >= 2^(32-k) or <= -2^-k (unsigned): exact powers of two, NaN never. A
         * denormal b converts to 0 with VSCR.NJ or without. */
        int s = (in & 2047) == 0x3ca;
        if (k)
            E((s ? 0x4f00fc00u : 0x6f00fc00u) | (64 - k) << 16 | 17u << 5 | 18); // fcvtz[su] v18.4s, #k
        else
            E((s ? 0x4ea1b800u : 0x6ea1b800u) | 17u << 5 | 18);
        movw(T0, (127u + (s ? 31 : 32) - k) << 23);
        E(0x4e040c00u | T0 << 5 | 19); // v19 = upper bound
        movw(T0, s ? (127u + 31 - k) << 23 | 0x80000000u : (127u - k) << 23 | 0x80000000u);
        E(0x4e040c00u | T0 << 5 | 22); // v22 = lower
        E(0x6e33e634u); // fcmge v20, v17, v19
        E(s ? 0x6eb1e6d5u : 0x6e31e6d5u); // fcmgt / fcmge v21, v22, v17
        E(0x4eb51e94u);
        vmx_sat_if_any(20); // orr v20, v20, v21
        E(0x6e200800u | 18u << 5 | 18);
        E(0x3d800000u | (q + d) << 10 | ENV << 5 | 18);
        return 0;
    }
    if (k)
        E((sgn ? 0x4f00e400u : 0x6f00e400u) | (64 - k) << 16 | 17u << 5 | 17); // [us]cvtf v17.4s, #k
    else
        E((sgn ? 0x4e21d800u : 0x6e21d800u) | 17u << 5 | 17);
    E(0x6e200800u | 17u << 5 | 17);
    E(0x3d800000u | (q + d) << 10 | ENV << 5 | 17);
    return 0;
}
/* vcmpeqfp vcmpgefp vcmpgtfp (and the Rc forms: CR6) and vrsqrtefp as the interpreter computes them (1/sqrtf
 * rounded twice, finer than the G4 estimate). A denormal input lane goes to the interpreter (VSCR.NJ decides its value
 * there); otherwise NEON compares and fsqrt/fdiv give the interpreter's bits for zero, normal, infinite and NaN lanes
 * (FPCR = 0). Doom 3 (idSIMD AltiVec) timedemo: ~200k interpreter exits per 5 s. Enabled by PT_VMX_FP2=1.
 * Also vrefp (1.0f/b, as the interpreter: finer than the G4 estimate) and vrfin/vrfiz/vrfip/vrfim (frintn/z/p/m:
 * exact; a NaN keeps its payload, quieted, as the interpreter). A denormal result lane of vrefp (|b| > 2^126) also
 * goes to the interpreter (VSCR.NJ). Doom 3: vrefp 74k, vrfim 32k exits per 5 s. */
static int vmx_fp2_enabled;
/* VMX float compares (and their CR6 forms; vcmpbfp's CR6 EQ = all in bounds), vrsqrtefp, vrefp and the vrfi*
 * roundings on NEON (PT_VMX_FP2). */
static int vmx_fp2(uint32_t in, uint32_t pc) {
    unsigned xo = in & 2047, d = in >> 21 & 31, a = in >> 16 & 31, b = in >> 11 & 31, q = OFF(vr) / 16,
             one = (xo & 63) == 10, bounds = (xo & 0x3ff) == 0x3c6;
    if (!vmx_fp2_enabled)
        return -1;
    vmx_check(pc);
    E(0x3dc00000u | (q + b) << 10 | ENV << 5 | 17);
    E(0x6e200800u | 17u << 5 | 17); // ldr q17, VR[b]; rev32
    E(0x4f044413u); // movi v19.4s: 2^-126
    E(0x6ea0ec00u | 17u << 16 | 19u << 5 | 20);
    E(0x4ea0d800u | 17u << 5 | 21); // |b| < 2^-126, b == 0
    E(0x4e601c00u | 21u << 16 | 20u << 5 | 20); // v20 = denormal lanes of b
    if (!one) {
        E(0x3dc00000u | (q + a) << 10 | ENV << 5 | 16);
        E(0x6e200800u | 16u << 5 | 16); // ldr q16, VR[a]; rev32
        E(0x6ea0ec00u | 16u << 16 | 19u << 5 | 22);
        E(0x4ea0d800u | 16u << 5 | 21);
        E(0x4e601c00u | 21u << 16 | 22u << 5 | 22);
        E(0x4ea01c00u | 22u << 16 | 20u << 5 | 20); // | denormal lanes of a
        if (bounds) { // vcmpbfp: bit 31 = !(a <= b), bit 30 = !(a >= -b); a NaN fails both
            E(0x6e30e620u); // fcmge v0, b, a
            E(0x6ea0fa35u);
            E(0x6e35e616u); // fneg v21, b; fcmge v22, a, -b
            E(0x4f046417u);
            E(0x4e601ee0u); // v0 = 0x80000000 & ~(a <= b)
            E(0x4f026417u);
            E(0x4e761ef6u);
            E(0x4eb61c00u); // | 0x40000000 & ~(a >= -b)
        } else
            E(((xo & 0x3ff) == 0x0c6   ? 0x4e20e400u
               : (xo & 0x3ff) == 0x1c6 ? 0x6e20e400u
                                       : 0x6ea0e400u) |
              17u << 16 | 16u << 5); // fcmeq/fcmge/fcmgt v0, a, b
    } else if (xo == 0x14a) {
        E(0x6ea1f800u | 17u << 5 | 18);
        E(0x4f03f600u | 22);
        E(0x6e20fc00u | 18u << 16 | 22u << 5);
    } // v0 = 1/sqrt(b)
    else if (xo == 0x10a) { // vrefp: v0 = 1/b
        E(0x4f03f600u | 22);
        E(0x6e20fc00u | 17u << 16 | 22u << 5);
        E(0x6ea0ec00u | 0u << 16 | 19u << 5 | 21);
        E(0x4ea0d800u | 0u << 5 | 22); // |v0| < 2^-126, v0 == 0
        E(0x4e601c00u | 22u << 16 | 21u << 5 | 21);
        E(0x4ea01c00u | 21u << 16 | 20u << 5 | 20); // | denormal result lanes
    } else
        E((xo == 0x20a   ? 0x4e218800u
           : xo == 0x24a ? 0x4ea19800u
           : xo == 0x28a ? 0x4ea18800u
                         : 0x4e219800u) |
          17u << 5); // frintn/z/p/m v0, b
    E(0x6eb0a800u | 20u << 5 | 20);
    E(0x1e260000u | 20u << 5 | T1); // umaxv s20; fmov w17, s20
    uint32_t *ok = cp;
    E(0x34000000u | T1);
    exit_why(pc, X_INTERP);
    fix(ok, cp); // a denormal lane: interpreter
    if (one || bounds)
        E(0x6e200800u); // rev32 v0: BE lanes
    E(0x3d800000u | (q + d) << 10 | ENV << 5); // str q0, VR[d]
    if (xo & 0x400)
        vmx_cr6(); // Rc: CR6
    return 0;
}
/* vaddcuw/vsubcuw (0x180/0x580: per word, the carry of a + b; a >= b unsigned), vslo/vsro (0x40c/0x44c: the whole
 * register shifted by vB[15] >> 3 & 15 octets, zeros in) and vupkhpx/vupklpx (0x34e/0x3ce, vA = 0: 1-5-5-5 pixels to
 * words: the sign as a 0xff byte, each 5-bit field in a byte), as the interpreter. Each used to exit to the
 * interpreter; Preview runs vslo/vsro while it scrolls (t847). v0-v5 scratch. */
static int vmx_more(uint32_t in, uint32_t pc) {
    unsigned xo = in & 2047, d = in >> 21 & 31, a = in >> 16 & 31, b = in >> 11 & 31, q = OFF(vr) / 16,
             pixel = xo == 0x34e || xo == 0x3ce;
    if (!vmx_int2_enabled || (pixel && a))
        return -1;
    vmx_check(pc);
    E(0x3dc00001u | (q + b) << 10 | ENV << 5); // ldr q1, VR[b]
    if (pixel) {
        E(0x4e201821u); // rev16: halfwords as integers
        E(xo == 0x34e ? 0x2f10a422u : 0x6f10a422u); // uxtl(2) v2.4s: the first or the last four halfwords
        E(0x4f305443u);
        E(0x4f210463u); // shl #16, sshr #31: the sign as a mask
        E(0x4f0767e4u);
        E(0x4e241c63u); // v3 = sign & 0xff000000
        E(0x4f265444u);
        E(0x4f0047e5u);
        E(0x4e251c84u);
        E(0x4ea41c63u); // | (u << 6) & 0x1f0000
        E(0x4f235444u);
        E(0x4f0027e5u);
        E(0x4e251c84u);
        E(0x4ea41c63u); // | (u << 3) & 0x1f00
        E(0x4f0007e5u);
        E(0x4e251c44u);
        E(0x4ea41c63u); // | u & 0x1f
        E(0x6e200863u); // rev32: BE words
        E(0x3d800003u | (q + d) << 10 | ENV << 5); // str q3, VR[d]
        return 0;
    }
    E(0x3dc00000u | (q + a) << 10 | ENV << 5); // ldr q0, VR[a]
    if (xo == 0x40c || xo == 0x44c) {
        E(0x0e1f3c31u); // umov w17, v1.b[15]
        ubfm(T1, T1, 3, 6); // octets: vB[15] >> 3 & 15
        E(0x4e010e22u); // dup v2.16b, w17
        E(0xd2802010u);
        E(0xf2a06050u);
        E(0xf2c0a090u);
        E(0xf2e0e0d0u); // x16 = bytes 0..7
        E(0x9e670203u);
        E(0xb205c210u);
        E(0x4e181e03u); // v3 = bytes 0..15
        E(xo == 0x40c ? 0x4e228463u : 0x6e228463u); // index = i + n (vslo) or i - n (vsro)
        E(0x4e030000u); // tbl: an index outside 0..15 gives zero
    } else {
        E(0x6e200800u);
        E(0x6e200821u); // rev32: words as integers
        if (xo == 0x180) {
            E(0x4ea18402u);
            E(0x6ea23402u); // sum = a + b; carry = a > sum
        } else
            E(0x6ea13c02u); // no borrow: a >= b
        E(0x4f006423u);
        E(0x4e231c40u); // & 0x01000000: 1 in each BE word
    }
    E(0x3d800000u | (q + d) << 10 | ENV << 5); // str q0, VR[d]
    return 0;
}
/* Translates one PowerPC instruction into ARM64 code. Returns 0 when compiled, 1 when it ends the block, -1 when
 * the instruction must run in the interpreter. */
static int tr(uint32_t in, uint32_t pc) {
    int op = in >> 26, D = in >> 21 & 31, A = in >> 16 & 31, B = in >> 11 & 31, rc = in & 1;
    int32_t simm = (int16_t)in;
    uint32_t uimm = in & 0xffff;
    static const uint8_t LKIND[16] = {0, 0, 1, 1, 0, 0, 1, 1, 2, 2, 3, 3, 2, 2, 0, 0};
    static const uint8_t SZ[16] = {4, 4, 1, 1, 4, 4, 1, 1, 2, 2, 2, 2, 2, 2, 4, 4};
    switch (op) {
    case 4:
        if (((in & 2047) == 0x604 || (in & 2047) == 0x644) && jmsr & MSR_VEC &&
            vmx_vscr_enabled) { // mfvscr/mtvscr (G4: the kernel and threads save VSCR)
            vmx_check(pc);
            if ((in & 2047) == 0x604) {
                uint32_t vo = OFF(vr) + 16u * D; // VR[D] = {0, 0, 0, VSCR}, BE
                strx(ZR, ENV, vo);
                strw(ZR, ENV, vo + 8);
                ldrw(T1, ENV, OFF(vscr));
                E(REVw | T1 << 5 | T1);
                strw(T1, ENV, vo + 12);
            } else {
                ldrw(T0, ENV, OFF(vr) + 16u * B + 12);
                E(REVw | T0 << 5 | T0);
                logi(ANDi, ANDw, T0, T0, 0x10001);
                strw(T0, ENV, OFF(vscr));
            }
            return 0;
        }
        if (!vmx_neon_enabled || !(jmsr & MSR_VEC))
            return -1; // the rest runs on NEON
        if ((in & 62) == 46 || (in & 2047 & ~0x440u) == 0x00a)
            return vmx_fp(in, pc); // vmaddfp vnmsubfp vaddfp vsubfp vmaxfp vminfp
        if ((in & 62) == 32)
            return vmx_mhadd_enabled ? vmx_mhadd(in, pc) : -1; // vmhaddshs vmhraddshs
        if ((in & 62) == 40)
            return vmx_mhadd_enabled ? vmx_msum(in, pc) : -1; // vmsumshm vmsumshs
        if ((in & 63) >= 36 && (in & 63) <= 39)
            return vmx_int2_enabled ? vmx_msum2(in, pc) : -1; // vmsumubm vmsummbm vmsumuhm vmsumuhs
        if ((in & 2047) == 0x608 || (in & 2047) == 0x648 || (in & 2047) == 0x708 || (in & 2047) == 0x688 ||
            (in & 2047) == 0x788)
            return vmx_int2_enabled ? vmx_sum(in, pc) : -1; // vsum4ubs vsum4shs vsum4sbs vsum2sws vsumsws
        if ((in & 2047) == 0x004 || (in & 2047) == 0x044 || (in & 2047) == 0x084)
            return vmx_int2_enabled ? vmx_rot(in, pc) : -1; // vrlb vrlh vrlw
        if ((in & 63) == 34 || (in & 2047) == 0x1c4 || (in & 2047) == 0x2c4)
            return vmx_mladd_shift(in, pc); // vmladduhm vsl vsr
        if (((in & 2047) & ~0x1c0u) == 0x00e && (in & 2047) >= 0x08e)
            return vmx_int2_enabled ? vmx_pack(in, pc) : -1; // saturating packs
        if ((in & 2047) == 0x30e) { // vpkpx (XNU's vec_switch): halfword
            unsigned q = OFF(vr) / 16; // ((hi << 7) & 0xfc00) | lo >> 6 & 0x3e0 | lo >> 3 & 31
            vmx_check(pc);
            E(0x3dc00000u | (q + A) << 10 | ENV << 5);
            E(0x3dc00001u | (q + B) << 10 | ENV << 5); // ldr q0, q1
            E(0x6e200800u);
            E(0x6e200821u); // rev32: word elements as integers
            E(0x4e411802u);
            E(0x4e415803u); // uzp1 v2.8h (lo halves of A then B), uzp2 v3.8h (hi)
            E(0x4f175464u);
            E(0x6f1a4444u);
            E(0x4f185445u);
            E(0x6f1544a4u); // shl v4, v3, #7; sri v4, v2, #6; shl v5, v2, #8; sri v4, v5, #11
            E(0x4e201884u);
            E(0x3d800004u | (q + D) << 10 | ENV << 5); // rev16 (big-endian halfwords); str q4
            return 0;
        }
        if ((in & 2047) == 0x30a || (in & 2047) == 0x34a || (in & 2047) == 0x38a || (in & 2047) == 0x3ca)
            return vmx_cvt(in, pc); // vcfux vcfsx vctuxs vctsxs
        if ((in & 0x3ff) == 0x0c6 || (in & 0x3ff) == 0x1c6 || (in & 0x3ff) == 0x2c6 || (in & 0x3ff) == 0x3c6 ||
            (in & 2047) == 0x14a || (in & 2047) == 0x10a ||
            ((in & 2047) >= 0x20a && (in & 2047) <= 0x2ca && (in & 63) == 10))
            return vmx_fp2(in, pc); // vcmp*fp (.) vcmpbfp (.) vrsqrtefp vrefp vrfi*
        if ((in & 2047) == 0x180 || (in & 2047) == 0x580 || (in & 2047) == 0x40c || (in & 2047) == 0x44c ||
            (in & 2047) == 0x34e || (in & 2047) == 0x3ce)
            return vmx_more(in, pc); // vaddcuw vsubcuw vslo vsro vupkhpx vupklpx
        return vmx_neon(in, pc);
    case 14: {
        int d = dst(D);
        if (!A)
            movw(d, (uint32_t)simm);
        else
            addi32(d, src(A, T0), simm);
        put(D, d);
        return 0;
    }
    case 15: {
        int d = dst(D);
        if (!A)
            movw(d, uimm << 16);
        else
            addi32(d, src(A, T0), (int32_t)(uimm << 16));
        put(D, d);
        return 0;
    }
    case 7: {
        int d = dst(D), a = src(A, T0);
        movw(T1, (uint32_t)simm);
        op3(MULw, d, a, T1);
        put(D, d);
        return 0;
    }
    case 8: {
        int d = dst(D), a = src(A, T0);
        movw(T1, (uint32_t)simm);
        op3(SUBSw, d, T1, a);
        set_ca();
        put(D, d);
        return 0;
    }
    case 12:
    case 13: {
        int d = dst(D), a = src(A, T0);
        movw(T1, (uint32_t)simm);
        op3(ADDSw, d, a, T1);
        set_ca();
        if (op == 13)
            rec(d);
        put(D, d);
        return 0;
    }
    case 11:
    case 10: { // cmpi / cmpli
        if (D & 1)
            return -1;
        int f = D >> 2, v = f ? T0 : H_CR0, a = src(A, T0);
        if (try_fuse(f, op == 11, a, -1, op == 11 ? simm : (int32_t)uimm, pc))
            return 0;
        if (next_kills(pc, f))
            return 0;
        cr_cmp(f, v, a, -1, op == 11 ? simm : (int32_t)uimm, op == 11);
        return 0;
    }
    case 18: {
        uint32_t t = (in & 2 ? 0 : pc) + (uint32_t)((int32_t)(in << 6) >> 6 & ~3);
        if (t == pc && !(in & 1))
            return -1; // `b .`: bare metal stops in the interpreter
        if (in & 1)
            movw(H_LR, pc + 4);
        exit_to(t);
        return 1;
    }
    case 16: {
        int bo = D, bi = A;
        uint32_t t = (in & 2 ? 0 : pc) + (uint32_t)(int32_t)(int16_t)(in & 0xfffc);
        if (rc)
            movw(H_LR, pc + 4);
        if ((bo & 0x14) == 0x14) {
            exit_to(t);
            return 1;
        }
        uint32_t *br;
        if (!(bo & 4) && !(bo & 16)) { // bdnzt/bdnzf...: CTR and a CR bit
            E(0x51000400 | H_CTR << 5 | H_CTR);
            uint32_t *nt = cp;
            E((bo & 2 ? 0x35000000u : 0x34000000u) | H_CTR); // CTR condition fails: not taken
            br = br_crbit(bi, bo >> 3 & 1);
            fix(nt, cp);
        } else if (!(bo & 4)) {
            E(0x51000400 | H_CTR << 5 | H_CTR);
            br = cp;
            E((bo & 2 ? 0x34000000u : 0x35000000u) | H_CTR);
        } else
            br = br_crbit(bi, bo >> 3 & 1);
        if (t == blk_pc0 && !check && !nolink) {
            self_loop = 1;
            fix(br, loop_start);
            return 0;
        } // loop back edge
        if (nside == 128 || check) {
            exit_to(pc + 4);
            fix(br, cp);
            exit_to(t);
            return 1;
        }
        side[nside].br = br;
        side[nside].target = t;
        side[nside].rw = rsofar;
        side[nside++].mf = -1; // superblock: continue along the not-taken path
        return 0;
    }
    case 19: {
        int xo = in >> 1 & 0x3ff, bo = D, bi = A;
        if (xo == 150) { // isync after icbi (entries pending): to the interpreter
            if (jit_smp) { /* another CPU running: PowerPC orders the loads after isync after those before it (branch +
                            * isync: lock acquire, message passing); ARM does not - dmb ishld. isb: an mftb after it reads
                            * the counter after them */
                E(0xD50339BF); // dmb ishld
                E(0xD5033FDF); // isb
            }
            ldrw(T0, ENV, OFF(icbi_n));
            uint32_t *br = cp;
            E(0x34000000 | T0); // cbz w16, continue
            exit_why(pc, X_INTERP);
            fix(br, cp);
            return 0;
        }
        if (xo == 50 && (jsys == 2 || (jsys && vm_rfi == 2)) && jit_vm_buf && !kpr &&
            vm_rfi) { // rfi in the VM: MSR <- SRR1, jump to SRR0 with the mode's TTBR
            ldrw(T0, ENV, OFF(icbi_n));
            uint32_t *s1 = cp;
            E(0x35000000 | T0); // icbi pending: interpreter
            ldrw(T1, ENV, OFF(spr) + 4u * SPR_SRR1);
            movw(T2, jmsr & ~(uint32_t)MSR_POW);
            op3(ANDw, T1, T1, T2);
            ldrw(T2, ENV, OFF(msr));
            op3(EORw, T2, T2, T1);
            movw(T0, ~(uint32_t)(MSR_EE | MSR_FP | MSR_ME | MSR_FE0 | MSR_FE1 | MSR_RI | MSR_IP | MSR_PMM | MSR_IR |
                                 MSR_DR | MSR_PR | vm_vec));
            E(0x6A00001F | T0 << 16 | T2 << 5);
            uint32_t *s2 = cp;
            E(0x54000000 | NE); // other bits (SE, LE...): interpreter
            op3(ANDw, T2, T2, T1);
            uint32_t *ok = cp;
            E(0x36000000 | 15u << 19 | T2); // EE not turned on: continue
            ldrw(T0, ENV, OFF(pend_masked));
            uint32_t *s3 = cp;
            E(0x35000000 | T0); // an interrupt is waiting: interpreter
            fix(ok, cp);
            uint32_t *s5 = NULL;
            if (vm_rfi >= 3) {
                s5 = cp;
                E((vm_rfi == 3 ? 0x37000000u : 0x36000000u) | 14u << 19 | T1);
            } // PR=1 / PR=0: interpreter
            logi(ANDi, ANDw, T0, T1, MSR_IR | MSR_DR); // (a bitmask immediate: T1 is not used as scratch)
            uint32_t *rm = cp;
            E(0x34000000 | T0); // IR or DR on (the jump cache's key has the SR): are SRs or BATs changed in real mode
            ldrw(T0, ENV, OFF(srgen));
            ldrw(T2, ENV, OFF(srgen_ok));
            E(0x6B00001F | T2 << 16 | T0 << 5); // not yet in the tables? (sr_site, s4 below)
            if (srsw_fn)
                flush_cache_regs(); // the routine leaves them alone; the exit stores them again
            uint32_t *s4 = sr_site();
            fix(rm, cp);
            strw(T1, ENV, OFF(msr));
            ldrw(T0, ENV, OFF(spr) + 4u * SPR_SRR0);
            logi(ANDi, ANDw, T0, T0, ~3u);
            flush_cache_regs();
            jump_dyn();
            /* s4 (the target's SRs were set in real mode and are not yet in the ARM tables; in Doom 3 these were 2.2M
             * of 2.2M rfi exits) finishes the rfi here and leaves for a lookup at SRR0: the host switches the segment
             * tables at the top of its loop and enters the target's block, without the interpreter batch. */
            fix(s4, cp);
            strw(T1, ENV, OFF(msr));
            flush_cache_regs();
            ldrw(T0, ENV, OFF(spr) + 4u * SPR_SRR0);
            logi(ANDi, ANDw, T0, T0, ~3u);
            strw(T0, ENV, OFF(pc));
            movw(T1, X_LOOKUP);
            strw(T1, ENV, OFF(jit_exit));
            b_to(exit_common);
            fix(s1, cp);
            fix(s2, cp);
            fix(s3, cp);
            if (s5)
                fix(s5, cp);
            exit_why(pc, X_INTERP);
            return 1;
        }
        if (xo == 0) { // mcrf
            int fd = D >> 2, h = crf(A >> 2);
            if (fd)
                strx(h, ENV, OCR(fd));
            else
                E(0xAA0003E0 | h << 16 | H_CR0);
            return 0;
        }
        if (xo == 257 || xo == 449 || xo == 193 || xo == 225 || xo == 33 || xo == 289 || xo == 129 ||
            xo == 417) { // CR logic
            crbit_to(T1, A);
            crbit_to(T2, B);
            switch (xo) {
            case 257:
            case 225:
                op3(ANDw, T1, T1, T2);
                break;
            case 449:
            case 33:
                op3(ORRw, T1, T1, T2);
                break;
            case 193:
            case 289:
                op3(EORw, T1, T1, T2);
                break;
            case 129:
                op3(BICw, T1, T1, T2);
                break;
            case 417:
                op3(ORNw, T1, T1, T2);
                E(0x12000000 | T1 << 5 | T1);
                break; // and #1
            }
            if (xo == 225 || xo == 33 || xo == 289)
                E(0x52000000 | T1 << 5 | T1); // eor #1
            strw(T1, ENV, OFF(jit_tmp));
            int fd = D >> 2, h = crf(fd); // nibble of field D
            E(0x52800000 | T1);
            E(0xD37EFC00 | h << 5 | T2);
            bfm(T1, T2, 29, 0);
            E(0xF100001F | h << 5);
            cset(T2, GT);
            bfm(T1, T2, 30, 0);
            E(0x7100001F | h << 5);
            cset(T2, EQ);
            bfm(T1, T2, 31, 0);
            E(0xCA000000 | h << 16 | 2u << 10 | h << 5 | T2);
            E(0xD37FFC00 | T2 << 5 | T2);
            bfm(T1, T2, 0, 0);
            ldrw(T2, ENV, OFF(jit_tmp));
            bfm(T1, T2, (32 - (3 - (D & 3))) & 31, 0); // the new bit
            E(0x8B000000 | T1 << 16 | 3u << 10 | ENV << 5 | T2); // x30 = ENV + 8 * nibble
            ldrx(fd ? T0 : H_CR0, T2, OFF(crtab));
            if (fd)
                strx(T0, ENV, OCR(fd));
            return 0;
        }
        if (xo != 16 && xo != 528)
            return -1;
        if (!(bo & 4) && (!(bo & 16) || xo == 528))
            return -1; // CTR together with CR; bcctr with CTR is invalid
        uint32_t *br;
        if (!(bo & 4)) {
            E(0x51000400 | H_CTR << 5 | H_CTR);
            br = cp;
            E((bo & 2 ? 0x35000000u : 0x34000000u) | H_CTR);
        } // bdnzlr/bdzlr
        else
            br = (bo & 16) ? NULL : br_crbit(bi, !(bo >> 3 & 1));
        logi(ANDi, ANDw, T0, xo == 16 ? H_LR : H_CTR, ~3u); // the target (bclrl: the old LR)
        if (rc)
            movw(H_LR, pc + 4);
        exit_ind(xo == 16 ? 1 : 2);
        /* Not taken: a conditional bclrl/bcctrl writes LR all the same (Classic's bcctrl on a CR bit went to the
         * interpreter 7 million times in a few minutes before this) */
        if (br) {
            fix(br, cp);
            if (rc)
                movw(H_LR, pc + 4);
            exit_to(pc + 4);
        }
        return 1;
    }
    case 3: { /* twi: the program exception (trap) in the VM, as sc's 0xC00 below; Classic's calls into the kernel are
                 * twi 31 (47 million interpreter entries in a few minutes of Classic when this went to the interpreter) */
        unsigned to = in >> 21 & 31;
        if (!to)
            return 0; // never traps
        if (!(jsys == 2 || (jsys && vm_sc == 2)) || !jit_vm_buf || !vm_sc)
            return -1;
        uint32_t *skip = NULL;
        if (to != 31) { // TO 16 8 4 2 1: < > = signed, < > unsigned
            static const uint8_t cond[5] = {LT, GT, EQ, CC, HI};
            uint32_t *hit[5];
            int nh = 0;
            int a = src(A, T0);
            movw(T2, (uint32_t)(int32_t)(int16_t)in);
            E(0x6B00001F | T2 << 16 | a << 5); // cmp wA, w30
            for (int k = 0; k < 5; k++)
                if (to >> (4 - k) & 1) {
                    hit[nh++] = cp;
                    E(0x54000000 | cond[k]);
                }
            skip = cp;
            E(0x14000000); // no trap: on (patched below)
            for (int k = 0; k < nh; k++)
                fix(hit[k], cp);
        }
        exception(pc, 0x700, 0x20000, X_INTERP); // SRR1: trap
        if (skip)
            b_at(skip, cp);
        return 0;
    }
    case 17: // sc: on the machine, the 0xC00 exception directly in the VM
        if ((pc & 0xfff) >= 12 && be32(gm + pc - 12) == 0x3860000c && be32(gm + pc - 8) == 0x38800001 &&
            be32(gm + pc - 4) == 0x3800002e)
            return -1; // perhaps Mac OS 9's idle task's call (ppc_idle_task_sc): the interpreter runs this sc
        if ((vm_sc == 3 && kpr) || (vm_sc == 4 && !kpr))
            exit_why(pc + 4, X_SC);
        else
            exception(pc + 4, 0xC00, 0, X_SC);
        return 1;
    case 21: { // rlwinm
        int sh = B, mb = in >> 6 & 31, me = in >> 1 & 31, s = src(D, T0), d = dst(A);
        uint32_t m = ppc_mask(mb, me);
        int w = me - mb + 1, lsb = 31 - me;
        if (mb == 0 && me == 31 - sh)
            ubfm(d, s, (32 - sh) & 31, 31 - sh); // slwi
        else if (mb <= me && me == 31 && sh && 32 - sh + w <= 32)
            ubfm(d, s, 32 - sh, 31 - sh + w); // ubfx (srwi and field extract)
        else if (mb <= me && lsb == sh && sh)
            ubfm(d, s, (32 - lsb) & 31, w - 1); // ubfiz
        else if (!sh) {
            if (m == ~0u)
                mov32(d, s);
            else
                logi(ANDi, ANDw, d, s, m);
        } else {
            rorw(d, s, 32 - sh);
            if (m != ~0u)
                logi(ANDi, ANDw, d, d, m);
        }
        if (rc)
            rec(d);
        put(A, d);
        return 0;
    }
    case 20: { // rlwimi
        int sh = B, mb = in >> 6 & 31, me = in >> 1 & 31, s = src(D, T0);
        uint32_t m = ppc_mask(mb, me);
        int hA = hreg(A), ra = hA >= 0 ? hA : (ldrw(T1, ENV, OGPR(A)), T1);
        if (m == ~0u)
            rorw(ra, s, 32 - sh);
        else if (mb <= me) {
            int lsb = 31 - me, w = me - mb + 1;
            rorw(T0, s, lsb - sh);
            bfm(ra, T0, (32 - lsb) & 31, w - 1);
        } else {
            rorw(T0, s, 32 - sh);
            uint32_t f1 = 0, f2 = 0;
            bm32(m, &f1);
            bm32(~m, &f2);
            E(ANDi | f1 | T0 << 5 | T0);
            E(ANDi | f2 | ra << 5 | ra);
            op3(ORRw, ra, ra, T0);
        }
        if (rc)
            rec(ra);
        put(A, ra);
        return 0;
    }
    case 23: {
        int s = src(D, T0), b = src(B, T1), d = dst(A);
        uint32_t m = ppc_mask(in >> 6 & 31, in >> 1 & 31); // rlwnm
        op3(SUBw, T1, ZR, b);
        op3(RORVw, d, s, T1);
        if (m != ~0u)
            logi(ANDi, ANDw, d, d, m);
        if (rc)
            rec(d);
        put(A, d);
        return 0;
    }
    case 24:
    case 25:
    case 26:
    case 27:
    case 28:
    case 29: {
        int s = src(D, T0), d = dst(A);
        uint32_t imm = op & 1 ? uimm << 16 : uimm;
        if (op >= 28)
            logi(ANDi, ANDw, d, s, imm);
        else if (!imm)
            mov32(d, s);
        else
            logi(op < 26 ? ORRi : EORi, op < 26 ? ORRw : EORw, d, s, imm);
        if (op >= 28)
            rec(d);
        put(A, d);
        return 0;
    }
    case 48:
    case 49:
    case 50:
    case 51:
    case 52:
    case 53:
    case 54:
    case 55: { // lfs lfd stfs stfd (and update forms)
        fp_check(pc);
        int e = ea_d(A, simm);
        if (op < 52)
            fload(op < 50, D, e);
        else
            fstore(op < 54, D, e);
        if (op & 1)
            upd(A, e);
        return 0;
    }
    case 59:
        if ((in >> 1 & 31) == 24 && fp_more_enabled)
            return fp_res(in, pc); // fres (PT_FP_MORE)
        return fp_arith(in, pc, 1); // single precision
    case 63: { // fmr fneg fabs fnabs leave FPSCR alone
        int xo = in >> 1 & 0x3ff;
        if (!rc && (xo == 583 || xo == 711 || xo == 134 || xo == 38 ||
                    xo == 70)) { // mffs mtfsf mtfsfi mtfsb1 mtfsb0: as the interpreter
            fp_check(pc);
            if ((xo == 38 || xo == 70) && (D == 1 || D == 2))
                return 0; // FEX, VX: summary bits, unchanged
            if (xo == 711 && (in >> 17 & 0x18) == 0x18) {
                if (fp_lazy_enabled)
                    E(0x79000000u | (OFF(fs_kind) / 2) << 10 | ENV << 5 | ZR);
            } // fields 3, 4: FR FI FPRF rewritten
            else
                fp_settle_site(pc);
            ldrw(T0, ENV, OFF(fpscr));
            if (xo == 583) {
                E(0xB24D3000 | T0 << 5 | T0);
                fbits_store(D, T0);
                return 0;
            } // | 0xFFF8…
            fp_guarded = fp_xx = 0; /* mtfsf/mtfsfi can change RN, NI, exception enables and XX. */
            uint32_t m = 0, v = 0, f;
            if (xo == 711) {
                for (int i = 0; i < 8; i++)
                    if (in >> 17 & 0x80 >> i)
                        m |= 0xFu << (28 - 4 * i);
            } else if (xo == 134) {
                m = 0xFu << (28 - 4 * (D >> 2));
                v = (B >> 1 & 15) << (28 - 4 * (D >> 2));
            } else {
                m = 0x80000000u >> D;
                v = xo == 38 ? m : 0;
            }
            m &= ~0x60000000u;
            movw(T1, m); // FEX and VX are summary bits
            if (xo == 38 && m & 0x1FF80700u) {
                E(0x6A00001F | T1 << 16 | T0 << 5);
                cset(T2, EQ);
                E(ORRw | T2 << 16 | 31u << 10 | T0 << 5 | T0);
            } // a new exception bit: FX
            op3(BICw, T0, T0, T1);
            if (xo == 711) {
                ldrw(T2, ENV, OFF(fpr) + 8u * B);
                op3(ANDw, T2, T2, T1);
                op3(ORRw, T0, T0, T2);
            } else if (v & m) {
                movw(T2, v & m);
                op3(ORRw, T0, T0, T2);
            }
            logi(ANDi, ANDw, T0, T0, ~0x60000000u); // fp_summ:
            movw(T1, 0x01F80700);
            E(0x6A00001F | T1 << 16 | T0 << 5);
            cset(T1, NE);
            E(ORRw | T1 << 16 | 29u << 10 | T0 << 5 | T0); // VX = |VX*
            ubfm(T1, T0, 22, 31);
            op3(ANDw, T1, T1, T0);
            bm32(0xF8, &f);
            E(ANDSi | f | T1 << 5 | ZR); // FEX = |(exception & enable)
            cset(T1, NE);
            E(ORRw | T1 << 16 | 30u << 10 | T0 << 5 | T0);
            strw(T0, ENV, OFF(fpscr));
            return 0;
        }
        if ((xo & 31) == 26 && fp_more_enabled)
            return fp_rsqrte(in, pc); // frsqrte (PT_FP_MORE)
        if ((xo & 31) >= 18)
            return (xo & 31) == 23 ? fp_xform(in, pc) : fp_arith(in, pc, 0); // A-form (fsel: no FPSCR)
        if (xo != 72 && xo != 40 && xo != 264 && xo != 136) {
            int r = fp_xform(in, pc);
            if (r == 0 && (xo == 12 || xo == 14 || xo == 15))
                fp_cr1(in);
            return r;
        }
        fp_check(pc);
        if (fp_moves_enabled && fcache_active &&
            (fmap[D] >= 0 || (fmap[B] >= 0 && (fvalid >> B & 1) && !(fsf >> B & 1)))) {
            fp_move((unsigned)xo, D, B);
            fp_cr1(in);
            return 0;
        }
        fsgl = 1;
        fbits_load(T1, B);
        fsgl = 0; // the file is exact: B may be single format
        if (xo == 40)
            E(0xD2410000 | T1 << 5 | T1);
        else if (xo == 264)
            E(0x9240F800 | T1 << 5 | T1);
        else if (xo == 136)
            E(0xB2410000 | T1 << 5 | T1);
        fbits_store(D, T1);
        fp_cr1(in);
        return 0;
    }
    case 32:
    case 33:
    case 34:
    case 35:
    case 40:
    case 41:
    case 42:
    case 43: {
        Addr ad = addr_d(A, simm, SZ[op - 32], op & 1);
        load(LKIND[op - 32], D, ad);
        if (op & 1)
            upd(A, ad.base);
        return 0;
    }
    case 36:
    case 37:
    case 38:
    case 39:
    case 44:
    case 45: {
        Addr ad = addr_d(A, simm, SZ[op - 32], op & 1);
        store(LKIND[op - 32], D, ad);
        if (op & 1)
            upd(A, ad.base);
        return 0;
    }
    case 46:
    case 47: { // lmw/stmw
        int e = ea_d(A, simm);
        mov32(T0, e);
        for (int r = D; r < 32; r++) {
            Addr ad = {T0, zbase ? (r - D) * 4 : 0};
            if (op == 46)
                load(0, r, ad);
            else
                store(0, r, ad);
            if (!zbase && r < 31)
                E(0x11001000 | T0 << 5 | T0);
        }
        return 0;
    }
    case 31: {
        int xo = in >> 1 & 0x3ff, xo9 = xo & 0x1ff;
        switch (xo9) { // XO-form arithmetic; OE=1 sets OV (and SO)
        case 266:
        case 40:
        case 104:
        case 235:
        case 75:
        case 11:
        case 491:
        case 459:
        case 10:
        case 8:
        case 138:
        case 136:
        case 202:
        case 200:
        case 234:
        case 232: {
            int oe = in >> 10 & 1;
            if (oe && (xo9 == 75 || xo9 == 11))
                return -1; // mulhw/mulhwu have no OE form
            int needb = !(xo9 == 104 || xo9 == 202 || xo9 == 200 || xo9 == 234 || xo9 == 232);
            int a = src(A, T0), b = needb ? src(B, T1) : ZR, d = dst(D);
            int withca = xo9 == 138 || xo9 == 136 || xo9 == 202 || xo9 == 200 || xo9 == 234 || xo9 == 232;
            if (withca) {
                ldrw(T2, ENV, OFF(ca));
                E(0x7100041F | T2 << 5);
            } // C = CA
            if (xo9 == 234 || xo9 == 232)
                movw(T1, ~0u);
            switch (xo9) {
            case 266:
                op3(oe ? ADDSw : ADDw, d, a, b);
                break;
            case 40:
                op3(oe ? SUBSw : SUBw, d, b, a);
                break;
            case 104:
                op3(oe ? SUBSw : SUBw, d, ZR, a);
                break;
            case 235:
                if (!oe) {
                    op3(MULw, d, a, b);
                    break;
                } // mullwo: OV = the product does not fit
                op3(SMULL, T2, a, b);
                mov32(d, T2);
                E(0xEB3EC3DF);
                break; // cmp x30, w30, sxtw
            case 75:
                op3(SMULL, d, a, b);
                E(0xD360FC00 | d << 5 | d);
                break;
            case 11:
                op3(UMULL, d, a, b);
                E(0xD360FC00 | d << 5 | d);
                break;
            case 491:
                if (oe) {
                    movw(T2, 0x80000000u);
                    E(0x6B00001F | T2 << 16 | a << 5); // divwo: OV = /0 or INT_MIN/-1, before d
                    E(0x3A410800 | b << 5);
                    E(0x7A401804 | b << 5);
                } // ccmn b, #1, #0, eq; ccmp b, #0, #4, ne
                op3(SDIVw, d, a, b);
                break; // (ARM's results, 0 and INT_MIN, are the interpreter's)
            case 459:
                if (oe)
                    E(0x7100001F | b << 5);
                op3(UDIVw, d, a, b);
                break; // divwuo: OV = /0
            case 10:
                op3(ADDSw, d, a, b);
                break;
            case 8:
                op3(SUBSw, d, b, a);
                break;
            case 138:
                op3(ADCSw, d, a, b);
                break;
            case 136:
                op3(SBCSw, d, b, a);
                break;
            case 202:
                op3(ADCSw, d, a, ZR);
                break;
            case 200:
                op3(SBCSw, d, ZR, a);
                break;
            case 234:
                op3(ADCSw, d, a, T1);
                break;
            case 232:
                op3(SBCSw, d, T1, a);
                break;
            }
            if (withca || xo9 == 10 || xo9 == 8)
                set_ca();
            if (oe) { // OV = the ARM V flag (mullwo: NE; divides: EQ), as the interpreter
                cset(T2, xo9 == 235 ? NE : xo9 == 491 || xo9 == 459 ? EQ : VS);
                strw(T2, ENV, OFF(ov));
                if (!kso) { // SO=0 block: an overflow sets SO; the rest runs in the SO=1 block
                    uint32_t *nov = cp;
                    E(0x34000000 | T2); // cbz w30
                    movw(T2, 1);
                    strw(T2, ENV, OFF(so));
                    if (rc) {
                        sxtw(H_CR0, d);
                        so_cr(H_CR0, T2);
                    }
                    put(D, d);
                    so_switch(pc + 4);
                    fix(nov, cp);
                }
            }
            if (rc)
                rec(d);
            put(D, d);
            return 0;
        }
        }
        switch (xo) {
        case 0:
        case 32: { // cmp / cmpl
            if (D & 1)
                return -1;
            int f = D >> 2, v = f ? T0 : H_CR0, a = src(A, T0), b = src(B, T1);
            if (try_fuse(f, xo == 0, a, b, 0, pc))
                return 0;
            if (next_kills(pc, f))
                return 0;
            cr_cmp(f, v, a, b, 0, xo == 0);
            return 0;
        }
        case 28:
        case 60:
        case 444:
        case 412:
        case 316:
        case 476:
        case 124:
        case 284:
        case 24:
        case 536: {
            int s = src(D, T0), b = src(B, T1), d = dst(A);
            switch (xo) {
            case 28:
                op3(ANDw, d, s, b);
                break;
            case 60:
                op3(BICw, d, s, b);
                break;
            case 444:
                if (D == B)
                    mov32(d, s);
                else
                    op3(ORRw, d, s, b);
                break;
            case 412:
                op3(ORNw, d, s, b);
                break;
            case 316:
                op3(EORw, d, s, b);
                break;
            case 476:
                op3(ANDw, d, s, b);
                E(0x2A2003E0 | d << 16 | d);
                break;
            case 124:
                op3(ORRw, d, s, b);
                E(0x2A2003E0 | d << 16 | d);
                break;
            case 284:
                op3(EONw, d, s, b);
                break;
            case 24:
            case 536:
                logi(ANDi, ANDw, T1, b, 63);
                op3(xo == 24 ? LSLVx : LSRVx, T1, s, T1);
                mov32(d, T1);
                break;
            }
            if (rc)
                rec(d);
            put(A, d);
            return 0;
        }
        case 792: { // sraw: CA = (rS < 0) and lost bits
            int s = src(D, T0), b = src(B, T1);
            logi(ANDi, ANDw, T2, b, 63);
            sxtw(T0, s);
            E(0x9AC02800 | T2 << 16 | T0 << 5 | T1); // asrv x17, x16, x30
            E(0x9AC02000 | T2 << 16 | T1 << 5 | T2); // lslv x30, x17, x30
            E(0xEB00001F | T0 << 16 | T2 << 5);
            cset(T2, NE); // shifted back != original: bits were lost
            E(0x0A400000 | T0 << 16 | 31u << 10 | T2 << 5 | T2);
            strw(T2, ENV, OFF(ca)); // and w30, w30, w16, lsr #31
            if (rc)
                rec(T1);
            put(A, T1);
            return 0;
        }
        case 146: { // mtmsr: no exit unless the mode changes
            if (kpr)
                return -1;
            fp_checked = vmx_checked = 0; /* MSR.FP and VEC can change without ending this block. */
            int s = src(D, T0);
            logi(ANDi, ANDw, T1, s, jmsr);
            ldrw(T2, ENV, OFF(msr));
            op3(EORw, T2, T2, T1);
            movw(T0, ~(uint32_t)(MSR_EE | MSR_FP | MSR_ME | MSR_FE0 | MSR_FE1 | MSR_RI | MSR_IP | MSR_PMM | vm_vec));
            E(0x6A00001F | T0 << 16 | T2 << 5);
            uint32_t *b1 = cp;
            E(0x54000000 | NE); // IR/DR/PR/POW/SE... changed
            strw(T1, ENV, OFF(msr));
            op3(ANDw, T2, T2, T1);
            uint32_t *b2 = cp;
            E(0x36000000 | 15u << 19 | T2); // EE not turned on: continue
            uint32_t *b3 = NULL; // on the machine (sys=2) irq is raised for every interrupt:
            if (jsys == 2) {
                ldrw(T0, ENV, OFF(pend_masked));
                b3 = cp;
                E(0x34000000 | T0);
            } // does one wait for EE? The stand always exits
            movw(T1, 1);
            strw(T1, ENV, OFF(irq));
            exit_why(pc + 4, X_MODE);
            fix(b1, cp);
            if ((jsys == 2 || (jsys && vm_msr == 2)) && jit_vm_buf &&
                vm_msr) { // IR/DR/PR change in the VM: like rfi, to pc + 4 with the mode's TTBR
                movw(T0, ~(uint32_t)(MSR_EE | MSR_FP | MSR_ME | MSR_FE0 | MSR_FE1 | MSR_RI | MSR_IP | MSR_PMM | MSR_IR |
                                     MSR_DR | MSR_PR | vm_vec));
                E(0x6A00001F | T0 << 16 | T2 << 5);
                uint32_t *s1 = cp;
                E(0x54000000 | NE); // POW, SE, LE...: environment
                ldrw(T0, ENV, OFF(icbi_n));
                uint32_t *s2 = cp;
                E(0x35000000 | T0);
                op3(ANDw, T0, T2, T1);
                uint32_t *e1 = cp;
                E(0x36000000 | 15u << 19 | T0);
                ldrw(T0, ENV, OFF(pend_masked));
                uint32_t *s3 = cp;
                E(0x35000000 | T0);
                fix(e1, cp);
                logi(ANDi, ANDw, T0, T1, MSR_IR | MSR_DR);
                uint32_t *d1 = cp;
                E(0x34000000 | T0); // IR or DR on: SRs and BATs from real mode must be in the tables
                ldrw(T0, ENV, OFF(srgen));
                ldrw(T2, ENV, OFF(srgen_ok));
                E(0x6B00001F | T2 << 16 | T0 << 5);
                if (srsw_fn)
                    flush_cache_regs();
                uint32_t *s4 = sr_site();
                fix(d1, cp);
                strw(T1, ENV, OFF(msr));
                movw(T0, pc + 4);
                flush_cache_regs();
                jump_dyn();
                fix(s1, cp);
                fix(s2, cp);
                fix(s3, cp);
                fix(s4, cp);
            }
            strw(T1, ENV, OFF(msr));
            movw(T1, 1);
            strw(T1, ENV, OFF(irq));
            exit_why(pc + 4, X_MODE);
            fix(b2, cp);
            if (b3)
                fix(b3, cp);
            return 0;
        }
        case 982: { /* icbi: the previous icbi's page, or a physical page without translated code (cm): nothing; otherwise the
                       * page joins the list the next isync drops, as in the interpreter (XNU's sync_cache64 runs it over every
                       * new page). The VM finds the page with AT (the ARM tables); outside it, DR=1: the interpreter, as on a
                       * full list or a page the ARM tables lack. */
            int e = ea_x(A, B);
            logi(ANDi, ANDw, T1, e, ~0xFFFu);
            ldrw(T2, ENV, OFF(msr));
            ubfm(T2, T2, 4, 4);
            E(ORRw | T2 << 16 | 1u << 10 | T1 << 5 | T1);
            logi(ORRi, ORRw, T1, T1, 1);
            ldrw(T2, ENV, OFF(icbi_lea));
            E(0x6B00001F | T2 << 16 | T1 << 5);
            uint32_t *ok = cp;
            E(0x54000000 | EQ);
            uint32_t *s1;
            if (jit_vm_buf) {
                E(0xD5087800 | T1);
                E(0xD5033FDF);
                E(0xD5387400 | T2); // at s1e1r, x17; isb; mrs x30, par_el1
                s1 = cp;
                E(0x37000000 | T2);
                E(0xD34C7C00 | T2 << 5 | T0);
            } // tbnz w30, #0 (F); ubfx x16, x30, #12, #20
            else {
                s1 = cp;
                E(0x37000000 | 1u << 19 | T1);
                ubfm(T0, T1, 12, 31);
            } // tbnz w17, #1 (DR=1); w16 = EA's page
            if (jit_smp)
                E(0xD5033BBF); // dmb ish: the guest's store of new code, then this look at the code map
            ldrx(T2, ENV, OFF(jit_codemap));
            E(0x38606800 | T0 << 16 | T2 << 5 | T2); // ldrb w30, [x30, x16]
            uint32_t *none = cp;
            E(0x34000000 | T2);
            ldrw(T2, ENV, OFF(icbi_n));
            E(0x7101001F | T2 << 5);
            uint32_t *s2 = cp;
            E(0x54000000 | CS); // cmp w30, #64; b.hs
            E(0x11000400 | T2 << 5 | T2);
            strw(T2, ENV, OFF(icbi_n));
            E(0x8B204800 | T2 << 16 | ENV << 5 | T2); // x30 = ENV + 4 * ++n
            ubfm(T0, T0, 20, 19);
            strw(T0, T2, OFF(icbi_ea) - 4);
            strw(T1, ENV, OFF(icbi_lea));
            uint32_t *done = cp;
            E(0);
            fix(s1, cp);
            fix(s2, cp);
            exit_why(pc, X_INTERP);
            fix(ok, cp);
            fix(none, cp);
            b_at(done, cp);
            return 0;
        }
        case 597:
        case 725: { // lswi/stswi: n bytes at EA (rA|0), zbase only
            if (!zbase)
                return -1;
            int n = B ? B : 32;
            if (A)
                mov32(T2, src(A, T0));
            else
                movw(T2, 0);
            for (int i = 0; i < n; i += 4) {
                int r = (D + i / 4) & 31, k = n - i < 4 ? n - i : 4;
                if (xo == 597) {
                    if (k == 4) {
                        E(0xB9400000 | (uint32_t)(i / 4) << 10 | T2 << 5 | T1);
                        E(REVw | T1 << 5 | T1);
                    } else {
                        movw(T1, 0);
                        for (int j = 0; j < k; j++) {
                            E(0x39400000 | (uint32_t)(i + j) << 10 | T2 << 5 | T0);
                            E(ORRw | T0 << 16 | (uint32_t)(24 - 8 * j) << 10 | T1 << 5 | T1);
                        }
                    }
                    put(r, T1);
                } else {
                    int s = src(r, T1);
                    if (k == 4) {
                        E(REVw | s << 5 | T0);
                        E(0xB9000000 | (uint32_t)(i / 4) << 10 | T2 << 5 | T0);
                    } else
                        for (int j = 0; j < k; j++) {
                            E(0x53000000 | (uint32_t)(24 - 8 * j) << 16 | 31u << 10 | s << 5 | T0);
                            E(0x39000000 | (uint32_t)(i + j) << 10 | T2 << 5 | T0);
                        }
                }
            }
            return 0;
        }
        case 533:
        case 661: { // lswx/stswx: n = XER[25-31] bytes, registers through ENV
            if (!zbase)
                return -1; // a device would see extra reads (and writes) of the end bytes
            int e = ea_x(A, B);
            mov32(T2, e);
            uint32_t f3, f31;
            bm32(3, &f3);
            bm32(31, &f31);
            ldrw(T0, ENV, OFF(xer_bc));
            logi(ANDi, ANDw, T0, T0, 0x7f);
            uint32_t *z = cp;
            E(0x34000000 | T0); // n = 0: nothing
            E(0x8B000000 | T0 << 16 | T2 << 5 | T1);
            E(0xD1000400 | T1 << 5 | T1); // x17 = EA + n - 1
            if (xo == 533) {
                E(0x39400000 | T1 << 5 | T1);
                E(0x39400000 | T2 << 5 | T1);
            } // end bytes first: a DSI comes before any change
            else {
                E(0x39400000 | T1 << 5 | T0);
                E(0x39000000 | T1 << 5 | T0);
                E(0x39400000 | T2 << 5 | T0);
                E(0x39000000 | T2 << 5 | T0);
                ldrw(T0, ENV, OFF(xer_bc));
                logi(ANDi, ANDw, T0, T0, 0x7f);
            }
            flush_cache_regs();
            for (int g = 0; g < 32; g++)
                if (GMAP[g] >= 0)
                    strw(GMAP[g], ENV, OGPR(g));
            movw(0, D);
            movw(1, 0);
            movw(2, 0);
            uint32_t *lp = cp; // w0 register, w1 word, w2 i
            if (xo == 533) {
                E(LDRB_r | 2u << 16 | T2 << 5 | 3);
                E(ORRw | 1u << 16 | 8u << 10 | 3u << 5 | 1);
                E(0x11000400 | 2u << 5 | 2);
                E(ANDSi | f3 | 2u << 5 | ZR);
                uint32_t *nf = cp;
                E(0x54000000 | NE);
                E(0x8B000000 | 0u << 16 | 2u << 10 | ENV << 5 | 4);
                strw(1, 4, OGPR(0));
                E(0x11000400 | 0u << 5 | 0);
                E(ANDi | f31 | 0u << 5 | 0);
                movw(1, 0);
                fix(nf, cp);
                E(0x6B00001F | T0 << 16 | 2u << 5);
                E(0x54000000 | ((uint32_t)(lp - cp) & 0x7ffff) << 5 | CC);
                E(ANDSi | f3 | 2u << 5 | 3);
                uint32_t *full = cp;
                E(0x54000000 | EQ); // partial last word: bytes on the left, zeros on the right
                ubfm(3, 3, 29, 28);
                movw(4, 32);
                op3(SUBw, 4, 4, 3);
                E(0x1AC02000 | 4u << 16 | 1u << 5 | 1);
                E(0x8B000000 | 0u << 16 | 2u << 10 | ENV << 5 | 4);
                strw(1, 4, OGPR(0));
                fix(full, cp);
                for (int g = 0; g < 32; g++)
                    if (GMAP[g] >= 0 || cmap[g] >= 0)
                        ldrw(GMAP[g] >= 0 ? GMAP[g] : cmap[g], ENV, OGPR(g));
            } else {
                E(ANDSi | f3 | 2u << 5 | ZR);
                uint32_t *nl = cp;
                E(0x54000000 | NE);
                E(0x8B000000 | 0u << 16 | 2u << 10 | ENV << 5 | 4);
                ldrw(1, 4, OGPR(0));
                E(0x11000400 | 0u << 5 | 0);
                E(ANDi | f31 | 0u << 5 | 0);
                fix(nl, cp);
                ubfm(3, 1, 24, 31);
                E(STRB_r | 2u << 16 | T2 << 5 | 3);
                ubfm(1, 1, 24, 23);
                E(0x11000400 | 2u << 5 | 2);
                E(0x6B00001F | T0 << 16 | 2u << 5);
                E(0x54000000 | ((uint32_t)(lp - cp) & 0x7ffff) << 5 | CC);
                for (int g = 0; g <= 4; g++)
                    ldrw(g, ENV, OGPR(g));
            }
            fix(z, cp);
            return 0;
        }
        case 954:
        case 922:
        case 26:
        case 824: {
            int s = src(D, T0), d = dst(A);
            if (xo == 954)
                sbfm(d, s, 0, 7);
            else if (xo == 922)
                sbfm(d, s, 0, 15);
            else if (xo == 26)
                E(0x5AC01000 | s << 5 | d);
            else if (!B) {
                mov32(d, s);
                strw(ZR, ENV, OFF(ca));
            } else {
                uint32_t f = 0;
                bm32((1u << B) - 1, &f);
                E(ANDSi | f | s << 5 | ZR);
                cset(T1, NE);
                E(ANDw | 1u << 22 | s << 16 | 31u << 10 | T1 << 5 | T1);
                strw(T1, ENV, OFF(ca));
                sbfm(d, s, B, 31);
            }
            if (rc)
                rec(d);
            put(A, d);
            return 0;
        }
        case 23:
        case 55:
        case 87:
        case 119:
        case 279:
        case 311:
        case 343:
        case 375:
        case 534:
        case 790: {
            int e = ea_x(A, B), k = xo == 534        ? 4
                                    : xo == 790      ? 5
                                    : (xo >> 6) == 0 ? 0
                                    : xo < 128       ? 1
                                    : xo < 320       ? 2
                                                     : 3;
            load(k, D, (Addr){e, 0});
            if (xo & 32 && xo < 400)
                upd(A, e);
            return 0;
        }
        case 151:
        case 183:
        case 215:
        case 247:
        case 407:
        case 439:
        case 662:
        case 918: {
            int e = ea_x(A, B), k = xo == 662 ? 4 : xo == 918 ? 5 : xo < 200 ? 0 : xo < 300 ? 1 : 2;
            store(k, D, (Addr){e, 0});
            if (xo & 32 && xo < 500)
                upd(A, e);
            return 0;
        }
        case 6:
        case 38:
        case 7:
        case 39:
        case 71:
        case 135:
        case 167:
        case 199: {
            if (!(jmsr & MSR_VEC) || !vmx_mem_enabled || !vmx_int2_enabled)
                return -1;
            vmx_check(pc);
            int e = ea_x(A, B);
            mov32(T0, e);
            uint32_t vo = OFF(vr) + 16u * D;
            if (xo == 6 || xo == 38) { /* lvsl/lvsr: no access to the guest EA */
                logi(ANDi, ANDw, T0, T0, 15);
                if (xo == 38) {
                    movw(T1, 16);
                    op3(SUBw, T0, T1, T0);
                }
                lvsl_base(0);
                E(0x4e010e01u);
                E(0x4e218400u); /* dup v1.16b,w16; add byte indices */
                E(0x3d800000u | (vo / 16) << 10 | ENV << 5);
                return 0;
            }
            unsigned n = xo == 7 || xo == 135 ? 1 : xo == 39 || xo == 167 ? 2 : 4;
            logi(ANDi, ANDw, T0, T0, ~(n - 1));
            ubfm(T2, T0, 0, 3);
            E(0x8b000000u | T2 << 16 | ENV << 5 | T2);
            if (vo >> 12)
                E(0x91400000u | (vo >> 12) << 10 | T2 << 5 | T2);
            static const uint32_t loads[3] = {0x39400000u, 0x79400000u, 0xb9400000u};
            unsigned k = n == 1 ? 0 : n == 2 ? 1 : 2;
            int st = xo >= 135;
            uint32_t op = loads[k] | ((vo & 4095) / n) << 10 | T2 << 5 | T1;
            if (st) {
                E(op);
                mem(0, n, T1, (Addr){T0, 0});
            } else {
                mem(1, n, T1, (Addr){T0, 0});
                E(op & ~0x00400000u);
            }
            return 0;
        }
        case 103:
        case 359:
        case 231:
        case 487: { // lvx/lvxl/stvx/stvxl: 16 bytes at EA & ~15 <-> VR as is
            if (!(jmsr & MSR_VEC) || !vmx_mem_enabled)
                return -1; // (VR is in memory order; two 64-bit accesses: ISV for MMIO,
            vmx_check(pc); //  one page, so no partial store)
            int e = ea_x(A, B);
            uint32_t vo = OFF(vr) + 16u * D;
            logi(ANDi, ANDw, T0, e, ~15u);
            if (!zbase)
                E(0x8B204000 | T0 << 16 | (uint32_t)sm_base(T0, 16, !(xo == 103 || xo == 359), -1) << 5 |
                  T0); // add x16, x28, w16, uxtw
            if (xo == 103 || xo == 359) {
                E(0xF9400000 | T0 << 5 | T1);
                E(0xF9400400 | T0 << 5 | T2);
                if (vmx_lvx_q) { /* one store pair: a single 16-byte store, so a 16-byte load of the VR (an AltiVec
                    * operation, a cached VR's reload in vr_wrote) gets the value forwarded, with no GPR -> vector
                    * moves. Two 8-byte stores do not forward to such a load: it waits for them to reach the cache,
                    * behind stvx's misses in a streaming loop (Geekbench Stream Scale vector 9944 -> 2924, u271);
                    * fmov + ins + str q forwards but costs the moves and a second store entry against stp (Stream
                    * Copy vector 10313 -> 14258). PT_VMX_LVX_Q=0: two 8-byte stores. G5: the 970 backend's lvx
                    * can store the same way. */
                    E(0x91400000u | (vo >> 12) << 10 | ENV << 5 | T0);
                    unsigned offset = vo & 4095;
                    if (offset > 504) { // STP has a signed 7-bit offset in units of 8.
                        E(0x91000000u | offset << 10 | T0 << 5 | T0);
                        offset = 0;
                    }
                    E(0xA9000000u | (offset / 8) << 15 | T2 << 10 | T0 << 5 | T1);
                } else {
                    strx(T1, ENV, vo);
                    strx(T2, ENV, vo + 8);
                }
            } else {
                ldrx(T1, ENV, vo);
                ldrx(T2, ENV, vo + 8);
                E(0xF9000000 | T0 << 5 | T1);
                E(0xF9000400 | T0 << 5 | T2);
            }
            return 0;
        }
        case 371:
        case 339:
        case 467: { // mftb/mfspr/mtspr: LR, CTR, TB in the VM, SPRs without side effects
            int spr = A | B << 5;
            if (xo == 467 && spr == SPR_DEC && jsys == 2 && !kpr) {
                strw(src(D, T0), ENV, OFF(jit_dec_value));
                exit_why(pc + 4, X_MTDEC); /* The board must rearm its alarm before the next instruction. */
                return 1;
            }
            if (jsys == 2 && jit_vm_buf &&
                ((xo != 467 && (spr == 268 || spr == 269)) ||
                 (xo == 339 && spr == 22 && !kpr))) { // TB from the VM counter: tb_a + (CNTVCT * tb_m) >> 32
                E(0xD53BE040 | T0);
                ldrx(T1, ENV, OFF(tb_m));
                if (spr == SPR_DEC) {
                    uint32_t *running = cp;
                    E(0xB5000000u | T1); /* cbnz x17: DEC still runs while KeyLargo holds TB */
                    exit_why(pc, X_INTERP);
                    fix(running, cp);
                }
                E(0x9B007C00 | T1 << 16 | T0 << 5 | T2);
                E(0x9BC07C00 | T1 << 16 | T0 << 5 | T0); // mul x30; umulh x16
                E(0x93C00000 | T2 << 16 | 32u << 10 | T0 << 5 | T0); // extr x16, x16, x30, #32
                ldrx(T1, ENV, OFF(tb_a));
                E(0x8B000000 | T1 << 16 | T0 << 5 | T0);
                if (spr == 269)
                    E(0xD360FC00 | T0 << 5 | T0);
                if (spr == 22) {
                    ldrx(T1, ENV, OFF(dec_tbw));
                    op3(SUBw, T0, T0, T1);
                    ldrw(T1, ENV, OFF(dec_w));
                    op3(SUBw, T0, T1, T0);
                } // mfdec: dec_w - (TB - dec_tbw)
                put(D, T0);
                return 0;
            }
            if (xo == 371)
                return -1;
            if (spr == 8 || spr == 9) {
                if (xo == 339)
                    put(D, spr == 8 ? H_LR : H_CTR);
                else
                    mov32(spr == 8 ? H_LR : H_CTR, src(D, T0));
                return 0;
            }
            if (spr == 1 && xo == 339) { // mfxer (SO: the block's kind)
                ldrw(T1, ENV, OFF(xer_bc));
                logi(ANDi, ANDw, T1, T1, 0x7f);
                ldrw(T2, ENV, OFF(ca));
                E(ORRw | T2 << 16 | 29u << 10 | T1 << 5 | T1);
                ldrw(T2, ENV, OFF(ov));
                E(ORRw | T2 << 16 | 30u << 10 | T1 << 5 | T1);
                if (kso)
                    E(0x32010000 | T1 << 5 | T1); // orr w17, w17, #0x80000000
                put(D, T1);
                return 0;
            }
            if (spr == 1) { // mtxer; a new SO leaves for the block of the other kind at pc + 4
                int s = src(D, T0);
                ubfm(T2, s, 30, 30);
                strw(T2, ENV, OFF(ov));
                ubfm(T2, s, 29, 29);
                strw(T2, ENV, OFF(ca));
                logi(ANDi, ANDw, T2, s, 0x7f);
                strw(T2, ENV, OFF(xer_bc));
                uint32_t *b = cp;
                E((kso ? 0x37000000u : 0x36000000u) | 31u << 19 | s); // tbnz / tbz ws, #31: SO unchanged
                if (kso)
                    strw(ZR, ENV, OFF(so));
                else {
                    movw(T2, 1);
                    strw(T2, ENV, OFF(so));
                }
                so_switch(pc + 4);
                fix(b, cp);
                return 0;
            }
            if (xo == 467 && spr == 1008 && !kpr && vm_vec) { // mtspr HID0 (G4; its idle loop made 52k exits per 5 s):
                int v = src(D, T0);
                ldrw(T1, ENV, OFF(spr) + 4u * 1008); // a plain store unless HIGH_BAT/XBSEN/STEN change or XBSEN
                op3(EORw, T1, T1, v);
                logi(ANDi, ANDw, T2, v, HID0_XBSEN);
                op3(ORRw, T1, T1, T2); // is written (xgen, xbsen: interpreter)
                movw(T2, HID0_HIGH_BAT | HID0_XBSEN | HID0_STEN);
                E(0x6A00001Fu | T2 << 16 | T1 << 5); // tst
                uint32_t *ok = cp;
                E(0x54000000 | EQ);
                exit_why(pc, X_INTERP);
                fix(ok, cp);
                strw(v, ENV, OFF(spr) + 4u * 1008);
                return 0;
            }
            /* mtspr IBAT0-3/DBAT0-3 in real mode, as the interpreter's (mtspr and dbat_inv): the same value is no
             * change; a new one is stored and, for an IBAT or a DBAT block past 512 KiB before or after, moves bgen
             * and srgen and takes back the SR slots the environment published (vs_ok, as jit_run does before it
             * enters code after such a change) - nothing derived from a BAT is used before the MMU is on, and the way
             * there (rfi, mtmsr) compares srgen and finds no slot to install by itself. Mac OS 9's nanokernel loads
             * the BATs on every move between its task space and the idle task's: 109 000 exits in 5 s under
             * MacBench's FP tests (u763). With the MMU on, and for a small DBAT block (its pages go to the tlbie
             * list), the interpreter. */
            if (xo == 467 && spr >= 528 && spr <= 543 && !kpr) {
                uint32_t *slow[3], *plain = NULL, *large = NULL;
                unsigned slows = 0;
                int s = src(D, T0);
                ldrw(T1, ENV, OFF(msr));
                logi(ANDi, ANDw, T1, T1, MSR_IR | MSR_DR);
                slow[slows++] = cp;
                E(0x35000000 | T1); // cbnz w17: the MMU is on
                if (bat_xbl && !(spr & 1)) { // the upper word without the extended length bits unless XBSEN was set
                    mov32(T0, s);
                    s = T0;
                    ldrw(T1, ENV, OFF(xbsen));
                    uint32_t *on = cp;
                    E(0x35000000 | T1);
                    logi(ANDi, ANDw, T0, T0, ~0x1e000u);
                    fix(on, cp);
                }
                ldrw(T1, ENV, OFF(spr) + 4u * spr);
                E(0x6B00001F | T1 << 16 | (uint32_t)s << 5); // cmp ws, w17
                uint32_t *same = cp;
                E(0x54000000 | EQ);
                if (spr >= 536) { // a DBAT: the block of the upper word as it is (w17), then as it will be
                    if (spr & 1)
                        ldrw(T1, ENV, OFF(spr) + 4u * (spr - 1));
                    for (int k = 0; k < 1 + !(spr & 1); k++) {
                        int v = k ? s : T1, last = k == !(spr & 1);
                        logi(ANDi, ANDw, T2, v, 3);
                        uint32_t *invalid = cp;
                        E(0x34000000 | T2); // cbz w30: not valid, it maps nothing
                        ubfm(T2, v, 2, 12);
                        E(0x7100001F | 4u << 10 | T2 << 5); // cmp w30, #4: up to 128 pages go to the tlbie list
                        slow[slows++] = cp;
                        E(0x54000000 | CC);
                        if (!last) {
                            large = cp;
                            E(0x14000000);
                            fix(invalid, cp);
                        } else
                            plain = invalid;
                    }
                }
                if (large)
                    b_at(large, cp);
                ldrw(T1, ENV, OFF(bgen)); // bat_changed
                E(0x11000400 | T1 << 5 | T1);
                strw(T1, ENV, OFF(bgen));
                ldrw(T1, ENV, OFF(srgen));
                E(0x11000400 | T1 << 5 | T1);
                strw(T1, ENV, OFF(srgen));
                strw(ZR, ENV, OFF(vs_ok));
                if (plain)
                    fix(plain, cp);
                strw(s, ENV, OFF(spr) + 4u * spr);
                uint32_t *over = cp;
                E(0x14000000);
                for (unsigned i = 0; i < slows; i++)
                    fix(slow[i], cp);
                exit_why(pc, X_INTERP);
                b_at(over, cp);
                fix(same, cp);
                return 0;
            }
            if (!(xo == 339 ? plain_rd(spr) : plain_spr(spr)) || (kpr && spr & 16))
                return -1; // the rest, and privileged SPRs with PR=1: interpreter
            if (xo == 339) {
                int d = dst(D);
                ldrw(d, ENV, OFF(spr) + 4u * spr);
                put(D, d);
            } else
                strw(src(D, T0), ENV, OFF(spr) + 4u * spr);
            return 0;
        }
        case 83: {
            if (kpr)
                return -1;
            int d = dst(D);
            ldrw(d, ENV, OFF(msr));
            put(D, d);
            return 0;
        } // mfmsr
        case 595: {
            if (kpr)
                return -1;
            int d = dst(D);
            ldrw(d, ENV, OFF(sr) + 4u * (A & 15));
            put(D, d);
            return 0;
        } // mfsr
        case 659: {
            if (kpr)
                return -1;
            int b = src(B, T1);
            ubfm(T2, b, 28, 31);
            E(0x8B000000 | T2 << 16 | 2u << 10 | ENV << 5 | T2); // mfsrin
            int d = dst(D);
            ldrw(d, T2, OFF(sr));
            put(D, d);
            return 0;
        }
        case 983: { // stfiwx: the low FPR word as an integer (PT_FP_MORE)
            if (!fp_more_enabled)
                return -1;
            fp_check(pc);
            int e = ea_x(A, B);
            fbits_load(T1, D);
            E(REVw | T1 << 5 | T1);
            mem(0, 4, T1, (Addr){e, 0});
            return 0;
        }
        case 535:
        case 567:
        case 599:
        case 631:
        case 663:
        case 695:
        case 727:
        case 759: { // lfsx lfdx stfsx stfdx (and update forms)
            fp_check(pc);
            int e = ea_x(A, B), sgl = xo == 535 || xo == 567 || xo == 663 || xo == 695;
            if (xo < 650)
                fload(sgl, D, e);
            else
                fstore(sgl, D, e);
            if (xo & 32)
                upd(A, e);
            return 0;
        }
        case 210:
        case 242: { // mtsr/mtsrin: SR in CPU without an exit; with DR=1 an exit
            if (kpr)
                return -1; // (the environment installs segment mappings) unless a published slot fits
            int s = src(D, T0);
            if (xo == 210)
                movw(T2, (A & 15) * 4u);
            else {
                int b = src(B, T1);
                ubfm(T2, b, 28, 31);
                E(0x531E7400 | T2 << 5 | T2);
            }
            E(0x8B000000 | T2 << 16 | ENV << 5 | T2); // x30 = ENV + 4 * SR number
            ldrw(T1, T2, OFF(sr));
            E(0x6B00001F | s << 16 | T1 << 5);
            uint32_t *b1 = cp;
            E(0x54000000 | EQ); // unchanged: continue
            strw(s, T2, OFF(sr));
            ldrw(T1, ENV, OFF(srgen));
            E(0x11000400 | T1 << 5 | T1);
            strw(T1, ENV, OFF(srgen));
            ldrw(T1, ENV, OFF(msr));
            uint32_t *b2 = cp;
            E(0x36000000 | 4u << 19 | T1); // DR=0: continue
            /* With DR=1 (XNU's kernel sets SRs so) a published slot with the new SRs is installed here
             * (ttbr[1]: DR=1 PR=0) and the block goes on; not the segment this code runs from, whose code may change. */
            uint32_t *b3 = NULL, *b4 = NULL, *b5 = NULL;
            if (srsw_fn && !(xo == 210 && (A & 15) == pc >> 28)) {
                if (xo == 242) {
                    int b = src(B, T1);
                    ubfm(T1, b, 28, 31);
                    E(0x7100001F | (pc >> 28) << 10 | T1 << 5);
                    b3 = cp;
                    E(0x54000000 | EQ);
                } // cmp w17, #seg
                uint32_t *bl = cp;
                E(0x94000000u | ((uint32_t)(srsw_fn - bl) & 0x3ffffff));
                b4 = cp;
                E(0x34000000 | T0); // cbz w16: not published — the environment
                ldrx(T0, ENV, OFF(ttbr) + 8);
                E(0xD5182000 | T0);
                E(0xD5033FDF); // msr ttbr0_el1, x16; isb
                b5 = cp;
                E(0);
                fix(b4, cp);
                if (b3)
                    fix(b3, cp);
            }
            exit_why(pc + 4, X_MODE);
            fix(b1, cp);
            fix(b2, cp);
            if (b5)
                b_at(b5, cp);
            return 0;
        }
        case 20: { // lwarx: load, then reserve
            int e = ea_x(A, B);
            mov32(T2, e);
            load(0, D, (Addr){T2, 0});
            if (jit_smp)
                strw(src(D, T1), ENV, OFF(reserve_val));
            movw(T1, 1);
            strw(T1, ENV, OFF(reserve));
            strw(T2, ENV, OFF(reserve_addr));
            return 0;
        }
        case 150: { // stwcx.: store if the reservation is for this EA
            if (!rc)
                return -1;
            int e = ea_x(A, B);
            mov32(T2, e);
            ldrw(T1, ENV, OFF(reserve));
            uint32_t *b1 = cp;
            E(0x34000000 | T1); // cbz w17, failure
            ldrw(T1, ENV, OFF(reserve_addr));
            E(0x6B00001F | T2 << 16 | T1 << 5);
            uint32_t *b2 = cp;
            E(0x54000000 | NE);
            uint32_t *b4 = NULL;
            if (jit_smp) { /* another CPU may store here: the word changes only if it still holds what lwarx read */
                E(REVw | src(D, T0) << 5 | T0);
                ldrw(T1, ENV, OFF(reserve_val));
                E(REVw | T1 << 5 | T1);
                if (!zbase)
                    E(0x8B204000 | T2 << 16 | (uint32_t)sm_base(T2, 4, 1, -1) << 5 | T2); // add x30, x28, w30, uxtw
                E(0x88E0FC00 | T1 << 16 | T2 << 5 | T0); // casal w17, w16, [x30]: w17 = what was there
                ldrw(T0, ENV, OFF(reserve_val));
                E(REVw | T0 << 5 | T0);
                E(0x6B00001F | T0 << 16 | T1 << 5); // cmp w17, w16
                b4 = cp;
                E(0x54000000 | NE);
            } else
                store(0, D, (Addr){T2, 0});
            uint32_t eq = kso ? 0xD2F00000u : 0xD2F40000u; // cr0 = EQ (0xA000…0; SO=1: 0x8000…0)
            strw(ZR, ENV, OFF(reserve));
            E(eq | H_CR0);
            uint32_t *b3 = cp;
            E(0x14000000);
            fix(b1, cp);
            fix(b2, cp);
            if (b4)
                fix(b4, cp);
            strw(ZR, ENV, OFF(reserve));
            E(eq | H_CR0);
            E(0xB2400000 | H_CR0 << 5 | H_CR0); // cr0 = 0 (…01)
            b_at(b3, cp);
            return 0;
        }
        case 1014: { // dcbz: 32 zero bytes
            int e = ea_x(A, B);
            logi(ANDi, ANDw, T2, e, ~31u);
            int db = zbase ? MEM : sm_base(T2, 32, 1, 31); // one page: the four stores share the lookup
            for (int k = 0; k < 4; k++) {
                if (zbase)
                    E(0xF9000000 | (uint32_t)k << 10 | T2 << 5 | ZR); // str xzr, [x30, #8k]
                else {
                    E(0xF8204800 | T2 << 16 | (uint32_t)db << 5 | ZR);
                    if (k < 3)
                        E(0x11002000 | T2 << 5 | T2);
                } // str xzr, [x28, w30, uxtw]; +8
            }
            return 0;
        }
        case 19: { // mfcr: assemble the 8 fields
            uint32_t mask = ~0u, next = 0;
            int sh_out = 0;
            /* GCC's mfcr; rlwinm rD,rD,... reads only a few CR bits. Both
             * instructions are nonfaulting; fuse only an in-place overwrite. */
            if (cr_fuse && !check && gm && pc + 4 < pg_end && cur_n + 1 < maxblk) {
                next = be32(gm + pc + 4);
                if (next >> 26 == 21 && (int)(next >> 21 & 31) == D && (int)(next >> 16 & 31) == D) {
                    sh_out = next >> 11 & 31;
                    uint32_t m = ppc_mask(next >> 6 & 31, next >> 1 & 31);
                    mask = sh_out ? m >> sh_out | m << (32 - sh_out) : m;
                    skip_next = 1;
                }
            }
            if (skip_next)
                movw(T1, 0);
            for (int f = 0; f < 8; f++) {
                if (!(mask & (0xf0000000u >> (4 * f))))
                    continue;
                int h = crf(f), sh = 31 - 4 * f;
                if (mask & (1u << sh)) {
                    E(0xD37EFC00 | h << 5 | T2);
                    bfm(T1, T2, (32 - sh) & 31, 0);
                }
                if (mask & (1u << (sh - 1))) {
                    E(0xF100001F | h << 5);
                    cset(T2, GT);
                    bfm(T1, T2, (33 - sh) & 31, 0);
                }
                if (mask & (1u << (sh - 2))) {
                    E(0x7100001F | h << 5);
                    cset(T2, EQ);
                    bfm(T1, T2, (34 - sh) & 31, 0);
                }
                if (mask & (1u << (sh - 3))) {
                    E(0xCA000000 | h << 16 | 2u << 10 | h << 5 | T2);
                    E(0xD37FFC00 | T2 << 5 | T2);
                    bfm(T1, T2, (35 - sh) & 31, 0);
                }
            }
            if (skip_next) {
                rorw(T1, T1, 32 - sh_out);
                if (next & 1) {
                    sxtw(H_CR0, T1);
                    if (kso)
                        so_cr(H_CR0, T2);
                }
            }
            put(D, T1);
            return 0;
        }
        case 144: { // mtcrf: nibble table -> V
            int crm = in >> 12 & 0xff, s = src(D, T1);
            for (int f = 0; f < 8; f++)
                if (crm & (0x80 >> f)) {
                    ubfm(T2, s, 28 - 4 * f, 31 - 4 * f); // ubfx w30, ws, #(28-4f), #4
                    E(0x8B000000 | T2 << 16 | 3u << 10 | ENV << 5 | T2); // add x30, x27, x30, lsl #3
                    ldrx(f ? T0 : H_CR0, T2, OFF(crtab));
                    if (f)
                        strx(T0, ENV, OCR(f));
                }
            return 0;
        }
        case 86:
        case 54:
        case 278:
        case 246:
        case 598:
        case 854:
            if (jit_smp && (xo == 598 || xo == 854))
                E(xo == 598 ? 0xD5033BBF : 0xD5033ABF); // sync, eieio with another CPU running: dmb ish, dmb ishst
            return 0; // cache, barriers (icbi: case 982)
        case 566:
        case 470:
            return kpr ? -1 : 0; // tlbsync, dcbi: supervisor no-ops (user: program exception)
        case 306: { /* tlbie in the VM when no ARM table maps the page */
            if (kpr || !jit_pggen || !jit_mapped_off)
                return -1;
            /* XNU invalidates pages no table holds (88 000 tlbie exits in 5 s of Xbench Quartz): then the only
             * effects are the code generation of the page (jump cache) and the icbi shortcut. A page a table may map, or
             * a valid entry of the 7447A software TLB (tlbld/tlbli) in its set, leaves for the interpreter. */
            int e = src(B, T1);
            strw(e, ENV, OFF(jit_tmp));
            ubfm(T0, e, 12, 17);
            E(0x8B000000 | T0 << 16 | 5u << 10 | ENV << 5 | T0); // x16 = ENV + 32 * set
            ldrw(T1, T0, OFF(tlb) + 12);
            ldrw(T2, T0, OFF(tlb) + 28);
            op3(ORRw, T1, T1, T2);
            ldrw(T2, T0, OFF(tlb) + 2048 + 12);
            op3(ORRw, T1, T1, T2);
            ldrw(T2, T0, OFF(tlb) + 2048 + 28);
            op3(ORRw, T1, T1, T2);
            uint32_t *s1 = cp;
            E(0x35000000 | T1); // cbnz w17: software TLB
            ldrw(T1, ENV, OFF(jit_tmp));
            ubfm(T0, T1, 12, 27); // w16 = page within the segment
            if (jit_smp)
                E(0xD5033BBF); // dmb ish: the guest's store to its page table, then this look at the bitmap
            shared_table(T2, jit_mapped_off, jit_mapped_va);
            ubfm(T1, T0, 6, 15);
            E(0x8B000000 | T1 << 16 | 3u << 10 | T2 << 5 | T2);
            ldrx(T2, T2, 0);
            E(0x9AC02400 | T0 << 16 | T2 << 5 | T2); // x30 = word >> (page & 63)
            uint32_t *s2 = cp;
            E(0x37000000 | T2); // tbnz w30, #0: a table may map it
            shared_table(T2, jit_pggen_off, jit_pggen_va);
            E(0x8B000000 | T0 << 16 | 2u << 10 | T2 << 5 | T2);
            ldrw(T1, T2, 0);
            uint32_t *s3 = code_keep ? cp : NULL;
            if (s3)
                E(0x37F80000u | T1); // tbnz w17, #31: jump-cache cells may hold it (the host checks their code)
            E(0x11000400 | T1 << 5 | T1);
            strw(T1, T2, 0); // its code generation (jump cache)
            strw(ZR, ENV, OFF(icbi_lea));
            uint32_t *ok = cp;
            E(0);
            fix(s1, cp);
            fix(s2, cp);
            if (s3)
                fix(s3, cp);
            exit_why(pc, X_INTERP);
            b_at(ok, cp);
            return 0;
        }
        case 342:
        case 374:
        case 822:
        case 758:
            return jmsr & MSR_VEC ? 0 : -1; // dst/dstst/dss/dcba: hints (altivec.c), Xbench Stream
        }
        return -1;
    }
    }
    return -1;
}

static uint32_t body(uint32_t pc0) { // block body; returns the PC of the last instruction
    uint32_t pc = pc0;
    fvalid = fpro;
    fp_checked = fp_guarded = fp_xx = vmx_checked = 0;
    vflushed = 0;
    pend.on = 0;
    for (int n = 0;; n++, pc += 4) {
        if (n == maxblk || (n && !(pc & 0xfff)) || cp - blk_start > 49152) {
            exit_to(pc);
            return pc - 4;
        }
        // a block does not cross a PPC page; instruction offsets fit the uint16_t imap
        uint32_t in = be32(gm + pc);
        uint32_t *mark = cp;
        int saved = nstub, saved_side = nside, saved_cold = ncold, saved_op = ncoldop, saved_words = cold_words;
        cur_n = n;
        skip_next = 0;
        kill_cr0 = next_kills(pc, 0);
        if (!dry)
            imap[nim + n] = (uint16_t)(cp - blk_start);
        if (nhot && pc >= 0xFFF00000u && is_hot(pc)) {
            exit_why(pc, X_INTERP);
            return pc;
        } // a device access from firmware: interpreter (not marked in untr)
        int r;
        unsigned rv = in >> 21 & 31;
        if (dry && r_vmx(in)) { // pass 1: what the block's VR registers would hold
            unsigned f = in >> 26 == 4 ? r_fields(in) : 0;
            for (unsigned k = 0; k < 4; k++)
                if (!k || f >> (k - 1) & 1) {
                    unsigned g = in >> (21 - 5 * k) & 31;
                    rtouch |= 1u << g;
                    ruse[g]++;
                    unsigned x31 = in >> 26 == 31 ? in >> 1 & 0x3ff : 0; // lvebx lvehx lvewx keep the other bytes
                    if ((k || !r_writes(in) || x31 == 7 || x31 == 39 || x31 == 71) && !(rws >> g & 1))
                        rrf |= 1u << g; // read before any write
                }
            if (r_writes(in)) {
                rwr |= 1u << rv;
                if (!(rws >> rv & 1))
                    rfw[rv] = (uint8_t)(n < 255 ? n : 255);
                rws |= 1u << rv;
            }
            int e = r_emit(in, pc, 1);
            rops += (unsigned)e;
            rfb |= !e && in >> 26 == 4;
            rfbv += !e && in >> 26 == 4;
        } else if (dry) {
            unsigned xo = in >> 1 & 0x3ff;
            rfb |= in >> 26 >= 48 || in >> 26 == 4 ||
                   (in >> 26 == 31 && (xo == 210 || xo == 242 || xo == 535 || xo == 567 || xo == 599 || xo == 631 ||
                                       xo == 663 || xo == 695 || xo == 727 || xo == 759 || xo == 983));
        }
        if (rc_on && r_vmx(in)) {
            if (in >> 26 == 31 && rmap[rv] < 0)
                r = tr(in, pc); // a VR without a register: the old path, on CPU.vr
            else if (r_emit(in, pc, 1)) {
                r_emit(in, pc, 0);
                if (r_writes(in)) {
                    rsofar |= 1u << rv;
                    if (rmap[rv] >= 0)
                        rdirty |= 1u << rv;
                    else
                        r_store(rv, 0);
                }
                r = 0;
            } else {
                if (in >> 26 == 31 && rdirty >> rv & 1) { // lvebx..stvewx: the old path touches only their VR
                    r_store(rv, 0);
                    rdirty &= ~(1u << rv);
                } else if (in >> 26 != 31)
                    r_flush();
                r = tr(in, pc);
                if (r >= 0 && r_writes(in) && rmap[rv] >= 0) {
                    r_reload(rv);
                    rsofar |= 1u << rv;
                }
            }
        } else
            r = tr(in, pc);
        if (r >= 0)
            vr_wrote(in);
        if (skip_next && !dry)
            imap[nim + n + 1] = imap[nim + n];
        if (skip_next) {
            n++;
            pc += 4;
        }
        if (r < 0) {
            nside = saved_side;
            ncold = saved_cold;
            ncoldop = saved_op;
            cold_words = saved_words;
            uint32_t xo = in >> 1 & 0x3ff;
            if (in >> 26 == 31 && (xo == 339 || xo == 467))
                untr_spr[xo == 339][(in >> 16 & 31) | (in >> 6 & 0x3e0)] = 1;
            else
                untr[(in >> 26) << 10 | xo] = 1;
            cp = mark;
            nstub = saved;
            exit_why(pc, X_INTERP);
            return pc;
        }
        if (r)
            return pc;
    }
}
uint64_t jit_now(void);
static uint32_t *translate(CPU *c, uint32_t pc0, uint32_t ra0) { // ra0: physical address of pc0 (IR=1)
    if (bufend - cp < 65536 || nblk == MAXB || nim + 256 > NIM) {
        st_capacity_flush++;
        if (jit_stats_on) // PT_STATS: when, and which of the three limits (to set against a log of stalls)
            fprintf(stderr, "ptolemy: JIT capacity flush %llu at %.3f s: code %zu/%zu, blocks %d/%d, maps %u/%u\n",
                    (unsigned long long)st_capacity_flush, jit_now() / 1e9, (size_t)(cp - code0) * 4,
                    (size_t)(bufend - code0) * 4, nblk, MAXB, nim, NIM);
        flush_all();
    } // room for a whole block: up to 49152 words, then one instruction and the exit
    if (jit_smp) { /* before the code is read: another CPU's icbi of the page after this sees the mark, an icbi before
                    * it had its store before this reading (jit_smp, above) */
        cm[ra0 >> 12] = 1;
        __atomic_thread_fence(__ATOMIC_SEQ_CST);
    }
    blk_pc0 = pc0;
    blk_pg = ra0 >> 12 | kso << 31;
    if (kso)
        st_so++;
    blk_start = loop_start = cp;
    { /* the translator reads a copy of the rest of the page: the block's code_sum is of the bytes it was made from, even
       * if the guest (another CPU, a DMA) writes the page meanwhile */
        static uint8_t snap[0x1000];
        uint32_t off = pc0 & 0xFFFu;
        memcpy(snap + off, pmem(c, ra0 & ~0xfffu, 0x1000) + off, 0x1000 - off);
        gm = snap - (pc0 & ~0xfffu);
    }
    pg_end = (pc0 & ~0xfffu) + 0x1000;
    memset(cmap, -1, sizeof cmap);
    memset(cnt, 0, sizeof cnt);
    cwr = 0;
    fcache_active = 0;
    memset(fcnt, 0, sizeof fcnt);
    memset(fmap, -1, sizeof fmap);
    memset(vmap, -1, sizeof vmap);
    memset(vscore, 0, sizeof vscore);
    memset(nmap, -1, sizeof nmap);
    memset(nscore, 0, sizeof nscore);
    nwrote = 0;
    rc_on = 0;
    memset(rmap, -1, sizeof rmap);
    rtouch = rwr = rdirty = rops = 0;
    rlazy = rfbv = 0;
    rrf = rws = rload = rsofar = 0;
    memset(rfw, 255, sizeof rfw);
    memset(ruse, 0, sizeof ruse);
    rfb = 0;
    vme = vmk = -1;
    vfp_ops = self_loop = 0;
    vseen = vloadfirst = 0;
    fp_hoist = !check && fp_hoist_enabled;
    fp_lazy_active = !check && !fp_old && fp_lazy_enabled;
    fp_rn_any = !check && !fp_old && fp_directed_enabled && fma_fast && c->fpscr & 3;
    if (fp_rn_any) {
        fp_hoist = fp_lazy_active = 0;
        st_rn_blocks += !dry;
    }
    fpro = 0;
    fsf = fdbl = fwr = frbw = fsw = 0;
    if (!check) { // pass 1: count register uses
        dry = 1;
        nstub = 0;
        nside = 0;
        ncold = ncoldop = cold_words = 0;
        body(pc0);
        dry = 0;
        cp = blk_start;
        for (int k = 0; k < NPOOL; k++) { // the most used go into the cache
            int best = -1;
            for (int g = 0; g < 32; g++)
                if (cnt[g] && cmap[g] < 0 && (best < 0 || cnt[g] > cnt[best]))
                    best = g;
            if (best < 0)
                break;
            cmap[best] = POOL[k];
        }
        for (int g = 0; g < 32; g++)
            if (cmap[g] >= 0)
                ldrw(cmap[g], ENV, OGPR(g)); // prologue
        if (fcache_enabled) {
            for (int k = 0; k < 7; k++) {
                int best = -1;
                for (int g = 0; g < 32; g++)
                    if (fcnt[g] > 1 && fmap[g] < 0 && (best < 0 || fcnt[g] > fcnt[best]))
                        best = g;
                if (best < 0)
                    break;
                fmap[best] = (int8_t)(25 + k);
            }
            /* Loaded here, before loop_start, so a self-loop keeps them in registers: a loop-carried FPR
             * (Geekbench Dot Product's sum) does not go through a store and a reload per iteration. */
            uint32_t *bad[8];
            int nbad = 0;
            for (int g = 0; g < 32; g++)
                if (fmap[g] >= 0) {
                    uint32_t h = (uint32_t)fmap[g], at = OFF(fpr) / 8 + (uint32_t)g;
                    if (fsf_enabled && fp_lazy_active && !(fdbl >> g & 1) && fsw >> g & 1 &&
                        !fsf_off(pc0)) { // single format (fsf above)
                        fsf |= 1u << g;
                        E(0xFD400000 | at << 10 | ENV << 5);
                        E(0x1E624000 | h); // ldr d0; fcvt sH, d0
                        if (frbw >> g & 1) {
                            E(0x1E22C001 | h << 5);
                            E(0x1E602000 | 1u << 5);
                            bad[nbad++] = cp;
                            E(0x54000000 | NE);
                        } // exact?
                    } else
                        E(0xFD400000 | at << 10 | ENV << 5 | h);
                    fpro |= 1u << g;
                }
            if (fsf)
                st_fsf_blocks++;
            if (nbad) {
                uint32_t *ok = cp;
                E(0x14000000);
                for (int i = 0; i < nbad; i++)
                    fix(bad[i], cp);
                cwr = 0;
                exit_why(pc0, X_FSF);
                b_at(ok, cp);
            } // translated again without
            fcache_active = 1;
        }
        vr_plan();
        vr_prologue();
        r_plan();
        if (!rc_on)
            nr_plan();
        loop_start = cp;
        cwr = 0;
        if (jit_stats_on && st_watch_pc && pc0 == st_watch_pc) { // a pass of the block's body, a self-loop's too
            ldrx(T2, ENV, OFF(st_watch));
            E(0x91000400 | T2 << 5 | T2); // add x30, x30, #1
            strx(T2, ENV, OFF(st_watch));
        }
    }
    ldrw(T0, ENV, OFF(irq));
    uint32_t *irq_br = cp;
    E(0x35000000 | T0); // entry and backward branch: is an interrupt requested?
    nstub = 0;
    nside = 0;
    ncold = ncoldop = cold_words = 0;
    uint32_t pc = body(pc0);
    for (int i = 0; i < ncoldop; i++) {
        if (fp_owe_cold(coldop[i]) != coldop[i].ev) { // deterministic: the hot code after the operation assumed it
            fprintf(stderr, "ptolemy: JIT out-of-line FP state differs at %08x\n", coldop[i].pc);
            abort();
        }
        b_to(coldop[i].back);
    }
    for (int i = 0; i < ncold; i++) {
        fix(cold_nan[i].br, cp);
        nan_bits();
        b_to(cold_nan[i].back);
    }
    for (int i = 0; i < nside; i++) {
        fix(side[i].br, cp);
        if (side[i].mf >= 0)
            cr_cmp(side[i].mf, side[i].mf ? T2 : H_CR0, side[i].ma, side[i].mb, side[i].mimm, side[i].msign);
        rsofar = side[i].rw;
        exit_to(side[i].target); // cwr is every write of the block here: in a loop, earlier iterations also made the writes after this exit
    }
    for (int i = 0; i < nstub; i++) { // link stubs
        b_at(stub[i].site, cp);
        movw(T0, stub[i].target);
        strw(T0, ENV, OFF(pc));
        int32_t off = (int32_t)((stub[i].site - cp) * 4);
        E(0x10000000 | ((uint32_t)off & 3) << 29 | (((uint32_t)off >> 2) & 0x7ffff) << 5 | T1); // adr x17, site
        strx(T1, ENV, OFF(jit_link));
        movw(T1, X_LINK);
        strw(T1, ENV, OFF(jit_exit));
        b_to(exit_common); // stubs only within the page
    }
    fix(irq_br, cp);
    cwr = ~0u;
    rsofar = 0; // at the block's start (a loop's: rlazy is 0)
    exit_why(pc0, X_IRQ); // interrupt: block cache to ENV, exit at pc0
    uint32_t *dead = cp;
    cwr = 0;
    rwr = 0; // before the prologue the VR registers hold another block's values: nothing to store
    exit_why(pc0, X_LOOKUP); // exit before the prologue: the block's first instruction becomes a b here
    jit_flush(blk_start, cp);
    insert(pc0 | KF, blk_pg, blk_start);
    st_blocks++;
    int32_t d = dead_ix[hix(pc0 | KF, blk_pg) & 0xffff] -
                1; // the previous translation was dropped: old links to it come here
    if (d >= 0 && d < nblk && blk[d].isdead && blk[d].key == (pc0 | KF) && blk[d].ppg == blk_pg) {
        b_at(blk[d].code, blk_start);
        jit_flush(blk[d].code, blk[d].code + 1);
    }
    uint32_t q = ra0 >> 12;
    if (pp_gen[q] != gen) {
        pp_gen[q] = gen;
        pp_head[q] = -1;
    }
    blk[nblk].key = pc0 | KF;
    blk[nblk].dead = dead;
    blk[nblk].isdead = 0;
    code_vp[pc0 >> 12 & 0xffff] = 1;
    blk[nblk].ppg = blk_pg;
    blk[nblk].ppnext = pp_head[q];
    pp_head[q] = nblk;
    cm[q] = 1;
    blk[nblk].code = blk_start;
    blk[nblk].end = cp;
    blk[nblk].pc = pc0;
    blk[nblk].n = (pc - pc0) / 4 + 1;
    blk[nblk].sum = code_sum(gm + pc0, code_len(pc0, blk[nblk].n));
    blk[nblk].im = nim;
    memcpy(blk[nblk].cmap, cmap, 32);
    memcpy(blk[nblk].rmap, rmap, 32);
    blk[nblk].rload = rlazy ? rload : ~0u;
    memcpy(blk[nblk].rfw, rfw, 32);
    nim += blk[nblk++].n;
    fcache_active = fp_hoist = fp_lazy_active = fp_rn_any = 0;
    return blk_start;
}

/* An integer environment setting; d when it is not set. */
static int envi(const char *n, int d) {
    const char *v = getenv(n);
    return v ? atoi(v) : d;
}
/* The accepted fast paths (differential fixtures and application A/B behind each) are how the engine runs, with or
 * without a window. NAME=0 switches one off if a problem is traced to it; PT_CPU_FAST=0 all of them - the paths as
 * they were before, for A/B. The AltiVec ones are for the G4s (7400, 7455, 7447A) alone, by the CPU's PVR: the 750
 * has no AltiVec, the 970 is not accepted with them. A fixture starts from the same values (tests/jit-test.h). */
static void fast_paths(uint32_t pvr) {
    int fast = envi("PT_CPU_FAST", 1);
    int g4 = fast && (pvr >> 16 == 0x000c || pvr >> 16 == 0x8001 || pvr >> 16 == 0x8003);
    fp_moves_enabled = envi("PT_FP_MOVES", fast);
    /* on the slow path of the RN guard, no test of its own (the per-operation one cost up to 24%, t878) */
    fp_directed_enabled = envi("PT_FP_DIRECTED", fast);
    fcache_enabled = envi("PT_FPR_CACHE", fast);
    fp_hoist_enabled = envi("PT_FP_HOIST", fast);
    fp_lazy_enabled = envi("PT_FP_LAZY", fast);
    fp_round_fast = envi("PT_FP_ROUND_FAST", fast);
    fma_single_direct = envi("PT_FMA_DIRECT_S", fast);
    cr_fuse = envi("PT_CR_FUSE", fast);
    fp_more_enabled = envi("PT_FP_MORE", fast);
    fma_fast = envi("PT_FMA_FAST", fast);
    fp_mixed = envi("PT_FP_MIXED", fast); /* UT2004 left the JIT for fmuls with a double operand 12M times */
    vmx_int2_enabled = envi("PT_VMX_INT2", g4);
    vmx_mhadd_enabled = envi("PT_VMX_MHADD", g4);
    vmx_fp2_enabled = envi("PT_VMX_FP2", g4);
    const char *neon = getenv("PT_VMX_NEON");
    vmx_neon_enabled = neon ? !strcmp(neon, "1") : g4;
}
/* What each CPU has of its own: its jump cache (the VM's table, of its thread) and the tables in its CPU structure. */
static void init_cpu(CPU *c) {
    if (jit_vm_buf)
        jc = jit_vm_jc;
    for (uint32_t i = 0; i < 1u << jc_bits; i++)
        jc[i] = (JC){~0ull, 0, 0, 0, 0}; // an empty slot must not match PPC pc=0
    njc = 0;
    c->jit_jc = jit_vm_buf ? (void *)jit_vm_jc_va : (void *)jc;
    c->jit_codemap = jit_vm_buf ? (void *)jit_vm_cm_va : (void *)cm;
    if (!c->vbase)
        c->vbase = c->mem;
    for (int n = 0; n < 16; n++)
        c->crtab[n] = cr_make(n >> 3 & 1, n >> 2 & 1, n >> 1 & 1, n & 1);
}
/* First JIT start: reads the feature flags, takes the code buffer (the HVF engine region, or an mmap without HVF)
 * and emits the shared routines (trampoline, exits). */
static void init(CPU *c) {
    jmsr = ppc_msr_mask(c);
    fast_paths(c->spr[287]);
    vmx_mem_enabled = envi("PT_VMX_MEM", 1);
    vmx_lvx_q = envi("PT_VMX_LVX_Q", 1);
    vrc_enabled = envi("PT_VMX_VR_CACHE", 1);
    vmx_vscr_enabled = envi("PT_VMX_VSCR", 1);
    vmx_fp_enabled = envi("PT_VMX_FP", 1);
    fsf_enabled = envi("PT_FP_SGL", 1);
    jc_bits = jit_vm_buf ? jit_vm_jc_bits : (unsigned)envi("PT_JC_BITS", 19); // before any lookup is emitted
    if (jc_bits < 16 || jc_bits > JC_MAX)
        jc_bits = 19;
    if (jit_vm_buf) { // VM: no host stack; the exit is brk #0
        buf = jit_vm_buf;
        bufend = buf + jit_vm_size / 4;
        cm = jit_vm_cm;
        cp = buf;
        /* the fault-resume stub: the queued invalidations, then back to the access (ELR_EL1/SPSR_EL1 hold it) */
        jit_tlbi_eret = cp;
        strx(T0, ENV, OFF(tlbi_save));
        strx(T2, ENV, OFF(tlbi_save) + 8);
        tlbi_run();
        ldrx(T0, ENV, OFF(tlbi_save));
        ldrx(T2, ENV, OFF(tlbi_save) + 8);
        E(0xD69F03E0); // eret
        jit_tramp = cp;
        // Not hvc: on macOS 27.0.1 (M4), for some x0 (e.g. 0xc1a86500) HVF handled hvc itself and returned
        // x0 = 0xffffffff to the guest without exiting to the host; 0x80000000 and 0xffffffff gave a normal HVC exit.
        // The mechanism is unknown (input matrix: tests/epicycle/hvc_matrix.c). brk with trapped debug exceptions is documented.
        E(0xAA0003E0 | 0u << 16 | ENV);
        E(0xAA0003E0 | 1u << 16 | T1);
        tlbi_run();
        load_guest();
        E(0xD61F0000 | T1 << 5);
        exit_common = cp;
        store_guest();
        E(0xD4200000);
        b_to(exit_common);
        enter = jit_vm_enter;
    } else {
        /* PT_JIT_CODE_MB (16..128, default 64; 128 with PT_SOFTMMU, whose blocks are larger - the VM's default): a
         * direct b reaches +-128 MiB. */
        int mb = getenv("PT_JIT_CODE_MB") ? atoi(getenv("PT_JIT_CODE_MB")) : jit_softmmu ? 128 : 64;
        if (mb < 16 || mb > 128)
            mb = 64;
        jit_mirror = envi("PT_JIT_MIRROR", PT_JIT_MIRROR_DEFAULT);
        buf = jit_mirror ? mirror_alloc((size_t)mb << 20)
                         : mmap(0, (size_t)mb << 20, PROT_READ | PROT_WRITE | PROT_EXEC,
                                MAP_PRIVATE | MAP_ANONYMOUS | PT_MAP_JIT, -1, 0);
        jit_write(1);
        if (buf == MAP_FAILED) {
            perror("jit mmap");
            exit(1);
        }
        bufend = buf + ((size_t)mb << 20) / 4;
        cp = jit_tramp = jit_tramp_w = buf;
        E(0xA9800000 | (uint32_t)(-20 & 0x7f) << 15 | 30u << 10 | 31u << 5 | 29); // stp x29,x30,[sp,#-160]!
        for (int i = 0; i < 5; i++)
            E(0xA9000000 | (uint32_t)(2 + 2 * i) << 15 | (uint32_t)(20 + 2 * i) << 10 | 31u << 5 |
              (uint32_t)(19 + 2 * i));
        for (uint32_t i = 0; i < 4; i++) // stp d8,d9,[sp,#96] ... d14,d15,[sp,#144]: fp_owe's save registers, the VR cache's
            E(0x6D000000 | (12 + 2 * i) << 15 | (9 + 2 * i) << 10 | 31u << 5 | (8 + 2 * i));
        E(0xAA0003E0 | 0u << 16 | ENV);
        E(0xAA0003E0 | 1u << 16 | T1); // mov x27,x0; mov x17,x1
        ldrx(MEM, ENV, OFF(vbase));
        load_guest();
        E(0xD61F0000 | T1 << 5); // br x17
        exit_common = cp;
        jit_fault_exit = (char *)cp + (jit_mirror ? jit_delta : 0); // where a fault handler resumes: run address
        store_guest();
        ldrw(0, ENV, OFF(jit_exit));
        for (int i = 0; i < 5; i++)
            E(0xA9400000 | (uint32_t)(2 + 2 * i) << 15 | (uint32_t)(20 + 2 * i) << 10 | 31u << 5 |
              (uint32_t)(19 + 2 * i));
        for (uint32_t i = 0; i < 4; i++) // ldp d8,d9,[sp,#96] ... d14,d15
            E(0x6D400000 | (12 + 2 * i) << 15 | (9 + 2 * i) << 10 | 31u << 5 | (8 + 2 * i));
        E(0xA8C00000 | 20u << 15 | 30u << 10 | 31u << 5 | 29);
        E(0xD65F03C0); // ldp x29,x30,[sp],#160; ret
        enter = jit_mirror ? mirror_enter : (int (*)(CPU *, void *))(void *)jit_tramp;
    }
    init_cpu(c);
    zbase = jit_softmmu ? 0 : jit_zbase >= 0 ? jit_zbase : (!c->mem && !env_on("PT_NOZB"));
    if (zbase)
        POOL[NPOOL++] = MEM;
    if (jit_softmmu || PT_DARWIN_USER) { // x24/x25: the TLB lookup's; x18: Darwin's platform register
        int n = 0;
        for (int i = 0; i < NPOOL; i++)
            if (!(jit_softmmu && (POOL[i] == SMB || POOL[i] == SMT)) && !(PT_DARWIN_USER && POOL[i] == 18))
                POOL[n++] = POOL[i];
        NPOOL = n;
    }
    flush_all();
    maxblk = envi("PT_MAXBLK", maxblk);
    if (maxblk < 1)
        maxblk = 1;
    if (maxblk > 256)
        maxblk = 256; /* imap reservation and cold-link capacity */
    if (env_on("PT_CHECK")) {
        if (sscanf(getenv("PT_CHECK"), "%x-%x", &chk_lo, &chk_hi) == 2)
            chk_arm = 1;
        else {
            check = 1;
            maxblk = 1;
        }
    }
    /* Explicit zero must disable a switch; A/B settings use the same numeric convention as the other FP flags. */
    nolink = envi("PT_NOLINK", 0);
    nojc = envi("PT_NOJC", 0);
    code_keep = envi("PT_CODE_KEEP", 1);
    icbi_keep = envi("PT_ICBI_KEEP", 1);
    so_jc = envi("PT_SO_JC", 1);
    l1_on = envi("PT_JC_L1", 1);
    if (envi("PT_JC_WAYS", 0) == 1)
        jc_ways = 1;
    fp_old = envi("PT_FP_OLD", 0);
    fp_fr_on = envi("PT_FP_FR", 1); /* =0 only to measure FR's cost */
    /* The values themselves, not a 0/1 flag: =2 (rfi/sc/mtmsr in the VM also on the bare-metal stand, -s) and =3/4
     * (see vm_* above) need them. */
    vm_rfi = envi("PT_VMRFI", 1);
    vm_sc = envi("PT_VMSC", 1);
    vm_msr = envi("PT_VMMSR", 1);
    vm_vec =
            envi("PT_VMVEC", 1) ? jmsr & MSR_VEC : 0; // G4: the kernel changes VEC on every return to an AltiVec thread
    jsys = c->sys;
    bat_xbl = ppc_7447a(c);
    interp_batch =
            c->sys == 2
                    ? 256
                    : 1; // machine: interpreter batches of up to 256 while the next instructions are untranslatable too
    const char *batch = getenv("PT_INTERP_BATCH");
    if (batch) {
        char *end;
        long n = strtol(batch, &end, 10);
        if (!*batch || *end || n < 1 || n > 4096) {
            fprintf(stderr, "PT_INTERP_BATCH: requires an integer 1..4096\n");
            exit(2);
        }
        interp_batch = (int)n;
    }
    if (check || chk_arm || maxblk == 1)
        interp_batch = 1; // diagnostics must not skip instruction boundaries
    cp = exit_common + 64; // the lvsl table, the settle and SR-switch routines, then blocks
    while ((uintptr_t)cp & 15)
        E(0xD503201Fu); // nop
    lvsl_tab = cp;
    for (uint32_t k = 0; k < 8; k++)
        E(k < 4 ? 0x03020100u + 0x04040404u * k : 0x0c0d0e0fu - 0x04040404u * (k - 4));
    if (jit_softmmu && jit_sm_miss && !jit_vm_buf)
        sm_stub_emit(); // before the first block: sm_base branches to it
    jit_flush(buf, cp); // the trampoline, the exits and the stub
    code0 = cp;
    if (!check && ((fp_lazy_enabled && !fp_old) || (jit_vm_buf && jsys))) {
        if (fp_lazy_enabled && !fp_old)
            settle_gen();
        if (jit_vm_buf && jsys && envi("PT_VM_SRSW", 1))
            srsw_gen(); /* =0: off, for A/B measurements */
        flush_all();
    }
}

uint64_t jit_tm
        [8]; // PT_STATS: time (ns): 0 VM, 1 translation, 2 interpreter, 3 tlbie, 4 SR switch; 5, 6 (hvf.c): DR=1 fill, devices
/* Monotonic nanoseconds: the clock of the statistics and the benches. */
uint64_t jit_now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (uint64_t)t.tv_sec * 1000000000u + (uint64_t)t.tv_nsec;
}
static uint64_t st_fp_fpscr[256]; // PT_STATS: FPSCR & 0xff (RN, NI, enables) at FP exits to the interpreter
static struct {
    uint32_t pc, op, control;
    uint64_t count;
} st_fp_site[128];
static uint64_t st_fp_site_dropped;
/* PT_STATS: one FP exit to the interpreter, counted by pc, opcode and FPSCR control bits (a small table; overflow
 * counted). */
static void fp_site(uint32_t pc, uint32_t op, uint32_t control) {
    unsigned at = (pc >> 2 ^ op ^ control * 31) & 127;
    for (unsigned k = 0; k < 8; k++, at = (at + 1) & 127) {
        if (!st_fp_site[at].count ||
            (st_fp_site[at].pc == pc && st_fp_site[at].op == op && st_fp_site[at].control == control)) {
            st_fp_site[at].pc = pc;
            st_fp_site[at].op = op;
            st_fp_site[at].control = control;
            st_fp_site[at].count++;
            return;
        }
    }
    st_fp_site_dropped++;
}

static uint64_t st_rfi[5]; // PT_STATS: rfi exits by reason
/* PT_STATS: why the instruction that opened an interpreter session was not run by the JIT, as far as the host can
 * tell: from the state before the instruction (its operands, FPSCR, MSR) and from the FPSCR after the interpreter ran
 * it. Counted by root (root_key) and the set of signs; printed at exit under the roots. A sign is a fact about the
 * case, not the JIT's own test: "the divisor is zero, ZX raised" for an fdivs that the JIT's status check refused. */
enum {
    WHY_NOJIT = 1 << 0, // the JIT has no form of the instruction (untr)
    WHY_OFF = 1 << 1, // MSR.FP (or VEC for op 4) is off: an "unavailable" exception
    WHY_ENABLE = 1 << 2, // an FPSCR exception enable is set
    WHY_RN = 1 << 3, // FPSCR.RN is not round-to-nearest
    WHY_NAN = 1 << 4, // an operand is a NaN
    WHY_INF = 1 << 5, // an operand is an infinity
    WHY_DENORMAL = 1 << 6, // an operand is a denormal
    WHY_ZERO = 1 << 7, // the divisor (or the operand of fres, frsqrte) is zero
    WHY_NOT_SINGLE = 1 << 8, // an operand of a single-precision operation is not a single
    WHY_RANGE = 1 << 9, // fctiw(z): outside the 32-bit range
    WHY_XX = 1 << 10, // raised by the instruction: inexact
    WHY_OX = 1 << 11, // overflow
    WHY_UX = 1 << 12, // underflow
    WHY_ZX = 1 << 13, // zero divide
    WHY_VX = 1 << 14, // invalid operation (any VX*)
    WHY_TAKEN = 1 << 15, // an interrupt or exception was delivered instead
    WHY_LE = 1 << 16, // MSR.LE: little-endian mode
    WHY_SIGNS = 17
};
static const char *const why_name[WHY_SIGNS] = {
        "no JIT form",          "FP/VEC off",         "FPSCR enable",     "RN not nearest", "NaN operand",
        "infinite operand",     "denormal operand",   "zero divisor",     "operand not a single",
        "out of int32 range",   "XX raised",          "OX raised",        "UX raised",      "ZX raised",
        "VX raised",            "interrupt or exception taken",           "little-endian mode"};
static struct {
    uint32_t key, why;
    uint64_t n;
} st_why[1024];
/* PT_STATS: one interpreter entry, counted by key and by the signs seen before it (why). */
static void why_count(unsigned key, uint32_t why) {
    for (uint32_t h = (key * 0x9E3779B1u ^ why * 0x85EBCA6Bu) >> 22, j = 0; j < 64; j++, h = (h + 1) & 1023)
        if (!st_why[h].n || (st_why[h].key == key && st_why[h].why == why)) {
            st_why[h].key = key;
            st_why[h].why = why;
            st_why[h].n++;
            return;
        }
}
/* The signs seen before the instruction w runs: its FP operands (by form), the FPSCR's control bits, the MSR. */
static uint32_t why_before(const CPU *c, uint32_t w, int untranslated) {
    uint32_t op = w >> 26, xo = w >> 1 & 0x3ff, why = untranslated ? WHY_NOJIT : 0, use = 0; // use: 1 A, 2 B, 4 C
    if (c->msr & MSR_LE)
        why |= WHY_LE;
    if (op == 4 && !(c->msr & MSR_VEC))
        why |= WHY_OFF;
    if (op != 59 && op != 63)
        return why;
    if (!(c->msr & MSR_FP))
        return why | WHY_OFF;
    if (c->fpscr & 0xf8)
        why |= WHY_ENABLE;
    if (c->fpscr & 3)
        why |= WHY_RN;
    switch (xo & 31) { // A forms
    case 18:
    case 20:
    case 21:
        use = 3;
        break;
    case 22:
    case 24:
    case 26:
        use = 2;
        break;
    case 25:
        use = 5;
        break;
    case 23:
    case 28:
    case 29:
    case 30:
    case 31:
        use = 7;
        break;
    default:
        if (op == 63)
            use = xo == 0 || xo == 32 ? 3 : xo == 12 || xo == 14 || xo == 15 ? 2 : 0;
    }
    for (int k = 0; k < 3; k++) {
        if (!(use >> k & 1))
            continue;
        double x = c->fpr[w >> (16 - 5 * k) & 31];
        uint64_t b;
        memcpy(&b, &x, 8);
        uint64_t e = b >> 52 & 0x7ff, m = b & 0xFFFFFFFFFFFFFull;
        if (e == 0x7ff)
            why |= m ? WHY_NAN : WHY_INF;
        else if (!e && m)
            why |= WHY_DENORMAL;
        else if (op == 59 && (xo & 31) != 23 && (double)(float)x != x)
            why |= WHY_NOT_SINGLE;
        if (k == 1 && !e && !m && ((xo & 31) == 18 || (xo & 31) == 24 || (xo & 31) == 26))
            why |= WHY_ZERO;
        if (k == 1 && op == 63 && (xo == 14 || xo == 15) && e != 0x7ff && (x >= 0x1p31 || x <= -0x1p31 - 1))
            why |= WHY_RANGE;
    }
    return why;
}
static uint64_t st_interp_op[64 * 1024],
        st_exit_op[64 * 1024 +
                   2048]; // PT_STATS: instructions in interpreter batches; exit reasons (+ the SPR for mfspr/mtspr)
static uint64_t
        st_root[(64 << 11) +
                2048]; // always: interpreter entries by the instruction that opened them (root_key), printed at exit
/* Always: the places of those entries (root key, pc, instruction word, MSR DR | IR << 1 | PR << 2), the top ones of each
 * top root printed at exit: which code (firmware, kernel, an application, mode) a root comes from. */
static struct {
    uint32_t key, pc, word, mode;
    uint64_t n;
} st_rpc[4096];
/* PT_STATS: counts the guest pcs that opened interpreter sessions, by instruction and MSR mode. */
static void root_pc(unsigned key, uint32_t pc, uint32_t w, uint32_t msr) {
    uint32_t mode = (msr >> 4 & 3) | (msr >> 14 & 1) << 2;
    for (uint32_t h = (pc * 0x9E3779B1u ^ key * 0x85EBCA6Bu) >> 20, j = 0; j < 64; j++, h = (h + 1) & 4095) {
        if (!st_rpc[h].n) {
            st_rpc[h].key = key;
            st_rpc[h].pc = pc;
            st_rpc[h].word = w;
            st_rpc[h].mode = mode;
            st_rpc[h].n = 1;
            return;
        }
        if (st_rpc[h].key == key && st_rpc[h].pc == pc) {
            st_rpc[h].n++;
            return;
        }
    }
}
static unsigned
root_key(uint32_t w) { // op << 11 | extended opcode (VMX: VA's 6 bits or 11; FP A-forms: 5); mfspr/mtspr by SPR
    unsigned op = w >> 26, x = w >> 1 & 1023;
    if (op == 31 && (x == 339 || x == 467))
        return 64u << 11 | (x == 467) << 10 | (w >> 16 & 31) | (w >> 6 & 0x3e0);
    if (op == 4)
        x = (w & 63) >= 32 && (w & 63) < 48 ? w & 63 : w & 2047;
    else if (op == 59 || (op == 63 && x & 16))
        x &= 31;
    else if (op != 19 && op != 31 && op != 63)
        x = 0;
    return op << 11 | x;
}
static uint32_t st_jcm[1 << JC_MAX];
static uint64_t st_jck[1 << JC_MAX][3]; /* PT_STATS: misses per set; the last wanted, evicted and kept keys */
static uint64_t st_jc
        [4]; /* PT_STATS: lookup exits by the target's jump-cache cell: empty, another target, stale page generation, current (left for another reason) */
static uint8_t *chk_ptr(CPU *c, uint32_t ea, uint32_t n, int acc,
                        uint32_t mmu) { // host address for the comparison; NULL: not available
    uint32_t ra = ea;
    int wr;
    if (c->msr & mmu && ((ea & 0xfff) + n > 0x1000 || pt_xlate(c, ea, acc, !!(c->msr & MSR_PR), &ra, &wr)))
        return NULL;
    return pmem(c, ra, n);
}
/* The snapshots already exist. Never re-read a guest address to diagnose a mismatch. */
static int diff_store(uint32_t pc, uint32_t in, uint32_t ea, int size,
                      const uint8_t *before, const uint8_t *jit, const uint8_t *ref) {
    for (int i = 0; i < size; i++)
        if (jit[i] != ref[i]) {
            fprintf(stderr, "MEMORY MISMATCH @%08x insn %08x: first byte @%08x before %02x jit %02x interp %02x\n",
                    pc, in, ea + (uint32_t)i, before[i], jit[i], ref[i]);
            return 1;
        }
    return 0;
}

static int diff(CPU *j, CPU *r, uint32_t in, uint32_t pc) { // 1 = mismatch
    int bad = j->pc != r->pc || j->msr != r->msr || j->lr != r->lr || j->ctr != r->ctr ||
              memcmp(j->gpr, r->gpr, sizeof j->gpr) || xer_get(j) != xer_get(r) || j->fpscr != r->fpscr ||
              memcmp(j->fpr, r->fpr, sizeof j->fpr) || j->vscr != r->vscr || memcmp(j->vr, r->vr, sizeof j->vr) ||
              j->reserve != r->reserve || (j->reserve && j->reserve_addr != r->reserve_addr);
    for (int f = 0; f < 8; f++)
        bad |= cr_field(j, f) != cr_field(r, f);
    if (!bad)
        return 0;
    fprintf(stderr, "MISMATCH @%08x insn %08x (op %u/%u)\n", pc, in, in >> 26, in >> 1 & 0x3ff);
    for (int g = 0; g < 32; g++)
        if (j->gpr[g] != r->gpr[g])
            fprintf(stderr, "  r%d jit %08x interp %08x\n", g, j->gpr[g], r->gpr[g]);
    for (int f = 0; f < 8; f++)
        if (cr_field(j, f) != cr_field(r, f))
            fprintf(stderr, "  cr%d jit %x interp %x\n", f, cr_field(j, f), cr_field(r, f));
    if (j->pc != r->pc)
        fprintf(stderr, "  pc jit %08x interp %08x\n", j->pc, r->pc);
    if (j->msr != r->msr)
        fprintf(stderr, "  msr jit %08x interp %08x\n", j->msr, r->msr);
    if (j->vscr != r->vscr)
        fprintf(stderr, "  vscr jit %08x interp %08x\n", j->vscr, r->vscr);
    for (int v = 0; v < 32; v++)
        if (memcmp(j->vr[v], r->vr[v], sizeof j->vr[v]))
            for (int lane = 0; lane < 4; lane++) {
                uint32_t left = be32(j->vr[v] + 4 * lane), right = be32(r->vr[v] + 4 * lane);
                if (left != right)
                    fprintf(stderr, "  v%d.word%d jit %08x interp %08x\n", v, lane, left, right);
            }
    if (j->lr != r->lr || j->ctr != r->ctr || xer_get(j) != xer_get(r))
        fprintf(stderr, "  lr %08x/%08x ctr %08x/%08x xer %08x/%08x\n", j->lr, r->lr, j->ctr, r->ctr, xer_get(j),
                xer_get(r));
    if (j->fpscr != r->fpscr)
        fprintf(stderr, "  fpscr jit %08x interp %08x\n", j->fpscr, r->fpscr);
    for (int f = 0; f < 32; f++)
        if (memcmp(&j->fpr[f], &r->fpr[f], 8)) {
            unsigned long long left, right;
            memcpy(&left, &j->fpr[f], 8); /* Preserve NaN payloads and the sign of zero. */
            memcpy(&right, &r->fpr[f], 8);
            fprintf(stderr, "  f%d jit %016llx interp %016llx\n", f, left, right);
        }
    if (j->reserve != r->reserve)
        fprintf(stderr, "  reservation jit %u interp %u\n", j->reserve, r->reserve);
    if (j->reserve && r->reserve && j->reserve_addr != r->reserve_addr)
        fprintf(stderr, "  reservation address jit %08x interp %08x\n", j->reserve_addr, r->reserve_addr);
    return 1;
}

static void kill_block(
        int32_t i) { // a stale translation: its entry becomes an exit, and it leaves the block table and the jump cache
    if (blk[i].isdead)
        return;
    blk[i].isdead = 1;
    dead_ix[hix(blk[i].key, blk[i].ppg) & 0xffff] = i + 1;
    b_at(blk[i].code, blk[i].dead);
    jit_flush(blk[i].code, blk[i].code + 1); // jump-cache cells and links
    for (uint32_t h = hix(blk[i].key, blk[i].ppg); ht[h].epoch == gen;
         h = (h + 1) & (HT - 1)) // to it now reach the "dead" exit
        if (ht[h].code == blk[i].code) {
            ht[h].pc = ht[h].pg = ~0u;
            break;
        }
    st_pkill++;
}
/* A hot firmware instruction run by the interpreter (is_hot): where its access goes. D- and X-form loads and stores
 * only; a window of 4096 mostly in RAM makes it mixed (is_hot no longer holds) and the blocks that stop before it go. */
static void hot_sample(CPU *c, uint32_t pc, uint32_t in) {
    unsigned op = in >> 26, xo = in >> 1 & 0x3ff;
    uint32_t ea = (in >> 16 & 31) ? c->gpr[in >> 16 & 31] : 0;
    if (op >= 32 && op <= 45)
        ea += (uint32_t)(int16_t)in;
    else if (op == 31 && (xo == 23 || xo == 87 || xo == 151 || xo == 215 || xo == 279 || xo == 343 || xo == 407 ||
                          xo == 534 || xo == 662 || xo == 790 || xo == 918))
        ea += c->gpr[in >> 11 & 31];
    else
        return;
    for (uint32_t h = pc >> 2 & 1023, k = 0; k < 8; k++, h = (h + 1) & 1023) {
        if (hot[h].pc1 != pc + 1) {
            if (!hot[h].pc1)
                return;
            continue;
        }
        if (hot[h].mixed)
            return;
        if (chk_ptr(c, ea, 1, 0, MSR_DR))
            hot[h].ram++;
        else
            hot[h].dev++;
        if (hot[h].ram + hot[h].dev < 4096)
            return;
        if (hot[h].ram > hot[h].dev) {
            hot[h].mixed = 1;
            hot[h].n = 0; // device accesses from JIT code count again
            for (int m = 0; m < nblk; m++)
                if (!blk[m].isdead && blk[m].pc <= pc && pc <= blk[m].pc + 4 * blk[m].n)
                    kill_block(m);
        }
        hot[h].ram = hot[h].dev = 0; // the next window
        return;
    }
}
static void kill_phys(CPU *c, uint32_t q) { // icbi: the code on physical page q changed
    cm[q] = 0;
    if (pp_gen[q] != gen)
        return;
    const uint8_t *m = icbi_keep ? pmem(c, q << 12, 0x1000) : NULL;
    int32_t keep = -1;
    for (int32_t i = pp_head[q], next; i >= 0; i = next) {
        next = blk[i].ppnext;
        if (blk[i].isdead)
            continue;
        if (m && code_sum(m + (blk[i].pc & 0xFFFu), code_len(blk[i].pc, blk[i].n)) == blk[i].sum) {
            blk[i].ppnext = keep;
            keep = i;
            st_pkept++;
        } else
            kill_block(i);
    }
    pp_head[q] = keep;
    if (keep >= 0)
        cm[q] = 1;
}
/* A block's prologue found a value it keeps in single format not exactly single (X_FSF, nothing executed). The
 * first three times at a pc the caller runs one interpreter step (a loop's first entry with a stale double, Geekbench
 * Dot Product); the fourth drops its blocks, translated again without the single-format cache (Lua's blocks that only
 * stored doubles failed at every entry). Returns 1 when dropped. */
int jit_fsf_fail(CPU *c) {
    uint32_t n = 4;
    st_fsf_fails++;
    /* MSR.FP = 0: the FPR file holds another thread's values until the kernel's FP-unavailable handler restores this
     * thread's (lazy FP switch); the interpreter step takes that exception. Not the block's fault: no count. A hot
     * loop lost the cache after four context switches (Geekbench Dot Product's loop: 2.5 ns per element, not 1.8). */
    if (c->sys && !(c->msr & MSR_FP)) {
        st_fsf_fpoff++;
        return 0;
    }
    for (uint32_t i = c->pc >> 2 & 1023, k = 0; k < 16; k++, i = (i + 1) & 1023)
        if (!nofsf[i] || nofsf[i] == c->pc + 1) {
            nofsf[i] = c->pc + 1;
            n = ++nofsf_n[i];
            break;
        }
    if (n < 4)
        return 0;
    for (int i = 0; i < nblk; i++)
        if (blk[i].pc == c->pc && !blk[i].isdead)
            kill_block(i);
    return 1;
}
static uint32_t *
block(CPU *c) { // the block for c->pc; NULL: not translatable, the interpreter ran one step (and delivered any ISI)
    uint32_t ra = c->pc;
    int wr;
    /* little-endian mode (Virtual PC), its munged accesses: the interpreter. ponytail: slow; munge in JIT code if used */
    if (c->msr & MSR_LE || (kir && pt_xlate(c, c->pc, 2, !!(c->msr & MSR_PR), &ra, &wr))) {
        interp_step(c);
        return NULL;
    }
    blk_ra = ra;
    uint32_t *code = lookup(c->pc | KF, ra >> 12 | kso << 31);
    if (code)
        return code;
    if (!pmem(c, ra & ~0xfffu, 0x1000)) {
        interp_step(c);
        return NULL;
    }
    if (!jit_stats_on)
        return translate(c, c->pc, ra);
    uint64_t t0 = jit_now();
    uint32_t *r = translate(c, c->pc, ra);
    jit_tm[1] += jit_now() - t0;
    return r;
}
uint32_t jit_mem_ea(uint32_t in, const uint64_t *x, int *n, int *st) { // in: a guest ldr/str of JIT code
    *n = 1 << (in >> 30);
    *st = !(in >> 22 & 1);
    uint32_t base =
            (uint32_t)x[in >> 5 & 31] - (zbase ? 0 : (uint32_t)x[MEM]); // without zbase the host address is x28 + EA
    if ((in & 0x3FA07C00) == 0x08A07C00) { // cas [xN] (stwcx. with jit_smp): a store
        *st = 1;
        return base;
    }
    if (in & 0x01000000)
        return base + ((in >> 10 & 0xFFFu) << (in >> 30)); // [xN, #imm]
    if (in & 0x00200000)
        return base + (uint32_t)x[in >> 16 & 31]; // [xN, wM, uxtw] (EA = wM for x28 without zbase)
    return base + (uint32_t)((int32_t)(in << 11) >> 23); // ldur/stur [xN, #simm9]
}
static void prof_snap(void);
void jit_snap(void) { // PT_STATS: JIT-code exits and frequent interpreter instructions since the last snapshot
    static uint64_t e0[X_MTDEC + 1], s0, t0, f0, k0, x0;
    if (code0 && cp && bufend)
        fprintf(stderr,
                "  JIT occupancy (including retired blocks): code %zu/%zu bytes, blocks %d/%d, instruction maps %u/%u; capacity flushes total %llu\n",
                (size_t)(cp - code0) * 4, (size_t)(bufend - code0) * 4, nblk, MAXB, nim, NIM,
                (unsigned long long)st_capacity_flush);
    fprintf(stderr,
            "  SR switches %llu, tlbie %llu (page generations moved %llu, of them %llu on page numbers with translated "
            "code), kept for unchanged code %llu, code flushes %llu (including IBAT/SDR1/machine %llu), invalidated blocks %llu (kept unchanged %llu), BAT changes without a flush %llu (cells aged %llu)\n",
            (unsigned long long)(st_srsw - s0), (unsigned long long)(st_tlbie - t0), (unsigned long long)st_tlbie_gen,
            (unsigned long long)st_tlbie_code, (unsigned long long)st_tlbie_kept, (unsigned long long)(st_cflush - f0),
            (unsigned long long)(st_xflush - x0), (unsigned long long)(st_pkill - k0), (unsigned long long)st_pkept, (unsigned long long)st_bat_kept,
            (unsigned long long)st_bat_aged);
    st_tlbie_gen = st_tlbie_code = st_tlbie_kept = st_bat_kept = st_bat_aged = st_pkept = 0;
    s0 = st_srsw;
    t0 = st_tlbie;
    f0 = st_cflush;
    k0 = st_pkill;
    x0 = st_xflush;
    fprintf(stderr,
            "  time, ms: HVF %llu (DR=1 fill %llu, devices %llu), translation %llu, interpreter %llu, tlbie %llu, SR switch %llu\n",
            (unsigned long long)(jit_tm[0] / 1000000), (unsigned long long)(jit_tm[5] / 1000000),
            (unsigned long long)(jit_tm[6] / 1000000), (unsigned long long)(jit_tm[1] / 1000000),
            (unsigned long long)(jit_tm[2] / 1000000), (unsigned long long)(jit_tm[3] / 1000000),
            (unsigned long long)(jit_tm[4] / 1000000));
    memset(jit_tm, 0, sizeof jit_tm);
    fprintf(stderr, "  exits: link %llu lookup %llu sc %llu interp %llu dsi %llu irq %llu; to interpreter (op/xo×n):",
            (unsigned long long)(st_exit[1] - e0[1]), (unsigned long long)(st_exit[2] - e0[2]),
            (unsigned long long)(st_exit[3] - e0[3]), (unsigned long long)(st_exit[4] - e0[4]),
            (unsigned long long)(st_exit[5] - e0[5]), (unsigned long long)(st_exit[6] - e0[6]));
    fprintf(stderr, "  exits mtmsr/mtsr %llu, timer writes %llu", (unsigned long long)(st_exit[X_MODE] - e0[X_MODE]),
            (unsigned long long)(st_exit[X_MTDEC] - e0[X_MTDEC]));
    fprintf(stderr, " [lookups: jump-cache cell empty %llu, other target %llu, stale %llu, current %llu]",
            (unsigned long long)st_jc[0], (unsigned long long)st_jc[1], (unsigned long long)st_jc[2],
            (unsigned long long)st_jc[3]);
    memset(st_jc, 0, sizeof st_jc);
    if (st_cpu) { // what never leaves the VM: each is a hash, two or three dependent loads and an indirect branch
        uint64_t *n = st_cpu->st_ind;
        fprintf(stderr, " [inline lookups run by JIT code: far direct branch %llu, blr %llu, bctr %llu, other %llu]",
                (unsigned long long)n[0], (unsigned long long)n[1], (unsigned long long)n[2], (unsigned long long)n[3]);
        memset(n, 0, sizeof st_cpu->st_ind);
        if (st_watch_pc) { // with the profile's ticks at this block: nanoseconds a pass in the live session
            fprintf(stderr, " [block %08x: %llu passes]", st_watch_pc, (unsigned long long)st_cpu->st_watch);
            st_cpu->st_watch = 0;
        }
    }
    for (int k = 0; k < 4; k++) { // the sets that miss most: wanted, evicted, kept as SR:pc/flags
        int b = -1;
        for (int i = 0; i < 1 << jc_bits; i++)
            if (st_jcm[i] && (b < 0 || st_jcm[i] > st_jcm[b]))
                b = i;
        if (b < 0)
            break;
        fprintf(stderr, " [cell %d ×%u:", b, st_jcm[b]);
        for (int q = 0; q < 3; q++)
            fprintf(stderr, " %08x:%08x/%u", (unsigned)(st_jck[b][q] >> 32), (unsigned)st_jck[b][q] & ~3u,
                    (unsigned)st_jck[b][q] & 3);
        fprintf(stderr, "]");
        st_jcm[b] = 0;
    }
    memset(st_jcm, 0, sizeof st_jcm);
    for (int k = 0; k < 8; k++) {
        int b = -1;
        for (int i = 0; i < 64 * 1024; i++)
            if (st_interp_op[i] && (b < 0 || st_interp_op[i] > st_interp_op[b]))
                b = i;
        if (b < 0)
            break;
        fprintf(stderr, " %d/%d×%llu", b >> 10, b & 1023, (unsigned long long)st_interp_op[b]);
        st_interp_op[b] = 0;
    }
    fprintf(stderr, "\n  interpreter exits (op/xo or mfspr/mtspr N):");
    for (int k = 0; k < 10; k++) {
        int b = -1;
        for (int i = 0; i < 64 * 1024 + 2048; i++)
            if (st_exit_op[i] && (b < 0 || st_exit_op[i] > st_exit_op[b]))
                b = i;
        if (b < 0)
            break;
        if (b < 65536)
            fprintf(stderr, " %d/%d×%llu", b >> 10, b & 1023, (unsigned long long)st_exit_op[b]);
        else
            fprintf(stderr, " %s %d×%llu", b - 65536 < 1024 ? "mtspr" : "mfspr", (b - 65536) & 1023,
                    (unsigned long long)st_exit_op[b]);
        st_exit_op[b] = 0;
    }
    fprintf(stderr, "\n  rfi exits: other %llu icbi %llu msr-bits %llu irq %llu sr-tables %llu",
            (unsigned long long)st_rfi[0], (unsigned long long)st_rfi[1], (unsigned long long)st_rfi[2],
            (unsigned long long)st_rfi[3], (unsigned long long)st_rfi[4]);
    memset(st_rfi, 0, sizeof st_rfi);
    fprintf(stderr, "\n  FP exits by FPSCR&0xff:");
    for (int i = 0; i < 256; i++)
        if (st_fp_fpscr[i])
            fprintf(stderr, " %02x×%llu", i, (unsigned long long)st_fp_fpscr[i]);
    memset(st_fp_fpscr, 0, sizeof st_fp_fpscr);
    for (unsigned row = 0; row < 12; row++) {
        unsigned best = 0;
        for (unsigned i = 1; i < 128; i++)
            if (st_fp_site[i].count > st_fp_site[best].count)
                best = i;
        if (!st_fp_site[best].count)
            break;
        fprintf(stderr, "\n  FP_SITE pc=%08x op=%u/%u control=%02x count=%llu", st_fp_site[best].pc,
                st_fp_site[best].op >> 10, st_fp_site[best].op & 1023, st_fp_site[best].control,
                (unsigned long long)st_fp_site[best].count);
        st_fp_site[best].count = 0;
    }
    uint64_t other = st_fp_site_dropped;
    for (unsigned i = 0; i < 128; i++)
        other += st_fp_site[i].count;
    fprintf(stderr, "\n  FP_SITE other=%llu", (unsigned long long)other);
    memset(st_fp_site, 0, sizeof st_fp_site);
    st_fp_site_dropped = 0;

    fprintf(stderr, "\n  blocks for XER.SO=1 (total): %llu\n", (unsigned long long)st_so);
    prof_snap();
    memset(st_interp_op, 0, sizeof st_interp_op);
    memset(st_exit_op, 0, sizeof st_exit_op);
    memcpy(e0, st_exit, sizeof e0);
}
static int
find_blk(uint64_t pc,
         uint32_t *ins) { // ARM address in the VM -> block and the PPC instruction index in it; -1: not block code
    uint32_t *p = (uint32_t *)(pc - jit_delta);
    for (int lo = 0, hi = nblk - 1; lo <= hi;) {
        int m = (lo + hi) / 2;
        if (p < blk[m].code) {
            hi = m - 1;
            continue;
        }
        if (p >= blk[m].end) {
            lo = m + 1;
            continue;
        }
        uint32_t off = (uint32_t)(p - blk[m].code), i = 0;
        while (i + 1 < blk[m].n && imap[blk[m].im + i + 1] <= off)
            i++;
        *ins = i;
        return m;
    }
    return -1;
}
#ifdef __linux__
/* PT_PROF without HVF (Linux): one sample of the A64 pc, credited to its block. */
static void on_prof(int sig, siginfo_t *si, void *uc_) {
    uint32_t i;
    int m = find_blk(((ucontext_t *)uc_)->uc_mcontext.pc, &i);
    prof_total++;
    if (m >= 0)
        blk[m].hits++;
    else
        prof_other++;
}
#endif
/* The PPC pc of an A64 pc inside a block, or 0. */
uint32_t jit_ppc_pc(uint64_t pc) {
    uint32_t i;
    int m = find_blk(pc, &i);
    return m < 0 ? 0 : blk[m].pc + 4 * i;
} /* PT_STATS (hvf.c) */
// PT_PROF on the stand: per-PPC-instruction histogram of guest-code samples (hvf.c), printed and reset with PT_STATS.
static struct {
    uint32_t pc, word;
    int32_t blk;
    uint64_t n;
} st_ps[4096];
static uint64_t st_ps_n, st_ps_out;
/* PT_PROF over the whole session: every sample by guest image and pc (pse), the guest images found from the samples
 * (pim), and the last 4096 ticks (prg) so that a frame stall reported by Optics counts the samples inside it a second
 * time. An image is the Mach-O header below a user pc in its address space (its __TEXT covers the pc); supervisor
 * code is image 0, user code without a header image 1. The file is written at the end (jit_prof_session). */
static struct ProfImage {
    uint32_t base, size, vmaddr, sr, type, uoff; // uoff: LC_UUID's offset in the header page (0: none)
    uint8_t uuid[16];
    char name[96];
    uint64_t n, stall;
} pim[512] = {{.name = "supervisor"}, {.name = "user code outside a Mach-O image"}};
static int npim = 2;
static struct {
    uint32_t pc1; // pc + 1; 0: free
    uint16_t img;
    uint64_t n, stall;
} pse[1 << 16];
static struct {
    uint64_t t;
    int32_t slot; // pse; -1: JIT code outside blocks (shared routines); -2: the vCPU was outside the VM
} prg[4096];
static uint32_t prg_n, pim_scans;
static uint64_t pse_n[3], pst_n[3], pst_count, pst_ns, pse_drop; // samples: in blocks, outside blocks, outside the VM
static uint32_t pmiss[1024]; // pages without an image (page ^ SR), not scanned again
static pthread_mutex_t prof_lock = PTHREAD_MUTEX_INITIALIZER;
/* PT_PROF: the guest Mach-O image whose __TEXT holds a user pc (found once by scanning down to its header); 1 when
 * none, 0 for supervisor code. */
static int prof_image(CPU *c, uint32_t pc) {
    if (!(c->msr & MSR_PR))
        return 0;
    uint32_t sr = c->sr[pc >> 28], key = (pc >> 12 ^ sr * 0x9E3779B1u) | 1;
    for (int i = 2; i < npim; i++)
        if (pim[i].sr == sr && pc - pim[i].base < pim[i].size) {
            /* the guest reuses an exited process's VSIDs: an executable at the same address (0x1000) in the next
             * process is a different image (u758zznj: geekbench's samples went to tar, which ran before it) */
            const uint8_t *h = pim[i].uoff ? chk_ptr(c, pim[i].base, 4096, 2, MSR_IR) : NULL;
            if (pim[i].uoff && (!h || memcmp(h + pim[i].uoff, pim[i].uuid, 16)))
                continue;
            return i;
        }
    if (pmiss[key % 1024] == key || npim == 512 || pim_scans >= 1 << 20)
        return 1;
    for (uint32_t a = pc & ~0xfffu, k = 0; k < 4096 && a >> 28 == pc >> 28; k++, a -= 0x1000, pim_scans++) {
        const uint8_t *h = chk_ptr(c, a, 4096, 2, MSR_IR);
        if (!h || be32(h) != 0xfeedface || be32(h + 4) != 18) // MH_MAGIC, CPU_TYPE_POWERPC
            continue;
        struct ProfImage im = {.base = a, .sr = sr, .type = be32(h + 12)};
        for (uint32_t o = 28, n = be32(h + 16); n-- && o + 8 <= 4096; o += be32(h + o + 4)) {
            uint32_t cmd = be32(h + o), len = be32(h + o + 4);
            if (len < 8 || o + len > 4096)
                break;
            if (cmd == 1 && len >= 56 && !memcmp(h + o + 8, "__TEXT", 7)) { // LC_SEGMENT
                im.vmaddr = be32(h + o + 24);
                im.size = be32(h + o + 28);
            } else if (cmd == 0xd && len > 24 && be32(h + o + 8) < len) // LC_ID_DYLIB: the install name
                snprintf(im.name, sizeof im.name, "%.*s", (int)(len - be32(h + o + 8)), (const char *)h + o + be32(h + o + 8));
            else if (cmd == 0x1b && len >= 24) { // LC_UUID
                memcpy(im.uuid, h + o + 8, 16);
                im.uoff = o + 8;
            }
        }
        if (pc - a >= im.size)
            break; // the header below belongs to something else
        if (!im.name[0])
            snprintf(im.name, sizeof im.name, "%s at %08x, __TEXT %u bytes",
                     im.type == 2 ? "executable" : im.type == 8 ? "bundle" : im.type == 7 ? "dyld" : "image", a, im.size);
        pim[npim] = im;
        return npim++;
    }
    pmiss[key % 1024] = key;
    return 1;
}
static void prof_tick(int kind, int slot) { // with prof_lock
    pse_n[kind]++;
    prg[prg_n++ & 4095] = (__typeof__(prg[0])){jit_now(), slot};
}
/* PT_PROF: a tick of the sampler while the vCPU thread is outside the VM (exits, the interpreter, devices, idle). */
void jit_prof_outside(void) {
    pthread_mutex_lock(&prof_lock);
    prof_tick(2, -2);
    pthread_mutex_unlock(&prof_lock);
}
/* Optics published a frame gap_ns after the one before, a stall (100 ms or more): the ticks inside it. */
void jit_prof_stall(uint64_t gap_ns) {
    pthread_mutex_lock(&prof_lock);
    uint64_t from = jit_now() - gap_ns;
    pst_count += prg_n != 0; // no ticks: PT_PROF is off
    pst_ns += prg_n ? gap_ns : 0;
    for (uint32_t k = 0; k < 4096 && k < prg_n; k++) {
        __typeof__(prg[0]) *r = &prg[(prg_n - 1 - k) & 4095];
        if (r->t < from)
            break;
        pst_n[r->slot >= 0 ? 0 : -r->slot]++;
        if (r->slot >= 0) {
            pse[r->slot].stall++;
            pim[pse[r->slot].img].stall++;
        }
        r->t = 0; // once
    }
    pthread_mutex_unlock(&prof_lock);
}
/* qsort orders for the session tables: the most samples first, and below, the most samples inside stalls. */
static int prof_by_n(const void *a, const void *b) {
    uint64_t x = pse[*(const uint16_t *)a].n, y = pse[*(const uint16_t *)b].n;
    return x < y ? 1 : x > y ? -1 : 0;
}
static int prof_by_stall(const void *a, const void *b) {
    uint64_t x = pse[*(const uint16_t *)a].stall, y = pse[*(const uint16_t *)b].stall;
    return x < y ? 1 : x > y ? -1 : 0;
}
/* PT_PROF at the end of a session: one line, and the tables in PT_PROF_FILE (default ptolemy-profile.txt): images
 * and pcs over the session, then inside the stalls. A pc is printed with its offset in the image; a function is
 * vmaddr + offset in the image's file (tools/prof-sym.py). */
void jit_prof_session(void) {
    pthread_mutex_lock(&prof_lock);
    uint64_t all = pse_n[0] + pse_n[1] + pse_n[2], st = pst_n[0] + pst_n[1] + pst_n[2];
    const char *path = getenv("PT_PROF_FILE") ? getenv("PT_PROF_FILE") : "ptolemy-profile.txt";
    FILE *f = all ? fopen(path, "w") : NULL;
    if (f) {
        static uint16_t order[1 << 16];
        for (int pass = 0; pass < 2; pass++) {
            uint64_t tot = pass ? st : all, *n = pass ? pst_n : pse_n;
            fprintf(f, "%s\t%llu ticks\tblocks %.1f%%\tJIT code outside blocks %.1f%%\toutside the VM %.1f%%", pass ? "stalls" : "session",
                    (unsigned long long)tot, 100.0 * n[0] / (tot ? tot : 1), 100.0 * n[1] / (tot ? tot : 1),
                    100.0 * n[2] / (tot ? tot : 1));
            if (pass)
                fprintf(f, "\t%llu stalls\t%.2f s", (unsigned long long)pst_count, pst_ns / 1e9);
            fputc('\n', f);
            for (int i = 0; i < npim; i++)
                if (pass ? pim[i].stall : pim[i].n) {
                    fprintf(f, "image\t%d\t%llu\t%.2f%%\t%08x\t%08x\t%u\t", i, (unsigned long long)(pass ? pim[i].stall : pim[i].n),
                            100.0 * (pass ? pim[i].stall : pim[i].n) / (tot ? tot : 1), pim[i].base, pim[i].vmaddr, pim[i].size);
                    for (int k = 0; k < 16; k++)
                        fprintf(f, "%02x", pim[i].uuid[k]);
                    fprintf(f, "\t%s\n", pim[i].name);
                }
            uint32_t no = 0;
            for (uint32_t i = 0; i < 1 << 16; i++)
                if (pass ? pse[i].stall : pse[i].n)
                    order[no++] = (uint16_t)i;
            qsort(order, no, 2, pass ? prof_by_stall : prof_by_n);
            for (uint32_t k = 0; k < no && k < 2000; k++) {
                __typeof__(pse[0]) *e = &pse[order[k]];
                fprintf(f, "pc\t%d\t%llu\t%08x\t%08x\n", e->img, (unsigned long long)(pass ? e->stall : e->n), e->pc1 - 1,
                        e->pc1 - 1 - pim[e->img].base);
            }
        }
        fclose(f);
    }
    if (all) {
        int top[2][3] = {{-1, -1, -1}, {-1, -1, -1}};
        for (int pass = 0; pass < 2; pass++)
            for (int t = 0; t < 3; t++)
                for (int i = 0; i < npim; i++) {
                    uint64_t v = pass ? pim[i].stall : pim[i].n;
                    if (v && i != top[pass][0] && i != top[pass][1] &&
                        (top[pass][t] < 0 || v > (pass ? pim[top[pass][t]].stall : pim[top[pass][t]].n)))
                        top[pass][t] = i;
                }
        fprintf(stderr, "ptolemy: profile of the session: %llu ticks, outside the VM %.1f%%, %d guest images, %llu samples without a slot",
                (unsigned long long)all, 100.0 * pse_n[2] / all, npim - 2, (unsigned long long)pse_drop);
        for (int t = 0; t < 3 && top[0][t] >= 0; t++)
            fprintf(stderr, "; %s %.1f%%", pim[top[0][t]].name, 100.0 * pim[top[0][t]].n / all);
        fprintf(stderr, " | in %llu stalls (%.2f s): %llu ticks, outside the VM %.1f%%", (unsigned long long)pst_count, pst_ns / 1e9,
                (unsigned long long)st, 100.0 * pst_n[2] / (st ? st : 1));
        for (int t = 0; t < 3 && top[1][t] >= 0; t++)
            fprintf(stderr, "; %s %.1f%%", pim[top[1][t]].name, 100.0 * pim[top[1][t]].stall / (st ? st : 1));
        fprintf(stderr, " | %s\n", f ? path : "no file");
    }
    pthread_mutex_unlock(&prof_lock);
}
/* PT_PROF: attributes one sampled host pc to the block (and PowerPC instruction) it belongs to. */
void jit_prof_sample(CPU *c, uint64_t pc) {
    uint32_t i;
    int m = find_blk(pc, &i);
    st_ps_n++;
    pthread_mutex_lock(&prof_lock);
    if (m < 0)
        prof_tick(1, -1);
    else {
        uint32_t a = blk[m].pc + 4 * i;
        int img = prof_image(c, a), slot = -1;
        for (uint32_t h = (a >> 2 ^ (uint32_t)img * 0x9E3779B1u) & 0xffff, k = 0; k < 64; k++, h = (h + 1) & 0xffff)
            if (!pse[h].pc1 || (pse[h].pc1 == a + 1 && pse[h].img == img)) {
                pse[h].pc1 = a + 1;
                pse[h].img = (uint16_t)img;
                pse[h].n++;
                slot = (int)h;
                break;
            }
        pse_drop += slot < 0;
        pim[img].n++;
        prof_tick(0, slot);
    }
    pthread_mutex_unlock(&prof_lock);
    if (m < 0) {
        st_ps_out++;
        return;
    }
    uint32_t a = blk[m].pc + 4 * i, h = a >> 2 & 4095;
    for (int k = 0; k < 4096; k++, h = (h + 1) & 4095) {
        if (st_ps[h].n && (st_ps[h].pc != a || st_ps[h].blk != m))
            continue;
        if (!st_ps[h].n) {
            uint8_t *p = chk_ptr(c, a, 4, 2, MSR_IR);
            st_ps[h].pc = a;
            st_ps[h].word = p ? be32(p) : 0;
            st_ps[h].blk = m;
        }
        st_ps[h].n++;
        return;
    }
}
/* PT_STATS/PT_PROF interval report: the hottest sampled PowerPC instructions with their blocks. */
static void prof_snap(void) {
    if (!st_ps_n)
        return;
    fprintf(stderr,
            "  JIT PC samples %llu, outside JIT blocks %.1f%%; hottest PPC (pc word op/xo %% | block pc, PPC n, ARM words):\n",
            (unsigned long long)st_ps_n, 100.0 * st_ps_out / st_ps_n);
    for (int k = 0; k < 16; k++) {
        int b = -1;
        for (int i = 0; i < 4096; i++)
            if (st_ps[i].n && (b < 0 || st_ps[i].n > st_ps[b].n))
                b = i;
        if (b < 0)
            break;
        uint32_t w = st_ps[b].word;
        int m = st_ps[b].blk;
        fprintf(stderr, "    %08x %08x %2u/%-4u %5.1f%% | %08x %3u %4u\n", st_ps[b].pc, w, w >> 26, w >> 1 & 0x3ff,
                100.0 * st_ps[b].n / st_ps_n, blk[m].pc, blk[m].n, (unsigned)(blk[m].end - blk[m].code));
        st_ps[b].n = 0;
    }
    memset(st_ps, 0, sizeof st_ps);
    st_ps_n = st_ps_out = 0;
}
void jit_mmio_note(
        uint64_t pc) { // a JIT-code device access (pc: the ARM instruction in the VM); only firmware code is counted
    uint32_t i;
    int m = find_blk(pc, &i);
    if (m < 0 || blk[m].isdead || blk[m].pc < 0xFFF00000u)
        return;
    uint32_t ppc = blk[m].pc + 4 * i;
    for (uint32_t h = ppc >> 2 & 1023, k = 0; k < 8; k++, h = (h + 1) & 1023) {
        if (!hot[h].pc1) {
            hot[h].pc1 = ppc + 1;
            nhot++;
        }
        if (hot[h].pc1 != ppc + 1)
            continue;
        if (++hot[h].n == 256) {
            hot[h].mixed = 0;
            kill_block(m);
        } // translate again: this instruction goes to the interpreter
        return;
    }
}
/* A host signal inside a block without HVF: the guest state at that A64 pc from the block's maps (GPRs pinned or
 * cached, CTR, LR, cr0, the PPC pc); 0 when pc is in no block. */
int jit_restore(CPU *c, const uint64_t *x, uint64_t pc) {
    uint32_t i;
    int m = find_blk(pc, &i);
    if (m < 0)
        return 0;
    for (int g = 0; g < 32; g++)
        if (GMAP[g] >= 0)
            c->gpr[g] = (uint32_t)x[GMAP[g]];
        else if (blk[m].cmap[g] >= 0)
            c->gpr[g] = (uint32_t)x[blk[m].cmap[g]];
    c->ctr = (uint32_t)x[H_CTR];
    c->lr = (uint32_t)x[H_LR];
    c->cr[0] = x[H_CR0];
    c->pc = blk[m].pc + 4 * i;
    return 1;
}

/* A DSI inside a block with VR registers: CPU.vr from them (their bytes reversed); get(ctx, n, q) gives host NEON
 * register n as 16 bytes, lane 0 first. */
void jit_restore_vr(CPU *c, uint64_t pc, void (*get)(void *ctx, unsigned n, uint8_t q[16]), void *ctx) {
    uint32_t i;
    int m = find_blk(pc, &i);
    if (m < 0)
        return;
    for (unsigned g = 0; g < 32; g++)
        if (blk[m].rmap[g] >= 0 && (blk[m].rload >> g & 1 || blk[m].rfw[g] < i)) { // loaded, or written before
            uint8_t q[16];
            get(ctx, (unsigned)blk[m].rmap[g], q);
            for (int k = 0; k < 16; k++)
                c->vr[g][k] = q[15 - k];
        }
}
static void code_note(uint32_t pc, uint32_t srv) { // a cell for pc, translated by SR value srv (MSR.IR = 1)
    uint32_t q = pc >> 12 & 0xffff, r = (blk_ra & ~0xFFFu) | (pc >> 28) << 1 | kpr, n = njc_xl[q];
    for (uint32_t k = 0; k < n && k < JC_XL; k++)
        if (jc_xl[q][k].srv == srv && jc_xl[q][k].ra == r)
            return;
    if (n < JC_XL) {
        jc_xl[q][n].srv = srv;
        jc_xl[q][n].ra = r;
    }
    if (n <= JC_XL)
        njc_xl[q] = (uint8_t)(n + 1);
}
/* Whether every translation listed for page number q gives the same physical page for a fetch as when its cells were
 * filled: a BAT, or a valid PTE with R set, no N/T segment, fetch allowed (pt_xlate's rules); no side effects. */
static int code_same(CPU *c, uint32_t q) {
    uint32_t n = njc_xl[q];
    if (n > JC_XL || (ppc_7447a(c) && c->spr[1008] & HID0_STEN))
        return 0;
    for (uint32_t k = 0; k < n; k++) {
        uint32_t srv = jc_xl[q][k].srv, r = jc_xl[q][k].ra, ea = (r >> 1 & 15) << 28 | q << 12, pr = r & 1, bat = 0;
        for (unsigned i = 0; i < ppc_bat_count(c) && !bat; i++) {
            uint32_t u = c->spr[528 + 2 * i + (i >= 4 ? 24 : 0)], l = c->spr[529 + 2 * i + (i >= 4 ? 24 : 0)];
            uint32_t m = ppc_bat_mask(c, u);
            if ((pr ? u & 1 : u & 2) && (ea & ~m) == (u & ~m & 0xFFFE0000u)) {
                if (!(l & 3) || ((l & ~m & 0xFFFE0000u) | (ea & m & ~0xFFFu)) != (r & ~0xFFFu))
                    return 0;
                bat = 1;
            }
        }
        if (bat)
            continue;
        if (srv >> 31 || srv & 0x10000000u)
            return 0;
        uint32_t vsid = srv & 0xFFFFFF, h = (vsid & 0x7FFFF) ^ q, key = pr ? srv >> 29 & 1 : srv >> 30 & 1, found = 0;
        uint32_t sdr1 = c->spr[SPR_SDR1], hi = sdr1 >> 16 & 0x1FF, mask = sdr1 & 0x1FF;
        for (int sec = 0; sec < 2 && !found; sec++, h = ~h & 0x7FFFF) {
            uint32_t pteg = (sdr1 & 0xFE000000u) | ((hi | (h >> 10 & mask)) << 16) | (h & 0x3FF) << 6;
            for (int j = 0; j < 8 && !found; j++) {
                uint8_t *e = pmem(c, pteg + 8 * j, 8);
                if (!e || be32(e) != (0x80000000u | vsid << 7 | (uint32_t)sec << 6 | q >> 10))
                    continue;
                uint32_t w1 = be32(e + 4);
                if (!(w1 & 0x100) || (w1 & 0xFFFFF000u) != (r & ~0xFFFu) || (key && !(w1 & 3)) ||
                    (ppc_has_vec(c) && w1 & 8))
                    return 0;
                found = 1;
            }
        }
        if (!found)
            return 0;
    }
    return 1;
}
/* After a lookup exit: the target c->pc (translated at code) into its set, as jc_index() finds it: the newest in way
 * 0, no key twice. */
static void jc_fill(CPU *c, uint32_t *code, int stats) {
    uint32_t s = kir ? c->sr[c->pc >> 28] : 0, i = jc_set(c->pc ^ s ^ kso << 31);
    uint64_t key = (uint64_t)s << 32 | c->pc | KF | (uint64_t)kso << 63;
    uint32_t g = jit_pggen ? jit_pggen[c->pc >> 12 & 0xffff] : 0;
    JC *w = &jc[i];
    if (stats) {
        int k = w[0].pc == key ? 0 : jc_ways == 2 && w[1].pc == key ? 1 : -1;
        st_jc[!w[0].code ? 0 : k < 0 ? 1 : jit_pggen && w[k].gen != g ? 2 : 3]++;
        if (w[0].code && k < 0) {
            st_jcm[i]++;
            st_jck[i][0] = key;
            st_jck[i][1] = w[jc_ways - 1].pc;
            st_jck[i][2] = jc_ways == 2 ? w[0].pc : 0;
        }
    }
    if (jit_pggen && code_keep) { // the cell's translation goes on the page number's list before the generation it stores
        if (kir)
            code_note(c->pc, s);
        g = jit_pggen[c->pc >> 12 & 0xffff] |= PG_CELLS;
    }
    if (!w[0].code && njc < 1u << JC_MAX)
        jc_used[njc++] = i;
    if (jc_ways == 2 && w[0].pc != key)
        w[1] = w[0];
    w[0].pc = key;
    w[0].code = (uint64_t)code + jit_delta;
    w[0].gen = g;
}
void jit_run(
        CPU *c) { // until c->halted; a repeated call (after returning to the environment) continues with the existing code
    if (c->is970) {
        fprintf(stderr, "PPC970 requires the explicit reference runner; the G4 JIT cannot execute it\n");
        c->halted = 1;
        c->exit_code = 78;
        return;
    }
    static int ready;
    static PT_CPU_LOCAL int mine; /* each CPU's thread calls for its own CPU; the first call translates the shared routines */
    static PT_CPU_LOCAL uint32_t seen_gen, seen_mode, seen_cgen, seen_srgen, seen_bgen;
    static PT_CPU_LOCAL uint64_t seen_flush;
    if (!mine) {
        if (!ready)
            init(c);
        else
            init_cpu(c);
        ready = mine = 1;
        seen_flush = st_cflush;
        seen_gen = c->xgen;
        seen_srgen = c->srgen_ok = c->srgen;
        seen_bgen = c->bgen - 1; // the SRs in use are tied to the BATs at the first pass with the MMU on
        c->tlbie_n = 0;
        seen_mode = c->msr & (MSR_DR | MSR_PR);
        seen_cgen = c->cgen;
        if (jit_dmap)
            jit_dmap(c, 1);
    }
    int prof = env_on("PT_PROF"), stats = jit_stats_on = env_on("PT_STATS");
    st_watch_pc = getenv("PT_STATS_BLOCK") ? (uint32_t)strtoul(getenv("PT_STATS_BLOCK"), NULL, 16) : 0;
    st_cpu = c;
#ifdef __linux__
    if (prof) {
        struct sigaction sa = {0};
        sa.sa_sigaction = on_prof;
        sa.sa_flags = SA_SIGINFO | SA_RESTART;
        sigaction(SIGPROF, &sa, 0);
        struct itimerval it = {{0, 100}, {0, 100}};
        setitimer(ITIMER_PROF, &it, 0);
    }
#endif
    uint32_t *code = NULL;
    int fill_jc = 0;
    while (!c->halted) {
        pt_smp_checkpoint(); /* another CPU's flush of the code waits for this point, and happens here */
        if (seen_flush != st_cflush) { // flushed, by any CPU: this CPU's cells point into the old code
            seen_flush = st_cflush;
            jc_reset();
            code = NULL;
        }
        if (c->irq) {
            ppc_irq(c);
            code = NULL;
            if (c->halted)
                break;
        }
        if (c->cgen != seen_cgen) { // icbi ... isync: retranslate the code of these pages
            uint32_t n = c->icbi_n;
            c->icbi_n = 0;
            c->icbi_lea = 0;
            seen_cgen = c->cgen;
            code = NULL;
            if (n > 64)
                flush_all();
            else
                for (uint32_t i = 0; i < n; i++)
                    kill_phys(c, c->icbi_ea[i] >> 12);
        }
        if (c->xgen != seen_gen) {
            flush_all();
            code = NULL;
            c->icbi_lea = 0;
            seen_gen = c->xgen;
            st_xflush++;
            if (jit_dmap)
                jit_dmap(c, 1);
            bat_forget();
            seen_bgen = c->bgen - 1; // nothing is tied now: the pass below ties the SRs in use again
        } // full flush (SDR1, machine state)
        /* With the environment's tables (jit_dsr) a change of SRs or BATs made in real mode waits for the MMU: the
         * nanokernel loads the SRs, then the BATs, and a pass between the two would tie the new SRs to the old BATs.
         * Until then JIT code cannot enter translated code past this loop: srgen != srgen_ok sends its rfi and mtmsr
         * to the slots the environment published, and those hold SR values tied under the BATs since the last change
         * (a change of BATs unpublishes them all below, before the code is entered). */
        int mmu_on = !jit_dsr || c->msr & (MSR_IR | MSR_DR);
        if (c->bgen != seen_bgen && mmu_on) { // BATs: nothing to flush unless an SR value in use met other BATs
            seen_bgen = c->bgen;
            code = NULL;
            c->icbi_lea = 0;
            if (!jit_dsr) { // no SR-keyed tables: as before
                flush_all();
                st_xflush++;
                if (jit_dmap)
                    jit_dmap(c, 1);
            } else {
                uint64_t f = st_xflush;
                bat_meet(c);
                st_bat_kept += f == st_xflush;
                /* Only the code and the jump cache outlive a change of BATs: the environment's tables for DR=1 do not
                 * (u745, Mac OS 9 on b6-0068: kept, it dies in its first seconds - the nanokernel runs IR=0/DR=1 and
                 * redoes guest accesses itself; dropped here, it boots). ponytail: the tables refill by faults. */
                if (f == st_xflush && jit_dmap)
                    jit_dmap(c, 1);
            }
        }
        if (c->srgen != seen_srgen && mmu_on) { // SR: switch segments; without an environment hook, flush everything
            seen_srgen = c->srgen;
            code = NULL;
            st_srsw++;
            c->icbi_lea = 0;
            uint64_t ts = stats ? jit_now() : 0;
            if (jit_dsr) {
                bat_meet(c); // before the environment installs and publishes these SRs
                jit_dsr(c);
            } else {
                flush_all();
                if (jit_dmap)
                    jit_dmap(c, 1);
            }
            if (stats)
                jit_tm[4] += jit_now() - ts;
            c->srgen_ok = seen_srgen;
        }
        if (c->tlbie_n) { // tlbie: remove the pages; jump-cache cells into them go stale
            uint32_t n = c->tlbie_n;
            c->tlbie_n = 0;
            code = NULL;
            st_tlbie += n;
            c->icbi_lea = 0;
            uint64_t tt = stats ? jit_now() : 0;
            if (n > 512 || !jit_dtlbie) {
                flush_all();
                if (jit_dtlbie)
                    jit_dtlbie(c, NULL, -1); // every page: the other CPUs' tables too
                if (jit_dmap)
                    jit_dmap(c, 1);
                if (c->srgen != seen_srgen)
                    c->vs_ok = 0; // the maps' flush published the SRs now in the CPU, which wait above and are not tied
            } else { // bit 0: data only (DBAT); block bodies stay (they are keyed by physical page)
                for (uint32_t i = 0; i < n; i++)
                    if (!(c->tlbie_ea[i] & 1)) {
                        uint32_t q = c->tlbie_ea[i] >> 12 & 0xffff;
                        if (jit_pggen && code_keep && (!(jit_pggen[q] & PG_CELLS) || code_same(c, q))) {
                            st_tlbie_kept++;
                            continue; // no cell, or none whose code translates differently now
                        }
                        st_tlbie_gen++;
                        st_tlbie_code += code_vp[q];
                        if (jit_pggen) {
                            jit_pggen[q] = ((jit_pggen[q] & ~PG_CELLS) + 1) & ~PG_CELLS;
                            njc_xl[q] = 0;
                        } else
                            jc_reset();
                    } // every segment's alias: tlbie ignores the segment
                jit_dtlbie(c, c->tlbie_ea, (int)n);
            }
            if (stats)
                jit_tm[3] += jit_now() - tt;
        }
        if ((c->msr & (MSR_DR | MSR_PR)) != seen_mode) {
            seen_mode = c->msr & (MSR_DR | MSR_PR);
            if (jit_dmap)
                jit_dmap(c, 0);
        } else if (jit_vm_buf && jit_dmap && c->ttbr_k != (c->msr & MSR_DR ? 1u + !!(c->msr & MSR_PR) : 0u))
            jit_dmap(c, 0); // JIT code changed the mode (rfi/sc)
        kir = !!(c->msr & MSR_IR);
        kpr = !!(c->msr & MSR_PR);
        kso = c->so;
        if (chk_arm && c->pc - chk_lo < chk_hi - chk_lo) {
            chk_arm = 0;
            check = 1;
            maxblk = 1;
            flush_all();
            code = NULL;
            ppc_fp_settle(c); // compare from a settled FPSCR
            fprintf(stderr, "ptolemy: compare JIT with interpreter from pc %08x\n", c->pc);
        }
        if (!code && !(code = block(c))) {
            fill_jc = 0;
            continue;
        }
        if (fill_jc) { // indirect branch: remember the target in the cache
            fill_jc = 0;
            jc_fill(c, code, stats);
        }
        CPU before;
        if (check)
            before = *c;
        uint32_t *ran = code, wea = 0;
        uint8_t win0[128], winj[128];
        uint8_t *wp = NULL, *ip = check ? chk_ptr(c, c->pc, 4, 2, MSR_IR)
                                        : NULL; // the instruction and its store window (also with the MMU on)
        int wlen = ip ? ppc_store_window(c, be32(ip), &wea) : 0;
        if (wlen && !(wp = chk_ptr(c, wea, wlen, 1, MSR_DR)))
            wlen = 0;
        unsigned long mmio0 = jit_mmio_n;
        if (wlen)
            memcpy(win0, wp, wlen);
        if ((uint32_t)c->jc_epoch >= 0xfff00000u) { // the epoch's low half is about to repeat: no cell of an old run
            memset(c->l1, 0, sizeof c->l1);
            c->jc_epoch = 0;
        }
        if (c->bgen != seen_bgen)
            c->vs_ok = 0; // BATs changed in real mode: no published slot may be installed before the pass above
        uint64_t tv = stats ? jit_now() : 0, flush0 = st_cflush;
        jit_write(0);
        int why = enter(c, code);
        jit_write(1);
        code = NULL;
        if (st_cflush != flush0 && why == X_LINK)
            continue; // another CPU flushed the code while this one waited to leave it: the link site is gone
        if (stats)
            jit_tm[0] += jit_now() - tv;
        if ((unsigned)why <= X_MTDEC)
            st_exit[why]++;
        if (check && (why == X_LINK || why == X_LOOKUP)) {
            if (jit_mmio_n != mmio0)
                continue; // a device cannot be accessed a second time
            uint32_t in = ip ? be32(ip) : 0;
            CPU ref = before;
            ref.irq = 0;
            if (wlen) {
                memcpy(winj, wp, wlen);
                memcpy(wp, win0, wlen);
            } // the interpreter stores from a clean slate
            interp_step(&ref);
            if (wlen && diff_store(before.pc, in, wea, wlen, win0, winj, wp)) {
                c->halted = 1;
                c->exit_code = 97;
                return;
            }
            if (diff(c, &ref, in, before.pc)) {
                fprintf(stderr, "  before:");
                for (int g = 0; g < 32; g++)
                    fprintf(stderr, " r%d=%08x", g, before.gpr[g]);
                fprintf(stderr, "\n  block code:");
                for (uint32_t *p = ran; p < ran + 24; p++)
                    fprintf(stderr, " %08x", *p);
                CPU jit1 = *c;
                *c = before;
                jit_write(0);
                enter(c, ran);
                jit_write(1);
                fprintf(stderr, "\n  same block repeated: r%u = %08x (first run %08x)\n", in >> 21 & 31,
                        c->gpr[in >> 21 & 31], jit1.gpr[in >> 21 & 31]);
                c->halted = 1;
                c->exit_code = 97;
                return;
            }
            continue;
        }
        switch (why) {
        case X_LINK: {
            unsigned g = gen;
            uint32_t *site = (uint32_t *)(c->jit_link - jit_delta);
            kir = !!(c->msr & MSR_IR);
            kpr = !!(c->msr & MSR_PR);
            kso = c->so; // the mode may have changed in the VM (rfi/sc): translate for it
            code = block(c);
            if (code && g == gen && !nolink && !check) {
                b_at(site, code);
                jit_flush(site, site + 1);
            }
            break;
        }
        case X_LOOKUP:
            fill_jc = !nojc;
            break; // block and cache at the top of the loop (the mode may have changed)
        case X_MTDEC:
            ppc_timer_spr(c, SPR_DEC, 1, c->jit_dec_value);
            break;
        case X_MODE:
            if (stats) {
                uint8_t *p = chk_ptr(c, c->pc - 4, 4, 2, MSR_IR);
                if (p)
                    st_exit_op[(be32(p) >> 26) << 10 | (be32(p) >> 1 & 0x3ff)]++;
            }
            break; // mtsr/mtmsr counted as exit reasons
        case X_FAULT:
        case X_IRQ:
            break; // DSI delivered by the environment; interrupt at the top of the loop
        case X_SC:
            sys_call(c);
            break;
        case X_FSF:
            if (jit_fsf_fail(c))
                break; // else one interpreter step, as X_INTERP
            /* fall through */
        case X_INTERP:
            tv = stats ? jit_now() : 0;
            for (int i = 0, run = 0; i < interp_batch && !c->halted;
                 i++) { // batch: back to the JIT once more than 8 translatable instructions come in a row
                uint8_t *p = chk_ptr(c, c->pc, 4, 2, MSR_IR);
                uint32_t k = p ? (be32(p) >> 26) << 10 | (be32(p) >> 1 & 0x3ff) : 0;
                int u = k == (31u << 10 | 339) || k == (31u << 10 | 467)
                                ? untr_spr[(k & 1023) == 339][(be32(p) >> 16 & 31) | (be32(p) >> 6 & 0x3e0)]
                        : p ? untr[k]
                            : 0;
                if (nhot && c->pc >= 0xFFF00000u && is_hot(c->pc)) {
                    u = 1;
                    if (p)
                        hot_sample(c, c->pc, be32(p));
                }
                if (i && (!p || (run = u ? 0 : run + 1) > 8))
                    break;
                if (!i && p) {
                    unsigned rk = root_key(be32(p));
                    st_root[rk]++;
                    root_pc(rk, c->pc, be32(p), c->msr);
                }
                if (stats && p && !i &&
                    k == (19u << 10 | 50)) { // why rfi left the VM (the s1-s4 tests of the rfi emitter)
                    uint32_t n = c->spr[SPR_SRR1] & jmsr & ~(uint32_t)MSR_POW, x = c->msr ^ n;
                    st_rfi[c->icbi_n ? 1
                           : x & ~(uint32_t)(MSR_EE | MSR_FP | MSR_ME | MSR_FE0 | MSR_FE1 | MSR_RI | MSR_IP | MSR_PMM |
                                             MSR_IR | MSR_DR | MSR_PR | vm_vec)
                                   ? 2
                           : x & n & MSR_EE && c->pend_masked      ? 3
                           : n & MSR_DR && c->srgen != c->srgen_ok ? 4
                                                                   : 0]++;
                }
                if (stats && p && !i && (k >> 10 == 59 || k >> 10 == 63)) {
                    st_fp_fpscr[c->fpscr & 0xff]++;
                    fp_site(c->pc, k, c->fpscr & 255);
                    static uint64_t nfp;
                    uint32_t w = be32(p); // operands of sampled FP exits (why the fast path refused)
                    if (nfp++ % 65536 < 4) {
                        uint64_t fa, fb, fc;
                        memcpy(&fa, &c->fpr[w >> 16 & 31], 8);
                        memcpy(&fb, &c->fpr[w >> 11 & 31], 8);
                        memcpy(&fc, &c->fpr[w >> 6 & 31], 8);
                        fprintf(stderr, "ptolemy: FP exit %u/%u @%08x a %016llx b %016llx c %016llx fpscr %08x\n",
                                k >> 10, k & 1023, c->pc, (unsigned long long)fa, (unsigned long long)fb,
                                (unsigned long long)fc, c->fpscr);
                    }
                }
                if (stats && p) {
                    st_interp_op[k]++;
                    if (!i)
                        st_exit_op[k == (31 << 10 | 339) || k == (31 << 10 | 467)
                                           ? 65536 + ((k & 1023) == 339 ? 1024 : 0) +
                                                     ((be32(p) >> 16 & 31) | (be32(p) >> 6 & 0x3e0))
                                           : k]++;
                }
                if (stats && p && !i) { // why this instruction is here (why_before, and what it raised)
                    uint32_t w = be32(p), why = why_before(c, w, u), f = c->fpscr, pc = c->pc;
                    interp_step(c);
                    f = c->fpscr & ~f;
                    why |= (f >> 25 & 1 ? WHY_XX : 0) | (f >> 28 & 1 ? WHY_OX : 0) | (f >> 27 & 1 ? WHY_UX : 0) |
                           (f >> 26 & 1 ? WHY_ZX : 0) | (f & 0x01f80700 ? WHY_VX : 0);
                    if (c->pc != pc + 4 && w >> 26 != 16 && w >> 26 != 18 && w >> 26 != 19 && w >> 26 != 17)
                        why |= WHY_TAKEN;
                    why_count(root_key(w), why);
                    continue;
                }
                interp_step(c); // IRQs, exceptions and the MMU are handled at every instruction
            }
            if (stats)
                jit_tm[2] += jit_now() - tv;
            break;
        default:
            fprintf(stderr, "ptolemy: unexpected exit %d\n", why);
            c->halted = 1;
            c->exit_code = 99;
        }
    }
    if (st_so)
        fprintf(stderr, "ptolemy: blocks translated for XER.SO=1: %llu\n", (unsigned long long)st_so);
    if (st_rn_blocks) // fp_rn_any
        fprintf(stderr, "ptolemy: FP blocks translated for RN != 0: %llu\n", (unsigned long long)st_rn_blocks);
    if (st_fsf_blocks || st_fsf_fails) { // the single-format FPR cache's learning (jit_fsf_fail, fsf_off)
        unsigned used = 0, off = 0, k = 0;
        for (int i = 0; i < 1024; i++)
            used += !!nofsf[i], off += nofsf_n[i] >= 4;
        fprintf(stderr,
                "ptolemy: single-format FPRs: %llu translations, %llu X_FSF entries (%llu with MSR.FP = 0), "
                "table %u/1024 (%u pcs off), "
                "%llu refused for a full neighbourhood; off at:",
                (unsigned long long)st_fsf_blocks, (unsigned long long)st_fsf_fails, (unsigned long long)st_fsf_fpoff,
                used, off,
                (unsigned long long)st_fsf_full);
        for (int i = 0; i < 1024 && k < 24; i++)
            if (nofsf_n[i] >= 4)
                fprintf(stderr, " %08x", nofsf[i] - 1), k++;
        fprintf(stderr, "\n");
    }
    uint64_t entries = 0;
    for (unsigned i = 0; i < sizeof st_root / sizeof *st_root; i++)
        entries += st_root[i];
    if (entries) { // what still sends the JIT to the interpreter, without PT_STATS
        fprintf(stderr, "ptolemy: interpreter entries %llu, instructions %llu; opened by (op/xo×n):",
                (unsigned long long)entries, (unsigned long long)c->icount);
        unsigned top[32];
        int ntop = 0;
        for (int k = 0; k < 32; k++) {
            unsigned b = 0;
            for (unsigned i = 1; i < sizeof st_root / sizeof *st_root; i++)
                if (st_root[i] > st_root[b])
                    b = i;
            if (!st_root[b])
                break;
            if (b >> 11 == 64)
                fprintf(stderr, " %s %u×%llu", b & 1024 ? "mtspr" : "mfspr", b & 1023, (unsigned long long)st_root[b]);
            else if (b >> 11 == 4)
                fprintf(stderr, " 4/%#x×%llu", b & 2047, (unsigned long long)st_root[b]);
            else
                fprintf(stderr, " %u/%u×%llu", b >> 11, b & 2047, (unsigned long long)st_root[b]);
            top[k] = b;
            st_root[b] = 0;
            ntop = k + 1;
        }
        fputc('\n', stderr);
        for (int k = 0; k < ntop; k++) { // where each comes from: pc, word, mode, count
            if (top[k] >> 11 == 64)
                fprintf(stderr, "ptolemy:   root %s %u at:", top[k] & 1024 ? "mtspr" : "mfspr", top[k] & 1023);
            else
                fprintf(stderr,
                        top[k] >> 11 == 4 ? "ptolemy:   root %u/%#x at:" : "ptolemy:   root %u/%u at:", top[k] >> 11,
                        top[k] & 2047);
            for (int t = 0; t < 4; t++) {
                int m = -1;
                for (int h = 0; h < 4096; h++)
                    if (st_rpc[h].n && st_rpc[h].key == top[k] && (m < 0 || st_rpc[h].n > st_rpc[m].n))
                        m = h;
                if (m < 0)
                    break;
                fprintf(stderr, " %08x:%08x %s%s%s×%llu", st_rpc[m].pc, st_rpc[m].word, st_rpc[m].mode & 4 ? "U" : "S",
                        st_rpc[m].mode & 2 ? "I" : "-", st_rpc[m].mode & 1 ? "D" : "-",
                        (unsigned long long)st_rpc[m].n);
                st_rpc[m].n = 0;
            }
            fputc('\n', stderr);
            int shown = 0;
            for (; shown < 4; shown++) { // PT_STATS: the root's most frequent sets of signs (why_before)
                int m = -1;
                for (int h = 0; h < 1024; h++)
                    if (st_why[h].n && st_why[h].key == top[k] && (m < 0 || st_why[h].n > st_why[m].n))
                        m = h;
                if (m < 0)
                    break;
                fprintf(stderr, "%s ×%llu:", shown ? ";" : "ptolemy:     why", (unsigned long long)st_why[m].n);
                if (!st_why[m].why)
                    fprintf(stderr, " no sign (the JIT's form left at run time)");
                for (int b = 0, any = 0; b < WHY_SIGNS; b++)
                    if (st_why[m].why >> b & 1)
                        fprintf(stderr, "%s %s", any++ ? "," : "", why_name[b]);
                st_why[m].n = 0;
            }
            if (shown)
                fputc('\n', stderr);
        }
    }
#ifdef __linux__
    if (prof) {
        struct itimerval it = {0};
        setitimer(ITIMER_PROF, &it, 0);
        prof_report(c);
    }
#endif
    if (env_on("PT_STATS") && c->sys != 2)
        fprintf(stderr, "ptolemy: blocks %llu, exits: link %llu lookup %llu sc %llu interp %llu\n",
                (unsigned long long)st_blocks, (unsigned long long)st_exit[1], (unsigned long long)st_exit[2],
                (unsigned long long)st_exit[3], (unsigned long long)st_exit[4]);
    if (env_on("PT_STATS") && c->sys != 2)
        for (int i = 0; i < 64 * 1024; i++)
            if (st_interp_op[i] > 1000)
                fprintf(stderr, "  to interpreter: op %d/%d x%llu\n", i >> 10, i & 1023,
                        (unsigned long long)st_interp_op[i]);
}
