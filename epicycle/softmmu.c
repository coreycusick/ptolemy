// SPDX-License-Identifier: GPL-2.0-or-later
// Software MMU for JIT code (PT_SOFTMMU): the environment side of jit.c's software TLB.
//
// Without a hypervisor (no HVF on iOS) and with 16 KiB host pages (no 4 KiB host mappings of guest pages, as the
// Linux stand's EA windows make), guest data accesses go through a TLB that JIT code looks up itself (jit.c sm_base):
// one table per mode - real (DR=0), DR=1 PR=0, DR=1 PR=1 - of 2^jit_sm_bits entries {read tag, write tag, addend}.
// A miss leaves the poison base in the access's base register: the access faults in a 4 GiB PROT_NONE reservation,
// and the handler here
//   - fills the entry from pt_xlate (a write tag only when the page may be written: protection and C set) and resumes
//     the same instruction with its base register moved from the poison onto the page,
//   - emulates the access when it is a device, ROM written, or an access across a page boundary, and skips it,
//   - or delivers the DSI as the stand's window handler does (jit_restore, ppc_mmu_fault, the JIT's fault exit).
// The TLB follows the JIT's hooks: jit_dmap (mode change; flush), jit_dsr (SRs), jit_dtlbie (tlbie).
#define _GNU_SOURCE
#include "ppc.h"
#include <signal.h>
#include <stdio.h>
#include <sys/mman.h>
#ifdef __linux__
#include <asm/sigcontext.h>
#include <ucontext.h>
#else
#include <sys/ucontext.h>
#endif

extern int jit_softmmu;
extern unsigned jit_sm_bits;
extern unsigned long jit_mmio_n;

typedef struct {
    uint32_t rtag, wtag;
    uint64_t addend;
} SmEntry; // 16 bytes: jit.c indexes the table with lsl #4 and reads the tags at 0/4, the addend at 8

typedef struct {
    CPU *c;
    uint8_t *mem[3]; // each table: the poison base at -8 (jit.c: ldur x24, [x28, #-8]), entries from 0
    SmEntry *t[3];
    unsigned long fill, emul, dsi, flush;
} Sm;
static Sm sms[2];
static int nsm;
static uint8_t *poison;
#define POISON_SIZE ((1ull << 32) + 0x10000)

static Sm *sm_of(CPU *c) {
    for (int i = 0; i < nsm; i++)
        if (sms[i].c == c)
            return &sms[i];
    return NULL;
}
static unsigned sm_n(void) {
    return 1u << jit_sm_bits;
}
/* An entry that no EA indexing it can match: the tag of a page whose index is not the entry's (jit.c's comparison). */
static void sm_clear(SmEntry *t) {
    unsigned n = sm_n();
    for (unsigned i = 0; i < n; i++)
        t[i] = (SmEntry){(i ^ 1) << 12, (i ^ 1) << 12, 0};
}
static int sm_mode(CPU *c) {
    return c->msr & MSR_DR ? 1 + !!(c->msr & MSR_PR) : 0;
}

// --- hooks of the JIT -----------------------------------------------------------------------------------------------
static void sm_dmap(CPU *c, int flush) {
    Sm *s = sm_of(c);
    if (flush) {
        for (int k = 0; k < 3; k++)
            sm_clear(s->t[k]);
        s->flush++;
    }
    c->vbase = (uint8_t *)s->t[sm_mode(c)];
}
static void sm_dsr(CPU *c) { // SRs changed: the DR tables translate through them
    Sm *s = sm_of(c);
    sm_clear(s->t[1]);
    sm_clear(s->t[2]);
    s->flush++;
}
static void sm_dtlbie(CPU *c, const uint32_t *ea, int n) { // tlbie ignores the segment: its page in every segment
    Sm *s = sm_of(c);
    if (n < 0) {
        sm_dsr(c);
        return;
    }
    unsigned mask = sm_n() - 1;
    for (int i = 0; i < n; i++)
        for (uint32_t seg = 0; seg < 16; seg++) {
            uint32_t pg = seg << 28 | (ea[i] & 0x0ffff000u), ix = pg >> 12 & mask;
            for (int k = 1; k < 3; k++)
                if (s->t[k][ix].rtag == pg || s->t[k][ix].wtag == pg)
                    s->t[k][ix] = (SmEntry){(ix ^ 1) << 12, (ix ^ 1) << 12, 0};
        }
}

// --- translation ---------------------------------------------------------------------------------------------------
/* EA -> RA for the current mode; 0 or the reason (pt_xlate's). *wr: the page may be written through the TLB. */
static uint32_t sm_xlate(CPU *c, uint32_t ea, int st, uint32_t *ra, int *wr) {
    if (!(c->msr & MSR_DR)) {
        *ra = ea;
        *wr = 1;
        return 0;
    }
    return pt_xlate(c, ea, st, !!(c->msr & MSR_PR), ra, wr);
}
/* The host page of RA's page, or NULL (a device). The stand's user mode has no physical regions: memory at mem. */
static uint8_t *sm_host(CPU *c, uint32_t ra, int st) {
    if (!c->npreg)
        return c->mem + (ra & ~0xFFFu);
    return pmem_at(c, ra & ~0xFFFu, 0x1000, st);
}
static void sm_phys(CPU *c, uint32_t ra, uint8_t *b, int n, int st) { // as mmu.c phys(): RAM/ROM, else a device
    uint8_t *p = c->npreg ? pmem_at(c, ra, (uint32_t)n, st) : c->mem + ra;
    if (p) {
        if (st)
            memcpy(p, b, n);
        else
            memcpy(b, p, n);
    } else if (c->env_mmio) {
        c->env_mmio(c, ra, b, n, st);
        jit_mmio_n++;
    } else if (!st)
        memset(b, 0xff, n);
}

// --- the host's signal frame ----------------------------------------------------------------------------------------
#ifdef __APPLE__
#define UC_X(uc, n) ((n) < 29 ? &(uc)->uc_mcontext->__ss.__x[n] : (n) == 29 ? &(uc)->uc_mcontext->__ss.__fp : &(uc)->uc_mcontext->__ss.__lr)
#define UC_PC(uc) ((uc)->uc_mcontext->__ss.__pc)
static void *uc_v(ucontext_t *uc, unsigned n) {
    return &uc->uc_mcontext->__ns.__v[n];
}
#else
#define UC_X(uc, n) (&(uc)->uc_mcontext.regs[n])
#define UC_PC(uc) ((uc)->uc_mcontext.pc)
static void *uc_v(ucontext_t *uc, unsigned n) { // its FPSIMD record in __reserved
    for (size_t o = 0; o + 8 <= sizeof uc->uc_mcontext.__reserved;) {
        struct _aarch64_ctx *h = (void *)(uc->uc_mcontext.__reserved + o);
        if (!h->magic || !h->size)
            break;
        if (h->magic == FPSIMD_MAGIC)
            return &((struct fpsimd_context *)h)->vregs[n];
        o += h->size;
    }
    return NULL;
}
#endif
static uint64_t xr(ucontext_t *uc, unsigned n) {
    return n == 31 ? 0 : (uint64_t)*UC_X(uc, n);
}
static void simd_get(void *ctx, unsigned n, uint8_t q[16]) { // for jit_restore_vr
    void *v = uc_v(ctx, n);
    if (v)
        memcpy(q, v, 16);
    else
        memset(q, 0, 16);
}

/* The faulting instruction: one of the forms jit.c emits for guest memory - LDR/STR (GPR, 1-8 bytes; SIMD: Q) with an
 * unsigned offset, a register (uxtw) or an unscaled offset, or CASAL (stwcx. with two CPUs). */
typedef struct {
    int n, st, simd, rt, rn, cas;
    uint64_t addr; // host address
} Acc;
static int decode(uint32_t in, ucontext_t *uc, Acc *a) {
    memset(a, 0, sizeof *a);
    a->rn = in >> 5 & 31;
    a->rt = in & 31;
    uint64_t base = a->rn == 31 ? 0 : xr(uc, (unsigned)a->rn);
    if ((in & 0x3FA07C00u) == 0x08A07C00u) { // cas: a word store at [xN]
        a->n = 4, a->st = 1, a->cas = 1, a->addr = base;
        return 1;
    }
    if ((in & 0x3A000000u) != 0x38000000u)
        return 0; // not a load/store register
    unsigned size = in >> 30, opc = in >> 22 & 3;
    a->simd = in >> 26 & 1;
    if (a->simd) {
        if (size == 0 && opc >= 2)
            a->n = 16, a->st = opc == 2;
        else if (opc < 2)
            a->n = 1 << size, a->st = opc == 0;
        else
            return 0;
    } else {
        if (opc > 1)
            return 0; // sign-extending loads: jit.c emits none for guest memory
        a->n = 1 << size, a->st = opc == 0;
    }
    unsigned scale = a->n == 16 ? 4 : size;
    if (in & 0x01000000u)
        a->addr = base + ((uint64_t)(in >> 10 & 0xFFF) << scale);
    else if ((in & 0x00200C00u) == 0x00200800u)
        a->addr = base + (uint32_t)xr(uc, in >> 16 & 31); // [xN, wM, uxtw]
    else if (!(in & 0x00200C00u))
        a->addr = base + (uint64_t)(int64_t)((int32_t)(in << 11) >> 23); // unscaled
    else
        return 0;
    return 1;
}

static void dsi(CPU *c, Sm *s, ucontext_t *uc, uint32_t ea, int st, uint32_t why) {
    uint64_t x[31];
    for (unsigned i = 0; i < 31; i++)
        x[i] = xr(uc, i);
    if (!jit_restore(c, x, UC_PC(uc))) {
        fprintf(stderr, "softmmu: DSI at EA %08x outside JIT code (host pc %llx)\n", ea,
                (unsigned long long)UC_PC(uc));
        abort();
    }
    jit_restore_vr(c, UC_PC(uc), simd_get, uc);
    ppc_mmu_fault(c, ea, st, why);
    c->jit_exit = JIT_FAULT;
    UC_PC(uc) = (uint64_t)jit_fault_exit; // back to the dispatcher through the common exit
    s->dsi++;
}

/* The access done here, byte by byte through the MMU (both pages checked first: a store is never partial), then the
 * instruction skipped. 0, or the DSI reason with *fea the EA that failed. */
static uint32_t emulate(CPU *c, ucontext_t *uc, Acc *a, uint32_t ea, uint32_t *fea) {
    uint32_t ra;
    int wr;
    uint32_t last = ea + (uint32_t)a->n - 1;
    uint32_t why = sm_xlate(c, ea, a->st, &ra, &wr);
    if (!why && (last ^ ea) >> 12) // the second page, at its start (DAR as the interpreter's mmu.c acc() gives it)
        ea = last & ~0xFFFu, why = sm_xlate(c, ea, a->st, &ra, &wr);
    if (why) {
        *fea = ea;
        return why;
    }
    ea = last - (uint32_t)a->n + 1;
    uint8_t b[16];
    if (a->st) {
        if (a->simd) {
            void *v = uc_v(uc, (unsigned)a->rt);
            memcpy(b, v, (size_t)a->n);
        } else {
            uint64_t v = a->cas ? xr(uc, (unsigned)(a->rt)) : xr(uc, (unsigned)a->rt);
            memcpy(b, &v, (size_t)a->n); // the bytes as STR stores them (little-endian host): memory order
        }
    }
    if (a->cas) { // casal ws, wt, [xn]: compare ws (rs, bits 16-20) with memory, store wt if equal; ws = old
        fprintf(stderr, "softmmu: stwcx. to a device or across pages at %08x (unsupported)\n", ea);
        abort();
    }
    for (int i = 0; i < a->n;) { // one piece per page
        uint32_t e = ea + (uint32_t)i;
        int k = (int)(0x1000 - (e & 0xFFF));
        if (k > a->n - i)
            k = a->n - i;
        sm_xlate(c, e, a->st, &ra, &wr);
        sm_phys(c, ra, b + i, k, a->st);
        i += k;
    }
    if (!a->st) {
        if (a->simd) {
            void *v = uc_v(uc, (unsigned)a->rt);
            memset(v, 0, 16);
            memcpy(v, b, (size_t)a->n);
        } else if (a->rt != 31) {
            uint64_t v = 0;
            memcpy(&v, b, (size_t)a->n);
            *UC_X(uc, a->rt) = v;
        }
    }
    UC_PC(uc) += 4;
    return 0;
}

static struct sigaction old_segv, old_bus;
static void on_fault(int sig, siginfo_t *si, void *uc_) {
    ucontext_t *uc = uc_;
    uint8_t *fa = si->si_addr;
    CPU *c = nsm ? sms[0].c : NULL;
    // ponytail: the CPU whose thread faulted (two CPUs) - per-thread state when SMP runs on this path
    Sm *s = c ? sm_of(c) : NULL;
    Acc a;
    if (!s || fa < poison || fa >= poison + POISON_SIZE || !decode(*(uint32_t *)UC_PC(uc), uc, &a)) {
        struct sigaction *o = sig == SIGBUS ? &old_bus : &old_segv; // not ours: as before
        sigaction(sig, o, NULL);
        return;
    }
    uint32_t ea = (uint32_t)(a.addr - (uint64_t)poison), ra;
    int wr;
    int cross = (ea & 0xFFF) + (uint32_t)a.n > 0x1000;
    if (!cross) {
        uint32_t why = sm_xlate(c, ea, a.st, &ra, &wr);
        if (why) {
            dsi(c, s, uc, ea, a.st, why);
            return;
        }
        uint8_t *h = sm_host(c, ra, a.st);
        if (h && (!a.st || wr)) { // RAM: fill and retry
            uint32_t pg = ea & ~0xFFFu, ix = pg >> 12 & (sm_n() - 1);
            SmEntry *e = &s->t[sm_mode(c)][ix];
            uint64_t add = (uint64_t)(uintptr_t)h - pg;
            if (e->addend != add || (e->rtag != pg && e->wtag != pg)) // another page here: both tags go
                *e = (SmEntry){(ix ^ 1) << 12, (ix ^ 1) << 12, add};
            e->rtag = pg;
            if (wr && sm_host(c, ra, 1))
                e->wtag = pg;
            *UC_X(uc, a.rn) += add - (uint64_t)(uintptr_t)poison;
            s->fill++;
            return;
        }
    }
    uint32_t fea;
    uint32_t why = emulate(c, uc, &a, ea, &fea);
    if (why) {
        dsi(c, s, uc, fea, a.st, why);
        return;
    }
    s->emul++;
}

/* Attaches the software MMU to CPU c (before jit_run): the poison reservation, the tables, the hooks. */
void sm_attach(CPU *c) {
    if (nsm == 2)
        abort();
    if (getenv("PT_SM_BITS"))
        jit_sm_bits = (unsigned)atoi(getenv("PT_SM_BITS"));
    if (jit_sm_bits < 8 || jit_sm_bits > 20)
        jit_sm_bits = 12;
    if (!poison) {
        poison = mmap(0, POISON_SIZE, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
        if (poison == MAP_FAILED) {
            perror("softmmu: poison reservation");
            exit(1);
        }
        struct sigaction sa = {0};
        sa.sa_sigaction = on_fault;
        sa.sa_flags = SA_SIGINFO | SA_NODEFER;
        sigaction(SIGSEGV, &sa, &old_segv);
        sigaction(SIGBUS, &sa, &old_bus);
    }
    Sm *s = &sms[nsm++];
    s->c = c;
    for (int k = 0; k < 3; k++) {
        size_t sz = 16 + (size_t)sm_n() * sizeof(SmEntry);
        s->mem[k] = mmap(0, sz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (s->mem[k] == MAP_FAILED) {
            perror("softmmu: TLB");
            exit(1);
        }
        s->t[k] = (SmEntry *)(s->mem[k] + 16);
        memcpy(s->mem[k] + 8, &poison, 8);
        sm_clear(s->t[k]);
    }
    jit_softmmu = 1;
    jit_dmap = sm_dmap;
    jit_dsr = sm_dsr;
    jit_dtlbie = sm_dtlbie;
    c->vbase = (uint8_t *)s->t[sm_mode(c)];
}
void sm_stats(CPU *c) {
    Sm *s = sm_of(c);
    if (s)
        fprintf(stderr, "softmmu: %u entries per mode; fills %lu, emulated %lu, DSI %lu, flushes %lu\n", sm_n(),
                s->fill, s->emul, s->dsi, s->flush);
}
