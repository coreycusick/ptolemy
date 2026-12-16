// SPDX-License-Identifier: GPL-2.0-or-later
// Software MMU for JIT code (PT_SOFTMMU): the environment side of jit.c's software TLB.
//
// Without a hypervisor (no HVF on iOS) and with 16 KiB host pages (no 4 KiB host mappings of guest pages, as the
// Linux stand's EA windows make), guest data accesses go through a TLB that JIT code looks up itself (jit.c sm_base).
// Tables of 2^jit_sm_bits entries {read tag, write tag, addend}: one for real mode (DR=0), and for DR=1 one pair
// (PR=0, PR=1) per SR configuration in NSLOT slots, as hvf.c keeps ARM tables per configuration: XNU reloads the
// segment registers on every exception from user mode and back, and a configuration seen before comes back by its
// tables alone.
//
// A miss calls jit.c's miss stub, which saves the JIT's registers and calls sm_miss(): an ordinary RAM page is filled
// and the access goes on; a device access is done there and the access pointed at a scratch page. Anything else - a device, ROM written, guarded memory, an access across a page, a page that
// does not translate - gets the poison base: the access faults in a 4 GiB PROT_NONE reservation, and the handler here
// asks the board's guard (env_guard: guarded VRAM, the Voodoo's view) and retries, emulates the access through the
// devices and skips it, or delivers the DSI as the stand's window handler does (jit_restore, ppc_mmu_fault, the JIT's
// fault exit). PT_SM_STUB=0: every miss through the fault (as at first).
//
// Physical memory: the board's mappings when it has some (sm_region_host: nohv.c's pt_hv_map regions, with their
// protection), else c->preg. The tables follow the JIT's hooks: jit_dmap (mode change; flush), jit_dsr (SRs),
// jit_dtlbie (tlbie); and sm_invalidate_host when a mapping or its protection changes (any thread).
#define _GNU_SOURCE
#include "ppc.h"
#include <signal.h>
#include <stdatomic.h>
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
extern uint64_t (*jit_sm_miss)(CPU *c, uint32_t ea, uint32_t info, const uint8_t *frame);

typedef struct {
    uint32_t rtag, wtag;
    uint64_t addend;
} SmEntry; // 16 bytes: jit.c indexes the table with lsl #4 and reads the tags at 0/4, the addend at 8

enum {
    NSLOT = 8
};
typedef struct {
    CPU *c;
    SmEntry *real;
    struct {
        uint32_t sr[16];
        uint64_t used; // LRU tick; 0: free
        int stale; // flushed while free: cleared when taken again
        SmEntry *t[2]; // DR=1 PR=0, PR=1
    } slot[NSLOT];
    int cur;
    uint64_t tick;
    unsigned long fill, stub, dev, emul, guard, dsi, flush, slot_hit, slot_miss;
    _Alignas(16) uint8_t scratch[0x1000 + 32]; // a device access through the stub: the load's bytes, the store's sink
} Sm;
static Sm sms[2];
static int nsm;
static uint8_t *poison;
#define POISON_SIZE ((1ull << 32) + 0x10000)
uint8_t *(*sm_region_host)(CPU *c, uint32_t ra, int st, int *guarded);

/* The tables, the slots and the mappings change on the CPU's thread and on others (pt_hv_protect from a device
 * thread): one spin lock, never held across a call into the board (env_guard, env_mmio). */
static atomic_flag lk = ATOMIC_FLAG_INIT;
void sm_lock(void) {
    while (atomic_flag_test_and_set_explicit(&lk, memory_order_acquire))
        ;
}
void sm_unlock(void) {
    atomic_flag_clear_explicit(&lk, memory_order_release);
}

static Sm *sm_of(CPU *c) {
    for (int i = 0; i < nsm; i++)
        if (sms[i].c == c)
            return &sms[i];
    return NULL;
}
static unsigned sm_n(void) {
    return 1u << jit_sm_bits;
}
static SmEntry sm_empty(uint32_t i) { // an entry no EA indexing it can match: the tag of a page with another index
    return (SmEntry){(i ^ 1) << 12, (i ^ 1) << 12, 0};
}
static void sm_clear(SmEntry *t) {
    unsigned n = sm_n();
    for (unsigned i = 0; i < n; i++)
        t[i] = sm_empty(i);
}
static SmEntry *sm_table(Sm *s, CPU *c) { // the table of the current mode
    if (!(c->msr & MSR_DR))
        return s->real;
    return s->slot[s->cur].t[!!(c->msr & MSR_PR)];
}
/* The tables of the three modes for JIT code that changes the mode itself (rfi, sc, mtmsr: jit.c jump_dyn loads x28
 * from ttbr[DR ? 1 + PR : 0], where the VM keeps its TTBR0 values), and vbase for the dispatcher's next entry. */
static void sm_publish(Sm *s, CPU *c) {
    c->ttbr[0] = (uint64_t)(uintptr_t)s->real;
    c->ttbr[1] = (uint64_t)(uintptr_t)s->slot[s->cur].t[0];
    c->ttbr[2] = (uint64_t)(uintptr_t)s->slot[s->cur].t[1];
    c->vbase = (uint8_t *)sm_table(s, c);
}
static SmEntry *sm_alloc(void) { // the poison base at -8 (jit.c: ldur x24, [x28, #-8]), entries from 0
    size_t sz = 16 + (size_t)sm_n() * sizeof(SmEntry);
    uint8_t *m = mmap(0, sz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (m == MAP_FAILED) {
        perror("softmmu: TLB");
        exit(1);
    }
    memcpy(m + 8, &poison, 8);
    SmEntry *t = (SmEntry *)(m + 16);
    sm_clear(t);
    return t;
}

// --- hooks of the JIT -----------------------------------------------------------------------------------------------
/* Every DR=1 table (BATs, SDR1, a full tlbie): the current SRs take slot 0, cleared now; the others are cleared when
 * taken again - Mac OS 9's nanokernel changes BATs thousands of times a second. The real-mode table stays: EA = RA, and
 * a change of the mappings under it comes through sm_invalidate_host. */
static void sm_flush_locked(Sm *s, CPU *c) {
    for (int i = 0; i < NSLOT; i++) {
        s->slot[i].stale |= s->slot[i].used != 0;
        s->slot[i].used = 0;
    }
    s->cur = 0;
    if (s->slot[0].stale) {
        sm_clear(s->slot[0].t[0]);
        sm_clear(s->slot[0].t[1]);
        s->slot[0].stale = 0;
    }
    memcpy(s->slot[0].sr, c->sr, sizeof c->sr);
    s->slot[0].used = ++s->tick;
    s->flush++;
}
static void sm_dmap(CPU *c, int flush) {
    Sm *s = sm_of(c);
    sm_lock();
    if (flush)
        sm_flush_locked(s, c);
    sm_publish(s, c);
    sm_unlock();
}
static void sm_dsr(CPU *c) { // SRs changed: the slot of their values, or the least recently used one cleared for them
    Sm *s = sm_of(c);
    sm_lock();
    int f = -1;
    for (int i = 0; i < NSLOT && f < 0; i++)
        if (s->slot[i].used && !memcmp(s->slot[i].sr, c->sr, sizeof c->sr))
            f = i;
    if (f >= 0)
        s->slot_hit++;
    else {
        s->slot_miss++;
        f = 0;
        for (int i = 1; i < NSLOT; i++)
            if (s->slot[i].used < s->slot[f].used)
                f = i;
        if (s->slot[f].used || s->slot[f].stale) {
            sm_clear(s->slot[f].t[0]);
            sm_clear(s->slot[f].t[1]);
            s->slot[f].stale = 0;
        }
        memcpy(s->slot[f].sr, c->sr, sizeof c->sr);
    }
    s->slot[f].used = ++s->tick;
    s->cur = f;
    sm_publish(s, c);
    sm_unlock();
}
static void drop(SmEntry *t, uint32_t pg) {
    uint32_t ix = pg >> 12 & (sm_n() - 1);
    if (t[ix].rtag == pg || t[ix].wtag == pg)
        t[ix] = sm_empty(ix);
}
static void sm_dtlbie(CPU *c, const uint32_t *ea, int n) { // tlbie ignores the segment: its page in every segment
    Sm *s = sm_of(c);
    sm_lock();
    if (n < 0) {
        sm_flush_locked(s, c);
        sm_publish(s, c);
    } else
        for (int i = 0; i < n; i++)
            for (uint32_t seg = 0; seg < 16; seg++)
                for (int k = 0; k < NSLOT; k++)
                    if (s->slot[k].used) {
                        drop(s->slot[k].t[0], seg << 28 | (ea[i] & 0x0ffff000u));
                        drop(s->slot[k].t[1], seg << 28 | (ea[i] & 0x0ffff000u));
                    }
    sm_unlock();
}
static void inval_host(SmEntry *t, uintptr_t lo, uintptr_t hi) {
    unsigned n = sm_n();
    for (unsigned i = 0; i < n; i++)
        if ((t[i].rtag >> 12 & (n - 1)) == i) { // valid
            uintptr_t h = (uintptr_t)(t[i].addend + t[i].rtag);
            if (h >= lo && h < hi)
                t[i] = sm_empty(i);
        }
}
/* Host memory [lo, hi) was unmapped or its protection changed: no table may keep a page of it. Called with the lock. */
void sm_invalidate_host(const void *lo, const void *hi) {
    for (int k = 0; k < nsm; k++) {
        Sm *s = &sms[k];
        inval_host(s->real, (uintptr_t)lo, (uintptr_t)hi);
        for (int i = 0; i < NSLOT; i++)
            if (s->slot[i].used) {
                inval_host(s->slot[i].t[0], (uintptr_t)lo, (uintptr_t)hi);
                inval_host(s->slot[i].t[1], (uintptr_t)lo, (uintptr_t)hi);
            }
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
/* The host page of RA's page for an access (st: a store), or NULL: a device, ROM written, or (*guarded) a mapping whose
 * protection refuses it. The stand's user mode has no physical regions: memory at mem. With the lock. */
static uint8_t *sm_host(CPU *c, uint32_t ra, int st, int *guarded) {
    *guarded = 0;
    if (sm_region_host)
        return sm_region_host(c, ra & ~0xFFFu, st, guarded);
    if (!c->npreg)
        return c->mem + (ra & ~0xFFFu);
    return pmem_at(c, ra & ~0xFFFu, 0x1000, st);
}
/* Fills the current table's entry for EA's page with host page h (writable too if wr). Returns the addend. With the
 * lock. */
static uint64_t sm_fill(Sm *s, CPU *c, uint32_t ea, uint32_t ra, uint8_t *h, int wr) {
    uint32_t pg = ea & ~0xFFFu, ix = pg >> 12 & (sm_n() - 1);
    SmEntry *e = &sm_table(s, c)[ix];
    uint64_t add = (uint64_t)(uintptr_t)h - pg;
    int g;
    if (e->addend != add || (e->rtag != pg && e->wtag != pg)) // another page here: both tags go
        *e = sm_empty(ix), e->addend = add;
    e->rtag = pg;
    if (wr && sm_host(c, ra, 1, &g) == h)
        e->wtag = pg;
    s->fill++;
    return add;
}
/* A register in the miss stub's frame (jit.c sm_stub_emit): x0-x30 (31: zeroes), q0-q31. */
static const uint8_t *frame_x(const uint8_t *f, unsigned r) {
    static const uint8_t zero[16];
    return r == 31 ? zero : r == 30 ? f + 512 : f + 752 - 16 * (r / 2) + 8 * (r & 1);
}
static const uint8_t *frame_q(const uint8_t *f, unsigned n) {
    return f + 480 - 32 * (n / 2) + 16 * (n & 1);
}
/* The JIT's miss stub (jit.c): EA, info = store | size << 1 | v << 8 | v known << 14 (v: the register a store's bytes
 * are in, 32 + n for vector register n), the stub's frame. Returns the addend for the access:
 *   - of the page, filled now (RAM);
 *   - of the scratch page, after doing a device access here: a load reads the device's bytes from it, a store (from v)
 *     writes into it harmlessly - the access then runs as usual, no fault;
 *   - or the poison base: the access faults and on_fault does the rest (guarded memory, ROM written, an access across
 *     a page, a DSI, a store whose bytes are not known here).
 * Nothing guest-visible happens before the access but the PTE's R/C bits, which it sets anyway, and the device access
 * itself, which it is. */
static uint64_t sm_miss(CPU *c, uint32_t ea, uint32_t info, const uint8_t *frame) {
    Sm *s = &sms[0]; // ponytail: one CPU (sm_of when two run on this path)
    int sz = (int)(info >> 1 & 63), st = info & 1, wr, g;
    uint32_t ra;
    if ((ea & 0xFFF) + (uint32_t)sz > 0x1000 || sm_xlate(c, ea, st, &ra, &wr))
        return (uint64_t)(uintptr_t)poison;
    sm_lock();
    uint8_t *h = sm_host(c, ra, st, &g);
    if (!h && !g && c->env_mmio && sz <= 16 && (!st || info >> 14 & 1)) { // a device
        sm_unlock();
        uint8_t *b = s->scratch + (ea & 0xFFF);
        if (st) {
            unsigned v = info >> 8 & 63;
            memcpy(b, v >= 32 ? frame_q(frame, v - 32) : frame_x(frame, v), (size_t)sz); // STR's bytes: memory order
        }
        for (int k = 0; k < sz; k += 8) // 16 bytes as two 8-byte accesses, as hvf.c does
            c->env_mmio(c, ra + (uint32_t)k, b + k, sz - k < 8 ? sz - k : 8, st);
        jit_mmio_n++;
        s->dev++;
        return (uint64_t)(uintptr_t)s->scratch - (ea & ~0xFFFu);
    }
    if (!h || (st && !wr)) {
        sm_unlock();
        return (uint64_t)(uintptr_t)poison;
    }
    uint64_t add = sm_fill(s, c, ea, ra, h, wr);
    s->stub++;
    sm_unlock();
    return add;
}
static void sm_phys(CPU *c, uint32_t ra, uint8_t *b, int n, int st) { // as mmu.c phys(): memory, else a device
    int g;
    sm_lock();
    uint8_t *h = sm_host(c, ra, st, &g);
    sm_unlock();
    if (h) {
        if (st)
            memcpy(h + (ra & 0xFFF), b, n);
        else
            memcpy(b, h + (ra & 0xFFF), n);
    } else if (c->env_mmio) {
        c->env_mmio(c, ra, b, n, st);
        jit_mmio_n++;
    } else if (!st)
        memset(b, 0xff, n);
}

// --- the host's signal frame ----------------------------------------------------------------------------------------
#ifdef __APPLE__
#define UC_X(uc, n)                                                                                                   \
    ((n) < 29 ? &(uc)->uc_mcontext->__ss.__x[n] : (n) == 29 ? &(uc)->uc_mcontext->__ss.__fp : &(uc)->uc_mcontext->__ss.__lr)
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

/* The access done here, through the MMU (both pages checked first: a store is never partial), then the instruction
 * skipped. 0, or the DSI reason with *fea the EA that failed. */
static uint32_t emulate(CPU *c, ucontext_t *uc, Acc *a, uint32_t ea, uint32_t *fea) {
    uint32_t ra;
    int wr;
    uint32_t last = ea + (uint32_t)a->n - 1;
    uint32_t why = sm_xlate(c, ea, a->st, &ra, &wr);
    *fea = ea;
    if (!why && (last ^ ea) >> 12) // the second page, at its start (DAR as the interpreter's mmu.c acc() gives it)
        *fea = last & ~0xFFFu, why = sm_xlate(c, last & ~0xFFFu, a->st, &ra, &wr);
    if (why)
        return why;
    if (a->cas) {
        fprintf(stderr, "softmmu: stwcx. to a device or across pages at %08x (unsupported)\n", ea);
        abort();
    }
    uint8_t b[16];
    if (a->st) {
        if (a->simd)
            memcpy(b, uc_v(uc, (unsigned)a->rt), (size_t)a->n);
        else {
            uint64_t v = xr(uc, (unsigned)a->rt);
            memcpy(b, &v, (size_t)a->n); // the bytes as STR stores them (little-endian host): memory order
        }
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
    Sm *s = nsm ? &sms[0] : NULL; // ponytail: the faulting thread's CPU when two run on this path
    CPU *c = s ? s->c : NULL;
    Acc a;
    if (!s || fa < poison || fa >= poison + POISON_SIZE || !decode(*(uint32_t *)UC_PC(uc), uc, &a)) {
        struct sigaction *o = sig == SIGBUS ? &old_bus : &old_segv; // not ours: as before
        sigaction(sig, o, NULL);
        return;
    }
    uint32_t ea = (uint32_t)(a.addr - (uint64_t)(uintptr_t)poison), ra;
    int wr, g = 0;
    if ((ea & 0xFFF) + (uint32_t)a.n <= 0x1000) {
        uint32_t why = sm_xlate(c, ea, a.st, &ra, &wr);
        if (why) {
            dsi(c, s, uc, ea, a.st, why);
            return;
        }
        sm_lock();
        uint8_t *h = sm_host(c, ra, a.st, &g);
        if (h && (!a.st || wr)) { // memory (PT_SM_STUB=0, or it changed since the stub): fill, run the access again
            uint64_t add = sm_fill(s, c, ea, ra, h, wr);
            sm_unlock();
            *UC_X(uc, a.rn) += add - (uint64_t)(uintptr_t)poison;
            return;
        }
        sm_unlock();
        if (g && c->env_guard) { // guarded memory: the board opens it (1: run the access again) or emulates it (0)
            s->guard++;
            int r = c->env_guard(c, ra, ea, a.st, UC_PC(uc), *(uint32_t *)UC_PC(uc));
            if (r > 0)
                return;
            if (r < 0) {
                fprintf(stderr, "softmmu: guarded access failed at RA %08x (EA %08x)\n", ra, ea);
                abort();
            }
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
    if (nsm == 1) {
        fprintf(stderr, "softmmu: one CPU only\n");
        exit(2);
    }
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
    s->real = sm_alloc();
    for (int i = 0; i < NSLOT; i++) {
        s->slot[i].t[0] = sm_alloc();
        s->slot[i].t[1] = sm_alloc();
    }
    memcpy(s->slot[0].sr, c->sr, sizeof c->sr);
    s->slot[0].used = ++s->tick;
    jit_softmmu = 1;
    const char *stub = getenv("PT_SM_STUB");
    jit_sm_miss = stub && *stub == '0' ? NULL : sm_miss;
    jit_dmap = sm_dmap;
    jit_dsr = sm_dsr;
    jit_dtlbie = sm_dtlbie;
    sm_publish(s, c);
}
void sm_stats(CPU *c) {
    Sm *s = sm_of(c);
    if (!s)
        return;
    fprintf(stderr,
            "softmmu: %u entries per table; fills %lu (by the stub %lu), devices by the stub %lu, emulated %lu, guarded %lu, "
            "DSI %lu, flushes %lu; SR configurations reused %lu, new %lu; at pc %08x msr %08x (the last exit's)\n",
            sm_n(), s->fill, s->stub, s->dev, s->emul, s->guard, s->dsi, s->flush, s->slot_hit, s->slot_miss, c->pc,
            c->msr);
    s->fill = s->stub = s->dev = s->emul = s->guard = s->dsi = s->slot_hit = s->slot_miss = 0;
}
