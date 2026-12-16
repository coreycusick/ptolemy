// SPDX-License-Identifier: GPL-2.0-or-later
// The machine without Hypervisor.framework: hvf.c's pt_hv_* for src/firmware.c, over the software MMU (softmmu.c).
// JIT code runs on the CPU's own thread as ordinary code; guest data goes through softmmu.c's TLBs.
//
// The board's mappings (pt_hv_map: RAM, ROM, VRAM and the Voodoo's views) are kept here as regions with a protection per
// 16 KiB granule (pt_hv_protect, as HVF's stage 2). softmmu.c finds the host page of a physical address through them;
// an access the protection refuses goes to the board's guard (env_guard), as a stage-2 fault did, then to the devices.
// A change of a mapping or of its protection takes its pages out of every TLB (sm_invalidate_host), from any thread.
// The guest's clock: the host's counter (mach_absolute_time) less the pauses the board asks for (pt_hv_vtimer_shift).
// One CPU: a Dual G4 (PT_CPUS=2) needs the per-thread state of softmmu.c first.
#include "ppc.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef __APPLE__
#include <mach/mach_time.h>
#else
#include <time.h>
#endif

extern uint8_t *(*sm_region_host)(CPU *c, uint32_t ra, int st, int *guarded);
void sm_lock(void);
void sm_unlock(void);
void sm_invalidate_host(const void *lo, const void *hi);

#define GRAN 0x4000u // HVF's stage-2 granule: the board protects in these
typedef struct {
    uint32_t base;
    uint64_t size;
    uint8_t *host;
    int ro;
    uint8_t *prot; // per granule: bit 0 read, bit 1 write
} Region;
static Region reg[16];
static int nreg;
static CPU *cpu0;

/* softmmu.c's lookup, with its lock: the host page of RA for a load or a store, or NULL (*guarded: mapped, but the
 * protection refuses this access). */
static uint8_t *region_host(CPU *c, uint32_t ra, int st, int *guarded) {
    (void)c;
    for (int i = 0; i < nreg; i++) {
        Region *r = &reg[i];
        if (ra < r->base || (uint64_t)ra - r->base >= r->size)
            continue;
        uint32_t off = ra - r->base;
        unsigned need = st ? 2 : 1;
        if ((st && r->ro) || !(r->prot[off / GRAN] & need)) {
            *guarded = 1;
            return NULL;
        }
        return r->host + (off & ~0xFFFu);
    }
    return NULL; // a device
}

CPU *pt_hv_init(int sys) {
    (void)sys; // the machine: DR=1 data through the TLBs, always
    CPU *c = aligned_alloc(64, (sizeof(CPU) + 63) & ~(size_t)63);
    if (!c) {
        perror("CPU");
        exit(1);
    }
    memset(c, 0, sizeof *c);
    cpu0 = c;
    sm_region_host = region_host;
    sm_attach(c);
    return c;
}
CPU *pt_hv_add_cpu(void) {
    fprintf(stderr, "ptolemy: the software-MMU engine runs one CPU (PT_CPUS=2 needs HVF for now)\n");
    exit(2);
}
void pt_hv_cpu_thread(int n) {
    (void)n;
}
void pt_hv_map(void *host, uint32_t base, uint64_t size, int ro) {
    sm_lock();
    if (nreg == 16) {
        fprintf(stderr, "ptolemy: more than 16 guest mappings\n");
        exit(3);
    }
    Region *r = &reg[nreg];
    r->prot = malloc((size_t)((size + GRAN - 1) / GRAN));
    if (!r->prot) {
        perror("mapping");
        exit(1);
    }
    memset(r->prot, ro ? 1 : 3, (size_t)((size + GRAN - 1) / GRAN));
    r->base = base;
    r->size = size;
    r->host = host;
    r->ro = ro;
    nreg++;
    sm_unlock();
}
void pt_hv_unmap(uint32_t base, uint64_t size) {
    (void)size;
    sm_lock();
    for (int i = 0; i < nreg; i++)
        if (reg[i].base == base) {
            sm_invalidate_host(reg[i].host, reg[i].host + reg[i].size);
            free(reg[i].prot);
            reg[i] = reg[--nreg];
            break;
        }
    sm_unlock();
}
int pt_hv_protect(uint64_t ipa, uint64_t size, unsigned prot) {
    int ok = -1;
    sm_lock();
    for (int i = 0; i < nreg; i++) {
        Region *r = &reg[i];
        if (ipa < r->base || ipa + size > r->base + r->size)
            continue;
        uint64_t off = ipa - r->base;
        for (uint64_t g = off / GRAN; g < (off + size + GRAN - 1) / GRAN; g++)
            r->prot[g] = (uint8_t)(prot & 3);
        sm_invalidate_host(r->host + (off & ~(uint64_t)(GRAN - 1)), r->host + off + size);
        ok = 0;
        break;
    }
    sm_unlock();
    return ok;
}

/* The guest's counter: the host's, less the pauses (in host ticks). */
static _Atomic uint64_t shift;
static uint64_t host_ticks(void) {
#ifdef __APPLE__
    return mach_absolute_time();
#else
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (uint64_t)t.tv_sec * 1000000000ull + (uint64_t)t.tv_nsec;
#endif
}
void pt_hv_vtimer_shift(uint64_t ns) {
#ifdef __APPLE__
    mach_timebase_info_data_t t;
    mach_timebase_info(&t);
    shift += (uint64_t)((unsigned __int128)ns * t.denom / t.numer);
#else
    shift += ns;
#endif
}
uint64_t pt_hv_cntvct(void) {
    return host_ticks() - shift;
}
uint32_t pt_hv_mmio_ppc(uint32_t *lr) { // development (the board's Voodoo traces): not known here
    if (lr)
        *lr = 0;
    return 0;
}
void pt_hv_stats(void) {
    if (cpu0)
        sm_stats(cpu0);
}
