/* SPDX-License-Identifier: GPL-2.0-or-later
 * Standalone firmware/device integration harness. Optional disks are read-only. */
#include "platform.h"
#include "devices.h"
#include "camera_macos.h"
#include "nvram.h"
#include "pt_voodoo1.h"
#include "pt_vsa100_pair.h"
#include "pt_vsa100_gpu.h"
#include "board.h"
#include "pci_address.h"
#include "radeon.h"
#include "stand_window.h"
#include "ppc.h"
#include "pt_agent.h"
#include "net.h"
#include "net_user.h"
#include "web.h"
#include "pointer_mailbox.h"
#include "optics/frontend.h"
#include "pt_gpu_memory.h"
#include "pt_boot_mode.h"
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <poll.h>
#include <errno.h>
#include <signal.h>
#include <mach/mach_time.h>
#include <pthread/qos.h>
#include <mach-o/dyld.h>
#include <limits.h>
#include <spawn.h>
#include <strings.h>
#include <sys/wait.h>
extern char **environ;

#include "smp.h"
CPU *pt_hv_init(int);
CPU *pt_hv_add_cpu(void);
void pt_hv_cpu_thread(int);
void pt_hv_map(void *, uint32_t, uint64_t, int);
void pt_hv_stats(void);
void jit_prof_stall(uint64_t gap_ns);
void jit_prof_session(void);
void pt_hv_unmap(uint32_t, uint64_t);
int pt_hv_protect(uint64_t, uint64_t, unsigned);
uint64_t pt_hv_cntvct(void);
void pt_hv_vtimer_shift(uint64_t ns);
static PtClock clock_model;
/* The second G4 (PT_CPUS=2, machine()): its CPU structure, the event that ends its sleep, its decrementer (clock1; the
 * timebase is one, clock_model's). It stays in reset until the kernel pulses its line on KeyLargo (smp_gpio). CPU 0 keeps
 * the devices: only its interrupt check services them. Everything here is under the CPUs' lock (epicycle/smp.h). */
static CPU *cpu0, *cpu1;
static PtEvent wake1;
static PtClock clock1;
static _Atomic int cpu1_go, machine_stop, tb_want = 1;
static _Atomic uint64_t alarm1_ns = UINT64_MAX; /* its decrementer's deadline, host time: the ticker wakes it for that alone */
static int tb_on = 1;
static uint64_t tb_held; /* the timebase while KeyLargo holds it (tb_on = 0) */
static PtPic pic;
static PtFwCfg fw;
static PtEvent wake;
static PtEvent alarm_event;
static PtBus bus;
static uint64_t guest_ram_bytes = 2ull << 30; /* 2 GiB, the PowerBook5,8 maximum; --ram-mb sets another size */
static PtAgp agp;
static PtDevices peripherals;
/* Media change (the window's Media menu and drag and drop). A .iso/.cdr/.toast goes to the CD/DVD drive as it is, and
 * a raw image of a Mac disk becomes a read-only USB disk as it is (pt_block_media); any other image is attached by
 * hdiutil without mounting, read-only, and the guest gets the raw device as that disk; a .zip is first unpacked into
 * a fresh read-only HFS+ image. Nothing here opens an image for writing. Host work (hdiutil, opening) runs on the
 * caller's thread; the CPU owner only swaps the prepared backend, and the old one is closed and detached on its own
 * thread.
 * Experimental: a whole external disk, /dev/diskN, as that read-only disk. It is unmounted from the Mac and its raw
 * device opened for reading - by us where its permissions allow (an attached image), else by authopen, which asks
 * for an administrator's password and hands the open device back. When it leaves the guest the Mac mounts it again. */
typedef struct {
    PtBlock *block;
    char device[32], mount[32], folder[PATH_MAX];
} PtMedia; /* device: hdiutil attachment; mount: a disk to mount again; folder: zip scratch */
static _Atomic(PtMedia *) media_request[2]; /* [0] CD/DVD, [1] USB disk; a request without a block ejects */
static PtMedia *media_now[2]; /* CPU owner */
static int run_tool(const char *const argv[], char *out, size_t n) {
    char tmp[] = "/tmp/ptolemy-media-XXXXXX";
    int fd = out ? mkstemp(tmp) : -1, status = 0;
    pid_t pid;
    posix_spawn_file_actions_t a;
    if (out && fd < 0)
        return errno;
    if (fd >= 0)
        unlink(tmp);
    posix_spawn_file_actions_init(&a);
    if (fd >= 0)
        posix_spawn_file_actions_adddup2(&a, fd, 1);
    int e = posix_spawnp(&pid, argv[0], &a, NULL, (char *const *)argv, environ);
    posix_spawn_file_actions_destroy(&a);
    if (!e && waitpid(pid, &status, 0) < 0)
        e = errno;
    if (!e && (!WIFEXITED(status) || WEXITSTATUS(status)))
        e = EIO;
    if (fd >= 0) {
        if (!e) {
            ssize_t k = pread(fd, out, n - 1, 0);
            out[k > 0 ? k : 0] = 0;
        }
        close(fd);
    }
    return e;
}
static void media_release(PtMedia *m) { /* closing waits for in-flight reads: never on the CPU owner */
    if (!m)
        return;
    if (m->block)
        pt_block_close(m->block);
    if (m->device[0]) {
        const char *argv[] = {"hdiutil", "detach", "-quiet", m->device, NULL};
        for (int k = 0; k < 5 && run_tool(argv, NULL, 0); k++)
            sleep(1);
    }
    if (m->mount[0]) {
        const char *argv[] = {"diskutil", "quiet", "mountDisk", m->mount, NULL};
        (void)run_tool(argv, NULL, 0);
    }
    if (m->folder[0]) {
        const char *argv[] = {"rm", "-rf", m->folder, NULL};
        (void)run_tool(argv, NULL, 0);
    }
    free(m);
}
static void *media_release_thread(void *m) {
    media_release(m);
    return NULL;
}
static void media_release_later(PtMedia *m) {
    pthread_t t;
    if (m && !pthread_create(&t, NULL, media_release_thread, m))
        pthread_detach(t);
    else
        media_release(m);
}
/* The window's Media menu (and tests): inserts a disk image into a removable slot or ejects it; images that need it
 * are attached with hdiutil first. */
static int media_change(const char *path, int slot) {
    PtMedia *m = calloc(1, sizeof *m);
    if (!m)
        return ENOMEM;
    int e = 0;
    if (path) {
        const char *dot = strrchr(path, '.');
        char raw[PATH_MAX];
        snprintf(raw, sizeof raw, "%s", path);
        /* an .iso/.cdr that is not whole 2048-byte sectors (hdiutil's UDTO .cdr), or has a UDIF trailer, is a disk */
        int zip = dot && !strcasecmp(dot, ".zip"), handed = -1;
        int disk = !strncmp(path, "/dev/disk", 9) && path[9] && strlen(path) < sizeof m->mount &&
                   strspn(path + 9, "0123456789s") == strlen(path + 9);
        int kind = zip ? PT_MEDIA_ATTACH : disk ? PT_MEDIA_DISK : pt_block_media(path);
        slot = kind != PT_MEDIA_OPTICAL;
        if (disk) {
            char device[40];
            const char *unmount[] = {"diskutil", "quiet", "unmountDisk", path, NULL},
                       *authopen[] = {"/usr/libexec/authopen", "-stdoutpipe", "-o", "0", device, NULL};
            snprintf(raw, sizeof raw, "/dev/r%s", path + 5);
            if (run_tool(unmount, NULL, 0))
                e = EBUSY; /* a volume of it is in use on the Mac */
            else {
                strcpy(m->mount, path);
                if (access(raw, R_OK)) {
                    strcpy(device, raw);
                    if ((handed = pt_block_descriptor(authopen)) < 0)
                        e = EACCES;
                    else
                        snprintf(raw, sizeof raw, "/dev/fd/%d", handed);
                }
            }
        }
        if (!slot && peripherals.optical.locked && peripherals.optical.present && peripherals.optical.block) {
            free(m);
            return EPERM;
        } /* as pt_devices_optical */
        if (zip) {
            const char *tmpdir = getenv("TMPDIR");
            snprintf(m->folder, sizeof m->folder, "%s/ptolemy-zip-XXXXXX", tmpdir && *tmpdir ? tmpdir : "/tmp");
            if (!mkdtemp(m->folder)) {
                e = errno;
                m->folder[0] = 0;
            } else {
                char files[PATH_MAX + 16], image[PATH_MAX + 16];
                snprintf(files, sizeof files, "%s/files", m->folder);
                snprintf(image, sizeof image, "%s/image.dmg", m->folder);
                char vol[256];
                const char *b = strrchr(path, '/');
                snprintf(vol, sizeof vol, "%s", b ? b + 1 : path);
                char *x = strrchr(vol, '.');
                if (x && x != vol)
                    *x = 0; /* the disk's name: the zip's */
                const char *unzip[] = {"ditto", "-x", "-k", path, files, NULL},
                           *make[] = {"hdiutil", "create", "-quiet",  "-srcfolder", files, "-volname", vol,
                                      "-fs",     "HFS+",   "-format", "UDRO",       image, NULL};
                /* A zip made without Unix modes (the owner's Cinebench R10) unpacks an application's executable without x,
                 * and Tiger or Leopard then refuses to open it: an app bundle's Contents/MacOS files become executable. */
                const char *modes[] = {"find",  files, "-path", "*.app/Contents/MacOS/*",
                                       "-type", "f",   "-exec", "chmod",
                                       "a+x",   "{}",  "+",     NULL};
                if (!(e = run_tool(unzip, NULL, 0)) && !(e = run_tool(modes, NULL, 0)) &&
                    !(e = run_tool(make, NULL, 0)))
                    snprintf(raw, sizeof raw, "%s", image);
            }
        }
        if (!e && kind == PT_MEDIA_ATTACH) {
            char out[4096];
            const char *attach[] = {"hdiutil",   "attach",      "-nomount", "-readonly",
                                    "-noverify", "-noautofsck", raw,        NULL};
            if (!(e = run_tool(attach, out, sizeof out))) {
                char *d = strstr(out, "/dev/disk");
                size_t k = d ? strcspn(d, " \t\n") : 0;
                if (!d || k >= sizeof m->device)
                    e = EIO;
                else {
                    memcpy(m->device, d, k);
                    m->device[k] = 0;
                    snprintf(raw, sizeof raw, "/dev/r%s", m->device + 5);
                }
            }
        }
        if (!e && !(m->block = slot ? pt_block_open(raw, 0, &wake) : pt_block_open_optical(raw, &wake)))
            e = errno ? errno : EIO;
        if (handed >= 0)
            close(handed);
        if (e) {
            media_release(m);
            return e;
        }
    } else if (slot < 0 || slot > 1) {
        free(m);
        return EINVAL;
    } else if (!slot && peripherals.optical.locked && peripherals.optical.present && peripherals.optical.block) {
        free(m);
        return EPERM;
    }
    PtMedia *none = NULL;
    if (!atomic_compare_exchange_strong(&media_request[slot], &none, m)) {
        media_release(m);
        return EBUSY;
    }
    fprintf(stderr, "media: %s %s%s\n", path ? path : "eject", slot ? "(USB disk" : "(CD/DVD",
            m->device[0] ? ", through hdiutil)" : ")");
    return 0;
}
static void media_apply(CPU *c) { /* CPU owner, each service turn */
    for (int slot = 0; slot < 2; slot++) {
        PtMedia *m = atomic_load(&media_request[slot]);
        if (!m)
            continue;
        if (m->block)
            pt_block_set_kick(m->block, &c->irq);
        PtBlock *old = NULL;
        int e = slot ? pt_devices_storage(&peripherals, m->block, 1, &old)
                     : pt_devices_optical(&peripherals, m->block, &old);
        if (e == EBUSY)
            continue;
        atomic_store(&media_request[slot], NULL);
        if (e) {
            fprintf(stderr, "media: refused (%s)\n", strerror(e));
            media_release_later(m);
            continue;
        }
        PtMedia *gone = media_now[slot];
        if (!gone && old && (gone = calloc(1, sizeof *gone)))
            gone->block = old;
        else if (!gone && old)
            pt_block_close(old);
        media_now[slot] = m->block ? m : NULL;
        if (!m->block)
            free(m);
        media_release_later(gone);
    }
}
static int devices_enabled;
/* PCI memory BARs on the PCI bridge: macio, OHCI; slot 14 (Radeon VRAM, MMIO, I/O) is set by add_radeon_regions. */
typedef struct {
    unsigned slot, reg;
    uint32_t size, flags, base;
    int probe;
    unsigned region;
} PtBar;
static PtBar bars[7] = {{12, 0x10, 0x80000, 0, 0x80000000u, 0, 0},
                        {13, 0x10, 0x100, 0, 0x80080000u, 0, 0},
                        {14, 0x10, 16u << 20, 8, 0x81000000u, 0, 0},
                        {14, 0x18, 0x1000, 0, 0x80081000u, 0, 0}};
static unsigned nbars = 2;
static int cpu970;
#ifdef PT_ENABLE_970
#include "g5_bridge.h"
static PtG5Bridge g5_bridge;
#endif
static PtNetRtl network;
/* --network-gmac (PT_NET_GMAC=1 in development): the UniNorth GMAC in place of the RTL8139, in the same slot and on the
 * same interrupt. Mac OS 9 has no driver for the RTL8139, and Mac OS X 10.2 neither (AppleRTL8139Ethernet first comes
 * with 10.3, version 1.0.0d1; the 10.2 install CD has AppleGMACEthernet only); Mac OS X drives the GMAC with
 * AppleGMACEthernet. */
static PtNetGem network_gem;
/* Voodoo Graphics (3dfx SST-1): a second PCI card, device 16 of the PCI bridge, for Glide games in Mac OS 9. The
 * guest's own Glide library drives it; the reference model (voodoo1.c) draws on the CPU. The card keeps its own PCI
 * configuration; the board moves its bus region after the BAR and feeds it scan lines from the machine clock.
 * --voodoo puts it in the machine: the application passes it for Mac OS 9 machines only, as there is no Glide for
 * Mac OS X. The window still shows the main display; the card's picture goes to --shots while it holds the monitor. */
static PtVoodoo1 voodoo;
static uint8_t voodoo_frame[PT_V1_RAM], voodoo_texture[PT_V1_RAM];
static int voodoo_enabled;
static unsigned voodoo_region;
static void voodoo_shot(void);
static FILE *voodoo_log; /* PT_VOODOO_LOG=FILE (development): the guest's accesses to the card, 400000 lines at most */
static unsigned voodoo_logged;
/* The card holds the monitor while it has switched it to itself and its own video runs: the timing out of reset, not
 * blanked, a frame size set. TechWorks' library (3DfxGlideLib2.x, code 0x17000) blanks the card's video when it hands
 * the monitor back and unblanks it when it takes the monitor. */
static int voodoo_shows(void) {
    uint32_t init1 = voodoo.fbi[0x214 / 4], size = voodoo.fbi[0x20c / 4];
    return !pt_voodoo1_vga_pass(&voodoo) && !voodoo.clock_stopped && !(init1 & 0x1100) && (size & 1023) &&
           (size >> 16 & 1023);
}
static void voodoo_present(uint64_t now);
/* Voodoo5 5500 (3dfx VSA-100 pair, vsa100*.c): Mac OS 9's only graphics card when present (--voodoo5 NDRV-FILE; owner
 * 3.12: one card). Two PCI functions in slot 16; the ROM BAR holds the card's Mac OS 9 driver (the PEF NDRV extracted
 * from its CD, tools/extract-3dfx-driver.py), which Open Firmware publishes. The Radeon stays on the host as the window's
 * presenter (pt_radeon_monitor) and leaves the bus. The board does not place the card: a region over the PCI window,
 * behind every other device's, hands each address to the card, which answers its own BARs (positive decode). */
uint32_t pt_hv_mmio_ppc(uint32_t *lr); /* epicycle/hvf.c, development */
static PtVsa100 vsa_chip[2];
static FILE *vsa_rec_file; /* PT_VSA_TRACE (vsa_rec below) */
static uint64_t vsa_rec_ns, vsa_rec_frames[2];
static uint32_t (*vsa_pc_hook)(uint32_t *lr); /* development: the guest pc of a rejected access (NULL in tests) */
static PtVsa100Pair vsa;
static uint8_t *vsa_ram, vsa_rom[65536]; /* both chips' memory: whole pages, which Metal reads texels from in place */
static size_t vsa_rom_size;
static int vsa_enabled;
/* --voodoo5-second (owner 6.12: both cards at once): the Radeon stays on the bus beside the Voodoo5 - Mac OS 9's main
 * screen and its RAVE/OpenGL card, the Voodoo5 for Glide; the window shows the Voodoo5 while Glide's full screen is
 * on (overlay on, desktop off), the Radeon's own screen otherwise. PT_V5_MONITOR=0: the Voodoo5 answers no EDID (no monitor
 * on its connector: whether Mac OS 9 then leaves it off the desktop, experiment). */
static int vsa_second;
#define RADEON_ON_BUS (radeon_enabled && (!vsa_enabled || vsa_second))
/* The fast linear frame buffer: BAR1 of function 0 as memory of the guest (pt_vsa100.h, PtVsaView). The model opens
 * 16 KiB granules of it to the CPU on their first fault and takes them back before it works on the card. */
static uint8_t *vsa_view;
static uint32_t vsa_view_at, vsa_view_bytes;
/* The 3D LFB of function 0 (BAR0 + 16 MiB) as memory of the guest for raw 565 writes (pt_vsa100_lfb3d_*): Carmageddon
 * 2's 3dfx version writes ~89 000 words a frame there (lfbMode 0x1800), each trapped - ~935 000 exits a second, the
 * race at ~10 fps (b6-047a). A write fault opens its 16 KiB granule, holding what the colour buffer has there in the
 * write's form; every other access of the card, a service, the frame shown and a fault on BAR1's view first close all
 * open granules and write the halfwords that changed (vsa_lfb3d_close). The granule is open for reading too: a
 * write-only stage 2 took no writes (b6-091a: 17 641 granules opened, 0 halfwords in them, the writes trapped as before),
 * so a read of an open granule returns the write's form, not the read's (lfbMode's read swaps) - Glide's write locks
 * are not read through, and a read of a closed granule traps as before. PT_VSA_LFB3D=0: every access traps. */
enum { VSA_LFB3D_HELD = 64 };
static uint8_t *vsa_lfb3d, *vsa_lfb3d_was;
static uint32_t vsa_lfb3d_at; /* the guest address of BAR0 + 16 MiB; 0: no 3D LFB memory */
static uint32_t vsa_lfb3d_open[VSA_LFB3D_HELD];
static unsigned vsa_lfb3d_held;
static int vsa_lfb3d_off; /* the host refused to open a granule */
static unsigned vsa_lfb3d_rest; /* write faults left to trap before granules open again (vsa_lfb3d_close) */
static void vsa_lfb3d_close(void);
static unsigned long long vsa_lfb3d_opens, vsa_lfb3d_halfwords;
static unsigned vsa_region = UINT32_MAX;
static unsigned vsa_reported[2];
static int vsa_diagnostics;
static const uint8_t vsa_edid[128] = { /* a CRT of 640x480, 800x600 and 1024x768 at 60 Hz (Astra's monitor.py) */
    0x00, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x00, 0x42, 0x8c, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x01, 0x1e, 0x01, 0x03, 0x08, 0x20, 0x18, 0x78, 0x08, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x21, 0x08, 0x00, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01,
    0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x64, 0x19, 0x00, 0x40, 0x41, 0x00, 0x26, 0x30, 0x18, 0x88,
    0x36, 0x00, 0x40, 0xf0, 0x10, 0x00, 0x00, 0x18, 0x00, 0x00, 0x00, 0xfc, 0x00, 0x50, 0x74, 0x6f,
    0x6c, 0x65, 0x6d, 0x79, 0x20, 0x43, 0x52, 0x54, 0x0a, 0x20, 0x00, 0x00, 0x00, 0xfd, 0x00, 0x32,
    0x4b, 0x1e, 0x41, 0x08, 0x00, 0x0a, 0x20, 0x20, 0x20, 0x20, 0x20, 0x20, 0x00, 0x00, 0x00, 0x10,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xc6};
/* Development: the guest's card accesses by function, BAR, direction and page (BAR0 4 KiB, BAR1 64 KiB), at exit. */
static uint32_t vsa_pages0[2][2][8192], vsa_pages1[2][2][4096];
static uint64_t now_ns(void);
static unsigned vsa_bumps[2];
/* Development (PT_VOODOO_LOG): the Voodoo 5's command FIFO bumps; miscInit0, miscInit1 and command FIFO register writes
 * (the first 400) in order; accesses per page of each BAR for vsa_pages_report. */
static void vsa_count(unsigned fn, unsigned bar, uint32_t at, int write, uint32_t value) {
    static unsigned logged;
    /* Development: miscInit1 and the command FIFO registers in order (first 400), cmdBump0/1 counted only. */
    if (write && bar == 0 && fn < 2 && (at == 0x80028 || at == 0x80058))
        vsa_bumps[fn]++;
    else if (write && bar == 0 && ((at == 0x10 && (value & ~2u)) || at == 0x14 || at >> 12 == 0x80) && logged < 400) {
        logged++;
        fprintf(stderr, "voodoo5 write %.3f s: fn %u %06x = %08x (bumps %u/%u)\n", (double)now_ns() / 1e9, fn, at, value,
                vsa_bumps[0], vsa_bumps[1]);
    }
    if (fn < 2 && bar == 0 && at >> 12 < 8192)
        vsa_pages0[fn][!!write][at >> 12]++;
    else if (fn < 2 && bar == 1 && at >> 16 < 4096)
        vsa_pages1[fn][!!write][at >> 16]++;
}
static void vsa_present(uint64_t now);
/* View > Voodoo5 Screen (owner 8.12: windows such as 3dfx MacTools open on the Voodoo5's desktop, which the window did
 * not show): the window shows the Voodoo5 and the classic pointer works on its screen, to the right of the main one
 * (vsa_present, devices.c); Ctrl+Command+5 while a window is dragged takes it along. Any thread; -1 without a second
 * card. */
static _Atomic int vsa_screen;
/* View > Voodoo5 Screen, with the Voodoo 5 as the second card: 1 shows its picture whatever it shows, 0 only while
 * Glide has the full screen (Radeon otherwise). `toggle` flips it; returns the state, -1 without a second Voodoo 5. */
int pt_voodoo5_screen(int toggle) {
    if (!vsa_enabled || !vsa_second)
        return -1;
    int on = atomic_load_explicit(&vsa_screen, memory_order_relaxed) ^ (toggle != 0);
    atomic_store_explicit(&vsa_screen, on, memory_order_relaxed);
    return on;
}
static void vsa_clock(uint64_t ns);
static unsigned vsa_service(unsigned budget);
static void add_pci_io_region(void);
static int network_gmac;
static PtNetHost *network_host;
static PtUserNet *network_user;
static int network_user_enabled;
static int network_enabled, network_shared;
static const char *network_socket;
static int network_access(void *, uint32_t, uint8_t *, unsigned, int);
static void network_irq(void *opaque, int level) {
    (void)opaque;
    pt_pic_line(&pic, 30, 1, level);
}
static int radeon_fast;
static int pointer_as_mouse;
static const char *radeon_id; /* --radeon-id 4966: the card as a Radeon 9000 (RV250) - the Radeon Mac OS X 10.2 drives;
                               * 5157, 5144: a Radeon 7500 (RV200), the first Radeon (R100) - Mac OS X 10.1, 10.0 */
static int radeon_enabled;
static PtRadeon *radeon;
/* Every device access to guest RAM passes the GPU's coherence owner first (a page the GPU still owns makes the device
 * retry later). A write drops the CPU reservation: it is kept as an EA, so conservatively; a spurious stwcx. failure is
 * architecturally allowed. Code coherence stays with the guest's icbi, as on hardware DMA. */
static int ram_before(void *opaque, uint32_t at, size_t n, int write) {
    if (radeon) {
        int e = optics_frontend_ram_before(radeon, at, n, write);
        if (e)
            return e;
    } /* locks against the CP thread */
    if (write) {
        CPU *c = opaque;
        c->reserve = 0;
#ifdef PT_ENABLE_970
        if (c->is970 && ppc970_owner_write(c->bus970, at, n))
            return EIO;
#endif
    }
    return 0;
}
static PtRamHooks ram_hooks = {ram_before, NULL};
static uint64_t gpu_at = UINT64_MAX;
static int gpu_late; /* the Radeon's service is not due within the millisecond: nothing for the CP, see gpu_soon */
static void radeon_configure(void);
static PtGpuMemory radeon_memory = {256u << 20, 512u << 20, 0xa0000000u}; /* 256 MiB by default (owner, 23.11); --vram-mb 128 */
/* End of the PCI memory window the ROM advertises in "ranges" (own OpenBIOS fork: 1.25 GiB from 0x80000000); the
 * Radeon BARs must lie inside it, also the register BAR at 0xc0000000 with 256 MiB VRAM. */
static const uint64_t pci_window_end = 0xd0000000ull;
static size_t radeon_mapped_bytes;
static int (*vram_fault)(void *, uint64_t, uint64_t, int, uint64_t, uint32_t);
static void *vram_fault_device; /* guarded VRAM route */
static void radeon_direct_map(void *opaque, uint8_t *ptr, size_t n, int enable);
static uint32_t vram_mapped = 0;
static int vram_remap;
/* The --shots folder: made if missing (mode 700); an existing folder is fine, anything else is an error. */
static int prepare_shot_dir(const char *path) {
    if (mkdir(path, 0700) == 0)
        return 0;
    if (errno != EEXIST)
        return -1;
    struct stat st;
    if (stat(path, &st) != 0)
        return -1;
    if (!S_ISDIR(st.st_mode)) {
        errno = ENOTDIR;
        return -1;
    }
    return access(path, W_OK | X_OK);
}
static const char *shot_dir;
static PtShotRequest user_shot; /* View > Take Screenshot (stand_window.h) */
static uint64_t shot_at = UINT64_MAX, shot_period;
static unsigned shot_n;
static PtNvram nvram;
static uint64_t nvram_at = UINT64_MAX;
static int nvram_error;
static uint8_t config[32][256], cfgmask[32][256];
static uint32_t cfg_index[3];
static uint8_t scc_reg[2], scc_wr[2][16], scc_txip[2]; /* index 1 = channel A */
static _Atomic int stop_timer;
static _Atomic uint64_t alarm_ns;
static uint64_t end_ns;
static FILE *trace;
/* PT_TRACE_RANGE=lo-hi[,lo-hi...] (hex, up to 4) keeps only those physical addresses;
 * PT_TRACE_PC_BELOW=hex drops accesses made from guest PCs at or above it (firmware). */
static unsigned trace_range[8] = {0, 0xffffffffu}, trace_ranges = 1, trace_pc_below = 0xffffffffu;
static int trace_keep(unsigned a, unsigned pc) {
    if (pc >= trace_pc_below)
        return 0;
    for (unsigned k = 0; k < trace_ranges; k++)
        if (a >= trace_range[2 * k] && a < trace_range[2 * k + 1])
            return 1;
    return 0;
}
static uint64_t seq;
static uint64_t trace_written;
enum {
    TAIL = 200000
};
static int tail;
static struct {
    uint64_t seq, ns, tb, val;
    uint32_t pc, pa;
    uint8_t n, wr, known;
} ring[TAIL];
static int rx = -1;
/* ESCC interrupts (Z85C30): Linux's pmac_zilog moves tty bytes only on them; OF and the kernel console poll.
 * WR9 MIE gates both channels, WR1 TxIE / Rx int mode gate each, RR3 (read on channel A) reports them masked
 * by WR1. TxIP is set by every byte written (the buffer empties at once) until "reset Tx int pending".
 * ponytail: Rx mode "first char" fires on every char, and only channel A receives (the host's stdin). */
static int scc_rx_on(void) {
    unsigned m = scc_wr[1][1] & 0x18;
    return (scc_wr[1][9] & 8) && (m == 0x08 || m == 0x10);
}
static unsigned scc_rr3(void) {
    unsigned a = ((scc_wr[1][1] & 2) && scc_txip[1] ? 0x10 : 0) | (scc_rx_on() && rx >= 0 ? 0x20 : 0);
    return a | ((scc_wr[0][1] & 2) && scc_txip[0] ? 0x02 : 0);
}
static void scc_irq(void) {
    unsigned r3 = scc_wr[1][9] & 8 ? scc_rr3() : 0;
    pt_pic_line(&pic, 0x25, 0, !!(r3 & 0x38)); /* ch-a, ch-b: "interrupts" 0x25, 0x24 in the device tree */
    pt_pic_line(&pic, 0x24, 0, !!(r3 & 0x07));
}
static _Atomic int stand_stop, pause_request;
static int window_mode;
static PtVtime vtime; /* the machine's virtual uptime */
/* PT_AUDIO_STATS=1: where the CPU owner's service gaps come from (longest MMIO and hypercall, ticker lateness) */
static int audio_stats = -1;
static uint64_t mmio_max, hyper_max;
static uint32_t mmio_max_pa;
static _Atomic uint64_t alarm_late;
static uint64_t host_ns(void);
static PtCursorMailbox pointer_mailbox;
static PtAgent *agent;
static const char *agent_socket;
static int agent_default;
/* A running classic Mac OS is known by the block translation of its 68k emulator at 68000000; its low memory is
 * logical 0 in the one address space it has (devices.h, classic_low). */
static uint32_t classic_low(void *opaque) {
    CPU *c = opaque;
    uint32_t ra = 0;
    int wr;
    for (unsigned k = 536; k < 544; k += 2)
        if ((c->spr[k] & 2) && (c->spr[k] & 0xfffe0000u) == 0x68000000u)
            return pt_xlate(c, 0, 0, 0, &ra, &wr) ? UINT32_MAX : ra;
    return UINT32_MAX;
}
/* The display NDRV's hypercall: hardware cursor (guest/ndrv/display.c), supervisor only: r0 'PTCU', r3 1 = image
 * (r4 address, r5 width, r6 height; 0 x 0 none), 2 = position (r4 x, r5 y, r6 visible). r3 = 0 when taken.
 * A classic Mac OS runs its drivers in user state: from it (classic_low) the call is taken in that state too, with
 * the driver built for it (display_ndrv_classic, PT_DISPLAY_NDRV=classic). */
#include "display_ndrv.inc"
#include "display_ndrv_classic.inc"
static PtHwCursor hw_cursor = {.lock = PTHREAD_MUTEX_INITIALIZER};
static int guest_words(CPU *c, uint32_t a, uint32_t *out, uint32_t n) { /* n bytes of big-endian words; 0 when read */
    for (uint32_t i = 0, k; i < n; i += k) { /* page by page, as the kernel maps it */
        uint32_t ra = a + i;
        int wr;
        const uint8_t *p;
        k = 4096 - ((a + i) & 4095);
        if (k > n - i)
            k = n - i;
        if (((c->msr & MSR_DR) && pt_xlate(c, a + i, 0, (c->msr & MSR_PR) != 0, &ra, &wr)) || !(p = pmem(c, ra, k)))
            return 1;
        for (uint32_t j = 0; j < k; j += 4)
            out[(i + j) / 4] = be32(p + j);
    }
    return 0;
}
/* Also 3 = display mode (r4 width, r5 height, r6 depth 8/16/32; returns the framebuffer's address, 0 =
 * refused), 4 = colour table (r4 address of 0x00RRGGBB words, r5 first entry, r6 count) and 5 = output gamma (r4 address
 * of 256 0x00RRGGBB words, the output level of each input level; r6 256) and 6 = the Mac's screen in guest pixels,
 * width << 16 | height (PT_HOST_SCREEN, set by the window when the guest's own mode is smaller: screen/K), 0 unknown:
 * the Mac OS 9 driver offers it as a mode. */
static unsigned gamma_curves; /* ramps that are not the identity (fades, calibration), reported at exit */
static uint64_t now_ns(void);
/* Hypercall from the guest's cursor code (Ptolemy's NDRV): passes the hardware cursor image and position to the
 * window. */
static int cursor_call(CPU *c, uint32_t instruction) {
    if (instruction != 0x00005043u || c->gpr[0] != 0x50544355u)
        return 0;
    uint32_t op = c->gpr[3], a = c->gpr[4], w = c->gpr[5], h = c->gpr[6], n = w * h * 4;
    static uint32_t image[64 * 64];
    c->gpr[3] = 1;
    if ((c->msr & MSR_PR) && classic_low(c) == UINT32_MAX)
        return 1;
    if (op == 6) {
        const char *v = getenv("PT_HOST_SCREEN");
        unsigned sw = 0, sh = 0;
        c->gpr[3] = v && sscanf(v, "%ux%u", &sw, &sh) == 2 && sw < 65536 && sh < 65536 ? sw << 16 | sh : 0;
        return 1;
    }
    if (op == 2) {
        atomic_store(&hw_cursor.pos, (uint64_t)(uint16_t)a | (uint64_t)(uint16_t)w << 16 | (uint64_t)(h != 0) << 32);
        c->gpr[3] = 0;
        static int log = -1;
        static unsigned last = 9;
        if (log < 0)
            log = getenv("PT_CURSOR_LOG") != NULL; /* development: the hardware cursor's visibility */
        if (log && (h != 0) != last) {
            last = h != 0;
            fprintf(stderr, "cursor %.3f s: hardware cursor %s\n", (double)now_ns() / 1e9, last ? "shown" : "hidden");
        }
        return 1;
    }
    if (op == 5) {
        uint32_t t[256];
        if (h == 256 && !(a & 3) && !guest_words(c, a, t, sizeof t)) {
            int linear = 1;
            for (uint32_t i = 0; i < 256; i++)
                linear &= t[i] == i * 0x010101u;
            pthread_mutex_lock(&hw_cursor.lock);
            memcpy(hw_cursor.gamma, t, sizeof t);
            hw_cursor.gamma_on = !linear;
            hw_cursor.gamma_gen++;
            pthread_mutex_unlock(&hw_cursor.lock);
            c->gpr[3] = 0;
            gamma_curves += !linear;
            if (getenv("PT_PALETTE_LOG"))
                fprintf(stderr, "gamma %.3f s: %s, 64 %06x 128 %06x 255 %06x\n", (double)now_ns() / 1e9,
                        linear ? "identity" : "curve", t[64], t[128], t[255]);
        }
        return 1;
    }
    if (op == 3) {
        uint32_t off;
        c->gpr[3] = radeon && !pt_radeon_display_mode(radeon, a, w, h, &off) ? bars[2].base + off : 0;
        return 1;
    } /* the framebuffer's address, 0 refused */
    if (op == 4) {
        uint32_t rgb[256];
        if (radeon && w < 256 && h && h <= 256 - w && !(a & 3) && !guest_words(c, a, rgb, h * 4)) {
            c->gpr[3] = pt_radeon_palette(radeon, w, h, rgb) ? 1 : 0;
            static int log = -1;
            if (log < 0)
                log = getenv("PT_PALETTE_LOG") != NULL; /* development: each colour table the display driver sets */
            if (log) {
                uint32_t f = 2166136261u;
                for (uint32_t i = 0; i < h; i++)
                    f = (f ^ rgb[i]) * 16777619u;
                fprintf(stderr, "palette %.3f s: %u+%u: %06x .. %06x hash %08x\n", (double)now_ns() / 1e9, w, h, rgb[0],
                        rgb[h - 1], f);
            }
        }
        return 1;
    }
    if (op != 1 || w > 64 || h > 64 || (a & 3) || guest_words(c, a, image, n))
        return 1;
    pthread_mutex_lock(&hw_cursor.lock);
    memcpy(hw_cursor.image, image, n);
    hw_cursor.w = w;
    hw_cursor.h = h;
    hw_cursor.gen++;
    pthread_mutex_unlock(&hw_cursor.lock);
    c->gpr[3] = 0;
    return 1;
}
/* Dispatches the guest's private hypercalls: cursor, Optics diagnostics and the Tools agent protocol. */
static int private_call(CPU *c, uint32_t instruction) {
    if (cursor_call(c, instruction))
        return 1;
    if (agent && instruction == PTA_INSN && c->gpr[0] == PTA_MAGIC && c->gpr[3] == PTA_OPTICS) {
        OpticsStatus s;
        uint8_t wire[OPTICS_DIAG_BYTES];
        optics_frontend_status(radeon, &s);
        if (optics_status_encode(&s, wire))
            (void)pt_agent_optics_publish(agent, wire, sizeof wire);
    }
    char classic[PTA_CLASSIC_LINE];
    if (pt_classic_hypercall(c, instruction, classic)) { /* Ptolemy Tools Classic (Mac OS 9): a line each on the log */
        if (classic[0])
            fprintf(stderr, "tools-classic %.3f s: %s\n", (double)now_ns() / 1e9, classic);
        return 1;
    }
    uint64_t t0 = audio_stats > 0 ? host_ns() : 0;
    unsigned op = c->gpr[3], state = c->gpr[5];
    int r = pt_agent_hypercall(c, instruction, agent);
    if (r && instruction == PTA_INSN && c->gpr[0] == PTA_MAGIC && c->gpr[3] == PTA_OK) {
        if (op == PTA_INPUT) {
            pt_cursor_publish(&pointer_mailbox, state, pt_cursor_now());
            static int log = -1;
            static unsigned last = 9;
            if (log < 0)
                log = getenv("PT_CURSOR_LOG") != NULL; /* development: CGCursorIsVisible as the agent reports it */
            if (log && state != last) {
                last = state;
                fprintf(stderr, "cursor %.3f s: the agent reports %s\n", (double)now_ns() / 1e9,
                        state == 2   ? "hidden"
                        : state == 1 ? "visible"
                                     : "unknown");
            }
        } else if (op == PTA_BYE || op == PTA_HELLO)
            pt_cursor_publish(&pointer_mailbox, PT_CURSOR_UNKNOWN, pt_cursor_now());
    }
    if (audio_stats > 0) {
        uint64_t d = host_ns() - t0;
        if (d > hyper_max)
            hyper_max = d;
    }
    return r;
}
static const char *of_vars[16];
static unsigned n_of_vars;
static int boot_cd;
static const char *disk_rw;
static void shot(void);
/* --input-script FILE (tests): timed guest input, CPU thread. Lines "SEC abs X Y BUTTONS" (0..32767), "SEC rel DX DY
 * BUTTONS" (the relative mouse, as a captured window sends it), "SEC key USB-USAGE PRESSED", "SEC shot"; SEC from machine
 * start, ascending, or "+SEC" after the previous line ran. The file is followed (read again every 100 ms at its end),
 * so a test can append lines while the guest runs and play interactively. */
static FILE *script;
static uint64_t script_at = UINT64_MAX, script_t0;
static char script_line[128];
static void script_next(void) {
    double t;
    script_at = UINT64_MAX;
    while (script && fgets(script_line, sizeof script_line, script))
        if (sscanf(script_line, "%lf", &t) == 1) {
            script_at = script_line[strspn(script_line, " \t")] == '+' ? now_ns() + (uint64_t)(t * 1e9)
                                                                       : script_t0 + (uint64_t)(t * 1e9);
            return;
        }
    if (script) {
        clearerr(script);
        script_line[0] = 0;
        script_at = now_ns() + 100000000ull;
    }
}
/* Runs one line of the --input-script (pointer, key, shot or media event) and schedules the next. */
static void script_run(void) {
    double t;
    unsigned a = 0, b = 0, c = 0;
    char op[8];
    PtInputEvent e = {0};
    if (sscanf(script_line, "%lf %7s %u %u %u", &t, op, &a, &b, &c) >= 2) {
        if (!strcmp(op, "shot")) {
            if (shot_dir)
                shot();
        } else if (!strcmp(op, "screen")) { /* T screen: View > Voodoo5 Screen, as the window's menu (tests) */
            pt_voodoo5_screen(1);
        } else if (
                !strcmp(op,
                        "media")) { /* T media SLOT PATH|-: test path of the window's Media menu (runs hdiutil here, tests only) */
            int at = 0;
            if (sscanf(script_line, "%lf %7s %u %n", &t, op, &a, &at) >= 3 && at) {
                char *p = script_line + at;
                p[strcspn(p, "\n")] = 0;
                int e = media_change(strcmp(p, "-") ? p : NULL, (int)a);
                if (e)
                    fprintf(stderr, "media: %s: %s\n", p, strerror(e));
            }
        } else {
            if (!strcmp(op, "abs"))
                e = (PtInputEvent){.type = PT_INPUT_ABSOLUTE, .x = a, .y = b, .buttons = c};
            else if (!strcmp(op, "rel"))
                e = (PtInputEvent){.type = PT_INPUT_RELATIVE, .x = (int32_t)a, .y = (int32_t)b, .buttons = c};
            else if (!strcmp(op, "scroll")) /* T scroll PAN WHEEL: the mouse's scroll counts (tests) */
                e = (PtInputEvent){.type = PT_INPUT_RELATIVE, .pan = (int32_t)a, .wheel = (int32_t)b};
            else
                e = (PtInputEvent){.type = PT_INPUT_KEY, .usage = a, .pressed = b};
            pt_input_send(&peripherals.input, &e);
        }
    }
    script_next();
}

static uint64_t host_ns(void) { /* stops while the Mac sleeps; mach_absolute_time's domain */
    return clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
}
static uint64_t now_ns(void) {
    return pt_vtime_now(&vtime, host_ns());
} /* guest time; the fast TB follows it through the vtimer offset */
static void fatal(const char *s) {
    perror(s);
    exit(1);
}
/* Clock state belongs to the CPU. The timer receives only an absolute deadline. */
static void schedule_alarm(void) {
    uint64_t delay = pt_clock_deadline(&clock_model), deadline = end_ns;
    if (delay != UINT64_MAX && clock_model.last_ns < deadline && delay < deadline - clock_model.last_ns)
        deadline = clock_model.last_ns + delay;
    if (devices_enabled && pt_devices_deadline(&peripherals) < deadline)
        deadline = pt_devices_deadline(&peripherals);
    if (nvram_at < deadline)
        deadline = nvram_at;
    if (voodoo_enabled && voodoo_shows() && clock_model.last_ns + 1000000 < deadline)
        deadline = clock_model.last_ns + 1000000; /* the card is open: its queue and retraces need the clock */
    if (vsa_enabled && clock_model.last_ns + 1000000 < deadline)
        deadline = clock_model.last_ns + 1000000; /* ponytail: always by the millisecond; by the card's next event if idle wakeups show */
    if (shot_at < deadline)
        deadline = shot_at;
    if (gpu_at < deadline)
        deadline = gpu_at;
    if (script_at < deadline)
        deadline = script_at;
    if (network_enabled && !network_gmac && pt_net_rtl_deadline(&network) < deadline)
        deadline = pt_net_rtl_deadline(&network);
    if (scc_rx_on() && clock_model.last_ns + 10000000 < deadline)
        deadline = clock_model.last_ns + 10000000; /* ponytail: stdin polled every 10 ms while the guest listens */
    deadline = pt_vtime_host(&vtime, deadline); /* the one virtual -> host conversion */
    int moved = atomic_exchange(&alarm_ns, deadline) != deadline;
    if (cpu1) {
        delay = pt_clock_deadline(&clock1);
        uint64_t second = delay == UINT64_MAX ? UINT64_MAX : pt_vtime_host(&vtime, clock1.last_ns + delay);
        moved |= atomic_exchange(&alarm1_ns, second) != second;
    }
    if (moved)
        pt_event_signal(&alarm_event);
}
static void kick(void *opaque) {
    CPU *c = opaque;
    atomic_store_explicit(&c->irq, 1, memory_order_release);
    pt_event_signal(c == cpu1 ? &wake1 : &wake);
}
/* Two CPUs: MacRISC2CPU registers each of them without nap (supports_nap = !flush-on-lock, and it sets flush-on-lock
 * whenever /cpus has more than one child - disassembly of AppleMacRISC2PE 10.5), and XNU's table gives the 7447A no doze.
 * machine_idle then returns at once and both idle loops spin: so does a real dual G4, whose bus a napping CPU would
 * not snoop. Nothing here needs that, and a spinning idle loop is a host core at full power. The kernel's own switch is
 * the boot argument fn=1 (ppc_init.c, forcenap; the same in xnu-792 and xnu-1228): the engine keeps it as the last word
 * of the firmware's boot-args while the machine has two CPUs and takes its own word away when it has one. A user's own
 * fn= is left as it is. PT_SMP_NAP=0: no word - the idle of the real machine. */
static void nap_boot_arg(int on) {
    char args[1024] = "";
    pt_nvram_get_of(&nvram, "boot-args", args, sizeof args - 8);
    size_t n = strlen(args);
    int ours = n >= 4 && !strcmp(args + n - 4, "fn=1") && (n == 4 || args[n - 5] == ' ');
    if (on && !strstr(args, "fn="))
        strcat(args, n ? " fn=1" : "fn=1");
    else if (!on && ours)
        args[n > 4 ? n - 5 : 0] = 0;
    else
        return;
    int e = pt_nvram_set_of(&nvram, "boot-args", args);
    if (e) {
        errno = e;
        fatal("boot-args");
    }
}
static void smp_boundary(int n) { /* epicycle/smp.c: that CPU leaves its block at its next interrupt check */
    atomic_store_explicit(&(n ? cpu1 : cpu0)->irq, 1, memory_order_release);
}
int sys_call(CPU *c) {
    ppc_exception(c, 0xc00, c->pc, 0);
    return 0;
}
static void poll_rx(void) {
    struct pollfd p = {.fd = STDIN_FILENO, .events = POLLIN};
    if (rx < 0 && poll(&p, 1, 0) > 0 && (p.revents & POLLIN)) {
        uint8_t c;
        if (read(STDIN_FILENO, &c, 1) == 1)
            rx = c;
    }
}
/* The JIT's mftb/mfdec fast path bypasses env_spr. Its coefficients MUST
 * be initialized even in this standalone board, or udelay sees a frozen TB.
 * Coefficients as the engine reads them (ppc.h tb_a/tb_m), without changing the CPU engine. */
static uint64_t fast_tb(CPU *c) {
    return c->tb_a + (uint64_t)(((unsigned __int128)pt_hv_cntvct() * c->tb_m) >> 32);
}
static void sync_fast_clock(CPU *c) {
    if (c->is970)
        return;
    mach_timebase_info_data_t t;
    mach_timebase_info(&t);
    c->tb_m = tb_on ? (uint64_t)(((unsigned __int128)t.numer << 32) / (40ull * t.denom)) : 0; /* held: a constant */
    c->tb_a = (tb_on ? pt_clock_tb(&clock_model) : tb_held) -
              (uint64_t)(((unsigned __int128)pt_hv_cntvct() * c->tb_m) >> 32);
    c->dec_w = pt_clock_dec(c == cpu1 ? &clock1 : &clock_model);
    c->dec_tbw = fast_tb(c);
}
/* The machine has one timebase: the second CPU reads it with the first CPU's coefficients. Coefficients of its own
 * come from a second reading of the host counter, later than the first by the time between the two calls, and put its
 * timebase behind the first CPU's by as much - a time stamp passed from one CPU to the other could then be ahead of
 * the receiver's clock. (Both vCPUs have the same counter: their vtimer offsets only move together, hvf.c.) */
static void same_timebase(void) {
    cpu1->dec_tbw += cpu0->tb_a - cpu1->tb_a; /* its decrementer was read at this timebase: the same moment, renamed */
    cpu1->tb_a = cpu0->tb_a;
    cpu1->tb_m = cpu0->tb_m;
}
/* A clock moves to now. A CPU that moves the other CPU's clock past its decrementer takes away the deadline the ticker
 * would have woken that CPU for (the next one is a full turn of the decrementer later): it tells that CPU itself.
 * clock_model is the first CPU's, clock1 the second's. */
static void clock_move(PtClock *k, uint64_t now) {
    int was = k->dec_pending;
    pt_clock_update(k, now);
    if (!was && k->dec_pending && (k == &clock1) != (pt_smp_self() == 1))
        kick(k == &clock1 ? cpu1 : cpu0);
}
/* The timebase changed (a write, KeyLargo's gate): both CPUs' JIT code reads it through their coefficients, in the
 * middle of blocks. At a block boundary of the caller. */
static void sync_fast_clocks(void) {
    pt_smp_stop_world();
    sync_fast_clock(cpu0);
    if (cpu1) {
        sync_fast_clock(cpu1);
        same_timebase();
    }
    pt_smp_start_world();
}
/* KeyLargo's timebase-enable line (GPIO 0x73: 4 stops both CPUs' timebases, 0 lets them run; MacRISC2CPU::
 * enableCPUTimeBase). XNU's cpu_sync_timebase stops it, reads it on the first CPU, writes that value on the second and
 * lets it run: with one timebase here the write changes nothing, and the gate keeps the time from running meanwhile.
 * The decrementers do not stop with it (the gate closes for microseconds, once per start of the second CPU). */
static void timebase_gate(void) {
    int want = atomic_load(&tb_want);
    if (want == tb_on)
        return;
    clock_move(&clock_model, now_ns());
    if (!want)
        tb_held = pt_clock_tb(&clock_model);
    else {
        pt_clock_write_tb(&clock_model, 1, (uint32_t)(tb_held >> 32));
        pt_clock_write_tb(&clock_model, 0, (uint32_t)tb_held);
    }
    tb_on = want;
    sync_fast_clocks();
}
/* A write to KeyLargo's GPIO block with two CPUs (MacRISC2CPU, by disassembly of AppleMacRISC2PE 10.5): 0x5c is the
 * second CPU's soft reset - startCPU writes 4 (the line driven low), then 0 - and 0x73 the timebase gate. This is in
 * the middle of the writer's block: the gate is acted on at its next interrupt check. */
static void smp_gpio(CPU *c, uint32_t offset, uint8_t v) {
    if (offset == 0x5c && !(v & 4) && !atomic_exchange(&cpu1_go, 1))
        pt_event_signal(&wake1);
    if (offset == 0x73) {
        atomic_store(&tb_want, !(v & 4));
        atomic_store_explicit(&c->irq, 1, memory_order_release);
    }
}
/* Engine side of mfspr/mtspr for the timer registers (DEC, TBL/TBU): keeps the clock model and the fast timebase in
 * step. */
static uint32_t spr(CPU *c, int n, int wr, uint32_t v) {
    PtClock *k = c == cpu1 ? &clock1 : &clock_model; /* each CPU's decrementer; the timebase is clock_model's */
    uint64_t now = now_ns();
    clock_move(&clock_model, now);
    if (cpu1)
        clock_move(&clock1, now);
    if (n == 22) {
        if (wr) {
            pt_clock_write_dec(k, v);
            c->dec_w = v;
            c->dec_tbw = fast_tb(c);
        }
        schedule_alarm();
        if (k->dec_pending)
            kick(c);
        return tb_on ? c->dec_w - (uint32_t)(fast_tb(c) - c->dec_tbw) : pt_clock_dec(k);
    }
    if (k->dec_pending)
        kick(c);
    if (wr && !tb_on) { /* held by KeyLargo: the value it starts from again */
        tb_held = n == 269 || n == 285 ? (uint64_t)v << 32 | (uint32_t)tb_held : (tb_held & ~0xffffffffull) | v;
        sync_fast_clocks();
    } else if (wr) {
        pt_clock_write_tb(&clock_model, n == 269 || n == 285, v);
        if (cpu1)
            sync_fast_clocks();
        else
            sync_fast_clock(c);
    }
    uint64_t tb = fast_tb(c);
    return (n == 269 || n == 285) ? tb >> 32 : tb;
}
/* Pause at the CPU owner's service point: nothing guest-visible advances (virtual time, TB/DEC through the
 * vtimer offset, devices, audio play head, OHCI frames). Other threads keep finishing their own work (GPU, block I/O);
 * the window may stop the machine while paused. No reset, no GPU epoch change. */
static void guest_pause(void) {
    pt_smp_stop_world(); /* the second CPU too: it waits at a block boundary */
    pt_vtime_pause(&vtime, host_ns());
    atomic_store(&alarm_ns, UINT64_MAX);
    uint32_t stopped = devices_enabled ? atomic_exchange(&peripherals.pcm.stopped, 1)
                                       : 0; /* the host FIFO's drain is no underrun */
    while (atomic_load(&pause_request) && !atomic_load(&stand_stop)) {
        uint64_t g = pt_event_generation(&wake);
        if (!atomic_load(&pause_request) || atomic_load(&stand_stop))
            break;
        pt_event_wait(&wake, g, 250000000); /* signals change the request without a wake */
    }
    if (devices_enabled)
        atomic_store(&peripherals.pcm.stopped, stopped);
    uint64_t d = pt_vtime_resume(&vtime, host_ns());
    pt_hv_vtimer_shift(d);
    pt_smp_start_world();
    fprintf(stderr, "ptolemy: paused %.3f s\n", d / 1e9);
}
/* Called by the CPU at interrupt checks: pauses for the window, ends the run at --seconds, advances the clock and
 * devices, and returns the pending external or decrementer interrupt. */
static uint32_t irq(CPU *c, uint32_t ack) {
    if (atomic_load(&pause_request) && !atomic_load(&stand_stop))
        guest_pause();
    timebase_gate();
    uint64_t now = now_ns();
    pt_clock_update(&clock_model, now);
    if (now >= end_ns)
        c->halted = 1;
    if (ack & PEND_DEC)
        clock_model.dec_pending = 0;
    while (devices_enabled && now >= script_at)
        script_run();
    {
        static uint64_t at;
        if (audio_stats < 0)
            audio_stats = getenv("PT_AUDIO_STATS") && atoi(getenv("PT_AUDIO_STATS"));
        if (audio_stats > 0 && devices_enabled && now >= at) {
            if (at) {
                pt_devices_audio_stats(&peripherals);
                fprintf(stderr,
                        "vcpu: longest MMIO %.2f ms at %08x, longest hypercall %.2f ms, alarm late max %.2f ms\n",
                        mmio_max / 1e6, mmio_max_pa, hyper_max / 1e6, atomic_exchange(&alarm_late, 0) / 1e6);
                mmio_max = hyper_max = 0;
            }
            at = now + 5000000000ull;
        }
    }
    {
        extern int jit_stats_on;
        static uint64_t snap_at, t0;
        if (jit_stats_on && now >= snap_at) {
            if (!t0)
                t0 = now;
            else {
                fprintf(stderr, "== PT_STATS %.0f s\n", (now - t0) / 1e9);
                jit_snap();
                pt_hv_stats();
                if (devices_enabled)
                    pt_devices_audio_stats(&peripherals);
                if (radeon) { /* the window's graphics: what the guest drew and how it ended its frames */
                    static OpticsFrontendStats p;
                    OpticsFrontendStats s;
                    optics_frontend_stats(radeon, &s);
                    fprintf(stderr,
                            "  optics: frames %llu (flips %llu, screen copies %llu), draws %llu, blits %llu, refused draws %llu "
                            "packets %llu blits %llu\n",
                            (unsigned long long)(s.frames - p.frames), (unsigned long long)(s.flips - p.flips),
                            (unsigned long long)(s.screen_copies - p.screen_copies), (unsigned long long)(s.draws - p.draws),
                            (unsigned long long)(s.blits - p.blits), (unsigned long long)(s.draws_refused - p.draws_refused),
                            (unsigned long long)(s.packets_refused - p.packets_refused),
                            (unsigned long long)(s.blits_refused - p.blits_refused));
                    p = s;
                }
                if (vsa_enabled) { /* the Voodoo5's frames: Glide's swaps and triangles in the interval (timedemos) */
                    static uint64_t swaps;
                    static uint32_t triangles;
                    uint64_t sw = vsa_chip[0].raster.swaps_done;
                    uint32_t tri = vsa_chip[0].r3[0x97];
                    fprintf(stderr, "  voodoo5: swaps %llu, triangles %u\n", (unsigned long long)(sw - swaps), tri - triangles);
                    swaps = sw, triangles = tri;
                }
            }
            static uint64_t every;
            if (!every) { /* PT_STATS_EVERY=N: a snapshot every N seconds (the product's Mac OS 9 machines: 10) */
                const char *e = getenv("PT_STATS_EVERY");
                every = (e && atoi(e) > 0 ? (uint64_t)atoi(e) : 5) * 1000000000ull;
            }
            snap_at = now + every;
        }
    } // a snapshot every 5 s (PT_STATS_EVERY)
    if (voodoo_enabled) {
        pt_voodoo1_clock(&voodoo, now);
        (void)pt_voodoo1_service(&voodoo, 4096);
        voodoo_present(now);
    }
    if (vsa_enabled) {
        vsa_clock(now);
        (void)vsa_service(4096);
        pt_pic_line(&pic, 0x1b, 0, pt_vsa100_pair_irq_line(&vsa)); /* slot 16, INTA: OpenBIOS's mac99 line 0x1b */
        vsa_present(now);
    }
    if (devices_enabled) {
        peripherals.usb.bus_master = !!(config[13][4] & 4);
        pt_devices_service(&peripherals, now);
        media_apply(c);
        unsigned request = pt_pmu_take_power(&peripherals.pmu);
        if (request) {
            c->halted = 1;
            if (request == PT_POWER_RESET) {
                fprintf(stderr, "Guest requested reset\n");
                c->exit_code = PT_EXIT_RESTART;
            } else if (request != PT_POWER_OFF) {
                fprintf(stderr, "Guest requested sleep; sleep is not implemented, the machine stops\n");
                c->exit_code = 96;
            }
        }
    }
    if (scc_rx_on()) {
        poll_rx();
        scc_irq();
    }
    if (network_enabled && network_gmac) {
        network_gem.bus_master = !!(config[15][4] & 4);
        pt_net_gem_service(&network_gem);
    } else if (network_enabled) {
        network.bus_master = !!(config[15][4] & 4);
        pt_net_rtl_service(&network);
    }
    if (atomic_load(&stand_stop))
        c->halted = 1;
    if (vram_remap) {
        vram_remap = 0;
        if (radeon && vram_mapped && vram_fault)
            pt_radeon_remap(radeon);
    } /* the CPU view follows the BAR */
    if (radeon) {
        gpu_at = pt_radeon_service(radeon, now);
        static int on = -1; /* PT_DEVICE_LATE=0: by the millisecond, as before */
        if (on < 0)
            on = !(getenv("PT_DEVICE_LATE") && !atoi(getenv("PT_DEVICE_LATE")));
        if (!on)
            gpu_at = now + 1000000;
        gpu_late = gpu_at > now + 1000000;
    }
    if (shot_dir && now >= shot_at) {
        shot();
        shot_at += shot_period;
    }
    char *wanted = atomic_exchange(&user_shot.want, NULL);
    if (wanted) { /* the window's screenshot: the same frame into its directory */
        const char *dir = shot_dir;
        unsigned n = shot_n;
        shot_dir = wanted;
        shot_n = 0;
        shot();
        shot_dir = dir;
        shot_n = n;
        atomic_store(&user_shot.done, wanted);
    }
    if (nvram.store && now >= nvram_at) {
        int e = pt_nvram_service(&nvram);
        if (e && e != EAGAIN)
            nvram_error = e;
        nvram_at = nvram_error ? UINT64_MAX : now + 250000000;
    }
    schedule_alarm();
    if (c->halted && cpu1 && !atomic_exchange(&machine_stop, 1))
        kick(cpu1); /* the machine stops: the second CPU with it */
    uint32_t r = (clock_model.dec_pending ? PEND_DEC : 0) | (pt_pic_output(&pic) ? PEND_EXT : 0);
    return r;
}
/* The second CPU's interrupt check: its decrementer and its interrupt output. The devices are CPU 0's (irq). */
static uint32_t irq1(CPU *c, uint32_t ack) {
    timebase_gate();
    uint64_t now = now_ns();
    pt_clock_update(&clock1, now);
    if (ack & PEND_DEC)
        clock1.dec_pending = 0;
    if (atomic_load(&machine_stop) || atomic_load(&stand_stop) || now >= end_ns)
        c->halted = 1;
    schedule_alarm();
    return (clock1.dec_pending ? PEND_DEC : 0) | (pt_pic_output_cpu(&pic, 1) ? PEND_EXT : 0);
}
static void idle(CPU *c) {
    PtEvent *e = c == cpu1 ? &wake1 : &wake;
    uint64_t g = pt_event_generation(e);
    uint32_t pending = c == cpu1 ? irq1(c, 0) : irq(c, 0);
    if (!(pending && (c->msr & MSR_EE)) && !c->halted) {
        pt_smp_sleep_begin(); /* the other CPU has the engine meanwhile */
        pt_event_wait(e, g, UINT64_MAX);
        pt_smp_sleep_end();
    }
}
/* The second CPU's thread: held in reset until the kernel releases it, then a system reset in real mode at 0x100,
 * where XNU's handler finds its start routine (osfmk/ppc/lowmem_vectors.s, ResetHandler). */
static void *cpu1_thread(void *p) {
    CPU *c = p;
    pt_hv_cpu_thread(1);
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
    for (;;) {
        uint64_t g = pt_event_generation(&wake1);
        if (atomic_load(&cpu1_go) || atomic_load(&machine_stop))
            break;
        pt_event_wait(&wake1, g, UINT64_MAX);
    }
    pt_smp_attach(1);
    if (!atomic_load(&machine_stop)) {
        fprintf(stderr, "ptolemy: second CPU released from reset\n");
        jit_run(c);
        if (!atomic_load(&machine_stop)) { /* it stopped by itself (an engine error): the machine stops */
            fprintf(stderr, "ptolemy: second CPU stopped at pc=%08x, code %d\n", c->pc, c->exit_code);
            atomic_store(&stand_stop, 1);
            kick(cpu0);
        }
    }
    pt_smp_sleep_begin(); /* it holds nothing more */
    return NULL;
}
/* Timer thread: sleeps until the next device or clock deadline and then raises the CPU's interrupt check. */
static void *ticker(void *p) {
    CPU *c = p;
    while (!atomic_load(&stop_timer)) {
        uint64_t g = pt_event_generation(&alarm_event);
        if (atomic_load(&stop_timer))
            break;
        uint64_t deadline = atomic_load(&alarm_ns), now = host_ns(); /* host domain (schedule_alarm converted) */
        uint64_t second = atomic_load(&alarm1_ns);
        int due = 0;
        if (second != UINT64_MAX && now >= second) { /* the second CPU's decrementer: that CPU only */
            if (atomic_compare_exchange_strong(&alarm1_ns, &second, UINT64_MAX))
                kick(cpu1);
            due = 1;
        }
        if (deadline != UINT64_MAX && now >= deadline) {
            /* Disarm before waking: a concurrent CPU rearm must not be lost. */
            if (atomic_compare_exchange_strong(&alarm_ns, &deadline, UINT64_MAX)) {
                kick(c);
                if (now - deadline > atomic_load(&alarm_late))
                    atomic_store(&alarm_late, now - deadline);
            }
        } else if (!due) {
            if (second < deadline)
                deadline = second;
            pt_event_wait(&alarm_event, g, deadline == UINT64_MAX ? UINT64_MAX : deadline - now);
        }
    }
    return 0;
}
/* Writes the current Radeon frame as a PPM screenshot (--shots and the input script's shot). */
static void radeon_shot(void) {
    PtRadeonFrame f;
    if (!pt_radeon_frame_acquire(radeon, &f))
        return;
    if (!f.pixels) {
        pt_radeon_frame_release(radeon, &f);
        return;
    } /* a native GPU frame without CPU pixels */
    static uint32_t cursor[64 * 64];
    uint32_t cw, ch;
    uint64_t pos = atomic_load(&hw_cursor.pos); /* the hardware cursor on top */
    static uint32_t gamma[256];
    int gamma_on; /* and the display's output gamma, as the window shows it */
    pthread_mutex_lock(&hw_cursor.lock);
    cw = hw_cursor.w;
    ch = hw_cursor.h;
    memcpy(cursor, hw_cursor.image, sizeof cursor);
    gamma_on = hw_cursor.gamma_on;
    memcpy(gamma, hw_cursor.gamma, sizeof gamma);
    pthread_mutex_unlock(&hw_cursor.lock);
    char name[1024];
    snprintf(name, sizeof name, "%s/shot-%04u.ppm", shot_dir, shot_n++);
    FILE *out = fopen(name, "wb");
    if (out) {
        fprintf(out, "P6\n%u %u\n255\n", f.width, f.height);
        for (unsigned y = 0; y < f.height; y++)
            for (unsigned x = 0; x < f.width; x++) {
                const uint8_t *a = f.pixels + (size_t)y * f.line;
                uint8_t rgb[3];
                if (f.bpp == 32) {
                    a += x * 4;
                    rgb[0] = a[f.big_endian ? 1 : 2];
                    rgb[1] = a[1 + f.big_endian];
                    rgb[2] = a[f.big_endian ? 3 : 0];
                } else if (f.bpp == 24) {
                    a += x * 3;
                    for (int k = 0; k < 3; k++)
                        rgb[k] = a[f.big_endian ? k : 2 - k];
                } else if (f.bpp == 15 || f.bpp == 16) {
                    uint32_t v = f.big_endian ? pt_read_be(a + x * 2, 2) : pt_read_le(a + x * 2, 2);
                    rgb[0] = ((v >> (f.bpp == 15 ? 10 : 11)) & 31) * 255 / 31;
                    rgb[1] = ((v >> 5) & (f.bpp == 15 ? 31 : 63)) * 255 / (f.bpp == 15 ? 31 : 63);
                    rgb[2] = (v & 31) * 255 / 31;
                } else
                    memcpy(rgb, f.palette[a[x]], 3);
                int64_t cx = (int64_t)x - (int16_t)pos, cy = (int64_t)y - (int16_t)(pos >> 16);
                if (pos >> 32 && cx >= 0 && cy >= 0 && cx < cw && cy < ch) {
                    uint32_t c = cursor[cy * cw + cx], alpha = c >> 24;
                    for (unsigned k = 0; k < 3; k++)
                        rgb[k] = c == 0x00ffffffu
                                         ? 255 - rgb[k]
                                         : (rgb[k] * (255 - alpha) + ((c >> (16 - 8 * k)) & 255) * alpha) / 255;
                }
                if (gamma_on)
                    for (unsigned k = 0; k < 3; k++)
                        rgb[k] = gamma[rgb[k]] >> (16 - 8 * k) & 255;
                fwrite(rgb, 1, 3, out);
            }
        fclose(out);
    }
    if (getenv("PT_SHOT_RAW")) { /* development: the scanout's bytes as published, with "w h bpp line big_endian" first */
        snprintf(name, sizeof name, "%s/shot-%04u.raw", shot_dir, shot_n - 1);
        FILE *raw = fopen(name, "wb");
        if (raw) {
            fprintf(raw, "%u %u %u %u %d\n", f.width, f.height, f.bpp, f.line, f.big_endian);
            fwrite(f.pixels, 1, (size_t)f.line * f.height, raw);
            fclose(raw);
        }
    }
    pt_radeon_frame_release(radeon, &f);
}
static void shot(void) {
    if (voodoo_enabled && voodoo_shows())
        voodoo_shot();
    else if (radeon)
        radeon_shot();
} /* PPM snapshot, CPU owner. */
static void pci_init(void) {
    memset(cfgmask, 0, sizeof cfgmask);
    memset(config, 0xff, sizeof config);
    memset(config[11], 0, 256);
    memset(config[12], 0, 256);
    pt_write_le(config[11], 4, 0x001f106b);
    config[11][11] = 6;
    config[11][8] = 0;
    if (cpu970)
        pt_write_le(config[11], 4, 0x004b106b);
    pt_agp_init(config[11], cfgmask[11], &agp);
    config[11][0x4b] = 0x7f; /* kMacRISCPCIAddressSelect, PCI memory 0x80000000-0xefffffff */
    pt_write_le(config[12], 4, 0x0022106b);
    config[12][11] = 0xff;
    pt_write_le(config[12] + 0x10, 4, 0x80000000);
    cfgmask[11][4] = cfgmask[12][4] = 7;
    pt_write_le(cfgmask[12] + 0x10, 4, 0xfff80000);
    if (devices_enabled) {
        memset(config[13], 0, 256);
        pt_write_le(config[13], 4, 0x003f106b);
        config[13][9] = 0x10;
        config[13][10] = 3;
        config[13][11] = 0x0c;
        config[13][0x3d] = 1;
        config[13][0x3c] = 0x1c;
        pt_write_le(config[13] + 0x10, 4, bars[1].base);
        pt_write_le(cfgmask[13] + 0x10, 4, 0xffffff00u);
        cfgmask[13][4] = 6;
    }
    if (radeon_enabled) {
        /* Development (PT_RADEON_ID=4966): the same model under the PCI identity of a Radeon 9000 Pro (RV250), so that
         * a guest's drivers for that card attach and their register traffic can be recorded. Not a working RV250. */
        const char *identity = radeon_id ? radeon_id : getenv("PT_RADEON_ID");
        uint32_t id = identity && !strcmp(identity, "4966")   ? 0x49661002
                      : identity && !strcmp(identity, "5157") ? 0x51571002 /* Radeon 7500: src/optics/r100.h */
                      : identity && !strcmp(identity, "5144") ? 0x51441002 /* the first Radeon, as the 7500 */
                                                              : 0x4e441002;
        memset(config[14], 0, 256);
        pt_write_le(config[14], 4, id);
        config[14][11] = 3;
        config[14][6] = 0x10;
        config[14][0x34] = 0x50;
        config[14][0x3c] = 0x1d;
        config[14][0x3d] = 1;
        pt_write_le(config[14] + 0x2c, 4, id);
        cfgmask[14][4] = 7;
        config[14][0x50] = 1;
        config[14][0x51] = 0x58;
        pt_write_le(config[14] + 0x52, 2, 0x601);
        cfgmask[14][0x54] = 3;
        config[14][0x58] = 2;
        config[14][0x5a] = 0x20;
        pt_write_le(config[14] + 0x5c, 4, 0x1f000207);
        pt_write_le(config[14] + 0x60, 4, 0x1f000304);
        memset(cfgmask[14] + 0x60, 255, 4);
    }
    if (network_enabled && network_gmac)
        pt_net_gem_pci(config[15], cfgmask[15]);
    else if (network_enabled)
        pt_net_rtl_pci(config[15], cfgmask[15]);
}
/* A guest write to a PCI BAR: moves the device's I/O or memory window, within the ranges the board allows. */
static void relocate_bar(unsigned i, uint32_t value) {
    PtBar *b = &bars[i];
    uint32_t base = value & ~(b->size - 1);
    if (b->flags & 1) {
        if (!network_enabled) {
            if (base >= 0x1000 && (uint64_t)base + b->size <= 0x10000)
                b->base = base;
            return;
        }
        if (base < 0x1000 || (uint64_t)base + b->size > 0x10000)
            goto reject;
        for (unsigned j = 0; j < nbars; j++)
            if (j != i && (bars[j].flags & 1) && base < (uint64_t)bars[j].base + bars[j].size &&
                (uint64_t)base + b->size > bars[j].base)
                goto reject;
        b->base = base;
        return;
    }
    if (base == b->base)
        return;
    if (base < guest_ram_bytes || (uint64_t)base + b->size > 0xf0000000ull)
        goto reject;
    if (radeon_enabled && b->slot == 14 && (base < 0x80000000u || (uint64_t)base + b->size > pci_window_end))
        goto reject;
    for (unsigned j = 0; j < bus.count; j++)
        if (j != b->region && j != vsa_region) {
            PtRegion *r = &bus.regions[j];
            if ((uint64_t)base < r->base + r->size && (uint64_t)base + b->size > r->base)
                goto reject;
        }
    b->base = base;
    bus.regions[b->region].base = base;
    if (b->slot == 14 && b->reg == 0x10)
        vram_remap = 1;
    return;
reject:
    /* Fail closed rather than mapping over RAM/ROM/another device. */
    config[b->slot][4] &= ~(b->flags & 1 ? 1u : 2u);
    fprintf(stderr, "Rejected PCI BAR (slot %u, reg %02x) assignment %08x; address decode disabled\n", b->slot, b->reg,
            value);
}
/* The bus region follows the card's BAR while the new place is free PCI memory; otherwise it stays, and the card
 * itself answers nothing at the old address. */
static void voodoo_move(void) {
    PtRegion *r = &bus.regions[voodoo_region];
    uint32_t base = voodoo.bar;
    if (base == r->base || base < 0x80000000u || (uint64_t)base + PT_V1_BAR > pci_window_end)
        return;
    for (unsigned j = 0; j < bus.count; j++)
        if (j != voodoo_region && (uint64_t)base < (uint64_t)bus.regions[j].base + bus.regions[j].size &&
            (uint64_t)base + PT_V1_BAR > bus.regions[j].base)
            return;
    r->base = base;
}
/* A CPU access to the Voodoo Graphics BAR, on the CPU thread. */
static int voodoo_access(void *opaque, uint32_t offset, uint8_t *bytes, unsigned n, int write) {
    (void)opaque;
    uint32_t value = write && n <= 4 ? (uint32_t)pt_read_le(bytes, n) : 0;
    int result = PT_V1_BAD_ACCESS;
    /* ponytail: a full FIFO or a buffer swap that waits for the retrace is waited out here, on the CPU thread, 40 ms
     * at most; re-executing the access later if this shows in profiles. */
    for (unsigned tries = 0; n <= 4 && tries < 2000; tries++) {
        pt_voodoo1_clock(&voodoo, now_ns());
        result = pt_voodoo1_mmio(&voodoo, bus.regions[voodoo_region].base + offset, n, write, &value);
        if (result != PT_V1_WAIT)
            break;
        if (!pt_voodoo1_service(&voodoo, 256))
            usleep(20);
    }
    if (!write)
        pt_write_le(bytes, n > 4 ? 4 : n, result == PT_V1_OK ? value : UINT32_MAX);
    if (voodoo_log && voodoo_logged++ < 400000)
        fprintf(voodoo_log, "%c%u %06x %08x%s\n", write ? 'w' : 'r', n, offset,
                write ? value : (uint32_t)pt_read_le(bytes, n > 4 ? 4 : n), result == PT_V1_OK ? "" : " refused");
    return result == PT_V1_OK ? 0 : -1;
}
/* The Voodoo Graphics (SST-1) as a PCI card of the board, its BAR preassigned at 84000000h; PT_VOODOO_LOG=FILE logs its
 * accesses. */
static void add_voodoo_region(void) {
    uint32_t base = 0x84000000u; /* preassigned like the board's other cards; the firmware may move it */
    if (!pt_voodoo1_init(&voodoo, voodoo_frame, sizeof voodoo_frame, voodoo_texture, sizeof voodoo_texture) ||
        pt_voodoo1_config(&voodoo, 0x10, 4, 1, &base) != PT_V1_OK)
        fatal("Voodoo Graphics");
    PtRegion card = {voodoo.bar, PT_V1_BAR, voodoo_access, NULL, "voodoo"};
    voodoo_region = bus.count;
    if (pt_bus_add(&bus, card))
        fatal("Voodoo Graphics BAR");
    if (getenv("PT_VOODOO_LOG"))
        voodoo_log = fopen(getenv("PT_VOODOO_LOG"), "w");
}
/* The card's visible frame as a snapshot, while it holds the monitor: what the window will show. */
static void voodoo_shot(void) {
    char name[4096];
    uint32_t size = voodoo.fbi[0x20c / 4];
    unsigned width = (size & 1023) + 1, height = size >> 16 & 1023;
    snprintf(name, sizeof name, "%s/shot-%04u.ppm", shot_dir, shot_n++);
    FILE *out = shot_dir ? fopen(name, "wb") : NULL;
    if (!out)
        return;
    fprintf(out, "P6\n%u %u\n255\n", width, height);
    for (unsigned y = 0; y < height; y++)
        for (unsigned x = 0; x < width; x++) {
            uint32_t c = pt_voodoo1_scanout(&voodoo, x, y);
            fputc((int)(c >> 16 & 255), out);
            fputc((int)(c >> 8 & 255), out);
            fputc((int)(c & 255), out);
        }
    fclose(out);
}
/* The window and the Radeon's screenshots show the card's picture while it holds the monitor: one frame per display
 * period, through the Radeon's frame slots (the window has one source of frames). */
static void voodoo_present(uint64_t now) {
    static uint32_t frame[800 * 600]; /* the largest SST-1 mode */
    static uint64_t next;
    static int held;
    uint32_t size = voodoo.fbi[0x20c / 4];
    unsigned width = (size & 1023) + 1, height = size >> 16 & 1023;
    int shows = radeon && voodoo_shows() && width * height <= 800 * 600;
    if (shows && now >= next) {
        /* ponytail: every pixel through the model's DAC, 60 times a second on the CPU thread; convert only after a
         * swap or a frame buffer write if a profile shows this loop */
        for (unsigned y = 0; y < height; y++)
            for (unsigned x = 0; x < width; x++)
                frame[y * width + x] = pt_voodoo1_scanout(&voodoo, x, y);
        pt_radeon_monitor(radeon, frame, width, height);
        next = now + 16666667;
    } else if (!shows && held)
        pt_radeon_monitor(radeon, NULL, 0, 0);
    held = shows;
}
/* The model records a rejected register once per access, up to PT_VSA_LOG entries per chip.
 * The CPU transaction can trigger a different register or chip through the FIFO or snooping. */
static void vsa_trace_new(const char *origin, unsigned fn, int bar, uint32_t at, unsigned width, int write,
                          uint32_t data) {
    static const char *const regions[PT_VSA_REGIONS] = {
        "PCI", "IO", "CMD", "2D", "3D", "TEXTURE", "3DLFB", "LFB", "ROM", "BAR0"
    };
    for (unsigned chip = 0; chip < 2; chip++)
        while (vsa_reported[chip] < vsa_chip[chip].log_count) {
            const PtVsaAccess *e = &vsa_chip[chip].log[vsa_reported[chip]++];
            fprintf(stderr, "voodoo5 reject: chip=%u region=%s offset=%08x op=%c origin=%s", chip,
                    regions[e->region], e->offset, e->write ? 'W' : 'R', origin);
            if (width) {
                fprintf(stderr, " fn=%u", fn);
                if (bar >= 0)
                    fprintf(stderr, " bar=%d", bar);
                fprintf(stderr, " offset=%08x width=%u op=%c", at, width, write ? 'W' : 'R');
                if (write)
                    fprintf(stderr, " data=%08x", data);
                if (vsa_pc_hook) {
                    uint32_t lr = 0, pc = vsa_pc_hook(&lr);
                    fprintf(stderr, " pc=%08x lr=%08x", pc, lr);
                }
            }
            fputc('\n', stderr);
        }
}
/* PT_VSA_TRACE=FILE.gz: the card's inputs in order (configuration and BAR writes, service steps, the clock) and a
 * hash of each new frame, for tests/vsa100-replay.c to repeat on the model (Voodoo 5 on Metal, M0). */
static void vsa_rec(int type, const void *p, size_t n) {
    if (vsa_rec_file && (fputc(type, vsa_rec_file) == EOF || fwrite(p, 1, n, vsa_rec_file) != n)) {
        fprintf(stderr, "voodoo5 trace: write failed, stopped\n");
        pclose(vsa_rec_file);
        vsa_rec_file = NULL;
    }
}
/* FNV-1a of the Voodoo 5's picture as the display shows it, for the trace's frame records. */
static uint32_t vsa_frame_hash(void) {
    static uint8_t rgba[2048 * 1536 * 4];
    PtVsaDisplay d;
    pt_vsa100_view_sync(&vsa_chip[0]);
    pt_vsa100_display(&vsa_chip[0], &d);
    uint32_t h = 2166136261u;
    if (d.width && d.height && d.width <= 2048 && d.height <= 1536 &&
        pt_vsa100_pair_rgba(&vsa, rgba, 4ull * d.width * d.height, 4ull * d.width))
        for (size_t i = 0; i < 4ull * d.width * d.height; i++)
            h = (h ^ rgba[i]) * 16777619u;
    return h;
}
/* A frame record ('F': chip, swaps done, picture hash) for each chip that swapped since the last check. */
static void vsa_rec_frames_check(void) {
    for (unsigned c = 0; vsa_rec_file && c < 2; c++)
        if (vsa_chip[c].raster.swaps_done != vsa_rec_frames[c]) {
            vsa_rec_frames[c] = vsa_chip[c].raster.swaps_done;
            uint32_t rec[3] = {c, (uint32_t)vsa_rec_frames[c], vsa_frame_hash()};
            vsa_rec('F', rec, sizeof rec);
        }
}
/* The pair's clock, and the time into the trace when it changed. */
static void vsa_clock(uint64_t ns) {
    pt_vsa100_pair_clock(&vsa, ns);
    if (vsa_rec_file && ns != vsa_rec_ns) {
        vsa_rec_ns = ns;
        vsa_rec('T', &ns, sizeof ns);
    }
}
/* A slice of the Voodoo 5's work for the board's service loop, with the trace record of what it did. The CPU's 3D LFB
 * writes are taken back first when a command FIFO is about to run. */
static unsigned vsa_service(unsigned budget) {
    if (vsa_lfb3d_held) { /* before a command FIFO runs (an idle one writes nothing: as pt_vsa100_service), with the
                           * words the CPU wrote into a counted FIFO's lent granules counted first */
        for (unsigned c = 0; c < 2; c++)
            pt_vsa100_fifo_harvest(&vsa_chip[c]);
        if (pt_vsa100_fifo_busy(&vsa_chip[0]) || pt_vsa100_fifo_busy(&vsa_chip[1]))
            vsa_lfb3d_close();
    }
    unsigned done = pt_vsa100_pair_service(&vsa, budget);
    if (vsa_rec_file && done) {
        uint32_t d = done;
        vsa_rec('S', &d, sizeof d);
        vsa_rec_frames_check();
    }
    if (vsa_diagnostics)
        vsa_trace_new("service", 0, -1, 0, 0, 0, 0);
    return done;
}
/* A Voodoo5 access, a full command FIFO waited out like the SST-1's (40 ms at most). */
static int vsa_call(unsigned fn, unsigned bar, uint32_t offset, unsigned n, int write, uint32_t *value) {
    uint32_t input = write ? *value : 0;
    int rc = PT_VSA_WAIT;
    /* A read of a command FIFO's registers or of the status is how Glide waits for room (the reader's pointer, the
     * depth) or for the card to go idle (busy, bit 9 of the status, while a FIFO holds words): the FIFO's reader runs
     * first, as the card's would have run meanwhile. Left to the service ticks, Test 25 read them 15-20 million times
     * in 300 s, and lending the FIFO's granules (the guest writing faster) only made it read more (b6-014a: Test 25
     * 7581 swaps against 7593); F/A-18 Korea waits on the status in series of 50-137 thousand reads (b6-006). */
    if (!write && bar == 0 && (offset < 4 || (offset >= 0x80020 && offset < 0x80080)))
        (void)vsa_service(4096);
    for (unsigned tries = 0; rc == PT_VSA_WAIT && tries < 2000; tries++) {
        if (tries && !vsa_service(256))
            usleep(20);
        vsa_clock(now_ns());
        rc = pt_vsa100_pair_mmio(&vsa, fn, bar, offset, n, write, value);
        if (vsa_diagnostics)
            vsa_trace_new("bar", fn, (int)bar, offset, n, write, input);
    }
    if (vsa_rec_file && write && rc != PT_VSA_WAIT) {
        uint32_t rec[3] = {fn | bar << 8 | n << 16, offset, input};
        vsa_rec('W', rec, sizeof rec);
        vsa_rec_frames_check();
    }
    return rc;
}
/* The function and BAR that claim a PCI memory address: memory decode on, BAR0 and BAR1 at their apertures (Napalm
 * section 16.30, pciInit0's fields at configuration 0x48), the ROM when enabled. */
static int vsa_decode(uint32_t addr, unsigned *fn, unsigned *bar, uint32_t *offset) {
    static const uint16_t mib[] = {128, 256, 512, 1024, 64, 32, 16, 8, 4};
    for (unsigned f = 0; f < 2; f++) {
        const uint32_t *cfg = vsa_chip[f].pci;
        if (!(cfg[1] & 2))
            continue;
        for (unsigned b = 0; b < 2; b++) {
            unsigned field = cfg[0x48 / 4] >> (4 * b) & 15;
            uint32_t base = cfg[4 + b] & ~15u, size = field < 9 ? (uint32_t)mib[field] << 20 : 0;
            if (addr - base < size) {
                *fn = f, *bar = b, *offset = addr - base;
                return 1;
            }
        }
        if ((cfg[0x30 / 4] & 1) && addr - (cfg[0x30 / 4] & ~0x7ffu) < 65536) {
            *fn = f, *bar = 6, *offset = addr - (cfg[0x30 / 4] & ~0x7ffu);
            return 1;
        }
    }
    return 0;
}
/* Development (PT_VOODOO_LOG), at exit: the FIFO bumps and the 48 busiest pages of the Voodoo 5's BARs (4 KiB in BAR0,
 * 64 KiB in BAR1). */
static void vsa_pages_report(void) {
    fprintf(stderr, "voodoo5 bumps: %u/%u\n", vsa_bumps[0], vsa_bumps[1]);
    for (unsigned shown = 0; shown < 48; shown++) {
        uint32_t best = 0, *where = NULL;
        unsigned fn = 0, bar = 0, w = 0, page = 0;
        for (unsigned f = 0; f < 2; f++)
            for (unsigned d = 0; d < 2; d++) {
                for (unsigned i = 0; i < 8192; i++)
                    if (vsa_pages0[f][d][i] > best)
                        best = vsa_pages0[f][d][i], where = &vsa_pages0[f][d][i], fn = f, bar = 0, w = d, page = i << 12;
                for (unsigned i = 0; i < 4096; i++)
                    if (vsa_pages1[f][d][i] > best)
                        best = vsa_pages1[f][d][i], where = &vsa_pages1[f][d][i], fn = f, bar = 1, w = d, page = i << 16;
            }
        if (!where)
            break;
        fprintf(stderr, "voodoo5 pages: fn %u BAR%u %c %08x: %u\n", fn, bar, w ? 'W' : 'R', page, best);
        *where = 0;
    }
}
/* Every open granule of the 3D LFB closed, and each halfword the CPU changed in it written into the card. */
static void vsa_lfb3d_close(void) {
    unsigned n = vsa_lfb3d_held;
    if (!n)
        return;
    vsa_lfb3d_held = 0; /* the card's own calls below find none open */
    pt_vsa100_gpu_flush_for(&vsa_chip[0], PT_VSA_FLUSH_LFB);
    unsigned long long changed = 0;
    for (unsigned i = 0; i < n; i++) {
        uint32_t at = vsa_lfb3d_open[i];
        uint8_t *was = vsa_lfb3d_was + (size_t)i * PT_VSA_VIEW_GRANULE;
        if (pt_hv_protect((uint64_t)vsa_lfb3d_at + at, PT_VSA_VIEW_GRANULE, 0))
            fatal("Voodoo5 3D LFB protection");
        for (uint32_t k = 0; k < PT_VSA_VIEW_GRANULE; k += 2)
            changed += vsa_lfb3d[at + k] != was[k] || vsa_lfb3d[at + k + 1] != was[k + 1];
        if (!pt_vsa100_lfb3d_replay(&vsa_chip[0], at, vsa_lfb3d + at, was, PT_VSA_VIEW_GRANULE))
            fprintf(stderr, "voodoo5: 3D LFB mode changed under open granules: writes lost\n");
    }
    vsa_lfb3d_halfwords += changed;
    /* A few pixels a granule (a guest reading the LFB between its writes, each read closing them all): opening and
     * writing back 16 KiB for each costs more than the traps - the next 4096 write faults trap. */
    if (changed < 32ull * n)
        vsa_lfb3d_rest = 4096;
}
/* A fault on the 3D LFB. 1: a write the granule now takes (run the access again); 0: emulated as before - a read, a
 * mode pt_vsa100_lfb3d_peek does not take, a granule already open (an access the host did not let through). */
static int vsa_lfb3d_fault(uint32_t offset, int write) {
    PtVsa100 *v = &vsa_chip[0];
    uint32_t at = offset & ~(PT_VSA_VIEW_GRANULE - 1u);
    if (!write || vsa_lfb3d_off)
        return 0;
    if (vsa_lfb3d_rest) {
        vsa_lfb3d_rest--;
        return 0;
    }
    for (unsigned i = 0; i < vsa_lfb3d_held; i++)
        if (vsa_lfb3d_open[i] == at)
            return 0;
    if (vsa_lfb3d_held == VSA_LFB3D_HELD)
        vsa_lfb3d_close();
    pt_vsa100_view_reclaim(v); /* what the CPU wrote through BAR1's view, in the memory first (as pt_vsa100_mmio) */
    pt_vsa100_gpu_flush_for(v, PT_VSA_FLUSH_LFB);
    uint8_t *was = vsa_lfb3d_was + (size_t)vsa_lfb3d_held * PT_VSA_VIEW_GRANULE;
    if (!pt_vsa100_lfb3d_peek(v, at, vsa_lfb3d + at, PT_VSA_VIEW_GRANULE)) {
        static uint32_t told[8], n; /* a few modes, for the reason (pt_vsa100_lfb3d_why) */
        uint32_t key = v->r3[0x114 / 4] << 9 ^ pt_vsa100_lfb3d_why(v);
        unsigned i = 0;
        while (i < n && told[i] != key)
            i++;
        if (i == n && n < 8) {
            told[n++] = key;
            fprintf(stderr, "voodoo5: a 3D LFB write in lfbMode %08x traps (pt_vsa100_lfb3d_why %#x)\n", v->r3[0x114 / 4],
                    pt_vsa100_lfb3d_why(v));
        }
        return 0;
    }
    memcpy(was, vsa_lfb3d + at, PT_VSA_VIEW_GRANULE);
    if (pt_hv_protect((uint64_t)vsa_lfb3d_at + at, PT_VSA_VIEW_GRANULE, 3)) {
        fprintf(stderr, "voodoo5: the 3D LFB cannot be memory of the guest; its writes trap\n");
        vsa_lfb3d_off = 1;
        return 0;
    }
    vsa_lfb3d_open[vsa_lfb3d_held++] = at;
    vsa_lfb3d_opens++;
    return 1;
}
static int vsa_view_protect(void *ctx, uint32_t offset, uint32_t bytes, unsigned access) {
    (void)ctx;
    return pt_hv_protect((uint64_t)vsa_view_at + offset, bytes, access);
}
/* A fault of the CPU on the view. 1: the granule is open, run the access again; 0: not plain memory there (tiles, a
 * command FIFO, a write the second chip takes too) - the access is emulated as before; -1: the engine stops. An
 * access that faults again and again on an open granule is not the view's to solve (as optics/cpu_guard.c). */
static int vsa_guard(uint32_t offset, int write, uint64_t pc) {
    static uint64_t last_pc;
    static uint32_t last_offset, repeat;
    vsa_lfb3d_close(); /* BAR1's bytes as the 3D LFB's writes left them */
    int r = pt_vsa100_pair_view_fault(&vsa, offset, write);
    if (r != 2)
        repeat = 0;
    else if (repeat && pc == last_pc && offset == last_offset) {
        if (++repeat > 64)
            return -1;
    } else {
        last_pc = pc;
        last_offset = offset;
        repeat = 1;
    }
    return r < 0 ? -1 : r > 0;
}
static int board_guard(CPU *c, uint32_t ipa, uint64_t far, int write, uint64_t pc, uint32_t in);
/* BAR0 of function 0 moved or its decoding changed: the 3D LFB's memory follows (BAR0 of 32 MiB or more). */
static void vsa_lfb3d_update(const uint32_t *cfg, const char *off) {
    static const uint16_t mib[] = {128, 256, 512, 1024, 64, 32, 16, 8, 4};
    const char *lfb3d = getenv("PT_VSA_LFB3D");
    unsigned field = cfg[0x48 / 4] & 15;
    uint32_t base = cfg[4] & ~15u, at = field < 9 && mib[field] >= 32 && cfg[1] & 2 ? base + 0x1000000u : 0;
    if (vsa_rec_file || vsa_diagnostics || (off && *off == '0') || (lfb3d && *lfb3d == '0') || base < 0x80000000u ||
        (uint64_t)base + 0x2000000u > pci_window_end)
        at = 0;
    if (at == vsa_lfb3d_at)
        return;
    vsa_lfb3d_close();
    if (vsa_lfb3d_at)
        pt_hv_unmap(vsa_lfb3d_at, 0x1000000u);
    vsa_lfb3d_at = 0;
    if (!at)
        return;
    if (!vsa_lfb3d) {
        vsa_lfb3d = mmap(NULL, 0x1000000u, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
        vsa_lfb3d_was = malloc((size_t)VSA_LFB3D_HELD * PT_VSA_VIEW_GRANULE);
        if (vsa_lfb3d == MAP_FAILED || !vsa_lfb3d_was)
            fatal("Voodoo5 3D LFB memory");
    }
    pt_hv_map(vsa_lfb3d, at, 0x1000000u, 0);
    if (pt_hv_protect(at, 0x1000000u, 0))
        fatal("Voodoo5 3D LFB protection");
    vsa_lfb3d_at = at;
    cpu0->env_guard = board_guard;
    if (cpu1)
        cpu1->env_guard = board_guard;
    fprintf(stderr, "voodoo5: BAR0's 3D LFB %08x, 16 MiB, is memory of the guest for raw writes\n", at);
}
/* BAR1 of function 0 moved, or its decoding changed (a configuration write): the view follows. No view while a trace
 * is recorded or PT_VOODOO_LOG counts accesses - both need every access. PT_VSA_VIEW=0: every access traps, as
 * before. */
static void vsa_view_update(void) {
    static const uint16_t mib[] = {128, 256, 512, 1024, 64, 32, 16, 8, 4};
    const uint32_t *cfg = vsa_chip[0].pci;
    vsa_lfb3d_update(cfg, getenv("PT_VSA_VIEW"));
    unsigned field = cfg[0x48 / 4] >> 4 & 15;
    const char *off = getenv("PT_VSA_VIEW");
    uint32_t at = cfg[5] & ~15u, bytes = field < 9 && cfg[1] & 2 ? (uint32_t)mib[field] << 20 : 0;
    if (vsa_rec_file || vsa_diagnostics || (off && *off == '0') || at < 0x80000000u ||
        (uint64_t)at + bytes > pci_window_end)
        bytes = 0;
    if (at == vsa_view_at && bytes == vsa_view_bytes)
        return;
    pt_vsa100_view_reclaim(&vsa_chip[0]);
    pt_vsa100_view(&vsa_chip[0], NULL, 0, NULL, NULL);
    if (vsa_view_bytes) {
        pt_hv_unmap(vsa_view_at, vsa_view_bytes);
        munmap(vsa_view, vsa_view_bytes);
    }
    vsa_view_at = at;
    vsa_view_bytes = 0;
    if (!bytes)
        return;
    vsa_view = mmap(NULL, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    if (vsa_view == MAP_FAILED)
        fatal("Voodoo5 view");
    pt_hv_map(vsa_view, at, bytes, 0);
    if (pt_hv_protect(at, bytes, 0))
        fatal("Voodoo5 view protection");
    vsa_view_bytes = bytes;
    pt_vsa100_view(&vsa_chip[0], vsa_view, bytes, vsa_view_protect, NULL);
    /* The guest writes the view too (8.12): Cinebench 2000's OpenGL test 3.70 -> 15.6 CB, its QuickDraw desktop writes
     * through the byte-swapping aperture trapped otherwise (b6-021a CR); Finder's icons and folder windows, Test 25, UT's
     * menu and F/A-18 whole with it (b6-025a CR/TR, b6-027a UTR/FR). PT_VSA_VIEW=ro: reads only, as before. */
    vsa_chip[0].view.read_only = off && !strcmp(off, "ro");
    cpu0->env_guard = board_guard;
    if (cpu1)
        cpu1->env_guard = board_guard;
    fprintf(stderr, "voodoo5: BAR1 %08x, %u MiB, is memory of the guest\n", at, bytes >> 20);
}
/* A CPU access to the Voodoo 5's PCI window: decoded to chip, BAR and offset; an 8-byte move goes as two words. */
static int vsa_access(void *opaque, uint32_t offset, uint8_t *bytes, unsigned n, int write) {
    (void)opaque;
    int result = 0;
    vsa_lfb3d_close(); /* the CPU's 3D LFB writes come before this access */
    for (unsigned k = 0; k < n; k += 4) { /* 8-byte FPU moves (Mac OS 9's BlockMove) as two words */
        unsigned m = n - k < 4 ? n - k : 4, fn, bar;
        uint32_t at, value = write ? (uint32_t)pt_read_le(bytes + k, m) : 0;
        int hit = vsa_decode(bus.regions[vsa_region].base + offset + k, &fn, &bar, &at);
        if (hit)
            vsa_count(fn, bar, at, write, value);
        int rc = hit ? vsa_call(fn, bar, at, m, write, &value) : PT_VSA_UNMAPPED;
        if (!write)
            pt_write_le(bytes + k, m, rc == PT_VSA_OK ? value : UINT32_MAX);
        if (rc != PT_VSA_OK)
            result = -1;
    }
    return result;
}
/* The Voodoo 5 on the board: two chips with 32 MiB each, their triangles drawn by Metal (pt_vsa100_metal), the display
 * mode its FCode would set, the PT_VSA_TRACE recording, and the PCI window from 80000000h up as the bus's last
 * region. */
static void add_vsa_regions(void) {
    vsa_diagnostics = getenv("PT_VOODOO_LOG") != NULL;
    vsa_reported[0] = vsa_reported[1] = 0;
    vsa_rom_size = vsa_rom_size > sizeof vsa_rom ? 0 : vsa_rom_size;
    const char *mon = getenv("PT_V5_MONITOR");
    int v5_monitor = !(mon && !strcmp(mon, "0"));
    if (!vsa_ram)
        vsa_ram = mmap(0, 2 * PT_VSA_RAM, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    if (vsa_ram == MAP_FAILED ||
        !pt_vsa100_init(&vsa_chip[0], vsa_ram, PT_VSA_RAM, vsa_rom, vsa_rom_size, v5_monitor ? vsa_edid : NULL,
                        v5_monitor ? sizeof vsa_edid : 0) ||
        !pt_vsa100_init(&vsa_chip[1], vsa_ram + PT_VSA_RAM, PT_VSA_RAM, NULL, 0, NULL, 0) ||
        !pt_vsa100_pair_attach(&vsa, &vsa_chip[0], &vsa_chip[1]))
        fatal("Voodoo5");
    for (unsigned c = 0; c < 2; c++) { /* each chip's triangles in batches on the GPU; without Metal the model walks */
        PtVsaGpuBackend metal;
        if (pt_vsa100_metal(&metal) && !pt_vsa100_gpu_attach(&vsa_chip[c], &metal))
            fatal("Voodoo5 GPU");
    }
    pt_vsa100_boot_display(&vsa_chip[0]); /* the mode the card's own FCode sets before Open Firmware's console */
    const char *trace = getenv("PT_VSA_TRACE");
    if (trace && *trace && !strchr(trace, '\'')) {
        char cmd[1100];
        snprintf(cmd, sizeof cmd, "/usr/bin/gzip -1 > '%s'", trace);
        vsa_rec_file = popen(cmd, "w");
        uint32_t head[3] = {0x35565450u /* "PTV5" */, 1, (uint32_t)vsa_rom_size}, edid = (uint32_t)sizeof vsa_edid;
        if (vsa_rec_file && (fwrite(head, sizeof head, 1, vsa_rec_file) != 1 ||
                             fwrite(vsa_rom, 1, vsa_rom_size, vsa_rec_file) != vsa_rom_size ||
                             fwrite(&edid, sizeof edid, 1, vsa_rec_file) != 1 ||
                             fwrite(vsa_edid, 1, sizeof vsa_edid, vsa_rec_file) != sizeof vsa_edid)) {
            pclose(vsa_rec_file);
            vsa_rec_file = NULL;
        }
        fprintf(stderr, vsa_rec_file ? "voodoo5 trace: recording to %s\n" : "voodoo5 trace: cannot record to %s\n", trace);
    }
    PtRegion window = {0xcffff000u, 0x1000, vsa_access, NULL, "voodoo5"};
    vsa_region = bus.count;
    if (pt_bus_add(&bus, window))
        fatal("Voodoo5 region");
    bus.regions[vsa_region].base = 0x80000000u; /* the last region: every other device's comes first */
    bus.regions[vsa_region].size = (uint32_t)(pci_window_end - 0x80000000u);
    if (!RADEON_ON_BUS) /* with the Radeon beside it the Radeon's regions added the I/O window (u758zzm8g: twice is fatal) */
        add_pci_io_region();
}
/* The scan-out filters every pixel (the overlay's 4-tap box) and took about 75% of the CPU thread at 60 Hz (u614
 * profile, Carmageddon's intro). A frame is converted only when what it reads changed: both chips' display registers,
 * palettes, SLI words and the scanned memory (desktop, overlay, cursor). Hashing is ~0.3 ms for 3 MiB. */
static uint64_t vsa_hash(uint64_t h, const void *p, size_t n) {
    const uint8_t *b = p;
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        uint64_t w;
        memcpy(&w, b + i, 8);
        h = (h ^ w) * 0x100000001b3ull;
    }
    for (; i < n; i++)
        h = (h ^ b[i]) * 0x100000001b3ull;
    return h;
}
/* `h` over `rows` rows of the card's memory from `start`; tiled rows in whole 32-row tile bands. */
static uint64_t vsa_hash_ram(uint64_t h, const PtVsa100 *v, uint64_t start, uint64_t stride, unsigned tiled,
                             unsigned rows) {
    uint64_t n = tiled ? stride * 4096 * ((rows + 31) / 32) : stride * rows;
    if (start >= PT_VSA_RAM)
        return h;
    return vsa_hash(h, v->ram + start, (size_t)(n < PT_VSA_RAM - start ? n : PT_VSA_RAM - start));
}
/* What the Voodoo 5's picture depends on: I/O and palette registers, the display registers, and the memory the screen,
 * the overlay and the cursor show. The same key, the same picture. */
static uint64_t vsa_frame_key(const PtVsaDisplay *d) {
    uint64_t h = 0xcbf29ce484222325ull;
    for (unsigned c = 0; c < ((vsa_chip[0].pci[0x80 / 4] & 1) ? 2u : 1u); c++) {
        const PtVsa100 *v = &vsa_chip[c];
        h = vsa_hash(h, v->io, sizeof v->io);
        h = vsa_hash(h, v->palette, sizeof v->palette);
        h = vsa_hash(h, v->pci + 0x80 / 4, 16);
        h = vsa_hash_ram(h, v, d->start, d->stride, d->tiled, d->height);
        h = vsa_hash_ram(h, v, d->overlay_start, d->overlay_stride, d->overlay_tiled, d->height);
        h = vsa_hash_ram(h, v, d->cursor_start, 1024, 0, 1);
    }
    return h;
}
/* The window shows the card's picture: one frame per display period through the Radeon's frame slots. */
static int shown_key_reset; /* the window comes back to the Voodoo5: show its picture even if unchanged */
static void vsa_present(uint64_t now) {
    static uint8_t rgba[2048 * 1536 * 4];
    static uint32_t frame[2048 * 1536];
    static uint64_t next;
    PtVsaDisplay d;
    if (!radeon || now < next)
        return;
    vsa_lfb3d_close();
    pt_vsa100_view_sync(&vsa_chip[0]); /* the frame's key and the scan-out read the card's memory */
    for (unsigned c = 0; c < 2; c++)
        pt_vsa100_gpu_sync(&vsa_chip[c]); /* with the batches drawn since a swap */
    next = now + 16666667;
    pt_vsa100_display(&vsa_chip[0], &d);
    /* The guest Mouse globals and the V5 hardware sprite can move independently. */
    static int cursor_log = -1, last_x, last_y, last_on = -1;
    static unsigned last_w, last_h;
    static uint64_t log_at;
    if (cursor_log < 0) {
        const char *setting = getenv("PT_CLASSIC_LOG");
        cursor_log = setting && atoi(setting);
    }
    if (cursor_log && now >= log_at && ((int)d.cursor_on != last_on || d.width != last_w || d.height != last_h ||
        (d.cursor_on && (last_x != d.cursor_x || last_y != d.cursor_y)))) {
        fprintf(stderr, "classic display: %.3f s %ux%u cursor %s %d,%d\n", now / 1e9, d.width, d.height,
                d.cursor_on ? "on" : "off", d.cursor_x, d.cursor_y);
        last_w = d.width; last_h = d.height;
        last_on = (int)d.cursor_on; last_x = d.cursor_x; last_y = d.cursor_y;
        log_at = now + 100000000;
    }
    static int held = -1;
    if (vsa_second) { /* two cards: the Voodoo5 holds the window only while it shows Glide's full screen
                       * (pt_vsa100_pair_shows; PT_SHOW=v5 or radeon: always one of them, for looking) */
        int asked = atomic_load_explicit(&vsa_screen, memory_order_relaxed);
        pt_devices_classic_screen(asked && d.enabled ? d.width : 0, d.height); /* the pointer on the screen shown */
        int shows = d.enabled && pt_vsa100_pair_shows(&vsa, asked ? "v5" : getenv("PT_SHOW"));
        if (!shows) {
            if (held)
                pt_radeon_monitor(radeon, NULL, 0, 0);
            held = 0;
            return;
        }
        if (held != 1)
            shown_key_reset = 1;
        held = 1;
    }
    static uint64_t shown_key;
    if (shown_key_reset)
        shown_key = 0, shown_key_reset = 0;
    uint64_t key = d.enabled ? vsa_frame_key(&d) : 0;
    if (key && key == shown_key)
        return; /* the same picture */
    if (!d.enabled || !d.width || !d.height || d.width > 2048 || d.height > 1536 ||
        !pt_vsa100_pair_rgba(&vsa, rgba, sizeof rgba, 4 * (size_t)d.width))
        return;
    shown_key = key;
    for (size_t i = 0; i < (size_t)d.width * d.height; i++)
        frame[i] = (uint32_t)rgba[4 * i] << 16 | (uint32_t)rgba[4 * i + 1] << 8 | rgba[4 * i + 2];
    pt_radeon_monitor(radeon, frame, d.width, d.height);
}
/* Configuration cycles on the three Uni-North PCI bridges: the index register picks device and register, the data
 * register reads or writes it. */
static int pci_access(uint32_t a, uint8_t *b, unsigned n, int wr) {
    for (unsigned bridge = 0; bridge < 3; bridge++) {
        uint32_t index = 0xf0800000u + bridge * 0x02000000u, data = index + 0x400000;
        if (a >= index && a < index + 4 && n == 4) {
            if (wr)
                cfg_index[bridge] = pt_read_le(b, 4);
            else
                pt_write_le(b, 4, cfg_index[bridge]);
            return 1;
        }
        if (a >= data && (uint64_t)a + n <= data + 4096ull) {
            uint32_t ca = pt_pci_address(cfg_index[bridge], a - data);
            unsigned bus = (ca >> 16) & 255, slot = (ca >> 11) & 31, fn = (ca >> 8) & 7, reg = ca & 255;
            if (vsa_enabled && bridge == (cpu970 ? 0u : 1u) && !bus && slot == 16 && reg + n <= 256 &&
                (n == 1 || n == 2 || n == 4)) { /* both functions decode their own configuration space */
                uint32_t value = wr ? (uint32_t)pt_read_le(b, n) : 0;
                uint32_t input = value;
                if (fn > 1 || pt_vsa100_pair_config(&vsa, fn, reg, n, wr, &value) != PT_VSA_OK)
                    value = UINT32_MAX;
                if (wr)
                    vsa_view_update();
                if (vsa_rec_file && wr && fn < 2) {
                    uint32_t rec[3] = {fn | n << 16, reg, input};
                    vsa_rec('C', rec, sizeof rec);
                }
                if (vsa_diagnostics)
                    vsa_trace_new("config", fn, -1, reg, n, wr, input);
                if (!wr)
                    pt_write_le(b, n, value);
                return 1;
            }
            if (voodoo_enabled && bridge == (cpu970 ? 0u : 1u) && !bus && !fn && slot == 16 && reg + n <= 256 &&
                (n == 1 || n == 2 || n == 4)) { /* the card decodes its own configuration space */
                uint32_t value = wr ? (uint32_t)pt_read_le(b, n) : 0;
                pt_voodoo1_clock(&voodoo, now_ns());
                if (pt_voodoo1_config(&voodoo, reg, n, wr, &value) != PT_V1_OK)
                    value = UINT32_MAX;
                if (wr)
                    voodoo_move();
                else
                    pt_write_le(b, n, value);
                if (voodoo_log && voodoo_logged++ < 400000)
                    fprintf(voodoo_log, "c%c%u %02x %08x\n", wr ? 'w' : 'r', n, reg,
                            wr ? (uint32_t)pt_read_le(b, n) : value);
                return 1;
            }
            if (bridge != (cpu970 ? 0u : 1u) || bus || fn ||
                (slot != 11 && slot != 12 && !(devices_enabled && slot == 13) && !(RADEON_ON_BUS && slot == 14) &&
                 !(network_enabled && slot == 15)) ||
                reg + n > 256) {
                if (!wr)
                    memset(b, 255, n);
                return 1;
            }
            for (unsigned i = 0; i < nbars; i++) {
                PtBar *bar = &bars[i];
                if (bar->slot != slot || reg >= bar->reg + 4 || reg + n <= bar->reg)
                    continue;
                if (wr) {
                    if (reg == bar->reg && n == 4 && pt_read_le(b, 4) == UINT32_MAX)
                        bar->probe = 1;
                    else {
                        uint8_t bytes[4];
                        pt_write_le(bytes, 4, bar->base);
                        for (unsigned k = 0; k < n; k++)
                            if (reg + k >= bar->reg && reg + k < bar->reg + 4)
                                bytes[reg + k - bar->reg] = b[k];
                        bar->probe = 0;
                        relocate_bar(i, pt_read_le(bytes, 4));
                    }
                } else {
                    memcpy(b, config[slot] + reg, n);
                    uint8_t bytes[4];
                    pt_write_le(bytes, 4, (bar->probe ? ~(bar->size - 1) : bar->base) | bar->flags);
                    for (unsigned k = 0; k < n; k++)
                        if (reg + k >= bar->reg && reg + k < bar->reg + 4)
                            b[k] = bytes[reg + k - bar->reg];
                }
                if (wr && radeon && slot == 14)
                    radeon_configure();
                return 1;
            }
            if (wr)
                for (unsigned i = 0; i < n; i++) {
                    uint8_t mask = cfgmask[slot][reg + i];
                    config[slot][reg + i] = (config[slot][reg + i] & ~mask) | (b[i] & mask);
                }
            else
                memcpy(b, config[slot] + reg, n);
            if (wr && slot == 11)
                pt_agp_update(&agp, config[11], reg, n);
            if (wr && radeon && (slot == 11 || slot == 14))
                radeon_configure();
            return 1;
        }
    }
    return 0;
}
static uint32_t uninorth_clock; /* UniNorth register 20h */
/* Accesses to the board's PCI memory windows (mac-io, Radeon, network card): routes them to the device that owns
 * the address. */
static int board_access(void *base, uint32_t offset, uint8_t *b, unsigned n, int wr) {
    uint32_t a = (uint32_t)(uintptr_t)base + offset;
    if (((uintptr_t)base == 0x80000000u && !(config[12][4] & 2)) ||
        ((uintptr_t)base == 0x80080000u && !(config[13][4] & 2))) {
        if (!wr)
            memset(b, 255, n);
        return -1;
    }
    int known = 1;
    uint64_t value = wr ? pt_read_be(b, n) : 0;
    if (cpu1 && wr && n == 1 && (uintptr_t)base == 0x80000000u && (offset == 0x5c || offset == 0x73))
        smp_gpio(pt_smp_self() ? cpu1 : cpu0, offset, b[0]); /* and on to the GPIO model, as any write */
    if (a == 0xf0000510 && n == 2) {
        if (wr)
            pt_fw_select(&fw, value);
        else
            memset(b, 0, n);
    } else if (a == 0xf0000512 && n == 1) {
        if (!wr)
            b[0] = pt_fw_read(&fw);
    } else if (a >= 0xfff04000 && (uint64_t)a + n <= 0xfff08000) {
        pt_nvram_access(&nvram, a - 0xfff04000, b, n, wr);
        if (wr && nvram.store && nvram_at == UINT64_MAX && !nvram_error)
            nvram_at = now_ns();
    } else if (pci_access(a, b, n, wr)) {
    } else if (devices_enabled && (uintptr_t)base == 0x80080000u && n == 4 && !(offset & 3)) {
        if (wr) {
            pt_ohci_write(&peripherals.usb, offset, pt_read_le(b, 4));
            peripherals.service_requested = 1;
        } else
            pt_write_le(b, 4, pt_ohci_read(&peripherals.usb, offset));
    } else if (devices_enabled && (uintptr_t)base == 0x80000000u &&
               pt_devices_macio(&peripherals, offset, b, n, wr, now_ns()) == 0) {
    } else if (devices_enabled && (uintptr_t)base == 0xf8001000u &&
               pt_i2c_access(&peripherals.i2c[1], offset, b, n, wr) == 0) {
    } else if (a == 0xf8000020 && n == 4) {
        /* UniNorth's clock control (big-endian): the cells' clock enables, bit 1 the Ethernet cell's. The bits are kept
         * and nothing follows them: a cell here runs whether or not its clock is enabled. MacTest Pro's Ethernet
         * test sets bit 1 and fails unless it reads back set. */
        if (wr)
            uninorth_clock = (uint32_t)value;
        else
            pt_write_be(b, 4, uninorth_clock);
    } else if (a >= 0x80040000 && a <= 0x8007f0fc && n == 4) {
        if (wr)
            pt_pic_write(&pic, a - 0x80040000, pt_read_le(b, n));
        else
            pt_write_le(b, n, pt_pic_read(&pic, a - 0x80040000));
    } else if (((a >= 0x80013000 && a < 0x80013040) || (a >= 0x80012000 && a < 0x80012008)) && n == 1) {
        unsigned legacy = a < 0x80013000;
        unsigned ch = legacy ? (a >> 1) & 1 : (a >> 5) & 1, data = legacy ? (a >> 2) & 1 : (a >> 4) & 1;
        if (data) {
            if (wr) {
                putchar(b[0]);
                fflush(stdout);
                scc_txip[ch] = 1;
            } else {
                poll_rx();
                b[0] = rx < 0 ? 0 : (uint8_t)rx;
                rx = -1;
            }
        } else {
            if (wr) {
                unsigned r = scc_reg[ch], cmd = b[0] >> 3 & 7;
                if (r) {
                    scc_wr[ch][r] = b[0];
                    if (r == 9) { /* one WR9 for both channels; its channel resets clear the interrupt enables */
                        scc_wr[ch ^ 1][9] = b[0];
                        for (unsigned k = 0; k < 2; k++)
                            if (b[0] & (k ? 0x80 : 0x40))
                                scc_wr[k][1] = scc_txip[k] = 0;
                    }
                    scc_reg[ch] = 0;
                } else {
                    scc_reg[ch] = (b[0] & 7) | (cmd == 1 ? 8 : 0); /* WR0: pointer; command 1 "point high" */
                    if (cmd == 5)
                        scc_txip[ch] = 0; /* reset Tx int pending */
                }
            } else {
                poll_rx();
                unsigned r = scc_reg[ch];
                b[0] = r == 1 ? 1 : r == 3 ? (ch ? scc_rr3() : 0) : r ? 0 : 4 | (rx >= 0);
                scc_reg[ch] = 0;
            }
        }
        scc_irq();
    } else {
        known = 0;
        /* Absent ATA devices return floating bus, other unimplemented
         * macio controls read zero. Every such access is in the trace. */
        if (!wr)
            memset(b, (a >= 0x80020000 && a < 0x80022000) ? 255 : 0, n);
    }
    return known ? 0 : -1;
}
static void radeon_configure(void) {
    for (unsigned i = 0; i < nbars; i++)
        if (bars[i].slot == 14)
            pt_write_le(config[14] + bars[i].reg, 4, bars[i].base | bars[i].flags);
    pt_radeon_config(radeon, config[14], &agp);
}
/* Maps or unmaps the Radeon's VRAM aperture straight into the guest, so CPU access to the frame buffer avoids
 * exits. */
static void radeon_direct_map(void *opaque, uint8_t *ptr, size_t n, int enable) {
    CPU *c = opaque;
    if (!enable) {
        if (vram_mapped) {
            pt_hv_unmap(vram_mapped, radeon_mapped_bytes);
            vram_mapped = 0;
            radeon_mapped_bytes = 0;
            c->npreg = 3;
        }
        return;
    }
    /* enable 2 = guarded (Ptolemy's frontend): stage-2 only, no interpreter alias (interpreter accesses keep trapping) */
    if (enable >= 2) {
        if (vram_mapped)
            return;
        uint32_t at = bars[2].base + (enable == 3 ? (uint32_t)n : 0); /* 3: aperture 1 (8/16-bit framebuffer) */
        pt_hv_map(ptr, at, n, 0);
        vram_mapped = at;
        radeon_mapped_bytes = n;
        return;
    }
    pt_hv_map(ptr, bars[2].base, n, 0);
    vram_mapped = bars[2].base;
    radeon_mapped_bytes = n;
    c->preg[3] = (PRegion){bars[2].base, n, ptr, 0};
    c->npreg = 4;
    /* IPA and PPC mappings do not change. Stage-2 unmap performs the host TLB
     * invalidation; do not flush the entire PPC JIT on each mapping grant. */
}
static void radeon_irq(void *opaque, int level) {
    (void)opaque;
    pt_pic_line(&pic, 0x1d, 0, level);
}
/* Guarded direct VRAM of Ptolemy's frontend. Protection of aperture-0 groups; nothing mapped means every
 * access traps already. The device's fault route runs on stage-2 faults inside the mapping, before the device route. */
static int radeon_vram_protect(void *opaque, uint64_t off, uint64_t n, unsigned prot) {
    (void)opaque;
    if (!vram_mapped)
        return 0;
    if (off > radeon_mapped_bytes || n > radeon_mapped_bytes - off)
        return -1;
    return pt_hv_protect(vram_mapped + off, n, prot);
}
static int board_guard(CPU *c, uint32_t ipa, uint64_t far, int write, uint64_t pc, uint32_t in) {
    (void)c;
    if (vsa_view_bytes && ipa - vsa_view_at < vsa_view_bytes)
        return vsa_guard(ipa - vsa_view_at, write, pc);
    if (vsa_lfb3d_at && ipa - vsa_lfb3d_at < 0x1000000u)
        return vsa_lfb3d_fault(ipa - vsa_lfb3d_at, write);
    if (!vram_fault || !vram_mapped || ipa < vram_mapped || (uint64_t)ipa - vram_mapped >= radeon_mapped_bytes)
        return 0;
    return vram_fault(vram_fault_device, (uint64_t)ipa - vram_mapped, far, write, pc, in);
}
static void radeon_vram_guard(void *opaque, int (*fault)(void *, uint64_t, uint64_t, int, uint64_t, uint32_t),
                              void *device) {
    CPU *c = opaque;
    vram_fault = fault;
    vram_fault_device = device;
    c->env_guard = fault || vsa_view_bytes || vsa_lfb3d_at ? board_guard : NULL;
    if (cpu1)
        cpu1->env_guard = c->env_guard;
}
/* A Radeon write reached guest RAM (CP write-back, 2D into GART). The CPU keeps its lwarx reservation as an
 * EA, so it is dropped conservatively on any device write: a spurious stwcx. failure is architecturally allowed. */
/* With the CP thread this runs beside the vCPU: a racing stwcx. may still succeed against a write-back slot (no driver
 * uses lwarx/stwcx. there); the store itself is atomic. */
static void radeon_ram_written(void *opaque, uint64_t pa, size_t n) {
    CPU *c = opaque;
    (void)pa;
    (void)n;
#ifdef PT_ENABLE_970
    if (c->is970) {
        if (ppc970_owner_write(c->bus970, pa, n)) {
            c->halted = 1;
            c->exit_code = 74;
        }
        return;
    }
#endif
    __atomic_store_n(&c->reserve, 0, __ATOMIC_RELAXED);
}
#ifdef PT_ENABLE_970
/* 970 bring-up: tells Optics before a CPU access to guest RAM that the GPU may also use. */
static int radeon_ram970(CPU *c, uint64_t pa, unsigned n, int write) {
    (void)c;
    if (!radeon || pa >= guest_ram_bytes)
        return 0;
    /* No concurrent CP or direct guest-RAM GPU stores in this bring-up profile. */
    int e = optics_frontend_ram_before(radeon, pa, n, write);
    if (e != EAGAIN)
        return e;
    uint64_t start = now_ns();
    while (e == EAGAIN) {
        pt_radeon_service(radeon, now_ns());
        if (now_ns() - start > 5000000000ull) {
            fprintf(stderr, "970 RAM/GPU ownership did not retire\n");
            return EIO;
        }
        struct timespec delay = {0, 100000};
        nanosleep(&delay, NULL);
        e = optics_frontend_ram_before(radeon, pa, n, write);
    }
    return e;
}
#endif
/* A register write while the Radeon's service is not due for long: there may be work for the CP now, and the service
 * is its backstop (a wake the CP thread missed), so by the millisecond again. Either CPU, under the CPUs' lock. */
static void gpu_soon(void) {
    if (!gpu_late)
        return;
    gpu_late = 0;
    gpu_at = now_ns() + 1000000;
    schedule_alarm();
}
/* Development: how often the guest read and wrote each register of the card's MMIO BAR, printed at the stop - the
 * footprint of a driver this engine did not write (Mac OS 9's ATI Resource Manager, part B). */
static uint32_t radeon_seen[2][0x4000];
static int radeon_access(void *opaque, uint32_t off, uint8_t *b, unsigned n, int wr) {
    if ((uintptr_t)opaque != 2 && off < 0x10000) /* counted with memory decode off too */
        radeon_seen[wr ? 1 : 0][off >> 2]++;
    if (!(config[14][4] & 2)) {
        if (!wr)
            memset(b, 255, n);
        return -1;
    }
    int e = (uintptr_t)opaque == 2 ? pt_radeon_vram(radeon, off, b, n, wr) : pt_radeon_mmio(radeon, off, b, n, wr);
    if (wr && (uintptr_t)opaque != 2)
        gpu_soon();
    if (e && !wr)
        memset(b, 0, n);
    return e ? -1 : 0;
}
/* Legacy I/O port accesses: the network card's I/O BAR when it is enabled, otherwise nothing answers. */
static int isa_access(void *opaque, uint32_t port, uint8_t *b, unsigned n, int wr) {
    port += (uint32_t)(uintptr_t)opaque;
    int r = -1;
    if (network_enabled && (config[15][4] & 1))
        for (unsigned i = 0; i < nbars; i++) {
            PtBar *bar = &bars[i];
            if (bar->slot == 15 && (bar->flags & 1) && port >= bar->base &&
                (uint64_t)port + n <= (uint64_t)bar->base + bar->size) {
                return network_access(NULL, port - bar->base, b, n, wr);
            }
        }
    if (vsa_enabled)
        for (unsigned fn = 0; fn < 2; fn++) {
            const uint32_t *cfg = vsa_chip[fn].pci;
            uint32_t base = cfg[0x18 / 4] & ~3u, size = 256u << (cfg[0x48 / 4] >> 8 & 3);
            if ((cfg[1] & 1) && port - base < size && n <= 4) { /* the driver moves I/O decode between the two */
                uint32_t value = wr ? (uint32_t)pt_read_le(b, n) : 0;
                int rc = vsa_call(fn, 2, port - base, n, wr, &value);
                if (!wr)
                    pt_write_le(b, n, rc == PT_VSA_OK ? value : UINT32_MAX);
                return rc == PT_VSA_OK ? 0 : -1;
            }
        }
    if (radeon && (config[14][4] & 1)) {
        if (port >= bars[4].base && (uint64_t)port + n <= bars[4].base + bars[4].size) {
            r = pt_radeon_mmio(radeon, port - bars[4].base, b, n, wr);
            if (wr)
                gpu_soon();
        }
        else
            r = pt_radeon_port(radeon, port, b, n, wr);
    }
    if (r && !wr)
        memset(b, 255, n);
    return r;
}
static int network_access(void *opaque, uint32_t offset, uint8_t *bytes, unsigned n, int write) {
    unsigned decode = opaque ? 2 : 1;
    if (!(config[15][4] & decode)) {
        if (!write)
            memset(bytes, 255, n);
        return -1;
    }
    if (network_gmac) {
        network_gem.bus_master = !!(config[15][4] & 4);
        return pt_net_gem_access(&network_gem, offset, bytes, n, write) ? -1 : 0;
    }
    network.bus_master = !!(config[15][4] & 4);
    return pt_net_rtl_access(&network, offset, bytes, n, write) ? -1 : 0;
}
static void add_network_regions(void) {
    if (network_gmac) { /* one memory BAR, 2 MiB */
        PtRegion registers = {0x80200000u, PT_GEM_BAR_SIZE, network_access, (void *)1, "gmac-mmio"};
        bars[nbars++] = (PtBar){15, 0x10, PT_GEM_BAR_SIZE, 0, registers.base, 0, bus.count};
        if (pt_bus_add(&bus, registers))
            fatal("network BAR");
        pt_write_le(config[15] + 0x10, 4, registers.base);
        return;
    }
    if (!radeon_enabled) {
        PtRegion isa = {0xf2000000u, 0x10000, isa_access, NULL, "isa-io"};
        if (pt_bus_add(&bus, isa))
            fatal("network I/O window");
    }
    bars[nbars++] = (PtBar){15, 0x10, 0x100, 1, 0x2000, 0, UINT32_MAX};
    bars[nbars++] = (PtBar){15, 0x14, 0x100, 0, 0x800a0000u, 0, bus.count};
    PtRegion memory = {0x800a0000u, 0x100, network_access, (void *)1, "rtl8139-mmio"};
    if (pt_bus_add(&bus, memory))
        fatal("network BAR");
    pt_write_le(config[15] + 0x10, 4, 0x2001);
    pt_write_le(config[15] + 0x14, 4, memory.base);
}
static void add_pci_io_region(void) {
    if (cpu970) {
        /* AppleMacRiscPCI derives config ports from the OF I/O base. Keep
         * fw_cfg's three bytes separate from the G5 PCI port aperture. */
        PtRegion low = {0xf0000000u, 0x510, isa_access, NULL, "pci-io-low"};
        PtRegion high = {0xf0000513u, 0x10000 - 0x513, isa_access, (void *)0x513, "pci-io-high"};
        if (pt_bus_add(&bus, low) || pt_bus_add(&bus, high))
            fatal("G5 PCI I/O window");
    } else {
        PtRegion r = {0xf2000000u, 0x10000, isa_access, NULL, "isa-io"};
        if (pt_bus_add(&bus, r))
            fatal("PCI I/O window");
    }
}
static void trace_line(const typeof(ring[0]) *e) {
    fprintf(trace,
            "{\"seq\":%llu,\"host_ns\":%llu,\"guest_TB\":%llu,\"pc\":%u,\"pa\":%u,\"size\":%d,\"rw\":\"%c\",\"value\":%llu,\"known\":%s}\n",
            (unsigned long long)e->seq, (unsigned long long)e->ns, (unsigned long long)e->tb, e->pc, e->pa, e->n,
            e->wr ? 'w' : 'r', (unsigned long long)e->val, e->known ? "true" : "false");
    trace_written++;
}
/* Every guest MMIO access ends here (JIT stage-2 faults and interpreter accesses): ROM writes are ignored, the rest
 * goes to the device bus. */
static void mmio(CPU *c, uint32_t a, uint8_t *b, int n, int wr) {
    uint64_t value = wr ? pt_read_be(b, n) : 0;
    /* JIT stage-2 permission faults and interpreter ROM stores converge here. */
    int rom_write = wr && pmem(c, a, n) && !pmem_write(c, a, n);
    uint64_t t0 = audio_stats > 0 ? host_ns() : 0;
    int known = rom_write || pt_bus_access(&bus, a, b, n, wr) == 0;
    if (audio_stats > 0) {
        uint64_t d = host_ns() - t0;
        if (d > mmio_max) {
            mmio_max = d;
            mmio_max_pa = a;
        }
    }
    /* Bounded diagnostic capture, never a silent claim of a complete trace. */
    if (trace && (tail || (trace_written < 100000 && trace_keep(a, c->pc)))) {
        uint64_t now = now_ns();
        clock_move(&clock_model, now);
        typeof(ring[0]) e = {seq,
                             now,
                             pt_clock_tb(&clock_model),
                             wr ? value : pt_read_be(b, n),
                             c->pc,
                             a,
                             (uint8_t)n,
                             (uint8_t)wr,
                             (uint8_t)known};
        if (tail)
            ring[seq % TAIL] = e;
        else
            trace_line(&e);
    }
    seq++;
    /* Status/data reads can acknowledge IRQ or complete PIO. Defer service to
     * the CPU scheduling boundary; never recurse into devices from MMIO. */
    if ((devices_enabled && peripherals.service_requested) || (wr && a >= 0xfff04000 && a < 0xfff08000 && nvram.store)) {
        if (c == cpu1)
            kick(cpu0); /* the devices are the first CPU's, and it may sleep past the millisecond */
        else
            atomic_store_explicit(&c->irq, 1, memory_order_release);
    }
}
/* Registers the board's MMIO ranges (mac-io, fw_cfg, PCI bridges, Radeon) on the device bus. */
static void bus_init(void) {
    static const struct {
        uint32_t base;
        uint64_t size;
        const char *name;
    } ranges[] = {{0x80000000, 0x80000, "macio"},
                  {0xf0000510, 3, "fw_cfg"},
                  {0xfff04000, 0x4000, "nvram"},
                  {0xf0800000, 0x1000, "agp-config-index"},
                  {0xf0c00000, 0x1000, "agp-config-data"},
                  {0xf2800000, 0x1000, "pci-config-index"},
                  {0xf2c00000, 0x1000, "pci-config-data"},
                  {0xf4800000, 0x1000, "internal-pci-index"},
                  {0xf4c00000, 0x1000, "internal-pci-data"},
                  {0xf8000000, 0x1000, "uninorth-control"},
                  {0xf8001000, 0x80, "uninorth-i2c"}};
    for (unsigned i = 0; i < sizeof ranges / sizeof ranges[0]; i++) {
        if (i == 0)
            bars[0].region = bus.count;
        PtRegion r = {ranges[i].base, ranges[i].size, board_access, (void *)(uintptr_t)ranges[i].base, ranges[i].name};
        if (cpu970 && r.base == 0xf8000000)
            r.size = 0x80000;
        if (cpu970 && r.base == 0xf8001000)
            continue; /* inside the G5 bridge's block */
        if (pt_bus_add(&bus, r)) {
            fprintf(stderr, "Invalid memory map\n");
            exit(2);
        }
    }
}
static void add_usb_region(void) {
    bars[1].region = bus.count;
    PtRegion r = {bars[1].base, bars[1].size, board_access, (void *)(uintptr_t)0x80080000u, "ohci"};
    if (pt_bus_add(&bus, r)) {
        fprintf(stderr, "Invalid OHCI region\n");
        exit(2);
    }
}
static void add_radeon_regions(void) {
    nbars = 5;
    bars[2] = (PtBar){14, 0x10, radeon_memory.aperture, 8, radeon_memory.base, 0, bus.count};
    bars[3] = (PtBar){14, 0x18, 0x10000, 0, 0x80090000u, 0, bus.count + 1};
    bars[4] = (PtBar){14, 0x14, 0x100, 1, 0x1000, 0, UINT32_MAX};
    PtRegion fb = {bars[2].base, bars[2].size, radeon_access, (void *)2, "radeon-vram"};
    PtRegion io = {bars[3].base, bars[3].size, radeon_access, (void *)3, "radeon-mmio"};
    if (pt_bus_add(&bus, fb) || pt_bus_add(&bus, io)) {
        fprintf(stderr, "Invalid Radeon regions\n");
        exit(2);
    }
    add_pci_io_region();
}
/* Loads the OpenBIOS ELF image into guest memory at its link addresses. */
static void load_rom(uint8_t *ram, const char *path) {
    int fd = open(path, O_RDONLY);
    struct stat st;
    if (fd < 0 || fstat(fd, &st))
        fatal(path);
    if (st.st_size < 52 || st.st_size > 4 * 1024 * 1024) {
        fprintf(stderr, "Invalid firmware length\n");
        exit(2);
    }
    uint8_t *f = mmap(0, st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (f == MAP_FAILED)
        fatal("firmware mmap");
    if (memcmp(f, "\177ELF\1\2", 6) || pt_read_be(f + 18, 2) != 20) {
        fprintf(stderr, "Expected PPC32 BE ELF\n");
        exit(2);
    }
    uint64_t off = pt_read_be(f + 28, 4), count = pt_read_be(f + 44, 2), entsize = pt_read_be(f + 42, 2);
    if (entsize < 32 || off + count * entsize > (uint64_t)st.st_size) {
        fprintf(stderr, "Invalid ELF program headers\n");
        exit(2);
    }
    for (unsigned i = 0; i < count; i++) {
        const uint8_t *p = f + off + i * entsize;
        if (pt_read_be(p, 4) != 1)
            continue;
        uint64_t src = pt_read_be(p + 4, 4), addr = pt_read_be(p + 12, 4), len = pt_read_be(p + 16, 4),
                 mem = pt_read_be(p + 20, 4);
        if (len > mem || src + len > (uint64_t)st.st_size || addr < 0xfff00000 || addr + mem > (1ull << 32)) {
            fprintf(stderr, "Firmware segment outside ROM\n");
            exit(2);
        }
        memcpy(ram + addr, f + src, len);
    }
    munmap(f, st.st_size);
}
static const char *usb_disk = NULL, *usb_save = NULL;
static int overlay; /* --overlay, in-memory disk overlays */
static const char *rom = 0, *disk = NULL, *nvram_path = NULL, *cd_path = NULL;
int interpreter = 0, audio = 0, product_boot = 0;
unsigned ram_mb = 2048;
const char *boot_device = NULL;
unsigned seconds = 15;
static int cpu_given;
/* One identity per CPU profile, applied at CPU reset. L1 sizes and the 32-byte line come from the
 * ROM's per-PVR table (32 KiB I/D for all three); clocks are board properties (PowerBook5,8, fw_cfg). Only the
 * 7447A models its L2: L2CR enabled as the PowerBook firmware leaves it (XNU init745X keys the 512 KiB L2 on L2E). */
static const struct {
    const char *name;
    uint32_t pvr, l2cr;
} cpus[] = {{"750", 0x00080301, 0},
            {"7400", 0x000c0209, 0},
            {"7447a", 0x80030102, 0x80000000u},
            {"7455", 0x80010303, 0x80000000u}}; /* Power Mac G4 (Mirrored Drive Doors): 256 KiB L2 on the chip */
#ifdef PT_ENABLE_970
static uint64_t ticks970(CPU *c) {
    (void)c;
    return now_ns() / 40;
}
static int mmio970(CPU *c, uint64_t address, uint8_t *bytes, int n, int write) {
    if (address >= 0xf8000000 && address < 0xf8080000) {
        int e = pt_g5_bridge_access(&g5_bridge, (uint32_t)address - 0xf8000000, bytes, (unsigned)n, write);
        if (e)
            fprintf(stderr, "G5 bridge refused %s %llx/%d\n", write ? "write" : "read", (unsigned long long)address, n);
        return e;
    }
    if (address >> 32)
        return -1;
    mmio(c, (uint32_t)address, bytes, n, write);
    return 0;
}
/* A reference CPU has no native timer exit. Poll board work at most once per
 * millisecond; DEC is evaluated separately on every architectural boundary. */
static uint32_t irq970(CPU *c, uint32_t ack) {
    static uint64_t due, report;
    uint64_t now = now_ns();
    if (now >= due || atomic_load(&stand_stop)) {
        irq(c, ack);
        due = now + 1000000;
        if (env_on("PT_970_TRACE") && now >= report) {
            fprintf(stderr,
                    "970 progress: pc=%016llx instructions=%llu sdr1=%016llx srr0=%016llx srr1=%016llx dar=%016llx dsisr=%08x\n",
                    (unsigned long long)ppc_pc64(c), (unsigned long long)c->icount,
                    (unsigned long long)ppc_spr64(c, SPR_SDR1), (unsigned long long)ppc_spr64(c, SPR_SRR0),
                    (unsigned long long)ppc_spr64(c, SPR_SRR1), (unsigned long long)ppc_spr64(c, SPR_DAR),
                    c->spr[SPR_DSISR]);
            report = now + 5000000000ull;
        }
    }
    return pt_pic_output(&pic) ? PEND_EXT : 0;
}
#endif
static unsigned cpu_model;
static int machine(void);
static void stop_signal(int sig) {
    (void)sig;
    atomic_store(&stand_stop, 1);
} /* SIGTERM/SIGINT stop in order, with statistics */
static void pause_signal(int sig) {
    atomic_store(&pause_request, sig == SIGUSR1);
} /* SIGUSR1 pause, SIGUSR2 resume (tests, headless) */
/* The resolved run configuration, printed once by the machine thread after CLI parsing, product defaults and the
 * window's EDID mode choice: the record a result is tied to. */
static int main_argc;
static char **main_argv;
static void print_config(void) {
    extern char **environ;
    static const char *const pre[] = {"PT_", "OPTICS_", "MTL_"};
    fprintf(stderr, "ptolemy config: pvr=%08x args:", cpu970 ? 0x00440100 : cpus[cpu_model].pvr);
    for (int i = 1; i < main_argc; i++)
        fprintf(stderr, " %s", main_argv[i]);
    fprintf(stderr, " env:");
    for (char **e = environ; *e; e++)
        for (unsigned k = 0; k < sizeof pre / sizeof *pre; k++)
            if (!strncmp(*e, pre[k], strlen(pre[k]))) {
                fprintf(stderr, " %s", *e);
                break;
            }
    fputc('\n', stderr);
}
/* Parses the command line, builds the machine (memory, devices, firmware, window), runs the CPU until it stops,
 * then reports and cleans up. */
int main(int argc, char **argv) {
    main_argc = argc;
    main_argv = argv;
    const char *edid = getenv("PT_EDID_MODE");
    char *edid_mode = edid ? strdup(edid) : NULL;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--rom") && i + 1 < argc)
            rom = argv[++i];
        else if (!strcmp(argv[i], "--seconds") && i + 1 < argc) {
            char *end;
            unsigned long t = strtoul(argv[++i], &end, 10);
            if (end == argv[i] || argv[i][0] < '0' || argv[i][0] > '9' || *end || t > 3600)
                return 2;
            seconds = t;
        } else if (!strcmp(argv[i], "--trace") && i + 1 < argc) {
            int fd = open(argv[++i], O_WRONLY | O_CREAT | O_EXCL, 0600);
            if (fd < 0 || !(trace = fdopen(fd, "w")))
                fatal("trace");
            {
                const char *r = getenv("PT_TRACE_RANGE");
                unsigned k = 0;
                int used = 0;
                while (r && k < 4 && sscanf(r, "%x-%x%n", &trace_range[2 * k], &trace_range[2 * k + 1], &used) == 2) {
                    k++;
                    r += used;
                    if (*r++ != ',')
                        break;
                }
                if (k)
                    trace_ranges = k;
                else {
                    trace_range[0] = 0;
                    trace_range[1] = 0xffffffffu;
                }
                if ((r = getenv("PT_TRACE_PC_BELOW")))
                    trace_pc_below = (unsigned)strtoul(r, NULL, 16);
            }
        } else if (!strcmp(argv[i], "--interpreter"))
            interpreter = 1;
        else if (!strcmp(argv[i], "--nvram") && i + 1 < argc)
            nvram_path = argv[++i];
        else if (!strcmp(argv[i], "--cd") && i + 1 < argc) {
            cd_path = argv[++i];
            devices_enabled = 1;
        } else if (!strcmp(argv[i], "--boot")) {
            product_boot = 1;
            devices_enabled = 1;
        } else if (!strcmp(argv[i], "--boot-device") && i + 1 < argc)
            boot_device = argv[++i];
        else if (!strcmp(argv[i], "--ram-mb") && i + 1 < argc) {
            char *end;
            unsigned long value = strtoul(argv[++i], &end, 10);
            if (*end || value > 2048 || pt_board_ram(value, &guest_ram_bytes))
                return 2;
            ram_mb = value;
        } else if (!strcmp(argv[i], "--devices"))
            devices_enabled = 1;
        else if (!strcmp(argv[i], "--cpu") && i + 1 < argc) {
            const char *v = argv[++i];
            cpu_given = 1;
#ifdef PT_ENABLE_970
            if (!strcmp(v, "970mp")) {
                cpu970 = interpreter = 1;
                continue;
            }
#endif
            for (cpu_model = 0; cpu_model < sizeof cpus / sizeof *cpus && strcmp(v, cpus[cpu_model].name); cpu_model++)
                ;
            if (cpu_model == sizeof cpus / sizeof *cpus)
                return 2;
        } else if (!strcmp(argv[i], "--radeon")) {
            radeon_enabled = devices_enabled = 1;
        } else if (!strcmp(argv[i], "--radeon-fast")) {
            radeon_fast = radeon_enabled = devices_enabled = 1;
        } else if (!strcmp(argv[i], "--vram-mb") && i + 1 < argc) {
            char *end;
            unsigned long value = strtoul(argv[++i], &end, 10);
            if (*end || (value != 64 && value != 128 && value != 256) || !pt_gpu_memory((unsigned)value, &radeon_memory)) {
                fprintf(stderr, "mac99 supports --vram-mb 64, 128 or 256; larger VRAM needs a different board map\n");
                return 2;
            }
        } else if (!strcmp(argv[i], "--of") && i + 1 < argc && n_of_vars < 16 && strchr(argv[i + 1], '='))
            of_vars[n_of_vars++] = argv[++i];
        else if (!strcmp(argv[i], "--boot-cd"))
            boot_cd = 1;
        else if (!strcmp(argv[i], "--usb-disk") && i + 1 < argc) {
            usb_disk = argv[++i];
            devices_enabled = 1;
        } else if (!strcmp(argv[i], "--disk") && i + 1 < argc) {
            devices_enabled = 1;
            disk_rw = argv[++i];
        } else if (!strcmp(argv[i], "--window")) {
            window_mode = devices_enabled = 1;
        } else if (!strcmp(argv[i], "--input-script") && i + 1 < argc) {
            if (!(script = fopen(argv[++i], "r")))
                fatal("input script");
        } else if (!strcmp(argv[i], "--shots") && i + 2 < argc) {
            shot_dir = argv[++i];
            if (prepare_shot_dir(shot_dir)) {
                perror(shot_dir);
                return 1;
            }
            shot_period = strtoull(argv[++i], NULL, 10) * 1000000000ull;
            if (!shot_period)
                return 2;
        } else if (!strcmp(argv[i], "--voodoo")) { /* a Mac OS 9 machine: Glide exists there only */
            voodoo_enabled = 1;
        } else if (!strcmp(argv[i], "--voodoo5") && i + 1 < argc) { /* a Mac OS 9 machine's one card */
            FILE *f = fopen(argv[++i], "rb");
            vsa_rom_size = f ? fread(vsa_rom, 1, sizeof vsa_rom, f) : 0;
            if (!f || !vsa_rom_size || !feof(f) || memcmp(vsa_rom, "Joy!peffpwpc", 12))
                fatal("--voodoo5 needs the card's PEF driver (64 KiB at most)");
            fclose(f);
            vsa_enabled = radeon_enabled = devices_enabled = 1;
            vsa_pc_hook = pt_hv_mmio_ppc;
        } else if (!strcmp(argv[i], "--voodoo5-second")) { /* with --voodoo5: the Radeon on the bus too */
            vsa_second = 1;
        } else if (!strcmp(argv[i], "--pointer-as-mouse")) { /* a Mac OS X 10.2 machine (hid.h) */
            pointer_as_mouse = 1;
        } else if (!strcmp(argv[i], "--radeon-id") && i + 1 < argc) {
            radeon_id = argv[++i];
            setenv("PT_RADEON_ID", radeon_id, 1); /* Optics reads it: the R200 3D path (src/optics/r200.h) */
        } else if (!strcmp(argv[i], "--network-gmac")) { /* Mac OS X 10.2 and Mac OS 9 machines: no RTL8139 driver there */
            network_gmac = 1;
        } else if (!strcmp(argv[i], "--audio")) {
            devices_enabled = 1;
            audio = 1;
        } else if (!strcmp(argv[i], "--network-user"))
            network_user_enabled = devices_enabled = 1;
        else if (!strcmp(argv[i], "--network-shared"))
            network_shared = devices_enabled = 1;
        else if (!strcmp(argv[i], "--network-socket") && i + 1 < argc) {
            network_socket = argv[++i];
            devices_enabled = 1;
        } else if (!strcmp(argv[i], "--agent-socket") && i + 1 < argc)
            agent_socket = argv[++i];
        else if (!strcmp(argv[i], "--disk-readonly") && i + 1 < argc) {
            devices_enabled = 1;
            disk = argv[++i];
        } else if (!strcmp(argv[i], "--overlay"))
            overlay = 1;
        else if (!strcmp(argv[i], "--usb-save") && i + 1 < argc)
            usb_save = argv[++i];
        else {
            fprintf(stderr,
                    "Usage: %s --rom FILE [--seconds N] [--trace NEW.jsonl] [--interpreter] [--devices] [--voodoo] [--pointer-as-mouse] [--network-gmac] [--disk-readonly RAW] [--audio] [--network-shared | --network-socket PATH | --network-user] [--nvram FILE] [--ram-mb 512..2048] [--boot] [--boot-device OF-PATH] [--cd RAW-ISO-OR-RDISK] [--radeon | --radeon-fast] [--vram-mb 128|256] [--radeon-id 4966] [--cpu 750|7400|7447a|7455] [--usb-disk CLONED-RAW] [--input-script FILE] [--agent-socket PRIVATE-PATH] [--shots DIR SECONDS] [--window] [--of NAME=VALUE]... [--boot-cd] [--disk CLONED-RAW] [--overlay] [--usb-save NEW-RAW]\n",
                    argv[0]);
            return 2;
        }
    }
    if (network_shared + (network_socket != NULL) + network_user_enabled > 1) {
        fprintf(stderr, "Choose one network backend\n");
        return 2;
    }
    const char *netflag = getenv("PT_DEV_NET");
    network_enabled = (network_shared || network_socket || network_user_enabled) && (!netflag || !strcmp(netflag, "1"));
    if ((network_shared || network_socket || network_user_enabled) && !network_enabled)
        fprintf(stderr, "network: disabled by PT_DEV_NET\n");
    network_gmac = network_enabled && (network_gmac || (getenv("PT_NET_GMAC") && !strcmp(getenv("PT_NET_GMAC"), "1")));
    if (vsa_enabled && (voodoo_enabled || cpu970)) {
        fprintf(stderr, "--voodoo5: slot 16 of a G4 machine, without --voodoo\n");
        return 2;
    }
    if (window_mode && !radeon_enabled) {
        radeon_enabled = 1;
        radeon_fast = !cpu970;
    } /* the window always shows the Radeon path */
    if (usb_save && (!overlay || !usb_disk)) {
        fprintf(stderr, "--usb-save needs --overlay and --usb-disk\n");
        return 2;
    }
    if (!rom) {
        fprintf(stderr, "--rom FILE is required\n");
        return 2;
    }
    if (cpu970 && (radeon_fast || network_enabled || product_boot)) {
        fprintf(stderr,
                "970MP bring-up requires trapped --radeon; fast VRAM, network and the product profile are refused\n");
        return 2;
    }
    tail = getenv("PT_TRACE_TAIL") != NULL;
    /* PT_CHECK copies CPU and invokes SPR callbacks for its reference CPU.
     * That is not safe with this asynchronous timer and shared device state. */
    if (env_on("PT_CHECK")) {
        fprintf(stderr, "PT_CHECK is unsupported in the live firmware harness; use the engine regression fixtures\n");
        return 2;
    }
    _Static_assert(sizeof(_Atomic uint32_t) == 4 && ATOMIC_INT_LOCK_FREE == 2,
                   "JIT IRQ ABI requires a lock-free 32-bit cell");
    if (window_mode && !cpu_given)
        cpu_model = 2;
    if (window_mode) {
        /* A window always offers the host end of Ptolemy Tools, in a private per-process socket; the Tools agent in
         * the guest starts on and keeps Stop visible. */
        static char tools_socket[104];
        /* PT_AGENT_HOME: the folder for it in place of HOME (iOS: a relative one, the container's path being longer
         * than a socket's may be) */
        const char *home = getenv("PT_AGENT_HOME") ? getenv("PT_AGENT_HOME") : getenv("HOME");
        if (!agent_socket && home &&
            snprintf(tools_socket, sizeof tools_socket, "%s/.ptolemy-agent", home) < (int)sizeof tools_socket) {
            mkdir(tools_socket, 0700);
            size_t n = strlen(tools_socket);
            if (snprintf(tools_socket + n, sizeof tools_socket - n, "/window.%d", (int)getpid()) <
                (int)(sizeof tools_socket - n)) {
                unlink(tools_socket);
                agent_socket = tools_socket;
                agent_default = 1;
            }
        }
        PtStandWindow w = {machine,      &peripherals.input, &stand_stop, &pause_request, &radeon,
                           agent_socket, &pointer_mailbox,   &agent,      media_change,   &hw_cursor, &user_shot};
        int rc = pt_stand_window_main(&w);
        if (rc != PT_EXIT_RESTART)
            return rc;
        /* Restart: machine() has closed disks, NVRAM, devices and the GPU; a fresh process gets a fresh
         * HVF VM, RAM and device state without a re-entry path through this file's one-shot globals. An --overlay
         * disk lives only in this process's memory, so restarting would discard the guest's writes: stop instead. */
        if (overlay) {
            fprintf(stderr, "Restart: not available with --overlay (guest disk writes are only in memory); stopped\n");
            return rc;
        }
        const char *policy =
                getenv("PT_RESTART"); /* exit: a launcher continues itself (e.g. after the Tiger installer) */
        if (policy && !strcmp(policy, "exit")) {
            fprintf(stderr, "Restart: exit %d as PT_RESTART=exit asks\n", rc);
            return rc;
        }
        if (edid_mode)
            setenv("PT_EDID_MODE", edid_mode, 1);
        else
            unsetenv("PT_EDID_MODE"); /* the window may have rewritten it */
        char path[PATH_MAX];
        uint32_t size = sizeof path;
        if (!_NSGetExecutablePath(path, &size)) {
            fprintf(stderr, "Restart: re-executing %s\n", path);
            fflush(NULL);
            execv(path, argv);
        }
        perror("Restart");
        return rc;
    }
    return machine();
}
/* The vCPU belongs to the thread that creates it: everything from here runs on the machine thread. */
/* PT_IDLE_POLL, microseconds (200 when not set): with two CPUs, how long at most an idle CPU looks for its wake-up
 * before its thread sleeps (pt_event_poll). A guest thread that hands work to the other CPU - a contended mutex -
 * otherwise waits every time for the host to wake that CPU's thread, and the pair runs several times slower than with
 * CPUs that never sleep. 0: a CPU sleeps at once, as before, also when it waits for the engine's lock (pt_smp_look).
 * A machine with one CPU is not changed. */
static uint64_t idle_poll_ns(void) {
    const char *v = getenv("PT_IDLE_POLL");
    return v ? strtoull(v, 0, 10) * 1000 : 200000;
}
/* Open Firmware words that attach the display NDRV (fw_cfg item 0x8010) to the "screen" node and run:
 *   ptb ( -- byte )      read one byte from the fw_cfg data port (0xf0000512)
 *   ptn ( -- addr len )  select fw_cfg item 0x8010 (the display driver), read its 32-bit little-endian
 *                        length, then that many bytes into newly allocated memory
 *   ptd ( -- )           attach those bytes to the "screen" node as driver,AAPL,MacOS,PowerPC
 * The start of the engine's own boot-command, and of the one given with --of for Mac OS 9 (PT_DISPLAY_NDRV=classic). */
static const char ndrv_attach[] =
        ": ptb h# f0000512 c@ ; "
        ": ptn h# 8010 h# f0000510 w! "
        "ptb ptb h# 8 lshift or ptb h# 10 lshift or ptb h# 18 lshift or "
        "dup alloc-mem swap 2dup bounds ?do ptb i c! loop ; "
        ": ptd ptn \" screen\" find-package if >r encode-bytes \" driver,AAPL,MacOS,PowerPC\" r> encode-property "
        "else 2drop then ; "
        "ptd ";
/* Mac OS 9 (with ndrv_attach): Apple's ".AGP" ndrv (System file) binds to a node named uni-north-agp - the AGP host
 * bridge, device 11, which this Open Firmware folds into the bus node - and its init looks up a node with "AGP_Target"
 * (the bridge) and one with "AGP_Master", sizing the aperture by the master's "AGP_Address_Block". Without them AGPLib
 * cannot open ".AGP" and ATI's Resource Manager, which takes the Radeon 9000 as AGP, spins for ever before the Finder. */
static const char agp_os9[] =
        "\" /pci\" find-device new-device \" uni-north-agp\" device-name "
        "5800 encode-int 0 encode-int encode+ 0 encode-int encode+ 0 encode-int encode+ 0 encode-int encode+ \" reg\" property "
        "1 encode-int \" AGP_Target\" property finish-device device-end "
        "\" screen\" find-device 1 encode-int \" AGP_Master\" property "
        "10000000 encode-int \" AGP_Address_Block\" property device-end ";
static int machine(void) {
    print_config();
    /* PT_CPUS=2: a second G4 (7400, 7447A; the JIT only). PT_SMP_SERIAL=1: the two take turns, nothing runs in
     * parallel (to tell a defect of the second CPU's bring-up from one of concurrency). */
    int two = getenv("PT_CPUS") && atoi(getenv("PT_CPUS")) == 2 && cpu_model && !cpu970 && !interpreter;
    pt_smp_init(1 + two, pt_env_flag("PT_SMP_SERIAL"), smp_boundary);
    CPU *c = cpu0 = pt_hv_init(1);
    if (two) {
        cpu1 = pt_hv_add_cpu();
        pt_event_init(&wake1);
        pt_event_poll(&wake1, idle_poll_ns());
        pt_smp_look(idle_poll_ns() ? 30000 : 0);
    }
    uint8_t *ram = mmap(0, 1ull << 32, PROT_NONE, MAP_PRIVATE | MAP_ANON, -1, 0);
    if (ram == MAP_FAILED || mprotect(ram, guest_ram_bytes, PROT_READ | PROT_WRITE) ||
        mprotect(ram + 0xfff00000, 0x100000, PROT_READ | PROT_WRITE))
        fatal("RAM");
    load_rom(ram, rom);
    pt_nvram_init(&nvram);
    if (nvram_path) {
        int e = pt_nvram_open(&nvram, nvram_path);
        if (e) {
            errno = e;
            fatal("NVRAM open");
        }
    }
    {
        const char *flash = getenv("PT_NVRAM_FLASH");
        unsigned changes = 0;
        int e = pt_nvram_prepare(&nvram, !flash || strcmp(flash, "0"), &changes);
        if (e) {
            fprintf(stderr,
                    "nvram: preparation failed; the original file was not changed. Check %s and its .legacy backup (%s)\n",
                    nvram_path ? nvram_path : "in-memory NVRAM", strerror(e));
            errno = e;
            fatal("NVRAM preparation");
        }
        if (changes & PT_NVRAM_BACKUP)
            fprintf(stderr, "nvram: verified pre-migration backup: %s.legacy\n", nvram_path);
        if (changes & PT_NVRAM_REPAIRED)
            fprintf(stderr, "nvram: the Open Firmware partitions were damaged; rebuilt with defaults\n");
        if (changes & PT_NVRAM_UUID_ADDED)
            fprintf(stderr, "nvram: platform-uuid added to the guest's common partition\n");
    }
    if (product_boot || boot_device) {
        int e = pt_board_boot(&nvram, product_boot, boot_device);
        if (e) {
            errno = e;
            fatal("boot configuration");
        }
    }
    /* PT_DISPLAY_NDRV=classic (the product, for Mac OS 9): the display driver built for Mac OS 9 instead of the
     * Mac OS X one. Without it Mac OS 9 runs on the Open Firmware frame buffer driver of its own ROM: one mode, no
     * Monitors list, no hardware cursor. */
    const char *ndrv_kind = getenv("PT_DISPLAY_NDRV");
    int classic_display = RADEON_ON_BUS && ndrv_kind && !strcmp(ndrv_kind, "classic");
    if (RADEON_ON_BUS) { /* with the Voodoo5 alone the Radeon is not in the machine */
        /* First the display NDRV (fw_cfg PT_FW_BLOB) into the screen node: the guest's display driver then has a
         * hardware cursor (guest/ndrv). */
        /* The boot-command, in Open Firmware's Forth: attach the driver (ndrv_attach), give the G4 board's root node
         * its "compatible" list (PowerBook5,8, MacRISC, MacRISC2, Power Macintosh) and boot. */
        static const char g4_root[] = "\" /\" find-device "
                                      "\" PowerBook5,8\" encode-string \" MacRISC\" encode-string encode+ "
                                      "\" MacRISC2\" encode-string encode+ \" Power Macintosh\" encode-string encode+ "
                                      "\" compatible\" property device-end boot";
        /* The USB controller's AAPL,clock-id, as on Apple's KeyLargo boards: Mac OS X 10.0's platform expert gives
         * every node named "usb" the property USBclock, and its OHCI driver then waits for the clock of KeyLargo's
         * USBKeyLargo, which powers only an OHCI whose provider has this id - without it the OHCI stays in power state
         * 0 (bus suspended) and no USB device is ever addressed. */
        static const char usb_clock[] = "\" /pci/usb\" find-device \" usb0u048\" encode-string \" AAPL,clock-id\" property "
                                        "device-end ";
        char command[1536];
        snprintf(command, sizeof command, "%s%s%s", ndrv_attach, devices_enabled && !cpu970 ? usb_clock : "",
                 cpu970 ? "boot" : g4_root);
        int e = pt_nvram_set_of(&nvram, "boot-command", command);
        if (e) {
            errno = e;
            fatal("Radeon boot command");
        }
    }
    for (unsigned i = 0; i < n_of_vars; i++) {
        char name[64];
        const char *eq = strchr(of_vars[i], '=');
        size_t len = (size_t)(eq - of_vars[i]);
        if (len >= sizeof name) {
            errno = EINVAL;
            fatal("--of");
        }
        memcpy(name, of_vars[i], len);
        name[len] = 0;
        /* Mac OS 9 boots by a boot-command of the product's: it gets the display driver first as well. */
        char attached[2048];
        const char *value = eq + 1;
        if (classic_display && !strcmp(name, "boot-command") &&
            (size_t)snprintf(attached, sizeof attached, "%s%s%s", ndrv_attach, agp_os9, value) < sizeof attached)
            value = attached;
        int e = pt_nvram_set_of(&nvram, name, value);
        if (e) {
            errno = e;
            fatal("--of");
        }
    }
    nap_boot_arg(cpu1 && !(getenv("PT_SMP_NAP") && !atoi(getenv("PT_SMP_NAP"))));
    fprintf(stderr, "RAM: %u MiB; profile: %s\n", ram_mb, product_boot ? "PowerBook5,8" : "firmware console");
    pci_init();
    pt_pic_init(&pic);
    pt_fw_init(&fw, guest_ram_bytes);
    if (cpu1)
        fw.data[0][5][0] = 2; /* FW_CFG_NB_CPUS: the firmware adds the second node under /cpus */
    bus_init();
    if (cpu970) {
        fw.data[0][6][0] = 3;
        pt_write_le(fw.data[1][4], 4, 2000000000);
    }
    if (radeon_enabled) {
        fw.data[0][4][0] = fw.data[0][4][1] = 0; /* FW_CFG_NOGRAPHIC=0: OpenBIOS initialises the display */
        fw.blob = !RADEON_ON_BUS ? NULL : classic_display ? display_ndrv_classic : display_ndrv;
        fw.blob_len = !RADEON_ON_BUS ? 0 : classic_display ? sizeof display_ndrv_classic : sizeof display_ndrv;
    }
    if (boot_cd)
        fw.data[0][12][0] = 'd'; /* FW_CFG_BOOT_DEVICE: OpenBIOS boot-device = cd */
    if (devices_enabled)
        add_usb_region();
    if (RADEON_ON_BUS)
        add_radeon_regions();
    if (network_enabled)
        add_network_regions();
    if (voodoo_enabled)
        add_voodoo_region();
    if (vsa_enabled)
        add_vsa_regions(); /* last: it takes what the other devices leave of the PCI window */
    pt_event_init(&wake);
    pt_event_poll(&wake, two ? idle_poll_ns() : 0);
    pt_event_init(&alarm_event);
    if (network_enabled) {
        uint8_t mac[6];
        int error = 0;
        PtNetIo transport;
        if (network_user_enabled) {
            network_user = pt_user_net_open(&wake, &c->irq, mac, &error);
            transport = pt_user_net_io(network_user);
        } else {
            network_host = network_socket ? pt_net_host_socket(network_socket, &wake, &c->irq, mac, &error)
                                          : pt_net_host_open(&wake, &c->irq, mac, &error);
            transport = pt_net_host_io(network_host);
        }
        if (!network_host && !network_user) {
            fprintf(stderr, "network: backend unavailable (status %d)\n", error);
            return 1;
        }
        if (network_user)
            fprintf(stderr, "network: rootless NAT (DHCP, DNS/UDP, outbound TCP, ping)\n");
        {
            const char *v = getenv("PT_WEB"); /* PT_WEB=0: the guest's port 80 goes straight out */
            if (network_user && !(v && !strcmp(v, "0"))) {
                uint16_t port = pt_web_start();
                pt_user_net_web(network_user, port);
                fprintf(stderr, "network: web gateway for old browsers %s\n",
                        port ? "on (http:// fetched over HTTPS by the Mac, pages rewritten)" : "unavailable");
            }
        }
        ram_hooks.opaque = c;
        if (network_gmac)
            pt_net_gem_init(&network_gem, (PtRam){ram, guest_ram_bytes, &ram_hooks}, mac, transport, network_irq, NULL);
        else {
            pt_net_rtl_init(&network, (PtRam){ram, guest_ram_bytes, &ram_hooks}, mac, transport, network_irq, NULL);
            network.clock = now_ns;
        }
        fprintf(stderr, "network: %s, slot 15, IRQ 30, MAC %02x:%02x:%02x:%02x:%02x:%02x\n",
                network_gmac ? "GMAC" : "RTL8139", mac[0], mac[1], mac[2], mac[3], mac[4], mac[5]);
    }
    const PtBootMode *bm = pt_boot_mode(getenv("PT_EDID_MODE"));
    unsigned boot_w = bm ? bm->width : 1024, boot_h = bm ? bm->height : 768; /* = fw_cfg (pt_fw_init) */
    if (radeon_enabled) {
        PtRadeonConfig r = {.ram = {ram, guest_ram_bytes, NULL},
                            .wake = &wake,
                            .kick = &c->irq,
                            .irq = radeon_irq,
                            .width = boot_w,
                            .height = boot_h,
                            .vram_mb = radeon_memory.vram >> 20,
                            .direct_map = radeon_fast && RADEON_ON_BUS ? radeon_direct_map : NULL,
                            .map_opaque = c,
                            .ram_written = radeon_ram_written,
                            .vram_protect = radeon_vram_protect,
                            .vram_guard = radeon_vram_guard,
                            /* The CP on its own thread; diagnostic switch OPTICS_CP_THREAD=0 runs it on this thread */
                            .cp_thread =
                                    !cpu970 && (!getenv("OPTICS_CP_THREAD") || atoi(getenv("OPTICS_CP_THREAD")) != 0)};
        int e = pt_radeon_create(&radeon, &r);
        if (e) {
            errno = e;
            fatal("Radeon initialization");
        }
        optics_frontend_stall_hook = jit_prof_stall;
        radeon_configure();
        gpu_at = now_ns();
    }
    if (devices_enabled) {
        ram_hooks.opaque = c;
        int e = pt_devices_init(&peripherals, (PtRam){ram, guest_ram_bytes, &ram_hooks}, &bus, &pic, &wake, &c->irq,
                                disk, audio, now_ns(), (uint32_t)time(NULL));
        if (e) {
            errno = e;
            fatal("device initialization");
        }
        peripherals.hid[PT_HID_TABLET].as_mouse = pointer_as_mouse;
        peripherals.classic_low = classic_low;
        peripherals.classic_opaque = c;
        if (peripherals.camera_on && atoi(getenv("PT_CAMERA")) != 2) /* 2: the device's own test pattern */
            peripherals.camera.source = pt_camera_macos_source();
        if (disk_rw) { /* a clone (cp -c / clonefile), or any raw with --overlay */
            if (disk) {
                fprintf(stderr, "--disk and --disk-readonly are exclusive\n");
                exit(2);
            }
            PtBlock *b = pt_block_open(disk_rw, overlay ? PT_BLOCK_OVERLAY : 1, &wake);
            if (!b)
                fatal("writable disk");
            if ((e = pt_devices_disk(&peripherals, b, &c->irq))) {
                errno = e;
                fatal("writable disk");
            }
        }
        if (usb_disk) {
            PtBlock *b = pt_block_open(usb_disk, overlay ? PT_BLOCK_OVERLAY : 1, &wake), *old = NULL;
            if (!b)
                fatal("USB disk clone");
            if (usb_save && (e = pt_block_set_save(b, usb_save))) {
                errno = e;
                fatal("--usb-save");
            }
            pt_block_set_kick(b, &c->irq);
            if ((e = pt_devices_storage(&peripherals, b, 0, &old))) {
                pt_block_close(b);
                errno = e;
                fatal("USB storage");
            }
            if (old)
                pt_block_close(old);
        }
        if (cd_path) {
            PtBlock *cd = pt_block_open_optical(cd_path, &wake);
            if (!cd)
                fatal("optical backend");
            pt_block_set_kick(cd, &c->irq);
            PtBlock *old = NULL;
            if ((e = pt_devices_optical(&peripherals, cd, &old))) {
                errno = e;
                fatal("optical insert");
            }
            peripherals.optical.unit_attention = 0; /* initial medium precedes enumeration */
        }
    }
    pt_clock_init(&clock_model, now_ns());
    clock1 = clock_model;
    sync_fast_clock(c);
    end_ns = seconds ? now_ns() + (uint64_t)seconds * 1000000000 : UINT64_MAX;
    pt_pic_set_notify(&pic, kick, c);
    if (cpu1)
        pt_pic_add_cpu(&pic, kick, cpu1);
    atomic_init(&alarm_ns, pt_vtime_host(&vtime, end_ns));
    {
        struct sigaction sa = {0};
        sa.sa_handler = stop_signal;
        sigaction(SIGTERM, &sa, NULL);
        sigaction(SIGINT, &sa, NULL);
        sa.sa_handler = pause_signal;
        sigaction(SIGUSR1, &sa, NULL);
        sigaction(SIGUSR2, &sa, NULL);
    }
    c->mem = ram;
    c->sys = 2;
    c->pc = 0xfff00100;
    c->msr = MSR_IP;
    c->spr[287] = cpus[cpu_model].pvr;
    c->spr[1017] = cpus[cpu_model].l2cr;
    for (int i = 0; i < 8; i++)
        c->cr[i] = cr_make(0, 0, 0, 0);
    c->preg[0] = (PRegion){0, guest_ram_bytes, ram, 0};
    c->preg[1] = (PRegion){0xfff00000, 0x4000, ram + 0xfff00000, 1};
    c->preg[2] = (PRegion){0xfff08000, 0xf8000, ram + 0xfff08000, 1};
    c->npreg = 3;
    for (int i = 0; i < c->npreg; i++)
        pt_hv_map(c->preg[i].host, c->preg[i].base, c->preg[i].size, c->preg[i].read_only);
    if (shot_dir)
        shot_at = now_ns() + shot_period;
    if (script) {
        script_t0 = now_ns();
        script_next();
    }
    c->env_mmio = mmio;
    c->env_spr = spr;
    c->env_irq = irq;
    c->env_idle = idle;
#ifdef PT_ENABLE_970
    Pt970Bus *bus970 = NULL;
    if (cpu970) {
        Pt970Region regions[3];
        for (unsigned i = 0; i < 3; i++)
            regions[i] = (Pt970Region){c->preg[i].base, c->preg[i].size, c->preg[i].host, c->preg[i].read_only};
        bus970 = ppc970_bus_create(regions, 3);
        c->env_ticks970 = ticks970;
        c->env_irq = irq970;
        c->env_mmio970 = mmio970;
        c->env_ram970 = radeon_ram970;
        if (!bus970 || ppc970_attach(c, bus970, 0, 0xfff00000)) {
            errno = EINVAL;
            fatal("970MP reference bus");
        }
        fprintf(stderr, "970MP: single-owner U3 bring-up, 64-bit reset at %016llx\n", (unsigned long long)ppc_pc64(c));
    }
#endif
    if (agent_socket) {
        agent = pt_agent_open(agent_socket);
        if (!agent && !agent_default)
            fatal("development agent socket");
        if (!agent)
            fprintf(stderr, "Ptolemy Tools: host end unavailable at %s (%s)\n", agent_socket, strerror(errno));
    }
    if (agent || radeon_enabled)
        c->env_hypercall = private_call;
    pthread_t thread, second;
    if (cpu1) { /* as the first after its reset, but for where it starts and whose interrupt check it has */
        cpu1->mem = c->mem;
        cpu1->sys = 2;
        cpu1->pc = 0x100;
        cpu1->spr[287] = c->spr[287];
        cpu1->spr[1017] = c->spr[1017];
        cpu1->spr[1023] = 1; /* PIR */
        memcpy(cpu1->cr, c->cr, sizeof c->cr);
        memcpy(cpu1->preg, c->preg, sizeof c->preg);
        cpu1->npreg = c->npreg;
        cpu1->env_mmio = mmio;
        cpu1->env_spr = spr;
        cpu1->env_irq = irq1;
        cpu1->env_idle = idle;
        cpu1->env_hypercall = c->env_hypercall;
        cpu1->env_guard = c->env_guard;
        sync_fast_clock(cpu1);
        same_timebase();
        if (pthread_create(&second, 0, cpu1_thread, cpu1))
            fatal("second CPU thread");
    }
    if (pthread_create(&thread, 0, ticker, c))
        fatal("timer thread");
    pt_stand_window_ready();
    /* The CPU thread asks for the user-interactive class, so macOS keeps it on performance cores
     * (Half-Life runs without it sometimes dropped 8-17%). */
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
    pt_smp_attach(0);
    if (interpreter)
        while (!c->halted) {
            interp_step(c);
            if (!c->is970 && atomic_exchange(&c->irq, 0))
                ppc_irq(c);
        }
    else
        jit_run(c);
    if (cpu1) { /* however this CPU stopped: the second one too, before anything is taken apart */
        atomic_store(&machine_stop, 1);
        kick(cpu1);
        pt_smp_sleep_begin();
        pthread_join(second, 0);
    }
    atomic_store(&stop_timer, 1);
    pt_event_signal(&alarm_event);
    pthread_join(thread, 0);
#ifdef PT_ENABLE_970
    if (bus970)
        fprintf(stderr, "970MP stopped: PC=%016llx MSR=%016llx instructions=%llu exception=%x unsupported=%08x\n",
                (unsigned long long)ppc_pc64(c), (unsigned long long)ppc_msr64(c), (unsigned long long)c->icount,
                c->exception970, c->unsupported970);
#endif
    pt_stand_window_detach();
    if (network_user) {
        pt_user_net_close(network_user);
        network_user = NULL;
        network_enabled = 0;
    }
    if (network_host) {
        int error = pt_net_host_close(network_host);
        network_host = NULL;
        network_enabled = 0;
        if (error) {
            fprintf(stderr, "network: close failed (%d)\n", error);
            c->exit_code = 1;
        }
    }
    if (ppc_has_vec(c))
        ppc_altivec_stats();
    fprintf(stderr, "\nStopped: pc=%08x; %s; disk=%s\n", c->pc,
            devices_enabled ? "experimental peripherals" : "firmware baseline",
            disk      ? "read-only raw"
            : disk_rw ? (overlay ? "memory overlay" : "writable clone")
                      : "none");
    /* Development (PT_STOP_DUMP=FILE): where a guest that stopped making progress is. The registers go to the log;
     * RAM goes to FILE with its all-zero pages left as holes, so the file takes the space of the used pages only. */
    const char *stop_dump = getenv("PT_STOP_DUMP");
    if (stop_dump) {
        static const uint8_t zero[4096];
        fprintf(stderr, "stop: lr=%08x ctr=%08x msr=%08x srr0=%08x srr1=%08x dar=%08x dsisr=%08x sdr1=%08x\n", c->lr,
                c->ctr, c->msr, c->spr[SPR_SRR0], c->spr[27], c->spr[19], c->spr[18], c->spr[SPR_SDR1]);
        for (unsigned i = 0; i < 32; i += 8)
            fprintf(stderr, "stop: r%-2u %08x %08x %08x %08x %08x %08x %08x %08x\n", i, c->gpr[i], c->gpr[i + 1],
                    c->gpr[i + 2], c->gpr[i + 3], c->gpr[i + 4], c->gpr[i + 5], c->gpr[i + 6], c->gpr[i + 7]);
        for (unsigned i = 0; i < 16; i += 8)
            fprintf(stderr, "stop: sr%-2u %08x %08x %08x %08x %08x %08x %08x %08x\n", i, c->sr[i], c->sr[i + 1],
                    c->sr[i + 2], c->sr[i + 3], c->sr[i + 4], c->sr[i + 5], c->sr[i + 6], c->sr[i + 7]);
        for (unsigned i = 528; i < 544; i += 8) /* IBAT0U..IBAT3L, then DBAT0U..DBAT3L */
            fprintf(stderr, "stop: %cbat %08x %08x %08x %08x %08x %08x %08x %08x\n", i == 528 ? 'i' : 'd', c->spr[i],
                    c->spr[i + 1], c->spr[i + 2], c->spr[i + 3], c->spr[i + 4], c->spr[i + 5], c->spr[i + 6],
                    c->spr[i + 7]);
        /* The interrupt controller: a guest that spins in its interrupt handler is named by the source it keeps taking. */
        fprintf(stderr, "stop: pic asserted=%016llx pending=%016llx level=%016llx servicing=%016llx ctpr=%u\n",
                (unsigned long long)pic.asserted, (unsigned long long)pic.pending, (unsigned long long)pic.level_mask,
                (unsigned long long)pic.servicing[0], pic.ctpr[0]);
        for (unsigned i = 0; i < PT_NSRC; i++)
            if (pic.taken[i] || (pic.asserted | pic.pending) >> i & 1)
                fprintf(stderr, "stop: pic source %u vp=%08x dest=%x taken=%llu\n", i, pic.vp[i], pic.dest[i],
                        (unsigned long long)pic.taken[i]);
        int fd = open(stop_dump, O_WRONLY | O_CREAT | O_TRUNC, 0600);
        int bad = fd < 0 || ftruncate(fd, (off_t)guest_ram_bytes);
        for (uint64_t at = 0; !bad && at < guest_ram_bytes; at += sizeof zero)
            if (memcmp(c->mem + at, zero, sizeof zero))
                bad = pwrite(fd, c->mem + at, sizeof zero, (off_t)at) != (ssize_t)sizeof zero;
        if (fd >= 0)
            close(fd);
        fprintf(stderr, bad ? "stop: the RAM dump to %s failed\n" : "stop: RAM is in %s\n", stop_dump);
    }
    if (hw_cursor.gamma_gen)
        fprintf(stderr, "display: %u gamma ramps, %u not the identity\n", hw_cursor.gamma_gen, gamma_curves);
    if (radeon && radeon_enabled) {
        unsigned shown = 0;
        fprintf(stderr, "radeon: BAR0 %08x BAR2 %08x; registers read/written (offset r/w):", bars[2].base, bars[3].base);
        for (unsigned i = 0; i < 0x4000 && shown < 600; i++)
            if (radeon_seen[0][i] | radeon_seen[1][i])
                fprintf(stderr, "%s %04x %u/%u", shown++ % 12 ? "" : "\nradeon regs:", i * 4, radeon_seen[0][i], radeon_seen[1][i]);
        fputc('\n', stderr);
    }
    if (voodoo_enabled) /* did a guest find and open the card, and did the model refuse anything */
        fprintf(stderr,
                "voodoo: BAR %08x, command %x, initEnable %x, fbiInit0 %08x, fbiInit1 %08x, frame %ux%u, %s, "
                "unsupported %u\n",
                voodoo.bar, voodoo.command, voodoo.init_enable, voodoo.fbi[0x210 / 4], voodoo.fbi[0x214 / 4],
                (voodoo.fbi[0x20c / 4] & 1023) + 1, voodoo.fbi[0x20c / 4] >> 16 & 1023,
                voodoo_shows() ? "shows a picture" : "shows no picture", voodoo.unsupported);
    if (vsa_enabled) { /* did Open Firmware and the driver find and open the card */
        PtVsaDisplay d;
        unsigned long long unknown = 0;
        vsa_trace_new("unrecorded", 0, -1, 0, 0, 0, 0);
        pt_vsa100_display(&vsa_chip[0], &d);
        for (unsigned k = 0; k < PT_VSA_REGIONS; k++)
            unknown += vsa_chip[0].unknown[k] + vsa_chip[1].unknown[k];
        fprintf(stderr, "voodoo5: command %x/%x, BAR0 %08x/%08x, BAR1 %08x/%08x, BAR2 %x/%x, ROM %08x, display %ux%u %s, "
                        "unknown accesses %llu\n",
                vsa_chip[0].pci[1] & 0xffff, vsa_chip[1].pci[1] & 0xffff, vsa_chip[0].pci[4], vsa_chip[1].pci[4],
                vsa_chip[0].pci[5], vsa_chip[1].pci[5], vsa_chip[0].pci[6], vsa_chip[1].pci[6], vsa_chip[0].pci[12], d.width,
                d.height, d.enabled ? "on" : "off", unknown);
        vsa_lfb3d_close();
        if (vsa_lfb3d_opens)
            fprintf(stderr, "voodoo5: 3D LFB as memory: %llu granules opened, %llu halfwords written from them\n",
                    vsa_lfb3d_opens, vsa_lfb3d_halfwords);
        /* Development: where each chip's 3D stands at exit (r3 indices: Napalm register offset / 4). */
        for (unsigned c = 0; c < 2; c++) {
            PtVsaGpuStats gpu;
            pt_vsa100_view_reclaim(&vsa_chip[c]);
            pt_vsa100_gpu_flush(&vsa_chip[c]);
            pt_vsa100_gpu_stats(&vsa_chip[c], &gpu);
            fprintf(stderr, "voodoo5 gpu %u: %llu triangles in %llu batches (%llu drawn on the CPU); left to the walk: "
                            "texture %llu, stipple %llu, AA %llu, SLI %llu, outside the buffers %llu\n",
                    c, (unsigned long long)gpu.triangles, (unsigned long long)gpu.batches,
                    (unsigned long long)gpu.cpu_batches, (unsigned long long)gpu.cpu[PT_VSA_CPU_TEXTURE],
                    (unsigned long long)gpu.cpu[PT_VSA_CPU_STIPPLE], (unsigned long long)gpu.cpu[PT_VSA_CPU_AA],
                    (unsigned long long)gpu.cpu[PT_VSA_CPU_SLI], (unsigned long long)gpu.cpu[PT_VSA_CPU_RANGE]);
            const uint64_t *f = gpu.flushes;
            fprintf(stderr, "voodoo5 gpu %u batches drawn for: other %llu, swap %llu, read %llu, texture %llu, lfb %llu, "
                            "touch %llu, walk %llu, change %llu, full %llu, 2D %llu, nop %llu, stipple %llu\n",
                    c, (unsigned long long)f[0], (unsigned long long)f[1], (unsigned long long)f[2],
                    (unsigned long long)f[3], (unsigned long long)f[4], (unsigned long long)f[5],
                    (unsigned long long)f[6], (unsigned long long)f[7], (unsigned long long)f[8],
                    (unsigned long long)f[9], (unsigned long long)f[10], (unsigned long long)f[11]);
            const PtVsa100 *v = &vsa_chip[c];
            fprintf(stderr, "voodoo5 3d %u: triangles %u, pixels in %u out %u, swaps done %llu queued %u pending %u irq wait %u, "
                            "last swap at retrace %llu of %llu, colour %08x aux %08x, fbzMode %08x, lfbMode %08x, "
                            "sli %08x, chip mask %08x, desktop %08x, overlay %08x, intr %08x\n",
                    c, v->r3[0x97], v->r3[0x53], v->r3[0x57], (unsigned long long)v->raster.swaps_done, v->raster.swaps, v->raster.pending, v->raster.irq_wait,
                    (unsigned long long)v->raster.last_swap, (unsigned long long)v->retraces, v->r3[0x7b], v->r3[0x7d],
                    v->r3[0x44], v->r3[0x45], v->r3[0x83], v->r3[0x85], v->io[0xe4 / 4], v->io[0xfc / 4], v->intr);
            fprintf(stderr, "voodoo5 2d %u:", c); /* development: the 2D registers at exit */
            for (unsigned i = 0; i < 128; i++)
                if (v->r2[i])
                    fprintf(stderr, " %03x=%08x", i * 4, v->r2[i]);
            fputc('\n', stderr);
            for (unsigned id = 0; id < 2; id++) { /* command FIFO bank: Napalm 0x80020 + 0x30 * id */
                const uint32_t *r = &v->cmd[8 + id * 12];
                fprintf(stderr, "voodoo5 fifo %u.%u: base %05x size %08x read %08x min %08x max %08x depth %u holes %u, "
                                "progress %u fault %u call %u ready %llu\n",
                        c, id, r[0], r[1], r[3], r[5], r[7], r[9], r[10], v->fifo[id].progress, v->fifo[id].fault,
                        v->fifo[id].call, (unsigned long long)v->fifo[id].ready);
            }
        }
        vsa_pages_report();
        if (vsa_rec_file) {
            fprintf(stderr, "voodoo5 trace: %llu frames of chip 0, %llu of chip 1, closed with %d\n",
                    (unsigned long long)vsa_rec_frames[0], (unsigned long long)vsa_rec_frames[1], pclose(vsa_rec_file));
            vsa_rec_file = NULL;
        }
    }
    if (network_gmac) { /* network_enabled is already cleared by the close above */
        const uint32_t *g = network_gem.reg;
        fprintf(stderr, "network: GMAC frames out %llu in %llu dropped %llu faults %llu, link %d, bus master %d, "
                        "mask %08x tx %08x rx %08x tx mac %08x rx mac %08x, tx kick %u done %u, rx kick %u done %u; "
                        "accesses: reads %llu writes %llu refused %llu, PHY reads %llu\n",
                (unsigned long long)network_gem.tx, (unsigned long long)network_gem.rx,
                (unsigned long long)network_gem.dropped, (unsigned long long)network_gem.faults, network_gem.link_up,
                network_gem.bus_master, g[0x10 / 4], g[0x2004 / 4], g[0x4000 / 4], g[0x6030 / 4], g[0x6034 / 4],
                g[0x2000 / 4], g[0x2100 / 4], g[0x4100 / 4], g[0x4104 / 4], (unsigned long long)network_gem.reads,
                (unsigned long long)network_gem.writes, (unsigned long long)network_gem.refused,
                (unsigned long long)network_gem.phy_reads);
    }
    if (shot_dir)
        shot();
    int nvram_close_error = pt_nvram_close(&nvram);
    if (nvram_close_error || nvram_error) {
        fprintf(stderr, "NVRAM persistence error: %s\n", strerror(nvram_close_error ? nvram_close_error : nvram_error));
        c->exit_code = 1;
    }
    c->env_hypercall = NULL;
    if (agent) {
        pt_agent_close(agent);
        agent = NULL;
    }
    if (radeon) {
        pt_radeon_close(radeon);
        radeon = NULL;
    }
    if (devices_enabled && pt_devices_close(&peripherals))
        c->exit_code = 1;
#ifdef PT_ENABLE_970
    /* GPU/DMA retirement callbacks still need the bus while devices close. */
    if (bus970)
        ppc970_bus_destroy(bus970);
#endif
    if (env_on("PT_STATS"))
        pt_hv_stats();
    jit_prof_session(); /* PT_PROF: nothing without samples */
    if (trace && tail)
        for (uint64_t i = seq > TAIL ? seq - TAIL : 0; i < seq; i++)
            trace_line(&ring[i % TAIL]);
    if (trace) {
        fprintf(stderr, "MMIO capture: %llu written, %llu omitted after limit\n", (unsigned long long)trace_written,
                (unsigned long long)(seq - trace_written));
        if (fclose(trace))
            fatal("trace close");
    }
    pt_pic_destroy(&pic);
    pt_event_destroy(&wake);
    pt_event_destroy(&alarm_event);
    return c->exit_code;
}
