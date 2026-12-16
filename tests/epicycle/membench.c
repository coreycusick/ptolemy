// A memory-heavy loop for timing the JIT's data path (user mode, Linux ABI: exit through sc).
typedef unsigned int u32;
static u32 a[1 << 18], b[1 << 18];
static void sys_exit(int code) {
    register int r0 __asm__("r0") = 1, r3 __asm__("r3") = code;
    __asm__ volatile("sc" : : "r"(r0), "r"(r3));
}
void _start(void) {
    u32 h = 1;
    for (u32 i = 0; i < (1u << 18); i++) a[i] = i * 2654435761u;
    for (int rep = 0; rep < 200; rep++) {
        for (u32 i = 0; i < (1u << 18); i++) {        // stream: load, compute, store
            u32 v = a[i] ^ (h += a[(i * 7) & ((1u << 18) - 1)]);
            b[i] = v;
        }
        for (u32 i = 1; i < (1u << 18); i++) a[i] = a[i - 1] + b[i];
    }
    sys_exit((int)(h ^ a[12345]) & 0x7f);
}
