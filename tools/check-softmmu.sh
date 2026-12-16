#!/bin/sh
# SPDX-License-Identifier: GPL-2.0-or-later
# The software MMU (PT_SOFTMMU, epicycle/softmmu.c): Epicycle's CPU tests with every guest data access through the
# software TLB instead of host mappings. Runs on AArch64 Linux and on macOS (Apple silicon).
#   bare metal: sys1-3, sys7-9 must reproduce ref/sysN.bin (interpreter, JIT, JIT with PT_CHECK=1, a 256-entry TLB,
#               every miss through the fault instead of the stub);
#               sys4-6 must match the interpreter.
#   user mode:  atom 7, loop 3 under PT_CHECK=1; the others the interpreter's exit code (a hash).
# Test programs: tests/epicycle/bin (prebuilt; tools/build-epicycle-tests.sh rebuilds them with LLVM).
set -u
cd "$(dirname "$0")/.."
B=build/softmmu
T=tests/epicycle
mkdir -p "$B"
CC=${CC:-cc}
echo "== build $B/pt"
$CC -O2 -fno-delete-null-pointer-checks -pthread -o "$B/pt" epicycle/interp.c epicycle/mmu.c epicycle/linux.c \
    epicycle/jit.c epicycle/altivec.c epicycle/softmmu.c -lm || exit 1
pass=0
fail=0
ok() { pass=$((pass + 1)); echo "  ok   $*"; }
bad() { fail=$((fail + 1)); echo "  FAIL $*"; }

echo "== bare metal against the reference journals"
for n in 1 2 3 7 8 9; do
    g4=""
    [ "$n" = 9 ] && g4="PT_SYS_G4=1"
    for mode in interp jit check small nostub; do
        case $mode in
        interp) cmd="env $g4 $B/pt -i -s $T/bin/sys$n.elf" ;;
        jit) cmd="env $g4 PT_SOFTMMU=1 $B/pt -s $T/bin/sys$n.elf" ;;
        check) cmd="env $g4 PT_SOFTMMU=1 PT_CHECK=1 $B/pt -s $T/bin/sys$n.elf" ;;
        small) cmd="env $g4 PT_SOFTMMU=1 PT_SM_BITS=8 $B/pt -s $T/bin/sys$n.elf" ;;
        nostub) cmd="env $g4 PT_SOFTMMU=1 PT_SM_STUB=0 $B/pt -s $T/bin/sys$n.elf" ;;
        esac
        $cmd > "$B/sys$n.$mode.bin" 2> "$B/sys$n.$mode.err"
        if cmp -s "$B/sys$n.$mode.bin" "$T/ref/sys$n.bin"; then ok "sys$n $mode"; else bad "sys$n $mode (see $B/sys$n.$mode.err)"; fi
    done
done
echo "== bare metal against the interpreter"
for n in 4 5 6; do
    $B/pt -i -s "$T/bin/sys$n.elf" > "$B/sys$n.ref.bin" 2>/dev/null
    for mode in jit check; do
        extra=""
        [ "$mode" = check ] && extra="PT_CHECK=1"
        env PT_SOFTMMU=1 $extra $B/pt -s "$T/bin/sys$n.elf" > "$B/sys$n.$mode.bin" 2> "$B/sys$n.$mode.err"
        if cmp -s "$B/sys$n.$mode.bin" "$B/sys$n.ref.bin"; then ok "sys$n $mode"; else bad "sys$n $mode (see $B/sys$n.$mode.err)"; fi
    done
done
echo "== user mode"
want() { # name expected-exit env...
    t=$1 e=$2
    shift 2
    env "$@" PT_SOFTMMU=1 PT_CHECK=1 $B/pt "$T/bin/$t.elf" > /dev/null 2> "$B/$t.err"
    r=$?
    if [ "$r" = "$e" ]; then ok "$t (exit $r)"; else bad "$t: exit $r, want $e (see $B/$t.err)"; fi
}
want atom 7 X=1
want loop 3 X=1
same() { # name env...: JIT (PT_CHECK=1 and plain) against the interpreter
    t=$1
    shift
    env "$@" $B/pt -i "$T/bin/$t.elf" > /dev/null 2>&1
    e=$?
    for chk in 1 0; do
        env "$@" PT_SOFTMMU=1 PT_CHECK=$chk $B/pt "$T/bin/$t.elf" > /dev/null 2> "$B/$t.$chk.err"
        r=$?
        if [ "$r" = "$e" ]; then ok "$t PT_CHECK=$chk (hash $r)"; else bad "$t PT_CHECK=$chk: $r, interpreter $e"; fi
    done
}
same ops2 X=1
same fp X=1
same fpa X=1
same brl X=1
same str X=1 # lswx/stswx: the interpreter's hash (63 for the GNU-built program; LLVM's differs)
same vmsum PT_G4=1 PT_VMX_NEON=1 PT_VMX_MHADD=1
same vmxops PT_G4=1 PT_VMX_NEON=1 PT_VMX_INT2=1
echo "== time: membench (loads and stores), host mappings against the software TLB"
if [ "$(uname -s)" = Linux ]; then # (host mappings: Linux only; GNU date for the fractions)
    t0=$(date +%s.%N); $B/pt "$T/bin/membench.elf"; r0=$?; t1=$(date +%s.%N)
    echo "  host mappings: $(echo "$t1 - $t0" | bc) s (exit $r0)"
    t0=$(date +%s.%N); PT_SOFTMMU=1 $B/pt "$T/bin/membench.elf"; r1=$?; t1=$(date +%s.%N)
    echo "  software TLB:  $(echo "$t1 - $t0" | bc) s (exit $r1)"
else
    time env PT_SOFTMMU=1 $B/pt "$T/bin/membench.elf"
fi
if [ "$(uname -s)" = Darwin ]; then # the iOS arrangement of JIT code: written through one mapping, run from another
    echo "== JIT code through a mirror mapping (PT_JIT_MIRROR=1, as on iOS)"
    for n in 1 2 3 7; do
        env PT_JIT_MIRROR=1 PT_SOFTMMU=1 $B/pt -s "$T/bin/sys$n.elf" > "$B/sys$n.mirror.bin" 2> "$B/sys$n.mirror.err"
        if cmp -s "$B/sys$n.mirror.bin" "$T/ref/sys$n.bin"; then ok "sys$n mirror"; else bad "sys$n mirror (see $B/sys$n.mirror.err)"; fi
    done
    for t in ops2 fp vmxops; do
        env PT_G4=1 PT_VMX_NEON=1 PT_VMX_INT2=1 $B/pt -i "$T/bin/$t.elf" > /dev/null 2>&1
        e=$?
        env PT_G4=1 PT_VMX_NEON=1 PT_VMX_INT2=1 PT_JIT_MIRROR=1 PT_SOFTMMU=1 $B/pt "$T/bin/$t.elf" > /dev/null 2> "$B/$t.mirror.err"
        r=$?
        if [ "$r" = "$e" ]; then ok "$t mirror (hash $r)"; else bad "$t mirror: $r, interpreter $e"; fi
    done
fi
echo "== stats (sys2: MMU on)"
PT_SOFTMMU=1 PT_STATS=1 $B/pt -s "$T/bin/sys2.elf" 2>&1 > /dev/null | grep -E "softmmu|DSI" | tee "$B/stats.txt"
echo "passed $pass, failed $fail"
[ "$fail" = 0 ]
