#!/bin/sh
# SPDX-License-Identifier: GPL-2.0-or-later
# Rebuilds the prebuilt PowerPC test programs in tests/epicycle/bin with LLVM (clang with the PowerPC backend and
# ld.lld; Apple's clang has no PowerPC backend: use Homebrew's llvm, CC=/opt/homebrew/opt/llvm/bin/clang).
set -eu
cd "$(dirname "$0")/../tests/epicycle"
CC=${CC:-clang}
LLD=${LLD:-ld.lld}
mkdir -p bin
for n in 1 2 3 4 5 6 7 8 9; do
    cpu=750
    [ "$n" = 9 ] && cpu=7450
    $CC --target=powerpc-unknown-none -mcpu=$cpu -c -o bin/sys$n.o sys$n.S
    $LLD -N -e reset -T sys.ld -o bin/sys$n.elf bin/sys$n.o
    rm bin/sys$n.o
done
for t in atom loop ops2 fp fpa str brl vmsum vmxops; do
    $CC --target=powerpc-unknown-linux-gnu -mcpu=7450 -nostdlib -static -fuse-ld=lld -o bin/$t.elf $t.S
done
$CC --target=powerpc-unknown-linux-gnu -mcpu=750 -O2 -ffreestanding -nostdlib -static -fuse-ld=lld -fno-builtin \
    -o bin/membench.elf membench.c
