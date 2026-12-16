#!/bin/sh
# SPDX-License-Identifier: GPL-2.0-or-later
# The product: the stand linked with src/optics (its Radeon frontend, draw decoder, Metal renderer and
# modules). No GLib, gettext, shaderc or SPIRV-Cross in this link. Self-contained: compiles its own device, window and
# agent objects (no build.sh step).
set -eu
cd "$(dirname "$0")/.."
# P/O/OUT overrides build another source copy (paired A/B binaries); OPTICS_NO_TESTS=1 skips the test programs.
E=${E:-./epicycle}
P=${P:-src/optics}
O=${O:-build/optics}
# PT_ENGINE_SOFTMMU=1: the engine without Hypervisor.framework - epicycle/nohv.c over the software MMU
# (epicycle/softmmu.c), one CPU - into build/ptolemy-engine-softmmu unless OUT names another file.
if [ "${PT_ENGINE_SOFTMMU:-0}" != 0 ]; then
    OUT=${OUT:-build/ptolemy-engine-softmmu}
    cpu="$E/nohv.c $E/softmmu.c"
    cpuflags=""
else
    cpu="$E/hvf.c"
    cpuflags="-DPT_HVF"
fi
OUT=${OUT:-build/ptolemy-engine}
mkdir -p "$O"
# -Wno-unknown-attributes: the macOS 27 SDK's os/trace_base.h uses stack_protector_ignore, which the Command Line
# Tools' clang may not know yet (os_signpost, os_log); everything else stays an error.
CF="-std=c11 -D_DARWIN_C_SOURCE -O2 -Wall -Wextra -Werror -Wno-unknown-attributes -Iinclude -I$P -I$P/foundation"
CORE="src/platform.c $P/frontend.c $P/io.c $P/guard.c $P/address.c $P/timeline.c $P/diagnostics.c $P/draw.c $P/r200.c $P/r100.c $P/ring.c $P/command_stream.c $P/r300_state.c $P/pixel.c $P/foundation/pm4.c $P/foundation/shader_decode.c $P/foundation/shader_eval.c $P/gui2d.c"
g5flags=""
g5sources=""
if [ "${PT_BUILD_970:-0}" != 0 ]; then
    g5flags="-DPT_ENABLE_970=1"
    g5sources="src/g5_bridge.c $E/interp970.c $E/mmu970.c experimental/g5/src/g5_memory.c experimental/g5/src/g5_mmu.c experimental/g5/src/g5_integer.c"
fi
objs=""
for f in frontend gui2d draw r200 r100 ring command_stream r300_state pixel address io guard timeline diagnostics foundation/pm4 foundation/msaa foundation/resolve \
         foundation/shader_decode foundation/shader_eval foundation/shader_msl; do
    o="$O/$(echo "$f" | tr / _).o"
    clang $CF -c "$P/$f.c" -o "$o"
    objs="$objs $o"
done
# Platform: devices, window/presenter and agent objects, from source into $O/dev.
D=$O/dev
mkdir -p "$D"
dev=""
for unit in platform block dma scsi atapi ata hid input usb_msc usb_uvc ohci audio audio_macos pmu i2c nvram board devices net_rtl net_gem net_user web voodoo1 vsa100 vsa100_2d vsa100_3d vsa100_fifo vsa100_gpu vsa100_pair vsa100_pixel vsa100_texture; do
    clang -std=c11 -D_DARWIN_C_SOURCE -O2 -Wall -Wextra -Werror -Wno-unknown-attributes -Iinclude -c "src/$unit.c" -o "$D/$unit.o" -pthread
    dev="$dev $D/$unit.o"
done
clang -fobjc-arc -O2 -Wall -Wextra -Werror -Wno-unknown-attributes -Iinclude -c src/input_macos.m -o "$D/input_macos.o"
# The Voodoo5 on Metal: the shader's source is vsa100_metal.metal with pt_vsa100_pipe.h in place of its #include.
{
    echo 'R"PTVSA('
    awk '/^#include "pt_vsa100_pipe.h"/ { while ((getline line < "include/pt_vsa100_pipe.h") > 0) print line; next } { print }' \
        src/vsa100_metal.metal
    echo ')PTVSA"'
} > "$D/vsa100_metal_source.inc"
clang++ -std=c++17 -fobjc-arc -O2 -Wall -Wextra -Werror -Wno-unknown-attributes -Iinclude -I"$D" -c src/vsa100_metal.mm -o "$D/vsa100_metal.o"
rm -f "$D/libptdevices.a"
ar rcs "$D/libptdevices.a" $dev "$D/input_macos.o" "$D/vsa100_metal.o"
# Antikythera's scripts as bytes for antikythera_macos.m: mirror_js[] runs in the Mac's WebKit, client_js[] in the guest.
(cd src/antikythera && xxd -i mirror.js && xxd -i client.js) | sed 's/^unsigned char/static const unsigned char/; s/^unsigned int/static const unsigned int/' > "$D/antikythera_scripts.inc"
clang -std=c11 -O2 -Wall -Wextra -Werror -Wno-unknown-attributes -c src/antikythera/qt_movie.c -o "$D/antikythera_movie.o"
clang -fobjc-arc -O2 -Wall -Wextra -Werror -Wno-unknown-attributes -Iinclude -c src/antikythera/egress.m -o "$D/antikythera_egress.o"
clang -O2 -Wall -Wextra -Werror -Wno-unknown-attributes -c src/antikythera/font.c -o "$D/font.o"
clang -fobjc-arc -O2 -Wall -Wextra -Werror -Wno-unknown-attributes -c src/antikythera/font-html.m -o "$D/font-html.o"
for unit in stand_window_macos display_macos guest_window_macos net_macos web_macos antikythera_macos camera_macos; do
    clang -fobjc-arc -O2 -Wall -Wextra -Werror -Wno-unknown-attributes -Iinclude -I"$D" -c "src/$unit.m" -o "$D/$unit.o"
done
clang -std=c11 -D_DARWIN_C_SOURCE -O2 -Wall -Wextra -Werror -Wno-unknown-attributes -Iinclude -c src/agent.c -o "$D/agent.o" -pthread
clang -std=c11 -D_DARWIN_C_SOURCE -O2 -Wall -Wextra -Werror -Wno-unknown-attributes -Iinclude -c src/export.c -o "$D/export.o" -pthread
clang -std=c11 $g5flags -O2 -Wall -Wextra -Werror -Wno-unknown-attributes -Iinclude -I"$E" -c src/agent_guest.c -o "$D/agent_guest.o"
clang -std=c11 -D_DARWIN_C_SOURCE -O2 -Wall -Wextra -Werror -Wno-unknown-attributes -Iinclude -c src/video_guest.c -o "$D/video_guest.o" -pthread
clang -std=gnu11 -O2 -Wall -Wextra -Werror -Wno-unknown-attributes -Iinclude -c src/video_macos.c -o "$D/video_macos.o"
clang -fobjc-arc -O2 -Wall -Wextra -Werror -Wno-unknown-attributes -Iinclude -I"$P" -I"$P/foundation" -c "$P/frontend_host_macos.m" -o "$O/frontend_host_macos.o"
# HVF fault route of fast VRAM: linked into the firmware only, not into liboptics.a.
hvfobjs=""
for f in cpu_access cpu_guard; do
    clang $CF -c "$P/$f.c" -o "$O/$f.o"
    hvfobjs="$hvfobjs $O/$f.o"
done
clang -fobjc-arc -O2 -Wall -Wextra -Werror -Wno-unknown-attributes -I"$P" -I"$P/foundation" -c "$P/foundation/surface_metal.m" -o "$O/surface_metal.o"
for f in renderer frontend_metal diagnostics_metal; do
    clang++ -std=c++17 -fobjc-arc -O2 -Wall -Wextra -Werror -Wno-unknown-attributes -I"$P" -I"$P/foundation" -c "$P/$f.mm" -o "$O/$f.o"
done
rm -f "$O/liboptics.a"
ar rcs "$O/liboptics.a" $objs "$O"/frontend_host_macos.o "$O"/surface_metal.o "$O"/renderer.o "$O"/frontend_metal.o "$O"/diagnostics_metal.o

icns= # the engine's Dock icon (assets/engine.icns, a copy of the owner's PowerPC-macOS15-27.icns), when the tree has it
[ -f assets/engine.icns ] && icns="-Wl,-sectcreate,__DATA,__engine_icns,assets/engine.icns"
# The name in the Mac's menu bar (owner 6.12: "Ptolemy Engine", not the file's name): the engine is a bare executable
# in Ptolemy.app, so its Info.plist is linked into it (no bundle identifier: the code signature's identity stays).
plist=; [ -f assets/engine-Info.plist ] && plist="-Wl,-sectcreate,__TEXT,__info_plist,assets/engine-Info.plist"
clang -std=gnu11 -D_DARWIN_C_SOURCE $cpuflags -DPT_NO_MAIN $g5flags -O2 -Iinclude -I"$E" \
    src/firmware.c "$D"/export.o "$D"/agent.o "$D"/agent_guest.o "$D"/video_guest.o "$D"/video_macos.o -framework VideoToolbox \
    $cpu "$E"/interp.c "$E"/altivec.c "$E"/mmu.c "$E"/jit.c $g5sources "$D"/libptdevices.a -force_load "$O/liboptics.a" $hvfobjs \
    "$D"/stand_window_macos.o "$D"/display_macos.o "$D"/guest_window_macos.o "$D"/net_macos.o "$D"/web_macos.o "$D"/antikythera_macos.o "$D"/antikythera_egress.o "$D"/antikythera_movie.o "$D"/font.o "$D"/font-html.o "$D"/camera_macos.o \
    -framework CoreText -framework WebKit -framework Network -framework Carbon -framework AppKit -framework Metal -framework MetalFX -framework QuartzCore -framework Foundation \
    -framework vmnet -framework ImageIO -framework CoreGraphics -framework Hypervisor -framework AudioUnit -framework AudioToolbox -framework CoreAudio \
    -framework AVFoundation -framework CoreMedia -framework CoreVideo -lc++ \
    -Wl,-map,"$O/link.map" $icns $plist -o "$OUT"
codesign --force --sign - --entitlements "$E"/hv.entitlements "$OUT"
if [ -z "${OPTICS_NO_TESTS:-}" ]; then
    sh tools/check_R1.sh
    # The DrawSprocket shim's window levels (guest/dsp/levels.h) against a stand-in window server; no guest runs.
    clang -std=c11 -O1 -g -Wall -Wextra -Werror -Wno-unknown-attributes -fsanitize=address,undefined tests/ptdsp-levels.c -o build/test-ptdsp-levels
    ASAN_OPTIONS=halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1 build/test-ptdsp-levels
    # Device protocol contracts are permanent product checks; no guest or GPU is started.
    PYTHONDONTWRITEBYTECODE=1 python3 tools/check_S4.py
    clang -std=c11 -O2 -Wall -Wextra -Werror -Wno-unknown-attributes -fsanitize=address,undefined -Iinclude tests/pointer-math.c -o build/test-pointer-math
    ASAN_OPTIONS=halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1 build/test-pointer-math
    clang -std=c11 -D_DARWIN_C_SOURCE -O1 -g -Wall -Wextra -Werror -Wno-unknown-attributes -fsanitize=address,undefined -Iinclude tests/pointer-tools.c src/agent.c src/export.c "$P/diagnostics.c" -pthread -o build/test-pointer-tools
    ASAN_OPTIONS=halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1 build/test-pointer-tools
    # The video calls of the agent's hypercall on a made-up guest (pages, limits, sessions, queue), then the sessions
    # under threads.
    clang -std=gnu11 -O1 -g -Wall -Wextra -Werror -Wno-unknown-attributes -fsanitize=address,undefined -Iinclude -I"$E" tests/video-guest.c src/agent_guest.c src/video_guest.c -pthread -o build/test-video-guest
    ASAN_OPTIONS=halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1 build/test-video-guest
    clang -std=gnu11 -O1 -g -Wall -Wextra -Werror -Wno-unknown-attributes -fsanitize=thread -Iinclude tests/video-threads.c src/video_guest.c -pthread -o build/test-video-threads
    TSAN_OPTIONS=halt_on_error=1 build/test-video-threads
    # The Mac's decoder against the system's own decoding. Built here, run on files by hand or by a job
    # (build/test-video-vt FILE.mp4 ...): the files are the owner's and are not in the tree.
    clang -fobjc-arc -O2 -Wall -Wextra -Werror -Wno-unknown-attributes -Wno-deprecated-declarations -Iinclude tests/video-vt.m src/video_guest.c src/video_macos.c \
        -framework AVFoundation -framework VideoToolbox -framework CoreMedia -framework CoreVideo -framework Foundation -o build/test-video-vt
    # The resource file of the guest's QuickTime component (guest/video), written and read back.
    python3 guest/video/make-rsrc.py build/test-ptolemy-video.rsrc --check
    # Independent network protocol test and optional host transport compile; starts no interface.
    sh tools/build-network.sh
    # Compile the explicit host audio probe; no audio device is opened here.
    sh tools/check_audio_host.sh
    # Replay test of a recorded trace, with the CPU reference executor for the draw description.
    clang $CF tests/optics-frontend-replay.c tests/optics-draw-reference.c $CORE -o build/test-optics-replay
    # Vertex stream element decode check.
    clang $CF tests/optics-draw-decode.c "$P/r300_state.c" "$P/pixel.c" "$P/foundation/pm4.c" "$P/foundation/shader_decode.c" "$P/foundation/shader_eval.c" \
        -o build/test-optics-draw-decode
    build/test-optics-draw-decode
    # The R200 translator: a Quartz Extreme quad of the Radeon 9000 driver through the R300 builder (r200.h).
    clang $CF tests/optics-r200.c "$P/r200.c" "$P/draw.c" "$P/r300_state.c" "$P/pixel.c" "$P/foundation/pm4.c" \
        "$P/foundation/shader_decode.c" "$P/foundation/shader_eval.c" -o build/test-optics-r200
    build/test-optics-r200
    # Leopard's cross-fade at login on the Radeon 9000, from the guest's registers (u593) to the pixel.
    clang $CF tests/optics-r200-fade.c "$P/r200.c" "$P/draw.c" "$P/r300_state.c" "$P/pixel.c" "$P/foundation/pm4.c" \
        "$P/foundation/shader_decode.c" "$P/foundation/shader_eval.c" -o build/test-optics-r200-fade
    build/test-optics-r200-fade
    # The R100 rewriting: a Radeon 7500's state and packets as the R200's (r100.h).
    clang $CF tests/optics-r100.c "$P/r100.c" "$P/r200.c" "$P/draw.c" "$P/r300_state.c" "$P/pixel.c" "$P/foundation/pm4.c" \
        "$P/foundation/shader_decode.c" "$P/foundation/shader_eval.c" -o build/test-optics-r100
    build/test-optics-r100
    clang $CF tests/optics-internal-scale.c -o build/test-optics-internal-scale
    build/test-optics-internal-scale
    # CP ring boundaries: across the end, N-1 and N words, MORE, BUSY hold, budget, WPTR, header race, errors.
    clang $CF tests/optics-ring.c "$P/ring.c" "$P/foundation/pm4.c" -o build/test-optics-ring
    build/test-optics-ring
    # Indices from a buffer (3D_DRAW_INDX_2 + INDX_BUFFER, as Mesa's r300 draws) reach the executor as an INDX_2 draw.
    clang $CF tests/optics-indx-buffer.c $CORE -o build/test-optics-indx-buffer
    build/test-optics-indx-buffer 2>/dev/null
    # Completion: deferred mode (delayed and failed GPU completion, no double execution), then the default early publish.
    clang $CF tests/optics-fence.c $CORE -o build/test-optics-fence
    build/test-optics-fence 2>/dev/null
    build/test-optics-fence early 2>/dev/null
    # The CP thread beside the CPU (locking, hand-over, reset in flight, close), under ThreadSanitizer.
    clang $CF -g -fsanitize=thread tests/optics-cp-thread.c $CORE -o build/test-optics-cp-thread
    TSAN_OPTIONS=halt_on_error=1 build/test-optics-cp-thread 2>build/test-optics-cp-thread.log || { cat build/test-optics-cp-thread.log; exit 1; }
    # The lock-free map of tracked guest RAM pages (device accesses skip the device lock), with a reader beside.
    clang $CF -g -fsanitize=thread tests/optics-io-ram-map.c "$P/io.c" "$P/address.c" -o build/test-optics-io-ram-map
    TSAN_OPTIONS=halt_on_error=1 build/test-optics-io-ram-map 2>build/test-optics-io-ram-map.log || { cat build/test-optics-io-ram-map.log; exit 1; }
    # Two CPUs: the OpenPIC as AppleMPIC drives it.
    clang -std=c11 -D_DARWIN_C_SOURCE -O1 -g -Wall -Wextra -Werror -Wno-unknown-attributes -fsanitize=address,undefined -Iinclude tests/openpic-smp.c src/platform.c -pthread -o build/test-openpic-smp
    ASAN_OPTIONS=halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1 build/test-openpic-smp
    clang -std=c11 -D_DARWIN_C_SOURCE -O1 -g -Wall -Wextra -Werror -Wno-unknown-attributes -fsanitize=address,undefined -Iinclude tests/ohci-quiet.c src/ohci.c src/hid.c src/platform.c -pthread -o build/test-ohci-quiet
    ASAN_OPTIONS=halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1 build/test-ohci-quiet
    # Two CPUs: their lock under two threads (parallel, then taking turns), under ThreadSanitizer.
    clang -std=gnu11 -O1 -g -Wall -Wextra -Werror -Wno-unknown-attributes -fsanitize=thread tests/smp-lock.c "$E"/smp.c -pthread -o build/test-smp-lock
    TSAN_OPTIONS=halt_on_error=1 build/test-smp-lock
    TSAN_OPTIONS=halt_on_error=1 build/test-smp-lock serial
    clang -std=c11 -D_DARWIN_C_SOURCE -O1 -g -Wall -Wextra -Werror -Wno-unknown-attributes -fsanitize=thread -Iinclude tests/event-poll.c src/platform.c -pthread -o build/test-event-poll
    TSAN_OPTIONS=halt_on_error=1 build/test-event-poll
    # A draw waiting for its shader (OPTICS_EXEC_BUSY) leaves the device lock free; its compile's completion runs it once.
    clang $CF -g -fsanitize=thread tests/optics-draw-defer.c $CORE -o build/test-optics-draw-defer
    TSAN_OPTIONS=halt_on_error=1 build/test-optics-draw-defer 2>build/test-optics-draw-defer.log || { cat build/test-optics-draw-defer.log; exit 1; }
    # A GPU wait inside an executor call on the CP thread leaves the device lock free; `held` is the negative control.
    clang $CF -g -fsanitize=thread tests/optics-gpu-wait.c $CORE -o build/test-optics-gpu-wait
    TSAN_OPTIONS=halt_on_error=1 build/test-optics-gpu-wait 2>build/test-optics-gpu-wait.log || { cat build/test-optics-gpu-wait.log; exit 1; }
    TSAN_OPTIONS=halt_on_error=1 build/test-optics-gpu-wait held 2>>build/test-optics-gpu-wait.log || { cat build/test-optics-gpu-wait.log; exit 1; }
    # Fast VRAM on real HVF stage-2 protection; the argument run bypasses the protection (negative control).
    clang $CF tests/optics-guard-hvf.c $CORE "$P/cpu_access.c" "$P/cpu_guard.c" -framework Hypervisor -o build/test-optics-guard-hvf
    codesign --force --sign - --entitlements "$E"/hv.entitlements build/test-optics-guard-hvf
    build/test-optics-guard-hvf 2>/dev/null
    build/test-optics-guard-hvf bypass 2>/dev/null
    # The same replay through the PRODUCT Metal executor (no OPTICS_REFERENCE): checks the GPU path against the trace.
    clang $CF tests/optics-frontend-replay.c tests/optics-draw-reference.c src/platform.c -Wl,-force_load,"$O/liboptics.a" -framework Metal -framework Foundation -lc++ -o build/test-optics-replay-metal
    # Independent depth/stencil storage in the product Metal executor (shared and alternating ZB buffers, CPU-write drop).
    clang $CF tests/optics-depth-metal.c src/platform.c -Wl,-force_load,"$O/liboptics.a" -framework Metal -framework Foundation -lc++ -o build/test-optics-depth-metal
    # Internal resolution in the product Metal renderer; run it with 1, 1.5 and 2 (it sets OPTICS_INTERNAL itself).
    clang $CF -c src/platform.c -o "$O/platform-test.o"
    clang++ -std=c++17 -fobjc-arc -O2 -Wall -Wextra -Werror -Wno-unknown-attributes -I"$P" -I"$P/foundation" tests/optics-internal-scale-metal.mm "$O/platform-test.o" \
        -Wl,-force_load,"$O/liboptics.a" -framework Metal -framework Foundation -o build/test-optics-internal-scale-metal
    # The Voodoo5 pipeline on Metal against the walk on the CPU: random states and triangles, then the 3D scenes.
    for t in gpu 3d; do
        clang -std=c11 -O2 -Wall -Wextra -Werror -Wno-unknown-attributes -DPT_VSA_GPU=2 -Iinclude -Isrc tests/vsa100-$t.c src/vsa100*.c "$D/vsa100_metal.o" \
            -framework Metal -framework Foundation -lc++ -o build/test-vsa100-$t-metal
        build/test-vsa100-$t-metal
    done
fi
# Link audit: the engine links system frameworks only (no GLib, shader cross-compilers, pixman or Vulkan).
if otool -L "$OUT" | grep -E -i "glib|intl|shaderc|spirv|pixman|vulkan"; then echo "the engine links a third-party library" >&2; exit 1; fi
echo "engine: $OUT ($(shasum -a 256 "$OUT" | cut -c1-16)); link audit clean"
if [ -z "$g5flags" ]; then python3 tools/check-product-engine.py "$OUT"; fi
