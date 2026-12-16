#!/bin/sh
# SPDX-License-Identifier: GPL-2.0-or-later
# Ptolemy for iOS: the engine (src/firmware.c, Epicycle with the software MMU and epicycle/nohv.c in place of HVF,
# the devices, Optics and the Voodoo on Metal) inside src/ios/ptolemy_ios.m, as build/ios/<sdk>/Ptolemy.app and
# Ptolemy.ipa. Needs Xcode with the iOS SDK.
#   PT_IOS_SDK        iphoneos (default) or iphonesimulator
#   PT_IOS_ROM        the firmware (openbios-ppc); default: the one in /Applications/Ptolemy.app
#   PT_IOS_IDENTITY   codesign identity (default "-": ad hoc, for signing again on the way to the phone)
#   PT_IOS_BUNDLE_ID  default com.coreycusick.ptolemy
#   PT_IOS_ENTITLEMENTS  default ios/Ptolemy.entitlements (debugging for JIT, extended addressing, increased memory limit)
# Left out on iOS (src/ios/stubs_ios.c): vmnet (the user-mode NAT is used), the web gateway and Antikythera, the camera.
set -eu
cd "$(dirname "$0")/.."
SDK=${PT_IOS_SDK:-iphoneos}
case $SDK in
iphoneos) TARGET=arm64-apple-ios18.0 ;;
iphonesimulator) TARGET=arm64-apple-ios18.0-simulator ;;
*) echo "PT_IOS_SDK: iphoneos or iphonesimulator" >&2; exit 2 ;;
esac
E=epicycle
P=src/optics
B=build/ios/$SDK
O=$B/obj
APP=$B/Ptolemy.app
mkdir -p "$O"
CC="xcrun -sdk $SDK clang -target $TARGET"
CXX="xcrun -sdk $SDK clang++ -target $TARGET"
FL="-O2 -g -Wall -Wno-unknown-attributes -D_DARWIN_C_SOURCE -Iinclude -I$P -I$P/foundation -I$E -I$O"
objs=""
unit() { # source [flags...]: one object, in the order given
    s=$1
    shift
    o="$O/$(echo "$s" | tr / _).o"
    case $s in
    # C++23: the iOS SDK's Metal headers bring <stdatomic.h>, which libc++'s <atomic> takes only from C++23 on.
    # Optics' C++ sees only its own headers, as in tools/build-optics.sh.
    $P/*.mm) $CXX -std=c++23 -fobjc-arc -O2 -g -Wall -Wno-unknown-attributes -I$P -I$P/foundation "$@" -c "$s" -o "$o" ;;
    *.mm) $CXX -std=c++23 -fobjc-arc $FL "$@" -c "$s" -o "$o" ;;
    *.m) $CC -fobjc-arc $FL "$@" -c "$s" -o "$o" ;;
    *) $CC -std=gnu11 $FL "$@" -c "$s" -o "$o" ;;
    esac
    objs="$objs $o"
}
echo "== $SDK: compiling"
# The CPU: Epicycle with the software MMU, the board's HVF calls over it
for f in interp altivec mmu jit softmmu nohv; do unit "$E/$f.c"; done
# The machine; its main() is the app's engine thread's (pt_firmware_main)
unit src/firmware.c -Dmain=pt_firmware_main
# Devices, as tools/build-optics.sh lists them (audio_macos.c opens RemoteIO on iOS)
for f in platform block dma scsi atapi ata hid input usb_msc usb_uvc ohci audio audio_macos pmu i2c nvram board devices \
    net_rtl net_gem net_user web voodoo1 vsa100 vsa100_2d vsa100_3d vsa100_fifo vsa100_gpu vsa100_pair vsa100_pixel \
    vsa100_texture agent export agent_guest video_guest video_macos; do
    unit "src/$f.c"
done
{
    echo 'R"PTVSA('
    awk '/^#include "pt_vsa100_pipe.h"/ { while ((getline line < "include/pt_vsa100_pipe.h") > 0) print line; next } { print }' \
        src/vsa100_metal.metal
    echo ')PTVSA"'
} > "$O/vsa100_metal_source.inc"
unit src/vsa100_metal.mm
# Optics: the Radeon frontend, its draw decoder and the Metal renderer
for f in frontend gui2d draw r200 r100 ring command_stream r300_state pixel address io guard timeline diagnostics \
    foundation/pm4 foundation/msaa foundation/resolve foundation/shader_decode foundation/shader_eval \
    foundation/shader_msl cpu_access cpu_guard; do
    unit "$P/$f.c"
done
unit "$P/frontend_host_macos.m"
unit "$P/foundation/surface_metal.m"
for f in renderer frontend_metal diagnostics_metal; do unit "$P/$f.mm"; done
# The app
unit src/ios/ptolemy_ios.m
unit src/ios/stubs_ios.c
echo "== linking"
rm -rf "$APP"
mkdir -p "$APP"
$CXX $objs -framework UIKit -framework Metal -framework QuartzCore -framework Foundation \
    -framework CoreGraphics -framework AudioToolbox -framework AVFoundation -framework CoreMedia -framework CoreVideo \
    -framework VideoToolbox -framework ImageIO -framework CoreText -framework IOSurface -framework UniformTypeIdentifiers -o "$APP/Ptolemy"
ID=${PT_IOS_BUNDLE_ID:-com.coreycusick.ptolemy}
cat > "$APP/Info.plist" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
	<key>CFBundleExecutable</key><string>Ptolemy</string>
	<key>CFBundleIdentifier</key><string>$ID</string>
	<key>CFBundleName</key><string>Ptolemy</string>
	<key>CFBundleDisplayName</key><string>Ptolemy</string>
	<key>CFBundlePackageType</key><string>APPL</string>
	<key>CFBundleShortVersionString</key><string>1.0</string>
	<key>CFBundleVersion</key><string>$(date +%Y%m%d.%H%M)</string>
	<key>CFBundleSupportedPlatforms</key><array><string>$( [ "$SDK" = iphoneos ] && echo iPhoneOS || echo iPhoneSimulator )</string></array>
	<key>MinimumOSVersion</key><string>18.0</string>
	<key>UIDeviceFamily</key><array><integer>1</integer><integer>2</integer></array>
	<key>UIRequiresFullScreen</key><true/>
	<key>UIStatusBarHidden</key><true/>
	<key>UILaunchScreen</key><dict/>
	<key>UISupportedInterfaceOrientations</key><array><string>UIInterfaceOrientationPortrait</string><string>UIInterfaceOrientationLandscapeLeft</string><string>UIInterfaceOrientationLandscapeRight</string></array>
	<key>UISupportedInterfaceOrientations~ipad</key><array><string>UIInterfaceOrientationPortrait</string><string>UIInterfaceOrientationLandscapeLeft</string><string>UIInterfaceOrientationLandscapeRight</string></array>
	<key>UIApplicationSupportsIndirectInputEvents</key><true/>
	<key>UIApplicationSceneManifest</key>
	<dict>
		<key>UIApplicationSupportsMultipleScenes</key><false/>
		<key>UISceneConfigurations</key>
		<dict>
			<key>UIWindowSceneSessionRoleApplication</key>
			<array><dict>
				<key>UISceneConfigurationName</key><string>Default</string>
				<key>UISceneDelegateClassName</key><string>PTSceneDelegate</string>
			</dict></array>
		</dict>
	</dict>
	<key>CFBundleIcons</key><dict><key>CFBundlePrimaryIcon</key><dict>
		<key>CFBundleIconFiles</key><array><string>AppIcon60x60</string></array>
		<key>CFBundleIconName</key><string>AppIcon</string>
	</dict></dict>
	<key>CFBundleIcons~ipad</key><dict><key>CFBundlePrimaryIcon</key><dict>
		<key>CFBundleIconFiles</key><array><string>AppIcon60x60</string><string>AppIcon76x76</string></array>
		<key>CFBundleIconName</key><string>AppIcon</string>
	</dict></dict>
	<key>LSApplicationQueriesSchemes</key><array><string>stikdebug</string></array>
	<key>UIFileSharingEnabled</key><true/>
	<key>LSSupportsOpeningDocumentsInPlace</key><true/>
	<key>UIBackgroundModes</key><array><string>audio</string></array>
	<key>DTPlatformName</key><string>$SDK</string>
</dict>
</plist>
PLIST
# The icon: ios/AppIcon-1024.png (Ptolemy's own, assets/app-icon-macos-1024.png made full-bleed), compiled into an
# asset catalog by actool; the sizes iOS asks for are also loose files beside it (CFBundleIconFiles), should actool
# not run.
ICON=ios/AppIcon-1024.png
if [ -f "$ICON" ]; then
    XC="$B/icon/Assets.xcassets"
    rm -rf "$B/icon" && mkdir -p "$XC/AppIcon.appiconset"
    cp "$ICON" "$XC/AppIcon.appiconset/AppIcon-1024.png"
    printf '{"images":[{"filename":"AppIcon-1024.png","idiom":"universal","platform":"ios","size":"1024x1024"}],"info":{"author":"xcode","version":1}}\n' \
        > "$XC/AppIcon.appiconset/Contents.json"
    printf '{"info":{"author":"xcode","version":1}}\n' > "$XC/Contents.json"
    xcrun actool "$XC" --compile "$APP" --platform "$SDK" --minimum-deployment-target 18.0 --app-icon AppIcon \
        --target-device iphone --target-device ipad --output-partial-info-plist "$B/icon/partial.plist" >/dev/null ||
        echo "warning: actool failed: the loose icon files only" >&2
    for spec in 120:AppIcon60x60@2x 180:AppIcon60x60@3x 152:AppIcon76x76@2x~ipad 167:AppIcon83.5x83.5@2x~ipad; do
        sips -z "${spec%%:*}" "${spec%%:*}" "$ICON" --out "$APP/${spec#*:}.png" >/dev/null
    done
fi
ROM=${PT_IOS_ROM:-/Applications/Ptolemy.app/Contents/Resources/openbios-ppc}
if [ -f "$ROM" ]; then cp -X "$ROM" "$APP/openbios-ppc"; else echo "warning: no firmware at $ROM (PT_IOS_ROM): the app will say so" >&2; fi
# Ptolemy Tools: the desktop's PtolemyTools.dmg as a disc the app puts in the drive (Install Ptolemy Tools): an HFS+ and
# ISO 9660/Joliet hybrid, so install.command keeps its mode; with guest/tools/install.command if the medium lacks it.
TOOLS=${PT_IOS_TOOLS:-/Applications/Ptolemy.app/Contents/Resources/PtolemyTools.dmg}
if [ -f "$TOOLS" ]; then
    T=$(mktemp -d /tmp/ptolemy-tools.XXXXXX)
    mkdir "$T/mnt" "$T/disc"
    hdiutil attach -quiet -readonly -nobrowse -noverify -mountpoint "$T/mnt" "$TOOLS"
    for f in "$T/mnt"/*; do cp -R "$f" "$T/disc/"; done
    hdiutil detach -quiet "$T/mnt"
    [ -f "$T/disc/install.command" ] || cp guest/tools/install.command "$T/disc/"
    chmod 755 "$T/disc/install.command"
    hdiutil makehybrid -quiet -hfs -iso -joliet -default-volume-name "Ptolemy Tools" -o "$APP/PtolemyTools.iso" "$T/disc"
    rm -rf "$T"
    echo "== Ptolemy Tools disc from $TOOLS"
else
    echo "warning: no Ptolemy Tools at $TOOLS (PT_IOS_TOOLS): Install Ptolemy Tools will say so" >&2
fi
# The Simulator runs the app as a Mac process: JIT and the large reservations need no entitlement there, and macOS
# refuses restricted entitlements on an ad hoc signature ("Security policy issue"). The phone gets them.
if [ "$SDK" = iphonesimulator ] && [ -z "${PT_IOS_ENTITLEMENTS:-}" ]; then
    codesign --force --sign "${PT_IOS_IDENTITY:--}" "$APP"
else
    codesign --force --sign "${PT_IOS_IDENTITY:--}" --entitlements "${PT_IOS_ENTITLEMENTS:-ios/Ptolemy.entitlements}" "$APP"
fi
echo "== build $(/usr/libexec/PlistBuddy -c 'Print :CFBundleVersion' "$APP/Info.plist" 2>/dev/null)"
(cd "$B" && rm -rf Payload Ptolemy.ipa && mkdir Payload && cp -R Ptolemy.app Payload/ && zip -qry Ptolemy.ipa Payload && rm -rf Payload)
echo "== $APP and $B/Ptolemy.ipa"
