/* SPDX-License-Identifier: GPL-2.0-or-later
 * Ptolemy on iOS: the app around src/firmware.c, in place of the Mac's AppKit window (stand_window_macos.m) and its
 * launcher. UIKit owns the main thread; the machine runs on its own thread (firmware.c's main, renamed
 * pt_firmware_main by the build), which hands its window to pt_stand_window_main here: the frame is drawn by Metal from
 * the Radeon's frame lease with the Mac window's shaders, touches and keys go into the machine's input queue.
 *
 * Machines, from the app's Documents folder (the Files app: On My iPhone > Ptolemy), chosen in the library at launch:
 *   Machines/<name>/ one machine: its disk (*.sparsebundle; the library makes blank ones), nvram.bin, machine.plist
 *                    (the disc inserted, whether to start from it, memory), optional ptolemy-env.txt/ptolemy-args.txt
 *   *.iso, *.cdr     discs (an image of the install DVD), shared by the machines
 *   ptolemy-env.txt  optional: NAME=value lines set before the engine starts (PT_STATS=1, PT_EDID_MODE=1024x768, ...)
 *   session.log      the engine's output of the last run
 * A disk left in Documents itself (before machines) becomes a machine of its own. One machine per process.
 * Touch: one finger is the mouse (tap clicks, drag drags), two fingers tap a right click, three fingers tap the
 * on-screen keyboard (or the toolbar's keyboard button). A hardware keyboard, mouse or trackpad goes to the guest as it
 * is. On a big, near-square screen (the Duo open) the toolbar's laptop button shows the machine as a PowerBook G4
 * Titanium held open: the screen in its lid above the fold, the keyboard and trackpad on the deck below. */
#import <UIKit/UIKit.h>
#import <Metal/Metal.h>
#import <QuartzCore/CAMetalLayer.h>
#import <AVFoundation/AVFoundation.h>
#import <UniformTypeIdentifiers/UniformTypeIdentifiers.h>
#include "stand_window.h"
#include "pt_boot_mode.h"
#include <arpa/inet.h>
#include <errno.h>
#include <fcntl.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <pthread.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#include <stdatomic.h>

int pt_firmware_main(int argc, char **argv);

static NSString *const shader =
        @"#include <metal_stdlib>\n"
         "using namespace metal;\n"
         "struct V { float4 pos [[position]]; };\n"
         "vertex V vs(uint id [[vertex_id]]) {\n"
         "    float2 p = float2((id << 1) & 2, id & 2);\n"
         "    V v;\n"
         "    v.pos = float4(p * 2 - 1, 0, 1);\n"
         "    return v;\n"
         "}\n"
         "struct P {\n"
         "    uint w, h, bpp, line, start, be, pad0, pad1;\n"
         "    float2 scale, offset;\n"
         "    int2 cursor;\n"
         "    uint2 size;\n"
         "    uint visible, gamma, pad3, pad4;\n"
         "};\n"
         "float3 hwcursor(float3 c, float2 g, constant P &p, device const uint *cur) {\n"
         "    int2 cp = int2(g) - p.cursor;\n"
         "    if (!p.visible || any(cp < int2(0)) || any(cp >= int2(p.size))) return c;\n"
         "    uint v = cur[cp.y * p.size.x + cp.x];\n"
         "    return v == 0x00ffffffu ? 255.0 - c\n"
         "            : mix(c, float3((v >> 16) & 255, (v >> 8) & 255, v & 255), float(v >> 24) / 255.0);\n"
         "}\n"
         "float4 finish(float3 c, constant P &p, constant uint *gam) {\n"
         "    if (p.gamma) {\n"
         "        uint3 i = uint3(clamp(c + 0.5, 0.0, 255.0));\n"
         "        c = float3((gam[i.r] >> 16) & 255, (gam[i.g] >> 8) & 255, gam[i.b] & 255);\n"
         "    }\n"
         "    return float4(c / 255.0, 1);\n"
         "}\n"
         "float2 share(float2 g, float2 scale, thread float2 &k) {\n"
         "    float2 r = 0.5 / scale, b = g + r;\n"
         "    k = floor(b);\n"
         "    return clamp((b - k) / (2.0 * r), 0.0, 1.0);\n"
         "}\n"
         "float3 texel(constant P &p, device const uchar *m, constant uchar4 *pal, uint x, uint y) {\n"
         "    uint a = p.start + y * p.line;\n"
         "    float3 c;\n"
         "    if (p.bpp == 32) {\n"
         "        a += x * 4;\n"
         "        c = p.be ? float3(m[a + 1], m[a + 2], m[a + 3]) : float3(m[a + 2], m[a + 1], m[a]);\n"
         "    } else if (p.bpp == 24) {\n"
         "        a += x * 3;\n"
         "        c = p.be ? float3(m[a], m[a + 1], m[a + 2]) : float3(m[a + 2], m[a + 1], m[a]);\n"
         "    } else if (p.bpp == 16 || p.bpp == 15) {\n"
         "        a += x * 2;\n"
         "        uint v = p.be ? (uint(m[a]) << 8 | uint(m[a + 1])) : (uint(m[a + 1]) << 8 | uint(m[a]));\n"
         "        c = p.bpp == 15 ? float3((v >> 10 & 31) << 3, (v >> 5 & 31) << 3, (v & 31) << 3)\n"
         "                : float3((v >> 11 & 31) << 3, (v >> 5 & 63) << 2, (v & 31) << 3);\n"
         "    } else {\n"
         "        uchar4 q = pal[m[a + x]];\n"
         "        c = float3(q.x, q.y, q.z);\n"
         "    }\n"
         "    return c;\n"
         "}\n"
         "fragment float4 fs(V in [[stage_in]], constant P &p [[buffer(0)]], device const uchar *m [[buffer(1)]],\n"
         "        constant uchar4 *pal [[buffer(2)]], device const uint *cur [[buffer(3)]],\n"
         "        constant uint *gam [[buffer(4)]]) {\n"
         "    float2 g = (in.pos.xy - p.offset) / p.scale, k;\n"
         "    if (g.x < 0 || g.y < 0 || g.x >= float(p.w) || g.y >= float(p.h)) return float4(0, 0, 0, 1);\n"
         "    float2 w = share(g, p.scale, k);\n"
         "    uint2 hi = uint2(min(k, float2(p.w - 1, p.h - 1))), lo = uint2(max(k - 1.0, 0.0));\n"
         "    float3 c = mix(mix(texel(p, m, pal, lo.x, lo.y), texel(p, m, pal, hi.x, lo.y), w.x),\n"
         "            mix(texel(p, m, pal, lo.x, hi.y), texel(p, m, pal, hi.x, hi.y), w.x), w.y);\n"
         "    return finish(hwcursor(c, g, p, cur), p, gam);\n"
         "}\n"
         "fragment float4 fst(V in [[stage_in]], constant P &p [[buffer(0)]],\n"
         "        texture2d<float, access::read> t [[texture(0)]], device const uint *cur [[buffer(3)]],\n"
         "        constant uint *gam [[buffer(4)]]) {\n"
         "    float2 g = (in.pos.xy - p.offset) / p.scale, k;\n"
         "    if (g.x < 0 || g.y < 0 || g.x >= float(p.w) || g.y >= float(p.h)) return float4(0, 0, 0, 1);\n"
         "    float2 w = share(g, p.scale, k);\n"
         "    uint2 hi = uint2(min(k, float2(p.w - 1, p.h - 1))), lo = uint2(max(k - 1.0, 0.0));\n"
         "    float4 q = mix(mix(t.read(lo), t.read(uint2(hi.x, lo.y)), w.x), mix(t.read(uint2(lo.x, hi.y)), t.read(hi), w.x), w.y);\n"
         "    return finish(hwcursor((p.be ? float3(q.g, q.r, q.a) : float3(q.r, q.g, q.b)) * 255.0, g, p,\n"
         "            cur), p, gam);\n"
         "}\n"
         "fragment float4 fstl(V in [[stage_in]], constant P &p [[buffer(0)]], texture2d<float> t [[texture(0)]],\n"
         "        device const uint *cur [[buffer(3)]], constant uint *gam [[buffer(4)]]) {\n"
         "    constexpr sampler lin(filter::linear, address::clamp_to_edge);\n"
         "    float2 g = (in.pos.xy - p.offset) / p.scale, size = float2(p.w, p.h);\n"
         "    if (g.x < 0 || g.y < 0 || g.x >= size.x || g.y >= size.y) return float4(0, 0, 0, 1);\n"
         "    float m = float(p.pad0) * 0.5;\n"
         "    float4 q = p.scale.x < m || p.scale.y < m\n"
         "            ? t.sample(lin, min(g * m, size * m - 0.5) / float2(t.get_width(), t.get_height()))\n"
         "            : t.read(uint2(g * m));\n"
         "    return finish(hwcursor((p.be ? float3(q.g, q.r, q.a) : float3(q.r, q.g, q.b)) * 255.0, g, p,\n"
         "            cur), p, gam);\n"
         "}\n";

typedef struct {
    uint32_t w, h, bpp, line, start, be, pad0, pad1;
    float sx, sy, ox, oy;
    int32_t cx, cy;
    uint32_t cw, ch, visible, gamma, pad3, pad4;
} Params;

static PtStandWindow *config;
static PtInputSink sink;
/* The guest's image in its view: 0 fit (whole multiples when that is close), 1 whole multiples only, 2 stretch to
 * fill, 3 actual pixels (one guest pixel to one of the screen's, centered) */
static _Atomic int scale_mode;
/* Touches on the guest's screen: 0 a touchscreen (the pointer goes where the finger is), 1 a trackpad (the finger
 * moves the pointer; tap clicks, tap and drag drags, two fingers tap a right click and drag to scroll) */
static _Atomic int pointer_mode;

// --- the guest's display -------------------------------------------------------------------------------------------
/* US layout: an ASCII character of the on-screen keyboard as a USB HID usage (page 7) and whether it needs Shift. */
static int ascii_usage(unichar ch, int *shift) {
    static const char plain[] = "`1234567890-=qwertyuiop[]\\asdfghjkl;'zxcvbnm,./";
    static const char shifted[] = "~!@#$%^&*()_+QWERTYUIOP{}|ASDFGHJKL:\"ZXCVBNM<>?";
    static const uint8_t usage[] = {53, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 45, 46, 20, 26, 8,  21, 23, 28,
                                    24, 12, 18, 19, 47, 48, 49, 4,  22, 7,  9,  10, 11, 13, 14, 15, 51, 52, 29,
                                    27, 6,  25, 5,  17, 16, 54, 55, 56};
    *shift = 0;
    if (ch == ' ')
        return 44;
    if (ch == '\n' || ch == '\r')
        return 40;
    if (ch == '\t')
        return 43;
    for (unsigned i = 0; i < sizeof usage; i++) {
        if (plain[i] == ch)
            return usage[i];
        if (shifted[i] == ch) {
            *shift = 1;
            return usage[i];
        }
    }
    return 0;
}
static void send_key(unsigned usage, int pressed) {
    if (!sink.send || !usage)
        return;
    PtInputEvent e = {.type = PT_INPUT_KEY, .usage = usage, .pressed = pressed};
    sink.send(sink.opaque, &e);
}

@interface PTMetalView : UIView <UIKeyInput>
@property(nonatomic) CGRect guestRect; /* the guest's image in points, for touches */
@property(nonatomic) BOOL wantsKeyboard;
- (void)keyboard:(UITapGestureRecognizer *)g; /* the on-screen keyboard, on or off */
@end
@implementation PTMetalView {
    unsigned _buttons;
    UITouch *_finger;
    CGPoint _last;
    CGPoint _tpLast, _tpStart; /* trackpad: the finger's last place and where it went down */
    NSTimeInterval _tpTime;
    BOOL _tpMoved, _tpDragging, _tapPending;
    unsigned _tapGen;
    double _fx, _fy, _fw;
}
/* The guest's mouse, relative (the trackpad), as the deck's trackpad sends it. */
- (void)relative:(int)dx dy:(int)dy buttons:(unsigned)b wheel:(int)w {
    if (!sink.send)
        return;
    PtInputEvent e = {.type = PT_INPUT_RELATIVE, .buttons = b, .x = dx, .y = dy, .wheel = w};
    sink.send(sink.opaque, &e);
}
- (void)scroll:(UIPanGestureRecognizer *)g { /* two fingers drag: the wheel */
    CGPoint t = [g translationInView:self];
    [g setTranslation:CGPointZero inView:self];
    _fw += t.y / 8;
    int w = (int)_fw;
    _fw -= w;
    if (w)
        [self relative:0 dy:0 buttons:0 wheel:w];
}
+ (Class)layerClass {
    return [CAMetalLayer class];
}
- (CAMetalLayer *)metalLayer {
    return (CAMetalLayer *)self.layer;
}
- (instancetype)initWithFrame:(CGRect)frame {
    if (!(self = [super initWithFrame:frame]))
        return nil;
    self.multipleTouchEnabled = YES;
    self.backgroundColor = UIColor.blackColor;
    UITapGestureRecognizer *two = [[UITapGestureRecognizer alloc] initWithTarget:self action:@selector(rightClick:)];
    two.numberOfTouchesRequired = 2;
    two.cancelsTouchesInView = NO;
    [self addGestureRecognizer:two];
    UITapGestureRecognizer *three = [[UITapGestureRecognizer alloc] initWithTarget:self action:@selector(keyboard:)];
    three.numberOfTouchesRequired = 3;
    [self addGestureRecognizer:three];
    UIPanGestureRecognizer *scroll = [[UIPanGestureRecognizer alloc] initWithTarget:self action:@selector(scroll:)];
    scroll.minimumNumberOfTouches = 2;
    scroll.maximumNumberOfTouches = 2;
    scroll.cancelsTouchesInView = NO;
    [self addGestureRecognizer:scroll];
    UIHoverGestureRecognizer *hover = [[UIHoverGestureRecognizer alloc] initWithTarget:self action:@selector(hover:)];
    [self addGestureRecognizer:hover]; /* a mouse or trackpad pointer moving with no button */
    return self;
}
- (void)layoutSubviews {
    [super layoutSubviews];
    CGFloat s = self.window.screen.nativeScale > 0 ? self.window.screen.nativeScale : UIScreen.mainScreen.nativeScale;
    self.contentScaleFactor = s;
    self.metalLayer.drawableSize = CGSizeMake(self.bounds.size.width * s, self.bounds.size.height * s);
}
/* The guest's tablet: 0..32767 across its image. */
- (void)sendPoint:(CGPoint)p {
    CGRect r = CGRectIsEmpty(_guestRect) ? self.bounds : _guestRect;
    if (!sink.send || r.size.width <= 0 || r.size.height <= 0)
        return;
    double x = fmax(0, fmin(1, (p.x - r.origin.x) / r.size.width)),
           y = fmax(0, fmin(1, (p.y - r.origin.y) / r.size.height));
    PtInputEvent e = {.type = PT_INPUT_ABSOLUTE, .buttons = _buttons, .x = (int32_t)(x * 32767),
                      .y = (int32_t)(y * 32767)};
    sink.send(sink.opaque, &e);
    _last = p;
}
- (void)touchesBegan:(NSSet<UITouch *> *)touches withEvent:(UIEvent *)event {
    if (_finger || event.allTouches.count > 1)
        return;
    if (atomic_load(&pointer_mode) == 1 && touches.anyObject.type == UITouchTypeDirect) {
        _finger = touches.anyObject;
        _tpLast = _tpStart = [_finger locationInView:self];
        _tpTime = _finger.timestamp;
        _tpMoved = NO;
        if (_tapPending) { /* a tap, then down again at once: drag with the button held */
            _tapPending = NO;
            _tapGen++;
            _tpDragging = YES;
            _buttons = 1;
            [self relative:0 dy:0 buttons:1 wheel:0];
        }
        return;
    }
    _finger = touches.anyObject;
    _buttons = (event.buttonMask & UIEventButtonMaskSecondary) ? 2 : 1;
    [self sendPoint:[_finger locationInView:self]];
}
- (void)touchesMoved:(NSSet<UITouch *> *)touches withEvent:(UIEvent *)event {
    (void)event;
    if (!_finger || ![touches containsObject:_finger])
        return;
    if (atomic_load(&pointer_mode) == 1 && _finger.type == UITouchTypeDirect) {
        CGPoint p = [_finger locationInView:self];
        double dx = p.x - _tpLast.x, dy = p.y - _tpLast.y;
        _tpLast = p;
        if (hypot(p.x - _tpStart.x, p.y - _tpStart.y) > 6)
            _tpMoved = YES;
        if (event.allTouches.count > 1)
            return; /* two fingers: the scroll */
        double gain = 1.6 + 0.08 * fmin(30, hypot(dx, dy)); /* faster swipes go further */
        _fx += dx * gain;
        _fy += dy * gain;
        int ix = (int)_fx, iy = (int)_fy;
        _fx -= ix;
        _fy -= iy;
        if (ix || iy)
            [self relative:ix dy:iy buttons:_tpDragging ? 1 : 0 wheel:0];
        return;
    }
    [self sendPoint:[_finger locationInView:self]];
}
- (void)touchesEnded:(NSSet<UITouch *> *)touches withEvent:(UIEvent *)event {
    (void)event;
    if (!_finger || ![touches containsObject:_finger])
        return;
    if (atomic_load(&pointer_mode) == 1 && _finger.type == UITouchTypeDirect) {
        BOOL tap = !_tpMoved && _finger.timestamp - _tpTime < 0.25 && event.allTouches.count <= 1;
        _finger = nil;
        if (_tpDragging) {
            _tpDragging = NO;
            _buttons = 0;
            [self relative:0 dy:0 buttons:0 wheel:0];
            return;
        }
        if (tap) { /* a click, unless the finger comes down again soon (a drag) */
            _tapPending = YES;
            unsigned gen = ++_tapGen;
            __weak PTMetalView *weak = self;
            dispatch_after(dispatch_time(DISPATCH_TIME_NOW, 250 * NSEC_PER_MSEC), dispatch_get_main_queue(), ^{
                PTMetalView *v = weak;
                if (!v || !v->_tapPending || v->_tapGen != gen)
                    return;
                v->_tapPending = NO;
                [v relative:0 dy:0 buttons:1 wheel:0];
                [v relative:0 dy:0 buttons:0 wheel:0];
            });
        }
        return;
    }
    CGPoint p = [_finger locationInView:self];
    _finger = nil;
    _buttons = 0;
    [self sendPoint:p];
}
- (void)touchesCancelled:(NSSet<UITouch *> *)touches withEvent:(UIEvent *)event {
    [self touchesEnded:touches withEvent:event];
}
- (void)hover:(UIHoverGestureRecognizer *)g {
    if (!_finger)
        [self sendPoint:[g locationInView:self]];
}
- (void)rightClick:(UITapGestureRecognizer *)g {
    if (g.state != UIGestureRecognizerStateRecognized)
        return;
    _finger = nil;
    if (atomic_load(&pointer_mode) == 1) { /* trackpad: where the pointer is */
        _tpDragging = NO;
        [self relative:0 dy:0 buttons:2 wheel:0];
        [self relative:0 dy:0 buttons:0 wheel:0];
        return;
    }
    CGPoint p = [g locationInView:self];
    _buttons = 2;
    [self sendPoint:p];
    _buttons = 0;
    [self sendPoint:p];
}
- (void)keyboard:(UITapGestureRecognizer *)g {
    (void)g;
    if (self.isFirstResponder && _wantsKeyboard) {
        _wantsKeyboard = NO;
        [self resignFirstResponder];
        [self becomeFirstResponder]; /* hardware keys still come; the on-screen keyboard goes */
    } else {
        _wantsKeyboard = YES;
        [self resignFirstResponder];
        [self becomeFirstResponder];
    }
}
- (BOOL)canBecomeFirstResponder {
    return YES;
}
- (UIView *)inputView { /* no on-screen keyboard unless asked for */
    return _wantsKeyboard ? nil : [[UIView alloc] initWithFrame:CGRectZero];
}
- (UITextAutocorrectionType)autocorrectionType {
    return UITextAutocorrectionTypeNo;
}
- (UITextAutocapitalizationType)autocapitalizationType {
    return UITextAutocapitalizationTypeNone;
}
- (UITextSpellCheckingType)spellCheckingType {
    return UITextSpellCheckingTypeNo;
}
- (UITextSmartQuotesType)smartQuotesType {
    return UITextSmartQuotesTypeNo;
}
- (UITextSmartDashesType)smartDashesType {
    return UITextSmartDashesTypeNo;
}
- (BOOL)hasText {
    return YES;
}
- (void)insertText:(NSString *)text { /* the on-screen keyboard (a hardware keyboard comes through pressesBegan) */
    for (NSUInteger i = 0; i < text.length; i++) {
        int shift;
        unsigned u = (unsigned)ascii_usage([text characterAtIndex:i], &shift);
        if (!u)
            continue;
        if (shift)
            send_key(225, 1);
        send_key(u, 1);
        send_key(u, 0);
        if (shift)
            send_key(225, 0);
    }
}
- (void)deleteBackward {
    send_key(42, 1);
    send_key(42, 0);
}
/* A hardware keyboard: its HID usages as they are (UIKeyboardHIDUsage is the USB page 7 usage). */
- (void)pressesBegan:(NSSet<UIPress *> *)presses withEvent:(UIPressesEvent *)event {
    BOOL handled = NO;
    for (UIPress *p in presses)
        if (p.key) {
            send_key((unsigned)p.key.keyCode, 1);
            handled = YES;
        }
    if (!handled)
        [super pressesBegan:presses withEvent:event];
}
- (void)pressesEnded:(NSSet<UIPress *> *)presses withEvent:(UIPressesEvent *)event {
    BOOL handled = NO;
    for (UIPress *p in presses)
        if (p.key) {
            send_key((unsigned)p.key.keyCode, 0);
            handled = YES;
        }
    if (!handled)
        [super pressesEnded:presses withEvent:event];
}
- (void)pressesCancelled:(NSSet<UIPress *> *)presses withEvent:(UIPressesEvent *)event {
    [self pressesEnded:presses withEvent:event];
}
@end

/* The Mac window's presenter (stand_window_macos.m PTStandPresenter) without its menus, scaling modes and MetalFX: the
 * Radeon's frame, aspect-fit, with the guest's hardware cursor and gamma, at the display's rate. */
@interface PTPresenter : NSObject
- (instancetype)initWithView:(PTMetalView *)view;
- (void)stop;
@end
@implementation PTPresenter {
    id<MTLDevice> _dev;
    id<MTLCommandQueue> _queue;
    id<MTLRenderPipelineState> _pipe, _pipeTexture, _pipeLarge;
    PTMetalView *_view;
    CADisplayLink *_link;
    id<MTLCommandBuffer> _last;
    id<MTLBuffer> _cursor;
    uint32_t _cursorGen, _cursorW, _cursorH, _gammaGen, _gamma[256];
    BOOL _gammaOn;
    Params _shown;
    PtGpuTicket _shownTicket;
    uint32_t _shownCursorGen, _shownGammaGen;
    CGSize _shownSize;
}
- (instancetype)initWithView:(PTMetalView *)view {
    if (!(self = [super init]))
        return nil;
    _view = view;
    _dev = MTLCreateSystemDefaultDevice();
    _queue = [_dev newCommandQueue];
    view.metalLayer.device = _dev;
    view.metalLayer.pixelFormat = MTLPixelFormatBGRA8Unorm;
    view.metalLayer.framebufferOnly = YES;
    NSError *e = nil;
    id<MTLLibrary> lib = [_dev newLibraryWithSource:shader options:nil error:&e];
    if (!lib) {
        NSLog(@"Metal: %@", e);
        return nil;
    }
    MTLRenderPipelineDescriptor *d = [MTLRenderPipelineDescriptor new];
    d.vertexFunction = [lib newFunctionWithName:@"vs"];
    d.colorAttachments[0].pixelFormat = view.metalLayer.pixelFormat;
    d.fragmentFunction = [lib newFunctionWithName:@"fs"];
    _pipe = [_dev newRenderPipelineStateWithDescriptor:d error:&e];
    d.fragmentFunction = [lib newFunctionWithName:@"fst"];
    _pipeTexture = [_dev newRenderPipelineStateWithDescriptor:d error:&e];
    d.fragmentFunction = [lib newFunctionWithName:@"fstl"];
    _pipeLarge = [_dev newRenderPipelineStateWithDescriptor:d error:&e];
    if (!_pipe || !_pipeTexture || !_pipeLarge) {
        NSLog(@"Metal: %@", e);
        return nil;
    }
    _cursor = [_dev newBufferWithLength:64 * 64 * 4 options:MTLResourceStorageModeShared];
    _link = [CADisplayLink displayLinkWithTarget:self selector:@selector(frame:)];
    _link.preferredFrameRateRange = CAFrameRateRangeMake(60, 60, 60);
    [_link addToRunLoop:NSRunLoop.mainRunLoop forMode:NSRunLoopCommonModes];
    return self;
}
- (void)frame:(CADisplayLink *)link {
    (void)link;
    PtRadeonFrame rf = {0};
    PtRadeon *card = config ? *config->radeon : NULL;
    if (!card || !pt_radeon_frame_acquire(card, &rf))
        return;
    CGSize ds = _view.metalLayer.drawableSize;
    Params p = {0};
    double s = fmin(ds.width / rf.width, ds.height / rf.height), sx, sy;
    switch (atomic_load(&scale_mode)) {
    case 1: /* whole multiples, when it fits at all */
        if (s >= 1)
            s = floor(s);
        sx = sy = s;
        break;
    case 2:
        sx = ds.width / rf.width;
        sy = ds.height / rf.height;
        break;
    case 3:
        sx = sy = 1;
        break;
    default:
        if (s > 1 && s - floor(s) < 0.02 * s)
            s = floor(s);
        sx = sy = s;
    }
    p.sx = (float)sx;
    p.sy = (float)sy;
    p.ox = (float)floor((ds.width - rf.width * sx) / 2);
    p.oy = (float)floor((ds.height - rf.height * sy) / 2);
    p.w = rf.width;
    p.h = rf.height;
    p.bpp = rf.bpp;
    p.line = rf.line;
    p.be = rf.big_endian;
    id<MTLTexture> native = (__bridge id<MTLTexture>)rf.metal_texture;
    unsigned internal = native && rf.line >= 8 ? (unsigned)(2 * native.width / (rf.line / 4)) : 2;
    if (internal < 2 || internal > 4)
        internal = 2;
    if (internal > 2)
        p.pad0 = internal;
    PtHwCursor *hc = config->hw_cursor;
    uint64_t pos = atomic_load(&hc->pos);
    pthread_mutex_lock(&hc->lock);
    if (hc->gen != _cursorGen) {
        _cursorGen = hc->gen;
        _cursorW = hc->w;
        _cursorH = hc->h;
        _cursor = [_dev newBufferWithBytes:hc->image length:sizeof hc->image options:MTLResourceStorageModeShared];
    }
    if (hc->gamma_gen != _gammaGen) {
        _gammaGen = hc->gamma_gen;
        _gammaOn = hc->gamma_on;
        memcpy(_gamma, hc->gamma, sizeof _gamma);
    }
    pthread_mutex_unlock(&hc->lock);
    p.cx = (int16_t)pos;
    p.cy = (int16_t)(pos >> 16);
    p.cw = _cursorW;
    p.ch = _cursorH;
    p.visible = (pos >> 32 & 1) && _cursorW;
    p.gamma = _gammaOn;
    CGFloat k = _view.contentScaleFactor > 0 ? _view.contentScaleFactor : 1;
    _view.guestRect = CGRectMake(p.ox / k, p.oy / k, rf.width * p.sx / k, rf.height * p.sy / k);
    if (_last && rf.ticket.epoch == _shownTicket.epoch && rf.ticket.seq == _shownTicket.seq &&
        _cursorGen == _shownCursorGen && _gammaGen == _shownGammaGen && CGSizeEqualToSize(ds, _shownSize) &&
        !memcmp(&p, &_shown, sizeof p)) {
        pt_radeon_frame_release(card, &rf);
        return;
    }
    id<CAMetalDrawable> drawable = [_view.metalLayer nextDrawable];
    if (!drawable) {
        pt_radeon_frame_release(card, &rf);
        return;
    }
    _shown = p;
    _shownTicket = rf.ticket;
    _shownCursorGen = _cursorGen;
    _shownGammaGen = _gammaGen;
    _shownSize = ds;
    MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
    rp.colorAttachments[0].texture = drawable.texture;
    rp.colorAttachments[0].loadAction = MTLLoadActionClear;
    rp.colorAttachments[0].clearColor = MTLClearColorMake(0, 0, 0, 1);
    rp.colorAttachments[0].storeAction = MTLStoreActionStore;
    id<MTLCommandBuffer> cb = [_queue commandBuffer];
    id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:rp];
    if (rf.metal_texture) {
        [enc setRenderPipelineState:internal > 2 ? _pipeLarge : _pipeTexture];
        [enc setFragmentBytes:&p length:sizeof p atIndex:0];
        [enc setFragmentTexture:native atIndex:0];
    } else {
        [enc setRenderPipelineState:_pipe];
        [enc setFragmentBytes:&p length:sizeof p atIndex:0];
        [enc setFragmentBuffer:(__bridge id<MTLBuffer>)rf.metal_buffer offset:0 atIndex:1];
        [enc setFragmentBytes:rf.palette length:sizeof rf.palette atIndex:2];
    }
    [enc setFragmentBuffer:_cursor offset:0 atIndex:3];
    [enc setFragmentBytes:_gamma length:sizeof _gamma atIndex:4];
    [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
    [enc endEncoding];
    [cb addCompletedHandler:^(id<MTLCommandBuffer> done) {
        (void)done;
        pt_radeon_frame_release(card, &rf);
    }];
    [cb presentDrawable:drawable];
    [cb commit];
    _last = cb;
}
- (void)stop {
    [_link invalidate];
    _link = nil;
    [_last waitUntilCompleted];
    _last = nil;
}
@end

// --- the PowerBook G4 Titanium look (the Duo's big screen, held open like a laptop) ----------------------------------
static UIColor *rgb(unsigned v, CGFloat a) {
    return [UIColor colorWithRed:(v >> 16 & 255) / 255.0 green:(v >> 8 & 255) / 255.0 blue:(v & 255) / 255.0 alpha:a];
}
static void send_relative(int dx, int dy, unsigned buttons, int wheel) {
    if (!sink.send)
        return;
    PtInputEvent e = {.type = PT_INPUT_RELATIVE, .buttons = buttons, .x = dx, .y = dy, .wheel = wheel};
    sink.send(sink.opaque, &e);
}
/* corner and rimWidth are fractions of the half's smaller side and width respectively. */
typedef struct {
    const char *key, *name;
    unsigned top, bottom, rim;
    CGFloat corner, rimWidth;
    int grain; /* brushed metal */
    unsigned bezel, screenFrame; /* screenFrame: a dark frame around the screen in a light bezel; 0 none */
    unsigned well, key_, keyLit, keyEdge, keyText;
    CGFloat keyAlpha, hiAlpha, edgeAlpha;
    unsigned pad, padEdge, button, hinge, hingeLine, label;
    CGFloat aspect;
    int clamshell; /* clear molded shell with a colored edge */
} Skin;
static const Skin skins[] = {
    {"titanium", "Titanium", 0xCED0D1, 0xB4B6B9, 0, 0.03, 0, 1, 0x141516, 0, 0x0C0C0D, 0x1A1B1D, 0x3E4246, 0x000000,
     0xD9DCDF, 0.94, 0.10, 0.7, 0xB4B8BB, 0x7E8286, 0xBDC1C4, 0x2C2E30, 0x6A6D70, 0xC9CCCF, 1.5, 0},
    /* matte black all over: body, bezel, keys, trackpad; a 4:3 screen */
    {"black", "Black", 0x28282A, 0x161617, 0, 0.06, 0, 0, 0x0E0E0F, 0, 0x0B0B0C, 0x1C1C1E, 0x3A3A3D, 0x000000,
     0xC8C8CC, 0.97, 0.08, 0.8, 0x1F1F21, 0x3A3A3D, 0x232325, 0x0C0C0D, 0x333336, 0x7C7C82, 4.0 / 3, 0},
    /* Ice: clear blue edge, silver white shell, white pad and turquoise button. */
    {"clamshell-ice", "Clamshell Ice", 0xF3F4EF, 0xD1D7D4, 0x167899, 0.13, 0.025, 0, 0xE4E8E3, 0x182C32,
     0xC3CBC8, 0xF2F3ED, 0xFFFFFF, 0x939F9B, 0x4D5B59, 1, 0.42, 0.7, 0xF6F7F0, 0xA0AAA5,
     0x19C4DC, 0x147C99, 0x73CBD8, 0x087F9B, 4.0 / 3, 1},
};
static const Skin *skin_named(NSString *key) {
    if ([key isEqualToString:@"bronze"]) /* a skin of an earlier build */
        key = @"black";
    for (size_t i = 0; i < sizeof skins / sizeof *skins; i++)
        if ([key isEqualToString:@(skins[i].key)])
            return &skins[i];
    return &skins[0];
}
/* The body inside its colored rim (none: r itself); the hinge edge has no rim. */
static CGRect body_inner(CGRect r, const Skin *k, BOOL hingeTop) {
    if (!k->rim)
        return r;
    CGFloat w = floor(k->rimWidth * r.size.width);
    return CGRectMake(r.origin.x + w, r.origin.y + (hingeTop ? 0 : w), r.size.width - 2 * w, r.size.height - w);
}
/* The molded Ice shell narrows at the hinge and rounds out toward the outer edge. */
static UIBezierPath *clamshell_path(CGRect r, BOOL hingeTop) {
    UIBezierPath *p = [UIBezierPath bezierPath];
    if (hingeTop) {
        [p moveToPoint:CGPointMake(0.11, 0)];
        [p addCurveToPoint:CGPointMake(0.06, 0.05) controlPoint1:CGPointMake(0.087, 0) controlPoint2:CGPointMake(0.072, 0.022)];
        [p addCurveToPoint:CGPointMake(0.005, 0.59) controlPoint1:CGPointMake(0.025, 0.16) controlPoint2:CGPointMake(0, 0.39)];
        [p addCurveToPoint:CGPointMake(0.15, 0.988) controlPoint1:CGPointMake(0, 0.84) controlPoint2:CGPointMake(0.035, 0.97)];
        [p addCurveToPoint:CGPointMake(0.5, 1) controlPoint1:CGPointMake(0.26, 1) controlPoint2:CGPointMake(0.38, 1)];
        [p addCurveToPoint:CGPointMake(0.85, 0.988) controlPoint1:CGPointMake(0.62, 1) controlPoint2:CGPointMake(0.74, 1)];
        [p addCurveToPoint:CGPointMake(0.995, 0.59) controlPoint1:CGPointMake(0.965, 0.97) controlPoint2:CGPointMake(1, 0.84)];
        [p addCurveToPoint:CGPointMake(0.94, 0.05) controlPoint1:CGPointMake(1, 0.39) controlPoint2:CGPointMake(0.975, 0.16)];
        [p addCurveToPoint:CGPointMake(0.89, 0) controlPoint1:CGPointMake(0.928, 0.022) controlPoint2:CGPointMake(0.913, 0)];
    } else {
        [p moveToPoint:CGPointMake(0.5, 0)];
        [p addCurveToPoint:CGPointMake(0.86, 0.012) controlPoint1:CGPointMake(0.67, 0) controlPoint2:CGPointMake(0.80, 0.002)];
        [p addCurveToPoint:CGPointMake(0.995, 0.26) controlPoint1:CGPointMake(0.97, 0.035) controlPoint2:CGPointMake(1.005, 0.12)];
        [p addCurveToPoint:CGPointMake(0.92, 0.92) controlPoint1:CGPointMake(1, 0.55) controlPoint2:CGPointMake(0.95, 0.81)];
        [p addCurveToPoint:CGPointMake(0.89, 1) controlPoint1:CGPointMake(0.91, 0.97) controlPoint2:CGPointMake(0.90, 1)];
        [p addLineToPoint:CGPointMake(0.11, 1)];
        [p addCurveToPoint:CGPointMake(0.08, 0.92) controlPoint1:CGPointMake(0.10, 1) controlPoint2:CGPointMake(0.09, 0.97)];
        [p addCurveToPoint:CGPointMake(0.005, 0.26) controlPoint1:CGPointMake(0.05, 0.81) controlPoint2:CGPointMake(0, 0.55)];
        [p addCurveToPoint:CGPointMake(0.14, 0.012) controlPoint1:CGPointMake(-0.005, 0.12) controlPoint2:CGPointMake(0.03, 0.035)];
        [p addCurveToPoint:CGPointMake(0.5, 0) controlPoint1:CGPointMake(0.20, 0.002) controlPoint2:CGPointMake(0.33, 0)];
    }
    [p closePath];
    [p applyTransform:CGAffineTransformMake(r.size.width, 0, 0, r.size.height, r.origin.x, r.origin.y)];
    return p;
}
/* Paint a clipped gradient in view coordinates. */
static void paint_gradient(CGContextRef g, UIBezierPath *path, CGPoint from, CGPoint to, const unsigned *colors,
                           const CGFloat *stops, size_t count) {
    CGFloat c[8 * 4];
    if (count > 8)
        return;
    for (size_t i = 0; i < count; i++) {
        c[i * 4] = (colors[i] >> 16 & 255) / 255.0;
        c[i * 4 + 1] = (colors[i] >> 8 & 255) / 255.0;
        c[i * 4 + 2] = (colors[i] & 255) / 255.0;
        c[i * 4 + 3] = 1;
    }
    CGColorSpaceRef cs = CGColorSpaceCreateDeviceRGB();
    CGGradientRef gr = CGGradientCreateWithColorComponents(cs, c, stops, count);
    CGContextSaveGState(g);
    [path addClip];
    CGContextDrawLinearGradient(g, gr, from, to, kCGGradientDrawsBeforeStartLocation | kCGGradientDrawsAfterEndLocation);
    CGContextRestoreGState(g);
    CGGradientRelease(gr);
    CGColorSpaceRelease(cs);
}
static void draw_screw(CGContextRef g, CGPoint p, CGFloat d) {
    CGRect r = CGRectMake(p.x - d / 2, p.y - d / 2, d, d);
    UIBezierPath *head = [UIBezierPath bezierPathWithOvalInRect:r];
    const unsigned metal[] = {0xFCFDF8, 0xA8B4B3, 0x718582};
    const CGFloat stops[] = {0, 0.55, 1};
    paint_gradient(g, head, r.origin, CGPointMake(r.origin.x, CGRectGetMaxY(r)), metal, stops, 3);
    [rgb(0x667B79, 0.7) setStroke];
    head.lineWidth = 0.75;
    [head stroke];
    CGContextSetRGBStrokeColor(g, 0.35, 0.42, 0.41, 0.8);
    CGContextSetLineWidth(g, fmax(0.6, d * 0.11));
    CGContextMoveToPoint(g, p.x - d * 0.23, p.y + d * 0.12);
    CGContextAddLineToPoint(g, p.x + d * 0.23, p.y - d * 0.12);
    CGContextStrokePath(g);
}
/* A half of the laptop: black around its rounded outer corners, the rim, the body's gradient (and grain). */
static void draw_body(CGContextRef g, CGRect r, const Skin *k, BOOL hingeTop) {
    [UIColor.blackColor setFill];
    UIRectFill(r);
    UIRectCorner outer = hingeTop ? (UIRectCornerBottomLeft | UIRectCornerBottomRight) : (UIRectCornerTopLeft | UIRectCornerTopRight);
    CGFloat rad = k->corner * fmin(r.size.width, r.size.height);
    if (k->clamshell) {
        UIBezierPath *shell = clamshell_path(r, hingeTop);
        const unsigned glass[] = {0x183C52, 0x76B9C7, 0x2A7697, 0xA9E3E5, 0x217C9D, 0x70C6D2, 0x15516F};
        const CGFloat stops[] = {0, 0.035, 0.18, 0.45, 0.73, 0.94, 1};
        paint_gradient(g, shell, r.origin, CGPointMake(CGRectGetMaxX(r), CGRectGetMaxY(r)), glass, stops, 7);
        [rgb(0x102B3D, 1) setStroke];
        shell.lineWidth = fmax(1, r.size.width * 0.003);
        [shell stroke];
        CGFloat inset = fmax(2, r.size.width * 0.007);
        CGRect glint = CGRectInset(r, inset, inset);
        UIBezierPath *line = clamshell_path(glint, hingeTop);
        [rgb(0xD0F5F3, 0.75) setStroke];
        line.lineWidth = fmax(1, r.size.width * 0.002);
        [line stroke];
    } else if (k->rim) {
        [rgb(k->rim, 1) setFill];
        [[UIBezierPath bezierPathWithRoundedRect:r byRoundingCorners:outer cornerRadii:CGSizeMake(rad, rad)] fill];
    }
    CGRect in = body_inner(r, k, hingeTop);
    CGFloat ri = k->rim ? fmax(2, rad - floor(k->rimWidth * r.size.width)) : rad;
    UIBezierPath *body = k->clamshell ? clamshell_path(in, hingeTop)
                                     : [UIBezierPath bezierPathWithRoundedRect:in byRoundingCorners:outer cornerRadii:CGSizeMake(ri, ri)];
    CGColorSpaceRef cs = CGColorSpaceCreateDeviceRGB();
    CGFloat c[] = {(k->top >> 16 & 255) / 255.0,    (k->top >> 8 & 255) / 255.0,    (k->top & 255) / 255.0,    1,
                   (k->bottom >> 16 & 255) / 255.0, (k->bottom >> 8 & 255) / 255.0, (k->bottom & 255) / 255.0, 1};
    CGFloat at[] = {0, 1};
    CGGradientRef gr = CGGradientCreateWithColorComponents(cs, c, at, 2);
    CGContextSaveGState(g);
    [body addClip];
    CGContextDrawLinearGradient(g, gr, in.origin, CGPointMake(in.origin.x, CGRectGetMaxY(in)), 0);
    if (k->grain)
        for (CGFloat y = in.origin.y; y < CGRectGetMaxY(in); y += 1.5) {
            CGFloat a = 0.025 + 0.02 * sin(y * 12.9898);
            CGFloat v = y - floor(y / 3) * 3 < 1.5 ? 1 : 0;
            CGContextSetRGBStrokeColor(g, v, v, v, a);
            CGContextSetLineWidth(g, 0.5);
            CGContextMoveToPoint(g, in.origin.x, y);
            CGContextAddLineToPoint(g, CGRectGetMaxX(in), y);
            CGContextStrokePath(g);
        }
    CGContextRestoreGState(g);
    CGGradientRelease(gr);
    CGColorSpaceRelease(cs);
    if (k->clamshell) {
        [rgb(0x718986, 0.55) setStroke];
        body.lineWidth = 1;
        [body stroke];
    }
}

/* A small printed mark on the Ice bezel, drawn in the same coordinates as the shell. */
static void draw_apple_mark(CGContextRef g, CGRect r, UIColor *color) {
    UIBezierPath *p = [UIBezierPath bezierPath];
    [p moveToPoint:CGPointMake(0.50, 0.30)];
    [p addCurveToPoint:CGPointMake(0.22, 0.26) controlPoint1:CGPointMake(0.40, 0.30) controlPoint2:CGPointMake(0.34, 0.21)];
    [p addCurveToPoint:CGPointMake(0.23, 0.82) controlPoint1:CGPointMake(0.00, 0.34) controlPoint2:CGPointMake(0.07, 0.65)];
    [p addCurveToPoint:CGPointMake(0.50, 0.91) controlPoint1:CGPointMake(0.36, 1.00) controlPoint2:CGPointMake(0.39, 0.89)];
    [p addCurveToPoint:CGPointMake(0.79, 0.84) controlPoint1:CGPointMake(0.61, 0.90) controlPoint2:CGPointMake(0.68, 1.00)];
    [p addCurveToPoint:CGPointMake(0.91, 0.67) controlPoint1:CGPointMake(0.85, 0.77) controlPoint2:CGPointMake(0.89, 0.72)];
    [p addCurveToPoint:CGPointMake(0.88, 0.39) controlPoint1:CGPointMake(0.72, 0.57) controlPoint2:CGPointMake(0.74, 0.46)];
    [p addCurveToPoint:CGPointMake(0.50, 0.30) controlPoint1:CGPointMake(0.72, 0.20) controlPoint2:CGPointMake(0.61, 0.23)];
    [p closePath];
    [p moveToPoint:CGPointMake(0.51, 0.23)];
    [p addCurveToPoint:CGPointMake(0.73, 0.02) controlPoint1:CGPointMake(0.51, 0.10) controlPoint2:CGPointMake(0.63, 0.03)];
    [p addCurveToPoint:CGPointMake(0.51, 0.23) controlPoint1:CGPointMake(0.72, 0.15) controlPoint2:CGPointMake(0.62, 0.24)];
    [p closePath];
    CGContextSaveGState(g);
    CGContextTranslateCTM(g, r.origin.x, r.origin.y);
    CGContextScaleCTM(g, r.size.width, r.size.height);
    [color setFill];
    [p fill];
    CGContextRestoreGState(g);
}

/* The lid contains the guest screen and the badge or label strip. */
@interface PTLidView : UIView
@property(nonatomic, readonly) CGRect screenRect;
@property(nonatomic, strong) UIImage *badge; /* the user's image under the screen, else */
@property(nonatomic, copy) NSString *label;  /* a line of text there; neither: the bezel alone */
@property(nonatomic) BOOL defaultLabel;
@property(nonatomic) const Skin *skin;
@end
@implementation PTLidView
@synthesize skin = _skin;
- (const Skin *)skin {
    return _skin ? _skin : &skins[0];
}
- (void)setSkin:(const Skin *)skin {
    _skin = skin;
    [self setNeedsDisplay];
}
- (instancetype)initWithFrame:(CGRect)f {
    if ((self = [super initWithFrame:f])) {
        self.opaque = YES;
        self.contentMode = UIViewContentModeRedraw;
    }
    return self;
}
- (CGRect)bezelRect {
    CGRect b = body_inner(self.bounds, self.skin, NO);
    CGFloat m = fmax(4, b.size.width * (self.skin->clamshell ? 0.012 : 0.03));
    return CGRectInset(b, m, m);
}
/* The bezel less its border and the strip under the screen. */
- (CGRect)screenArea {
    CGRect z = self.bezelRect;
    CGFloat in = fmax(4, z.size.width * 0.018);
    CGRect a = CGRectInset(z, in, in);
    if (self.skin->clamshell) {
        CGFloat title = z.size.height * 0.055;
        a.origin.y += title;
        a.size.height -= title;
    }
    a.size.height -= self.stripHeight;
    return a;
}
- (CGFloat)stripHeight {
    return fmax(14, self.bezelRect.size.height * 0.075);
}
- (CGRect)screenRect {
    CGRect a = self.screenArea;
    CGFloat aspect = self.skin->aspect, w = a.size.width, h = w / aspect;
    if (h > a.size.height) {
        h = a.size.height;
        w = h * aspect;
    }
    return CGRectMake(floor(CGRectGetMidX(a) - w / 2), floor(CGRectGetMidY(a) - h / 2), floor(w), floor(h));
}
- (void)drawRect:(CGRect)dirty {
    (void)dirty;
    CGContextRef g = UIGraphicsGetCurrentContext();
    const Skin *k = self.skin;
    draw_body(g, self.bounds, k, NO);
    CGRect z = self.bezelRect;
    UIBezierPath *bezel = k->clamshell ? clamshell_path(z, NO)
                                      : [UIBezierPath bezierPathWithRoundedRect:z cornerRadius:fmax(6, k->corner * z.size.height * 0.4)];
    if (k->clamshell) {
        const unsigned silver[] = {0xF3F4ED, 0xDEE4DD, 0xCBD4D0};
        const CGFloat stops[] = {0, 0.48, 1};
        paint_gradient(g, bezel, z.origin, CGPointMake(z.origin.x, CGRectGetMaxY(z)), silver, stops, 3);
    } else {
        [rgb(k->bezel, 1) setFill];
        [bezel fill];
    }
    [rgb(0x000000, k->screenFrame ? 0.15 : 0.5) setStroke];
    bezel.lineWidth = 1;
    [bezel stroke];
    if (k->screenFrame) { /* a light bezel: a dark frame right around the screen */
        CGFloat f = fmax(3, z.size.width * 0.008);
        [rgb(k->screenFrame, 1) setFill];
        [[UIBezierPath bezierPathWithRoundedRect:CGRectInset(self.screenRect, -f, -f) cornerRadius:k->clamshell ? 2 : f] fill];
    }
    /* under the screen: the badge, scaled to fit the strip, or the label in thin silver letters */
    CGRect sr = self.screenRect;
    CGFloat top = CGRectGetMaxY(sr) + (k->screenFrame ? fmax(3, z.size.width * 0.008) : 0), bottom = CGRectGetMaxY(z);
    CGRect strip = CGRectMake(z.origin.x, top, z.size.width, bottom - top);
    if (k->clamshell) {
        CGFloat size = z.size.height * 0.052;
        UIFont *font = [UIFont fontWithName:@"Baskerville" size:size] ?: [UIFont fontWithName:@"TimesNewRomanPSMT" size:size]
                       ?: [UIFont systemFontOfSize:size weight:UIFontWeightLight];
        NSDictionary *at = @{NSFontAttributeName : font, NSForegroundColorAttributeName : rgb(0x293432, 1)};
        CGSize ts = [@"iBook" sizeWithAttributes:at];
        CGFloat titleBottom = CGRectGetMinY(self.screenRect) - fmax(3, z.size.width * 0.008);
        CGFloat titleY = floor((z.origin.y + titleBottom - ts.height) / 2);
        CGContextSaveGState(g);
        CGContextTranslateCTM(g, CGRectGetMidX(z), 0);
        CGContextScaleCTM(g, 0.83, 1);
        [@"iBook" drawAtPoint:CGPointMake(-ts.width / 2, titleY) withAttributes:at];
        CGContextRestoreGState(g);
        CGFloat d = fmax(4, z.size.width * 0.021);
        draw_screw(g, CGPointMake(z.origin.x + z.size.width * 0.17, CGRectGetMaxY(z) - d), d);
        draw_screw(g, CGPointMake(CGRectGetMaxX(z) - z.size.width * 0.17, CGRectGetMaxY(z) - d), d);
    }
    if (self.badge && self.badge.size.width > 0 && self.badge.size.height > 0) {
        CGFloat h = strip.size.height * 0.62, w = h * self.badge.size.width / self.badge.size.height;
        if (w > z.size.width * 0.5) {
            w = z.size.width * 0.5;
            h = w * self.badge.size.height / self.badge.size.width;
        }
        [self.badge drawInRect:CGRectMake(floor(CGRectGetMidX(strip) - w / 2), floor(CGRectGetMidY(strip) - h / 2), w, h)];
    } else if (k->clamshell && self.defaultLabel) {
        CGFloat h = strip.size.height * 0.60;
        draw_apple_mark(g, CGRectMake(CGRectGetMidX(strip) - h / 2, CGRectGetMidY(strip) - h / 2, h, h), rgb(k->label, 1));
    } else if (self.label.length) {
        CGFloat size = strip.size.height * 0.42;
        NSDictionary *at = @{
            NSFontAttributeName : [UIFont systemFontOfSize:size weight:UIFontWeightLight],
            NSForegroundColorAttributeName : rgb(k->label, 0.85),
            NSKernAttributeName : @(size * 0.06)
        };
        CGSize ts = [self.label sizeWithAttributes:at];
        [self.label drawAtPoint:CGPointMake(floor(CGRectGetMidX(strip) - ts.width / 2), floor(CGRectGetMidY(strip) - ts.height / 2))
                 withAttributes:at];
    }
}
- (void)setBadge:(UIImage *)badge {
    _badge = badge;
    [self setNeedsDisplay];
}
- (void)setLabel:(NSString *)label {
    _label = [label copy];
    [self setNeedsDisplay];
}
@end

/* The deck: the translucent black keyboard (US, as the TiBook's: function row, inverted-T arrows), the small trackpad
 * and its separate button below it. Keys are multi-touch; a tapped modifier stays down for the next key or click. */
typedef struct {
    const char *label;
    unsigned usage; /* HID page 7; 0: drawn only (fn, eject) */
    float w;
} KeyDef;
enum { K_UPDOWN = 0xFFFF, K_END = 0 };
static const KeyDef fnrow[] = {{"esc", 41, 1},  {"F1", 58, 1},  {"F2", 59, 1},  {"F3", 60, 1},  {"F4", 61, 1},
                               {"F5", 62, 1},   {"F6", 63, 1},  {"F7", 64, 1},  {"F8", 65, 1},  {"F9", 66, 1},
                               {"F10", 67, 1},  {"F11", 68, 1}, {"F12", 69, 1}, {"⏏", 0, 1}, {NULL, 0, 0}};
static const KeyDef row1[] = {{"~\n`", 53, 1}, {"!\n1", 30, 1}, {"@\n2", 31, 1}, {"#\n3", 32, 1}, {"$\n4", 33, 1},
                              {"%\n5", 34, 1}, {"^\n6", 35, 1}, {"&\n7", 36, 1}, {"*\n8", 37, 1}, {"(\n9", 38, 1},
                              {")\n0", 39, 1}, {"_\n-", 45, 1}, {"+\n=", 46, 1}, {"delete", 42, 2}, {NULL, 0, 0}};
static const KeyDef row2[] = {{"tab", 43, 1.5}, {"Q", 20, 1},   {"W", 26, 1},   {"E", 8, 1},  {"R", 21, 1},
                              {"T", 23, 1},     {"Y", 28, 1},   {"U", 24, 1},   {"I", 12, 1}, {"O", 18, 1},
                              {"P", 19, 1},     {"{\n[", 47, 1}, {"}\n]", 48, 1}, {"|\n\\", 49, 1.5}, {NULL, 0, 0}};
static const KeyDef row3[] = {{"caps lock", 57, 1.75}, {"A", 4, 1},  {"S", 22, 1},     {"D", 7, 1},
                              {"F", 9, 1},             {"G", 10, 1}, {"H", 11, 1},     {"J", 13, 1},
                              {"K", 14, 1},            {"L", 15, 1}, {":\n;", 51, 1},  {"\"\n'", 52, 1},
                              {"return", 40, 2.25},    {NULL, 0, 0}};
static const KeyDef row4[] = {{"shift", 225, 2.25}, {"Z", 29, 1}, {"X", 27, 1},    {"C", 6, 1},
                              {"V", 25, 1},         {"B", 5, 1},  {"N", 17, 1},    {"M", 16, 1},
                              {"<\n,", 54, 1},      {">\n.", 55, 1}, {"?\n/", 56, 1}, {"shift", 229, 2.75},
                              {NULL, 0, 0}};
static const KeyDef row5[] = {{"fn", 0, 1},       {"control", 224, 1}, {"option", 226, 1}, {"⌘", 227, 1.25},
                              {"", 44, 5.5},      {"⌘", 231, 1.25}, {"enter", 88, 1}, {"◀", 80, 1},
                              {"", K_UPDOWN, 1},  {"▶", 79, 1},   {NULL, 0, 0}};
static int is_modifier(unsigned u) {
    return u >= 224 && u <= 231;
}

typedef struct {
    CGRect r;
    const char *label;
    unsigned usage;
    int down, held, used, latched, small;
} Key;

@interface PTDeckView : UIView
@property(nonatomic) const Skin *skin;
@end
@implementation PTDeckView {
    Key _k[96];
    int _n;
    CGRect _keyboard, _pad, _button;
    NSMutableDictionary<NSValue *, NSNumber *> *_touchKey; /* touch -> key index, -1 trackpad, -2 trackpad button */
    UITouch *_padFinger;
    CGPoint _padLast, _padStart;
    NSTimeInterval _padStartTime;
    BOOL _padMoved, _padScroll;
    unsigned _buttons;
    double _fx, _fy, _fw;
}
@synthesize skin = _skin;
- (const Skin *)skin {
    return _skin ? _skin : &skins[0];
}
- (void)setSkin:(const Skin *)skin {
    _skin = skin;
    [self setNeedsLayout];
    [self setNeedsDisplay];
}
- (instancetype)initWithFrame:(CGRect)f {
    if ((self = [super initWithFrame:f])) {
        self.opaque = YES;
        self.multipleTouchEnabled = YES;
        self.contentMode = UIViewContentModeRedraw;
        _touchKey = [NSMutableDictionary new];
    }
    return self;
}
- (void)layoutSubviews {
    [super layoutSubviews];
    CGRect b = body_inner(self.bounds, self.skin, YES);
    CGFloat W = b.size.width, H = b.size.height;
    BOOL ice = self.skin->clamshell;
    CGFloat kw = W * (ice ? 0.89 : 0.92), u = kw / 15;
    CGFloat rows = 0.6 + 5; /* the function row is shorter */
    if (!ice && u * rows > H * 0.6) {
        u = H * 0.6 / rows;
        kw = u * 15;
    }
    CGFloat rowHeight = ice ? fmin(u * 1.20, H * 0.68 / rows) : u;
    CGFloat x0 = b.origin.x + (W - kw) / 2, y0 = b.origin.y + H * (ice ? 0.07 : 0.06) + 4;
    _keyboard = CGRectMake(x0 - u * 0.15, y0 - u * 0.15, kw + u * 0.3, rowHeight * rows + u * 0.3);
    const KeyDef *all[] = {fnrow, row1, row2, row3, row4, row5};
    _n = 0;
    CGFloat y = y0;
    for (int r = 0; r < 6; r++) {
        CGFloat h = r == 0 ? rowHeight * 0.6 : rowHeight, x = x0;
        for (const KeyDef *d = all[r]; d->label; d++) {
            CGRect cell = CGRectMake(x, y, d->w * u, h);
            x += d->w * u;
            if (d->usage == K_UPDOWN) { /* inverted T: up over down in one cell */
                CGRect top, bottom;
                CGRectDivide(cell, &top, &bottom, h / 2, CGRectMinYEdge);
                _k[_n++] = (Key){.r = top, .label = "▲", .usage = 82, .small = 1};
                _k[_n++] = (Key){.r = bottom, .label = "▼", .usage = 81, .small = 1};
                continue;
            }
            _k[_n++] = (Key){.r = cell, .label = d->label, .usage = d->usage, .small = r == 0};
        }
        y += h;
    }
    /* The Ice pad reaches toward the keyboard. Its separate button stays at the front edge. */
    CGFloat top = CGRectGetMaxY(_keyboard) + H * (ice ? 0.035 : 0.05);
    CGFloat room = b.origin.y + H * 0.95 - top;
    CGFloat padRatio = ice ? 0.60 : 0.62, gapRatio = ice ? 0.035 : 0.04;
    CGFloat tw, th, bh, ty;
    if (ice) {
        CGFloat bottom = CGRectGetMaxY(b) - H * 0.008;
        bh = fmin(W * 0.05, H * 0.07); /* keep the button from crowding the pad in landscape */
        tw = fmin(W * 0.32, fmax(0, bottom - top - bh) / (padRatio + gapRatio));
        th = tw * padRatio;
        ty = bottom - (th + tw * gapRatio + bh);
    } else {
        tw = fmin(W * 0.34, room / (padRatio + gapRatio + 0.17));
        th = tw * padRatio;
        bh = tw * 0.17;
        ty = top + (room - (th + tw * gapRatio + bh)) / 2;
    }
    _pad = CGRectMake(floor(b.origin.x + (W - tw) / 2), floor(ty), floor(tw), floor(th));
    _button = CGRectMake(_pad.origin.x, floor(CGRectGetMaxY(_pad) + tw * gapRatio), _pad.size.width, floor(bh));
    if (ice)
        _button = CGRectInset(_button, -tw * 0.05, 0);
    [self setNeedsDisplay];
}
- (void)drawKey:(Key *)k unit:(CGFloat)u {
    CGRect r = CGRectInset(k->r, u * 0.045, u * 0.045);
    UIBezierPath *p = [UIBezierPath bezierPathWithRoundedRect:r cornerRadius:u * (self.skin->clamshell ? 0.045 : 0.08)];
    BOOL lit = k->down || k->latched;
    const Skin *sk = self.skin;
    if (sk->clamshell) {
        UIBezierPath *shadow = [UIBezierPath bezierPathWithRoundedRect:CGRectOffset(r, 0, u * 0.035) cornerRadius:u * 0.045];
        [rgb(0x6D7B78, 0.40) setFill];
        [shadow fill];
    }
    [rgb(lit ? sk->keyLit : sk->key_, sk->keyAlpha) setFill];
    [p fill];
    /* the translucent top: a lighter band along the upper edge */
    CGContextRef g = UIGraphicsGetCurrentContext();
    CGContextSaveGState(g);
    [p addClip];
    CGColorSpaceRef cs = CGColorSpaceCreateDeviceRGB();
    CGFloat c[] = {1, 1, 1, lit ? sk->hiAlpha * 1.5 : sk->hiAlpha, 1, 1, 1, 0};
    CGFloat at[] = {0, 1};
    CGGradientRef gr = CGGradientCreateWithColorComponents(cs, c, at, 2);
    CGContextDrawLinearGradient(g, gr, r.origin, CGPointMake(r.origin.x, CGRectGetMidY(r)), 0);
    CGGradientRelease(gr);
    CGColorSpaceRelease(cs);
    CGContextRestoreGState(g);
    [rgb(sk->keyEdge, sk->edgeAlpha) setStroke];
    p.lineWidth = 0.75;
    [p stroke];
    if (k->latched) { /* a held modifier: a small light, as Caps Lock's */
        CGFloat d = u * 0.09;
        [rgb(0x7CFF8A, 0.9) setFill];
        [[UIBezierPath bezierPathWithOvalInRect:CGRectMake(r.origin.x + d, r.origin.y + d, d, d)] fill];
    }
    NSString *s = [NSString stringWithUTF8String:k->label];
    if (!s.length)
        return;
    BOOL word = s.length > 2 && ![s containsString:@"\n"];
    CGFloat size = k->small || word ? u * 0.2 : [s containsString:@"\n"] ? u * 0.22 : u * 0.32;
    if (sk->clamshell)
        size *= 0.78;
    NSMutableParagraphStyle *ps = [NSMutableParagraphStyle new];
    ps.alignment = word || sk->clamshell ? NSTextAlignmentLeft : NSTextAlignmentCenter;
    ps.lineSpacing = 0;
    UIFont *keyFont = [UIFont systemFontOfSize:size weight:sk->clamshell ? UIFontWeightRegular : UIFontWeightMedium];
    if (sk->clamshell && word) {
        CGFloat width = [s sizeWithAttributes:@{NSFontAttributeName : keyFont}].width;
        CGFloat available = r.size.width - u * 0.24;
        if (width > available && available > 0)
            keyFont = [UIFont systemFontOfSize:size * available / width weight:UIFontWeightRegular];
    }
    NSDictionary *at2 = @{
        NSFontAttributeName : keyFont,
        NSForegroundColorAttributeName : rgb(sk->keyText, 0.92),
        NSParagraphStyleAttributeName : ps
    };
    CGRect tr = CGRectInset(r, u * 0.12, 0);
    CGSize ts = [s boundingRectWithSize:tr.size options:NSStringDrawingUsesLineFragmentOrigin attributes:at2 context:nil].size;
    tr.origin.y = sk->clamshell ? r.origin.y + u * 0.045 : word ? CGRectGetMaxY(r) - ts.height - u * 0.08 : CGRectGetMidY(r) - ts.height / 2;
    tr.size.height = ts.height;
    [s drawInRect:tr withAttributes:at2];
}
- (void)drawRect:(CGRect)dirty {
    (void)dirty;
    CGContextRef g = UIGraphicsGetCurrentContext();
    CGRect b = self.bounds;
    const Skin *sk = self.skin;
    draw_body(g, b, sk, YES);
    /* the hinge: a band along the top edge */
    CGRect in = body_inner(b, sk, YES);
    CGFloat hh = fmax(5, b.size.height * 0.025);
    if (sk->clamshell) {
        [rgb(0x758B89, 0.8) setFill];
        UIRectFill(CGRectMake(in.origin.x + in.size.width * 0.11, 0, in.size.width * 0.78, fmax(1, hh * 0.15)));
        CGRect h = CGRectMake(CGRectGetMidX(in) - in.size.width * 0.31, 0, in.size.width * 0.62, hh * 1.2);
        const unsigned tube[] = {0x195878, 0x79CED9, 0xC0E7E3, 0x258BA9, 0x125C7E};
        const CGFloat stops[] = {0, 0.24, 0.42, 0.75, 1};
        UIBezierPath *p = [UIBezierPath bezierPathWithRoundedRect:h cornerRadius:hh * 0.4];
        paint_gradient(g, p, h.origin, CGPointMake(h.origin.x, CGRectGetMaxY(h)), tube, stops, 5);
        for (int j = 1; j < 5; j++) {
            CGFloat x = h.origin.x + h.size.width * j / 5;
            [rgb(0x17546B, 0.85) setFill];
            UIRectFill(CGRectMake(x, 1, fmax(1, hh * 0.10), h.size.height - 1));
        }
    } else {
        [rgb(sk->hinge, 1) setFill];
        UIRectFill(CGRectMake(in.origin.x, 0, in.size.width, hh));
    }
    [rgb(sk->hingeLine, 1) setFill];
    if (!sk->clamshell)
        UIRectFill(CGRectMake(in.origin.x, hh, in.size.width, 1));
    /* the keyboard well */
    UIBezierPath *well = [UIBezierPath bezierPathWithRoundedRect:_keyboard cornerRadius:4];
    [rgb(sk->well, sk->clamshell ? 0.25 : 0.85) setFill];
    [well fill];
    CGFloat u = _keyboard.size.width / 15.3;
    for (int i = 0; i < _n; i++)
        [self drawKey:&_k[i] unit:u];
    /* The trackpad is inset above its separate button. */
    UIBezierPath *pad = [UIBezierPath bezierPathWithRoundedRect:_pad cornerRadius:sk->clamshell ? _pad.size.width * 0.075 : 3];
    if (sk->clamshell) {
        const unsigned white[] = {0xD2D9D3, sk->pad, 0xE7EBE3};
        const CGFloat stops[] = {0, 0.16, 1};
        paint_gradient(g, pad, _pad.origin, CGPointMake(_pad.origin.x, CGRectGetMaxY(_pad)), white, stops, 3);
    } else {
        [rgb(sk->pad, 1) setFill];
        [pad fill];
    }
    [rgb(sk->padEdge, 1) setStroke];
    pad.lineWidth = 1;
    [pad stroke];
    BOOL pressed = (_buttons & 1) != 0;
    UIBezierPath *btn = [UIBezierPath bezierPathWithRoundedRect:_button cornerRadius:sk->clamshell ? _button.size.height * 0.4 : 3];
    if (sk->clamshell) {
        const unsigned aqua[] = {0x9CEAF0, 0x31C4DC, 0x1099BF};
        const CGFloat stops[] = {0, 0.35, 1};
        paint_gradient(g, btn, _button.origin, CGPointMake(_button.origin.x, CGRectGetMaxY(_button)), aqua, stops, 3);
    } else {
        [rgb(sk->button, 1) setFill];
        [btn fill];
    }
    if (pressed) {
        [rgb(0x000000, 0.15) setFill];
        [btn fill];
    }
    [rgb(sk->clamshell ? 0x338E9D : sk->padEdge, 1) setStroke];
    btn.lineWidth = 1;
    [btn stroke];
    if (sk->clamshell) {
        CGFloat d = fmax(4, in.size.width * 0.014), y = CGRectGetMaxY(in) - d * 1.8;
        draw_screw(g, CGPointMake(in.origin.x + in.size.width * 0.13, y), d);
        draw_screw(g, CGPointMake(CGRectGetMaxX(in) - in.size.width * 0.13, y), d);
    }
}
- (int)keyAt:(CGPoint)p {
    for (int i = 0; i < _n; i++)
        if (CGRectContainsPoint(_k[i].r, p))
            return i;
    return -100;
}
- (void)releaseLatched {
    for (int i = 0; i < _n; i++)
        if (_k[i].latched) {
            _k[i].latched = 0;
            send_key(_k[i].usage, 0);
        }
}
- (void)keyDown:(int)i {
    Key *k = &_k[i];
    if (!k->usage)
        return;
    if (is_modifier(k->usage)) {
        if (k->latched) { /* tapped again: up */
            k->latched = 0;
            send_key(k->usage, 0);
            return;
        }
        k->held = 1;
        k->used = 0;
    } else
        for (int j = 0; j < _n; j++)
            if (_k[j].held)
                _k[j].used = 1;
    k->down = 1;
    send_key(k->usage, 1);
}
- (void)keyUp:(int)i {
    Key *k = &_k[i];
    if (!k->down)
        return;
    k->down = 0;
    if (is_modifier(k->usage)) {
        k->held = 0;
        if (k->used)
            send_key(k->usage, 0);
        else
            k->latched = 1; /* a tap: down until the next key */
        return;
    }
    send_key(k->usage, 0);
    [self releaseLatched];
}
- (void)touchesBegan:(NSSet<UITouch *> *)touches withEvent:(UIEvent *)event {
    (void)event;
    for (UITouch *t in touches) {
        CGPoint p = [t locationInView:self];
        NSValue *key = [NSValue valueWithNonretainedObject:t];
        if (CGRectContainsPoint(CGRectInset(_button, -6, -6), p)) {
            _touchKey[key] = @-2;
            _buttons |= 1;
            send_relative(0, 0, _buttons, 0);
        } else if (CGRectContainsPoint(CGRectInset(_pad, -6, -6), p)) {
            _touchKey[key] = @-1;
            if (!_padFinger) {
                _padFinger = t;
                _padLast = _padStart = p;
                _padStartTime = t.timestamp;
                _padMoved = _padScroll = NO;
            } else
                _padScroll = YES; /* a second finger: scroll */
        } else {
            int i = [self keyAt:p];
            if (i < 0)
                continue;
            _touchKey[key] = @(i);
            [self keyDown:i];
        }
    }
    [self setNeedsDisplay];
}
- (void)touchesMoved:(NSSet<UITouch *> *)touches withEvent:(UIEvent *)event {
    (void)event;
    if (!_padFinger || ![touches containsObject:_padFinger])
        return;
    CGPoint p = [_padFinger locationInView:self];
    double dx = p.x - _padLast.x, dy = p.y - _padLast.y;
    _padLast = p;
    if (hypot(p.x - _padStart.x, p.y - _padStart.y) > 6)
        _padMoved = YES;
    if (_padScroll) {
        _fw += dy / 8;
        int w = (int)_fw;
        _fw -= w;
        if (w)
            send_relative(0, 0, _buttons, w);
        return;
    }
    double gain = 1.6 + 0.08 * fmin(30, hypot(dx, dy)); /* faster swipes go further */
    _fx += dx * gain;
    _fy += dy * gain;
    int ix = (int)_fx, iy = (int)_fy;
    _fx -= ix;
    _fy -= iy;
    if (ix || iy)
        send_relative(ix, iy, _buttons, 0);
}
- (void)touchesEnded:(NSSet<UITouch *> *)touches withEvent:(UIEvent *)event {
    (void)event;
    for (UITouch *t in touches) {
        NSValue *key = [NSValue valueWithNonretainedObject:t];
        NSNumber *n = _touchKey[key];
        if (!n)
            continue;
        [_touchKey removeObjectForKey:key];
        int i = n.intValue;
        if (i == -2) {
            _buttons &= ~1u;
            send_relative(0, 0, _buttons, 0);
            [self releaseLatched];
        } else if (i == -1) {
            if (t == _padFinger) {
                BOOL tap = !_padMoved && !_padScroll && t.timestamp - _padStartTime < 0.25;
                _padFinger = nil;
                if (tap) { /* tap to click */
                    send_relative(0, 0, _buttons | 1, 0);
                    send_relative(0, 0, _buttons, 0);
                    [self releaseLatched];
                }
            }
        } else
            [self keyUp:i];
    }
    [self setNeedsDisplay];
}
- (void)touchesCancelled:(NSSet<UITouch *> *)touches withEvent:(UIEvent *)event {
    [self touchesEnded:touches withEvent:event];
}
@end

// --- the machine's window -------------------------------------------------------------------------------------------
static NSArray<UIMenuElement *> *disc_menu_items(UIViewController *vc); /* the toolbar's Disc menu, made when shown */
static void send_files(UIViewController *vc);
static void export_files(UIViewController *vc);
static void shut_down(UIViewController *vc);
static void install_tools(UIViewController *vc);
static NSArray<UIMenuElement *> *skin_menu_items(void);
static NSArray<UIMenuElement *> *screen_menu_items(UIViewController *vc);
/* The guest's screen, the toolbar (keyboard, PowerBook, menu), and on a big (near-square) screen the PowerBook look:
 * the lid above the fold, the deck below. */
static BOOL big_screen(UIView *v) {
    if (getenv("PT_IOS_BOOK") && atoi(getenv("PT_IOS_BOOK")))
        return YES;
    CGRect s = v.window.windowScene.screen.bounds;
    if (CGRectIsEmpty(s))
        s = UIScreen.mainScreen.bounds;
    return fmin(s.size.width, s.size.height) / fmax(s.size.width, s.size.height) > 0.7;
}
@interface PTViewController : UIViewController
@property(nonatomic, strong) PTMetalView *metalView;
@property(nonatomic, strong) PTPresenter *presenter;
@property(nonatomic, strong) UILabel *status;
@property(nonatomic, strong) PTLidView *lid;
@property(nonatomic, strong) PTDeckView *deck;
@property(nonatomic, strong) UIVisualEffectView *bar;
@property(nonatomic, strong) UIStackView *barStack;
@property(nonatomic, strong) UIButton *keyboardButton, *bookButton, *menuButton, *touchButton;
@property(nonatomic, copy) void (^touchChanged)(int mode); /* the toolbar's touch button: the machine keeps it */
@property(nonatomic) BOOL bookMode;
@property(nonatomic) CGRect customScreen; /* laptop mode: the screen where the user put it, as fractions of the
                                             view; CGRectNull: in the lid's bezel */
@property(nonatomic, copy) void (^screenChanged)(CGRect fractions); /* Done in Adjust Screen (CGRectNull: reset) */
- (void)toast:(NSString *)text seconds:(double)seconds;
- (void)updateTouchButton;
- (void)beginScreenEdit;
- (void)resetScreen;
@end
@implementation PTViewController {
    UIView *_editOverlay;
    CAShapeLayer *_editFrame, *_editHandles;
    UIStackView *_editBar;
    CGRect _editStart;
    int _editCorner;
}
- (UIButton *)barButton:(NSString *)symbol action:(SEL)action {
    UIButton *b = [UIButton buttonWithType:UIButtonTypeSystem];
    UIImageSymbolConfiguration *c = [UIImageSymbolConfiguration configurationWithPointSize:17 weight:UIImageSymbolWeightMedium];
    [b setImage:[UIImage systemImageNamed:symbol withConfiguration:c] forState:UIControlStateNormal];
    b.tintColor = UIColor.whiteColor;
    [b.widthAnchor constraintEqualToConstant:40].active = YES;
    [b.heightAnchor constraintEqualToConstant:40].active = YES;
    if (action)
        [b addTarget:self action:action forControlEvents:UIControlEventTouchUpInside];
    return b;
}
- (void)loadView {
    UIView *root = [[UIView alloc] initWithFrame:CGRectZero];
    root.backgroundColor = UIColor.blackColor;
    self.view = root;
    self.lid = [[PTLidView alloc] initWithFrame:CGRectZero];
    self.deck = [[PTDeckView alloc] initWithFrame:CGRectZero];
    self.metalView = [[PTMetalView alloc] initWithFrame:CGRectZero];
    [root addSubview:self.lid];
    [root addSubview:self.deck];
    [root addSubview:self.metalView];
    self.status = [UILabel new];
    self.status.textColor = UIColor.lightGrayColor;
    self.status.font = [UIFont monospacedSystemFontOfSize:13 weight:UIFontWeightRegular];
    self.status.numberOfLines = 0;
    self.status.textAlignment = NSTextAlignmentCenter;
    self.status.text = @"Ptolemy is starting...";
    self.status.translatesAutoresizingMaskIntoConstraints = NO;
    [self.metalView addSubview:self.status];
    [NSLayoutConstraint activateConstraints:@[
        [self.status.centerXAnchor constraintEqualToAnchor:self.metalView.centerXAnchor],
        [self.status.centerYAnchor constraintEqualToAnchor:self.metalView.centerYAnchor],
        [self.status.widthAnchor constraintLessThanOrEqualToAnchor:self.metalView.widthAnchor multiplier:0.9],
    ]];
    /* The toolbar */
    self.keyboardButton = [self barButton:@"keyboard" action:@selector(toggleKeyboard)];
    self.touchButton = [self barButton:@"hand.point.up.left" action:@selector(toggleTouch)];
    self.touchButton.accessibilityLabel = @"Touchscreen or Trackpad";
    self.bookButton = [self barButton:@"laptopcomputer" action:@selector(toggleBook)];
    self.menuButton = [self barButton:@"ellipsis.circle" action:nil];
    self.menuButton.showsMenuAsPrimaryAction = YES;
    __weak PTViewController *weak = self;
    UIDeferredMenuElement *discItems = [UIDeferredMenuElement elementWithUncachedProvider:^(void (^done)(NSArray<UIMenuElement *> *)) {
        done(weak ? disc_menu_items(weak) : @[]);
    }];
    UIDeferredMenuElement *skinItems = [UIDeferredMenuElement elementWithUncachedProvider:^(void (^done)(NSArray<UIMenuElement *> *)) {
        done(skin_menu_items());
    }];
    UIDeferredMenuElement *screenItems = [UIDeferredMenuElement elementWithUncachedProvider:^(void (^done)(NSArray<UIMenuElement *> *)) {
        done(weak ? screen_menu_items(weak) : @[]);
    }];
    self.menuButton.menu = [UIMenu menuWithChildren:@[
        [UIMenu menuWithTitle:@"Screen" image:[UIImage systemImageNamed:@"display"] identifier:nil options:0 children:@[ screenItems ]],
        [UIMenu menuWithTitle:@"Laptop Skin" image:[UIImage systemImageNamed:@"paintpalette"] identifier:nil options:0 children:@[ skinItems ]],
        [UIMenu menuWithTitle:@"Disc" image:[UIImage systemImageNamed:@"opticaldisc"] identifier:nil options:0 children:@[ discItems ]],
        [UIAction actionWithTitle:@"Send Files to the Machine\u2026"
                            image:[UIImage systemImageNamed:@"square.and.arrow.down.on.square"]
                       identifier:nil
                          handler:^(UIAction *a) {
                              (void)a;
                              if (weak)
                                  send_files(weak);
                          }],
        [UIAction actionWithTitle:@"Get Files from the Machine\u2026"
                            image:[UIImage systemImageNamed:@"square.and.arrow.up.on.square"]
                       identifier:nil
                          handler:^(UIAction *a) {
                              (void)a;
                              if (weak)
                                  export_files(weak);
                          }],
        [UIAction actionWithTitle:@"Install Ptolemy Tools\u2026"
                            image:[UIImage systemImageNamed:@"wrench.and.screwdriver"]
                       identifier:nil
                          handler:^(UIAction *a) {
                              (void)a;
                              if (weak)
                                  install_tools(weak);
                          }],
        [UIAction actionWithTitle:@"Hide Toolbar"
                            image:[UIImage systemImageNamed:@"eye.slash"]
                       identifier:nil
                          handler:^(UIAction *a) {
                              (void)a;
                              [weak hideBar];
                          }],
        [UIAction actionWithTitle:@"Shut Down\u2026"
                            image:[UIImage systemImageNamed:@"power"]
                       identifier:nil
                          handler:^(UIAction *a) {
                              (void)a;
                              if (weak)
                                  shut_down(weak);
                          }],
        [UIAction actionWithTitle:@"Quit Ptolemy"
                            image:[UIImage systemImageNamed:@"xmark.circle"]
                       identifier:nil
                          handler:^(UIAction *a) {
                              (void)a;
                              [weak confirmQuit];
                          }],
    ]];
    self.bar = [[UIVisualEffectView alloc] initWithEffect:[UIBlurEffect effectWithStyle:UIBlurEffectStyleSystemUltraThinMaterialDark]];
    self.bar.layer.cornerRadius = 12;
    self.bar.clipsToBounds = YES;
    self.barStack = [[UIStackView alloc] initWithArrangedSubviews:@[ self.keyboardButton, self.touchButton, self.bookButton, self.menuButton ]];
    self.barStack.spacing = 2;
    self.barStack.translatesAutoresizingMaskIntoConstraints = NO;
    [self.bar.contentView addSubview:self.barStack];
    [NSLayoutConstraint activateConstraints:@[
        [self.barStack.leadingAnchor constraintEqualToAnchor:self.bar.contentView.leadingAnchor constant:4],
        [self.barStack.trailingAnchor constraintEqualToAnchor:self.bar.contentView.trailingAnchor constant:-4],
        [self.barStack.topAnchor constraintEqualToAnchor:self.bar.contentView.topAnchor constant:4],
        [self.barStack.bottomAnchor constraintEqualToAnchor:self.bar.contentView.bottomAnchor constant:-4],
    ]];
    [root addSubview:self.bar];
    /* Four fingers tap: the toolbar back */
    UITapGestureRecognizer *four = [[UITapGestureRecognizer alloc] initWithTarget:self action:@selector(showBar)];
    four.numberOfTouchesRequired = 4;
    [root addGestureRecognizer:four];
    self.bookMode = [NSUserDefaults.standardUserDefaults boolForKey:@"PTBookMode"];
    self.customScreen = CGRectNull;
}
- (CGRect)fromFractions:(CGRect)f {
    CGRect b = self.view.bounds;
    return CGRectMake(round(b.origin.x + f.origin.x * b.size.width), round(b.origin.y + f.origin.y * b.size.height),
                      round(f.size.width * b.size.width), round(f.size.height * b.size.height));
}
- (CGRect)toFractions:(CGRect)r {
    CGRect b = self.view.bounds;
    if (b.size.width <= 0 || b.size.height <= 0)
        return CGRectNull;
    return CGRectMake(r.origin.x / b.size.width, r.origin.y / b.size.height, r.size.width / b.size.width,
                      r.size.height / b.size.height);
}
- (void)viewDidLayoutSubviews {
    [super viewDidLayoutSubviews];
    CGRect b = self.view.bounds;
    /* the laptop look only held upright, the fold across the screen (portrait); turned to landscape, the plain
     * screen, and the laptop again when turned back */
    BOOL big = big_screen(self.view), book = self.bookMode && big && b.size.height > b.size.width;
    self.bookButton.hidden = !big;
    self.keyboardButton.hidden = book; /* the deck has its keyboard */
    [self updateTouchButton];
    self.lid.hidden = self.deck.hidden = !book;
    UIEdgeInsets safe = self.view.safeAreaInsets;
    if (book) {
        CGFloat half = floor(b.size.height / 2); /* the fold */
        self.lid.frame = CGRectMake(0, 0, b.size.width, half);
        self.deck.frame = CGRectMake(0, half, b.size.width, b.size.height - half);
        self.metalView.frame = CGRectIsNull(self.customScreen) ? self.lid.screenRect : [self fromFractions:self.customScreen];
        [self.lid setNeedsDisplay];
        self.barStack.axis = UILayoutConstraintAxisHorizontal;
    } else {
        self.metalView.frame = b;
        self.barStack.axis = b.size.width > b.size.height ? UILayoutConstraintAxisVertical : UILayoutConstraintAxisHorizontal;
    }
    CGSize s = [self.bar systemLayoutSizeFittingSize:UILayoutFittingCompressedSize];
    CGRect f;
    if (book) /* bottom right of the deck, beside the trackpad */
        f = CGRectMake(b.size.width - s.width - 12 - safe.right, b.size.height - s.height - 12 - safe.bottom, s.width, s.height);
    else if (self.barStack.axis == UILayoutConstraintAxisVertical) /* the right edge, where the image leaves room */
        f = CGRectMake(b.size.width - s.width - 6 - safe.right, (b.size.height - s.height) / 2, s.width, s.height);
    else
        f = CGRectMake(b.size.width - s.width - 12 - safe.right, b.size.height - s.height - 12 - safe.bottom, s.width, s.height);
    self.bar.frame = f;
    [self.view bringSubviewToFront:self.bar];
    if (_editOverlay) {
        _editOverlay.frame = b;
        [self.view bringSubviewToFront:_editOverlay];
        [self layoutEditOverlay];
    }
}

/* Adjust Screen (laptop mode): the screen can go anywhere over the skin. One finger moves it, or from a corner resizes
 * it; a pinch scales it. Its shape stays the guest image's, so nothing is letterboxed. The guest gets no input
 * meanwhile. */
- (void)beginScreenEdit {
    if (_editOverlay)
        return;
    if (!(self.bookMode && big_screen(self.view))) {
        [self toast:@"Adjust Screen is for the laptop look: tap the laptop button first" seconds:3];
        return;
    }
    if (CGRectIsNull(self.customScreen))
        self.customScreen = [self toFractions:self.metalView.frame];
    UIView *o = [[UIView alloc] initWithFrame:self.view.bounds];
    o.backgroundColor = [UIColor colorWithWhite:0 alpha:0.15];
    _editFrame = [CAShapeLayer layer];
    _editFrame.strokeColor = UIColor.systemYellowColor.CGColor;
    _editFrame.fillColor = UIColor.clearColor.CGColor;
    _editFrame.lineWidth = 2;
    _editFrame.lineDashPattern = @[ @8, @5 ];
    [o.layer addSublayer:_editFrame];
    _editHandles = [CAShapeLayer layer];
    _editHandles.fillColor = UIColor.systemYellowColor.CGColor;
    [o.layer addSublayer:_editHandles];
    UIButton *reset = [UIButton buttonWithType:UIButtonTypeSystem], *done = [UIButton buttonWithType:UIButtonTypeSystem];
    UIButtonConfiguration *c1 = [UIButtonConfiguration grayButtonConfiguration], *c2 = [UIButtonConfiguration filledButtonConfiguration];
    c1.title = @"Reset";
    c2.title = @"Done";
    reset.configuration = c1;
    done.configuration = c2;
    [reset addTarget:self action:@selector(resetScreen) forControlEvents:UIControlEventTouchUpInside];
    [done addTarget:self action:@selector(endScreenEdit) forControlEvents:UIControlEventTouchUpInside];
    UILabel *hint = [UILabel new];
    hint.text = @"Drag to move \u00B7 drag a corner or pinch to resize";
    hint.textColor = UIColor.whiteColor;
    hint.font = [UIFont systemFontOfSize:13 weight:UIFontWeightMedium];
    _editBar = [[UIStackView alloc] initWithArrangedSubviews:@[ hint, reset, done ]];
    _editBar.spacing = 12;
    _editBar.alignment = UIStackViewAlignmentCenter;
    _editBar.layoutMargins = UIEdgeInsetsMake(8, 14, 8, 8);
    _editBar.layoutMarginsRelativeArrangement = YES;
    _editBar.backgroundColor = [UIColor colorWithWhite:0 alpha:0.75];
    _editBar.layer.cornerRadius = 12;
    [o addSubview:_editBar];
    UIPanGestureRecognizer *pan = [[UIPanGestureRecognizer alloc] initWithTarget:self action:@selector(editPan:)];
    pan.maximumNumberOfTouches = 1;
    UIPinchGestureRecognizer *pinch = [[UIPinchGestureRecognizer alloc] initWithTarget:self action:@selector(editPinch:)];
    [o addGestureRecognizer:pan];
    [o addGestureRecognizer:pinch];
    _editOverlay = o;
    [self.view addSubview:o];
    self.bar.hidden = YES;
    [self.view setNeedsLayout];
}
- (void)layoutEditOverlay {
    CGRect r = self.metalView.frame;
    _editFrame.path = [UIBezierPath bezierPathWithRect:CGRectInset(r, -1, -1)].CGPath;
    UIBezierPath *h = [UIBezierPath bezierPath];
    for (int i = 0; i < 4; i++) {
        CGPoint c = CGPointMake(i & 1 ? CGRectGetMaxX(r) : CGRectGetMinX(r), i & 2 ? CGRectGetMaxY(r) : CGRectGetMinY(r));
        [h appendPath:[UIBezierPath bezierPathWithOvalInRect:CGRectMake(c.x - 7, c.y - 7, 14, 14)]];
    }
    _editHandles.path = h.CGPath;
    CGSize s = [_editBar systemLayoutSizeFittingSize:UILayoutFittingCompressedSize];
    CGRect b = self.view.bounds;
    UIEdgeInsets safe = self.view.safeAreaInsets;
    _editBar.frame = CGRectMake(floor((b.size.width - s.width) / 2), b.size.height - s.height - 16 - safe.bottom, s.width, s.height);
}
/* The guest image's shape: its width over its height. */
- (CGFloat)screenAspect {
    CGRect g = self.metalView.guestRect;
    if (g.size.width > 0 && g.size.height > 0)
        return g.size.width / g.size.height;
    return self.lid.skin->aspect;
}
- (void)setScreenRect:(CGRect)r {
    CGRect b = self.view.bounds;
    CGFloat aspect = self.screenAspect;
    r.size.width = fmin(fmax(r.size.width, 120), b.size.width);
    r.size.height = r.size.width / aspect;
    if (r.size.height > b.size.height) {
        r.size.height = b.size.height;
        r.size.width = r.size.height * aspect;
    }
    r.origin.x = fmin(fmax(r.origin.x, 0), b.size.width - r.size.width);
    r.origin.y = fmin(fmax(r.origin.y, 0), b.size.height - r.size.height);
    self.customScreen = [self toFractions:r];
    [self.view setNeedsLayout];
    [self.view layoutIfNeeded];
}
- (void)editPan:(UIPanGestureRecognizer *)g {
    CGPoint p = [g locationInView:self.view], t = [g translationInView:self.view];
    if (g.state == UIGestureRecognizerStateBegan) {
        _editStart = self.metalView.frame;
        _editCorner = -1;
        for (int i = 0; i < 4; i++) {
            CGPoint c = CGPointMake(i & 1 ? CGRectGetMaxX(_editStart) : CGRectGetMinX(_editStart),
                                    i & 2 ? CGRectGetMaxY(_editStart) : CGRectGetMinY(_editStart));
            CGPoint start = CGPointMake(p.x - t.x, p.y - t.y);
            if (hypot(start.x - c.x, start.y - c.y) < 36)
                _editCorner = i;
        }
        return;
    }
    if (g.state != UIGestureRecognizerStateChanged)
        return;
    CGRect r = _editStart;
    if (_editCorner < 0) {
        r.origin.x += t.x;
        r.origin.y += t.y;
    } else { /* the opposite corner stays */
        int i = _editCorner;
        CGPoint anchor = CGPointMake(i & 1 ? CGRectGetMinX(r) : CGRectGetMaxX(r), i & 2 ? CGRectGetMinY(r) : CGRectGetMaxY(r));
        CGFloat w = fmax(120, fabs(p.x - anchor.x)), h = w / self.screenAspect;
        r = CGRectMake(i & 1 ? anchor.x : anchor.x - w, i & 2 ? anchor.y : anchor.y - h, w, h);
    }
    [self setScreenRect:r];
}
- (void)editPinch:(UIPinchGestureRecognizer *)g {
    if (g.state == UIGestureRecognizerStateBegan)
        _editStart = self.metalView.frame;
    if (g.state != UIGestureRecognizerStateChanged)
        return;
    CGFloat w = _editStart.size.width * g.scale, h = w / self.screenAspect;
    [self setScreenRect:CGRectMake(CGRectGetMidX(_editStart) - w / 2, CGRectGetMidY(_editStart) - h / 2, w, h)];
}
- (void)resetScreen {
    self.customScreen = CGRectNull;
    [self.view setNeedsLayout];
    [self.view layoutIfNeeded];
    if (!_editOverlay && self.screenChanged)
        self.screenChanged(CGRectNull);
}
- (void)endScreenEdit {
    [_editOverlay removeFromSuperview];
    _editOverlay = nil;
    self.bar.hidden = NO;
    self.bar.alpha = 1;
    if (self.screenChanged)
        self.screenChanged(self.customScreen);
    [self.view setNeedsLayout];
    [self.metalView becomeFirstResponder];
}
/* Touchscreen <-> trackpad; the icon shows which: a hand (touchscreen), a trackpad with a hand (trackpad). */
- (void)updateTouchButton {
    BOOL pad = atomic_load(&pointer_mode) == 1;
    UIImageSymbolConfiguration *c = [UIImageSymbolConfiguration configurationWithPointSize:17 weight:UIImageSymbolWeightMedium];
    [self.touchButton setImage:[UIImage systemImageNamed:pad ? @"rectangle.and.hand.point.up.left" : @"hand.point.up.left"
                                       withConfiguration:c]
                      forState:UIControlStateNormal];
}
- (void)toggleTouch {
    int mode = atomic_load(&pointer_mode) == 1 ? 0 : 1;
    atomic_store(&pointer_mode, mode);
    [self updateTouchButton];
    [self toast:mode ? @"Trackpad: drag to move the pointer, tap to click, tap and drag to drag"
                     : @"Touchscreen: the pointer goes where you touch"
        seconds:2.5];
    if (self.touchChanged)
        self.touchChanged(mode);
}
- (void)toggleKeyboard {
    [self.metalView keyboard:nil];
}
- (void)toggleBook {
    self.bookMode = !self.bookMode;
    [NSUserDefaults.standardUserDefaults setBool:self.bookMode forKey:@"PTBookMode"];
    if (self.metalView.wantsKeyboard)
        [self.metalView keyboard:nil]; /* the deck takes over from the on-screen keyboard */
    [self setNeedsUpdateOfSupportedInterfaceOrientations];
    if (self.bookMode) { /* held open like a laptop: the fold across the screen */
        UIWindowSceneGeometryPreferencesIOS *p =
            [[UIWindowSceneGeometryPreferencesIOS alloc] initWithInterfaceOrientations:UIInterfaceOrientationMaskPortrait];
        [self.view.window.windowScene requestGeometryUpdateWithPreferences:p
                                                              errorHandler:^(NSError *e) {
                                                                  (void)e;
                                                              }];
    }
    [UIView animateWithDuration:0.25
                     animations:^{
                         [self.view setNeedsLayout];
                         [self.view layoutIfNeeded];
                     }];
}
- (void)hideBar {
    [UIView animateWithDuration:0.2
        animations:^{
            self.bar.alpha = 0;
        }
        completion:^(BOOL f) {
            (void)f;
            self.bar.hidden = YES;
        }];
    UILabel *hint = [UILabel new];
    hint.text = @"Tap with four fingers to show the toolbar";
    hint.textColor = UIColor.whiteColor;
    hint.backgroundColor = [UIColor colorWithWhite:0 alpha:0.6];
    hint.textAlignment = NSTextAlignmentCenter;
    hint.font = [UIFont systemFontOfSize:13 weight:UIFontWeightMedium];
    hint.layer.cornerRadius = 8;
    hint.clipsToBounds = YES;
    [hint sizeToFit];
    hint.frame = CGRectInset(hint.frame, -12, -8);
    hint.center = CGPointMake(CGRectGetMidX(self.view.bounds), CGRectGetMaxY(self.view.bounds) - 60);
    [self.view addSubview:hint];
    [UIView animateWithDuration:0.4
        delay:2.5
        options:0
        animations:^{
            hint.alpha = 0;
        }
        completion:^(BOOL f) {
            (void)f;
            [hint removeFromSuperview];
        }];
}
- (void)toast:(NSString *)text seconds:(double)seconds {
    UILabel *hint = [UILabel new];
    hint.text = text;
    hint.numberOfLines = 0;
    hint.textColor = UIColor.whiteColor;
    hint.backgroundColor = [UIColor colorWithWhite:0 alpha:0.7];
    hint.textAlignment = NSTextAlignmentCenter;
    hint.font = [UIFont systemFontOfSize:13 weight:UIFontWeightMedium];
    hint.layer.cornerRadius = 8;
    hint.clipsToBounds = YES;
    CGSize fit = [hint sizeThatFits:CGSizeMake(fmin(420, self.view.bounds.size.width - 40), CGFLOAT_MAX)];
    hint.frame = CGRectMake(0, 0, fit.width + 24, fit.height + 16);
    hint.center = CGPointMake(CGRectGetMidX(self.metalView.frame), CGRectGetMinY(self.metalView.frame) + 40 + fit.height / 2);
    [self.view addSubview:hint];
    [UIView animateWithDuration:0.4
        delay:seconds
        options:0
        animations:^{
            hint.alpha = 0;
        }
        completion:^(BOOL f) {
            (void)f;
            [hint removeFromSuperview];
        }];
}
- (void)showBar {
    self.bar.hidden = NO;
    [UIView animateWithDuration:0.2
                     animations:^{
                         self.bar.alpha = 1;
                     }];
}
- (void)confirmQuit {
    UIAlertController *a = [UIAlertController
        alertControllerWithTitle:@"Quit Ptolemy?"
                         message:@"The machine stops at once, as if its power were cut. Shut down Mac OS X first "
                                 @"(Apple menu > Shut Down) so that nothing on its disk is lost."
                  preferredStyle:UIAlertControllerStyleAlert];
    [a addAction:[UIAlertAction actionWithTitle:@"Cancel" style:UIAlertActionStyleCancel handler:nil]];
    [a addAction:[UIAlertAction actionWithTitle:@"Quit"
                                          style:UIAlertActionStyleDestructive
                                        handler:^(UIAlertAction *x) {
                                            (void)x;
                                            exit(0);
                                        }]];
    [self presentViewController:a animated:YES completion:nil];
}
- (void)viewDidAppear:(BOOL)animated {
    [super viewDidAppear:animated];
    [self.metalView becomeFirstResponder];
}
- (BOOL)prefersStatusBarHidden {
    return YES;
}
- (BOOL)prefersHomeIndicatorAutoHidden {
    return YES;
}
- (UIRectEdge)preferredScreenEdgesDeferringSystemGestures {
    return UIRectEdgeAll; /* edge swipes go to the guest first */
}
- (UIInterfaceOrientationMask)supportedInterfaceOrientations {
    if (!self.isViewLoaded || !self.view.window)
        return UIInterfaceOrientationMaskAllButUpsideDown;
    if (!big_screen(self.view))
        return UIInterfaceOrientationMaskLandscape;
    return UIInterfaceOrientationMaskAllButUpsideDown; /* laptop mode too: landscape shows the plain screen */
}
- (void)say:(NSString *)text {
    self.status.hidden = text == nil;
    self.status.text = text;
}
@end

static PTViewController *controller;
static UIWindow *main_window;
static BOOL run_without_jit; /* this run: the interpreter (--interpreter), no JIT */

// --- stand_window.h, for firmware.c ---------------------------------------------------------------------------------
void pt_stand_window_ready(void) { /* devices and the input queue exist: show the machine */
    dispatch_async(dispatch_get_main_queue(), ^{
        [controller say:nil];
        controller.presenter = [[PTPresenter alloc] initWithView:controller.metalView];
        if (!controller.presenter)
            [controller say:@"Metal is not available"];
        else if (run_without_jit)
            [controller toast:@"JIT isn't enabled: the machine runs in the interpreter, much slower" seconds:6];
    });
}
void pt_stand_window_detach(void) { /* the CPU has stopped: the last frame drawn before devices go */
    dispatch_sync(dispatch_get_main_queue(), ^{
        [controller.presenter stop];
        controller.presenter = nil;
    });
}
/* On the engine's thread (firmware.c's main): the machine runs here, the window is the app's. */
int pt_stand_window_main(PtStandWindow *w) {
    config = w;
    sink = (PtInputSink){w->input, pt_input_send};
    int rc = w->machine();
    sink = (PtInputSink){0};
    config = NULL;
    return rc;
}

// --- machines -------------------------------------------------------------------------------------------------------
/* Documents (the Files app: On My iPhone > Ptolemy):
 *   Machines/<name>/       one machine: its disk (*.sparsebundle), nvram.bin, machine.plist (cd: a disc's file name
 *                          in Documents, boot-cd, ram-mb), and optional ptolemy-env.txt / ptolemy-args.txt
 *   *.iso, *.cdr, *.toast  discs, shared by every machine
 *   ptolemy-env.txt        optional, for every machine
 *   session.log            the engine's output of the last run */
static NSString *documents(void) {
    return NSSearchPathForDirectoriesInDomains(NSDocumentDirectory, NSUserDomainMask, YES).firstObject;
}
static NSString *badges_dir(void) {
    return [documents() stringByAppendingPathComponent:@"Badges"];
}
static NSArray<NSString *> *badge_names(void) {
    NSMutableArray *r = [NSMutableArray new];
    for (NSString *name in [[NSFileManager.defaultManager contentsOfDirectoryAtPath:badges_dir() error:nil]
                 sortedArrayUsingSelector:@selector(localizedStandardCompare:)])
        if ([@[ @"png", @"jpg", @"jpeg", @"heic", @"gif", @"tif", @"tiff" ] containsObject:name.pathExtension.lowercaseString])
            [r addObject:name];
    return r;
}
static NSString *machines_dir(void) {
    return [documents() stringByAppendingPathComponent:@"Machines"];
}
static NSArray<NSString *> *disc_extensions(void) {
    return @[ @"iso", @"cdr", @"toast" ];
}
static NSArray<NSString *> *discs(void) {
    NSMutableArray *r = [NSMutableArray new];
    for (NSString *name in [[NSFileManager.defaultManager contentsOfDirectoryAtPath:documents() error:nil]
                 sortedArrayUsingSelector:@selector(localizedStandardCompare:)])
        if ([disc_extensions() containsObject:name.pathExtension.lowercaseString])
            [r addObject:name];
    return r;
}
static NSString *first_with(NSString *dir, NSString *ext) {
    for (NSString *name in [[NSFileManager.defaultManager contentsOfDirectoryAtPath:dir error:nil]
                 sortedArrayUsingSelector:@selector(compare:)])
        if ([name.pathExtension.lowercaseString isEqualToString:ext])
            return [dir stringByAppendingPathComponent:name];
    return nil;
}
/* A blank sparse bundle, as `hdiutil create -type SPARSEBUNDLE -layout NONE` makes it: 8 MiB bands, made as written. */
static BOOL make_sparsebundle(NSString *path, uint64_t bytes, NSError **err) {
    NSFileManager *fm = NSFileManager.defaultManager;
    if (![fm createDirectoryAtPath:[path stringByAppendingPathComponent:@"bands"]
            withIntermediateDirectories:YES
                             attributes:nil
                                  error:err])
        return NO;
    NSString *plist = [NSString
        stringWithFormat:@"<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n"
                         @"<!DOCTYPE plist PUBLIC \"-//Apple//DTD PLIST 1.0//EN\" "
                         @"\"http://www.apple.com/DTDs/PropertyList-1.0.dtd\">\n"
                         @"<plist version=\"1.0\">\n<dict>\n"
                         @"\t<key>CFBundleInfoDictionaryVersion</key>\n\t<string>6.0</string>\n"
                         @"\t<key>band-size</key>\n\t<integer>8388608</integer>\n"
                         @"\t<key>bundle-backingstore-version</key>\n\t<integer>1</integer>\n"
                         @"\t<key>diskimage-bundle-type</key>\n\t<string>com.apple.diskimage.sparsebundle</string>\n"
                         @"\t<key>size</key>\n\t<integer>%llu</integer>\n"
                         @"</dict>\n</plist>\n",
                         (unsigned long long)bytes];
    return [plist writeToFile:[path stringByAppendingPathComponent:@"Info.plist"] atomically:YES encoding:NSUTF8StringEncoding error:err] &&
           [plist writeToFile:[path stringByAppendingPathComponent:@"Info.bckup"] atomically:YES encoding:NSUTF8StringEncoding error:err] &&
           [fm createFileAtPath:[path stringByAppendingPathComponent:@"token"] contents:[NSData data] attributes:nil];
}
static uint64_t sparsebundle_size(NSString *path) {
    NSString *t = [NSString stringWithContentsOfFile:[path stringByAppendingPathComponent:@"Info.plist"] encoding:NSUTF8StringEncoding error:nil];
    NSRange k = [t rangeOfString:@"<key>size</key>"];
    if (!t || k.location == NSNotFound)
        return 0;
    NSScanner *s = [NSScanner scannerWithString:[t substringFromIndex:NSMaxRange(k)]];
    [s scanUpToString:@"<integer>" intoString:nil];
    [s scanString:@"<integer>" intoString:nil];
    unsigned long long v = 0;
    [s scanUnsignedLongLong:&v];
    return v;
}

/* The desktop's choices (product/InstallCore.swift cpus, gpus), less the Dual G4: without the hypervisor the engine runs
 * one processor. */
static NSArray<NSArray<NSString *> *> *cpu_choices(void) {
    return @[ @[ @"750", @"PowerPC G3 750" ], @[ @"7400", @"PowerPC G4 7400" ], @[ @"7447a", @"PowerPC G4 7447A" ],
              @[ @"7455", @"PowerPC G4 7455" ] ];
}
static NSArray<NSArray<NSString *> *> *gpu_choices(void) {
    return @[ @[ @"9700", @"ATI Radeon 9700" ], @[ @"9000", @"ATI Radeon 9000" ], @[ @"7500", @"ATI Radeon 7500" ] ];
}
static NSArray<NSArray<NSString *> *> *scaling_choices(void) {
    return @[ @[ @"fit", @"Fit" ], @[ @"integer", @"Whole Multiples" ], @[ @"stretch", @"Stretch to Fill" ],
              @[ @"actual", @"Actual Pixels" ] ];
}
static int scaling_index(NSString *key) {
    NSUInteger i = [@[ @"fit", @"integer", @"stretch", @"actual" ] indexOfObject:key ?: @"fit"];
    return i == NSNotFound ? 0 : (int)i;
}
/* The guest's screen sizes (any WxH, width a multiple of 8, 640x480 up, works: pt_boot_mode.h); auto: by the screen. */
static NSArray<NSArray<NSString *> *> *size_choices(void) {
    NSMutableArray *r = [NSMutableArray arrayWithObject:@[ @"auto", @"Automatic" ]];
    for (NSString *m in @[ @"800x600", @"1024x768", @"1152x768", @"1280x800", @"1280x960", @"1280x1024", @"1440x900",
                           @"1600x1200", @"1680x1050", @"1920x1080", @"1920x1200" ])
        [r addObject:@[ m, [m stringByReplacingOccurrencesOfString:@"x" withString:@" \u00D7 "] ]];
    return r;
}
static NSArray<NSArray<NSString *> *> *touch_choices(void) {
    return @[ @[ @"touchscreen", @"Touchscreen" ], @[ @"trackpad", @"Trackpad" ] ];
}
static NSArray<NSArray<NSString *> *> *nic_choices(void) {
    return @[ @[ @"rtl", @"Realtek RTL8139" ], @[ @"gmac", @"Apple GMAC" ] ];
}
static NSString *choice_name(NSArray<NSArray<NSString *> *> *list, NSString *key) {
    for (NSArray<NSString *> *c in list)
        if ([c[0] isEqualToString:key])
            return c[1];
    return key;
}

@interface PTMachine : NSObject
@property(nonatomic) BOOL runWithoutJIT; /* this run only: the interpreter */
@property(nonatomic, copy) NSString *dir;
@property(nonatomic, strong) NSMutableDictionary *settings;
@end
@implementation PTMachine
+ (NSArray<PTMachine *> *)all {
    NSMutableArray *r = [NSMutableArray new];
    for (NSString *name in [[NSFileManager.defaultManager contentsOfDirectoryAtPath:machines_dir() error:nil]
                 sortedArrayUsingSelector:@selector(localizedStandardCompare:)]) {
        BOOL dir = NO;
        NSString *p = [machines_dir() stringByAppendingPathComponent:name];
        if (![name hasPrefix:@"."] && [NSFileManager.defaultManager fileExistsAtPath:p isDirectory:&dir] && dir)
            [r addObject:[[PTMachine alloc] initWithDir:p]];
    }
    return r;
}
- (instancetype)initWithDir:(NSString *)dir {
    if ((self = [super init])) {
        _dir = dir;
        _settings = [NSMutableDictionary dictionaryWithContentsOfFile:[dir stringByAppendingPathComponent:@"machine.plist"]]
                        ?: [NSMutableDictionary new];
    }
    return self;
}
- (NSString *)name {
    return self.dir.lastPathComponent;
}
- (NSString *)disk {
    return first_with(self.dir, @"sparsebundle");
}
- (NSString *)cd { /* the inserted disc's path, if it is still in Documents */
    NSString *n = self.settings[@"cd"];
    NSString *p = n.length ? [documents() stringByAppendingPathComponent:n] : nil;
    return p && [NSFileManager.defaultManager fileExistsAtPath:p] ? p : nil;
}
- (BOOL)bootCD {
    return [self.settings[@"boot-cd"] boolValue];
}
- (int)ramMB {
    int v = [self.settings[@"ram-mb"] intValue];
    return v ? v : 1024;
}
- (NSString *)cpu {
    return self.settings[@"cpu"] ?: @"7447a";
}
- (NSString *)gpu {
    return self.settings[@"gpu"] ?: @"9700";
}
- (int)vramMB { /* the Radeon 7500 had 64 MB at most */
    int v = [self.settings[@"vram-mb"] intValue];
    return [self.gpu isEqualToString:@"7500"] ? 64 : v ? v : 128;
}
- (BOOL)network {
    id v = self.settings[@"network"];
    return v ? [v boolValue] : YES;
}
- (NSString *)nic {
    return self.settings[@"nic"] ?: @"rtl";
}
- (NSString *)screenSize {
    return self.settings[@"screen-size"] ?: @"auto";
}
- (NSString *)scaling {
    return self.settings[@"scaling"] ?: @"fit";
}
- (NSString *)touch {
    return self.settings[@"touch"] ?: @"touchscreen";
}
- (BOOL)useJIT { /* off: always the interpreter */
    id v = self.settings[@"jit"];
    return v ? [v boolValue] : YES;
}
/* The lid's badge: a picture of Badges/ (Documents) by its file name, chosen per machine. */
- (NSString *)badgePath {
    NSString *n = self.settings[@"badge"];
    NSString *p = n.length ? [badges_dir() stringByAppendingPathComponent:n] : nil;
    return p && [NSFileManager.defaultManager fileExistsAtPath:p] ? p : nil;
}
- (const Skin *)skin {
    return skin_named(self.settings[@"skin"]);
}
/* The lid's label when there is no badge: the machine's name unless set ("" for none). */
- (NSString *)lidLabel {
    return self.settings[@"lid-label"] ?: self.name;
}
- (void)save {
    [self.settings writeToFile:[self.dir stringByAppendingPathComponent:@"machine.plist"] atomically:YES];
}
- (NSString *)summary {
    NSString *d = self.disk;
    uint64_t sz = d ? sparsebundle_size(d) : 0;
    NSMutableArray *parts = [NSMutableArray new];
    [parts addObject:d ? [NSString stringWithFormat:@"%.0f GB disk", sz / 1e9] : @"no disk"];
    [parts addObject:[choice_name(cpu_choices(), self.cpu) stringByReplacingOccurrencesOfString:@"PowerPC " withString:@""]];
    [parts addObject:[NSString stringWithFormat:@"%d MB", self.ramMB]];
    [parts addObject:[choice_name(gpu_choices(), self.gpu) stringByReplacingOccurrencesOfString:@"ATI " withString:@""]];
    if (!self.network)
        [parts addObject:@"offline"];
    if (!self.useJIT)
        [parts addObject:@"no JIT"];
    NSString *cd = self.cd;
    if (cd)
        [parts addObject:[NSString stringWithFormat:@"%@ %@", self.bootCD ? @"booting" : @"disc", cd.lastPathComponent]];
    return [parts componentsJoinedByString:@" · "];
}
@end

static PTMachine *running; /* the machine this process runs */

/* A document picker's answer, to a block. */
@interface PTPicker : NSObject <UIDocumentPickerDelegate>
@property(nonatomic, copy) void (^picked)(NSArray<NSURL *> *);
@property(nonatomic, copy) void (^cancelled)(void);
@end
static PTPicker *current_picker;
@implementation PTPicker
- (void)documentPicker:(UIDocumentPickerViewController *)p didPickDocumentsAtURLs:(NSArray<NSURL *> *)urls {
    (void)p;
    void (^picked)(NSArray<NSURL *> *) = self.picked;
    current_picker = nil;
    if (picked)
        picked(urls);
}
- (void)documentPickerWasCancelled:(UIDocumentPickerViewController *)p {
    (void)p;
    void (^cancelled)(void) = self.cancelled;
    current_picker = nil;
    if (cancelled)
        cancelled();
}
@end
static void pick(UIViewController *vc, NSArray<UTType *> *types, BOOL many, void (^picked)(NSArray<NSURL *> *)) {
    UIDocumentPickerViewController *p = [[UIDocumentPickerViewController alloc] initForOpeningContentTypes:types asCopy:YES];
    p.allowsMultipleSelection = many;
    current_picker = [PTPicker new];
    current_picker.picked = picked;
    p.delegate = current_picker;
    [vc presentViewController:p animated:YES completion:nil];
}
static NSArray<UTType *> *disc_types(void) {
    NSMutableArray *types = [NSMutableArray arrayWithObject:UTTypeDiskImage];
    for (NSString *e in disc_extensions()) {
        UTType *t = [UTType typeWithFilenameExtension:e];
        if (t)
            [types addObject:t];
    }
    [types addObject:UTTypeData];
    return types;
}
/* Discs picked in Files: moved into Documents (copies already); the names they have there. */
static NSArray<NSString *> *import_discs(NSArray<NSURL *> *urls) {
    NSMutableArray *names = [NSMutableArray new];
    for (NSURL *u in urls) {
        NSString *dest = [documents() stringByAppendingPathComponent:u.lastPathComponent];
        [NSFileManager.defaultManager removeItemAtPath:dest error:nil];
        NSError *e = nil;
        if ([NSFileManager.defaultManager moveItemAtURL:u toURL:[NSURL fileURLWithPath:dest] error:&e])
            [names addObject:u.lastPathComponent];
        else
            fprintf(stderr, "ptolemy (iOS): import %s: %s\n", u.path.UTF8String, e.localizedDescription.UTF8String);
    }
    return names;
}
static void tell(UIViewController *vc, NSString *title, NSString *text) {
    UIAlertController *a = [UIAlertController alertControllerWithTitle:title message:text preferredStyle:UIAlertControllerStyleAlert];
    [a addAction:[UIAlertAction actionWithTitle:@"OK" style:UIAlertActionStyleDefault handler:nil]];
    UIViewController *top = vc;
    while (top.presentedViewController)
        top = top.presentedViewController;
    [top presentViewController:a animated:YES completion:nil];
}
/* The running machine's CD/DVD drive (firmware.c media_change, slot 0): path nil ejects. remember: the machine starts
 * with this disc next time too. done: after it went in. */
static void change_disc(UIViewController *vc, NSString *path, BOOL remember, void (^done)(void)) {
    if (!config || !config->media) {
        tell(vc, @"No machine is running", nil);
        return;
    }
    char *p = path ? strdup(path.fileSystemRepresentation) : NULL;
    int (*media)(const char *, int) = config->media;
    dispatch_async(dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
        int e = media(p, 0);
        free(p);
        dispatch_async(dispatch_get_main_queue(), ^{
            if (e == EPERM)
                tell(vc, path ? @"The drive is in use" : @"Mac OS X holds the disc",
                     @"Mac OS X is using the disc in the drive. Eject it there first (drag it to the Trash, or press "
                     @"the eject key), then try again.");
            else if (e == EBUSY)
                tell(vc, @"The drive is busy", @"It is still changing discs. Try again in a moment.");
            else if (e)
                tell(vc, @"The disc didn't go in", [NSString stringWithFormat:@"%s", strerror(e)]);
            else {
                if (remember && running) {
                    if (path)
                        running.settings[@"cd"] = path.lastPathComponent;
                    else
                        [running.settings removeObjectForKey:@"cd"];
                    [running save];
                }
                if (done)
                    done();
            }
        });
    });
}
static NSArray<UIMenuElement *> *disc_menu_items(UIViewController *vc) {
    NSMutableArray *items = [NSMutableArray new];
    __weak UIViewController *weak = vc;
    NSString *current = running.settings[@"cd"];
    for (NSString *d in discs()) {
        UIAction *x = [UIAction actionWithTitle:d
                                          image:nil
                                     identifier:nil
                                        handler:^(UIAction *a) {
                                            (void)a;
                                            change_disc(weak, [documents() stringByAppendingPathComponent:d], YES, nil);
                                        }];
        x.state = [current isEqualToString:d] ? UIMenuElementStateOn : UIMenuElementStateOff;
        [items addObject:x];
    }
    UIAction *import = [UIAction actionWithTitle:@"Import from Files…"
                                           image:[UIImage systemImageNamed:@"folder"]
                                      identifier:nil
                                         handler:^(UIAction *a) {
                                             (void)a;
                                             pick(weak, disc_types(), NO, ^(NSArray<NSURL *> *urls) {
                                                 NSString *n = import_discs(urls).firstObject;
                                                 if (n)
                                                     change_disc(weak, [documents() stringByAppendingPathComponent:n], YES, nil);
                                             });
                                         }];
    UIAction *eject = [UIAction actionWithTitle:@"Eject"
                                          image:[UIImage systemImageNamed:@"eject"]
                                     identifier:nil
                                        handler:^(UIAction *a) {
                                            (void)a;
                                            change_disc(weak, nil, YES, nil);
                                        }];
    [items addObject:[UIMenu menuWithTitle:@"" image:nil identifier:nil options:UIMenuOptionsDisplayInline children:@[ import, eject ]]];
    return items;
}

/* Send Files: the chosen files and folders as a CD (ISO 9660 with Joliet names, which Mac OS X shows) named "Files",
 * put in the drive; Mac OS X shows it on the desktop and the files are copied from there. Each file's data once, both
 * directory trees pointing at it. Files of 4 GB or more do not fit an ISO 9660 extent. */
@interface PTIsoNode : NSObject {
  @public
    uint32_t dlba[2], dsize[2], lba, number;
}
@property(nonatomic, copy) NSString *name, *src;
@property(nonatomic) BOOL dir;
@property(nonatomic) uint64_t size;
@property(nonatomic, strong) NSMutableArray<PTIsoNode *> *kids;
@property(nonatomic, weak) PTIsoNode *parent;
@property(nonatomic) NSUInteger index; /* among its parent's children, from 1: the primary tree's name */
@end
@implementation PTIsoNode
@end
static void le32(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)v, p[1] = (uint8_t)(v >> 8), p[2] = (uint8_t)(v >> 16), p[3] = (uint8_t)(v >> 24);
}
static void be32(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)(v >> 24), p[1] = (uint8_t)(v >> 16), p[2] = (uint8_t)(v >> 8), p[3] = (uint8_t)v;
}
static void both32(uint8_t *p, uint32_t v) {
    le32(p, v);
    be32(p + 4, v);
}
static void both16(uint8_t *p, uint16_t v) {
    p[0] = (uint8_t)v, p[1] = (uint8_t)(v >> 8), p[2] = (uint8_t)(v >> 8), p[3] = (uint8_t)v;
}
/* A name in tree t: 0 the primary ("N00001" folders, "N00001.;1" files), 1 Joliet (UCS-2, big-endian). */
static int iso_name(PTIsoNode *n, int t, uint8_t *out) {
    if (!t) {
        char b[16];
        int k = snprintf(b, sizeof b, n.dir ? "N%05lu" : "N%05lu.;1", (unsigned long)n.index);
        memcpy(out, b, (size_t)k);
        return k;
    }
    NSUInteger len = MIN(n.name.length, 64);
    for (NSUInteger i = 0; i < len; i++) {
        unichar c = [n.name characterAtIndex:i];
        out[2 * i] = (uint8_t)(c >> 8), out[2 * i + 1] = (uint8_t)c;
    }
    return (int)(2 * len);
}
static int iso_rec_len(int n) {
    return 33 + n + ((33 + n) & 1);
}
/* A record's place in a directory's extent: records do not cross sectors. */
static uint32_t iso_place(uint32_t *off, int len) {
    if (*off % 2048 + (uint32_t)len > 2048)
        *off = (*off / 2048 + 1) * 2048;
    uint32_t at = *off;
    *off += (uint32_t)len;
    return at;
}
static void iso_rec(uint8_t *p, uint32_t lba, uint32_t size, BOOL dir, const uint8_t *name, int n, const uint8_t *date) {
    p[0] = (uint8_t)iso_rec_len(n);
    p[1] = 0;
    both32(p + 2, lba);
    both32(p + 10, size);
    memcpy(p + 18, date, 7);
    p[25] = dir ? 2 : 0;
    p[26] = p[27] = 0;
    both16(p + 28, 1);
    p[32] = (uint8_t)n;
    memcpy(p + 33, name, (size_t)n);
}
static NSString *joliet_safe(NSString *name) {
    NSMutableString *m = [name mutableCopy];
    for (NSString *bad in @[ @"*", @"/", @":", @";", @"?", @"\\" ])
        [m replaceOccurrencesOfString:bad withString:@"_" options:0 range:NSMakeRange(0, m.length)];
    if (m.length > 64) { /* keep the extension */
        NSString *ext = m.pathExtension;
        NSUInteger keep = ext.length && ext.length < 10 ? 64 - ext.length - 1 : 64;
        NSString *base = [m substringToIndex:keep];
        return ext.length && ext.length < 10 ? [base stringByAppendingFormat:@".%@", ext] : base;
    }
    return m;
}
static PTIsoNode *iso_tree(NSString *path, NSString **problem) {
    PTIsoNode *n = [PTIsoNode new];
    BOOL dir = NO;
    if (![NSFileManager.defaultManager fileExistsAtPath:path isDirectory:&dir])
        return nil;
    n.src = path;
    n.dir = dir;
    n.name = path.lastPathComponent;
    if (!dir) {
        n.size = [[NSFileManager.defaultManager attributesOfItemAtPath:path error:nil] fileSize];
        if (n.size >= 0xFFFFF800ull) {
            *problem = [NSString stringWithFormat:@"%@ is 4 GB or more: too large for a disc.", n.name];
            return nil;
        }
        return n;
    }
    n.kids = [NSMutableArray new];
    for (NSString *k in [NSFileManager.defaultManager contentsOfDirectoryAtPath:path error:nil]) {
        if ([k isEqualToString:@".DS_Store"])
            continue;
        PTIsoNode *c = iso_tree([path stringByAppendingPathComponent:k], problem);
        if (*problem)
            return nil;
        if (c)
            [n.kids addObject:c];
    }
    return n;
}
/* Names unique within each folder, sorted (as ISO 9660 wants), numbered for the primary tree; folders breadth-first. */
static void iso_prepare(PTIsoNode *d, NSMutableArray<PTIsoNode *> *dirs) {
    NSMutableSet *seen = [NSMutableSet new];
    for (PTIsoNode *c in d.kids) {
        NSString *base = joliet_safe(c.name), *name = base;
        for (int i = 2; [seen containsObject:name.lowercaseString]; i++)
            name = joliet_safe(c.dir || !base.pathExtension.length
                                   ? [NSString stringWithFormat:@"%@ %d", base, i]
                                   : [NSString stringWithFormat:@"%@ %d.%@", base.stringByDeletingPathExtension, i, base.pathExtension]);
        [seen addObject:name.lowercaseString];
        c.name = name;
        c.parent = d;
    }
    [d.kids sortUsingComparator:^NSComparisonResult(PTIsoNode *a, PTIsoNode *b) {
        return [a.name compare:b.name options:NSLiteralSearch];
    }];
    NSUInteger i = 1;
    for (PTIsoNode *c in d.kids)
        c.index = i++;
}
static BOOL iso_write_all(int fd, const void *b, size_t n) {
    const uint8_t *p = b;
    while (n) {
        ssize_t w = write(fd, p, n);
        if (w < 0 && errno == EINTR)
            continue;
        if (w <= 0)
            return NO;
        p += w;
        n -= (size_t)w;
    }
    return YES;
}
/* A transfer can be stopped while the background worker is writing or waiting for the Tools socket. */
@interface PTTransferOperation : NSObject
@property(atomic, readonly, getter=isCancelled) BOOL cancelled;
- (BOOL)bindSocket:(int)fd;
- (void)unbindSocket;
- (void)cancel;
@end
@implementation PTTransferOperation {
    NSLock *_lock;
    int _socket;
    BOOL _cancelled;
}
- (instancetype)init {
    if ((self = [super init])) {
        _lock = [NSLock new];
        _socket = -1;
    }
    return self;
}
- (BOOL)isCancelled {
    [_lock lock];
    BOOL value = _cancelled;
    [_lock unlock];
    return value;
}
- (BOOL)bindSocket:(int)fd {
    [_lock lock];
    BOOL ok = !_cancelled;
    if (ok)
        _socket = fd;
    [_lock unlock];
    return ok;
}
- (void)unbindSocket {
    [_lock lock];
    _socket = -1;
    [_lock unlock];
}
- (void)cancel {
    [_lock lock];
    _cancelled = YES;
    if (_socket >= 0)
        shutdown(_socket, SHUT_RDWR);
    [_lock unlock];
}
@end

@interface PTTransferView : UIView
+ (instancetype)showIn:(UIView *)parent title:(NSString *)title operation:(PTTransferOperation *)operation;
- (void)setPhase:(NSString *)phase;
- (void)setDone:(uint64_t)done size:(uint64_t)size;
@end
@implementation PTTransferView {
    UILabel *_detail;
    UIProgressView *_bar;
    UIActivityIndicatorView *_spinner;
    UIButton *_cancel;
    PTTransferOperation *_operation;
}
+ (instancetype)showIn:(UIView *)parent title:(NSString *)title operation:(PTTransferOperation *)operation {
    PTTransferView *view = [[self alloc] initWithFrame:parent.bounds];
    view.autoresizingMask = UIViewAutoresizingFlexibleWidth | UIViewAutoresizingFlexibleHeight;
    view.backgroundColor = [UIColor colorWithWhite:0 alpha:0.38];
    view->_operation = operation;
    UIView *card = [UIView new];
    card.backgroundColor = UIColor.secondarySystemBackgroundColor;
    card.layer.cornerRadius = 16;
    card.translatesAutoresizingMaskIntoConstraints = NO;
    [view addSubview:card];
    UILabel *heading = [UILabel new];
    heading.text = title;
    heading.font = [UIFont preferredFontForTextStyle:UIFontTextStyleHeadline];
    heading.numberOfLines = 0;
    view->_detail = [UILabel new];
    view->_detail.text = @"Preparing…";
    view->_detail.font = [UIFont preferredFontForTextStyle:UIFontTextStyleSubheadline];
    view->_detail.textColor = UIColor.secondaryLabelColor;
    view->_detail.numberOfLines = 2;
    view->_bar = [[UIProgressView alloc] initWithProgressViewStyle:UIProgressViewStyleDefault];
    view->_bar.hidden = YES;
    view->_spinner = [[UIActivityIndicatorView alloc] initWithActivityIndicatorStyle:UIActivityIndicatorViewStyleMedium];
    [view->_spinner startAnimating];
    view->_cancel = [UIButton buttonWithType:UIButtonTypeSystem];
    [view->_cancel setTitle:@"Cancel Transfer" forState:UIControlStateNormal];
    [view->_cancel addTarget:view action:@selector(cancelTransfer) forControlEvents:UIControlEventTouchUpInside];
    UIStackView *stack = [[UIStackView alloc] initWithArrangedSubviews:@[ heading, view->_detail, view->_spinner, view->_bar, view->_cancel ]];
    stack.axis = UILayoutConstraintAxisVertical;
    stack.spacing = 12;
    stack.translatesAutoresizingMaskIntoConstraints = NO;
    [card addSubview:stack];
    NSLayoutConstraint *width = [card.widthAnchor constraintEqualToConstant:320];
    width.priority = UILayoutPriorityDefaultHigh;
    [NSLayoutConstraint activateConstraints:@[
        [card.centerXAnchor constraintEqualToAnchor:view.centerXAnchor],
        [card.centerYAnchor constraintEqualToAnchor:view.centerYAnchor],
        [card.widthAnchor constraintLessThanOrEqualToAnchor:view.widthAnchor constant:-40], width,
        [stack.leadingAnchor constraintEqualToAnchor:card.leadingAnchor constant:20],
        [stack.trailingAnchor constraintEqualToAnchor:card.trailingAnchor constant:-20],
        [stack.topAnchor constraintEqualToAnchor:card.topAnchor constant:20],
        [stack.bottomAnchor constraintEqualToAnchor:card.bottomAnchor constant:-16],
    ]];
    [parent addSubview:view];
    return view;
}
- (void)cancelTransfer {
    [_operation cancel];
    _cancel.enabled = NO;
    _detail.text = @"Cancelling…";
    _bar.hidden = YES;
    _spinner.hidden = NO;
    [_spinner startAnimating];
}
- (void)setPhase:(NSString *)phase {
    if (_operation.cancelled)
        return;
    _detail.text = phase;
    _bar.hidden = YES;
    _spinner.hidden = NO;
    [_spinner startAnimating];
}
- (void)setDone:(uint64_t)done size:(uint64_t)size {
    if (_operation.cancelled || !size)
        return;
    _spinner.hidden = YES;
    _bar.hidden = NO;
    [_bar setProgress:(float)fmin(1, (double)done / size) animated:YES];
    _detail.text = [NSString stringWithFormat:@"%@ of %@",
                    [NSByteCountFormatter stringFromByteCount:(long long)done countStyle:NSByteCountFormatterCountStyleFile],
                    [NSByteCountFormatter stringFromByteCount:(long long)size countStyle:NSByteCountFormatterCountStyleFile]];
}
@end

static NSString *make_files_iso(NSArray<NSURL *> *urls, NSString *out, NSString **problem,
                                BOOL (^progress)(uint64_t, uint64_t)) {
    PTIsoNode *root = [PTIsoNode new];
    root.dir = YES;
    root.name = @"";
    root.kids = [NSMutableArray new];
    for (NSURL *u in urls) {
        PTIsoNode *c = iso_tree(u.path, problem);
        if (*problem)
            return nil;
        if (c)
            [root.kids addObject:c];
    }
    /* breadth-first: the path tables' order */
    NSMutableArray<PTIsoNode *> *dirs = [NSMutableArray arrayWithObject:root];
    for (NSUInteger i = 0; i < dirs.count; i++) {
        iso_prepare(dirs[i], dirs);
        for (PTIsoNode *c in dirs[i].kids)
            if (c.dir)
                [dirs addObject:c];
    }
    uint8_t name[160];
    uint32_t ptsize[2] = {0, 0};
    for (NSUInteger i = 0; i < dirs.count; i++) {
        PTIsoNode *d = dirs[i];
        d->number = (uint32_t)i + 1;
        for (int t = 0; t < 2; t++) {
            int n = d == root ? 1 : iso_name(d, t, name);
            ptsize[t] += (uint32_t)(8 + n + (n & 1));
            uint32_t off = 0;
            iso_place(&off, 34);
            iso_place(&off, 34);
            for (PTIsoNode *c in d.kids)
                iso_place(&off, iso_rec_len(iso_name(c, t, name)));
            d->dsize[t] = (off + 2047) / 2048 * 2048;
        }
    }
    uint32_t lba = 19, ptl[2], ptm[2];
    for (int t = 0; t < 2; t++) {
        uint32_t secs = (ptsize[t] + 2047) / 2048;
        ptl[t] = lba;
        lba += secs;
        ptm[t] = lba;
        lba += secs;
    }
    for (int t = 0; t < 2; t++)
        for (PTIsoNode *d in dirs) {
            d->dlba[t] = lba;
            lba += d->dsize[t] / 2048;
        }
    NSMutableArray<PTIsoNode *> *files = [NSMutableArray new];
    for (PTIsoNode *d in dirs)
        for (PTIsoNode *c in d.kids)
            if (!c.dir) {
                c->lba = lba;
                lba += (uint32_t)((c.size + 2047) / 2048);
                [files addObject:c];
            }
    uint64_t bytes = 0, copied = 0;
    for (PTIsoNode *f in files)
        bytes += f.size;
    if (progress && !progress(0, bytes)) {
        *problem = @"Transfer cancelled.";
        return nil;
    }
    uint32_t total = lba;
    /* dates */
    time_t now = time(NULL);
    struct tm tm;
    gmtime_r(&now, &tm);
    uint8_t date[7] = {(uint8_t)tm.tm_year, (uint8_t)(tm.tm_mon + 1), (uint8_t)tm.tm_mday, (uint8_t)tm.tm_hour,
                       (uint8_t)tm.tm_min, (uint8_t)tm.tm_sec, 0};
    char stamp[18];
    snprintf(stamp, sizeof stamp, "%04d%02d%02d%02d%02d%02d00", tm.tm_year + 1900, tm.tm_mon + 1, tm.tm_mday,
             tm.tm_hour, tm.tm_min, tm.tm_sec);
    int fd = open(out.fileSystemRepresentation, O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
    if (fd < 0) {
        *problem = [NSString stringWithFormat:@"%s", strerror(errno)];
        return nil;
    }
    uint8_t *sec = calloc(1, 2048);
    BOOL ok = YES;
    for (int i = 0; i < 16 && ok; i++)
        ok = iso_write_all(fd, sec, 2048);
    /* the volume descriptors: primary, Joliet (UCS-2 level 3), end */
    for (int t = 0; t < 2 && ok; t++) {
        memset(sec, 0, 2048);
        sec[0] = t ? 2 : 1;
        memcpy(sec + 1, "CD001", 5);
        sec[6] = 1;
        if (!t) {
            memset(sec + 8, ' ', 64);
            memcpy(sec + 40, "FILES", 5);
            memset(sec + 190, ' ', 623);
        } else {
            for (int k = 8; k < 72; k += 2)
                sec[k] = 0, sec[k + 1] = ' ';
            const char *v = "Files";
            for (int k = 0; v[k]; k++)
                sec[40 + 2 * k] = 0, sec[41 + 2 * k] = (uint8_t)v[k];
            for (int k = 190; k < 702; k += 2)
                sec[k] = 0, sec[k + 1] = ' ';
            sec[88] = 0x25, sec[89] = 0x2F, sec[90] = 0x45;
        }
        both32(sec + 80, total);
        both16(sec + 120, 1);
        both16(sec + 124, 1);
        both16(sec + 128, 2048);
        both32(sec + 132, ptsize[t]);
        le32(sec + 140, ptl[t]);
        be32(sec + 148, ptm[t]);
        static const uint8_t dot = 0;
        iso_rec(sec + 156, root->dlba[t], root->dsize[t], YES, &dot, 1, date);
        memcpy(sec + 813, stamp, 16);
        memcpy(sec + 830, stamp, 16);
        memset(sec + 847, '0', 16);
        memset(sec + 864, '0', 16);
        sec[881] = 1;
        ok = iso_write_all(fd, sec, 2048);
    }
    if (ok) {
        memset(sec, 0, 2048);
        sec[0] = 255;
        memcpy(sec + 1, "CD001", 5);
        sec[6] = 1;
        ok = iso_write_all(fd, sec, 2048);
    }
    /* the path tables: L (little-endian), M (big-endian), for each tree */
    for (int t = 0; t < 2 && ok; t++)
        for (int big = 0; big < 2 && ok; big++) {
            uint32_t secs = (ptsize[t] + 2047) / 2048;
            uint8_t *pt = calloc(secs, 2048), *q = pt;
            for (PTIsoNode *d in dirs) {
                int n = d == root ? 1 : iso_name(d, t, name);
                if (d == root)
                    name[0] = 0;
                q[0] = (uint8_t)n;
                q[1] = 0;
                uint16_t parent = (uint16_t)(d == root ? 1 : d.parent->number);
                if (big) {
                    be32(q + 2, d->dlba[t]);
                    q[6] = (uint8_t)(parent >> 8), q[7] = (uint8_t)parent;
                } else {
                    le32(q + 2, d->dlba[t]);
                    q[6] = (uint8_t)parent, q[7] = (uint8_t)(parent >> 8);
                }
                memcpy(q + 8, name, (size_t)n);
                q += 8 + n + (n & 1);
            }
            ok = iso_write_all(fd, pt, (size_t)secs * 2048);
            free(pt);
        }
    /* the directories */
    for (int t = 0; t < 2 && ok; t++)
        for (PTIsoNode *d in dirs) {
            uint8_t *x = calloc(1, d->dsize[t]);
            uint32_t off = 0;
            static const uint8_t self_name = 0, parent_name = 1;
            PTIsoNode *up = d == root ? root : d.parent;
            iso_rec(x + iso_place(&off, 34), d->dlba[t], d->dsize[t], YES, &self_name, 1, date);
            iso_rec(x + iso_place(&off, 34), up->dlba[t], up->dsize[t], YES, &parent_name, 1, date);
            for (PTIsoNode *c in d.kids) {
                int n = iso_name(c, t, name);
                uint32_t at = iso_place(&off, iso_rec_len(n));
                if (c.dir)
                    iso_rec(x + at, c->dlba[t], c->dsize[t], YES, name, n, date);
                else
                    iso_rec(x + at, c->lba, (uint32_t)c.size, NO, name, n, date);
            }
            ok = iso_write_all(fd, x, d->dsize[t]);
            free(x);
        }
    /* the files' data, each padded to whole sectors */
    uint8_t *buf = malloc(1 << 20);
    for (PTIsoNode *f in files) {
        if (!ok)
            break;
        int in = open(f.src.fileSystemRepresentation, O_RDONLY | O_CLOEXEC);
        if (in < 0) {
            ok = NO;
            break;
        }
        uint64_t left = f.size;
        while (ok && left) {
            if (progress && !progress(copied, bytes)) {
                errno = ECANCELED;
                ok = NO;
                break;
            }
            ssize_t r = in >= 0 ? read(in, buf, (size_t)MIN(left, (uint64_t)(1 << 20))) : -1;
            if (r < 0 && errno == EINTR)
                continue;
            if (r <= 0) {
                if (!r)
                    errno = EIO;
                ok = NO;
                break;
            }
            ok = iso_write_all(fd, buf, (size_t)r);
            left -= (uint64_t)r;
            copied += (uint64_t)r;
        }
        if (in >= 0)
            close(in);
        uint32_t pad = (uint32_t)((2048 - f.size % 2048) % 2048);
        memset(sec, 0, 2048);
        if (ok && pad)
            ok = iso_write_all(fd, sec, pad);
    }
    free(buf);
    free(sec);
    if (close(fd) || !ok) {
        *problem = errno == ECANCELED ? @"Transfer cancelled."
                                      : [NSString stringWithFormat:@"Writing the disc failed: %s", strerror(errno)];
        unlink(out.fileSystemRepresentation);
        return nil;
    }
    if (progress)
        progress(bytes, bytes);
    return out;
}
static NSString *send_dir(void) {
    return [NSSearchPathForDirectoriesInDomains(NSCachesDirectory, NSUserDomainMask, YES).firstObject
        stringByAppendingPathComponent:@"Send"];
}
static void send_files(UIViewController *vc) {
    if (!config || !config->media) {
        tell(vc, @"No machine is running", nil);
        return;
    }
    __weak UIViewController *weak = vc;
    pick(vc, @[ UTTypeItem, UTTypeFolder ], YES, ^(NSArray<NSURL *> *urls) {
        if (!urls.count)
            return;
        PTTransferOperation *operation = [PTTransferOperation new];
        PTTransferView *wait = [PTTransferView showIn:weak.view title:@"Sending Files to the Machine" operation:operation];
        dispatch_async(dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
            [NSFileManager.defaultManager createDirectoryAtPath:send_dir() withIntermediateDirectories:YES attributes:nil error:nil];
            NSString *out = [send_dir() stringByAppendingPathComponent:[NSString stringWithFormat:@"Files-%@.iso", NSUUID.UUID.UUIDString]];
            NSString *problem = nil;
            __block CFAbsoluteTime last = 0;
            NSString *iso = make_files_iso(urls, out, &problem, ^BOOL(uint64_t done, uint64_t size) {
                if (operation.cancelled)
                    return NO;
                CFAbsoluteTime now = CFAbsoluteTimeGetCurrent();
                if (now - last > 0.15 || done == size) {
                    last = now;
                    dispatch_async(dispatch_get_main_queue(), ^{ [wait setDone:done size:size]; });
                }
                return YES;
            });
            for (NSURL *u in urls) /* the picker's copies */
                [NSFileManager.defaultManager removeItemAtURL:u error:nil];
            dispatch_async(dispatch_get_main_queue(), ^{
                [wait removeFromSuperview];
                if (operation.cancelled) {
                    if (iso)
                        [NSFileManager.defaultManager removeItemAtPath:iso error:nil];
                    return;
                }
                if (!iso) {
                    tell(weak, @"The files can't be sent", problem);
                    return;
                }
                fprintf(stderr, "ptolemy (iOS): Send Files: %s\n", iso.UTF8String);
                change_disc(weak, iso, NO, ^{
                    tell(weak, @"Files sent",
                         @"They are on the disc “Files” on the Mac's desktop: "
                         @"copy them from there to keep them, then eject the disc.");
                });
            });
        });
    });
}

/* Shut Down asks the guest through Ptolemy Tools, as the desktop's does (stand_window_macos.m askGuest): the PTA1
 * protocol of src/agent.c on the engine's Tools socket, an osascript in the guest; Mac OS X turns the machine off and
 * the engine stops. Without Tools: Mac OS X's own shutdown dialog (the keyboard's power key), or a forced stop, which is
 * a pulled plug. */
static BOOL io_all(int fd, void *b, size_t n, BOOL out) {
    for (uint8_t *p = b; n;) {
        ssize_t k = out ? send(fd, p, n, 0) : recv(fd, p, n, 0);
        if (k <= 0)
            return NO;
        p += k;
        n -= (size_t)k;
    }
    return YES;
}
static int agent_request_with_operation(const char *path, uint32_t op, NSData *body, unsigned seconds, NSString **output,
                                        PTTransferOperation *operation) {
    struct sockaddr_un sa = {.sun_family = AF_UNIX};
    if (!path || strlen(path) >= sizeof sa.sun_path)
        return -1;
    strcpy(sa.sun_path, path);
    int s = socket(AF_UNIX, SOCK_STREAM, 0), one = 1, rc = -1;
    if (s < 0)
        return -1;
    if (operation && ![operation bindSocket:s]) {
        close(s);
        return -1;
    }
    struct timeval tv = {.tv_sec = seconds + 15};
    setsockopt(s, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof tv);
    setsockopt(s, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof one);
    uint32_t h[4] = {0, htonl(op), htonl((uint32_t)body.length), htonl(seconds)}, r[4];
    memcpy(h, "PTA1", 4);
    if (!connect(s, (struct sockaddr *)&sa, sizeof sa) && !operation.cancelled && io_all(s, h, 16, YES) &&
        io_all(s, (void *)body.bytes, body.length, YES) && io_all(s, r, 16, NO) && !memcmp(r, "PTA1", 4)) {
        uint32_t kind = ntohl(r[1]), n = ntohl(r[3]);
        NSMutableData *text = [NSMutableData dataWithLength:n <= 1048576 ? n : 0];
        if (n <= 1048576 && io_all(s, text.mutableBytes, n, NO)) {
            if (output)
                *output = [[NSString alloc] initWithData:text encoding:NSUTF8StringEncoding];
            rc = (kind == 0 || ((op == 0 || op == 5) && kind == 1)) ? (int)ntohl(r[2]) : -1;
        }
    }
    [operation unbindSocket];
    close(s);
    return rc;
}
static int agent_request(const char *path, uint32_t op, NSData *body, unsigned seconds, NSString **output) {
    return agent_request_with_operation(path, op, body, seconds, output, nil);
}
/* The agent may not have polled yet, or a short command holds it: 3 s of tries. */
static int agent_request_soon(const char *path, uint32_t op, NSData *body, unsigned seconds, NSString **output) {
    int rc = -1;
    for (int k = 0; k < 12; k++) {
        NSString *o = nil;
        rc = agent_request(path, op, body, seconds, &o);
        if (output)
            *output = o;
        if (!rc || !([o containsString:@"not polling"] || [o containsString:@"another command is active"]))
            break;
        usleep(250000);
    }
    return rc;
}
static NSData *argv_body(NSArray<NSString *> *argv) {
    NSMutableData *body = [NSMutableData data];
    uint32_t v = htonl((uint32_t)argv.count);
    [body appendBytes:&v length:4];
    for (NSString *a in argv) {
        NSData *d = [a dataUsingEncoding:NSUTF8StringEncoding];
        v = htonl((uint32_t)d.length);
        [body appendBytes:&v length:4];
        [body appendData:d];
    }
    return body;
}

static NSString *export_root(void) {
    return [NSTemporaryDirectory() stringByAppendingPathComponent:@"PtolemyExports"];
}
/* Keep the staged file until the Files picker has copied it or the user cancels. */
static void export_to_files(UIViewController *vc, NSString *file, NSString *directory) {
    void (^cleanup)(void) = ^{ [NSFileManager.defaultManager removeItemAtPath:directory error:nil]; };
    UIDocumentPickerViewController *picker = [[UIDocumentPickerViewController alloc]
            initForExportingURLs:@[ [NSURL fileURLWithPath:file] ] asCopy:YES];
    current_picker = [PTPicker new];
    current_picker.picked = ^(NSArray<NSURL *> *urls) { (void)urls; cleanup(); };
    current_picker.cancelled = cleanup;
    picker.delegate = current_picker;
    [vc presentViewController:picker animated:YES completion:nil];
}
/* A folder is packed in the guest first. The Tools export itself accepts a regular file and preserves its forks. */
static void export_files(UIViewController *vc) {
    if (!config || !config->agent_socket) {
        tell(vc, @"No machine is running", nil);
        return;
    }
    NSString *socket = @(config->agent_socket);
    UIAlertController *ask = [UIAlertController alertControllerWithTitle:@"Get Files from the Machine"
                                                                 message:@"Enter a file or folder path in the Mac. Folders are archived first."
                                                          preferredStyle:UIAlertControllerStyleAlert];
    [ask addTextFieldWithConfigurationHandler:^(UITextField *field) {
        field.text = @"~/Desktop/";
        field.autocapitalizationType = UITextAutocapitalizationTypeNone;
        field.autocorrectionType = UITextAutocorrectionTypeNo;
        field.smartQuotesType = UITextSmartQuotesTypeNo;
        field.smartDashesType = UITextSmartDashesTypeNo;
        field.clearButtonMode = UITextFieldViewModeWhileEditing;
    }];
    [ask addAction:[UIAlertAction actionWithTitle:@"Cancel" style:UIAlertActionStyleCancel handler:nil]];
    __weak UIViewController *weak = vc;
    __weak UIAlertController *weakAsk = ask;
    [ask addAction:[UIAlertAction actionWithTitle:@"Get File…" style:UIAlertActionStyleDefault handler:^(UIAlertAction *a) {
        (void)a;
        NSString *guest = weakAsk.textFields.firstObject.text;
        NSData *guestBytes = [guest dataUsingEncoding:NSUTF8StringEncoding];
        if (!([guest hasPrefix:@"/"] || [guest hasPrefix:@"~/"]) || !guestBytes.length || guestBytes.length >= 1024 ||
            [guest rangeOfCharacterFromSet:NSCharacterSet.controlCharacterSet].location != NSNotFound) {
            tell(weak, @"Invalid guest path", @"Use an absolute path or a path starting with ~/.");
            return;
        }
        NSString *directory = [export_root() stringByAppendingPathComponent:NSUUID.UUID.UUIDString];
        NSError *error = nil;
        if (![NSFileManager.defaultManager createDirectoryAtPath:directory withIntermediateDirectories:YES
                                                     attributes:@{NSFilePosixPermissions: @0700} error:&error]) {
            tell(weak, @"Cannot prepare export", error.localizedDescription);
            return;
        }
        PTTransferOperation *operation = [PTTransferOperation new];
        PTTransferView *progress = [PTTransferView showIn:weak.view title:@"Getting Files from the Machine" operation:operation];
        [progress setPhase:@"Preparing the guest file…"];
        __block BOOL finished = NO, polling = NO;
        NSTimer *timer = [NSTimer scheduledTimerWithTimeInterval:0.4 repeats:YES block:^(NSTimer *t) {
            (void)t;
            if (finished || polling || operation.cancelled)
                return;
            polling = YES;
            dispatch_async(dispatch_get_global_queue(QOS_CLASS_UTILITY, 0), ^{
                NSString *reply = nil;
                int rc = agent_request(socket.UTF8String, 5, nil, 1, &reply);
                unsigned long long done = 0, size = 0;
                int started = 0;
                BOOL valid = !rc && reply && sscanf(reply.UTF8String, "export %d %llu %llu", &started, &done, &size) == 3;
                dispatch_async(dispatch_get_main_queue(), ^{
                    polling = NO;
                    if (!finished && valid && started)
                        [progress setDone:done size:size];
                });
            });
        }];
        dispatch_async(dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
            /* Paths are passed as an argument. A temporary archive is removed after the transfer. */
            static const char prepare[] =
                "p=$1; case $p in '~/'*) p=$HOME/${p#??};; esac\n"
                "while [ \"$p\" != / ] && [ \"${p%/}\" != \"$p\" ]; do p=${p%/}; done\n"
                "[ \"$p\" != / ] || exit 2\n"
                "if [ -d \"$p\" ]; then\n"
                "t=`/usr/bin/mktemp -d /tmp/ptolemy-export.XXXXXX` || exit 3\n"
                "trap '/bin/rm -rf \"$t\"' 0; trap 'exit 1' 1 2 15\n"
                "name=${p##*/}; if /usr/bin/ditto -c -k --sequesterRsrc --keepParent \"$p\" \"$t/$name.zip\" 2>/dev/null; "
                "then p=$t/$name.zip\n"
                "else (cd \"$p/..\" && /usr/bin/tar -czf \"$t/$name.tar.gz\" \"./$name\") || exit 4; p=$t/$name.tar.gz; fi\n"
                "[ -f \"$p\" ] || exit 2; printf 'T|%s\\n' \"$p\"; trap - 0 1 2 15\n"
                "else [ -f \"$p\" ] || exit 2; printf 'F|%s\\n' \"$p\"; fi\n";
            NSString *output = nil, *source = nil, *temporary = nil, *destination = nil;
            int status = agent_request_with_operation(socket.UTF8String, 1,
                    argv_body(@[ @"/bin/sh", @"-c", @(prepare), @"sh", guest ]), 600, &output, operation);
            NSString *line = [[output stringByTrimmingCharactersInSet:NSCharacterSet.newlineCharacterSet]
                              componentsSeparatedByString:@"\n"].lastObject;
            if (!status && ([line hasPrefix:@"F|/"] || [line hasPrefix:@"T|/"])) {
                source = [line substringFromIndex:2];
                if ([line hasPrefix:@"T|"]) {
                    NSString *dir = source.stringByDeletingLastPathComponent, *name = dir.lastPathComponent;
                    NSString *prefix = @"ptolemy-export.";
                    if ([dir.stringByDeletingLastPathComponent isEqualToString:@"/tmp"] && [name hasPrefix:prefix] &&
                        name.length == prefix.length + 6 &&
                        [[name substringFromIndex:prefix.length] rangeOfCharacterFromSet:
                         [[NSCharacterSet characterSetWithCharactersInString:@"abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"] invertedSet]].location == NSNotFound)
                        temporary = dir;
                }
            } else if (!status) {
                status = -1;
            }
            if (source && !operation.cancelled) {
                NSData *dir = [directory dataUsingEncoding:NSUTF8StringEncoding];
                NSData *src = [source dataUsingEncoding:NSUTF8StringEncoding];
                NSMutableData *body = [NSMutableData data];
                uint32_t n = htonl((uint32_t)dir.length);
                [body appendBytes:&n length:4];
                [body appendData:dir];
                n = htonl((uint32_t)src.length);
                [body appendBytes:&n length:4];
                [body appendData:src];
                output = nil;
                status = agent_request_with_operation(socket.UTF8String, 4, body, 600, &output, operation);
                if (!status)
                    destination = [directory stringByAppendingPathComponent:source.lastPathComponent];
            }
            dispatch_async(dispatch_get_main_queue(), ^{
                finished = YES;
                [timer invalidate];
                [progress removeFromSuperview];
                if (!operation.cancelled && destination && weak) {
                    export_to_files(weak, destination, directory);
                    return;
                }
                [NSFileManager.defaultManager removeItemAtPath:directory error:nil];
                if (!operation.cancelled && weak) {
                    NSString *detail = [output stringByTrimmingCharactersInSet:NSCharacterSet.whitespaceAndNewlineCharacterSet];
                    tell(weak, @"File was not received", detail.length ? detail :
                         @"Check the path and that current Ptolemy Tools are running in the Mac.");
                }
            });
            if (temporary) /* Only remove the directory made by the guest's mktemp. */
                agent_request_soon(socket.UTF8String, 1, argv_body(@[ @"/bin/rm", @"-rf", temporary ]), 60, NULL);
        });
    }]];
    [vc presentViewController:ask animated:YES completion:nil];
}
static void force_stop(void) {
    if (!config)
        return;
    atomic_store(config->stop, 1);
    PtInputEvent release = {.type = PT_INPUT_RELEASE};
    pt_input_send(config->input, &release); /* no held keys across; wakes the CPU */
}
static void offer_force(UIViewController *vc, NSString *detail) {
    UIAlertController *a = [UIAlertController
        alertControllerWithTitle:@"Shut Down Mac OS X"
                         message:[NSString stringWithFormat:@"%@ Show its shutdown dialog (as the power key does), or "
                                                            @"force it: forcing stops the machine at once, and what Mac OS X "
                                                            @"has not yet written to its disk is lost.",
                                                            detail ?: @"Ptolemy Tools aren't running in Mac OS X, so it "
                                                                      @"can't be asked directly."]
                  preferredStyle:UIAlertControllerStyleAlert];
    [a addAction:[UIAlertAction actionWithTitle:@"Show Shut Down Dialog"
                                          style:UIAlertActionStyleDefault
                                        handler:^(UIAlertAction *x) {
                                            (void)x;
                                            send_key(0x66, 1); /* Keyboard Power: Restart, Sleep, Shut Down */
                                            send_key(0x66, 0);
                                        }]];
    [a addAction:[UIAlertAction actionWithTitle:@"Force Shut Down"
                                          style:UIAlertActionStyleDestructive
                                        handler:^(UIAlertAction *x) {
                                            (void)x;
                                            force_stop();
                                        }]];
    [a addAction:[UIAlertAction actionWithTitle:@"Cancel" style:UIAlertActionStyleCancel handler:nil]];
    UIViewController *top = vc;
    while (top.presentedViewController)
        top = top.presentedViewController;
    [top presentViewController:a animated:YES completion:nil];
}
static _Atomic int shutdown_asked;
static void shut_down(UIViewController *vc) {
    if (!config) {
        tell(vc, @"No machine is running", nil);
        return;
    }
    if (!config->agent_socket || atomic_load(&shutdown_asked)) {
        offer_force(vc, atomic_load(&shutdown_asked) ? @"Mac OS X was asked and is still running: an application may be "
                                                       @"waiting for you, or the request was cancelled."
                                                     : nil);
        return;
    }
    atomic_store(&shutdown_asked, 1);
    char *path = strdup(config->agent_socket);
    /* Mac OS X 10.2's System Events has no shut down: before 10.3 (sysv 0x1030) the Finder is asked */
    NSData *body = argv_body(@[
        @"/usr/bin/osascript", @"-e", @"if (system attribute \"sysv\") < 4144 then", @"-e",
        @"tell application \"Finder\" to shut down", @"-e", @"else", @"-e",
        @"run script \"tell application \\\"System Events\\\" to shut down\"", @"-e", @"end if"
    ]);
    __weak UIViewController *weak = vc;
    dispatch_async(dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
        NSString *out = nil;
        int rc = agent_request_soon(path, 1, body, 60, &out);
        free(path);
        dispatch_async(dispatch_get_main_queue(), ^{
            NSString *text = [out stringByTrimmingCharactersInSet:NSCharacterSet.whitespaceAndNewlineCharacterSet] ?: @"";
            fprintf(stderr, "ptolemy (iOS): asked Mac OS X to shut down: rc=%d %s\n", rc, text.UTF8String);
            /* a refusal by the host end: nothing reached the guest; a timeout may mean it is on its way down */
            BOOL refused = rc < 0 && (!out || [out containsString:@"not polling"] ||
                                      [out containsString:@"another command"] || [out containsString:@"invalid"]);
            if (rc > 0 || refused) {
                atomic_store(&shutdown_asked, 0);
                if (weak)
                    offer_force(weak, rc > 0 ? [NSString stringWithFormat:@"Mac OS X did not accept the request (%@).", text]
                                             : nil);
            }
        });
    });
}
/* Ptolemy Tools: the desktop's PtolemyTools.dmg as a disc, made by tools/build-ios.sh (an HFS+/ISO hybrid, so modes
 * survive); its install.command installs them for the user, and the agent starts at the next login. */
static void install_tools(UIViewController *vc) {
    NSString *iso = [NSBundle.mainBundle pathForResource:@"PtolemyTools" ofType:@"iso"];
    if (!iso) {
        tell(vc, @"No Ptolemy Tools in this app",
             @"Build it on a Mac with Ptolemy installed (tools/build-ios.sh takes /Applications/Ptolemy.app's "
             @"PtolemyTools.dmg, or PT_IOS_TOOLS).");
        return;
    }
    change_disc(vc, iso, NO, ^{
        tell(vc, @"Ptolemy Tools",
             @"The disc “Ptolemy Tools” is on the Mac's desktop. Open it and double-click install.command; "
             @"when it's done, log out and back in (Apple menu). Then Shut Down asks Mac OS X directly.");
    });
}

/* Screen > Scaling (live) and Size (from the next start: the guest's modes are made at its start). */
static NSArray<UIMenuElement *> *screen_menu_items(UIViewController *vc) {
    __weak UIViewController *weak = vc;
    NSMutableArray *scaling = [NSMutableArray new];
    int now = atomic_load(&scale_mode);
    NSArray *sc = scaling_choices();
    for (NSUInteger i = 0; i < sc.count; i++) {
        NSString *key = sc[i][0];
        UIAction *x = [UIAction actionWithTitle:sc[i][1]
                                          image:nil
                                     identifier:nil
                                        handler:^(UIAction *a) {
                                            (void)a;
                                            atomic_store(&scale_mode, scaling_index(key));
                                            if (running) {
                                                running.settings[@"scaling"] = key;
                                                [running save];
                                            }
                                        }];
        x.state = (int)i == now ? UIMenuElementStateOn : UIMenuElementStateOff;
        [scaling addObject:x];
    }
    NSMutableArray *sizes = [NSMutableArray new];
    NSString *chosen = running ? running.screenSize : @"auto";
    const char *shown = getenv("PT_EDID_MODE");
    for (NSArray<NSString *> *c in size_choices()) {
        NSString *key = c[0], *name = c[1];
        UIAction *x = [UIAction actionWithTitle:name
                                          image:nil
                                     identifier:nil
                                        handler:^(UIAction *a) {
                                            (void)a;
                                            if (!running)
                                                return;
                                            running.settings[@"screen-size"] = key;
                                            [running save];
                                            [(PTViewController *)weak toast:[NSString stringWithFormat:@"Screen size %@ from the next start (Shut Down, then open the machine again)",
                                                                                                       name]
                                                                      seconds:4];
                                        }];
        x.state = [chosen isEqualToString:key] ? UIMenuElementStateOn : UIMenuElementStateOff;
        [sizes addObject:x];
    }
    NSString *title = shown ? [NSString stringWithFormat:@"Size (now %@; next start)", [@(shown) stringByReplacingOccurrencesOfString:@"x" withString:@" \u00D7 "]]
                            : @"Size (next start)";
    UIAction *adjust = [UIAction actionWithTitle:@"Adjust Screen in Laptop Mode\u2026"
                                           image:[UIImage systemImageNamed:@"rectangle.dashed"]
                                      identifier:nil
                                         handler:^(UIAction *a) {
                                             (void)a;
                                             [controller beginScreenEdit];
                                         }];
    UIAction *bezel = [UIAction actionWithTitle:@"Screen in the Bezel"
                                          image:[UIImage systemImageNamed:@"arrow.uturn.backward"]
                                     identifier:nil
                                        handler:^(UIAction *a) {
                                            (void)a;
                                            [controller resetScreen];
                                        }];
    if (CGRectIsNull(controller.customScreen))
        bezel.attributes = UIMenuElementAttributesDisabled;
    NSMutableArray *touch = [NSMutableArray new];
    int pm = atomic_load(&pointer_mode);
    NSArray *tc = touch_choices();
    for (NSUInteger i = 0; i < tc.count; i++) {
        NSString *key = tc[i][0];
        UIAction *x = [UIAction actionWithTitle:tc[i][1]
                                          image:[UIImage systemImageNamed:i ? @"rectangle.and.hand.point.up.left" : @"hand.point.up.left"]
                                     identifier:nil
                                        handler:^(UIAction *a) {
                                            (void)a;
                                            atomic_store(&pointer_mode, (int)i);
                                            [controller updateTouchButton];
                                            if (running) {
                                                running.settings[@"touch"] = key;
                                                [running save];
                                            }
                                        }];
        x.state = (int)i == pm ? UIMenuElementStateOn : UIMenuElementStateOff;
        [touch addObject:x];
    }
    return @[
        [UIMenu menuWithTitle:@"Touch" image:nil identifier:nil options:UIMenuOptionsDisplayInline children:touch],
        [UIMenu menuWithTitle:@"" image:nil identifier:nil options:UIMenuOptionsDisplayInline children:@[ adjust, bezel ]],
        [UIMenu menuWithTitle:@"Scaling" image:[UIImage systemImageNamed:@"arrow.up.left.and.arrow.down.right"] identifier:nil options:UIMenuOptionsDisplayInline children:scaling],
        [UIMenu menuWithTitle:title image:[UIImage systemImageNamed:@"aspectratio"] identifier:nil options:0 children:sizes]
    ];
}
static NSArray<UIMenuElement *> *skin_menu_items(void) {
    NSMutableArray *items = [NSMutableArray new];
    const Skin *now = controller.lid.skin;
    for (size_t i = 0; i < sizeof skins / sizeof *skins; i++) {
        const Skin *k = &skins[i];
        UIAction *x = [UIAction actionWithTitle:@(k->name)
                                          image:nil
                                     identifier:nil
                                        handler:^(UIAction *a) {
                                            (void)a;
                                            controller.lid.skin = k;
                                            controller.deck.skin = k;
                                            [controller.view setNeedsLayout];
                                            if (running) {
                                                running.settings[@"skin"] = @(k->key);
                                                [running save];
                                            }
                                        }];
        x.state = k == now ? UIMenuElementStateOn : UIMenuElementStateOff;
        [items addObject:x];
    }
    UIAction *adjust = [UIAction actionWithTitle:@"Adjust Screen\u2026"
                                           image:[UIImage systemImageNamed:@"rectangle.dashed"]
                                      identifier:nil
                                         handler:^(UIAction *a) {
                                             (void)a;
                                             [controller beginScreenEdit];
                                         }];
    UIAction *reset = [UIAction actionWithTitle:@"Screen in the Bezel"
                                          image:[UIImage systemImageNamed:@"arrow.uturn.backward"]
                                     identifier:nil
                                        handler:^(UIAction *a) {
                                            (void)a;
                                            [controller resetScreen];
                                        }];
    if (CGRectIsNull(controller.customScreen))
        reset.attributes = UIMenuElementAttributesDisabled;
    [items addObject:[UIMenu menuWithTitle:@"" image:nil identifier:nil options:UIMenuOptionsDisplayInline children:@[ adjust, reset ]]];
    return items;
}

/* Before machines: a disk in Documents itself becomes a machine of its own (with the NVRAM, and the disc inserted). */
static void migrate_badges(void) {
    NSFileManager *fm = NSFileManager.defaultManager;
    [fm createDirectoryAtPath:badges_dir() withIntermediateDirectories:YES attributes:nil error:nil];
    NSString *shared = [documents() stringByAppendingPathComponent:@"lid-badge.png"];
    BOOL had = [fm moveItemAtPath:shared toPath:[badges_dir() stringByAppendingPathComponent:@"lid-badge.png"] error:nil];
    for (PTMachine *m in [PTMachine all]) {
        NSString *own = [m.dir stringByAppendingPathComponent:@"lid-badge.png"];
        NSString *name = [m.name stringByAppendingString:@" badge.png"];
        if ([fm moveItemAtPath:own toPath:[badges_dir() stringByAppendingPathComponent:name] error:nil])
            m.settings[@"badge"] = name;
        else if (had && !m.settings[@"badge"])
            m.settings[@"badge"] = @"lid-badge.png";
        else
            continue;
        [m save];
    }
}
static void migrate(void) {
    NSFileManager *fm = NSFileManager.defaultManager;
    NSString *docs = documents();
    for (NSString *name in [fm contentsOfDirectoryAtPath:docs error:nil]) {
        if (![name.pathExtension.lowercaseString isEqualToString:@"sparsebundle"])
            continue;
        NSString *dir = [machines_dir() stringByAppendingPathComponent:name.stringByDeletingPathExtension];
        if ([fm fileExistsAtPath:dir])
            continue;
        [fm createDirectoryAtPath:dir withIntermediateDirectories:YES attributes:nil error:nil];
        [fm moveItemAtPath:[docs stringByAppendingPathComponent:name] toPath:[dir stringByAppendingPathComponent:name] error:nil];
        NSString *nv = [docs stringByAppendingPathComponent:@"nvram.bin"];
        if ([fm fileExistsAtPath:nv])
            [fm moveItemAtPath:nv toPath:[dir stringByAppendingPathComponent:@"nvram.bin"] error:nil];
        PTMachine *m = [[PTMachine alloc] initWithDir:dir];
        NSString *disc = discs().firstObject;
        if (disc) {
            m.settings[@"cd"] = disc;
            m.settings[@"boot-cd"] = @YES;
        }
        m.settings[@"ram-mb"] = @2048;
        [m save];
        fprintf(stderr, "ptolemy (iOS): %s is now the machine %s\n", name.UTF8String, dir.lastPathComponent.UTF8String);
    }
}

/* The guest's screen mode: on a big screen the TiBook's 1152 x 768; else the display's aspect at 768 lines, its width a
 * multiple of 64 (as the Mac window rounds it), when the engine knows such a mode; else 1024 x 768. */
static void choose_mode(BOOL big, CGFloat lidAspect) {
    if (getenv("PT_EDID_MODE"))
        return;
    const char *lid = lidAspect > 1.4 ? "1152x768" : "1024x768"; /* the lid's screen: wide, or 4:3 */
    if (big && pt_boot_mode(lid)) {
        setenv("PT_EDID_MODE", lid, 1);
        return;
    }
    CGSize b = UIScreen.mainScreen.bounds.size;
    double aspect = fmax(b.width, b.height) / fmin(b.width, b.height);
    char m[32];
    for (unsigned h = 768; h <= 900; h += 66) {
        snprintf(m, sizeof m, "%ux%u", ((unsigned)(h * aspect) + 32) / 64 * 64, h);
        if (pt_boot_mode(m)) {
            setenv("PT_EDID_MODE", m, 1);
            return;
        }
    }
}
static void read_env(NSString *path) {
    NSString *text = [NSString stringWithContentsOfFile:path encoding:NSUTF8StringEncoding error:nil];
    for (NSString *line in [text componentsSeparatedByCharactersInSet:NSCharacterSet.newlineCharacterSet]) {
        NSString *l = [line stringByTrimmingCharactersInSet:NSCharacterSet.whitespaceCharacterSet];
        NSRange eq = [l rangeOfString:@"="];
        if (l.length && ![l hasPrefix:@"#"] && eq.location != NSNotFound && eq.location)
            setenv([l substringToIndex:eq.location].UTF8String, [l substringFromIndex:eq.location + 1].UTF8String, 1);
    }
}
static BOOL jit_on(void);
#if !TARGET_OS_SIMULATOR
int pt_jit_debugged(void); /* epicycle/jit.c */
#endif
#if !TARGET_OS_SIMULATOR
int pt_jit_txm(void), pt_jit_traced(void); /* epicycle/jit.c */
#endif
/* JIT on: a debugger attached once (CS_DEBUGGED); on a TXM phone it must still be attached, running universal.js,
 * to prepare the code memory when the machine starts. */
static BOOL jit_on(void) {
    if (getenv("PT_IOS_NO_JIT") && atoi(getenv("PT_IOS_NO_JIT")))
        return NO;
#if TARGET_OS_SIMULATOR
    return YES; /* the Simulator runs the app as a Mac process */
#else
    return pt_jit_debugged() && (!pt_jit_txm() || pt_jit_traced());
#endif
}
/* StikDebug attached and let go without its script, on a TXM phone: JIT looks on but cannot be used. */
static BOOL jit_without_script(void) {
#if TARGET_OS_SIMULATOR
    return NO;
#else
    return pt_jit_debugged() && pt_jit_txm() && !pt_jit_traced();
#endif
}
/* StikDebug's URL (HomeView.handleExternalURL): enable JIT for this app with universal.js, which it would not pick
 * by itself (it runs a script only for an app it knows by name, or one assigned in its app list). The bundle ID is
 * the one the sideloading tool gave, as installed. */
static void ask_stikdebug_then(UIViewController *vc, void (^failed)(void));
static void ask_stikdebug(UIViewController *vc) {
    ask_stikdebug_then(vc, nil);
}
static void ask_stikdebug_then(UIViewController *vc, void (^failed)(void)) {
    NSURLComponents *c = [NSURLComponents componentsWithString:@"stikdebug://enable-jit"];
    c.queryItems = @[
        [NSURLQueryItem queryItemWithName:@"bundle-id" value:NSBundle.mainBundle.bundleIdentifier],
        [NSURLQueryItem queryItemWithName:@"script-name" value:@"universal.js"]
    ];
    fprintf(stderr, "ptolemy (iOS): asking StikDebug: %s\n", c.URL.absoluteString.UTF8String);
    [UIApplication.sharedApplication openURL:c.URL
                                     options:@{}
                           completionHandler:^(BOOL ok) {
                               if (ok || !vc)
                                   return;
                               if (failed) {
                                   failed();
                                   return;
                               }
                               UIAlertController *a = [UIAlertController
                                   alertControllerWithTitle:@"StikDebug didn't open"
                                                    message:@"Install StikDebug and pair it (LocalDevVPN on), then try again."
                                             preferredStyle:UIAlertControllerStyleAlert];
                               [a addAction:[UIAlertAction actionWithTitle:@"OK" style:UIAlertActionStyleDefault handler:nil]];
                               [vc presentViewController:a animated:YES completion:nil];
                           }];
}
static NSString *const no_script_text =
    @"StikDebug attached without its script. On this phone (TXM) it must run universal.js for Ptolemy: tap here (Enable "
    @"JIT with StikDebug) and Ptolemy asks StikDebug for it.";
/* JIT comes from a debugger attaching (StikDebug): until then the engine cannot run, so wait for it. */
static void wait_for_jit(void) {
    if (jit_on())
        return;
    fprintf(stderr, "ptolemy (iOS): waiting for JIT (StikDebug)\n");
    __block UIAlertController *a = nil;
    dispatch_async(dispatch_get_main_queue(), ^{
        a = [UIAlertController
            alertControllerWithTitle:@"Waiting for JIT"
                             message:jit_without_script() ? no_script_text
                                                       : @"Open StikDebug and enable JIT for Ptolemy. On iOS 26 with TXM, choose the "
                                                         @"script universal.js. The machine starts once JIT is on."
                      preferredStyle:UIAlertControllerStyleAlert];
        [controller presentViewController:a animated:YES completion:nil];
    });
    while (!jit_on())
        usleep(250000);
    fprintf(stderr, "ptolemy (iOS): JIT is on\n");
    dispatch_sync(dispatch_get_main_queue(), ^{
        [a dismissViewControllerAnimated:NO completion:nil];
    });
}
static void *engine(void *arg) {
    PTMachine *m = (__bridge_transfer PTMachine *)arg;
    if (!m.runWithoutJIT)
        wait_for_jit();
    NSMutableArray<NSString *> *args = [NSMutableArray arrayWithObject:@"ptolemy-engine"];
    NSString *given = [NSString stringWithContentsOfFile:[m.dir stringByAppendingPathComponent:@"ptolemy-args.txt"]
                                                encoding:NSUTF8StringEncoding
                                                   error:nil];
    NSString *problem = nil;
    if (given) {
        for (NSString *line in [given componentsSeparatedByCharactersInSet:NSCharacterSet.newlineCharacterSet]) {
            NSString *l = [line stringByTrimmingCharactersInSet:NSCharacterSet.whitespaceCharacterSet];
            if (l.length && ![l hasPrefix:@"#"])
                [args addObject:l];
        }
    } else {
        NSString *rom = [NSBundle.mainBundle pathForResource:@"openbios-ppc" ofType:nil];
        NSString *disk = m.disk, *cd = m.cd;
        if (!rom)
            problem = @"The app has no firmware (openbios-ppc): build it with PT_IOS_ROM set.";
        else if (!disk)
            problem = [NSString stringWithFormat:@"%@ has no disk (.sparsebundle in its folder).", m.name];
        else {
            [args addObjectsFromArray:@[
                @"--rom", rom, @"--radeon-fast", @"--disk", disk, @"--ram-mb",
                @(getenv("PT_IOS_RAM_MB") ?: [NSString stringWithFormat:@"%d", m.ramMB].UTF8String), @"--audio",
                @"--nvram", [m.dir stringByAppendingPathComponent:@"nvram.bin"], @"--of", @"auto-boot?=true",
                @"--window", @"--seconds", @"0", @"--cpu", m.cpu, @"--vram-mb", [NSString stringWithFormat:@"%d", m.vramMB]
            ]];
            /* as the desktop's InstallCore.arguments: the 9000 as 1002:4966, the 7500 as 1002:5157 */
            if ([m.gpu isEqualToString:@"9000"])
                [args addObjectsFromArray:@[ @"--radeon-id", @"4966" ]];
            else if ([m.gpu isEqualToString:@"7500"])
                [args addObjectsFromArray:@[ @"--radeon-id", @"5157" ]];
            if (m.runWithoutJIT) /* no JIT: every instruction interpreted */
                [args addObject:@"--interpreter"];
            if (m.network) /* the user-mode network: the phone's own connection, NAT */
                [args addObject:@"--network-user"];
            if (m.network && [m.nic isEqualToString:@"gmac"])
                [args addObject:@"--network-gmac"];
            if (cd)
                [args addObjectsFromArray:@[ @"--cd", cd ]];
            if (cd && m.bootCD)
                [args addObject:@"--boot-cd"];
        }
    }
    if (problem) {
        dispatch_async(dispatch_get_main_queue(), ^{
            [controller say:problem];
        });
        return NULL;
    }
    fprintf(stderr, "ptolemy (iOS): machine %s:", m.name.UTF8String);
    for (NSString *a in args)
        fprintf(stderr, " %s", a.UTF8String);
    fprintf(stderr, "\n");
    int argc = (int)args.count;
    char **argv = calloc((size_t)argc + 1, sizeof *argv);
    for (int i = 0; i < argc; i++)
        argv[i] = strdup(args[i].UTF8String);
    int rc = pt_firmware_main(argc, argv);
    fprintf(stderr, "ptolemy (iOS): the machine stopped, code %d\n", rc);
    fflush(stderr);
    dispatch_async(dispatch_get_main_queue(), ^{
        NSString *why = rc == PT_EXIT_RESTART ? @"The machine restarts: open Ptolemy again to continue."
                        : rc == 0              ? @"Mac OS X has shut down."
                                              : [NSString stringWithFormat:@"The machine stopped (code %d). "
                                                                           @"session.log in Ptolemy's folder has the details.",
                                                                           rc];
        UIAlertController *a = [UIAlertController alertControllerWithTitle:@"Ptolemy"
                                                                   message:why
                                                            preferredStyle:UIAlertControllerStyleAlert];
        [a addAction:[UIAlertAction actionWithTitle:@"Quit"
                                              style:UIAlertActionStyleDefault
                                            handler:^(UIAlertAction *x) {
                                                (void)x;
                                                exit(0); /* firmware.c's state is one machine per process */
                                            }]];
        [controller presentViewController:a animated:YES completion:nil];
    });
    return NULL;
}
/* One machine per process (firmware.c's state): the library gives way to the machine's window for good. */
static void launch(PTMachine *m) {
    running = m;
    run_without_jit = m.runWithoutJIT;
    chdir(NSTemporaryDirectory().fileSystemRepresentation); /* the Tools socket is ./.ptolemy-agent/window.PID */
    setenv("PT_AGENT_HOME", ".", 1);
    read_env([m.dir stringByAppendingPathComponent:@"ptolemy-env.txt"]);
    if (![m.screenSize isEqualToString:@"auto"] && pt_boot_mode(m.screenSize.UTF8String))
        setenv("PT_EDID_MODE", m.screenSize.UTF8String, 1);
    atomic_store(&scale_mode, scaling_index(m.scaling));
    atomic_store(&pointer_mode, [m.touch isEqualToString:@"trackpad"] ? 1 : 0);
    choose_mode(big_screen(main_window.rootViewController.view), m.skin->aspect);
    controller = [PTViewController new];
    [controller loadViewIfNeeded];
    NSString *badge = m.badgePath;
    controller.lid.badge = badge ? [UIImage imageWithContentsOfFile:badge] : nil;
    controller.lid.label = m.lidLabel;
    controller.lid.defaultLabel = !m.settings[@"lid-label"];
    controller.lid.skin = m.skin;
    controller.deck.skin = m.skin;
    NSString *place = m.settings[@"lid-screen"];
    if (place.length) {
        CGRect f = CGRectFromString(place);
        if (f.size.width > 0.05 && f.size.height > 0.05)
            controller.customScreen = f;
    }
    controller.touchChanged = ^(int mode) {
        m.settings[@"touch"] = mode ? @"trackpad" : @"touchscreen";
        [m save];
    };
    controller.screenChanged = ^(CGRect f) {
        if (CGRectIsNull(f))
            [m.settings removeObjectForKey:@"lid-screen"];
        else
            m.settings[@"lid-screen"] = NSStringFromCGRect(f);
        [m save];
    };
    [UIView transitionWithView:main_window
                      duration:0.3
                       options:UIViewAnimationOptionTransitionCrossDissolve
                    animations:^{
                        main_window.rootViewController = controller;
                    }
                    completion:nil];
    pthread_t t;
    pthread_attr_t attr;
    pthread_attr_init(&attr);
    pthread_attr_setstacksize(&attr, 8u << 20);
    pthread_create(&t, &attr, engine, (__bridge_retained void *)m);
    pthread_attr_destroy(&attr);
    pthread_detach(t);
}

// --- the library: machines, a new machine, discs -------------------------------------------------------------------
/* A machine's settings, as the desktop's Settings: name, disc, processor and memory, graphics, network; a new machine
 * (machine nil) also its disk's size. */
@interface PTMachineEditController : UITableViewController
@property(nonatomic, strong) PTMachine *machine;
@property(nonatomic, copy) void (^done)(void);
@end
@implementation PTMachineEditController {
    NSMutableArray<NSDictionary *> *_sections; /* title, footer, cells */
    UITextField *_name;
    UISegmentedControl *_size, *_ram, *_vram;
    UISwitch *_bootCD, *_network, *_jit;
    UIButton *_disc, *_cpuButton, *_gpuButton, *_nicButton, *_sizeButton, *_scalingButton, *_touchButton;
    NSString *_chosenDisc, *_cpu, *_gpu, *_nic, *_screenSize, *_scaling, *_touch;
    UITableViewCell *_deleteCell;
    UITextField *_lidLabel;
    UIButton *_badgeButton;
    NSString *_badge, *_skin;
    UIButton *_skinButton;
}
- (instancetype)init {
    return [super initWithStyle:UITableViewStyleInsetGrouped];
}
- (UITableViewCell *)row:(NSString *)title control:(UIView *)v {
    UITableViewCell *c = [[UITableViewCell alloc] initWithStyle:UITableViewCellStyleDefault reuseIdentifier:nil];
    c.selectionStyle = UITableViewCellSelectionStyleNone;
    c.textLabel.text = title;
    v.translatesAutoresizingMaskIntoConstraints = NO;
    [c.contentView addSubview:v];
    UILayoutGuide *m = c.contentView.layoutMarginsGuide;
    NSMutableArray *k = [NSMutableArray arrayWithArray:@[
        [v.trailingAnchor constraintEqualToAnchor:m.trailingAnchor],
        [v.centerYAnchor constraintEqualToAnchor:c.contentView.centerYAnchor],
        [c.contentView.heightAnchor constraintGreaterThanOrEqualToConstant:48],
    ]];
    if (!title)
        [k addObject:[v.leadingAnchor constraintEqualToAnchor:m.leadingAnchor]];
    else if (![v isKindOfClass:[UISwitch class]])
        [k addObject:[v.leadingAnchor constraintGreaterThanOrEqualToAnchor:m.leadingAnchor constant:130]];
    [NSLayoutConstraint activateConstraints:k];
    return c;
}
/* A pop-up button of (key, name) choices; set is told the key chosen. */
- (UIButton *)popup:(NSArray<NSArray<NSString *> *> *)choices current:(NSString *)current set:(void (^)(NSString *))set {
    UIButton *b = [UIButton buttonWithType:UIButtonTypeSystem];
    b.showsMenuAsPrimaryAction = YES;
    b.contentHorizontalAlignment = UIControlContentHorizontalAlignmentTrailing;
    b.titleLabel.adjustsFontSizeToFitWidth = YES;
    __weak UIButton *wb = b;
    __block void (^build)(NSString *) = nil;
    void (^make)(NSString *) = ^(NSString *cur) {
        NSMutableArray *items = [NSMutableArray new];
        for (NSArray<NSString *> *c in choices) {
            UIAction *x = [UIAction actionWithTitle:c[1]
                                              image:nil
                                         identifier:nil
                                            handler:^(UIAction *a) {
                                                (void)a;
                                                set(c[0]);
                                                build(c[0]);
                                            }];
            x.state = [c[0] isEqualToString:cur] ? UIMenuElementStateOn : UIMenuElementStateOff;
            [items addObject:x];
        }
        wb.menu = [UIMenu menuWithChildren:items];
        [wb setTitle:choice_name(choices, cur) forState:UIControlStateNormal];
    };
    build = make;
    make(current);
    return b;
}
- (void)viewDidLoad {
    [super viewDidLoad];
    PTMachine *m = self.machine;
    self.title = m ? m.name : @"New Machine";
    self.navigationItem.leftBarButtonItem = [[UIBarButtonItem alloc] initWithBarButtonSystemItem:UIBarButtonSystemItemCancel
                                                                                          target:self
                                                                                          action:@selector(cancel)];
    self.navigationItem.rightBarButtonItem = [[UIBarButtonItem alloc] initWithTitle:m ? @"Save" : @"Create"
                                                                              style:UIBarButtonItemStyleDone
                                                                             target:self
                                                                             action:@selector(save)];
    _name = [UITextField new];
    _name.placeholder = @"Tiger";
    _name.text = m ? m.name : @"Tiger";
    _name.clearButtonMode = UITextFieldViewModeWhileEditing;
    _name.autocorrectionType = UITextAutocorrectionTypeNo;
    _size = [[UISegmentedControl alloc] initWithItems:@[ @"10 GB", @"20 GB", @"40 GB", @"80 GB" ]];
    _size.selectedSegmentIndex = 1;
    _ram = [[UISegmentedControl alloc] initWithItems:@[ @"512 MB", @"1 GB", @"1.5 GB", @"2 GB" ]];
    NSUInteger ri = [@[ @512, @1024, @1536, @2048 ] indexOfObject:@(m ? m.ramMB : 2048)];
    _ram.selectedSegmentIndex = ri == NSNotFound ? 3 : (NSInteger)ri;
    _vram = [[UISegmentedControl alloc] initWithItems:@[ @"128 MB", @"256 MB" ]];
    _vram.selectedSegmentIndex = m && m.vramMB == 256 ? 1 : 0;
    _bootCD = [UISwitch new];
    _bootCD.on = m ? m.bootCD : YES;
    _network = [UISwitch new];
    _network.on = m ? m.network : YES;
    _jit = [UISwitch new];
    _jit.on = m ? m.useJIT : YES;
    _chosenDisc = m ? m.settings[@"cd"] : discs().firstObject;
    _cpu = m ? m.cpu : @"7447a";
    _gpu = m ? m.gpu : @"9700";
    _nic = m ? m.nic : @"rtl";
    __weak PTMachineEditController *weak = self;
    _cpuButton = [self popup:cpu_choices() current:_cpu set:^(NSString *k) {
        PTMachineEditController *s2 = weak;
        if (s2)
            s2->_cpu = k;
    }];
    _gpuButton = [self popup:gpu_choices() current:_gpu set:^(NSString *k) {
        PTMachineEditController *s2 = weak;
        if (s2) {
            s2->_gpu = k;
            [s2 updateVRAM];
        }
    }];
    _screenSize = m ? m.screenSize : @"auto";
    _scaling = m ? m.scaling : @"fit";
    _sizeButton = [self popup:size_choices() current:_screenSize set:^(NSString *k) {
        PTMachineEditController *s2 = weak;
        if (s2)
            s2->_screenSize = k;
    }];
    _scalingButton = [self popup:scaling_choices() current:_scaling set:^(NSString *k) {
        PTMachineEditController *s2 = weak;
        if (s2)
            s2->_scaling = k;
    }];
    _touch = m ? m.touch : @"touchscreen";
    _touchButton = [self popup:touch_choices() current:_touch set:^(NSString *k) {
        PTMachineEditController *s2 = weak;
        if (s2)
            s2->_touch = k;
    }];
    _nicButton = [self popup:nic_choices() current:_nic set:^(NSString *k) {
        PTMachineEditController *s2 = weak;
        if (s2)
            s2->_nic = k;
    }];
    _disc = [UIButton buttonWithType:UIButtonTypeSystem];
    _disc.showsMenuAsPrimaryAction = YES;
    _disc.contentHorizontalAlignment = UIControlContentHorizontalAlignmentTrailing;
    _disc.titleLabel.adjustsFontSizeToFitWidth = YES;
    [self updateDisc];
    [self updateVRAM];
    _lidLabel = [UITextField new];
    _lidLabel.placeholder = m ? @"None" : @"The machine's name";
    _lidLabel.text = m ? m.lidLabel : nil;
    _lidLabel.clearButtonMode = UITextFieldViewModeWhileEditing;
    _lidLabel.autocorrectionType = UITextAutocorrectionTypeNo;
    _lidLabel.textAlignment = NSTextAlignmentRight;
    _badgeButton = [UIButton buttonWithType:UIButtonTypeSystem];
    _badgeButton.showsMenuAsPrimaryAction = YES;
    _badgeButton.contentHorizontalAlignment = UIControlContentHorizontalAlignmentTrailing;
    _badge = m ? m.settings[@"badge"] : nil;
    if (_badge && ![badge_names() containsObject:_badge])
        _badge = nil;
    [self updateBadge];
    _skin = m ? @(m.skin->key) : @(skins[0].key);
    NSMutableArray *skinChoices = [NSMutableArray new];
    for (size_t i = 0; i < sizeof skins / sizeof *skins; i++)
        [skinChoices addObject:@[ @(skins[i].key), @(skins[i].name) ]];
    _skinButton = [self popup:skinChoices current:_skin set:^(NSString *k) {
        PTMachineEditController *s2 = weak;
        if (s2)
            s2->_skin = k;
    }];
    _deleteCell = [[UITableViewCell alloc] initWithStyle:UITableViewCellStyleDefault reuseIdentifier:nil];
    _deleteCell.textLabel.text = @"Delete Machine…";
    _deleteCell.textLabel.textColor = UIColor.systemRedColor;
    _sections = [NSMutableArray new];
    [_sections addObject:@{@"title" : @"Name", @"cells" : @[ [self row:nil control:_name] ]}];
    if (!m)
        [_sections addObject:@{
            @"title" : @"Disk",
            @"footer" : @"A blank disk: it takes space only as Mac OS X writes to it. Erase it with Disk Utility in the "
                        @"installer (Utilities or Installer menu > Disk Utility), as Mac OS Extended (Journaled).",
            @"cells" : @[ [self row:nil control:_size] ]
        }];
    [_sections addObject:@{
        @"title" : @"Disc",
        @"footer" : @"Discs are the .iso, .cdr and .toast files in Ptolemy's folder (Files: On My iPhone > Ptolemy). "
                    @"A running machine changes discs from its toolbar menu.",
        @"cells" : @[ [self row:@"Disc" control:_disc], [self row:@"Start from Disc" control:_bootCD] ]
    }];
    [_sections addObject:@{
        @"title" : @"Processor and Memory",
        @"footer" : @"Tiger runs on the G3 750, the G4 7400 and the G4 7447A; Panther and Mac OS 9 want the 7400 or the "
                    @"7455. One processor: without the hypervisor there is no Dual G4. With JIT off the machine always "
                    @"runs in the interpreter, much slower; with it on, a start without JIT warns and offers the "
                    @"interpreter.",
        @"cells" : @[ [self row:@"Processor" control:_cpuButton], [self row:@"JIT" control:_jit], [self row:nil control:_ram] ]
    }];
    [_sections addObject:@{
        @"title" : @"Graphics",
        @"footer" : @"The Radeon 9700 has the complete 3D path (Quartz Extreme, Core Image). Jaguar has a driver only for "
                    @"the 9000; Mac OS X 10.0 and 10.1 only for the 7500 (64 MB).",
        @"cells" : @[
            [self row:@"Card" control:_gpuButton], [self row:@"Video Memory" control:_vram],
            [self row:@"Screen Size" control:_sizeButton], [self row:@"Scaling" control:_scalingButton],
            [self row:@"Touch" control:_touchButton]
        ]
    }];
    [_sections addObject:@{
        @"title" : @"Network",
        @"footer" : @"The machine shares the phone's connection (Wi-Fi or cellular) through its own NAT: the web, mail "
                    @"and downloads work, but other computers can't reach the machine. Jaguar, Mac OS X 10.0/10.1 and "
                    @"Mac OS 9 have no driver for the Realtek card: choose Apple GMAC for them.",
        @"cells" : @[ [self row:@"Internet" control:_network], [self row:@"Adapter" control:_nicButton] ]
    }];
    [_sections addObject:@{
        @"title" : @"Laptop Look",
        @"footer" : @"On the big screen, the laptop button shows the machine as a laptop in this skin. Under its screen: "
                    @"the badge picture, scaled to fit, or else the label (empty for none). Badges are the pictures in "
                    @"Ptolemy's Badges folder; Import adds one.",
        @"cells" : @[
            [self row:@"Skin" control:_skinButton], [self row:@"Badge" control:_badgeButton],
            [self row:@"Label" control:_lidLabel]
        ]
    }];
    if (m)
        [_sections addObject:@{@"cells" : @[ _deleteCell ]}];
}
- (void)updateBadge {
    [_badgeButton setTitle:_badge ? _badge.stringByDeletingPathExtension : @"None" forState:UIControlStateNormal];
    __weak PTMachineEditController *weak = self;
    UIAction *none = [UIAction actionWithTitle:@"None"
                                         image:nil
                                    identifier:nil
                                       handler:^(UIAction *a) {
                                           (void)a;
                                           PTMachineEditController *s2 = weak;
                                           if (!s2)
                                               return;
                                           s2->_badge = nil;
                                           [s2 updateBadge];
                                       }];
    none.state = _badge ? UIMenuElementStateOff : UIMenuElementStateOn;
    NSMutableArray *items = [NSMutableArray arrayWithObject:none];
    for (NSString *n in badge_names()) {
        UIImage *full = [UIImage imageWithContentsOfFile:[badges_dir() stringByAppendingPathComponent:n]];
        UIImage *thumb = [full imageByPreparingThumbnailOfSize:CGSizeMake(48, 48)];
        UIAction *x = [UIAction actionWithTitle:n.stringByDeletingPathExtension
                                          image:thumb
                                     identifier:nil
                                        handler:^(UIAction *a) {
                                            (void)a;
                                            PTMachineEditController *s2 = weak;
                                            if (!s2)
                                                return;
                                            s2->_badge = n;
                                            [s2 updateBadge];
                                        }];
        x.state = [_badge isEqualToString:n] ? UIMenuElementStateOn : UIMenuElementStateOff;
        [items addObject:x];
    }
    [items addObject:[UIMenu menuWithTitle:@""
                                     image:nil
                                identifier:nil
                                   options:UIMenuOptionsDisplayInline
                                  children:@[ [UIAction actionWithTitle:@"Import Picture\u2026"
                                                                  image:[UIImage systemImageNamed:@"photo.badge.plus"]
                                                             identifier:nil
                                                                handler:^(UIAction *a) {
                                                                    (void)a;
                                                                    [weak importBadge];
                                                                }] ]]];
    _badgeButton.menu = [UIMenu menuWithChildren:items];
}
/* A picture from Files into Badges/, under its own name (made unique), and chosen. */
- (void)importBadge {
    __weak PTMachineEditController *weak = self;
    pick(self, @[ UTTypeImage ], NO, ^(NSArray<NSURL *> *urls) {
        PTMachineEditController *s2 = weak;
        NSURL *u = urls.firstObject;
        if (!s2 || !u)
            return;
        NSFileManager *fm = NSFileManager.defaultManager;
        [fm createDirectoryAtPath:badges_dir() withIntermediateDirectories:YES attributes:nil error:nil];
        NSString *base = u.lastPathComponent.stringByDeletingPathExtension, *ext = u.pathExtension.lowercaseString;
        if (![@[ @"png", @"jpg", @"jpeg", @"heic", @"gif", @"tif", @"tiff" ] containsObject:ext])
            ext = @"png";
        NSString *name = [base stringByAppendingPathExtension:ext];
        for (int i = 2; [fm fileExistsAtPath:[badges_dir() stringByAppendingPathComponent:name]]; i++)
            name = [[NSString stringWithFormat:@"%@ %d", base, i] stringByAppendingPathExtension:ext];
        NSString *dest = [badges_dir() stringByAppendingPathComponent:name];
        if ([ext isEqualToString:u.pathExtension.lowercaseString])
            [fm moveItemAtURL:u toURL:[NSURL fileURLWithPath:dest] error:nil];
        else { /* some other picture: as PNG */
            UIImage *img = [UIImage imageWithContentsOfFile:u.path];
            [UIImagePNGRepresentation(img) writeToFile:dest atomically:YES];
            [fm removeItemAtURL:u error:nil];
        }
        if ([fm fileExistsAtPath:dest])
            s2->_badge = name;
        [s2 updateBadge];
    });
}
- (void)updateVRAM {
    BOOL fixed = [_gpu isEqualToString:@"7500"]; /* 64 MB at most */
    _vram.enabled = !fixed;
    _vram.alpha = fixed ? 0.4 : 1;
}
- (void)updateDisc {
    [_disc setTitle:_chosenDisc ?: @"None" forState:UIControlStateNormal];
    NSMutableArray *items = [NSMutableArray new];
    __weak PTMachineEditController *weak = self;
    UIAction *none = [UIAction actionWithTitle:@"None"
                                         image:nil
                                    identifier:nil
                                       handler:^(UIAction *a) {
                                           (void)a;
                                           [weak chooseDisc:nil];
                                       }];
    none.state = _chosenDisc ? UIMenuElementStateOff : UIMenuElementStateOn;
    [items addObject:none];
    for (NSString *d in discs()) {
        UIAction *x = [UIAction actionWithTitle:d
                                          image:[UIImage systemImageNamed:@"opticaldisc"]
                                     identifier:nil
                                        handler:^(UIAction *a) {
                                            (void)a;
                                            [weak chooseDisc:d];
                                        }];
        x.state = [_chosenDisc isEqualToString:d] ? UIMenuElementStateOn : UIMenuElementStateOff;
        [items addObject:x];
    }
    [items addObject:[UIAction actionWithTitle:@"Import from Files…"
                                         image:[UIImage systemImageNamed:@"folder"]
                                    identifier:nil
                                       handler:^(UIAction *a) {
                                           (void)a;
                                           PTMachineEditController *s2 = weak;
                                           if (!s2)
                                               return;
                                           pick(s2, disc_types(), NO, ^(NSArray<NSURL *> *urls) {
                                               NSString *n = import_discs(urls).firstObject;
                                               if (n)
                                                   [weak chooseDisc:n];
                                           });
                                       }]];
    _disc.menu = [UIMenu menuWithChildren:items];
}
- (void)chooseDisc:(NSString *)d {
    _chosenDisc = d;
    if (d)
        _bootCD.on = YES;
    [self updateDisc];
}
- (NSInteger)numberOfSectionsInTableView:(UITableView *)tv {
    (void)tv;
    return (NSInteger)_sections.count;
}
- (NSInteger)tableView:(UITableView *)tv numberOfRowsInSection:(NSInteger)s {
    (void)tv;
    return (NSInteger)[_sections[(NSUInteger)s][@"cells"] count];
}
- (NSString *)tableView:(UITableView *)tv titleForHeaderInSection:(NSInteger)s {
    (void)tv;
    return _sections[(NSUInteger)s][@"title"];
}
- (NSString *)tableView:(UITableView *)tv titleForFooterInSection:(NSInteger)s {
    (void)tv;
    return _sections[(NSUInteger)s][@"footer"];
}
- (UITableViewCell *)tableView:(UITableView *)tv cellForRowAtIndexPath:(NSIndexPath *)ip {
    (void)tv;
    return _sections[(NSUInteger)ip.section][@"cells"][(NSUInteger)ip.row];
}
- (void)tableView:(UITableView *)tv didSelectRowAtIndexPath:(NSIndexPath *)ip {
    [tv deselectRowAtIndexPath:ip animated:YES];
    if ([tv cellForRowAtIndexPath:ip] != _deleteCell)
        return;
    PTMachine *m = self.machine;
    UIAlertController *a = [UIAlertController
        alertControllerWithTitle:[NSString stringWithFormat:@"Delete %@?", m.name]
                         message:@"Its disk and everything on it are deleted for good. Discs stay."
                  preferredStyle:UIAlertControllerStyleAlert];
    [a addAction:[UIAlertAction actionWithTitle:@"Cancel" style:UIAlertActionStyleCancel handler:nil]];
    [a addAction:[UIAlertAction actionWithTitle:@"Delete"
                                          style:UIAlertActionStyleDestructive
                                        handler:^(UIAlertAction *x) {
                                            (void)x;
                                            [NSFileManager.defaultManager removeItemAtPath:m.dir error:nil];
                                            void (^done)(void) = self.done;
                                            [self dismissViewControllerAnimated:YES completion:done];
                                        }]];
    [self presentViewController:a animated:YES completion:nil];
}
- (void)cancel {
    [self dismissViewControllerAnimated:YES completion:nil];
}
- (void)fail:(NSError *)e {
    tell(self, self.machine ? @"Can't save the machine" : @"Can't make the machine", e.localizedDescription);
}
- (void)save {
    NSString *name = [_name.text stringByTrimmingCharactersInSet:NSCharacterSet.whitespaceCharacterSet];
    name = [[name componentsSeparatedByCharactersInSet:[NSCharacterSet characterSetWithCharactersInString:@"/:"]]
        componentsJoinedByString:@"-"];
    if (!name.length || [name hasPrefix:@"."])
        name = self.machine ? self.machine.name : @"Tiger";
    NSString *dir = [machines_dir() stringByAppendingPathComponent:name];
    NSFileManager *fm = NSFileManager.defaultManager;
    NSError *e = nil;
    PTMachine *m = self.machine;
    if (!m || ![name isEqualToString:m.name])
        for (int i = 2; [fm fileExistsAtPath:dir]; i++)
            dir = [machines_dir() stringByAppendingPathComponent:[NSString stringWithFormat:@"%@ %d", name, i]];
    if (!m) {
        static const uint64_t gb[] = {10, 20, 40, 80};
        if (![fm createDirectoryAtPath:dir withIntermediateDirectories:YES attributes:nil error:&e] ||
            !make_sparsebundle([dir stringByAppendingPathComponent:@"Disk.sparsebundle"],
                               gb[_size.selectedSegmentIndex] * 1000000000ull / 512 * 512, &e)) {
            [self fail:e];
            return;
        }
        m = [[PTMachine alloc] initWithDir:dir];
    } else if (![dir isEqualToString:m.dir]) {
        if (![fm moveItemAtPath:m.dir toPath:dir error:&e]) {
            [self fail:e];
            return;
        }
        m.dir = dir;
    }
    static const int mb[] = {512, 1024, 1536, 2048};
    m.settings[@"ram-mb"] = @(mb[_ram.selectedSegmentIndex]);
    if (_chosenDisc)
        m.settings[@"cd"] = _chosenDisc;
    else
        [m.settings removeObjectForKey:@"cd"];
    m.settings[@"boot-cd"] = @(_bootCD.on);
    m.settings[@"cpu"] = _cpu;
    m.settings[@"gpu"] = _gpu;
    m.settings[@"vram-mb"] = _vram.selectedSegmentIndex ? @256 : @128;
    m.settings[@"network"] = @(_network.on);
    m.settings[@"nic"] = _nic;
    m.settings[@"jit"] = @(_jit.on);
    m.settings[@"screen-size"] = _screenSize;
    m.settings[@"scaling"] = _scaling;
    m.settings[@"touch"] = _touch;
    NSString *label = [_lidLabel.text stringByTrimmingCharactersInSet:NSCharacterSet.whitespaceCharacterSet] ?: @"";
    if ([label isEqualToString:m.name] || (!self.machine && !label.length))
        [m.settings removeObjectForKey:@"lid-label"]; /* follows the name */
    else
        m.settings[@"lid-label"] = label;
    if (_badge)
        m.settings[@"badge"] = _badge;
    else
        [m.settings removeObjectForKey:@"badge"];
    m.settings[@"skin"] = _skin;
    [m save];
    void (^done)(void) = self.done;
    [self dismissViewControllerAnimated:YES completion:done];
}
@end

@interface PTLibraryController : UITableViewController <UIDocumentPickerDelegate>
@end
@implementation PTLibraryController {
    NSArray<PTMachine *> *_machines;
    NSTimer *_jitTimer;
    BOOL _jit;
}
- (instancetype)init {
    return [super initWithStyle:UITableViewStyleInsetGrouped];
}
- (void)viewDidLoad {
    [super viewDidLoad];
    self.title = @"Ptolemy";
    self.navigationController.navigationBar.prefersLargeTitles = YES;
    self.navigationItem.rightBarButtonItem = [[UIBarButtonItem alloc] initWithBarButtonSystemItem:UIBarButtonSystemItemAdd
                                                                                           target:self
                                                                                           action:@selector(newMachine)];
    self.navigationItem.leftBarButtonItem = [[UIBarButtonItem alloc] initWithImage:[UIImage systemImageNamed:@"opticaldisc"]
                                                                            style:UIBarButtonItemStylePlain
                                                                           target:self
                                                                           action:@selector(importDisc)];
    _jit = jit_on();
    _jitTimer = [NSTimer scheduledTimerWithTimeInterval:1
                                                repeats:YES
                                                  block:^(NSTimer *t) {
                                                      (void)t;
                                                      BOOL now = jit_on();
                                                      if (now != self->_jit) {
                                                          self->_jit = now;
                                                          if (now)
                                                              [self startPending];
                                                          [self.tableView reloadSections:[NSIndexSet indexSetWithIndex:0]
                                                                        withRowAnimation:UITableViewRowAnimationFade];
                                                      }
                                                  }];
    [self reload];
}
- (void)viewWillAppear:(BOOL)animated {
    [super viewWillAppear:animated];
    [self reload];
}
- (void)reload {
    _machines = [PTMachine all];
    [self.tableView reloadData];
}
- (void)edit:(PTMachine *)m {
    PTMachineEditController *n = [PTMachineEditController new];
    n.machine = m;
    __weak PTLibraryController *weak = self;
    n.done = ^{
        [weak reload];
    };
    [self presentViewController:[[UINavigationController alloc] initWithRootViewController:n] animated:YES completion:nil];
}
- (void)newMachine {
    [self edit:nil];
}
- (void)editButton:(UIButton *)b {
    if ((NSUInteger)b.tag < _machines.count)
        [self edit:_machines[(NSUInteger)b.tag]];
}
- (void)importDisc {
    UIDocumentPickerViewController *p =
        [[UIDocumentPickerViewController alloc] initForOpeningContentTypes:@[ UTTypeDiskImage, UTTypeData ] asCopy:YES];
    p.delegate = self;
    [self presentViewController:p animated:YES completion:nil];
}
- (void)documentPicker:(UIDocumentPickerViewController *)picker didPickDocumentsAtURLs:(NSArray<NSURL *> *)urls {
    (void)picker;
    for (NSURL *u in urls) {
        NSString *dest = [documents() stringByAppendingPathComponent:u.lastPathComponent];
        [NSFileManager.defaultManager removeItemAtPath:dest error:nil];
        [NSFileManager.defaultManager moveItemAtURL:u toURL:[NSURL fileURLWithPath:dest] error:nil];
    }
    [self reload];
}
- (NSInteger)numberOfSectionsInTableView:(UITableView *)tv {
    (void)tv;
    return 2;
}
- (NSInteger)tableView:(UITableView *)tv numberOfRowsInSection:(NSInteger)s {
    (void)tv;
    return s == 0 ? 1 : (NSInteger)MAX(_machines.count, 1);
}
- (NSString *)tableView:(UITableView *)tv titleForHeaderInSection:(NSInteger)s {
    (void)tv;
    return s == 1 ? @"Machines" : nil;
}
- (NSString *)tableView:(UITableView *)tv titleForFooterInSection:(NSInteger)s {
    (void)tv;
    NSString *build = [NSBundle.mainBundle objectForInfoDictionaryKey:@"CFBundleVersion"] ?: @"?";
    return s == 1 ? [NSString stringWithFormat:@"Tap a machine to start it, Edit for its disc, processor, graphics, memory "
                                               @"and network. Add discs with the disc button, or copy them into Ptolemy's "
                                               @"folder (Files: On My iPhone > Ptolemy).\n\nPtolemy build %@",
                                               build]
                  : nil;
}
- (UITableViewCell *)tableView:(UITableView *)tv cellForRowAtIndexPath:(NSIndexPath *)ip {
    (void)tv;
    UITableViewCell *c = [[UITableViewCell alloc] initWithStyle:UITableViewCellStyleSubtitle reuseIdentifier:nil];
    c.detailTextLabel.numberOfLines = 0;
    c.textLabel.numberOfLines = 0;
    if (ip.section == 0) {
        c.selectionStyle = UITableViewCellSelectionStyleNone;
#if TARGET_OS_SIMULATOR
        c.textLabel.text = @"Simulator";
        c.detailTextLabel.text = @"No JIT needed here.";
        c.imageView.image = [UIImage systemImageNamed:@"checkmark.circle.fill"];
        c.imageView.tintColor = UIColor.systemGreenColor;
#else
        c.textLabel.text = _jit ? @"JIT is on" : jit_without_script() ? @"JIT needs StikDebug's script" : @"JIT is off";
        c.detailTextLabel.text = _jit                  ? @"Machines run at full speed."
                                 : jit_without_script() ? no_script_text
                                      : @"Without JIT, machines run in the interpreter, much slower. Turn on "
                                        @"LocalDevVPN, then tap here: Ptolemy asks StikDebug to enable JIT with the "
                                        @"script universal.js. This updates by itself.";
        if (!_jit) {
            c.selectionStyle = UITableViewCellSelectionStyleDefault;
            c.accessoryType = UITableViewCellAccessoryDisclosureIndicator;
        }
        c.imageView.image = [UIImage systemImageNamed:_jit ? @"bolt.circle.fill" : @"exclamationmark.triangle.fill"];
        c.imageView.tintColor = _jit ? UIColor.systemGreenColor : UIColor.systemOrangeColor;
#endif
        return c;
    }
    if (!_machines.count) {
        c.textLabel.text = @"New Machine…";
        c.textLabel.textColor = c.tintColor;
        c.detailTextLabel.text = @"A blank disk and the install disc, to install Mac OS X.";
        c.imageView.image = [UIImage systemImageNamed:@"plus.circle"];
        return c;
    }
    PTMachine *m = _machines[(NSUInteger)ip.row];
    c.textLabel.text = m.name;
    c.detailTextLabel.text = m.summary;
    c.detailTextLabel.textColor = UIColor.secondaryLabelColor;
    c.imageView.image = [UIImage systemImageNamed:@"desktopcomputer"];
    UIButton *edit = [UIButton buttonWithType:UIButtonTypeSystem];
    [edit setTitle:@"Edit" forState:UIControlStateNormal];
    edit.titleLabel.font = [UIFont systemFontOfSize:17 weight:UIFontWeightMedium];
    edit.tag = ip.row;
    [edit addTarget:self action:@selector(editButton:) forControlEvents:UIControlEventTouchUpInside];
    [edit sizeToFit];
    edit.frame = CGRectInset(edit.frame, -8, -4);
    c.accessoryView = edit;
    return c;
}
- (UISwipeActionsConfiguration *)tableView:(UITableView *)tv trailingSwipeActionsConfigurationForRowAtIndexPath:(NSIndexPath *)ip {
    (void)tv;
    if (ip.section != 1 || !_machines.count)
        return nil;
    PTMachine *m = _machines[(NSUInteger)ip.row];
    __weak PTLibraryController *weak = self;
    UIContextualAction *edit = [UIContextualAction contextualActionWithStyle:UIContextualActionStyleNormal
                                                                       title:@"Edit"
                                                                     handler:^(UIContextualAction *a, UIView *v, void (^done)(BOOL)) {
                                                                         (void)a;
                                                                         (void)v;
                                                                         [weak edit:m];
                                                                         done(YES);
                                                                     }];
    edit.backgroundColor = UIColor.systemBlueColor;
    return [UISwipeActionsConfiguration configurationWithActions:@[ edit ]];
}
- (void)tableView:(UITableView *)tv didSelectRowAtIndexPath:(NSIndexPath *)ip {
    [tv deselectRowAtIndexPath:ip animated:YES];
#if !TARGET_OS_SIMULATOR
    if (ip.section == 0 && !_jit) {
        ask_stikdebug(self);
        return;
    }
#endif
    if (ip.section != 1)
        return;
    if (!_machines.count) {
        [self newMachine];
        return;
    }
    [self start:_machines[(NSUInteger)ip.row]];
}
/* JIT on: the machine as set (JIT, or the interpreter if its JIT is off). JIT off: a warning first, to start without
 * it (the interpreter, much slower) or, for a JIT machine, to start and wait for it. */
/* A machine waiting for JIT from StikDebug: started when JIT comes (StikDebug may open Ptolemy again), within 5
 * minutes. */
- (void)startPending {
    NSUserDefaults *d = NSUserDefaults.standardUserDefaults;
    NSString *name = [d stringForKey:@"PTPendingStart"];
    double at = [d doubleForKey:@"PTPendingStartTime"];
    if (!name || !jit_on() || controller)
        return;
    [d removeObjectForKey:@"PTPendingStart"];
    if (NSDate.date.timeIntervalSince1970 - at > 300)
        return;
    for (PTMachine *m in _machines)
        if ([m.name isEqualToString:name]) {
            fprintf(stderr, "ptolemy (iOS): JIT came: starting %s\n", name.UTF8String);
            m.runWithoutJIT = NO;
            launch(m);
            return;
        }
}
- (void)viewDidAppear:(BOOL)animated {
    [super viewDidAppear:animated];
    [self startPending];
    [self askAgainIfNoScript];
}
/* Opened from StikDebug's own Enable JIT: it runs a script only for apps it knows by name, so on a TXM phone it
 * attaches and lets go without universal.js. Ptolemy then asks it again itself, with the script (once a minute at
 * most, so the two never bounce). */
- (void)askAgainIfNoScript {
#if !TARGET_OS_SIMULATOR
    if (!jit_without_script() || controller)
        return;
    NSUserDefaults *d = NSUserDefaults.standardUserDefaults;
    double now = NSDate.date.timeIntervalSince1970;
    if (now - [d doubleForKey:@"PTAskedStikDebug"] < 60)
        return;
    [d setDouble:now forKey:@"PTAskedStikDebug"];
    fprintf(stderr, "ptolemy (iOS): StikDebug attached without universal.js: asking it again with the script\n");
    ask_stikdebug(self);
#endif
}
- (void)start:(PTMachine *)m {
    BOOL jit = jit_on();
    if (jit) {
        m.runWithoutJIT = !m.useJIT;
        launch(m);
        return;
    }
#if !TARGET_OS_SIMULATOR
    /* JIT off for a JIT machine: StikDebug is asked at once, with universal.js; the machine starts when JIT comes. The
     * warning only if StikDebug can't be opened. */
    if (m.useJIT && !(getenv("PT_IOS_NO_JIT") && atoi(getenv("PT_IOS_NO_JIT")))) {
        NSUserDefaults *d = NSUserDefaults.standardUserDefaults;
        [d setObject:m.name forKey:@"PTPendingStart"];
        [d setDouble:NSDate.date.timeIntervalSince1970 forKey:@"PTPendingStartTime"];
        __weak PTLibraryController *weak = self;
        ask_stikdebug_then(self, ^{
            [NSUserDefaults.standardUserDefaults removeObjectForKey:@"PTPendingStart"];
            [weak warnNoJIT:m];
        });
        return;
    }
#endif
    [self warnNoJIT:m];
}
- (void)warnNoJIT:(PTMachine *)m {
    UIAlertController *a = [UIAlertController
        alertControllerWithTitle:jit_without_script() ? @"JIT needs StikDebug's script" : @"JIT isn't enabled"
                         message:jit_without_script() ? [no_script_text stringByAppendingString:@"\n\nOr start now without JIT (the interpreter, much slower)."] : @"Without JIT the machine runs in the interpreter, many times slower: enough to look "
                                 @"around, too slow for an install or everyday use. To enable JIT, turn on LocalDevVPN, "
                                 @"open StikDebug, tap Enable JIT and pick Ptolemy (iOS 26 with TXM: with the script "
                                 @"universal.js)."
                  preferredStyle:UIAlertControllerStyleAlert];
#if !TARGET_OS_SIMULATOR
    [a addAction:[UIAlertAction actionWithTitle:@"Enable JIT with StikDebug"
                                          style:UIAlertActionStyleDefault
                                        handler:^(UIAlertAction *x) {
                                            (void)x;
                                            ask_stikdebug(self);
                                        }]];
#endif
    [a addAction:[UIAlertAction actionWithTitle:@"Start Without JIT"
                                          style:UIAlertActionStyleDefault
                                        handler:^(UIAlertAction *x) {
                                            (void)x;
                                            m.runWithoutJIT = YES;
                                            launch(m);
                                        }]];
    if (m.useJIT)
        [a addAction:[UIAlertAction actionWithTitle:@"Start and Wait for JIT"
                                              style:UIAlertActionStyleDefault
                                            handler:^(UIAlertAction *x) {
                                                (void)x;
                                                m.runWithoutJIT = NO;
                                                launch(m);
                                            }]];
    [a addAction:[UIAlertAction actionWithTitle:@"Cancel" style:UIAlertActionStyleCancel handler:nil]];
    [self presentViewController:a animated:YES completion:nil];
}
- (UIContextMenuConfiguration *)tableView:(UITableView *)tv
    contextMenuConfigurationForRowAtIndexPath:(NSIndexPath *)ip
                                        point:(CGPoint)pt {
    (void)tv;
    (void)pt;
    if (ip.section != 1 || !_machines.count)
        return nil;
    PTMachine *m = _machines[(NSUInteger)ip.row];
    __weak PTLibraryController *weak = self;
    return [UIContextMenuConfiguration
        configurationWithIdentifier:nil
                    previewProvider:nil
                     actionProvider:^UIMenu *(NSArray<UIMenuElement *> *suggested) {
                         (void)suggested;
                         NSMutableArray *discItems = [NSMutableArray new];
                         for (NSString *d in discs()) {
                             UIAction *x = [UIAction actionWithTitle:d
                                                               image:nil
                                                          identifier:nil
                                                             handler:^(UIAction *a) {
                                                                 (void)a;
                                                                 m.settings[@"cd"] = d;
                                                                 [m save];
                                                                 [weak reload];
                                                             }];
                             x.state = [m.settings[@"cd"] isEqual:d] ? UIMenuElementStateOn : UIMenuElementStateOff;
                             [discItems addObject:x];
                         }
                         UIAction *eject = [UIAction actionWithTitle:@"Eject"
                                                               image:[UIImage systemImageNamed:@"eject"]
                                                          identifier:nil
                                                             handler:^(UIAction *a) {
                                                                 (void)a;
                                                                 [m.settings removeObjectForKey:@"cd"];
                                                                 [m save];
                                                                 [weak reload];
                                                             }];
                         [discItems addObject:[UIMenu menuWithTitle:@"" image:nil identifier:nil options:UIMenuOptionsDisplayInline children:@[ eject ]]];
                         UIAction *boot = [UIAction actionWithTitle:@"Start from Disc"
                                                              image:[UIImage systemImageNamed:@"opticaldiscdrive"]
                                                         identifier:nil
                                                            handler:^(UIAction *a) {
                                                                (void)a;
                                                                m.settings[@"boot-cd"] = @(!m.bootCD);
                                                                [m save];
                                                                [weak reload];
                                                            }];
                         boot.state = m.bootCD ? UIMenuElementStateOn : UIMenuElementStateOff;
                         NSMutableArray *ram = [NSMutableArray new];
                         for (NSNumber *v in @[ @512, @1024, @1536, @2048 ]) {
                             UIAction *x = [UIAction actionWithTitle:[NSString stringWithFormat:@"%@ MB", v]
                                                               image:nil
                                                          identifier:nil
                                                             handler:^(UIAction *a) {
                                                                 (void)a;
                                                                 m.settings[@"ram-mb"] = v;
                                                                 [m save];
                                                                 [weak reload];
                                                             }];
                             x.state = m.ramMB == v.intValue ? UIMenuElementStateOn : UIMenuElementStateOff;
                             [ram addObject:x];
                         }
                         UIAction *del = [UIAction actionWithTitle:@"Delete Machine…"
                                                             image:[UIImage systemImageNamed:@"trash"]
                                                        identifier:nil
                                                           handler:^(UIAction *a) {
                                                               (void)a;
                                                               [weak confirmDelete:m];
                                                           }];
                         del.attributes = UIMenuElementAttributesDestructive;
                         return [UIMenu menuWithTitle:m.name
                                             children:@[
                                                 [UIAction actionWithTitle:@"Start"
                                                                     image:[UIImage systemImageNamed:@"play.fill"]
                                                                identifier:nil
                                                                   handler:^(UIAction *a) {
                                                                       (void)a;
                                                                       [weak start:m];
                                                                   }],
                                                 [UIAction actionWithTitle:@"Edit\u2026"
                                                                     image:[UIImage systemImageNamed:@"slider.horizontal.3"]
                                                                identifier:nil
                                                                   handler:^(UIAction *a) {
                                                                       (void)a;
                                                                       [weak edit:m];
                                                                   }],
                                                 [UIMenu menuWithTitle:@"Disc" image:[UIImage systemImageNamed:@"opticaldisc"] identifier:nil options:0 children:discItems],
                                                 boot,
                                                 [UIMenu menuWithTitle:@"Memory" image:[UIImage systemImageNamed:@"memorychip"] identifier:nil options:0 children:ram],
                                                 del
                                             ]];
                     }];
}
- (void)confirmDelete:(PTMachine *)m {
    UIAlertController *a = [UIAlertController
        alertControllerWithTitle:[NSString stringWithFormat:@"Delete %@?", m.name]
                         message:@"Its disk and everything on it are deleted for good. Discs stay."
                  preferredStyle:UIAlertControllerStyleAlert];
    [a addAction:[UIAlertAction actionWithTitle:@"Cancel" style:UIAlertActionStyleCancel handler:nil]];
    [a addAction:[UIAlertAction actionWithTitle:@"Delete"
                                          style:UIAlertActionStyleDestructive
                                        handler:^(UIAlertAction *x) {
                                            (void)x;
                                            [NSFileManager.defaultManager removeItemAtPath:m.dir error:nil];
                                            [self reload];
                                        }]];
    [self presentViewController:a animated:YES completion:nil];
}
- (UIInterfaceOrientationMask)supportedInterfaceOrientations {
    return UIInterfaceOrientationMaskAllButUpsideDown;
}
@end

/* The app: the engine's environment and the log at launch; the library, then one machine, with the scene (iOS 27
 * stops an app without the scene lifecycle). */
@interface PTAppDelegate : UIResponder <UIApplicationDelegate>
@end
@implementation PTAppDelegate
- (BOOL)application:(UIApplication *)app didFinishLaunchingWithOptions:(NSDictionary *)options {
    (void)app;
    (void)options;
    NSString *docs = documents();
    [NSFileManager.defaultManager createDirectoryAtPath:machines_dir() withIntermediateDirectories:YES attributes:nil error:nil];
    freopen([docs stringByAppendingPathComponent:@"session.log"].fileSystemRepresentation, "w", stderr);
    setvbuf(stderr, NULL, _IOLBF, 0);
    fprintf(stderr, "ptolemy (iOS): launched, Documents %s\n", docs.fileSystemRepresentation);
    migrate();
    migrate_badges();
    [NSFileManager.defaultManager removeItemAtPath:send_dir() error:nil]; /* Send Files' discs of the last run */
    /* The product's environment (InstallCore.swift), less what iOS has no use for */
    setenv("PT_POINTER_V2", "1", 0);
    setenv("PT_R1_UX", "1", 0);
    setenv("PT_PRODUCT_UI", "1", 0);
    setenv("PT_FIT", "1", 0);
    setenv("PT_RESTART", "exit", 1); /* one machine per process: a restart ends it */
    setenv("PT_WEB", "0", 0); /* the web gateway and Antikythera are the Mac's (WebKit) */
    setenv("PT_ANTIKYTHERA", "0", 0);
    setenv("PT_STATS", "1", 0);
    setenv("PT_STATS_EVERY", "10", 0);
    read_env([docs stringByAppendingPathComponent:@"ptolemy-env.txt"]);
    [AVAudioSession.sharedInstance setCategory:AVAudioSessionCategoryPlayback
                                          mode:AVAudioSessionModeDefault
                                       options:AVAudioSessionCategoryOptionMixWithOthers
                                         error:nil];
    [AVAudioSession.sharedInstance setActive:YES error:nil];
    UIApplication.sharedApplication.idleTimerDisabled = YES;
    return YES;
}
- (UISceneConfiguration *)application:(UIApplication *)app
        configurationForConnectingSceneSession:(UISceneSession *)session
                                       options:(UISceneConnectionOptions *)options {
    (void)app;
    (void)options;
    UISceneConfiguration *c = [[UISceneConfiguration alloc] initWithName:@"Default" sessionRole:session.role];
    c.delegateClass = NSClassFromString(@"PTSceneDelegate");
    return c;
}
@end

@interface PTSceneDelegate : UIResponder <UIWindowSceneDelegate>
@property(nonatomic, strong) UIWindow *window;
@end
@implementation PTSceneDelegate
- (void)scene:(UIScene *)scene willConnectToSession:(UISceneSession *)session options:(UISceneConnectionOptions *)options {
    (void)session;
    (void)options;
    if (![scene isKindOfClass:[UIWindowScene class]])
        return;
    self.window = [[UIWindow alloc] initWithWindowScene:(UIWindowScene *)scene];
    main_window = self.window;
    if (controller) /* a machine runs: its window again */
        self.window.rootViewController = controller;
    else {
        UINavigationController *nav = [[UINavigationController alloc] initWithRootViewController:[PTLibraryController new]];
        nav.navigationBar.prefersLargeTitles = YES;
        self.window.rootViewController = nav;
    }
    self.window.overrideUserInterfaceStyle = UIUserInterfaceStyleDark;
    [self.window makeKeyAndVisible];
    /* PT_IOS_MACHINE=<name>: start that machine at once (testing) */
    const char *auto_start = getenv("PT_IOS_MACHINE");
    if (auto_start && !controller) {
        for (PTMachine *m in [PTMachine all])
            if ([m.name isEqualToString:@(auto_start)]) {
                launch(m);
                break;
            }
    }
}
@end

int main(int argc, char *argv[]) {
    @autoreleasepool {
        return UIApplicationMain(argc, argv, nil, NSStringFromClass([PTAppDelegate class]));
    }
}
