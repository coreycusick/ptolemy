/* SPDX-License-Identifier: GPL-2.0-or-later
 * Ptolemy on iOS: the app around src/firmware.c, in place of the Mac's AppKit window (stand_window_macos.m) and its
 * launcher. UIKit owns the main thread; the machine runs on its own thread (firmware.c's main, renamed
 * pt_firmware_main by the build), which hands its window to pt_stand_window_main here: the frame is drawn by Metal from
 * the Radeon's frame lease with the Mac window's shaders, touches and keys go into the machine's input queue.
 *
 * One machine, from the app's Documents folder (the Files app: On My iPhone > Ptolemy):
 *   *.sparsebundle   the disk (the Mac's Tiger.sparsebundle from its .ptolemy folder, as it is)
 *   *.iso, *.cdr     a CD/DVD in the drive, booted from when present (an image of the install DVD)
 *   nvram.bin        the machine's NVRAM (made when missing)
 *   ptolemy-args.txt optional: the engine's arguments, one per line, in place of the ones made here
 *   ptolemy-env.txt  optional: NAME=value lines set before the engine starts (PT_STATS=1, PT_EDID_MODE=1024x768, ...)
 *   session.log      the engine's output of the last run
 * Touch: one finger is the mouse (tap clicks, drag drags), two fingers tap a right click, three fingers tap the
 * on-screen keyboard. A hardware keyboard, mouse or trackpad goes to the guest as it is. */
#import <UIKit/UIKit.h>
#import <Metal/Metal.h>
#import <QuartzCore/CAMetalLayer.h>
#import <AVFoundation/AVFoundation.h>
#include "stand_window.h"
#include "pt_boot_mode.h"
#include <pthread.h>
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
@end
@implementation PTMetalView {
    unsigned _buttons;
    UITouch *_finger;
    CGPoint _last;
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
    _finger = touches.anyObject;
    _buttons = (event.buttonMask & UIEventButtonMaskSecondary) ? 2 : 1;
    [self sendPoint:[_finger locationInView:self]];
}
- (void)touchesMoved:(NSSet<UITouch *> *)touches withEvent:(UIEvent *)event {
    (void)event;
    if (_finger && [touches containsObject:_finger])
        [self sendPoint:[_finger locationInView:self]];
}
- (void)touchesEnded:(NSSet<UITouch *> *)touches withEvent:(UIEvent *)event {
    (void)event;
    if (!_finger || ![touches containsObject:_finger])
        return;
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
    double s = fmin(ds.width / rf.width, ds.height / rf.height);
    if (s > 1 && s - floor(s) < 0.02 * s)
        s = floor(s);
    p.sx = p.sy = (float)s;
    p.ox = (float)((ds.width - rf.width * s) / 2);
    p.oy = (float)((ds.height - rf.height * s) / 2);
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

@interface PTViewController : UIViewController
@property(nonatomic, strong) PTMetalView *metalView;
@property(nonatomic, strong) PTPresenter *presenter;
@property(nonatomic, strong) UILabel *status;
@end
@implementation PTViewController
- (void)loadView {
    self.metalView = [[PTMetalView alloc] initWithFrame:CGRectZero];
    self.view = self.metalView;
    self.status = [UILabel new];
    self.status.textColor = UIColor.lightGrayColor;
    self.status.font = [UIFont monospacedSystemFontOfSize:13 weight:UIFontWeightRegular];
    self.status.numberOfLines = 0;
    self.status.textAlignment = NSTextAlignmentCenter;
    self.status.text = @"Ptolemy is starting...";
    self.status.translatesAutoresizingMaskIntoConstraints = NO;
    [self.view addSubview:self.status];
    [NSLayoutConstraint activateConstraints:@[
        [self.status.centerXAnchor constraintEqualToAnchor:self.view.centerXAnchor],
        [self.status.centerYAnchor constraintEqualToAnchor:self.view.centerYAnchor],
        [self.status.widthAnchor constraintLessThanOrEqualToAnchor:self.view.widthAnchor multiplier:0.9],
    ]];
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
    return UIInterfaceOrientationMaskLandscape;
}
- (void)say:(NSString *)text {
    self.status.hidden = text == nil;
    self.status.text = text;
}
@end

static PTViewController *controller;

// --- stand_window.h, for firmware.c ---------------------------------------------------------------------------------
void pt_stand_window_ready(void) { /* devices and the input queue exist: show the machine */
    dispatch_async(dispatch_get_main_queue(), ^{
        [controller say:nil];
        controller.presenter = [[PTPresenter alloc] initWithView:controller.metalView];
        if (!controller.presenter)
            [controller say:@"Metal is not available"];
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

// --- the app -------------------------------------------------------------------------------------------------------
static NSString *documents(void) {
    return NSSearchPathForDirectoriesInDomains(NSDocumentDirectory, NSUserDomainMask, YES).firstObject;
}
/* The first file in Documents with one of the extensions (a .sparsebundle is a folder). */
static NSString *find(NSArray<NSString *> *extensions) {
    NSString *docs = documents();
    for (NSString *name in [[NSFileManager.defaultManager contentsOfDirectoryAtPath:docs error:nil]
                 sortedArrayUsingSelector:@selector(compare:)])
        if ([extensions containsObject:name.pathExtension.lowercaseString])
            return [docs stringByAppendingPathComponent:name];
    return nil;
}
/* The guest's screen mode: the display's aspect at 768 lines, its width a multiple of 64 (as the Mac window rounds it),
 * when the engine knows such a mode; else 1024 x 768. */
static void choose_mode(void) {
    if (getenv("PT_EDID_MODE"))
        return;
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
#if !TARGET_OS_SIMULATOR
int pt_jit_debugged(void); /* epicycle/jit.c */
/* JIT comes from a debugger attaching (StikDebug): until then the engine cannot run, so wait for it. */
static void wait_for_jit(void) {
    if (pt_jit_debugged())
        return;
    fprintf(stderr, "ptolemy (iOS): waiting for JIT (StikDebug)\n");
    fflush(stderr);
    __block UIAlertController *a = nil;
    dispatch_async(dispatch_get_main_queue(), ^{
        a = [UIAlertController
            alertControllerWithTitle:@"Waiting for JIT"
                             message:@"Open StikDebug and enable JIT for Ptolemy. On iOS 26 with TXM, choose the "
                                     @"script universal.js. Ptolemy starts the machine once JIT is on."
                      preferredStyle:UIAlertControllerStyleAlert];
        [controller presentViewController:a animated:YES completion:nil];
    });
    while (!pt_jit_debugged())
        usleep(250000);
    fprintf(stderr, "ptolemy (iOS): JIT is on\n");
    dispatch_sync(dispatch_get_main_queue(), ^{
        [a dismissViewControllerAnimated:NO completion:nil];
    });
}
#endif
static void *engine(void *arg) {
    (void)arg;
#if !TARGET_OS_SIMULATOR
    wait_for_jit();
#endif
    NSString *docs = documents();
    NSMutableArray<NSString *> *args = [NSMutableArray arrayWithObject:@"ptolemy-engine"];
    NSString *given = [NSString stringWithContentsOfFile:[docs stringByAppendingPathComponent:@"ptolemy-args.txt"]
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
        NSString *disk = find(@[ @"sparsebundle" ]), *cd = find(@[ @"iso", @"cdr", @"toast" ]);
        if (!rom)
            problem = @"The app has no firmware (openbios-ppc): build it with PT_IOS_ROM set.";
        else if (!disk)
            problem = @"No disk: copy the machine's Tiger.sparsebundle into Ptolemy's folder in the Files app "
                      @"(On My iPhone > Ptolemy), then open Ptolemy again.";
        else {
            [args addObjectsFromArray:@[
                @"--rom", rom, @"--radeon-fast", @"--disk", disk, @"--ram-mb", @(getenv("PT_IOS_RAM_MB") ?: "2048"),
                @"--audio", @"--nvram", [docs stringByAppendingPathComponent:@"nvram.bin"], @"--of", @"auto-boot?=true",
                @"--network-user", @"--window", @"--seconds", @"0", @"--cpu", @"7447a", @"--vram-mb", @"128"
            ]];
            if (cd)
                [args addObjectsFromArray:@[ @"--cd", cd, @"--boot-cd" ]];
        }
    }
    if (problem) {
        dispatch_async(dispatch_get_main_queue(), ^{
            [controller say:problem];
        });
        return NULL;
    }
    fprintf(stderr, "ptolemy (iOS):");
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

/* The app: the engine's environment and the log at launch; the window and the machine with the scene (iOS 27 stops an
 * app without the scene lifecycle). One scene, one machine. */
@interface PTAppDelegate : UIResponder <UIApplicationDelegate>
@end
@implementation PTAppDelegate
- (BOOL)application:(UIApplication *)app didFinishLaunchingWithOptions:(NSDictionary *)options {
    (void)app;
    (void)options;
    NSString *docs = documents();
    [NSFileManager.defaultManager createDirectoryAtPath:docs withIntermediateDirectories:YES attributes:nil error:nil];
    freopen([docs stringByAppendingPathComponent:@"session.log"].fileSystemRepresentation, "w", stderr);
    setvbuf(stderr, NULL, _IOLBF, 0);
    fprintf(stderr, "ptolemy (iOS): launched, Documents %s\n", docs.fileSystemRepresentation);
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
    choose_mode();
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
    controller = [PTViewController new];
    self.window.rootViewController = controller;
    [self.window makeKeyAndVisible];
    static int started;
    if (started++)
        return; /* one machine per process */
    pthread_t t;
    pthread_attr_t attr;
    pthread_attr_init(&attr);
    pthread_attr_setstacksize(&attr, 8u << 20);
    pthread_create(&t, &attr, engine, NULL);
    pthread_attr_destroy(&attr);
    pthread_detach(t);
}
@end

int main(int argc, char *argv[]) {
    @autoreleasepool {
        return UIApplicationMain(argc, argv, nil, NSStringFromClass([PTAppDelegate class]));
    }
}
