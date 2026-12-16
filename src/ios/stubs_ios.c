/* SPDX-License-Identifier: GPL-2.0-or-later
 * What the Mac build gets from macOS-only units and the iOS app goes without (for now):
 *   net_macos.m       vmnet: the iOS app uses the rootless user-mode NAT (--network-user, net_user.c)
 *   web_macos.m,      the web gateway for old browsers and Antikythera (WebKit on the Mac): off (PT_WEB=0,
 *   antikythera       PT_ANTIKYTHERA=0), the guest's port 80 goes straight out
 *   camera_macos.m    the Mac's camera as the guest's USB camera: no pictures (PT_CAMERA unset: no camera) */
#include "net.h"
#include "web.h"
#include "usb_uvc.h"
#include <errno.h>
#include <stddef.h>

PtNetHost *pt_net_host_open(PtEvent *wake, _Atomic uint32_t *kick, uint8_t mac[6], int *status) {
    (void)wake, (void)kick, (void)mac;
    if (status)
        *status = ENOSYS;
    return NULL;
}
PtNetHost *pt_net_host_socket(const char *path, PtEvent *wake, _Atomic uint32_t *kick, uint8_t mac[6], int *status) {
    (void)path;
    return pt_net_host_open(wake, kick, mac, status);
}
PtNetIo pt_net_host_io(PtNetHost *h) {
    (void)h;
    PtNetIo none = {0};
    return none;
}
void pt_net_host_notify(PtNetHost *h, void (*notify)(void *), void *opaque) {
    (void)h, (void)notify, (void)opaque;
}
int pt_net_host_close(PtNetHost *h) {
    (void)h;
    return 0;
}

uint16_t pt_web_start(void) {
    return 0; /* "unavailable": the guest's web traffic goes out as it is */
}
int pt_web_local_host(const char *host) {
    (void)host;
    return 0;
}
int pt_web_render_on(void) {
    return 0;
}
const uint8_t *pt_web_client(size_t *n) {
    if (n)
        *n = 0;
    return NULL;
}
int pt_web_page(const char *url, int profile, uint8_t **html, size_t *n, char **moved) {
    (void)url, (void)profile, (void)html, (void)n, (void)moved;
    return -1;
}
int pt_web_post(const char *sid, const char *authority, const char *json, char **location) {
    (void)sid, (void)authority, (void)json, (void)location;
    return -1;
}
int pt_web_poll(const char *sid, const char *authority, const char *json, uint8_t **xml, size_t *length) {
    (void)sid, (void)authority, (void)json, (void)xml, (void)length;
    return -1;
}
int pt_web_raster(const char *sid, const char *authority, unsigned gen, unsigned node, uint8_t **png, size_t *n) {
    (void)sid, (void)authority, (void)gen, (void)node, (void)png, (void)n;
    return -1;
}

PtUvcSource pt_camera_macos_source(void) {
    PtUvcSource none = {0};
    return none;
}
