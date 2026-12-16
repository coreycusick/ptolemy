/* SPDX-License-Identifier: GPL-2.0-or-later
 * A Mac file with its forks as one stream: PTA_XFORKS in pt_agent.h, and what "/Ptolemy/files PATH forks" sends back.
 * Both ends, for the host and for a Mac OS X guest, 10.2 and later (getattrlist, setattrlist, pread, pwrite and the
 * ..namedfork path are there). The receiving file is the transfer's temporary one; publishing it by a hard link keeps
 * all of it. */
#ifndef PT_FORKS_H
#define PT_FORKS_H
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <stdio.h>
#include <string.h>
#include <sys/attr.h>
#if __has_include(<sys/paths.h>)
#include <sys/paths.h>
#else /* the iOS SDK */
#define _PATH_RSRCFORKSPEC "/..namedfork/rsrc"
#endif
#include <sys/stat.h>
#include <unistd.h>
#include "pt_agent.h"

static inline uint32_t pt_forks_rsize(const uint8_t head[PTA_FORKS_HEAD]) {
    return (uint32_t)head[32] << 24 | (uint32_t)head[33] << 16 | (uint32_t)head[34] << 8 | head[35];
}
static inline int pt_forks_path(char fork[PATH_MAX], const char *path) {
    if (snprintf(fork, PATH_MAX, "%s%s", path, _PATH_RSRCFORKSPEC) < PATH_MAX)
        return 0;
    errno = ENAMETOOLONG;
    return -1;
}
/* What belongs to the folder or the system a file came from, not to the file: "has been inited", the icon's place,
 * the folder it was put away from, and the words that were reserved in the guests' time (a later macOS keeps a
 * document number and the date added there). The host clears these on the way in and on the way out. */
static inline void pt_forks_clean(uint8_t head[PTA_FORKS_HEAD]) {
    head[8] &= 0xfe; /* kHasBeenInited (0x0100) */
    memset(head + 10, 0, 6); /* fdLocation, fdFldr */
    memset(head + 16, 0, 8); /* reserved1 */
    memset(head + 28, 0, 4); /* putAwayFolderID */
}
/* The sending end. The stream's head for the file at path: its Finder information and its resource fork's length.
 * Returns the resource fork open for reading, or -1 when there is none (the head then says 0 bytes). */
static inline int pt_forks_source(const char *path, uint8_t head[PTA_FORKS_HEAD]) {
    struct attrlist list;
    struct {
        uint32_t n;
        uint8_t info[32];
    } attr;
    struct stat st;
    char fork[PATH_MAX];
    memset(head, 0, PTA_FORKS_HEAD);
    memset(&list, 0, sizeof list);
    list.bitmapcount = ATTR_BIT_MAP_COUNT;
    list.commonattr = ATTR_CMN_FNDRINFO;
    if (!getattrlist(path, &list, &attr, sizeof attr, 0))
        memcpy(head, attr.info, 32);
    int r = pt_forks_path(fork, path) ? -1 : open(fork, O_RDONLY);
    if (r >= 0 && (fstat(r, &st) || st.st_size <= 0 || st.st_size > 0x7fffffff)) {
        close(r);
        r = -1;
    }
    if (r >= 0) {
        head[32] = (uint8_t)(st.st_size >> 24);
        head[33] = (uint8_t)(st.st_size >> 16);
        head[34] = (uint8_t)(st.st_size >> 8);
        head[35] = (uint8_t)st.st_size;
    }
    return r;
}
/* n bytes at off of the stream: the head, the resource fork (open as rfd), the data fork (open as fd). Without a
 * head the stream is the file open as fd alone. 0, or -1. */
static inline int pt_forks_read(int fd, int rfd, const uint8_t *head, uint64_t off, uint8_t *out, uint32_t n) {
    uint64_t hn = head ? PTA_FORKS_HEAD : 0, data = hn + (head ? pt_forks_rsize(head) : 0);
    while (n) {
        ssize_t k;
        if (off < hn) {
            k = (ssize_t)(hn - off < n ? hn - off : n);
            memcpy(out, head + off, (size_t)k);
        } else if (off < data)
            k = pread(rfd, out, data - off < n ? (size_t)(data - off) : n, (off_t)(off - hn));
        else
            k = pread(fd, out, n, (off_t)(off - data));
        if (k < 0 && errno == EINTR)
            continue;
        if (k <= 0)
            return -1;
        out += k;
        off += (uint64_t)k;
        n -= (uint32_t)k;
    }
    return 0;
}
static inline int pt_forks_all(int fd, const uint8_t *b, uint32_t n, off_t at) {
    while (n) {
        ssize_t k = pwrite(fd, b, n, at);
        if (k < 0 && errno == EINTR)
            continue;
        if (k <= 0)
            return -1;
        b += k;
        n -= (uint32_t)k;
        at += k;
    }
    return 0;
}
/* The receiving end. A chunk, n bytes at off of the stream, into the file at path that is open as fd. The head
 * (whole in the first chunk) is kept in head; the resource fork's bytes go to path's resource fork, the rest to fd.
 * 0, or -1 and errno. */
static inline int pt_forks_chunk(const char *path, int fd, uint8_t head[PTA_FORKS_HEAD], uint64_t off, const uint8_t *b,
                                 uint32_t n) {
    uint32_t at = 0;
    if (!off) {
        if (n < PTA_FORKS_HEAD) {
            errno = EINVAL;
            return -1;
        }
        memcpy(head, b, PTA_FORKS_HEAD);
        at = PTA_FORKS_HEAD;
    }
    uint64_t data = (uint64_t)PTA_FORKS_HEAD + pt_forks_rsize(head); /* where the data fork starts in the stream */
    if (off + at < data) {
        uint32_t k = data - (off + at) < n - at ? (uint32_t)(data - (off + at)) : n - at;
        char fork[PATH_MAX];
        int r = pt_forks_path(fork, path) ? -1 : open(fork, O_WRONLY | O_CREAT, 0644); /* APFS: no fork until made */
        int e = r < 0 ? -1 : pt_forks_all(r, b + at, k, (off_t)(off + at - PTA_FORKS_HEAD));
        if (r >= 0 && close(r))
            e = -1;
        if (e)
            return -1;
        at += k;
    }
    return at < n ? pt_forks_all(fd, b + at, n - at, (off_t)(off + at - data)) : 0;
}
/* After the last chunk: the Finder information (type, creator, flags), when there is any. 0, or -1 and errno. */
static inline int pt_forks_finish(const char *path, const uint8_t head[PTA_FORKS_HEAD]) {
    static const uint8_t none[32];
    struct attrlist list;
    uint8_t info[32];
    if (!memcmp(head, none, 32))
        return 0;
    memset(&list, 0, sizeof list);
    list.bitmapcount = ATTR_BIT_MAP_COUNT;
    list.commonattr = ATTR_CMN_FNDRINFO;
    memcpy(info, head, 32);
    return setattrlist(path, &list, info, 32, 0);
}
#endif
