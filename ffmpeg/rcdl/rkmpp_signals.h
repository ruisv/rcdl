/*
 * mpp_create() and mpp_init() with signals blocked in the threads they start.
 *
 * MPP's threads wait for the hardware in the kernel, and the vendor's driver
 * ends such a wait at a signal and reports success: the picture would count as
 * done while the hardware still works on it. The threads inherit the mask of
 * the one that calls mpp_init(), and so do the ones they start later. The
 * program's signals go to its own threads instead.
 *
 * This file is part of FFmpeg.
 *
 * FFmpeg is free software; you can redistribute it and/or
 * modify it under the terms of the GNU Lesser General Public
 * License as published by the Free Software Foundation; either
 * version 2.1 of the License, or (at your option) any later version.
 *
 * FFmpeg is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
 * Lesser General Public License for more details.
 *
 * You should have received a copy of the GNU Lesser General Public
 * License along with FFmpeg; if not, write to the Free Software
 * Foundation, Inc., 51 Franklin Street, Fifth Floor, Boston, MA 02110-1301 USA
 */

#ifndef AVCODEC_RKMPP_SIGNALS_H
#define AVCODEC_RKMPP_SIGNALS_H

#include <pthread.h>
#include <signal.h>

#include <rockchip/rk_mpi.h>

/* All signals but those of a crash, which a handler has to see in the thread where it happens. */
static inline int rkmpp_block_signals(sigset_t *before)
{
    static const int keep[] = { SIGSEGV, SIGBUS, SIGFPE, SIGILL, SIGTRAP, SIGSYS, SIGABRT };
    sigset_t s;

    sigfillset(&s);
    for (unsigned i = 0; i < sizeof(keep) / sizeof(keep[0]); i++)
        sigdelset(&s, keep[i]);
    return pthread_sigmask(SIG_BLOCK, &s, before) == 0;
}

static inline MPP_RET rkmpp_create_blocked(MppCtx *ctx, MppApi **mpi)
{
    sigset_t before;
    int changed = rkmpp_block_signals(&before);
    MPP_RET ret = mpp_create(ctx, mpi);

    if (changed)
        pthread_sigmask(SIG_SETMASK, &before, NULL);
    return ret;
}

static inline MPP_RET rkmpp_init_blocked(MppCtx ctx, MppCtxType type, MppCodingType coding)
{
    sigset_t before;
    int changed = rkmpp_block_signals(&before);
    MPP_RET ret = mpp_init(ctx, type, coding);

    if (changed)
        pthread_sigmask(SIG_SETMASK, &before, NULL);
    return ret;
}

#endif /* AVCODEC_RKMPP_SIGNALS_H */
