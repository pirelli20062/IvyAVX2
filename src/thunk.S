/* SPDX-License-Identifier: GPL-3.0-only
 * Copyright (C) 2026 pirelli20062
 */
/* Entry thunk of the C slow path.
 *
 * The call site has already saved the app rsp into area->gpr[4] and switched
 * rsp to the thread's private stack, so the CALL that brings us here never
 * touches the app stack (red zones and non-standard stack usage are
 * irrelevant).
 *   in : rax = emu_area_t* of this thread; area->gpr[0] already holds app rax,
 *        rsp = private stack with the return address on top.
 *   out: every register except rax is reloaded from the area (the C code
 *        edits the area to "write" registers and flags); rax still points to
 *        the area.
 * Offsets must match emu_area_t in common.h.
 */
#define A_RFLAGS 0x080
#define A_YMM    0x100

        .text
        .globl  a2a_slow_thunk
        .hidden a2a_slow_thunk
        .type   a2a_slow_thunk, @function
        .align  64
a2a_slow_thunk:
        movq    %rcx, 0x08(%rax)
        movq    %rdx, 0x10(%rax)
        movq    %rbx, 0x18(%rax)
        movq    %rbp, 0x28(%rax)
        movq    %rsi, 0x30(%rax)
        movq    %rdi, 0x38(%rax)
        movq    %r8,  0x40(%rax)
        movq    %r9,  0x48(%rax)
        movq    %r10, 0x50(%rax)
        movq    %r11, 0x58(%rax)
        movq    %r12, 0x60(%rax)
        movq    %r13, 0x68(%rax)
        movq    %r14, 0x70(%rax)
        movq    %r15, 0x78(%rax)
        vmovups %ymm0,  A_YMM+0x000(%rax)
        vmovups %ymm1,  A_YMM+0x020(%rax)
        vmovups %ymm2,  A_YMM+0x040(%rax)
        vmovups %ymm3,  A_YMM+0x060(%rax)
        vmovups %ymm4,  A_YMM+0x080(%rax)
        vmovups %ymm5,  A_YMM+0x0a0(%rax)
        vmovups %ymm6,  A_YMM+0x0c0(%rax)
        vmovups %ymm7,  A_YMM+0x0e0(%rax)
        vmovups %ymm8,  A_YMM+0x100(%rax)
        vmovups %ymm9,  A_YMM+0x120(%rax)
        vmovups %ymm10, A_YMM+0x140(%rax)
        vmovups %ymm11, A_YMM+0x160(%rax)
        vmovups %ymm12, A_YMM+0x180(%rax)
        vmovups %ymm13, A_YMM+0x1a0(%rax)
        vmovups %ymm14, A_YMM+0x1c0(%rax)
        vmovups %ymm15, A_YMM+0x1e0(%rax)
        pushfq                              /* rsp = top-16 afterwards */
        popq    A_RFLAGS(%rax)
        cld                                 /* SysV ABI: DF = 0 on function entry */
        movq    %rax, %rbx                  /* callee-saved across the call */
        movq    %rax, %rdi
        subq    $8, %rsp                    /* 16-byte alignment at the call */
        call    a2a_slow_dispatch
        addq    $8, %rsp
        movq    %rbx, %rax
        pushq   A_RFLAGS(%rax)
        popfq
        vmovups A_YMM+0x000(%rax), %ymm0
        vmovups A_YMM+0x020(%rax), %ymm1
        vmovups A_YMM+0x040(%rax), %ymm2
        vmovups A_YMM+0x060(%rax), %ymm3
        vmovups A_YMM+0x080(%rax), %ymm4
        vmovups A_YMM+0x0a0(%rax), %ymm5
        vmovups A_YMM+0x0c0(%rax), %ymm6
        vmovups A_YMM+0x0e0(%rax), %ymm7
        vmovups A_YMM+0x100(%rax), %ymm8
        vmovups A_YMM+0x120(%rax), %ymm9
        vmovups A_YMM+0x140(%rax), %ymm10
        vmovups A_YMM+0x160(%rax), %ymm11
        vmovups A_YMM+0x180(%rax), %ymm12
        vmovups A_YMM+0x1a0(%rax), %ymm13
        vmovups A_YMM+0x1c0(%rax), %ymm14
        vmovups A_YMM+0x1e0(%rax), %ymm15
        movq    0x08(%rax), %rcx
        movq    0x10(%rax), %rdx
        movq    0x18(%rax), %rbx
        movq    0x28(%rax), %rbp
        movq    0x30(%rax), %rsi
        movq    0x38(%rax), %rdi
        movq    0x40(%rax), %r8
        movq    0x48(%rax), %r9
        movq    0x50(%rax), %r10
        movq    0x58(%rax), %r11
        movq    0x60(%rax), %r12
        movq    0x68(%rax), %r13
        movq    0x70(%rax), %r14
        movq    0x78(%rax), %r15
        ret
        .size   a2a_slow_thunk, .-a2a_slow_thunk
        .section .note.GNU-stack,"",@progbits
