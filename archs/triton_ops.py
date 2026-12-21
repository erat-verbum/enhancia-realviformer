"""Small custom Triton operators used by the RealViformer inference path.

Each operator is registered through ``torch.library.custom_op`` so that it can
be called inside ``torch.compile`` graphs and captured by CUDA graphs.  The
public helpers fall back to the original PyTorch implementations when CUDA or
Triton is unavailable, keeping the reference model usable on CPU.
"""
from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl
    from triton.language.extra import libdevice

    _HAVE_TRITON = True
except Exception:  # pragma: no cover - CPU-only environments
    triton = None
    tl = None
    libdevice = None
    _HAVE_TRITON = False


def triton_available() -> bool:
    return _HAVE_TRITON


_PREFER_CHANNELS_LAST = False


def set_prefer_channels_last(value: bool) -> None:
    global _PREFER_CHANNELS_LAST
    _PREFER_CHANNELS_LAST = bool(value)


if _HAVE_TRITON:

    @triton.jit
    def _flow_warp_kernel(
        x_ptr,
        flow_ptr,
        out_ptr,
        hw,
        h,
        w,
        channels,
        memory_format: tl.constexpr,
        padding_mode: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        n = tl.program_id(1)
        s = pid * BLOCK + tl.arange(0, BLOCK)
        mask = s < hw
        y = (s // w).to(tl.float32)
        x = (s % w).to(tl.float32)

        if memory_format == 0:
            fbase = flow_ptr + (n * hw + s) * 2
            fx = tl.load(fbase, mask=mask, other=0.0).to(tl.float32)
            fy = tl.load(fbase + 1, mask=mask, other=0.0).to(tl.float32)
        else:
            fbase = flow_ptr + n * 2 * hw + s
            fx = tl.load(fbase, mask=mask, other=0.0).to(tl.float32)
            fy = tl.load(fbase + hw, mask=mask, other=0.0).to(tl.float32)

        vx = x + fx
        vy = y + fy
        x0f = tl.floor(vx)
        y0f = tl.floor(vy)
        wx = vx - x0f
        wy = vy - y0f
        x0 = x0f.to(tl.int32)
        y0 = y0f.to(tl.int32)
        x1 = x0 + 1
        y1 = y0 + 1

        if padding_mode == 1:  # border
            x0 = tl.minimum(tl.maximum(x0, 0), w - 1)
            x1 = tl.minimum(tl.maximum(x1, 0), w - 1)
            y0 = tl.minimum(tl.maximum(y0, 0), h - 1)
            y1 = tl.minimum(tl.maximum(y1, 0), h - 1)
            m00 = mask
            m01 = mask
            m10 = mask
            m11 = mask
        else:  # zeros
            x0_ok = (x0 >= 0) & (x0 < w)
            x1_ok = (x1 >= 0) & (x1 < w)
            y0_ok = (y0 >= 0) & (y0 < h)
            y1_ok = (y1 >= 0) & (y1 < h)
            m00 = mask & x0_ok & y0_ok
            m01 = mask & x1_ok & y0_ok
            m10 = mask & x0_ok & y1_ok
            m11 = mask & x1_ok & y1_ok

        w00 = (1.0 - wx) * (1.0 - wy)
        w01 = wx * (1.0 - wy)
        w10 = (1.0 - wx) * wy
        w11 = wx * wy

        off00 = y0 * w + x0
        off01 = y0 * w + x1
        off10 = y1 * w + x0
        off11 = y1 * w + x1

        base_x = x_ptr + n * channels * hw
        base_o = out_ptr + n * channels * hw
        for c in range(channels):
            xch = base_x + c * hw
            v00 = tl.load(xch + off00, mask=m00, other=0.0).to(tl.float32)
            v01 = tl.load(xch + off01, mask=m01, other=0.0).to(tl.float32)
            v10 = tl.load(xch + off10, mask=m10, other=0.0).to(tl.float32)
            v11 = tl.load(xch + off11, mask=m11, other=0.0).to(tl.float32)
            val = v00 * w00 + v01 * w01 + v10 * w10 + v11 * w11
            tl.store(base_o + c * hw + s, val, mask=mask)

    @triton.jit
    def _finalize_output_kernel(
        conv_ptr,
        base_ptr,
        out_ptr,
        idx_y0_ptr,
        idx_y1_ptr,
        wy_ptr,
        idx_x0_ptr,
        idx_x1_ptr,
        wx_ptr,
        out_w,
        out_h,
        conv_w,
        conv_h,
        in_w,
        in_h,
        crop_y,
        crop_x,
        total,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        lin = pid * BLOCK + tl.arange(0, BLOCK)
        mask = lin < total
        c = lin % 3
        p = lin // 3
        x = p % out_w
        y = p // out_w
        y0 = tl.load(idx_y0_ptr + y, mask=mask, other=0)
        y1 = tl.load(idx_y1_ptr + y, mask=mask, other=0)
        wy = tl.load(wy_ptr + y, mask=mask, other=0.0).to(tl.float32)
        x0 = tl.load(idx_x0_ptr + x, mask=mask, other=0)
        x1 = tl.load(idx_x1_ptr + x, mask=mask, other=0)
        wx = tl.load(wx_ptr + x, mask=mask, other=0.0).to(tl.float32)

        gy = y + crop_y
        gx = x + crop_x
        cv = tl.load(
            conv_ptr + (c * conv_h + gy) * conv_w + gx,
            mask=mask,
            other=0.0,
        ).to(tl.float32)

        bbase = base_ptr + c * in_h * in_w
        v00 = tl.load(bbase + y0 * in_w + x0, mask=mask, other=0.0).to(tl.float32)
        v01 = tl.load(bbase + y0 * in_w + x1, mask=mask, other=0.0).to(tl.float32)
        v10 = tl.load(bbase + y1 * in_w + x0, mask=mask, other=0.0).to(tl.float32)
        v11 = tl.load(bbase + y1 * in_w + x1, mask=mask, other=0.0).to(tl.float32)
        base = (
            (1.0 - wy) * ((1.0 - wx) * v00 + wx * v01)
            + wy * ((1.0 - wx) * v10 + wx * v11)
        )
        val = cv + base
        val = tl.minimum(tl.maximum(val, 0.0), 1.0) * 65535.0
        val = libdevice.rint(val)
        val = tl.minimum(tl.maximum(val, 0.0), 65535.0)
        tl.store(out_ptr + lin, val.to(tl.uint16), mask=mask)

    @triton.jit
    def _dwconv_gate_kernel(
        x_ptr,
        w_ptr,
        b_ptr,
        out_ptr,
        total,
        W,
        H,
        HD,
        IN_CHANNELS_LAST: tl.constexpr,
        OUT_CHANNELS_LAST: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        lin = pid * BLOCK + tl.arange(0, BLOCK)
        mask = lin < total
        C = 2 * HD
        HW = H * W
        if IN_CHANNELS_LAST:
            # Physical linear order [N, H, W, C] is coalesced for NHWC.
            hc = lin % HD
            t = lin // HD
            spatial_cur = t % HW
            n = t // HW
            y = spatial_cur // W
            x = spatial_cur % W
        else:
            x = lin % W
            t = lin // W
            y = t % H
            t = t // H
            hc = t % HD
            n = t // HD
        acc1 = tl.zeros([BLOCK], dtype=tl.float32)
        acc2 = tl.zeros([BLOCK], dtype=tl.float32)
        for ky in tl.static_range(3):
            iy = y + (ky - 1)
            ymask = mask & (iy >= 0) & (iy < H)
            for kx in tl.static_range(3):
                ix = x + (kx - 1)
                m = ymask & (ix >= 0) & (ix < W)
                spatial = iy * W + ix
                if IN_CHANNELS_LAST:
                    off = (n * HW + spatial) * C + hc
                    v1 = tl.load(x_ptr + off, mask=m, other=0.0).to(tl.float32)
                    v2 = tl.load(x_ptr + off + HD, mask=m, other=0.0).to(tl.float32)
                else:
                    off = (n * C + hc) * HW + spatial
                    v1 = tl.load(x_ptr + off, mask=m, other=0.0).to(tl.float32)
                    v2 = tl.load(x_ptr + off + HD * HW, mask=m, other=0.0).to(tl.float32)
                w1 = tl.load(w_ptr + hc * 9 + ky * 3 + kx, mask=mask, other=0.0).to(tl.float32)
                w2 = tl.load(
                    w_ptr + (hc + HD) * 9 + ky * 3 + kx, mask=mask, other=0.0
                ).to(tl.float32)
                acc1 += v1 * w1
                acc2 += v2 * w2
        b1 = tl.load(b_ptr + hc, mask=mask, other=0.0).to(tl.float32)
        b2 = tl.load(b_ptr + hc + HD, mask=mask, other=0.0).to(tl.float32)
        acc1 += b1
        acc2 += b2
        gelu = 0.5 * acc1 * (1.0 + tl.erf(acc1 * 0.7071067811865476))
        if OUT_CHANNELS_LAST:
            out_off = lin
        else:
            out_off = (n * HD + hc) * HW + (y * W + x)
        tl.store(out_ptr + out_off, gelu * acc2, mask=mask)

    @triton.jit
    def _mask_logits_kernel(
        attn_ptr,
        w1_ptr,
        b1_ptr,
        w2_ptr,
        b2_ptr,
        out_ptr,
        C,
        C_OUT: tl.constexpr,
        BLOCK_C: tl.constexpr,
        EMULATE_FP16: tl.constexpr,
    ):
        pid = tl.program_id(0)
        o = pid % C
        bh = pid // C
        k = tl.arange(0, BLOCK_C)
        kmask = k < C
        attn_base = attn_ptr + bh * C * C
        w1_0 = tl.load(w1_ptr).to(tl.float32)
        w1_1 = tl.load(w1_ptr + 1).to(tl.float32)
        b1 = tl.load(b1_ptr).to(tl.float32)
        acc = tl.zeros((), dtype=tl.float32)
        for i in range(C):
            row = tl.load(
                attn_base + i * C + k, mask=kmask, other=0.0
            ).to(tl.float32)
            maxv = tl.max(tl.where(kmask, row, -float("inf")), axis=0)
            meanv = tl.sum(row, axis=0) / C
            if EMULATE_FP16:
                # Match the fp16 descriptor/linear/gelu rounding points of the
                # eager autocast graph closely.
                maxv = maxv.to(tl.float16).to(tl.float32)
                meanv = meanv.to(tl.float16).to(tl.float32)
            m = w1_0 * maxv + w1_1 * meanv + b1
            if EMULATE_FP16:
                m = m.to(tl.float16).to(tl.float32)
            g = 0.5 * m * (1.0 + tl.erf(m * 0.7071067811865476))
            if EMULATE_FP16:
                g = g.to(tl.float16).to(tl.float32)
            w2 = tl.load(w2_ptr + o * C + i).to(tl.float32)
            acc += g * w2
        b2 = tl.load(b2_ptr + o).to(tl.float32)
        acc += b2
        if EMULATE_FP16:
            acc = acc.to(tl.float16).to(tl.float32)
        tl.store(out_ptr + bh * C + o, acc)


# ---------------------------------------------------------------------------
# torch.library wrappers
# ---------------------------------------------------------------------------

if _HAVE_TRITON:

    @torch.library.custom_op("realviformer::flow_warp", mutates_args=())
    def _flow_warp_op(
        x: torch.Tensor,
        flow: torch.Tensor,
        padding_mode: int,
        memory_format: int,
    ) -> torch.Tensor:
        assert x.ndim == 4 and flow.ndim == 4
        n, c, h, w = x.shape
        out = torch.empty_like(x)
        hw = h * w
        block = 256
        grid = (triton.cdiv(hw, block), n)
        with torch.cuda.device(x.device):
            _flow_warp_kernel[grid](
                x, flow, out,
                hw, h, w, c,
                memory_format=memory_format,
                padding_mode=padding_mode,
                BLOCK=block,
                num_warps=4,
            )
        return out

    @_flow_warp_op.register_fake
    def _flow_warp_op_fake(x, flow, padding_mode, memory_format):
        return torch.empty_like(x)

    @torch.library.custom_op("realviformer::finalize_output", mutates_args=())
    def _finalize_output_op(
        conv_last: torch.Tensor,
        base: torch.Tensor,
        idx_y0: torch.Tensor,
        idx_y1: torch.Tensor,
        wy: torch.Tensor,
        idx_x0: torch.Tensor,
        idx_x1: torch.Tensor,
        wx: torch.Tensor,
        crop_y: int,
        crop_x: int,
        out_h: int,
        out_w: int,
    ) -> torch.Tensor:
        assert conv_last.ndim == 3 and base.ndim == 3
        c, conv_h, conv_w = conv_last.shape
        in_h, in_w = base.shape[-2:]
        assert base.shape[0] == 3
        total = out_h * out_w * 3
        out = torch.empty((out_h, out_w, 3), dtype=torch.uint16, device=conv_last.device)
        block = 256
        grid = (triton.cdiv(total, block),)
        with torch.cuda.device(conv_last.device):
            _finalize_output_kernel[grid](
                conv_last, base, out,
                idx_y0, idx_y1, wy, idx_x0, idx_x1, wx,
                out_w, out_h, conv_w, conv_h, in_w, in_h,
                crop_y, crop_x, total,
                BLOCK=block,
                num_warps=4,
            )
        return out

    @_finalize_output_op.register_fake
    def _finalize_output_op_fake(
        conv_last, base, idx_y0, idx_y1, wy, idx_x0, idx_x1, wx,
        crop_y, crop_x, out_h, out_w,
    ):
        return torch.empty((out_h, out_w, 3), dtype=torch.uint16, device=conv_last.device)

    @torch.library.custom_op("realviformer::dwconv_gate", mutates_args=())
    def _dwconv_gate_op(
        x: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor,
        channels_last: int,
    ) -> torch.Tensor:
        assert x.ndim == 4 and weight.ndim == 4
        n, c2, h, w = x.shape
        hd = c2 // 2
        if x.is_contiguous():
            in_cl = 0
        elif x.is_contiguous(memory_format=torch.channels_last):
            in_cl = 1
        else:
            x = x.contiguous(memory_format=torch.channels_last)
            in_cl = 1
        if in_cl != channels_last:
            x = x.contiguous(memory_format=(
                torch.channels_last if channels_last else torch.contiguous_format
            ))
            in_cl = channels_last
        if channels_last:
            out = torch.empty(
                (n, hd, h, w), dtype=x.dtype, device=x.device,
                memory_format=torch.channels_last,
            )
        else:
            out = torch.empty((n, hd, h, w), dtype=x.dtype, device=x.device)
        total = out.numel()
        block = 256
        grid = (triton.cdiv(total, block),)
        with torch.cuda.device(x.device):
            _dwconv_gate_kernel[grid](
                x, weight, bias, out,
                total, w, h, hd,
                IN_CHANNELS_LAST=(in_cl != 0),
                OUT_CHANNELS_LAST=(channels_last != 0),
                BLOCK=block,
                num_warps=4,
            )
        return out

    @_dwconv_gate_op.register_fake
    def _dwconv_gate_op_fake(x, weight, bias, channels_last):
        n, c2, h, w = x.shape
        if channels_last:
            return torch.empty(
                (n, c2 // 2, h, w), dtype=x.dtype, device=x.device,
                memory_format=torch.channels_last,
            )
        return torch.empty((n, c2 // 2, h, w), dtype=x.dtype, device=x.device)

    @torch.library.custom_op("realviformer::mask_logits", mutates_args=())
    def _mask_logits_op(
        attn: torch.Tensor,
        w1: torch.Tensor,
        b1: torch.Tensor,
        w2: torch.Tensor,
        b2: torch.Tensor,
    ) -> torch.Tensor:
        assert attn.ndim == 4
        b, heads, c, c2 = attn.shape
        assert c == c2
        out = torch.empty((b, heads, c), dtype=attn.dtype, device=attn.device)
        grid = (b * heads * c,)
        with torch.cuda.device(attn.device):
            _mask_logits_kernel[grid](
                attn, w1, b1, w2, b2, out,
                c, C_OUT=c, BLOCK_C=64,
                EMULATE_FP16=(attn.dtype == torch.float16),
                num_warps=1,
            )
        return out

    @_mask_logits_op.register_fake
    def _mask_logits_op_fake(attn, w1, b1, w2, b2):
        b, heads, c, _ = attn.shape
        return torch.empty((b, heads, c), dtype=attn.dtype, device=attn.device)


def _mark_flexible_layout(op) -> None:
    tags = op._opoverload.tags
    fixed = torch._C.Tag.needs_fixed_stride_order
    flex = torch._C.Tag.flexible_layout
    if fixed in tags:
        tags.remove(fixed)
    if flex not in tags:
        tags.append(flex)


if _HAVE_TRITON:
    _mark_flexible_layout(_dwconv_gate_op)


# ---------------------------------------------------------------------------
# Public helpers with PyTorch fallbacks
# ---------------------------------------------------------------------------

def triton_flow_warp(x: torch.Tensor, flow: torch.Tensor, padding_mode: str):
    """Warp ``x`` using fp32 coordinate math and a fused fp16/feature pass."""
    if (
        not _HAVE_TRITON
        or not x.is_cuda
        or flow.device != x.device
        or x.ndim != 4
        or flow.ndim != 4
        or flow.shape[1:3] != x.shape[-2:]
        or flow.shape[-1] != 2
        or padding_mode not in ("zeros", "border")
    ):
        return None
    n, c, h, w = x.shape
    hw = h * w
    # Accept either a contiguous [N,H,W,2] flow or the permuted view of a
    # contiguous [N,2,H,W] flow (the common case in the model).
    if flow.stride(-1) == 1 and (
        flow.is_contiguous() or flow.stride() == (hw * 2, w * 2, 2, 1)
    ):
        memfmt = 0
        flow_arg = flow
    elif flow.stride() == (2 * hw, w, 1, hw):
        memfmt = 1
        flow_arg = flow
    else:
        flow_arg = flow.contiguous()
        if flow_arg.stride(-1) == 1:
            memfmt = 0
        else:
            return None
    x_arg = x if x.is_contiguous() else x.contiguous()
    return _flow_warp_op(
        x_arg, flow_arg, 1 if padding_mode == "border" else 0, memfmt
    )


def make_base_tables(
    input_h: int,
    input_w: int,
    crop_y: int,
    crop_x: int,
    out_h: int,
    out_w: int,
    device: torch.device,
) -> tuple[torch.Tensor, ...]:
    """Precompute bilinear ``F.interpolate(scale_factor=4, align_corners=False)``
    gather indices/weights for the active 4x crop."""
    def axis(in_dim: int, crop: int, out_dim: int):
        dst = torch.arange(out_dim, dtype=torch.float64) + crop
        src = (dst + 0.5) * 0.25 - 0.5
        src = torch.clamp(src, min=0.0)
        i0 = torch.floor(src).to(torch.int64)
        i0 = torch.clamp(i0, 0, in_dim - 1)
        i1 = torch.clamp(i0 + 1, 0, in_dim - 1)
        w = (src - i0.to(torch.float64)).to(torch.float32)
        return i0.to(torch.int32), i1.to(torch.int32), w

    iy0, iy1, wy = axis(input_h, crop_y, out_h)
    ix0, ix1, wx = axis(input_w, crop_x, out_w)
    return tuple(t.to(device) for t in (iy0, iy1, wy, ix0, ix1, wx))


def finalize_output(
    conv_last: torch.Tensor,
    base: torch.Tensor,
    tables: tuple[torch.Tensor, ...],
    crop_y: int,
    crop_x: int,
    out_h: int,
    out_w: int,
) -> torch.Tensor | None:
    if not _HAVE_TRITON or not conv_last.is_cuda or base.device != conv_last.device:
        return None
    iy0, iy1, wy, ix0, ix1, wx = tables
    conv = conv_last[0] if conv_last.ndim == 4 else conv_last
    base_t = base[0] if base.ndim == 4 else base
    conv = conv if conv.is_contiguous() else conv.contiguous()
    base_t = base_t if base_t.is_contiguous() else base_t.contiguous()
    assert conv.shape[0] == 3 and base_t.shape[0] == 3
    return _finalize_output_op(
        conv, base_t, iy0, iy1, wy, ix0, ix1, wx,
        crop_y, crop_x, out_h, out_w,
    )


def dwconv_gate(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
) -> torch.Tensor | None:
    if (
        not _HAVE_TRITON
        or not x.is_cuda
        or x.ndim != 4
        or weight.ndim != 4
        or weight.shape[1] != 1
        or weight.shape[2:] != (3, 3)
        or x.shape[1] != weight.shape[0]
        or weight.shape[0] % 2 != 0
        or x.dtype not in (torch.float16, torch.float32)
    ):
        return None
    n, c2, h, w_dim = x.shape
    w = weight.contiguous()
    b = bias.contiguous()
    if x.dtype == torch.float16 and w.dtype != torch.float16:
        w = w.half()
        b = b.half()
    elif x.dtype == torch.float32 and w.dtype != torch.float32:
        w = w.float()
        b = b.float()
    return _dwconv_gate_op(
        x, w, b, 1 if _PREFER_CHANNELS_LAST else 0
    )


def mask_logits(
    attn: torch.Tensor,
    w1: torch.Tensor,
    b1: torch.Tensor,
    w2: torch.Tensor,
    b2: torch.Tensor,
) -> torch.Tensor | None:
    if (
        not _HAVE_TRITON
        or not attn.is_cuda
        or attn.ndim != 4
        or attn.shape[-1] != attn.shape[-2]
        or attn.shape[-1] > 64
    ):
        return None
    attn = attn.contiguous()
    return _mask_logits_op(
        attn,
        w1.contiguous(),
        b1.contiguous(),
        w2.contiguous(),
        b2.contiguous(),
    )
