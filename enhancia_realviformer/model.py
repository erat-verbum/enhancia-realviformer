"""RealViformer model loading, optimized per-frame step and streaming inference."""
from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import torch
import torch.nn.functional as F

from archs.arch_util import flow_warp
from archs.realviformer_arch import RealViformer, scale_qk_convs
from archs.triton_ops import (
    finalize_output,
    make_base_tables,
    set_prefer_channels_last,
    triton_available,
)

from .errors import ChunkAborted
from .media import Layout

FLOW_CHUNK_FRAMES = 16


def load_model(weights_path: Path, device: torch.device,
               fp16: bool = True) -> RealViformer:
    weights_path = Path(weights_path)
    if not weights_path.is_file():
        raise FileNotFoundError(f"RealViformer weights not found: {weights_path}")
    model = RealViformer(
        num_feat=48,
        num_blocks=[2, 3, 4, 1],
        spynet_path=None,
        heads=[1, 2, 4],
        ffn_expansion_factor=2.66,
        merge_head=2,
        bias=False,
        LayerNorm_type="BiasFree",
        ch_compress=True,
        squeeze_factor=[4, 4, 4],
        masked=True,
    )
    checkpoint = torch.load(str(weights_path), map_location="cpu")
    state = checkpoint.get("params_ema", checkpoint.get("params", checkpoint))
    model.load_state_dict(state, strict=False)
    model.to(device).eval()
    if fp16:
        model.half()
        # Keep SPyNet's image normalization constants in fp32 to match the
        # reference preprocessing without extra casts in the model convs.
        model.spynet.mean = model.spynet.mean.float()
        model.spynet.std = model.spynet.std.float()
        scale_qk_convs(model, 0.015625)
    return model


def _reduce_concat_conv(module: torch.nn.Conv2d, a: torch.Tensor,
                        b: torch.Tensor) -> torch.Tensor:
    """Apply a 1x1 conv to cat([a,b]) without materializing the concat."""
    w = module.weight
    ca = a.shape[1]
    out = F.conv2d(a, w[:, :ca], module.bias)
    out2 = F.conv2d(b, w[:, ca:])
    out.add_(out2)
    return out


def step_frame(model: RealViformer, x_i: torch.Tensor, feat_prop: torch.Tensor | None,
               flow: torch.Tensor | None, return_prebase: bool = False):
    b, c, h, w = x_i.shape
    if feat_prop is None:
        feat_prop = x_i.new_zeros(b, model.num_feat, h, w)
    feat_shallow = model.shallow_extraction(x_i)
    if flow is not None:
        feat_prop = flow_warp(feat_prop, flow.permute(0, 2, 3, 1))
    feat_prop = model.attn_merge(feat_shallow, feat_prop)

    out_enc_level1 = model.encoder_level1(feat_prop)
    out_enc_level2 = model.encoder_level2(model.down1_2(out_enc_level1))
    latent = model.latent(model.down2_3(out_enc_level2))

    inp_dec_level2 = _reduce_concat_conv(
        model.reduce_chan_level2, model.up3_2(latent), out_enc_level2
    )
    out_dec_level2 = model.decoder_level2(inp_dec_level2)

    inp_dec_level1 = model.up2_1(out_dec_level2)
    inp_dec_level1 = torch.cat([inp_dec_level1, out_enc_level1], 1)
    out_dec_level1 = model.decoder_level1(inp_dec_level1)

    out = model.refinement(out_dec_level1)
    feat_prop = model.compress(out)
    out = model.lrelu(model.pixel_shuffle(model.upconv1(out)))
    out = model.lrelu(model.pixel_shuffle(model.upconv2(out)))
    out = model.lrelu(model.conv_hr(out))
    out = model.conv_last(out)
    if return_prebase:
        return out, feat_prop
    out = out + F.interpolate(x_i, scale_factor=4, mode="bilinear", align_corners=False)
    return out, feat_prop


class _CompiledStep(torch.nn.Module):
    def __init__(self, model: RealViformer):
        super().__init__()
        self.model = model

    def forward(self, x_i: torch.Tensor, feat_prop: torch.Tensor, flow: torch.Tensor):
        return step_frame(self.model, x_i, feat_prop, flow, return_prebase=True)


def warmup_compile_step(
    model: RealViformer,
    device: torch.device,
    in_h: int,
    in_w: int,
    fp16: bool,
    compile_mode: str = "default",
) -> tuple[float, torch.nn.Module]:
    wrapper = _CompiledStep(model).to(device).eval()
    set_prefer_channels_last(compile_mode != "default")
    compiled = torch.compile(wrapper, mode=compile_mode)
    autocast_dtype = torch.float16 if fp16 else None
    ctx_enabled = autocast_dtype is not None
    with torch.inference_mode():
        with torch.autocast("cuda", dtype=autocast_dtype, enabled=ctx_enabled):
            xw = torch.zeros(1, 3, in_h, in_w, device=device)
            seq = torch.zeros(1, 2, 3, in_h, in_w, device=device)
            flow = model.get_flow(seq)[:, 0].clone(
                memory_format=torch.contiguous_format
            )
            _, feat = step_frame(model, xw, None, None)
            feat = feat.contiguous()
            torch.cuda.synchronize(device)
            t0 = time.time()
            compiled(xw, feat, flow)
            for _ in range(2):
                compiled(xw, feat, flow)
            torch.cuda.synchronize(device)
            compile_seconds = time.time() - t0
    del xw, seq, flow, feat
    torch.cuda.empty_cache()
    return compile_seconds, compiled


class _GraphRunner:
    def __init__(self, graph, static_x, static_feat, static_flow,
                 static_out, static_feat_out, fp16: bool):
        self.graph = graph
        self.static_x = static_x
        self.static_feat = static_feat
        self.static_flow = static_flow
        self.static_out = static_out
        self.static_feat_out = static_feat_out
        self.fp16 = fp16

    def __call__(self, x_i: torch.Tensor, feat_prop: torch.Tensor,
                 flow: torch.Tensor):
        self.static_x.copy_(x_i)
        self.static_feat.copy_(feat_prop)
        self.static_flow.copy_(flow)
        self.graph.replay()
        return self.static_out, self.static_feat_out


def _try_capture_cuda_graph(
    compiled: torch.nn.Module,
    model: RealViformer,
    layout: Layout,
    device: torch.device,
    fp16: bool,
):
    """Capture the compiled per-frame step with static buffers, if available."""
    if device.type != "cuda":
        return None
    in_h, in_w = layout.model_h, layout.model_w
    feat_dtype = torch.float16 if fp16 else torch.float32
    static_x = torch.zeros(1, 3, in_h, in_w, device=device, dtype=torch.float32)
    static_feat = torch.zeros(1, model.num_feat, in_h, in_w, device=device, dtype=feat_dtype)
    static_flow = torch.zeros(1, 2, in_h, in_w, device=device, dtype=torch.float32)
    autocast_dtype = torch.float16 if fp16 else torch.float32
    stream = torch.cuda.Stream(device=device)
    try:
        torch.cuda.synchronize(device)
        stream.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(stream):
            with torch.inference_mode(), torch.autocast(
                "cuda", dtype=autocast_dtype, enabled=fp16
            ):
                for _ in range(3):
                    compiled(static_x, static_feat, static_flow)
        torch.cuda.current_stream(device).wait_stream(stream)
        torch.cuda.synchronize(device)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            with torch.inference_mode(), torch.autocast(
                "cuda", dtype=autocast_dtype, enabled=fp16
            ):
                static_out, static_feat_out = compiled(
                    static_x, static_feat, static_flow
                )
        torch.cuda.synchronize(device)
        return _GraphRunner(
            graph, static_x, static_feat, static_flow,
            static_out, static_feat_out, fp16,
        )
    except Exception as exc:
        print(f"CUDA graph capture unavailable, using compiled step: {exc}",
              flush=True)
        try:
            torch.cuda.synchronize(device)
        except Exception:
            pass
        return None


class _SpyNetSequence(torch.nn.Module):
    def __init__(self, spynet):
        super().__init__()
        self.spynet = spynet

    def forward(self, x: torch.Tensor):
        return self.spynet.forward_sequence(x)


@dataclass
class ModelRuntime:
    model: RealViformer
    compiled_step: torch.nn.Module | None
    device: torch.device
    fp16: bool
    graph_step: object | None = None
    base_tables: tuple[torch.Tensor, ...] | None = None
    compiled_spynet: torch.nn.Module | None = None


def _compute_flows(runtime: ModelRuntime, x: torch.Tensor) -> torch.Tensor:
    """Estimate flows for consecutive frames, using compiled SPyNet if set."""
    n = int(x.shape[1])
    if n < 2:
        return runtime.model.get_flow(x)
    compiled = runtime.compiled_spynet
    if compiled is None or n > FLOW_CHUNK_FRAMES + 1:
        return runtime.model.get_flow(x)
    if n < FLOW_CHUNK_FRAMES + 1:
        pad_n = FLOW_CHUNK_FRAMES + 1 - n
        pad = x[:, -1:].expand(-1, pad_n, -1, -1, -1)
        x_in = torch.cat([x, pad], dim=1)
    else:
        x_in = x
    flows = compiled(x_in)
    return flows[:, : n - 1]


def create_runtime(
    weights_path: Path,
    layout: Layout,
    device_name: str = "cuda:0",
    *,
    fp16: bool = True,
    compile_step: bool = True,
    compile_mode: str = "auto",
    cuda_graph: bool = True,
    spynet_compile: bool = True,
    total_packets: int = 0,
) -> tuple[ModelRuntime, dict]:
    """Load the model and optional compiled/graphed execution path."""
    device = torch.device(device_name)
    model = load_model(weights_path, device, fp16=fp16)
    compiled_step = None
    compile_s = 0.0
    resolved_mode = compile_mode
    if compile_step:
        if resolved_mode == "auto":
            resolved_mode = (
                "max-autotune-no-cudagraphs"
                if total_packets >= 9000 else "default"
            )
        compile_s, compiled_step = warmup_compile_step(
            model, device, layout.model_h, layout.model_w, fp16,
            compile_mode=resolved_mode,
        )
    graph_step = None
    if compiled_step is not None and device.type == "cuda" and cuda_graph:
        graph_step = _try_capture_cuda_graph(
            compiled_step, model, layout, device, fp16
        )
    compiled_spynet = None
    if compile_step and device.type == "cuda" and spynet_compile:
        spynet_mod = _SpyNetSequence(model.spynet).to(device).eval()
        compiled_spynet = torch.compile(spynet_mod, mode="default")
        autocast_dtype = torch.float16 if fp16 else torch.float32
        with torch.inference_mode(), torch.autocast(
            "cuda", dtype=autocast_dtype, enabled=fp16
        ):
            warm_seq = torch.zeros(
                1, FLOW_CHUNK_FRAMES + 1, 3,
                layout.model_h, layout.model_w, device=device,
            )
            compiled_spynet(warm_seq)
            compiled_spynet(warm_seq)
        torch.cuda.synchronize(device)
        del warm_seq
    base_tables = None
    if device.type == "cuda" and triton_available():
        base_tables = make_base_tables(
            layout.model_h, layout.model_w,
            layout.pad_h * 4, layout.pad_w * 4,
            layout.model_out_h, layout.model_out_w,
            device,
        )
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    runtime = ModelRuntime(
        model=model,
        compiled_step=compiled_step,
        device=device,
        fp16=fp16,
        graph_step=graph_step,
        base_tables=base_tables,
        compiled_spynet=compiled_spynet,
    )
    info = {
        "compile_seconds": compile_s,
        "compile_mode": resolved_mode if compile_step else "eager",
    }
    return runtime, info


def release_runtime(runtime: ModelRuntime | None) -> None:
    """Drop model/compile/CUDA-graph references and free cached GPU memory."""
    if runtime is None:
        return
    device = runtime.device
    try:
        if device.type == "cuda":
            torch.cuda.synchronize(device)
    except Exception:
        pass
    runtime.model = None
    runtime.compiled_step = None
    runtime.graph_step = None
    runtime.base_tables = None
    runtime.compiled_spynet = None
    import gc

    gc.collect()
    if device.type == "cuda":
        try:
            torch.cuda.empty_cache()
        except Exception:
            pass


@torch.inference_mode()
def run_chunk_inference(
    runtime: ModelRuntime,
    layout: Layout,
    batches,
    writer,
    leadin_frames: int,
    feat_prop: torch.Tensor | None = None,
    prev_frame: torch.Tensor | None = None,
    abort_check: Callable[[], bool] | None = None,
) -> tuple[int, int, torch.Tensor | None, torch.Tensor | None]:
    """Stream one resumable chunk through RealViformer."""
    model = runtime.model
    compiled_step = runtime.compiled_step
    graph_step = runtime.graph_step
    device = runtime.device
    autocast_dtype = torch.float16 if runtime.fp16 else torch.float32
    ctx_enabled = runtime.fp16
    processed = 0
    emitted = 0
    out_h, out_w = layout.model_out_h, layout.model_out_w
    crop_y, crop_x = layout.pad_h * 4, layout.pad_w * 4
    with torch.autocast(device_type=device.type, dtype=autocast_dtype,
                        enabled=ctx_enabled):
        for batch_uint8 in batches:
            if (batch_uint8.ndim != 5 or batch_uint8.shape[0] != 1
                    or batch_uint8.shape[2] != 3
                    or tuple(batch_uint8.shape[-2:]) != (layout.input_h, layout.input_w)):
                raise RuntimeError(
                    f"Unexpected input batch shape: {tuple(batch_uint8.shape)}"
                )
            batch = batch_uint8.to(device, non_blocking=True).float().div_(255.0)
            n = int(batch.shape[1])
            if n == 0:
                continue
            if layout.pad_w or layout.pad_h:
                b, n2, c, h, w = batch.shape
                batch = F.pad(
                    batch.reshape(b * n2, c, h, w),
                    (layout.pad_w, 0, layout.pad_h, 0),
                    mode="reflect",
                ).reshape(b, n2, c, layout.model_h, layout.model_w)
            flows = None
            seq = None
            if prev_frame is None:
                if n > 1:
                    flows = _compute_flows(runtime, batch)
            else:
                seq = torch.cat([prev_frame, batch], dim=1)
                flows = _compute_flows(runtime, seq)
            had_prev = prev_frame is not None
            for j in range(n):
                if abort_check is not None and abort_check():
                    raise ChunkAborted()
                x_i = batch[0, j].unsqueeze(0)
                if not x_i.is_contiguous():
                    x_i = x_i.contiguous()
                if not had_prev:
                    flow = None if j == 0 else flows[:, j - 1]
                else:
                    flow = flows[:, j]
                if compiled_step is not None and flow is not None:
                    if feat_prop is None:
                        raise RuntimeError("compiled step called before initial frame")
                    if not flow.is_contiguous():
                        flow = flow.contiguous()
                    if graph_step is not None:
                        conv_out, feat_prop = graph_step(x_i, feat_prop, flow)
                    else:
                        conv_out, feat_prop = compiled_step(
                            x_i, feat_prop.contiguous(), flow
                        )
                else:
                    conv_out, feat_prop = step_frame(
                        model, x_i, feat_prop, flow, return_prebase=True
                    )
                processed += 1
                if processed > leadin_frames:
                    out_q = None
                    if runtime.base_tables is not None and conv_out.is_cuda:
                        out_q = finalize_output(
                            conv_out, x_i, runtime.base_tables,
                            crop_y, crop_x, out_h, out_w,
                        )
                    if out_q is not None:
                        writer.append_quantized_gpu(out_q)
                    else:
                        out = conv_out + F.interpolate(
                            x_i, scale_factor=4, mode="bilinear",
                            align_corners=False,
                        )
                        if layout.pad_w or layout.pad_h:
                            out = out[..., crop_y:, crop_x:]
                        if (out.shape[-2], out.shape[-1]) != (out_h, out_w):
                            raise RuntimeError(
                                f"Unexpected model output shape {tuple(out.shape)}; "
                                f"expected 1x3x{out_h}x{out_w}"
                            )
                        writer.append_frame_gpu(out)
                    emitted += 1
            prev_frame = batch[:, -1:].contiguous()
            del batch, flows, seq
    return processed, emitted, feat_prop, prev_frame
