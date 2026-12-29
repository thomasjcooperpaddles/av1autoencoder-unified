#!/usr/bin/env python3
# =====================================================================
# av1_upscale_cuda.py   V0.320   2026-12-29
#
# Why it exists: the ncnn/Vulkan binary is from April 2022 and locked up the
# 5060 Ti hard. Blackwell wants 64 KB resource alignment, the old build uses
# 4 KB, and the result was a frozen card with no TDR, no bugcheck and no dump.
# CUDA is a different driver path and torch 2.9.1+cu128 has real sm_120
# kernels.
#
# WHY THIS EXISTS
#
# The ncnn/Vulkan binary the pipeline used is dated 2022-04-24, roughly
# three years older than the Blackwell silicon it now runs on. Blackwell
# requires 64 KB resource alignment where earlier architectures accepted
# 4 KB, and a mismatch there produces a GPU LOCKUP rather than a clean
# error - which matches this machine's freezes exactly: no TDR (no
# Display 4101), no bugcheck, no minidump, an Event 153 storm, and a
# card sitting cold because it is stuck rather than working.
#
# CUDA is a completely different driver path, and torch 2.11.0+cu128
# (2.9.1+cu128 until 0.313) carries real sm_120 kernels.
#
# WHY THE NETWORKS ARE DEFINED HERE
#
# Not via the `realesrgan` / `basicsr` pip packages. basicsr imports
# torchvision.transforms.functional_tensor, which modern torchvision
# removed, so that chain breaks on any current install. The two
# architectures Real-ESRGAN actually uses are small and stable, and
# defining them here removes a fragile dependency from the one path
# that has to work. The weights are the official released .pth files
# and are loaded STRICTLY - a key mismatch means the architecture is
# wrong and it fails loudly rather than producing quiet rubbish.
#
# INTERFACE
#
# Deliberately the same shape as realesrgan-ncnn-vulkan so the pipeline
# call site barely changes:
#
#   -i INDIR  -o OUTDIR  -n MODEL  -s SCALE  -t TILE  -g GPUID
#
# plus --json-metrics, which the pipeline reads to log per-chunk
# telemetry.
# =====================================================================
import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

VERSION = "0.320"

# Official download spot for each model's weights.
MODEL_URLS = {
    "realesr-animevideov3":
        "https://github.com/xinntao/Real-ESRGAN/releases/download/"
        "v0.2.5.0/realesr-animevideov3.pth",
    "realesrgan-x4plus":
        "https://github.com/xinntao/Real-ESRGAN/releases/download/"
        "v0.1.0/RealESRGAN_x4plus.pth",
    "realesrgan-x4plus-anime":
        "https://github.com/xinntao/Real-ESRGAN/releases/download/"
        "v0.2.2.4/RealESRGAN_x4plus_anime_6B.pth",
    "realesr-general-x4v3":
        "https://github.com/xinntao/Real-ESRGAN/releases/download/"
        "v0.2.5.0/realesr-general-x4v3.pth",
}

# Which network each model is, by name. This used to be a substring guess and
# general-x4v3 matched nothing, so it got built as a 23 block RRDB. Only the
# strict weight load caught it. Values are from inference_realesrgan.py.
MODEL_ARCH = {
    "realesr-animevideov3": ("srvgg", {"num_conv": 16}),
    "realesr-general-x4v3": ("srvgg", {"num_conv": 32}),
    "realesrgan-x4plus": ("rrdb", {"num_block": 23}),
    "realesrgan-x4plus-anime": ("rrdb", {"num_block": 6}),
}

# Everything here is a native x4 network. ncnn had x2/x3 weights for
# animevideov3, PyTorch doesn't, so a smaller output is a resize after the
# x4 pass. Scale buys less here than it did on ncnn.
NATIVE_SCALE = 4


def _torch():
    import torch
    return torch


# The networks. SRVGG is the small fast one, RRDB the heavy x4plus one and it
# stays on PyTorch, a TensorRT build for it needs too much memory.
def build_srvgg(num_feat=64, num_conv=16, upscale=4):
    torch = _torch()
    import torch.nn as nn

    class SRVGGNetCompact(nn.Module):
        def __init__(self):
            super().__init__()
            self.upscale = upscale
            body = [nn.Conv2d(3, num_feat, 3, 1, 1),
                    nn.PReLU(num_parameters=num_feat)]
            for _ in range(num_conv):
                body.append(nn.Conv2d(num_feat, num_feat, 3, 1, 1))
                body.append(nn.PReLU(num_parameters=num_feat))
            body.append(nn.Conv2d(num_feat, 3 * upscale * upscale, 3, 1, 1))
            self.body = nn.Sequential(*body)
            self.upsampler = nn.PixelShuffle(upscale)

        def forward(self, x):
            out = self.upsampler(self.body(x))
            out += nn.functional.interpolate(
                x, scale_factor=self.upscale, mode="nearest")
            return out

    return SRVGGNetCompact()


def build_rrdb(num_feat=64, num_block=23, num_grow_ch=32):
    torch = _torch()
    import torch.nn as nn

    class ResidualDenseBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv1 = nn.Conv2d(num_feat, num_grow_ch, 3, 1, 1)
            self.conv2 = nn.Conv2d(num_feat + num_grow_ch, num_grow_ch,
                                   3, 1, 1)
            self.conv3 = nn.Conv2d(num_feat + 2 * num_grow_ch, num_grow_ch,
                                   3, 1, 1)
            self.conv4 = nn.Conv2d(num_feat + 3 * num_grow_ch, num_grow_ch,
                                   3, 1, 1)
            self.conv5 = nn.Conv2d(num_feat + 4 * num_grow_ch, num_feat,
                                   3, 1, 1)
            self.lrelu = nn.LeakyReLU(negative_slope=0.2, inplace=True)

        def forward(self, x):
            x1 = self.lrelu(self.conv1(x))
            x2 = self.lrelu(self.conv2(torch.cat((x, x1), 1)))
            x3 = self.lrelu(self.conv3(torch.cat((x, x1, x2), 1)))
            x4 = self.lrelu(self.conv4(torch.cat((x, x1, x2, x3), 1)))
            x5 = self.conv5(torch.cat((x, x1, x2, x3, x4), 1))
            return x5 * 0.2 + x

    class RRDB(nn.Module):
        def __init__(self):
            super().__init__()
            self.rdb1 = ResidualDenseBlock()
            self.rdb2 = ResidualDenseBlock()
            self.rdb3 = ResidualDenseBlock()

        def forward(self, x):
            return self.rdb3(self.rdb2(self.rdb1(x))) * 0.2 + x

    class RRDBNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv_first = nn.Conv2d(3, num_feat, 3, 1, 1)
            self.body = nn.Sequential(*[RRDB() for _ in range(num_block)])
            self.conv_body = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
            self.conv_up1 = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
            self.conv_up2 = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
            self.conv_hr = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
            self.conv_last = nn.Conv2d(num_feat, 3, 3, 1, 1)
            self.lrelu = nn.LeakyReLU(negative_slope=0.2, inplace=True)

        def forward(self, x):
            feat = self.conv_first(x)
            feat = feat + self.conv_body(self.body(feat))
            feat = self.lrelu(self.conv_up1(nn.functional.interpolate(
                feat, scale_factor=2, mode="nearest")))
            feat = self.lrelu(self.conv_up2(nn.functional.interpolate(
                feat, scale_factor=2, mode="nearest")))
            return self.conv_last(self.lrelu(self.conv_hr(feat)))

    return RRDBNet()


# Builds the right network for the model name and loads the weights strict.
# Optional fp16 and NHWC for the tensor cores.
def load_model(name, weights, device, half=True, log=print,
               channels_last=False):
    torch = _torch()
    kind, kw = MODEL_ARCH.get(name, (None, None))
    if kind is None:
        log("model %s is not in MODEL_ARCH; guessing its architecture"
            % name)
        if "animevideov3" in name:
            kind, kw = "srvgg", {"num_conv": 16}
        elif "anime" in name:
            kind, kw = "rrdb", {"num_block": 6}
        else:
            kind, kw = "rrdb", {"num_block": 23}
    net = build_srvgg(**kw) if kind == "srvgg" else build_rrdb(**kw)
    import io
    sd = torch.load(io.BytesIO(_file_bytes(weights)), map_location="cpu",
                    weights_only=True)
    # the released files wrap the weights under one of two keys
    for key in ("params_ema", "params"):
        if isinstance(sd, dict) and key in sd:
            sd = sd[key]
            break
    missing, unexpected = net.load_state_dict(sd, strict=False)
    if missing or unexpected:
        raise RuntimeError(
            "weights do not match the architecture for %s: %d missing, "
            "%d unexpected (first missing: %s, first unexpected: %s)"
            % (name, len(missing), len(unexpected),
               missing[0] if missing else "-",
               unexpected[0] if unexpected else "-"))
    net.eval()
    net = net.to(device)
    if half and device.type == "cuda":
        net = net.half()
    if channels_last and device.type == "cuda":
        net = net.to(memory_format=torch.channels_last)
    return net


# ---------------------------------------------------------------------
# TensorRT engine (0.294; trialled 2026-10-25)
# ---------------------------------------------------------------------
# The same network and the same weights, compiled by TensorRT into one
# engine for this card. MEASURED on the 5060 Ti against the shipping
# PyTorch fp16 path, tile 896:
#   realesr-general-x4v3   2.9-4.0x faster, 59.7-63.3 dB vs PROD,
#                          about 3 dB further from fp32 truth than PROD
#   realesr-animevideov3   2.8-4.2x faster, 63.4-67.8 dB vs PROD,
#                          about 1 dB further from fp32 truth
# TensorRT 11 networks are strongly typed: an fp16 network may use fp16
# accumulation, and 11.x has no per-layer precision control to stop it
# (10.x had one, but no 10.x build exists for Python 3.14). That is the
# whole of the precision cost. Installed from 0.313: tensorrt-cu12
# 11.5.0.63 (was 11.4.0.106); the flavour (cu12/cu13) is in the cache key.
#
# RULES, each from this project's history:
#  * The engine's largest input is tile + 2*pad, never the frame. An
#    unbounded profile made one build take 11 GB of video memory - the
#    2026-08-06 over-commit in a new form. Build memory is bounded by the
#    workspace limit AND checked against free memory before building.
#  * Its working memory comes from torch (USER_MANAGED), so the
#    per-process ceiling (--vram-pct) covers it like every other
#    allocation here. An OOM is the same catchable error, exit 3.
#  * Only SRVGGNetCompact. RRDB at the pipeline's tile wants 4.3 GB of
#    build workspace; it stays on PyTorch.
#  * Anything that goes wrong - no TensorRT, a failed build, a corrupt
#    cache, a patch outside the profile - falls back to PyTorch for that
#    call or that run, and says so. The engine must never fail a file.
TRT_PAD = 16
# One engine per model sized for the biggest tile (896). Keying it on the
# actual tile meant a fresh 20 s build for every new resolution. A 928 engine
# runs a 640x480 patch just as fast. A bigger sr_tile override gets its own.
TRT_PROFILE_TILE = 896
TRT_WORKSPACE_MB = 2048
TRT_BUILD_HEADROOM_MB = 3072


def trt_supported(name):
    return MODEL_ARCH.get(name, (None,))[0] == "srvgg"


class TrtShapeError(ValueError):
    pass


# Wraps the engine so it can be called like the torch model. A patch outside
# its shape range raises TrtShapeError and goes to torch instead.
class TrtNet:
    def __init__(self, engine, trt, device, info):
        torch = _torch()
        self.trt, self.engine, self.device, self.info = trt, engine, device, info
        strat = trt.ExecutionContextAllocationStrategy.USER_MANAGED
        self.ctx = engine.create_execution_context(strat)
        need = int(engine.device_memory_size_v2)
        self.mem = torch.empty(max(need, 256), dtype=torch.uint8,
                               device=device)
        self.ctx.set_device_memory(self.mem.data_ptr(), need)
        self.stream = torch.cuda.Stream(device)
        lo, _opt, hi = engine.get_tensor_profile_shape("x", 0)
        self.min_hw, self.max_hw = (lo[2], lo[3]), (hi[2], hi[3])
        info["device_memory_mb"] = round(need / 1048576.0, 1)
        self.fallbacks = 0

    def fits(self, h, w):
        return (self.min_hw[0] <= h <= self.max_hw[0]
                and self.min_hw[1] <= w <= self.max_hw[1])

    def __call__(self, x):
        torch = _torch()
        h, w = int(x.shape[2]), int(x.shape[3])
        if not self.fits(h, w):
            self.fallbacks += 1
            raise TrtShapeError("%dx%d outside the engine profile %s..%s"
                                % (w, h, self.min_hw, self.max_hw))
        x = x.half().contiguous()
        self.ctx.set_input_shape("x", (1, 3, h, w))
        y = torch.empty((1, 3, h * NATIVE_SCALE, w * NATIVE_SCALE),
                        device=self.device, dtype=torch.half)
        self.ctx.set_tensor_address("x", x.data_ptr())
        self.ctx.set_tensor_address("y", y.data_ptr())
        cur = torch.cuda.current_stream(self.device)
        self.stream.wait_stream(cur)
        if not self.ctx.execute_async_v3(self.stream.cuda_stream):
            raise RuntimeError("TensorRT execute_async_v3 failed")
        x.record_stream(self.stream)
        y.record_stream(self.stream)
        cur.wait_stream(self.stream)
        return y


# A whole file as bytes, read through a memory map.
def _file_bytes(path):
    """The file's bytes, without using the file position.

    A pooled drive was measured on 2026-12-24 losing the position of
    ordinary reads, so part of a file came twice, and torch refused this
    very weights file. Mapped reads name their position: 27 cold films
    read this way, none wrong.
    """
    import mmap
    if os.path.getsize(str(path)) == 0:
        return b""
    with open(str(path), "rb") as f, \
            mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as m:
        return m[:]


# First 16 hex digits of a file's SHA-256. Part of the engine cache key, so
# changed weights get a new engine.
def _sha16(path):
    import hashlib
    return hashlib.sha256(_file_bytes(path)).hexdigest()[:16]


# Which CUDA build of TensorRT is installed: "cu12", "cu13" or "cu?".
# Both are published under the same version number (11.5.0.63), so the
# version alone cannot tell their engines apart (0.313).
def _trt_flavour():
    import importlib.metadata as md
    for d in ("tensorrt_cu13", "tensorrt_cu12"):
        try:
            md.version(d)
            return d.rsplit("_", 1)[1]
        except md.PackageNotFoundError:
            pass
    return "cu?"


def load_trt(name, weights, device, tile, cache_dir, log=print):
    info = {"engine": "torch"}
    torch = _torch()
    if not trt_supported(name):
        info["trt_skipped"] = "%s is not an SRVGG network" % name
        return None, info
    if tile <= 0:
        info["trt_skipped"] = "untiled run; the engine is tile-bounded"
        return None, info
    try:
        import tensorrt as trt
    except Exception as e:
        info["trt_skipped"] = "tensorrt not importable: %s" % e
        return None, info
    try:
        import hashlib
        # The cache key names the model, the weights' hash, the profile size,
        # the TensorRT version and CUDA flavour, and the card's
        # architecture, so a change to any of them gets a new engine
        # (see README_HARDWARE.md, "What every card shares").
        cap = "sm_%d%d" % torch.cuda.get_device_capability(device)
        gpu = torch.cuda.get_device_name(device)
        side = max(tile, TRT_PROFILE_TILE) + 2 * TRT_PAD
        flavour = _trt_flavour()
        key = "%s_%s_fp16_p%d_trt%s_%s_%s" % (name, _sha16(weights), side,
                                               trt.__version__, flavour, cap)
        cache_dir = Path(cache_dir)
        cache_dir.mkdir(parents=True, exist_ok=True)
        plan_p = cache_dir / (key + ".engine")
        meta_p = cache_dir / (key + ".json")
        info.update({"trt_version": trt.__version__, "trt_flavour": flavour,
                     "engine_key": key})
        lg = trt.Logger(trt.Logger.ERROR)
        engine = None
        if plan_p.exists() and meta_p.exists():
            try:
                meta = json.loads(meta_p.read_text(encoding="utf-8"))
                b = _file_bytes(plan_p)
                if (meta.get("gpu") == gpu and meta.get("key") == key
                        and meta.get("sha256")
                        == hashlib.sha256(b).hexdigest()):
                    engine = trt.Runtime(lg).deserialize_cuda_engine(b)
                    info["engine_cached"] = engine is not None
                else:
                    info["engine_cache_rejected"] = "metadata mismatch"
            except Exception as e:
                info["engine_cache_rejected"] = "%s: %s" % (
                    type(e).__name__, e)
                engine = None
        if engine is None:
            free_b, _tot = torch.cuda.mem_get_info(device)
            if free_b / 1048576.0 < TRT_BUILD_HEADROOM_MB:
                info["trt_skipped"] = ("only %.0f MB free; a build needs %d"
                                       % (free_b / 1048576.0,
                                          TRT_BUILD_HEADROOM_MB))
                return None, info
            engine, build_s, plan = _build_trt(trt, lg, name, weights,
                                               device, side)
            if engine is None:
                info["trt_skipped"] = "engine build failed"
                return None, info
            meta = {"key": key, "gpu": gpu, "model": name, "side": side,
                    "trt_flavour": flavour,
                    "torch": getattr(torch, "__version__", "?"),
                    "built": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "build_s": round(build_s, 1),
                    "sha256": hashlib.sha256(plan).hexdigest()}
            for p, data in ((plan_p, plan),
                            (meta_p, json.dumps(meta, indent=1)
                             .encode("utf-8"))):
                part = p.with_name(p.name + ".part")
                part.write_bytes(data)
                os.replace(str(part), str(p))
            info["engine_build_s"] = round(build_s, 1)
            info["engine_cached"] = False
        net = TrtNet(engine, trt, device, info)
        info["engine"] = "tensorrt"
        return net, info
    except Exception as e:
        info["engine"] = "torch"
        info["trt_skipped"] = "%s: %s" % (type(e).__name__, e)
        return None, info


def _build_trt(trt, lg, name, weights, device, side):
    import io
    torch = _torch()
    net = load_model(name, weights, device, half=True)
    buf = io.BytesIO()
    x = torch.rand(1, 3, 64, 64, device=device).half()
    # The legacy (TorchScript) exporter, kept on purpose: dynamo=True would
    # change the graph TensorRT sees, which needs its own quality trial, and
    # needs onnxscript, which is not installed. Its DeprecationWarning is
    # kept off stderr (0.313). If a future torch drops the private
    # torch.jit._get_trace_graph this export uses, it raises here, the run
    # stays on torch (load_trt's except), and the fix is a dynamo=True
    # export plus a new trial.
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        warnings.simplefilter("ignore", FutureWarning)
        torch.onnx.export(net, x, buf, dynamo=False, opset_version=17,
                          input_names=["x"], output_names=["y"],
                          dynamic_axes={"x": {2: "h", 3: "w"},
                                        "y": {2: "H", 3: "W"}})
    del net
    torch.cuda.empty_cache()
    b = trt.Builder(lg)
    nw = b.create_network(
        1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    ps = trt.OnnxParser(nw, lg)
    if not ps.parse(buf.getvalue()):
        return None, 0.0, None
    cfg = b.create_builder_config()
    cfg.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE,
                              TRT_WORKSPACE_MB << 20)
    pr = b.create_optimization_profile()
    pr.set_shape("x", (1, 3, 16, 16), (1, 3, side, side), (1, 3, side, side))
    cfg.add_optimization_profile(pr)
    t = time.time()
    plan = b.build_serialized_network(nw, cfg)
    if plan is None:
        return None, 0.0, None
    plan = bytes(plan)
    eng = trt.Runtime(lg).deserialize_cuda_engine(plan)
    return eng, time.time() - t, plan


# Tiled inference. Tiles overlap so the seams don't show, and the x4 result is
# shrunk on the GPU to whatever size the pipeline asked for.
def gpu_resize(out, size):
    nnf = _torch().nn.functional
    w, h = size
    sh, sw = int(out.shape[-2]), int(out.shape[-1])
    if (sh, sw) == (h, w):
        return out
    return nnf.interpolate(out.float(), size=(h, w), mode="bicubic",
                           antialias=(h < sh or w < sw),
                           align_corners=False)


def upscale_one(net, img, device, tile, pad, half, scale=NATIVE_SCALE,
                out_size=None, channels_last=False, fallback=None):
    torch = _torch()
    import numpy as np
    h, w = img.shape[:2]
    x = torch.from_numpy(img).permute(2, 0, 1).unsqueeze(0)
    x = x.to(device).float().div_(255.0)
    if half and device.type == "cuda":
        x = x.half()
    if channels_last and device.type == "cuda":
        x = x.contiguous(memory_format=torch.channels_last)

    def run(patch):
        if fallback is not None:
            try:
                return net(patch)
            except TrtShapeError:
                return fallback(patch)
        return net(patch)

    out = torch.zeros((1, 3, h * scale, w * scale), device=device,
                      dtype=x.dtype)
    if tile <= 0:
        with torch.no_grad():
            out = run(x)
    else:
        n_y = int(math.ceil(h / tile))
        n_x = int(math.ceil(w / tile))
        for iy in range(n_y):
            for ix in range(n_x):
                y0, x0 = iy * tile, ix * tile
                y1, x1 = min(y0 + tile, h), min(x0 + tile, w)
                py0, px0 = max(0, y0 - pad), max(0, x0 - pad)
                py1, px1 = min(h, y1 + pad), min(w, x1 + pad)
                patch = x[:, :, py0:py1, px0:px1]
                with torch.no_grad():
                    o = run(patch)
                ty0 = (y0 - py0) * scale
                tx0 = (x0 - px0) * scale
                ty1 = ty0 + (y1 - y0) * scale
                tx1 = tx0 + (x1 - x0) * scale
                out[:, :, y0 * scale:y1 * scale,
                    x0 * scale:x1 * scale] = o[:, :, ty0:ty1, tx0:tx1]
    out = out.clamp_(0, 1)
    if out_size is not None:
        out = gpu_resize(out, out_size).clamp_(0, 1)
    out = out.mul_(255.0).round_()
    return out.squeeze(0).permute(1, 2, 0).to(torch.uint8).cpu().numpy()


# Entry point. Sets the memory and CPU limits, fetches weights if they're
# missing, loads the model and engine, then does one batch or stays resident
# and takes jobs from the pipeline.
def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Real-ESRGAN on CUDA. Same arguments as "
                    "realesrgan-ncnn-vulkan so it can stand in for it.")
    ap.add_argument("-i", dest="indir", default="")
    ap.add_argument("-o", dest="outdir", default="")
    ap.add_argument("--serve", action="store_true",
                    help="stay resident and take one job per line on "
                         "stdin as indir<TAB>outdir, writing a JSON "
                         "metrics line per job. Keeps the model and the "
                         "CUDA context alive across chunks.")
    ap.add_argument("-n", dest="model", default="realesr-animevideov3")
    ap.add_argument("-s", dest="scale", type=int, default=4)
    ap.add_argument("-t", dest="tile", type=int, default=0)
    ap.add_argument("--out-w", type=int, default=0,
                    help="exact output width. With --out-h this overrides "
                         "-s: the network runs at its native x4 and the "
                         "result is reduced ONCE, on the GPU, straight to "
                         "the size actually wanted. Reducing to x2 and "
                         "letting the caller scale back up to 1080 threw "
                         "away 38 pct of the detail the model produced.")
    ap.add_argument("--out-h", type=int, default=0,
                    help="exact output height; see --out-w")
    ap.add_argument("-g", dest="gpu", type=int, default=0)
    ap.add_argument("-f", dest="fmt", default="png")
    ap.add_argument("--models-dir", default="")
    ap.add_argument("--fp32", action="store_true",
                    help="full precision; half is the default and is "
                         "about twice as fast with no visible difference")
    ap.add_argument("--json-metrics", default="",
                    help="write per-run telemetry here")
    ap.add_argument("--vram-pct", type=float, default=98.0,
                    help="hard ceiling on this process's share of video "
                         "memory, as a percentage of the board. Never "
                         "100: the compositor and anything else on the "
                         "desktop need room, and an allocation that does "
                         "not fit does not fail politely on a GPU.")
    ap.add_argument("--pause-pct", type=float, default=0.0,
                    help="leave the card idle after every frame for this "
                         "share of the time the frame took, so the desktop "
                         "gets its turn (0.320). 0 runs flat out")
    ap.add_argument("--cpu-threads", type=int, default=0,
                    help="cap torch's CPU thread pool. 0 leaves it to "
                         "torch, which sizes itself to the whole machine")
    ap.add_argument("--io-threads", type=int, default=0,
                    help="image decode/encode workers. 0 picks half the "
                         "cores")
    ap.add_argument("--engine", choices=("torch", "trt"), default="torch",
                    help="trt: run the model as a TensorRT engine (SRVGG "
                         "models, tiled runs, fp16). Anything it cannot do "
                         "falls back to torch and says so in the metrics")
    ap.add_argument("--channels-last", action="store_true",
                    help="lay the torch model and its input out NHWC")
    ap.add_argument("--trt-cache", default="",
                    help="engine cache folder; default models_cuda\\trt_cache")
    a = ap.parse_args(argv)
    if not a.serve and not (a.indir and a.outdir):
        ap.error("-i and -o are required unless --serve is given")

    torch = _torch()
    import numpy as np
    from PIL import Image

    if not torch.cuda.is_available():
        print("CUDA is not available", file=sys.stderr)
        return 2
    device = torch.device("cuda:%d" % max(0, a.gpu))
    torch.backends.cudnn.benchmark = True

    vram_pct = max(10.0, min(98.0, float(a.vram_pct)))
    try:
        torch.cuda.set_per_process_memory_fraction(vram_pct / 100.0, device)
    except Exception as e:
        print("could not set the vram ceiling: %s" % e, file=sys.stderr)

    if a.cpu_threads > 0:
        try:
            torch.set_num_threads(a.cpu_threads)
        except Exception:
            pass

    mdir = Path(a.models_dir) if a.models_dir else \
        Path(__file__).resolve().parent / "models_cuda"
    mdir.mkdir(parents=True, exist_ok=True)
    weights = mdir / (a.model + ".pth")
    if not weights.exists():
        url = MODEL_URLS.get(a.model)
        if not url:
            print("no weights and no download URL for %s" % a.model,
                  file=sys.stderr)
            return 2
        print("fetching %s" % url, file=sys.stderr)
        import urllib.request
        part = weights.with_name(weights.name + ".part")
        try:
            urllib.request.urlretrieve(url, str(part))
            os.replace(str(part), str(weights))
        finally:
            if part.exists():
                try:
                    part.unlink()
                except OSError:
                    pass

    t_load = time.time()
    cl = bool(a.channels_last) and not a.fp32
    net = load_model(a.model, weights, device, half=not a.fp32,
                     channels_last=cl)

    tile = a.tile if a.tile > 0 else 0
    pad = 16 if tile else 0

    eng = {"engine": "torch", "channels_last": cl}
    run_net, fallback = net, None
    if a.engine == "trt":
        if a.fp32:
            eng["trt_skipped"] = "--fp32 asked for; the engine is fp16"
        else:
            cache = (Path(a.trt_cache) if a.trt_cache
                     else mdir / "trt_cache")
            trt_net, tinfo = load_trt(a.model, weights, device, tile, cache)
            eng.update(tinfo)
            if trt_net is not None:
                run_net, fallback = trt_net, net
    t_load = time.time() - t_load
    if eng.get("trt_skipped"):
        print("tensorrt not used: %s" % eng["trt_skipped"], file=sys.stderr)

    def run_batch(indir, outdir):
        if fallback is not None:
            run_net.fallbacks = 0
        m = _batch(run_net, device, torch, np, Image, indir, outdir, a,
                   tile, pad, vram_pct, t_load,
                   channels_last=(cl and fallback is None),
                   fallback=fallback)
        m.update(eng)
        if fallback is not None:
            m["trt_fallback_patches"] = getattr(run_net, "fallbacks", 0)
        return m

    if a.serve:
        hello = {"ready": True, "version": VERSION,
                 "device": torch.cuda.get_device_name(device),
                 "seconds_load": round(t_load, 3)}
        hello.update(eng)
        print(json.dumps(hello), flush=True)
        rc = 0
        for line in sys.stdin:
            line = line.strip()
            if not line:
                break
            parts = line.split("\t")
            if len(parts) != 2:
                print(json.dumps({"error": "expected indir<TAB>outdir"}),
                      flush=True)
                rc = 1
                continue
            try:
                m = run_batch(Path(parts[0]), Path(parts[1]))
            except Exception as e:
                name = type(e).__name__
                m = {"error": "%s: %s" % (name, e),
                     "oom": "OutOfMemory" in name}
                rc = 3 if m["oom"] else 1
            print(json.dumps(m), flush=True)
        return rc

    metrics = run_batch(Path(a.indir), Path(a.outdir))
    print(json.dumps(metrics))
    if a.json_metrics:
        try:
            Path(a.json_metrics).write_text(json.dumps(metrics, indent=1),
                                            encoding="utf-8")
        except OSError as e:
            print("could not write metrics: %s" % e, file=sys.stderr)
    return 0


# One chunk: frames load and save on worker threads, the GPU does the upscale
# in between, and timing and memory numbers come back for the log.
def _batch(net, device, torch, np, Image, indir, outdir, a, tile, pad,
           vram_pct=98.0, load_s=0.0, channels_last=False, fallback=None):
    t_start = time.time()
    outdir.mkdir(parents=True, exist_ok=True)
    files = sorted([p for p in indir.iterdir()
                    if p.suffix.lower() in (".png", ".jpg", ".jpeg",
                                            ".webp")])
    if not files:
        raise RuntimeError("no images in %s" % indir)

    t_infer = 0.0
    t_pause = 0.0
    pause = max(0.0, min(100.0, float(a.pause_pct))) / 100.0
    t_load = load_s
    n_done = 0
    torch.cuda.reset_peak_memory_stats(device)

    from concurrent.futures import ThreadPoolExecutor
    io_threads = (a.io_threads if a.io_threads > 0
                  else max(2, min(8, (os.cpu_count() or 4) // 2)))

    def _load(p):
        return p, np.asarray(Image.open(p).convert("RGB"))

    def _save(job):
        path, arr = job
        Image.fromarray(arr).save(path, compress_level=1)

    lead = max(2, io_threads)
    t_io_wait = 0.0
    with ThreadPoolExecutor(max_workers=io_threads) as ld, \
            ThreadPoolExecutor(max_workers=io_threads) as sv:
        pending = []
        inflight = []
        nxt = 0
        while nxt < min(lead, len(files)):
            inflight.append(ld.submit(_load, files[nxt]))
            nxt += 1
        while inflight:
            fut = inflight.pop(0)
            if nxt < len(files):
                inflight.append(ld.submit(_load, files[nxt]))
                nxt += 1
            t_w = time.time()
            p, img = fut.result()
            t_io_wait += time.time() - t_w
            while len(pending) >= lead:
                pending.pop(0).result()
            want = None
            if a.out_w > 0 and a.out_h > 0:
                want = (a.out_w, a.out_h)
            elif a.scale != NATIVE_SCALE:
                want = (max(1, int(round(img.shape[1] * a.scale))),
                        max(1, int(round(img.shape[0] * a.scale))))
            t0 = time.time()
            out = upscale_one(net, img, device, tile, pad, not a.fp32,
                              out_size=want, channels_last=channels_last,
                              fallback=fallback)
            torch.cuda.synchronize(device)
            took = time.time() - t0
            t_infer += took
            # The card is never held at 100 percent (0.320). Without a
            # gap the next frame starts at once and nvidia-smi read 99
            # percent for a third of a whole film (0.320, see --pause-pct).
            # The save goes to its thread first, so it uses the gap.
            pending.append(sv.submit(
                _save, (outdir / (p.stem + "." + a.fmt), out)))
            n_done += 1
            if pause > 0:
                t0 = time.time()
                time.sleep(took * pause)
                t_pause += time.time() - t0
        for f in pending:
            f.result()
    peak_vram = torch.cuda.max_memory_allocated(device) / 1048576.0

    total = time.time() - t_start
    metrics = {
        "backend": "cuda",
        "version": VERSION,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "device": torch.cuda.get_device_name(device),
        "capability": "sm_%d%d" % torch.cuda.get_device_capability(device),
        "model": a.model,
        "scale": a.scale,
        "native_scale": NATIVE_SCALE,
        "out_w": a.out_w,
        "out_h": a.out_h,
        "tile": tile,
        "precision": "fp32" if a.fp32 else "fp16",
        "frames": n_done,
        "seconds_total": round(total, 3),
        "seconds_model": round(t_infer, 3),
        "seconds_load": round(t_load, 3),
        "seconds_pause": round(t_pause, 3),
        "fps": round(n_done / total, 3) if total > 0 else 0,
        "fps_model_only": round(n_done / t_infer, 3) if t_infer > 0 else 0,
        "peak_vram_mb": round(peak_vram, 1),
        "vram_cap_pct": vram_pct,
        "vram_cap_mb": round(
            torch.cuda.get_device_properties(device).total_memory
            / 1048576.0 * vram_pct / 100.0, 1),
        "peak_vram_pct_of_board": round(
            100.0 * peak_vram /
            (torch.cuda.get_device_properties(device).total_memory
             / 1048576.0), 1),
        "cpu_threads": torch.get_num_threads(),
        "io_threads": io_threads,
        "io_wait_s": round(t_io_wait, 3),
    }
    return metrics


# Out of memory exits 3, anything else exits 1 with the traceback on stderr.
if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as e:
        name = type(e).__name__
        if "OutOfMemory" in name:
            print("OUT OF MEMORY: the tile does not fit under the "
                  "configured ceiling. %s" % e, file=sys.stderr)
            sys.exit(3)
        import traceback
        traceback.print_exc()
        sys.exit(1)
