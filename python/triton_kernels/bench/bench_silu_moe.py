"""Fused vs unfused OAI Triton MoE benchmark at Qwen3-235B-A22B dims.
Mimics before (unfused: GEMM1 -> separate activation kernel -> GEMM2) vs
after (fused: GEMM1 with silu_mul epilogue -> GEMM2). MXFP4 weights.
Run from the triton_kernels/bench dir."""
from copy import deepcopy
import torch
import triton_kernels
import triton_kernels.swiglu
from triton_kernels.swiglu import swiglu as swiglu_standalone
from triton_kernels.swiglu import PrecisionConfig as SwigluPC
from triton_kernels.matmul_ogs import (
    matmul_ogs, PrecisionConfig, FlexCtx, FnSpecs, FusedActivation,
)
from triton_kernels.routing import routing
from triton_kernels.tensor_details import layout
from bench_utils import quantize_weight

dev = "cuda"
# Qwen3-235B-A22B MoE: hidden=4096, moe_intermediate=1536, 128 experts, top-8
DIM1 = 4096          # hidden
INTER = 1536         # moe_intermediate
DIM2 = 2 * INTER     # gate+up = 3072
E, A = 128, 8
W_DTYPE = "mx4"

# fused SILU epilogue (limit=None -> no clamp, Qwen3)
silu_act = FusedActivation(
    FnSpecs("silu_mul", triton_kernels.swiglu.silu_mul_fn, ("limit",)), (None,), 2
)

def build():
    torch.manual_seed(0)
    wg = torch.randn((DIM1, E), device=dev)
    bg = torch.randn((E,), device=dev)
    w1 = torch.randn((E, DIM1, DIM2), device=dev)
    b1 = torch.randn((E, DIM2), device=dev)
    w2 = torch.randn((E, DIM2 // 2, DIM1), device=dev)
    b2 = torch.randn((E, DIM1), device=dev)
    opt1 = {}
    if W_DTYPE == "mx4":
        vl, vlo = layout.make_default_matmul_mxfp4_w_layout(mx_axis=1)
        sl, slo = layout.make_default_matmul_mxfp4_w_scale_layout(mx_axis=1, num_warps=8)
        opt1 = {"value_layout": vl, "value_layout_opts": vlo,
                "scale_layout": sl, "scale_layout_opts": slo}
    opt2 = deepcopy(opt1)
    wg, wgf, wgs = quantize_weight(wg, "bf16")
    w1, w1f, w1s = quantize_weight(w1, W_DTYPE, **opt1)
    w2, w2f, w2s = quantize_weight(w2, W_DTYPE, **opt2)
    pcg = PrecisionConfig(flex_ctx=FlexCtx(rhs_data=wgf), weight_scale=wgs)
    pc1 = PrecisionConfig(flex_ctx=FlexCtx(rhs_data=w1f), weight_scale=w1s)
    pc2 = PrecisionConfig(flex_ctx=FlexCtx(rhs_data=w2f), weight_scale=w2s)
    return dict(wg=wg, bg=bg, pcg=pcg, w1=w1, b1=b1, pc1=pc1, w2=w2, b2=b2, pc2=pc2)

W = build()

def route(x):
    logits = matmul_ogs(x, W["wg"], W["bg"], precision_config=W["pcg"])
    return routing(logits, A)

def fused(x):
    rdata, gidx, sidx = route(x)
    h = matmul_ogs(x, W["w1"], W["b1"], rdata, gather_indx=gidx,
                   precision_config=W["pc1"], fused_activation=silu_act)
    return matmul_ogs(h, W["w2"], W["b2"], rdata, scatter_indx=sidx, precision_config=W["pc2"])

def unfused(x):
    rdata, gidx, sidx = route(x)
    h = matmul_ogs(x, W["w1"], W["b1"], rdata, gather_indx=gidx, precision_config=W["pc1"])
    # separate activation kernel (2N -> N), representative of the "before" path
    h = swiglu_standalone(h, 1.0, SwigluPC(limit=None), rdata)
    return matmul_ogs(h, W["w2"], W["b2"], rdata, scatter_indx=sidx, precision_config=W["pc2"])

def bench(fn, x, warmup=20, iters=50):
    for _ in range(warmup):
        fn(x)
    torch.cuda.synchronize()
    s = torch.cuda.Event(enable_timing=True); e = torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(iters):
        fn(x)
    e.record(); torch.cuda.synchronize()
    return s.elapsed_time(e) / iters  # ms

print(f"{'tokens':>8} {'unfused_ms':>12} {'fused_ms':>12} {'speedup':>9}")
for m in [1, 4, 16, 64, 256, 1024, 4096]:
    x = torch.randn((m, DIM1), device=dev, dtype=torch.bfloat16)
    tu = bench(unfused, x)
    tf = bench(fused, x)
    print(f"{m:>8} {tu:>12.4f} {tf:>12.4f} {tu/tf:>8.2f}x")
