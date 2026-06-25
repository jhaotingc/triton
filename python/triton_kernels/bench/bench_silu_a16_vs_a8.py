from copy import deepcopy
import torch, triton_kernels, triton_kernels.swiglu
from triton_kernels.matmul_ogs import matmul_ogs, PrecisionConfig, FlexCtx, FnSpecs, FusedActivation
from triton_kernels.routing import routing
from triton_kernels.tensor_details import layout
from bench_utils import quantize_weight

dev = "cuda"
DIM1, INTER, E, A = 4096, 1536, 128, 8   # Qwen3-235B-A22B MoE
DIM2 = 2 * INTER
silu_act = FusedActivation(FnSpecs("silu_mul", triton_kernels.swiglu.silu_mul_fn, ("limit",)), (None,), 2)

torch.manual_seed(0)
wg = torch.randn((DIM1, E), device=dev); bg = torch.randn((E,), device=dev)
w1 = torch.randn((E, DIM1, DIM2), device=dev); b1 = torch.randn((E, DIM2), device=dev)
w2 = torch.randn((E, DIM2 // 2, DIM1), device=dev); b2 = torch.randn((E, DIM1), device=dev)
vl, vlo = layout.make_default_matmul_mxfp4_w_layout(mx_axis=1)
sl, slo = layout.make_default_matmul_mxfp4_w_scale_layout(mx_axis=1, num_warps=8)
opt = {"value_layout": vl, "value_layout_opts": vlo, "scale_layout": sl, "scale_layout_opts": slo}
wg, wgf, wgs = quantize_weight(wg, "bf16")
w1, w1f, w1s = quantize_weight(w1, "mx4", **deepcopy(opt))
w2, w2f, w2s = quantize_weight(w2, "mx4", **deepcopy(opt))
pcg = PrecisionConfig(flex_ctx=FlexCtx(rhs_data=wgf), weight_scale=wgs)
pc1 = PrecisionConfig(flex_ctx=FlexCtx(rhs_data=w1f), weight_scale=w1s)
pc2 = PrecisionConfig(flex_ctx=FlexCtx(rhs_data=w2f), weight_scale=w2s)

def a16(xb, rd, gi, si):
    h = matmul_ogs(xb, w1, b1, rd, gather_indx=gi, precision_config=pc1, fused_activation=silu_act)
    return matmul_ogs(h, w2, b2, rd, scatter_indx=si, precision_config=pc2)

def a8(xb, rd, gi, si):
    x8 = xb.to(torch.float8_e4m3fn)                       # fp8 activation in
    h = matmul_ogs(x8, w1, b1, rd, gather_indx=gi, precision_config=pc1, fused_activation=silu_act)
    h8 = h.to(torch.float8_e4m3fn)                        # fp8 intermediate for GEMM2
    return matmul_ogs(h8, w2, b2, rd, scatter_indx=si, precision_config=pc2)

def bench(fn, *a, warmup=20, iters=50):
    for _ in range(warmup): fn(*a)
    torch.cuda.synchronize()
    s = torch.cuda.Event(enable_timing=True); e = torch.cuda.Event(enable_timing=True); s.record()
    for _ in range(iters): fn(*a)
    e.record(); torch.cuda.synchronize(); return s.elapsed_time(e) / iters

def cos(p, q):
    p = p.float().flatten(); q = q.float().flatten()
    return (p @ q / (p.norm() * q.norm())).item()

print(f"{'tokens':>7} {'A16_ms':>9} {'A8_ms':>9} {'A8/A16':>8} {'cos(A8,A16)':>12}")
for m in [1, 16, 64, 256, 1024, 4096]:
    xb = torch.randn((m, DIM1), device=dev, dtype=torch.bfloat16)
    logits = matmul_ogs(xb, wg, bg, precision_config=pcg); rd, gi, si = routing(logits, A)
    y16 = a16(xb, rd, gi, si); y8 = a8(xb, rd, gi, si)
    t16 = bench(a16, xb, rd, gi, si); t8 = bench(a8, xb, rd, gi, si)
    print(f"{m:>7} {t16:>9.4f} {t8:>9.4f} {t16/t8:>7.2f}x {cos(y8, y16):>12.4f}")
