import torch
import triton
import triton.language as tl
import pytest

from triton_kernels.swiglu import silu_mul_torch
from triton_kernels.swiglu_details._swiglu import _silu_mul_fn


# Drive the fused-epilogue device fn directly (what vLLM's matmul_ogs calls).
# Input is interleaved [g0, u0, g1, u1, ...]; output is silu(gate) * up.
@triton.jit
def _silu_mul_apply(In, Out, stride_im, stride_om, limit: tl.constexpr,
                    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    off_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    off_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    in_cols = pid_n * (2 * BLOCK_N) + tl.arange(0, 2 * BLOCK_N)
    a = tl.load(In + off_m[:, None] * stride_im + in_cols[None, :])
    out = _silu_mul_fn(a, limit)
    tl.store(Out + off_m[:, None] * stride_om + off_n[None, :], out)


@pytest.mark.parametrize("M, N_OUT", [(256, 512), (128, 1536)])
@pytest.mark.parametrize("limit", [None, 0.5, 7.0])
def test_silu_mul_fn(M, N_OUT, limit):
    device = "cuda"
    torch.manual_seed(0)
    x = torch.randn((M, 2 * N_OUT), device=device, dtype=torch.bfloat16)
    out = torch.empty((M, N_OUT), device=device, dtype=torch.float32)
    BLOCK_M, BLOCK_N = 32, 128
    assert M % BLOCK_M == 0 and N_OUT % BLOCK_N == 0
    grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N_OUT, BLOCK_N))
    _silu_mul_apply[grid](x, out, x.stride(0), out.stride(0), limit,
                          BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
    # fp32 reference on the same bf16-rounded inputs (isolate to exp/sigmoid impl diff)
    ref = silu_mul_torch(x.float(), limit=limit)
    torch.testing.assert_close(out, ref, atol=2e-2, rtol=2e-2)


# Sanity: with limit=None and up==1, silu_mul reduces to plain silu(gate).
def test_silu_mul_reduces_to_silu():
    device = "cuda"
    torch.manual_seed(1)
    M, N_OUT = 64, 256
    gate = torch.randn((M, N_OUT), device=device, dtype=torch.bfloat16)
    x = torch.empty((M, 2 * N_OUT), device=device, dtype=torch.bfloat16)
    x[..., ::2] = gate
    x[..., 1::2] = 1.0
    out = torch.empty((M, N_OUT), device=device, dtype=torch.float32)
    BLOCK_M, BLOCK_N = 32, 128
    grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N_OUT, BLOCK_N))
    _silu_mul_apply[grid](x, out, x.stride(0), out.stride(0), None,
                          BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
    ref = torch.nn.functional.silu(gate.float())
    torch.testing.assert_close(out, ref, atol=2e-2, rtol=2e-2)
