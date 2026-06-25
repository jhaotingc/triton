import torch
import pytest
from triton_kernels.matmul_ogs import matmul_ogs, FusedActivation, FnSpecs
from triton_kernels.swiglu import silu_mul_fn, silu_mul_torch


# Proves silu_mul_fn runs FUSED as a matmul_ogs epilogue (the vLLM path),
# vs the unfused reference: silu_mul_torch(matmul_ogs(...)).
@pytest.mark.parametrize("M, K, N", [(256, 512, 1024)])
@pytest.mark.parametrize("limit", [None, 7.0])
def test_silu_mul_fused_matmul_ogs(M, K, N, limit):
    torch.manual_seed(0)
    device = "cuda"
    x = torch.randn(M, K, device=device, dtype=torch.bfloat16)
    w = torch.randn(K, N, device=device, dtype=torch.bfloat16) / (K ** 0.5)
    act = FusedActivation(FnSpecs("silu_mul", silu_mul_fn, ("limit",)), (limit,), 2)
    y_fused = matmul_ogs(x, w, None, fused_activation=act)
    y_ref = silu_mul_torch(matmul_ogs(x, w, None).float(), limit=limit)
    assert y_fused.shape == (M, N // 2)
    torch.testing.assert_close(y_fused.float(), y_ref, atol=2e-2, rtol=2e-2)
