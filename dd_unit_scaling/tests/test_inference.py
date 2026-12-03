# Unless explicitly stated otherwise all files in this repository are licensed under the Apache-2.0 License.
#
# This product includes software developed at Datadog (https://www.datadoghq.com/)
# Copyright 2026 Datadog, Inc.

import pytest
import torch

from dd_unit_scaling.functional import linear, residual_split


@pytest.mark.parametrize("mode", [torch.no_grad, torch.inference_mode])
def test_linear_preserves_forward_values_and_training_gradients(mode):
    x = torch.ones(4, 16, requires_grad=True)
    w = torch.ones(2, 16, requires_grad=True)
    b = torch.ones(2, requires_grad=True)

    with mode():
        actual = linear(x, w, b)

    expected = linear(x, w, b)
    assert torch.equal(actual, expected)
    assert not actual.requires_grad
    expected.sum().backward()
    assert torch.equal(x.grad, torch.full_like(x, 0.5))
    assert torch.equal(w.grad, torch.full_like(w, 2))
    assert torch.equal(b.grad, torch.full_like(b, 2))


@pytest.mark.parametrize("mode", [torch.no_grad, torch.inference_mode])
def test_linear_sees_weight_changes_under_autocast(mode):
    x = torch.ones(2, 16)
    w = torch.nn.Parameter(torch.ones(2, 16))
    with mode(), torch.autocast("cpu", dtype=torch.bfloat16):
        first = linear(x, w, None)
        w.mul_(2)
        assert torch.equal(linear(x, w, None), 2 * first)


@pytest.mark.parametrize("mode", [torch.no_grad, torch.inference_mode])
def test_transposed_batch_matches_frozen_weights(mode):
    rng = torch.Generator().manual_seed(42)
    x = torch.randn(2, 17, 64, generator=rng).transpose(0, 1)
    w = torch.nn.Parameter(torch.randn(192, 64, generator=rng))
    with mode():
        assert torch.equal(linear(x, w, None), linear(x, w.detach(), None))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_sliced_cuda_weight_matches_aligned_copy():
    rng = torch.Generator(device="cuda").manual_seed(42)
    x = torch.randn(16, 512, device="cuda", dtype=torch.float16, generator=rng)
    w = torch.randn(1 + 768 * 512, device="cuda", dtype=torch.float16, generator=rng)[1:].view(768, 512)
    bias = torch.randn(768, device="cuda", dtype=torch.float16, generator=rng)
    with torch.inference_mode():
        expected = linear(x, w.clone(), bias)
        assert torch.equal(linear(x, w, bias), expected)
        assert torch.equal(linear(x, torch.from_dlpack(w), bias), expected)


def test_inference_accepts_sparse_csr_weights():
    x = torch.ones(2, 4)
    weight = torch.eye(4)
    with torch.no_grad():
        assert torch.equal(linear(x, weight.to_sparse_csr(), None), linear(x, weight, None))


@pytest.mark.parametrize("mode", [torch.no_grad, torch.inference_mode])
def test_residual_branches_stay_independent_in_inference(mode):
    x = torch.ones(4, requires_grad=True)
    with mode():
        residual, skip = residual_split(x, 0.75)
        residual.zero_()
        assert torch.equal(skip, torch.ones_like(x))
        assert torch.equal(skip, x)
