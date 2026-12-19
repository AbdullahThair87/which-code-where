"""Fault model, memory model, quantisation and reward — the pieces every result rests on."""

import math

import numpy as np
import pytest
import torch

from eccmarl.config import SECDED_PARITY_BITS
from eccmarl.faults import (ALL_PLANES, FaultInjector, flip_mask_for_layer, layer_seed,
                            msb_plane_mask, plane_masks_from_action)
from eccmarl.models import build_model
from eccmarl.quant import build_fake_quant_model, weight_layers
from eccmarl.redundancy import MemoryModel
from eccmarl.reward import NormalisedReward, linear_alpha_grid, logit_alpha_grid


# ---------------------------------------------------------------- memory model
RESNET18_LAYER_SIZES = None


def resnet18_sizes():
    m = build_fake_quant_model(build_model("resnet18"))
    return [int(mod.qweight.numel()) for _, mod in weight_layers(m)]


def test_resnet18_memory_model_matches_paper():
    sizes = resnet18_sizes()
    mm = MemoryModel(tuple(sizes))
    assert mm.num_layers == 21                                  # 21 layer agents
    assert sum(sizes) == 11_164_352                             # paper: 11,164,352 weights
    assert mm.total_bits == 89_314_816                          # paper: 89,314,816 weight bits
    assert int(mm.parity_bits.sum()) == 11_164_352              # full SECDED parity bits
    assert mm.r_max == pytest.approx((11_164_352 + 21) / 89_314_816)
    assert abs(mm.r_max - 0.125) < 1e-6                         # 1 metadata bit/layer
    # The paper's alpha=0.2 policy spent 2,901,696 parity bits on whole layers;
    # that total must be reachable as a subset sum of layer parity costs.
    target, costs = 2_901_696, [int(c) for c in mm.parity_bits]
    reach = {0}
    for c in costs:
        reach |= {r + c for r in reach if r + c <= target}
    assert target in reach


def test_redundancy_is_additive():
    mm = MemoryModel((100, 7, 4096, 65))
    rng = np.random.default_rng(0)
    for _ in range(20):
        a = rng.integers(0, 2, 4)
        assert sum(mm.layer_delta(i, a[i]) for i in range(4)) == pytest.approx(mm.redundancy(a))
    assert mm.parity_bits.tolist() == [math.ceil(n / 8) * SECDED_PARITY_BITS for n in (100, 7, 4096, 65)]


def test_msb_cost_monotone_and_full_equals_secded_parity():
    mm = MemoryModel((4096, 1024))
    rs = [mm.msb_redundancy(k) for k in range(9)]
    assert all(b >= a for a, b in zip(rs, rs[1:]))
    parity_full = (4096 + 1024) * 8 / 64 * 8
    assert rs[8] == pytest.approx((parity_full + 2 * 8) / mm.total_bits)


# ---------------------------------------------------------------- fault model
def test_flip_rate_matches_ber():
    n, ber = 200_000, 0.01
    x = flip_mask_for_layer(n, 0, ber, 123, torch.device("cpu"))
    flips = int(sum(bin(v).count("1") for v in x.tolist()))
    expected, sd = 8 * n * ber, math.sqrt(8 * n * ber * (1 - ber))
    assert abs(flips - expected) < 5 * sd


def test_protected_planes_never_flip():
    pm = msb_plane_mask(3)                       # bits 7,6,5 protected
    x = flip_mask_for_layer(50_000, pm, 0.2, 7, torch.device("cpu"))
    assert int((x & 0b11100000).sum()) == 0
    assert flip_mask_for_layer(1000, ALL_PLANES, 0.5, 1, torch.device("cpu")) is None


def test_layer_seeds_are_distinct_across_trials_and_layers():
    seeds = {layer_seed(t, i) for t in range(50) for i in range(30)}
    assert len(seeds) == 50 * 30                 # the original trial+layer scheme collided here


def test_common_random_numbers_across_joint_actions():
    """An unprotected layer gets identical flips whatever the other layers decide."""
    m = build_fake_quant_model(build_model("mini_vgg"))
    inj = FaultInjector(m)
    N = inj.num_layers
    inj.inject(plane_masks_from_action([0] * N), 0.01, 99)
    all_off = [mod.qweight.clone() for mod in inj.modules]
    inj.restore()
    a = [1] * N; a[1] = 0
    inj.inject(plane_masks_from_action(a), 0.01, 99)
    assert torch.equal(inj.modules[1].qweight, all_off[1])
    assert torch.equal(inj.modules[0].qweight, inj.clean[0])   # protected: untouched
    inj.restore()
    assert all(torch.equal(mod.qweight, c) for mod, c in zip(inj.modules, inj.clean))


# ---------------------------------------------------------------- quantisation
def test_fake_quant_close_to_fp32_and_int8_range():
    torch.manual_seed(0)
    fp = build_model("mini_resnet").eval()
    # give BN non-trivial statistics so folding is exercised
    for mod in fp.modules():
        if isinstance(mod, torch.nn.BatchNorm2d):
            mod.running_mean.uniform_(-0.1, 0.1); mod.running_var.uniform_(0.5, 1.5)
    q = build_fake_quant_model(fp)
    x = torch.randn(8, 3, 32, 32)
    with torch.no_grad():
        a, b = fp(x), q(x)
    assert torch.allclose(a, b, rtol=0.1, atol=0.1 * a.abs().max().item())
    for _, mod in weight_layers(q):
        assert mod.qweight.dtype == torch.int8
        assert int(mod.qweight.min()) >= -127 and int(mod.qweight.max()) <= 127
    names = [n for n, _ in weight_layers(q)]
    assert names[0] == "conv1" and names[-1] == "fc" and len(names) == 13


# ---------------------------------------------------------------- reward
def test_reward_shape():
    r = NormalisedReward(alpha=0.3, a_tol=0.1, r_max=0.125, p=2.0)
    assert r.damage(1.0, 1.0) == 0.0
    assert r.damage(1.0, 1.05) == 0.0                           # lucky draw floored
    assert r.damage(1.0, 0.9) == pytest.approx(1.0)             # at tolerance
    eps = 1e-6                                                  # C^1 at x = 1
    left = (r.damage(1.0, 0.9 + eps) - r.damage(1.0, 0.9)) / eps
    right = (r.damage(1.0, 0.9) - r.damage(1.0, 0.9 - eps)) / eps
    assert left == pytest.approx(right, rel=1e-3)
    assert r(1.0, 1.0, 0.125) == pytest.approx(-0.7)
    assert r(1.0, 0.1, 0.0) < r(1.0, 0.5, 0.0) < 0              # never flat past tolerance
    assert linear_alpha_grid(0.1, 0.4, 0.1) == [0.1, 0.2, 0.3, 0.4]
    g = logit_alpha_grid(5)
    assert g[2] == pytest.approx(0.5) and g[0] == pytest.approx(0.1)


def test_mobilenetv2_fold_and_qat_export():
    """CIFAR MobileNetV2: 53 weight layers after folding; folding is exact; the
    STE-quantised forward used for QAT equals the stored INT-8 model."""
    from torch.nn.utils import parametrize
    from eccmarl.quant import PerTensorSTE, fuse_float

    torch.manual_seed(0)
    m = build_model("mobilenetv2", 100).eval()
    for mod in m.modules():
        if isinstance(mod, torch.nn.BatchNorm2d):
            mod.running_var.uniform_(0.5, 2.0)
            mod.running_mean.normal_(0, 0.1)
    x = torch.randn(4, 3, 32, 32)
    f = fuse_float(m)
    with torch.no_grad():
        assert torch.allclose(m(x), f(x), atol=1e-5)
    q = build_fake_quant_model(m)
    assert len(weight_layers(q)) == 53
    for mod in f.modules():
        if isinstance(mod, (torch.nn.Conv2d, torch.nn.Linear)):
            parametrize.register_parametrization(mod, "weight", PerTensorSTE())
    with torch.no_grad():
        y_ste = f(x)
    for mod in f.modules():
        if parametrize.is_parametrized(mod):
            parametrize.remove_parametrizations(mod, "weight", leave_parametrized=False)
    with torch.no_grad():
        assert torch.equal(y_ste, build_fake_quant_model(f)(x))
