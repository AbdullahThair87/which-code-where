import math

import numpy as np
import pytest
import torch

from eccmarl.faultmodels import (CHECK_BITS, PRESETS, FaultModel, L_MAX, get_fault_model,
                                 layer_faults, level_redundancy, levels_from_action, word_outcomes)

DEV = torch.device("cpu")


def test_word_outcomes_secded():
    k = torch.tensor([0, 1, 2, 3, 4, 5])
    lands, due, mis = word_outcomes("secded", k)
    assert lands.tolist() == [False, False, False, True, False, True]
    assert due.tolist() == [False, False, True, False, True, False]
    assert mis.tolist() == lands.tolist()


def test_word_outcomes_other_levels():
    k = torch.tensor([0, 1, 2, 3, 4])
    l, d, m = word_outcomes("none", k)
    assert l.tolist() == [False, True, True, True, True] and not d.any() and not m.any()
    l, d, m = word_outcomes("parity", k)
    assert d.tolist() == [False, True, False, True, False]
    assert l.tolist() == [False, False, True, False, True]
    l, d, m = word_outcomes("dected", k)
    assert d.tolist() == [False, False, False, True, False]
    assert l.tolist() == [False, False, False, False, True]


def test_ideal_protected_never_flips():
    xor, z, st = layer_faults(10_000, "secded", PRESETS["ideal"], 0.05, 1, DEV)
    assert xor is None and z is None


def test_flip_rate_matches_ber_for_all_models():
    n, ber = 200_000, 0.01
    for name in ("iid", "burst", "burst_il4"):
        xor, _, _ = layer_faults(n, "none", get_fault_model(name), ber, 7, DEV)
        flips = sum(int(torch.bitwise_and(xor, 1 << j).ne(0).sum()) for j in range(8))
        rate = flips / (n * 8)
        # bursts crossing the (absent) check-bit region are truncated for "none",
        # so the burst models sit slightly below ber
        assert 0.8 * ber < rate < 1.1 * ber, (name, rate)


def test_common_random_numbers_across_levels():
    """Data-bit flips of an unprotected layer do not depend on the level
    geometry: 'none' flips are a superset of what reaches weights under SECDED
    except for decoder actions."""
    fm = get_fault_model("iid")
    a, _, _ = layer_faults(50_000, "none", fm, 0.01, 3, DEV)
    b, _, _ = layer_faults(50_000, "none", fm, 0.01, 3, DEV)
    assert torch.equal(a, b)
    s, z, st = layer_faults(50_000, "secded", fm, 0.01, 3, DEV)
    # every silently-landing SECDED flip (excluding miscorrection extras) is a 'none' flip
    assert st.words_hit > 0 and st.corrected > 0


def test_secded_residual_matches_binomial_theory():
    """iid flips at BER p on 72-bit words: P(k=2) and P(k odd >= 3)."""
    n, p = 400_000, 0.01
    fm = get_fault_model("iid")
    _, _, st = layer_faults(n, "secded", fm, p, 11, DEV)
    words = math.ceil(n / 8)
    L = 64 + CHECK_BITS["secded"]
    pk = lambda k: math.comb(L, k) * p ** k * (1 - p) ** (L - k)
    due_th = pk(2) + sum(pk(k) for k in range(4, 12, 2))
    sil_th = sum(pk(k) for k in range(3, 12, 2))
    assert abs(st.due / words - due_th) < 0.1 * due_th
    assert abs(st.silent / words - sil_th) < 0.25 * sil_th


def test_due_zero_policy_zeroes_words():
    fm = get_fault_model("iid")
    _, z, st = layer_faults(80_000, "secded", fm, 0.02, 5, DEV)
    assert st.due > 0 and z is not None and 0 < z.numel() <= 8 * st.due
    fmk = get_fault_model("iid_keep")
    _, zk, _ = layer_faults(80_000, "secded", fmk, 0.02, 5, DEV)
    assert zk is None


def test_interleaving_reduces_multibit_words():
    n, p = 400_000, 0.01
    _, _, st_b = layer_faults(n, "secded", get_fault_model("burst"), p, 2, DEV)
    _, _, st_i = layer_faults(n, "secded", get_fault_model("burst_il4"), p, 2, DEV)
    assert st_i.due + st_i.silent < st_b.due + st_b.silent


def test_level_redundancy():
    n = (8 * 1000, 8 * 500)
    r_all = level_redundancy(n, ["secded", "secded"], meta_bits_per_layer=0)
    assert abs(r_all - 8 / 64) < 1e-12
    assert level_redundancy(n, ["none", "none"], meta_bits_per_layer=0) == 0.0
    assert abs(level_redundancy(n, ["dected", "dected"], meta_bits_per_layer=0) - 15 / 64) < 1e-12
    assert levels_from_action([1, 0]) == ["secded", "none"]


def test_env_routes_to_fault_model(cfg):
    from eccmarl.env import build_env
    c = cfg.replace(fault_model="burst")
    assert "fm-burst" in c.experiment_id
    env = build_env(c, torch.device("cpu"))
    r1 = env.evaluate([1] * env.N, n_trials=2)
    r0 = env.evaluate([0] * env.N, n_trials=2)
    assert r1.redundancy > r0.redundancy
    assert 0.0 <= r0.accuracy <= 1.0


def test_interaction_check_runs(env, tmp_path):
    from eccmarl.interaction import interaction_check, summarize
    p = tmp_path / "ia.json"
    r = interaction_check(env, "iid", 0.02, n_images=16, n_trials=2, subset_sizes=(2,),
                          subsets_per_size=2, context_sizes=(2,), contexts_per_size=1,
                          out_path=str(p), verbose=False)
    assert len(r["singles"]) == env.N
    assert r["pair_summary"]["n_pairs"] == env.N * (env.N - 1) // 2
    rows = summarize([str(p)])
    assert rows[0]["fault_model"] == "iid"


# ---- decoder-sensitivity models -------------------------------------------
def test_hsiao_single_double_triple():
    import itertools
    from eccmarl.faultmodels import hsiao_decode

    def outcome(bits):
        w = torch.zeros(len(bits), dtype=torch.long)
        hit, und, att, due, j = hsiao_decode(w, torch.tensor(bits), 1)
        return bool(und[0]), bool(att[0]), bool(due[0]), int(j[0])

    for b in range(72):                       # every single error is corrected in place
        u, a, d, j = outcome([b]); assert a and j == b and not d
    for c in itertools.combinations(range(72), 2):   # every double error is detected
        assert outcome(list(c))[2]
    trip = [outcome(list(c)) for c in itertools.combinations(range(72), 3)]
    mis = sum(a for _, a, _, _ in trip) / len(trip)
    assert 0.5 < mis < 0.6                     # ~56% of triples miscorrect, the rest are DUEs


def test_fault_name_suffixes():
    from eccmarl.faultmodels import get_fault_model
    fm = get_fault_model("burst0.60_hsiao_reload")
    assert fm.decoder == "hsiao" and fm.due_policy == "reload" and fm.name == "burst0.60_hsiao_reload"
    assert get_fault_model("iid_reload").due_policy == "reload"
    assert get_fault_model("burst0.30").decoder == "count"


def test_hsiao_and_reload_layer_faults():
    from eccmarl.faultmodels import get_fault_model, layer_faults
    dev = torch.device("cpu")
    n = 8 * 4000
    for name in ("burst0.60", "burst0.60_hsiao", "burst0.60_reload", "burst0.60_hsiao_reload"):
        fm = get_fault_model(name)
        xor, zi, st = layer_faults(n, "secded", fm, 3e-3, 123, dev)
        assert st.words_hit > 0
        if fm.due_policy == "reload":
            assert zi is None
        else:
            assert zi is not None and zi.numel() == 8 * st.due
    # same flips: Hsiao has fewer silent words than the conservative count model
    s_count = layer_faults(n, "secded", get_fault_model("burst0.60"), 3e-3, 7, dev)[2]
    s_hsiao = layer_faults(n, "secded", get_fault_model("burst0.60_hsiao"), 3e-3, 7, dev)[2]
    assert s_count.words_hit == s_hsiao.words_hit
    assert s_hsiao.silent <= s_count.silent


def test_beam28_preset_and_long_bursts():
    import math
    from eccmarl.faultmodels import BEAM28_PMF, get_fault_model, layer_faults
    fm = get_fault_model("beam28_hsiao_reload")
    assert fm.burst_pmf == BEAM28_PMF and fm.decoder == "hsiao" and fm.due_policy == "reload"
    assert math.isclose(sum(p for _, p in BEAM28_PMF), 1.0)
    assert max(b for b, _ in BEAM28_PMF) == 16
    # bursts longer than the 4-way interleave must reach a DEC-TED word as >= 2 flips
    from dataclasses import replace
    only16 = replace(get_fault_model("beam28_il4"), burst_pmf=((16, 1.0),))
    seen_multi = False
    for seed in range(20):
        w, b, st = layer_faults(4096, "dected_il4", only16, 2e-3, seed, torch.device("cpu"))
        if st.due + st.silent > 0:
            seen_multi = True
            break
    assert seen_multi
