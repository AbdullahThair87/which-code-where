"""Environment, every search method, the held-out protocol and deployment, end to end on a tiny model."""

import json
import os

import numpy as np
import pytest
import torch

from eccmarl.evaluation import heldout_eval, hypervolume, paired_compare, reference_arms
from eccmarl.methods.common import make_reward
from eccmarl.methods.heuristics import (ORDER_RULES, fill_to_budget, matched_actions, msb_matched,
                                        rule_order)
from eccmarl.methods.marl import MIXERS, MARLAgent, train_marl
from eccmarl.methods.search import run_search
from eccmarl.methods.sequential import SequentialEnv, train_sequential


def test_env_observations_have_no_vulnerability_features(env):
    assert env.obs.shape == (env.N, 3)
    assert np.allclose(env.obs[:, 0], np.arange(env.N) / env.N)
    assert env.obs[:, 2].max() == pytest.approx(1.0)
    assert env.global_state.shape == (3 * env.N,)


def test_full_protection_returns_P0_exactly_and_cache_is_exact(env):
    full = env.evaluate([1] * env.N, n_trials=3)
    assert full.accuracy == env.P_0["search"] and full.accuracy_std == 0.0
    a = [0, 1] * (env.N // 2) + [0] * (env.N % 2)
    env.reset_counters()
    r1 = env.evaluate(a, n_trials=2)
    r2 = env.evaluate(a, n_trials=2)
    assert r1 == r2
    assert env.queries["train"] == 2 and env.fresh["train"] == 1


def test_greedy_is_per_agent_argmax_for_monotone_mixers(env):
    for mixer in ("qmix", "vdn", "iql"):
        ag = MARLAgent(env, mixer, torch.device("cpu"))
        assert np.array_equal(ag.greedy(), ag.q_values().argmax(1).numpy())


def test_qmix_mixer_is_monotone(env):
    ag = MARLAgent(env, "qmix", torch.device("cpu"))
    u = torch.randn(1, env.N, requires_grad=True)
    q = ag.mixer(u, ag.state.unsqueeze(0))
    q.backward()
    assert (u.grad >= 0).all()


@pytest.mark.parametrize("mixer", MIXERS)
def test_marl_runs_and_respects_budget(env, mixer):
    res = train_marl(env, alpha=0.3, seed=0, mixer=mixer, budget=25, verbose=False)
    assert len(res.best_action) == env.N and set(res.best_action) <= {0, 1}
    assert res.counters["train"]["queries"] == 25
    assert res.search_eval["redundancy"] == pytest.approx(env.memory.redundancy(res.best_action))


def test_marl_resume_from_checkpoint(env, tmp_path):
    cfg0 = env.cfg
    env.cfg = cfg0.replace(checkpoint_every=10, num_iters=21)
    try:
        a = train_marl(env, 0.3, 1, "qmix", out_dir=str(tmp_path), verbose=False)
        assert os.path.isfile(tmp_path / "checkpoint.pt")
        b = train_marl(env, 0.3, 1, "qmix", out_dir=str(tmp_path), verbose=False)   # resumes at 21
        assert b.iterations == 21 and len(b.best_action) == env.N
    finally:
        env.cfg = cfg0


@pytest.mark.parametrize("dense", [True, False])
def test_sequential_return_equals_team_reward(env, dense):
    reward = make_reward(env, 0.3)
    seq = SequentialEnv(env, reward, dense)
    rng = np.random.default_rng(0)
    policy = lambda s: rng.random(2)
    a, ret, q = seq.rollout(policy, 0.0, rng)
    res = env.train_eval(a)
    assert ret == pytest.approx(reward(env.P_0["search"], res.accuracy, res.redundancy), abs=1e-9)
    assert q == (env.N if dense else 1)


def test_sequential_budget(env):
    res = train_sequential(env, 0.3, 0, dense=True, budget=3 * env.N, verbose=False)
    assert res.counters["train"]["queries"] <= 3 * env.N + env.N
    assert res.extra["episodes"] == 3


@pytest.mark.parametrize("method", ["random", "greedy_fwd", "greedy_bwd", "anneal", "ga", "cem"])
def test_search_methods_respect_budget(env, method):
    res = run_search(env, method, 0.3, 0, budget=20, verbose=False)
    assert res.counters["train"]["queries"] <= 20
    assert len(res.best_action) == env.N


def test_exhaustive_finds_true_optimum_on_tiny_problem(env):
    if env.N > 10:
        pytest.skip("tiny model only")
    res = run_search(env, "exhaustive", 0.3, 0, verbose=False)
    assert res.extra["distinct_actions"] == 2 ** env.N


def test_heuristics_fit_budget(env):
    R = env.memory.redundancy([1] + [0] * (env.N - 1)) * 3
    for rule, acts in matched_actions(env, R, ORDER_RULES, n_random=3).items():
        for a in acts:
            assert env.memory.redundancy(a) <= R + 1e-12, rule
    assert fill_to_budget(env, rule_order(env, "size_asc"), env.r_max) == [1] * env.N
    m = msb_matched(env, env.r_max)
    assert m is not None and m["k"] >= 1


def test_heldout_protocol_and_injector_check(env):
    arms = reference_arms(env)
    assert arms["full_secded"]["accuracy"] == env.P_0["heldout"]
    assert len(arms["unprotected"]["blocks"]) == env.cfg.heldout_blocks
    h = heldout_eval(env, action=[1] * env.N)
    assert h["delta_a_worst"] == 0.0 and h["within_tol"]


def test_paired_stats_and_hypervolume():
    pc = paired_compare([0.9, 0.91, 0.92], [0.8, 0.81, 0.79])
    assert pc["mean_diff"] > 0 and pc["ranges_disjoint"] and pc["a_wins"] == 3
    pts = [{"r_over_rmax": 0.0, "delta_a": 0.8}, {"r_over_rmax": 0.3, "delta_a": 0.0}]
    assert hypervolume(pts, da_ref=0.8) == pytest.approx(0.7)
    assert hypervolume([{"r_over_rmax": 0.0, "delta_a": 0.0}], da_ref=0.8) == pytest.approx(1.0)


def test_deployment_dry_run(env, tmp_path):
    from eccmarl.deployment import run_deploy, write_bundle
    a = [1] * (env.N // 2) + [0] * (env.N - env.N // 2)
    man = write_bundle(env, a, [0] * env.N, str(tmp_path), {"alpha": 0.3}, n_images=32, n_trials=3)
    assert sum(l["n_words"] for l in man["ecc_layout"]) == sum(
        -(-n // 8) for n, x in zip(env.memory.n_weights, a) if x)
    rep = run_deploy(str(tmp_path), device=torch.device("cpu"))
    assert rep["passed"]
    # same machine, same fault plan -> bit-identical replay
    assert rep["measured"]["policy"]["per_trial_accuracy"] == man["dev_predicted"]["policy"]["per_trial_accuracy"]


def test_report_and_figures_end_to_end(env, tmp_path):
    from eccmarl.experiments import build_report, run_grid
    from eccmarl.figures import make_all
    cfg0 = env.cfg
    env.cfg = cfg0.replace(run_root=str(tmp_path), num_iters=20, eval_every=10)
    try:
        run_grid(env, ["qmix", "vdn", "sequential_dense", "ga"], [0.3], [0])
        rep = build_report(env, n_random=2, ber_values=[0.005, 0.01], verbose=False)
        assert {r["group"] for r in rep["runs"]} == {"qmix", "vdn", "sequential_dense", "ga"}
        assert any(k.startswith("matched:") for k in rep["hypervolume"])
        assert rep["matched_baselines"] and rep["ber_sweep"]
        make_all(env.cfg.run_dir)
        figs = os.listdir(os.path.join(env.cfg.run_dir, "report", "figures"))
        assert "fig_heldout_frontier.pdf" in figs and "fig_hypervolume.pdf" in figs
        # a second grid call must skip every finished run
        again = run_grid(env, ["qmix"], [0.3], [0])
        assert "".join(map(str, again[0].best_action)) == next(r["heldout"]["action_bits"] for r in rep["runs"] if r["group"] == "qmix")
    finally:
        env.cfg = cfg0
