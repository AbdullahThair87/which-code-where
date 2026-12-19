"""
marl.py — cooperative multi-agent contextual bandit (horizon 1), four mixers.

One agent per layer, one binary action each, all acting simultaneously; the
jointly faulted model is evaluated once and the scalar team reward is shared.
A single Q-network (parameter sharing; agents differ only in o_i) produces
Q_i(o_i, .) in R^2. Transitions are (s, a, r) — no successor state, gamma = 0,
no target network: the regression target is the observed reward.

    mixer="qmix"      Q_tot = monotonic hypernetwork mixer (paper, Eq. 7)
    mixer="vdn"       Q_tot = sum_i u_i + b                (additive factorisation)
    mixer="iql"       no mixer: every Q_i(o_i, a_i) regressed onto r independently
    mixer="nonmono"   the QMIX mixer WITHOUT the abs() constraint — can represent
                      substitute layers, but loses the IGM guarantee, so the greedy
                      joint action is found by coordinate ascent on Q_tot starting
                      from the per-agent argmax.

qmix/vdn/iql/nonmono are the "MARL mixer ablations" and share everything else:
network, optimiser, exploration, replay, selection, stopping, budget.
"""

from __future__ import annotations

import os
import random
import time
from collections import deque
from typing import Any, Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..env import ProtectionEnv
from ..redundancy import action_to_bits
from .common import (JsonlLog, RunResult, Selector, epsilon_at, finalize, make_reward,
                     seed_everything)

MIXERS = ("qmix", "vdn", "iql", "nonmono")


class AgentNet(nn.Module):
    """Shared per-agent utility network: obs -> trunk -> head -> Q(.,{0,1})."""

    def __init__(self, obs_dim: int, trunk: List[int], head_hidden: int):
        super().__init__()
        layers, d = [], obs_dim
        for h in trunk:
            layers += [nn.Linear(d, h), nn.ReLU()]
            d = h
        self.trunk = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.Linear(d, head_hidden), nn.ReLU(), nn.Linear(head_hidden, 2))

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.head(self.trunk(obs))


class QMixer(nn.Module):
    """Hypernetwork mixer. monotonic=True -> non-negative weights (QMIX)."""

    def __init__(self, n_agents: int, state_dim: int, embed: int, hyper_hidden: int,
                 monotonic: bool = True):
        super().__init__()
        self.n, self.embed, self.monotonic = n_agents, embed, monotonic
        self.hyper_w1 = nn.Linear(state_dim, n_agents * embed)
        self.hyper_w2 = nn.Linear(state_dim, embed)
        self.hyper_b1 = nn.Linear(state_dim, embed)
        self.hyper_b2 = nn.Sequential(nn.Linear(state_dim, hyper_hidden), nn.ReLU(),
                                      nn.Linear(hyper_hidden, 1))

    def forward(self, u: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        B = u.size(0)
        w1 = self.hyper_w1(s).view(B, self.n, self.embed)
        w2 = self.hyper_w2(s).view(B, self.embed, 1)
        if self.monotonic:
            w1, w2 = w1.abs(), w2.abs()
        h = F.elu(torch.bmm(u.unsqueeze(1), w1) + self.hyper_b1(s).view(B, 1, self.embed))
        return (torch.bmm(h, w2) + self.hyper_b2(s).view(B, 1, 1)).view(B)


class VDNMixer(nn.Module):
    def __init__(self):
        super().__init__()
        self.bias = nn.Parameter(torch.zeros(()))

    def forward(self, u: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        return u.sum(1) + self.bias


class MARLAgent:
    def __init__(self, env: ProtectionEnv, mixer: str, device: torch.device):
        if mixer not in MIXERS:
            raise ValueError(f"mixer must be one of {MIXERS}")
        cfg = env.cfg
        self.mixer_name, self.N, self.device = mixer, env.N, device
        self.net = AgentNet(env.obs.shape[1], list(cfg.trunk_hidden), cfg.head_hidden).to(device)
        if mixer in ("qmix", "nonmono"):
            self.mixer: Optional[nn.Module] = QMixer(env.N, env.global_state.size, cfg.mix_embed,
                                                     cfg.hyper_hidden, monotonic=(mixer == "qmix")).to(device)
        elif mixer == "vdn":
            self.mixer = VDNMixer().to(device)
        else:
            self.mixer = None
        params = list(self.net.parameters()) + (list(self.mixer.parameters()) if self.mixer else [])
        self.params = params
        self.opt = torch.optim.Adam(params, lr=cfg.lr)
        self.obs = torch.as_tensor(env.obs, device=device)
        self.state = torch.as_tensor(env.global_state, device=device)
        self.grad_clip = cfg.grad_clip

    @torch.no_grad()
    def q_values(self) -> torch.Tensor:
        return self.net(self.obs)                      # (N, 2)

    @torch.no_grad()
    def greedy(self) -> np.ndarray:
        a = self.q_values().argmax(1)
        if self.mixer_name != "nonmono":
            return a.cpu().numpy().astype(np.int64)    # IGM: per-agent argmax is the joint argmax
        # Non-monotonic mixer: coordinate ascent on Q_tot from the per-agent argmax.
        q = self.q_values()
        a = a.clone()
        s = self.state.unsqueeze(0)

        def qtot(act):
            u = q.gather(1, act.view(-1, 1)).view(1, -1)
            return float(self.mixer(u, s).item())

        best = qtot(a)
        for _ in range(self.N):
            improved = False
            for i in range(self.N):
                a[i] = 1 - a[i]
                v = qtot(a)
                if v > best + 1e-9:
                    best, improved = v, True
                else:
                    a[i] = 1 - a[i]
            if not improved:
                break
        return a.cpu().numpy().astype(np.int64)

    def act(self, eps: float, rng: np.random.Generator) -> np.ndarray:
        a = self.greedy()
        if eps > 0:
            flip = rng.random(self.N) < eps
            a[flip] = rng.integers(0, 2, size=int(flip.sum()))
        return a

    def train_step(self, batch_actions: np.ndarray, batch_rewards: np.ndarray) -> float:
        acts = torch.as_tensor(batch_actions, dtype=torch.long, device=self.device)   # (B, N)
        r = torch.as_tensor(batch_rewards, dtype=torch.float32, device=self.device)   # (B,)
        B = acts.size(0)
        q = self.net(self.obs)                                                        # (N, 2)
        u = q.unsqueeze(0).expand(B, -1, -1).gather(2, acts.unsqueeze(2)).squeeze(2)  # (B, N)
        if self.mixer is None:                                                        # IQL
            loss = F.mse_loss(u, r.unsqueeze(1).expand_as(u))
        else:
            q_tot = self.mixer(u, self.state.unsqueeze(0).expand(B, -1))
            loss = F.mse_loss(q_tot, r)
        self.opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.params, self.grad_clip)
        self.opt.step()
        return float(loss.item())

    def state_dict(self) -> Dict[str, Any]:
        return {"net": self.net.state_dict(), "opt": self.opt.state_dict(),
                "mixer": self.mixer.state_dict() if self.mixer else None}

    def load_state_dict(self, d: Dict[str, Any]) -> None:
        self.net.load_state_dict(d["net"])
        self.opt.load_state_dict(d["opt"])
        if self.mixer is not None and d.get("mixer") is not None:
            self.mixer.load_state_dict(d["mixer"])


def train_marl(env: ProtectionEnv, alpha: float, seed: Optional[int], mixer: str = "qmix",
               budget: Optional[int] = None, out_dir: Optional[str] = None,
               resume: bool = True, verbose: bool = True) -> RunResult:
    """Train one (mixer, alpha, seed) run. `budget` caps the number of training
    queries (one per iteration here); None -> cfg.num_iters."""
    cfg = env.cfg
    env.start_run()
    seed_everything(seed)
    rng = np.random.default_rng(seed)
    reward = make_reward(env, alpha)
    agent = MARLAgent(env, mixer, env.device)
    num_iters = int(budget) if budget is not None else cfg.num_iters
    decay = int(num_iters * cfg.epsilon_decay_frac)
    buf_a: deque = deque(maxlen=cfg.replay_capacity)
    buf_r: deque = deque(maxlen=cfg.replay_capacity)
    sel = Selector(env, reward)
    P0 = env.P_0["search"]
    ckpt = os.path.join(out_dir, "checkpoint.pt") if out_dir else None
    start, t_prev = 0, 0.0
    if resume and ckpt and os.path.isfile(ckpt):
        st = torch.load(ckpt, weights_only=False)
        agent.load_state_dict(st["agent"])
        buf_a.extend(st["buf_a"]); buf_r.extend(st["buf_r"])
        start, t_prev = st["iter"] + 1, st["wall"]
        sel.best_score, sel.best_action, sel.best_info, sel.curve = st["sel"]
        random.setstate(st["py_rng"]); np.random.set_state(st["np_rng"]); torch.set_rng_state(st["torch_rng"])
        rng = st["rng"]
        env.load_counter_state(st["counters"])
    log = JsonlLog(os.path.join(out_dir, "train_log.jsonl") if out_dir else None, fresh=(start == 0))
    t0 = time.time() - t_prev
    converged, it = False, start - 1
    for it in range(start, num_iters):
        eps = epsilon_at(it, decay, cfg.epsilon_start, cfg.epsilon_end)
        a = agent.act(eps, rng)
        res = env.train_eval(a)
        r = reward(P0, res.accuracy, res.redundancy)
        buf_a.append(a); buf_r.append(r)
        loss = None
        if len(buf_a) >= cfg.batch:
            idx = random.sample(range(len(buf_a)), cfg.batch)
            loss = agent.train_step(np.stack([buf_a[i] for i in idx]), np.array([buf_r[i] for i in idx]))
        log.write({"iter": it, "reward": r, "accuracy": res.accuracy, "redundancy": res.redundancy,
                   "delta_a": P0 - res.accuracy, "over_budget": reward.over_budget(P0, res.accuracy),
                   "damage_term": alpha * reward.damage(P0, res.accuracy),
                   "memory_term": (1 - alpha) * reward.redundancy_ratio(res.redundancy),
                   "epsilon": eps, "loss": loss, "action": action_to_bits(a)})
        if it > 0 and it % cfg.eval_every == 0:
            s = sel.score(agent.greedy(), it)
            if verbose:
                print(f"[{mixer} a={alpha:.2f} s={seed}] it={it} eps={eps:.2f} "
                      f"sel_score={s:+.4f} best={sel.best_score:+.4f}", flush=True)
            if cfg.early_stop and it >= 2 * cfg.convergence_window * cfg.eval_every \
                    and sel.plateaued(cfg.convergence_window, cfg.convergence_rel_tol):
                converged = True
                break
        if ckpt and it > 0 and it % cfg.checkpoint_every == 0:
            torch.save({"agent": agent.state_dict(), "buf_a": list(buf_a), "buf_r": list(buf_r),
                        "iter": it, "wall": time.time() - t0,
                        "sel": (sel.best_score, sel.best_action, sel.best_info, sel.curve),
                        "py_rng": random.getstate(), "np_rng": np.random.get_state(),
                        "torch_rng": torch.get_rng_state(), "rng": rng,
                        "counters": env.counter_state()}, ckpt)
    if not converged:
        sel.score(agent.greedy(), num_iters, final=True)
    result = finalize(mixer, env, reward, sel, seed, t0, it + 1, converged, budget,
                      extra={"selection_curve": sel.curve, "final_q": agent.q_values().cpu().tolist()})
    if out_dir:
        result.save(os.path.join(out_dir, "result.json"))
        torch.save(agent.state_dict(), os.path.join(out_dir, "agent_final.pt"))
        # weights only (no optimiser state, no replay buffer): archived with the results
        torch.save({"method": mixer, "alpha": alpha, "seed": seed, "net": agent.net.state_dict(),
                    "mixer": agent.mixer.state_dict() if agent.mixer else None,
                    "obs": env.obs, "layer_names": list(env.layer_names),
                    "config": cfg.to_dict()}, os.path.join(out_dir, "agent_weights.pt"))
    return result
