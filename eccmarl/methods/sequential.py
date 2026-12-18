"""
sequential.py — the single-agent sequential formulation (the paper's "SLA").

One episode walks the layers in a fixed order; one step commits one layer's
protect / do-not-protect decision. A single DQN (target network, gamma = 1)
handles every step; its state is

    [ o_t (3) | decisions committed so far, zeros ahead (N) | R_committed / R_max (1) ]

Rewards are built so the undiscounted return equals the team reward exactly:

    r_t     = -(1 - alpha) * dR_t / R_max                       (memory: exact, free)
    dense:  r_t -= alpha * (d_t - d_{t-1})   with layers > t treated as PROTECTED
            (the paper's configuration: the whole model is faulted at EVERY step)
    hybrid: only the final step pays alpha * d(A) from one whole-model evaluation

With dense rewards an episode costs N whole-model queries against QMIX's one,
which is the evaluation-budget confound discussed in the paper. Passing
`budget=` caps the TOTAL number of training queries, so the two formulations
can be compared at equal cost (`scripts/run_comparisons.py --budget-matched`).
"""

from __future__ import annotations

import copy
import os
import random
import time
from collections import deque
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F

from ..env import ProtectionEnv
from ..redundancy import action_to_bits
from .common import (JsonlLog, RunResult, Selector, epsilon_at, finalize, make_reward,
                     seed_everything)
from .marl import AgentNet


class SequentialEnv:
    def __init__(self, env: ProtectionEnv, reward, dense: bool):
        self.env, self.reward, self.dense, self.N = env, reward, dense, env.N
        self.P0 = env.P_0["search"]

    @property
    def state_dim(self) -> int:
        return self.env.obs.shape[1] + self.N + 1

    def state(self, t: int, decided: np.ndarray, r_comm: float) -> np.ndarray:
        return np.concatenate([self.env.obs[min(t, self.N - 1)], decided.astype(np.float32),
                               np.array([r_comm / self.env.r_max], dtype=np.float32)])

    def greedy_action(self, policy) -> np.ndarray:
        """Pure policy rollout: the state depends only on the decisions and the
        committed redundancy, so no environment query is needed."""
        decided = np.zeros(self.N, dtype=np.int64)
        r_comm = 0.0
        for t in range(self.N):
            decided[t] = int(np.argmax(policy(self.state(t, decided, r_comm))))
            r_comm += self.env.memory.layer_delta(t, decided[t])
        return decided

    def rollout(self, policy, eps: float, rng: np.random.Generator, learn_cb=None):
        """Run one episode. `policy(state) -> Q-values (2,)`. Returns (action, return, queries)."""
        decided = np.zeros(self.N, dtype=np.int64)
        r_comm, prev_d, ret, queries = 0.0, 0.0, 0.0, 0
        s = self.state(0, decided, 0.0)
        for t in range(self.N):
            a_t = int(np.argmax(policy(s)))
            if eps > 0 and rng.random() < eps:
                a_t = int(rng.integers(0, 2))
            decided[t] = a_t
            dr = self.env.memory.layer_delta(t, a_t)
            r_comm += dr
            r = -(1 - self.reward.alpha) * dr / self.env.r_max
            done = t == self.N - 1
            if done or self.dense:
                probe = decided.copy()
                probe[t + 1:] = 1                      # undecided layers: fully protected
                res = self.env.train_eval(probe)
                queries += 1
                d = self.reward.damage(self.P0, res.accuracy)
                r -= self.reward.alpha * (d - prev_d)
                prev_d = d
            s2 = self.state(t + 1, decided, r_comm) if not done else np.zeros_like(s)
            if learn_cb is not None:
                learn_cb(s, a_t, r, s2, done)
            ret += r
            s = s2
        return decided, ret, queries


def train_sequential(env: ProtectionEnv, alpha: float, seed: Optional[int],
                     dense: Optional[bool] = None, budget: Optional[int] = None,
                     out_dir: Optional[str] = None, verbose: bool = True) -> RunResult:
    """Train the sequential agent. Without `budget` it runs cfg.num_iters EPISODES
    (the paper's setting). With `budget` it stops after that many training
    queries (whole-model evaluations), whatever the episode count."""
    cfg = env.cfg
    dense = cfg.seq_dense_accuracy if dense is None else dense
    env.start_run()
    seed_everything(seed)
    rng = np.random.default_rng(seed)
    reward = make_reward(env, alpha)
    seq = SequentialEnv(env, reward, dense)
    dev = env.device
    q = AgentNet(seq.state_dim, list(cfg.trunk_hidden), cfg.head_hidden).to(dev)
    q_tgt = copy.deepcopy(q)
    opt = torch.optim.Adam(q.parameters(), lr=cfg.lr)
    buf: deque = deque(maxlen=cfg.replay_capacity)
    sel = Selector(env, reward)
    per_ep = env.N if dense else 1
    max_eps = cfg.num_iters if budget is None else max(1, int(np.ceil(budget / per_ep)))
    decay = int(max_eps * cfg.epsilon_decay_frac)
    grad_steps, queries = [0], 0
    log = JsonlLog(os.path.join(out_dir, "train_log.jsonl") if out_dir else None)

    @torch.no_grad()
    def policy(s):
        return q(torch.as_tensor(s, device=dev).unsqueeze(0))[0].cpu().numpy()

    def learn(s, a, r, s2, done):
        buf.append((s, a, r, s2, float(done)))
        if len(buf) < cfg.batch:
            return
        b = random.sample(buf, cfg.batch)
        S = torch.as_tensor(np.stack([x[0] for x in b]), device=dev)
        A = torch.as_tensor([x[1] for x in b], device=dev).view(-1, 1)
        R = torch.as_tensor([x[2] for x in b], dtype=torch.float32, device=dev)
        S2 = torch.as_tensor(np.stack([x[3] for x in b]), device=dev)
        D = torch.as_tensor([x[4] for x in b], dtype=torch.float32, device=dev)
        with torch.no_grad():
            tgt = R + cfg.seq_gamma * (1 - D) * q_tgt(S2).max(1).values
        loss = F.mse_loss(q(S).gather(1, A).squeeze(1), tgt)
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(q.parameters(), cfg.grad_clip)
        opt.step()
        grad_steps[0] += 1
        if grad_steps[0] % cfg.seq_target_update == 0:
            q_tgt.load_state_dict(q.state_dict())

    t0 = time.time()
    converged, ep = False, -1
    greedy = lambda: seq.greedy_action(policy)
    # Selection cadence: every `eval_every` EPISODES in the paper setting (as in the
    # original code); every `eval_every` training QUERIES under a matched budget,
    # so both formulations are selected on the same schedule of evaluation cost.
    unit = (lambda ep, q: ep + 1) if budget is None else (lambda ep, q: q)
    next_sel = cfg.eval_every
    for ep in range(max_eps):
        eps = epsilon_at(ep, decay, cfg.epsilon_start, cfg.epsilon_end)
        a, ret, qn = seq.rollout(policy, eps, rng, learn)
        queries += qn
        log.write({"episode": ep, "return": ret, "redundancy": env.memory.redundancy(a),
                   "epsilon": eps, "queries": queries, "action": action_to_bits(a)})
        u = unit(ep, queries)
        if u >= next_sel:
            next_sel += cfg.eval_every
            s = sel.score(greedy(), u)
            if verbose:
                print(f"[seq{'-dense' if dense else ''} a={alpha:.2f} s={seed}] ep={ep} q={queries} "
                      f"sel_score={s:+.4f} best={sel.best_score:+.4f}", flush=True)
            if cfg.early_stop and u >= 2 * cfg.convergence_window * cfg.eval_every \
                    and sel.plateaued(cfg.convergence_window, cfg.convergence_rel_tol):
                converged = True
                break
        if budget is not None and queries >= budget:
            break
    sel.score(greedy(), queries, final=True)
    method = "sequential_dense" if dense else "sequential_hybrid"
    result = finalize(method, env, reward, sel, seed, t0, ep + 1, converged, budget,
                      extra={"episodes": ep + 1, "train_queries": queries,
                             "selection_curve": sel.curve, "dense": dense})
    if out_dir:
        result.save(os.path.join(out_dir, "result.json"))
        torch.save({"method": method, "alpha": alpha, "seed": seed, "q": q.state_dict(),
                    "state_dim": seq.state_dim, "dense": dense, "layer_names": list(env.layer_names),
                    "config": cfg.to_dict()}, os.path.join(out_dir, "agent_weights.pt"))
    return result
