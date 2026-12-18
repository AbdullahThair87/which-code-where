"""
Command-line entry point:  python -m eccmarl <command> [options]

  smoke        seconds-scale end-to-end check on synthetic data
  feasibility  is a_tol reachable on this model / BER? (run before a sweep)
  run          any grid of methods x alphas x seeds (optionally budget-matched)
  paper        the manuscript's experiments: QMIX 4 alphas x 3 seeds + sequential agent
  compare      paper grid for every comparison method (mixers, heuristics' inputs, optimisers)
  budget       budget-matched grid: every method gets exactly --budget training queries
  report       held-out evaluation of all finished runs + baselines + statistics
  figures      paper figures from the report
  bundle       write a deployment bundle for one selected policy
  deploy-replay  replay a bundle on this device and compare with dev predictions
  interaction  additivity / interaction diagnostic per fault model and BER
  match-all    cost-matched comparison of every run (all methods) with the ranking rules

Common options select the experiment: --model resnet18 --dataset cifar10
--search-split train_tail|test_half --run-root runs --data-dir data, and
--set key=value overrides any ExperimentConfig field.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import torch

from .config import ExperimentConfig, smoke_config


def _add_common(p: argparse.ArgumentParser) -> None:
    p.add_argument("--model", default="resnet18")
    p.add_argument("--dataset", default="cifar10")
    p.add_argument("--search-split", default="train_tail", choices=["train_tail", "test_half"])
    p.add_argument("--experiment-seed", type=int, default=42)
    p.add_argument("--run-root", default="runs")
    p.add_argument("--data-dir", default="data")
    p.add_argument("--checkpoint-dir", default="checkpoints")
    p.add_argument("--device", default=None, help="cuda | cpu (default: cuda if available)")
    p.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE",
                   help="override ExperimentConfig fields, e.g. --set num_iters=500 ber=0.02")


def _cfg(args) -> ExperimentConfig:
    cfg = ExperimentConfig(model=args.model, dataset=args.dataset, search_split=args.search_split,
                           experiment_seed=args.experiment_seed, run_root=args.run_root,
                           data_dir=args.data_dir, checkpoint_dir=args.checkpoint_dir)
    over = {}
    for kv in args.set:
        k, v = kv.split("=", 1)
        cur = getattr(cfg, k)
        if isinstance(cur, bool):
            over[k] = v.lower() in ("1", "true", "yes")
        elif isinstance(cur, int):
            over[k] = int(v)
        elif isinstance(cur, float):
            over[k] = float(v)
        elif isinstance(cur, list):
            over[k] = [int(x) for x in v.split(",")]
        else:
            over[k] = v
    return cfg.replace(**over)


def _env(cfg: ExperimentConfig, device_arg):
    from .env import build_env

    dev = torch.device(device_arg) if device_arg else None
    t = time.time()
    env = build_env(cfg, dev)
    print(f"[env] {cfg.experiment_id}: {env.N} layers, {sum(env.memory.n_weights):,} weights, "
          f"R_max={env.r_max:.6f}, P_0(search)={env.P_0['search']:.4f}, "
          f"P_0(heldout)={env.P_0['heldout']:.4f}, device={env.device} ({time.time() - t:.0f}s)")
    return env


def _floats(s):
    return [float(x) for x in s.split(",")] if s else []


def _seeds(s):
    return [None if x in ("none", "None") else int(x) for x in s.split(",")] if s else []


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m eccmarl", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    sp = sub.add_parser("smoke"); sp.add_argument("--run-root", default="runs_smoke")

    ip = sub.add_parser("interaction")
    _add_common(ip)
    ip.add_argument("--fault-models", default="ideal,iid,burst,burst_il4")
    ip.add_argument("--bers", default="0.001,0.003,0.01")
    ip.add_argument("--levels", default="secded")
    ip.add_argument("--n-images", type=int, default=2000)
    ip.add_argument("--trials", type=int, default=16)
    ip.add_argument("--no-pairs", action="store_true")
    ip.add_argument("--summary-only", action="store_true")
    mp = sub.add_parser("match-all")
    _add_common(mp)
    mp.add_argument("--report", default=None, help="heldout_all.json (default: <run_dir>/report/)")
    mp.add_argument("--rules", default="sensitivity,sensitivity_loo,depth_first,size_asc")

    for name in ("feasibility", "run", "paper", "compare", "budget", "report", "figures", "bundle"):
        p = sub.add_parser(name)
        _add_common(p)
        if name in ("run", "paper", "compare", "budget"):
            p.add_argument("--alphas", default="0.1,0.2,0.3,0.4")
            p.add_argument("--seeds", default="0,1,2")
            p.add_argument("--tag", default="")
            p.add_argument("--force", action="store_true")
        if name == "run":
            p.add_argument("--methods", required=True, help="comma list, e.g. qmix,vdn,ga")
            p.add_argument("--budget", type=int, default=None)
        if name == "compare":
            p.add_argument("--methods", default="vdn,iql,nonmono,greedy_fwd,greedy_bwd,ga,cem,anneal,random")
        if name == "budget":
            p.add_argument("--methods", default="qmix,sequential_dense,sequential_hybrid,greedy_fwd,ga,cem,anneal,random")
            p.add_argument("--budget", type=int, default=2000)
        if name == "report":
            p.add_argument("--n-random", type=int, default=10)
            p.add_argument("--reference", default="qmix")
            p.add_argument("--ber-groups", default="qmix")
        if name == "bundle":
            p.add_argument("--group", default="qmix")
            p.add_argument("--alpha", type=float, default=0.2)
            p.add_argument("--seed", type=int, default=0)
            p.add_argument("--baseline-rule", default="size_asc")
    tp = sub.add_parser("train-model", help="train (if missing) + export the FP32 and INT-8 model")
    _add_common(tp)
    dp = sub.add_parser("deploy-replay")
    dp.add_argument("--artifacts", required=True)
    dp.add_argument("--data-dir", default="data")
    dp.add_argument("--device", default=None)

    args = ap.parse_args(argv)

    if args.cmd == "smoke":
        from .experiments import build_report, run_grid
        from .env import build_env

        cfg = smoke_config(run_root=args.run_root)
        env = build_env(cfg, torch.device("cpu"))
        run_grid(env, ["qmix", "vdn", "iql", "nonmono", "sequential_dense", "greedy_fwd", "ga", "cem"],
                 [0.3], [0], force=True)
        rep = build_report(env, n_random=2, ber_values=[0.005, 0.01], verbose=False)
        print(json.dumps(rep["hypervolume"], indent=1))
        print("smoke OK")
        return 0

    if args.cmd == "deploy-replay":
        from .deployment import run_deploy
        res = run_deploy(args.artifacts, args.data_dir, torch.device(args.device) if args.device else None)
        print(json.dumps({"passed": res["passed"], "checks": res["checks"]}, indent=2))
        return 0 if res["passed"] else 1

    cfg = _cfg(args)
    if args.cmd == "train-model":
        from .modelzoo import checkpoint_path, load_fp32, load_int8_model
        from .quant import weight_layers
        dev = torch.device(args.device) if args.device else \
            torch.device("cuda" if torch.cuda.is_available() else "cpu")
        load_fp32(cfg, dev)
        q = load_int8_model(cfg, torch.device("cpu"))
        out = checkpoint_path(cfg).rsplit(".", 1)[0] + "_int8.pt"
        torch.save({"layers": [n for n, _ in weight_layers(q)],
                    "qweight": {n: m.qweight for n, m in weight_layers(q)},
                    "scale": {n: m.w_scale for n, m in weight_layers(q)},
                    "bias": {n: m.bias for n, m in weight_layers(q)},
                    "note": "per-tensor symmetric INT-8, w = scale * qweight; BN folded"}, out)
        print(f"FP32 checkpoint {checkpoint_path(cfg)}; INT-8 export {out}; "
              f"{len(weight_layers(q))} layers, {sum(m.qweight.numel() for _, m in weight_layers(q)):,} weights")
        return 0

    if args.cmd == "interaction":
        import csv
        import glob
        from .interaction import interaction_check, summarize
        out_dir = os.path.join(cfg.run_dir, "interaction")
        if not args.summary_only:
            env = _env(cfg, args.device)
            for fm in args.fault_models.split(","):
                for lvl in args.levels.split(","):
                    for ber in _floats(args.bers):
                        path = os.path.join(out_dir, f"{fm}_{lvl}_ber{ber:g}.json")
                        if os.path.exists(path):
                            print(f"skip {path} (exists)")
                            continue
                        interaction_check(env, fm, ber, level=lvl, n_images=args.n_images,
                                          n_trials=args.trials, pairs=not args.no_pairs, out_path=path)
        rows = summarize(glob.glob(os.path.join(out_dir, "*.json")))
        if rows:
            keys = sorted({k for r in rows for k in r}, key=lambda k: list(rows[0]).index(k)
                          if k in rows[0] else 99)
            with open(os.path.join(out_dir, "summary.csv"), "w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=keys)
                w.writeheader(); w.writerows(rows)
            for r in rows:
                print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})
        return 0

    if args.cmd == "match-all":
        from .match_all import match_all
        rep_path = args.report or os.path.join(cfg.run_dir, "report", "heldout_all.json")
        report = json.load(open(rep_path))
        env = _env(cfg, args.device)
        out = os.path.join(cfg.run_dir, "report", "match_all.json")
        os.makedirs(os.path.dirname(out), exist_ok=True)
        res = match_all(env, report, rules=args.rules.split(","), out_path=out)
        import numpy as np
        for g in sorted({r["group"] for r in res["rows"]}):
            rs = [r for r in res["rows"] if r["group"] == g]
            best = [max(r["rules"].values(), key=lambda x: x["acc"]) for r in rs]
            d = [r["acc"] - b["acc"] for r, b in zip(rs, best)]
            print(f"{g:30s} run - best rule: mean {100*np.mean(d):+.2f}  max {100*max(d):+.2f}  min {100*min(d):+.2f}")
        return 0

    env = _env(cfg, args.device)
    from . import experiments as X

    if args.cmd == "feasibility":
        print(json.dumps(env.check_tolerance_feasible(cfg.a_tol), indent=2))
    elif args.cmd == "run":
        X.run_grid(env, args.methods.split(","), _floats(args.alphas), _seeds(args.seeds),
                   budget=args.budget, tag=args.tag, force=args.force)
    elif args.cmd == "paper":
        X.run_grid(env, ["qmix", "sequential_dense"], _floats(args.alphas), _seeds(args.seeds),
                   tag=args.tag, force=args.force)
    elif args.cmd == "compare":
        X.run_grid(env, args.methods.split(","), _floats(args.alphas), _seeds(args.seeds),
                   tag=args.tag, force=args.force)
    elif args.cmd == "budget":
        X.run_grid(env, args.methods.split(","), _floats(args.alphas), _seeds(args.seeds),
                   budget=args.budget, tag=args.tag or f"budget{args.budget}", force=args.force)
    elif args.cmd == "report":
        X.build_report(env, n_random=args.n_random, reference_group=args.reference,
                       ber_sweep_groups=args.ber_groups.split(","))
        print(f"report written to {os.path.join(cfg.run_dir, 'report')}")
    elif args.cmd == "figures":
        from .figures import make_all
        make_all(cfg.run_dir)
    elif args.cmd == "bundle":
        from .deployment import write_bundle
        from .methods.common import RunResult, make_reward, run_dir
        from .methods.heuristics import fill_to_budget, rule_order

        r = RunResult.load(os.path.join(cfg.run_dir, args.group, f"a{args.alpha:.3f}_s{args.seed}", "result.json"))
        R = env.memory.redundancy(r.best_action)
        base = fill_to_budget(env, rule_order(env, args.baseline_rule), R)
        out = os.path.join(cfg.run_dir, "artifacts", f"{args.group}_a{args.alpha:.3f}_s{args.seed}")
        man = write_bundle(env, r.best_action, base, out, make_reward(env, args.alpha).metadata())
        print(json.dumps(man["dev_predicted"]["policy"] | {"per_trial_accuracy": "..."}, indent=1))
        print(f"bundle written to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
