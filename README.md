# Which Code Where? — per-layer ECC allocation for quantized DNNs

Code and analysis scripts for the article *"Which Code Where? Per-Layer Error-Correcting-Code Allocation for Quantized Neural Network Weight Memories Under Measured Multi-Bit Upsets"* (Abdullah Thair Al-Obaidi, Mandeep Jit Singh, Mohd Faisal Ibrahim, Ali J. Abboud, Yazan Aljeroudi).

Each weight layer of an INT-8 network selects one protection option (none,
parity, SECDED, DEC-TED, optionally with 2- or 4-way bit interleaving) under a
single check-bit budget. A two-context value table measured by simulated fault
injection gives every (layer, option) pair a signed value; the resulting
multiple-choice knapsack problem is solved exactly by dynamic programming over
Pareto fronts and refined by a short evaluation-in-the-loop local search.

The trained networks, all per-seed results and the decoder-sensitivity runs are
deposited at Zenodo (DOI 10.5281/zenodo.24759491).

## Revision (December 2026)

`analysis/rev4/` and `results/rev4/` hold the referee-revision experiments: pass-through and guarded reload DUE policies (count and Hsiao decoders), BER sweep at 1e-4 and 3e-4, uniform codes on 100 held-out draws, greedy-MCKP and value-density solver ablations, guarded baselines with a GA/CEM sweep, held-out additivity, measured harm ratios, two-way cluster bootstrap and array-cost layouts. `checkpoints/mobilenetv2_cifar100_s7.pth` is the second MobileNetV2 checkpoint (different seed). `scripts/r4_pod.sh` ran them.

## Contents

| Path | Contents |
|---|---|
| `eccmarl/quant.py` | per-tensor symmetric INT-8 weight quantization (scale max\|W\|/127) |
| `eccmarl/faultmodels.py` | bit-error and multi-bit-upset fault models, interleaving, word-level decoding of parity, SECDED (count and Hsiao syndrome decoders) and DEC-TED, DUE zeroing or reload |
| `eccmarl/codealloc.py` | option costs and the exact MCKP solver (`mckp_front`, `mckp_solve`) |
| `eccmarl/codealloc_study.py` | the main study: value tables, knapsack, refinement, ranking, greedy, GA, CEM, QMIX, VDN, held-out evaluation |
| `eccmarl/revision3.py` | additional analyses: selection-split safeguard, value-model ablation, additivity check, 738-evaluation baselines, checkpoint cross-check, weight statistics |
| `eccmarl/methods/` | QMIX/VDN mixers and shared search utilities |
| `analysis/` | aggregation of the per-seed results into tables and figures (`analyze.py`, `render.py`, `aggregate.py`, `rev3_analyze.py`, `sensitivity.py`), Holm-corrected tests (`holm.py`), harm-condition checks (`d1_words.py`, `d1_resnet.py`) |
| `scripts/` | drivers used to run the study on cloud GPUs |
| `tests/` | unit tests |

## Installation

```bash
pip install -r requirements.txt && pip install -e .
python -m pytest -q          # 48 tests, about 45 s on CPU
```

## Running the study

```bash
# value tables, knapsack, refinement and ranking for one network and fault setting
python -m eccmarl.codealloc_study --model mobilenetv2 --dataset cifar100 \
    --faults burst0.30:3e-3 --seeds 0 1 2 3 4 --out runs/codealloc
# add the search and multi-agent baselines
python -m eccmarl.codealloc_study --model mobilenetv2 --dataset cifar100 \
    --faults burst0.30:3e-3 --seeds 0 --search --out runs/codealloc
# additional analyses on the stored per-seed results
python -m eccmarl.revision3 safeguard --model mobilenetv2 --dataset cifar100 \
    --runs runs/codealloc --out runs/rev3
```

Fault settings are written `iid:3e-3`, `burst0.15:3e-3`, ..., `burst0.60:3e-3`
and `burst0.30:1e-3`. `python -m eccmarl.codealloc_study --smoke` runs a short
end-to-end check on synthetic data.

## Licence

MIT (see `LICENSE`). The ResNet-18 checkpoint used in the study is redistributed
on Zenodo under the MIT licence of its source.
