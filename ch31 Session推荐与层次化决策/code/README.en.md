# Chapter 31 — Session-Level Reinforcement Learning and Hierarchical Decision Making

Start with session boundaries (§31.1), then explore within-session control (§31.2), cross-session objectives (§31.3) and hierarchical decisions (§31.4). Each model has a runnable entry and a linked Chinese method note.

## Quick start

Run from `code/` with Python 3.10+ and PyTorch 2.2+ on CPU.

```bash
python3 -m venv /tmp/ch31-venv
source /tmp/ch31-venv/bin/activate
python3 -m pip install -r requirements.txt
python3 -B ch01_session/session.py
python3 -B ch02_in_session/slateq.py --steps 32
python3 -B verify_all.py
python3 -B -m unittest discover -s . -p 'test*.py'
```

## Section guide

| Section | Method | Entry |
|---|---|---|
| 31.2.1 | [DEERS](ch02_in_session/deers.md) | `ch02_in_session/deers.py` |
| 31.2.2 | [LIRD](ch02_in_session/lird.md) | `ch02_in_session/lird.py` |
| 31.2.3 | [DeepPage](ch02_in_session/deeppage.md) | `ch02_in_session/deeppage.py` |
| 31.2.4 | [SlateQ](ch02_in_session/slateq.md) | `ch02_in_session/slateq.py` |
| 31.2.5 | [BCD4Rec](ch02_in_session/bcd.md) | `ch02_in_session/bcd.py` |
| 31.2.6 | [GeMS](ch02_in_session/gems.md) | `ch02_in_session/gems.py` |
| 31.2.7 | [SlateWolpertinger](ch02_in_session/wolpertinger.md) | `ch02_in_session/wolpertinger.py` |
| 31.2.8 | [RecoMind](ch02_in_session/recomind.md) | `ch02_in_session/recomind.py` |
| 31.3.1 | [SHPI](ch03_cross_session/shpi.md) | `ch03_cross_session/shpi.py` |
| 31.3.2 | [HAC](ch03_cross_session/hac.md) | `ch03_cross_session/hac.py` |
| 31.3.3 | [DT4IER](ch03_cross_session/dt4ier.md) | `ch03_cross_session/dt4ier.py` |
| 31.3.4 | [UOEP](ch03_cross_session/uoep.md) | `ch03_cross_session/uoep.py` |
| 31.4.2 | [MOOC-HRL](ch04_hierarchical/mooc.md) | `ch04_hierarchical/mooc.py` |
| 31.4.3 | [MaHRL](ch04_hierarchical/mahrl.md) | `ch04_hierarchical/mahrl.py` |
| 31.4.4 | [HRL-Rec](ch04_hierarchical/hrlrec.md) | `ch04_hierarchical/hrlrec.py` |
| 31.4.5 | [NSI-HRL](ch04_hierarchical/nsi.md) | `ch04_hierarchical/nsi.py` |
| 31.4.6 | [HRL-PRP](ch04_hierarchical/prp.md) | `ch04_hierarchical/prp.py` |
| 31.4.7 | [HiFI](ch04_hierarchical/hifi.md) | `ch04_hierarchical/hifi.py` |

## Inputs and interpretation

[MOCK] The session example splits an ordered event stream at gaps of 1,800 seconds or more. The models use separate synthetic batches of 32 users, 16 candidates and four displayed items. Training rotates through eight seeds. Evaluation uses a separate seed.

Each script takes a positive step count (default 32). The final JSON reports parameter displacement, held-out loss and mean first-item affinity. The latter does not measure retention, fairness or page quality. The runner checks parameter updates and invalid inputs; tests cover state boundaries, discounts and replay. These compact examples do not reproduce published results.
