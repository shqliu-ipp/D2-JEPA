# D²-JEPA

**A Dynamics-Aware Joint Embedding Predictive Architecture with Dual-Branch Fusion for Plasma Anomaly Recognition in EAST Visible-Light Videos**

PyTorch implementation of the final two-branch model for 50 ms video windows. Each window can have multiple labels, in the order **MARFE, ELM, FLASH**. An unknown label is excluded only from the corresponding task. FLASH denotes rapid optical brightening, not a disruption diagnosis.

[中文说明](README.zh-CN.md) · [Data format and preprocessing](DATA.md)

## What is included

| File | Purpose |
| --- | --- |
| [data.py](d2jepa/data.py) and [prepare.py](d2jepa/prepare.py) | Convert aligned grayscale frames to grids; build non-overlapping history within a discharge; generate synthetic inputs |
| [model.py](d2jepa/model.py) | Residual 3D encoders, dilated history convolutions and task-specific logit selection |
| [pretrain.py](d2jepa/pretrain.py) | Local masking, EMA teacher and joint state/deviation prediction |
| [train.py](d2jepa/train.py) | Independent supervision, date-grouped folds and held-out predictions |
| [evaluate.py](d2jepa/evaluate.py) | Per-task and macro metrics, seed means and within-fold probability ensembles |
| [predict.py](d2jepa/predict.py) | Inference from one or several same-fold checkpoints; TorchScript export |
| [cam.py](d2jepa/cam.py) | Grad-CAM, Grad-CAM++, LayerCAM, EigenCAM and top-20% optical coverage |

This repository contains source code and a synthetic example generator. It does not contain EAST recordings, labels, trained weights or private access utilities. The examples below check execution; their scores are not research results. This is a portable refactor, not the complete experiment archive or a benchmark suite for other video backbones.

## Quick start

Use Python 3.10 or 3.11. Run these commands in the repository root. A local virtual environment is recommended. For CUDA, install the matching [PyTorch build](https://pytorch.org/get-started/locally/) before installing the remaining dependencies.

~~~bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m d2jepa.data demo
python -m d2jepa.train demo runs/demo --device cpu --seeds 913 --pre-epochs 1 --epochs 1 --batch-size 32
python -m d2jepa.evaluate demo runs/demo --seeds 913
python -m d2jepa.predict demo/example.npz runs/demo/seed_913/fold_0.pt --output runs/demo/predictions.npz --export runs/demo/model.pt
python -m d2jepa.cam demo/example.npz runs/demo/seed_913/fold_0.pt ELM runs/demo/cams.npz --segments 4 --device cpu
~~~

The demo creates 45 synthetic windows across five artificial days, with 40 original windows used for scoring. The example NPZ uses fold 0. Pick fresh output directories when repeating a run. The training command does not overwrite previous fold checkpoints. For a single-fold check add `--folds 0` to training and skip pooled evaluation, which requires all five folds.

## Training on prepared data

See [DATA.md](DATA.md) for the manifest schema, feature conversion, clock convention and input examples. Given an authorized dataset in the documented format:

~~~bash
python -m d2jepa.train data runs/full --device cuda
python -m d2jepa.evaluate data runs/full
python -m d2jepa.predict input.npz runs/full/seed_913/fold_0.pt runs/full/seed_1913/fold_0.pt runs/full/seed_2913/fold_0.pt --output runs/full/probabilities.npz
~~~

Training uses seeds 913, 1913 and 2913, adding the outer fold ID to each seed. For test folds 0–4 the reserved folds are 2, 4, 4, 2, 2. Only the remaining three folds enter training. The fixed threshold is 0.5; the reserved fold is not used for fitting or threshold selection. All shots from a day share one fold. For held-out evaluation use only the checkpoint(s) matching the shot's fold.

Defaults: Adam, batch size 1,024, three pretraining epochs at 0.0008, ten supervised epochs (0.002 for eight, 0.0005 for two), gradient norm limit 2 and CUDA BF16 autocast where supported. Use `--fp32` to disable mixed precision. The portable loader memory-maps the grid cache. Batch size, hardware, floating-point precision, initialization order and software versions can affect a new training run.

**Reading the outputs.** Each seed/fold writes a state dictionary and an NPZ of held-out probabilities, labels and manifest row indices. Evaluation creates `metrics.csv` and `seed_summary.csv`. Scores are fractions. For each seed, predictions are pooled across test folds before scoring. Macro-F1 and mAP are unweighted means across the three tasks. For multiple seeds the ensemble averages probabilities for each window before thresholding; it is not the mean of the individual F1 scores. A seed standard deviation is undefined for one seed. Only F1 and AP are populated in macro rows.

## Architecture

The five-channel encoder uses log-transformed brightness, relative rise/fall and absolute rise/fall. Pretraining masks a local 3 × 2 × 2 block in the output lattice. The student predicts the teacher state and its deviation from the within-window temporal mean using normalized L1 losses weighted 1 and 0.35. The teacher update is 0.99 × teacher + 0.01 × student. Teacher and predictor are discarded before supervised fitting.

Each independent 3D encoder outputs 96 pooled features. The context branch adds 32 historical features from a 40 × 6 sequence. The direct branch sees only the three relative-input channels (brightness and relative rise/fall) of the current window. Both train on all known labels. Inference takes MARFE and FLASH logits from the context branch and ELM from the direct branch, then applies independent sigmoids. One pair has **277,302** parameters (139,891 + 137,411); three pairs have 831,906.

## Interpretability

The CAM command explains the first clip in the NPZ with one model pair, using the first convolution of the selected branch. The output contains four raw 9 × 16 maps, method names, task, device and zero-based segment indices. With no segment list, it averages the whole window. Segment selection for event-aligned analysis requires independent event timing. The native activation lattice is 8 × 5 × 8; interpolation does not improve physical resolution. EigenCAM is class-independent.

Use `coverage20(cam, optical_change)` with a nonnegative optical reference on the same grid. Ties at the cutoff receive fractional weights; a constant map scores 0.20. Record the device and software stack when comparing maps: the Grad-CAM++ denominator can be sensitive to numerical differences between CPU and GPU. The paper used GPU-generated maps. Event selection, external diagnostic review and construction of optical references depend on the source dataset and are not automated here.
