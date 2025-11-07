# MatterGen Repository Walkthrough Plan

This plan guides you through the repo in a logical order to understand how MatterGen works and how to use/extend it. Follow the sections in sequence; each includes concrete files to read and optional commands to run.

## 1) Orient Yourself
- Read project overview and usage: `mattergen/README.md:1`
- Model background and scope: `mattergen/MODEL_CARD.md:1`
- Licensing and security: `mattergen/LICENSE:1`, `mattergen/SECURITY.md:1`
- Skim dataset and checkpoint notes: `mattergen/data-release/README.md:1`, `mattergen/checkpoints/*/config.yaml`

## 2) Set Up Locally (minimal)
- Python 3.10+, GPU recommended. Install with uv/venv (from README):
  - `pip install uv`
  - `uv venv .venv --python 3.10 && source .venv/bin/activate`
  - `uv pip install -e .`
- Optional: verify Git LFS (for bundled checkpoints/data).
- Sanity check CLI entry points work: `mattergen/pyproject.toml:1`
  - `mattergen-generate --help`
  - `mattergen-train --help`
  - `mattergen-evaluate --help`

## 3) Understand Top-Level Structure
- Project config and scripts
  - Entrypoints and dependencies: `mattergen/pyproject.toml:1`
  - CLI scripts: `mattergen/mattergen/scripts/generate.py:1`, `mattergen/mattergen/scripts/run.py:1`, `mattergen/mattergen/scripts/finetune.py:1`, `mattergen/mattergen/scripts/evaluate.py:1`, `mattergen/mattergen/scripts/csv_to_dataset.py:1`
- Sampling configs for inference: `mattergen/sampling_conf/default.yaml:1`, `mattergen/sampling_conf/csp.yaml:1`
- Hydra training configs: `mattergen/mattergen/conf/default.yaml:1`, plus subfolders `data_module`, `trainer`, `lightning_module/*`
- Core library packages:
  - Data/IO/utils: `mattergen/mattergen/common/...`
  - Diffusion/training/sampling: `mattergen/mattergen/diffusion/...`
  - Model/denoiser: `mattergen/mattergen/denoiser.py:1`, `mattergen/mattergen/common/gemnet/gemnet.py:1`
  - Property conditioning: `mattergen/mattergen/property_embeddings.py:1`
  - Generation pipeline: `mattergen/mattergen/generator.py:1`
  - Evaluation: `mattergen/mattergen/evaluation/...`

## 4) Follow the “Generate Samples” Flow
Read in this order and trace the call flow end-to-end:
- CLI to generator:
  - `mattergen/mattergen/scripts/generate.py:1` → parses args, builds `MatterGenCheckpointInfo`, and constructs `CrystalGenerator`.
  - `mattergen/mattergen/common/utils/data_classes.py:1` (MatterGenCheckpointInfo: HF download, config, checkpoint selection).
  - `mattergen/mattergen/generator.py:1` (CrystalGenerator: loads model, builds sampling config, creates condition loader, runs sampler, writes outputs).
- Sampling configuration and loaders:
  - `mattergen/sampling_conf/default.yaml:1` and `mattergen/sampling_conf/csp.yaml:1`
  - Condition loaders: `mattergen/mattergen/common/data/condition_factory.py:1` and number-of-atoms distributions: `mattergen/mattergen/common/data/num_atoms_distribution.py:1`
- Sampler and predictor-corrector:
  - `mattergen/mattergen/diffusion/sampling/pc_sampler.py:1`, `mattergen/mattergen/diffusion/sampling/predictors_correctors.py:1`, `mattergen/mattergen/diffusion/wrapped/...`
  - Classifier-free guidance wrapper: `mattergen/mattergen/diffusion/sampling/classifier_free_guidance.py:1`
- Model loading and score evaluation:
  - Lightning wrapper: `mattergen/mattergen/diffusion/lightning_module.py:1`
  - Diffusion module (loss/score function): `mattergen/mattergen/diffusion/diffusion_module.py:1`
  - Score model (denoiser): `mattergen/mattergen/denoiser.py:1`
  - GemNet backbone: `mattergen/mattergen/common/gemnet/gemnet.py:1`
- Output formatting:
  - ChemGraph → pymatgen Structures: `mattergen/mattergen/generator.py:1`, `mattergen/mattergen/common/utils/eval_utils.py:1`
  - Files saved: extxyz and zipped CIFs in the output directory.

Hands-on check (small run if GPU available):
- `mattergen-generate results/ --pretrained-name=mattergen_base --batch_size=4 --num_batches=1 --record_trajectories=False`
- Inspect outputs in `results/`.

## 5) Data Model and Datasets
- Core data container:
  - `mattergen/mattergen/common/data/chemgraph.py:1` (ChemGraph: PyG Data with replace/immutable pattern, batching rules).
  - Collation and batching: `mattergen/mattergen/common/data/collate.py:1`
- Dataset cache format and builders:
  - `mattergen/mattergen/common/data/dataset.py:1` (CrystalDataset, NumAtomsCrystalDataset, CrystalDatasetBuilder, CSV importer).
  - Transforms and dataset filters: `mattergen/mattergen/common/data/transform.py:1`, `mattergen/mattergen/common/data/dataset_transform.py:1`
- Lightning DataModule:
  - `mattergen/mattergen/common/data/datamodule.py:1` (train/val/test loaders, worker seeding).
- Optional hands-on: convert a CSV to cache
  - `csv-to-dataset --csv-folder <your_csv_dir> --dataset-name mp_20 --cache-folder datasets`

## 6) Conditioning and Property Embeddings
- Read the embedding logic and masking:
  - `mattergen/mattergen/property_embeddings.py:1` (SetEmbeddingType, conditional vs unconditional embedding flags, scalers, per-property modules, masking API).
  - Element masking for generation: `mattergen/mattergen/denoiser.py:1` (`mask_disallowed_elements`, chemical system masking).
- See Hydra configs that compose properties and scalers:
  - Model and properties: `mattergen/mattergen/conf/lightning_module/diffusion_module/model/mattergen.yaml:1`
  - Individual properties: `mattergen/mattergen/conf/lightning_module/diffusion_module/model/property_embeddings/*.yaml`
  - Corruptions and loss parts: `mattergen/mattergen/conf/lightning_module/diffusion_module/*.yaml`

## 7) Training Flow
- CLI and Hydra integration:
  - `mattergen/mattergen/scripts/run.py:1` (Hydra entrypoint, merges config, calls `diffusion/run.py`).
  - Training driver and checkpointing: `mattergen/mattergen/diffusion/run.py:1` (instantiates datamodule + module via Hydra, saves config, resumes/checkpoints).
  - Config schema: `mattergen/mattergen/diffusion/config.py:1`
- Lightning module and optimizer/schedulers:
  - `mattergen/mattergen/diffusion/lightning_module.py:1` (logging, metrics, training/validation/test steps).
- Diffusion and losses:
  - Losses, SDEs, D3PM, timestep samplers, corruptions: `mattergen/mattergen/diffusion/losses.py:1`, `mattergen/mattergen/diffusion/corruption/*.py`, `mattergen/mattergen/diffusion/d3pm/*.py`, `mattergen/mattergen/diffusion/timestep_samplers.py:1`
- Configs you’ll modify most:
  - `mattergen/mattergen/conf/data_module/*.yaml`
  - `mattergen/mattergen/conf/lightning_module/*.yaml`
  - `mattergen/mattergen/conf/lightning_module/diffusion_module/model/*.yaml`
  - `mattergen/mattergen/conf/trainer/default.yaml:1`

Optional quick dry-run (CPU-only small batch if needed):
- `mattergen-train trainer.max_epochs=1 data_module.num_workers.train=0` (adjust to your compute)

## 8) Fine-Tuning and Adapters
- CLI:
  - `mattergen/mattergen/scripts/finetune.py:1` (flow: loads base, builds adapter, moves properties to `property_embeddings_adapt`).
- Adapter model:
  - `mattergen/mattergen/adapter.py:1` (GemNetTAdapter enforces unconditional embeddings for newly added properties at base component; merges conditions).
- Adapter Hydra config:
  - `mattergen/mattergen/conf/adapter/default.yaml:1`

## 9) Evaluation and Benchmarks
- Evaluator and metrics:
  - `mattergen/mattergen/evaluation/evaluate.py:1`, `mattergen/mattergen/evaluation/metrics/*.py`
  - Relaxation tools and structure matching: `mattergen/mattergen/evaluation/utils/*.py`
- CLI:
  - `mattergen-evaluate --help`
  - Example: `mattergen-evaluate results/generated_crystals.extxyz --relax=False`
- Benchmark figures and metrics JSONs:
  - `mattergen/benchmark/figures/...`, `mattergen/benchmark/metrics/*.json`

## 10) Tests You Can Run While Reading
- Unit tests (fast, targeted):
  - Common utils and data: `pytest mattergen/mattergen/common/tests -q`
  - Diffusion library: `pytest mattergen/mattergen/diffusion/tests -q`
- Use these to validate mental models for SDEs, losses, and wrapped predictors/correctors.

## 11) Where To Extend
- New property conditioning:
  - Add a property embedding config in `mattergen/mattergen/conf/lightning_module/diffusion_module/model/property_embeddings` and wire into `mattergen.yaml`.
  - Implement custom scaler or embedding in `mattergen/mattergen/property_embeddings.py:1`.
- New data sources:
  - Build/cache with `csv-to-dataset`, add dataset config under `conf/data_module`.
- New sampling strategies:
  - Create predictors/correctors under `mattergen/mattergen/diffusion/sampling/` and reference in `sampling_conf/*.yaml`.

## 12) Quick Reference Commands
- Generate (unconditional, small):
  - `mattergen-generate results/ --pretrained-name=mattergen_base --batch_size=4 --num_batches=1`
- Train (single epoch smoke test):
  - `mattergen-train trainer.max_epochs=1 data_module.num_workers.train=0`
- Evaluate saved structures:
  - `mattergen-evaluate results/generated_crystals.extxyz --relax=False`

