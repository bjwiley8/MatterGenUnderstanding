# MatterGen Codebase Understanding Plan

## Overview
MatterGen is a generative AI model for inorganic materials design that uses diffusion probabilistic models to generate novel crystal structures. This plan provides a structured approach to understanding the codebase, from high-level architecture to implementation details.

## Prerequisites
- **Python**: 3.10+
- **ML Background**: Familiarity with PyTorch, generative models (especially diffusion models)
- **Domain Knowledge**: Basic crystallography concepts helpful but not required
- **Time Estimate**: 2-4 days for thorough understanding

---

## Phase 1: High-Level Understanding (2-3 hours)

### 1.1 Read Documentation
Start with these files to understand the project scope and capabilities:

1. **README.md** - Installation, usage patterns, and main features
2. **MODEL_CARD.md** - Model capabilities, limitations, and responsible AI considerations
3. **data-release/README.md** - Dataset structure and licensing

### 1.2 Understand the Problem Domain
**Key Questions to Answer:**
- What are crystal structures and why generate them?
- How do diffusion models apply to discrete/structured data?
- What properties can be conditioned on (band gap, space group, etc.)?

**Resources:**
- Look at example outputs in `benchmark/` directory
- Review the Nature paper (DOI: 10.1038/s41586-025-08628-5)

### 1.3 Run a Simple Example
Execute the most basic workflow to see the system in action:

```bash
# Generate unconditional samples
mattergen-generate --config-name=generate

# Generate with a specific chemical system
mattergen-generate --config-name=generate property_guidance=chemical_system_v2 \
  properties.chemical_system="Ca-Ti-O"
```

**Goal**: Understand inputs → model → outputs flow

---

## Phase 2: Architecture Overview (3-4 hours)

### 2.1 Configuration System
**Start Here**: `mattergen/conf/`

MatterGen uses Hydra for hierarchical configuration. Understand the config structure:

1. **default.yaml** - Base training configuration
2. **finetune.yaml** - Fine-tuning overrides
3. **data_module/** - Dataset configurations
4. **lightning_module/** - Model architecture configs
5. **trainer/** - Optimizer and training settings

**Exercise**: Trace how a config file flows through the system by following `mattergen-train` command.

### 2.2 Core Components Map

```
┌─────────────────────────────────────────────────────────────────┐
│                          Entry Points                            │
│  generate.py | run.py | finetune.py | evaluate.py               │
└─────────────────────────────────────────────────────────────────┘
                                 │
          ┌──────────────────────┼──────────────────────┐
          ▼                      ▼                      ▼
┌──────────────────┐  ┌──────────────────┐  ┌──────────────────┐
│   generator.py   │  │ lightning_module │  │  evaluation/     │
│                  │  │                  │  │                  │
│ - Generation     │  │ - Training       │  │ - Stability      │
│ - Sampling       │  │ - Loss           │  │ - Novelty        │
│ - Guidance       │  │ - Optimization   │  │ - Uniqueness     │
└──────────────────┘  └──────────────────┘  └──────────────────┘
          │                      │
          └──────────┬───────────┘
                     ▼
          ┌──────────────────────┐
          │   diffusion/         │
          │                      │
          │ - D3PM (discrete)    │
          │ - SDE (continuous)   │
          │ - Sampling           │
          │ - Corruption         │
          └──────────────────────┘
                     │
          ┌──────────┴───────────┐
          ▼                      ▼
┌──────────────────┐  ┌──────────────────┐
│  denoiser.py     │  │ property_        │
│                  │  │ embeddings.py    │
│ - Atom types     │  │                  │
│ - Positions      │  │ - Conditioning   │
│ - Lattice        │  │ - Guidance       │
└──────────────────┘  └──────────────────┘
          │
          ▼
┌──────────────────────────────────────────┐
│         common/                           │
│                                           │
│ - GemNet (graph neural network)          │
│ - Data utilities                          │
│ - Loss functions                          │
└──────────────────────────────────────────┘
```

### 2.3 Data Flow
**Trace the flow from crystal → model → crystal:**

1. **Input**: Crystal structure (atoms, positions, lattice)
2. **Encoding**: Graph representation via GemNet
3. **Corruption**: Add noise (forward diffusion)
4. **Denoising**: Predict clean structure (reverse diffusion)
5. **Output**: Generated crystal structure

**Files to Read** (in order):
- `mattergen/common/data/data_utils.py` - Data representation
- `mattergen/diffusion/diffusion_base.py` - Base diffusion class
- `mattergen/denoiser.py` - Denoising logic
- `mattergen/generator.py` - Generation pipeline

---

## Phase 3: Deep Dive by Module (6-8 hours)

### 3.1 Diffusion Module (MOST IMPORTANT)
**Directory**: `mattergen/diffusion/`

**Learning Path:**
1. **diffusion_base.py** - Abstract base class for all diffusion models
2. **d3pm.py** - Discrete Diffusion Probabilistic Models (for atom types)
3. **sde_lib.py** - Stochastic Differential Equations (for continuous positions)
4. **sampling.py** - Sampling algorithms (DDPM, DDIM, ODE)
5. **corruption.py** - Forward process noise addition
6. **lightning_module.py** - PyTorch Lightning training wrapper

**Key Concepts to Understand:**
- How discrete (atom types) and continuous (positions) diffusion differ
- Sampling strategies and their trade-offs
- Loss functions for training

**Exercise**:
- Trace a single diffusion step: `t=1000 → t=999 → ... → t=0`
- Understand the noise schedule (beta schedule)

### 3.2 Generator Module
**File**: `mattergen/generator.py`

This is the user-facing interface for generation.

**Key Methods:**
- `generate()` - Main generation entry point
- `sample()` - Calls diffusion sampling
- `relax()` - Structure optimization with force fields

**Exercise**: Follow the call chain from CLI → generator → diffusion → denoiser

### 3.3 Denoiser Module
**File**: `mattergen/denoiser.py`

The neural network that predicts clean data from noisy inputs.

**Architecture:**
- Uses GemNet backbone for graph encoding
- Separate heads for atom types, positions, lattice
- Property conditioning integration

**Read**:
- `mattergen/common/gemnet/gemnet.py` - Graph neural network architecture
- Understand message passing and edge features

### 3.4 Property Embeddings
**File**: `mattergen/property_embeddings.py`

Enables conditional generation (e.g., "generate a material with band gap 2.5 eV").

**Property Types:**
- **Categorical**: Chemical system, space group
- **Continuous**: Band gap, bulk modulus, magnetic density
- **Multiple**: Property compositions

**Exercise**: Generate samples with different property constraints and compare outputs

### 3.5 Adapter (Fine-tuning)
**File**: `mattergen/adapter.py`

Implements LoRA-style adapters for efficient fine-tuning.

**Key Concepts:**
- Parameter-efficient fine-tuning
- Adapter injection into GemNet layers
- Training vs. frozen parameters

### 3.6 Evaluation Module
**Directory**: `mattergen/evaluation/`

**Metrics:**
- **Stability**: M3GNet energy above hull
- **Novelty**: Distance to training set
- **Uniqueness**: Deduplication via structure matching
- **Coverage**: How well the generated set covers chemical/structural space

**Files:**
- `evaluation_utils.py` - Metric computation
- `structure_matcher.py` - Crystal structure comparison algorithms

---

## Phase 4: Training and Fine-tuning (4-6 hours)

### 4.1 Training Pipeline
**Entry Point**: `mattergen/scripts/run.py` → `mattergen_main()`

**Flow:**
1. Hydra config resolution
2. DataModule initialization
3. Lightning module creation
4. Trainer setup (callbacks, loggers)
5. Training loop

**Key Files:**
- `mattergen/diffusion/run.py` - Training execution
- `mattergen/diffusion/lightning_module.py` - Model + training logic
- `mattergen/conf/trainer/*.yaml` - Training hyperparameters

**Exercise**:
- Modify a config file to change learning rate
- Run a short training job (1 epoch) to see the full pipeline

### 4.2 Fine-tuning Pipeline
**Entry Point**: `mattergen/scripts/finetune.py` → `mattergen_finetune()`

**Differences from Base Training:**
- Loads pre-trained checkpoint
- Freezes backbone, trains adapters
- Uses property-specific datasets

**Exercise**: Fine-tune on a small dataset (e.g., band gap data)

### 4.3 Data Processing
**Entry Point**: `mattergen/scripts/csv_to_dataset.py`

Converts CSV files with crystal structures → optimized binary format.

**Key Files:**
- `mattergen/common/data/data_module.py` - PyTorch Lightning DataModule
- `mattergen/common/data/data_utils.py` - Dataset utilities

**Exercise**: Create a small custom dataset from CIF files

---

## Phase 5: Testing and Debugging (2-3 hours)

### 5.1 Run Unit Tests
**Directories**:
- `mattergen/tests/`
- `mattergen/diffusion/tests/`

```bash
pytest mattergen/tests/
pytest mattergen/diffusion/tests/
```

**What Tests Cover:**
- Diffusion forward/backward consistency
- Sampling algorithms
- Data utilities
- Model instantiation
- Property embeddings

### 5.2 Debugging Strategy
**Common Issues:**
1. **CUDA errors**: Check GPU memory, batch sizes
2. **NaN losses**: Check learning rates, gradient clipping
3. **Poor generation quality**: Check sampling steps, guidance scales
4. **Structure matching failures**: Check tolerance parameters

**Useful Debugging Tools:**
- Add `import pdb; pdb.set_trace()` for breakpoints
- Use `HYDRA_FULL_ERROR=1` for detailed config errors
- Enable PyTorch anomaly detection: `torch.autograd.set_detect_anomaly(True)`

---

## Phase 6: Advanced Topics (Optional, 4-6 hours)

### 6.1 Sampling Algorithms
**File**: `mattergen/diffusion/sampling.py`

**Compare:**
- DDPM (Denoising Diffusion Probabilistic Models)
- DDIM (Denoising Diffusion Implicit Models)
- ODE solvers

**Exercise**: Benchmark sampling speed vs. quality trade-offs

### 6.2 Guidance Mechanisms
**How property guidance works:**
1. **Classifier guidance**: Gradient-based steering
2. **Classifier-free guidance**: Unconditional/conditional mixing

**Files to Study:**
- `mattergen/generator.py:_guidance_scale()`
- `mattergen/property_embeddings.py:PropertyEmbedder.forward()`

### 6.3 Loss Functions
**File**: `mattergen/common/losses.py`

**Understand:**
- Variational lower bound (VLB) loss
- Cross-entropy for discrete variables
- MSE for continuous variables
- Multi-task loss balancing

### 6.4 Force Field Relaxation
**Integration**: `mattergen/generator.py:relax()`

Uses MatterSim for structure optimization after generation.

**Why Important**: Raw generated structures may have strained bonds or unrealistic geometries

---

## Phase 7: Extending MatterGen (Variable)

### 7.1 Add a New Property
1. Prepare CSV with structures + property values
2. Update `mattergen/property_embeddings.py` with new embedder
3. Create config in `sampling_conf/`
4. Fine-tune model
5. Test generation

### 7.2 Modify Architecture
**Example Changes:**
- Add layers to GemNet
- Change diffusion noise schedule
- Implement new sampling algorithm

**Files to Modify:**
- `mattergen/common/gemnet/gemnet.py`
- `mattergen/diffusion/d3pm.py` or `sde_lib.py`
- `mattergen/diffusion/sampling.py`

### 7.3 Custom Evaluation Metrics
**Add to**: `mattergen/evaluation/evaluation_utils.py`

**Example Metrics:**
- Specific chemical composition constraints
- Structural motif detection
- Custom stability predictors

---

## Recommended Reading Order (TL;DR Path)

If you want the fastest path to understanding:

1. **README.md** - Get the big picture
2. **mattergen/generator.py** - User-facing API
3. **mattergen/diffusion/diffusion_base.py** - Core abstraction
4. **mattergen/diffusion/d3pm.py** - Discrete diffusion
5. **mattergen/diffusion/sde_lib.py** - Continuous diffusion
6. **mattergen/denoiser.py** - Neural network denoiser
7. **mattergen/common/gemnet/gemnet.py** - GNN backbone
8. **mattergen/diffusion/lightning_module.py** - Training loop
9. **mattergen/evaluation/evaluation_utils.py** - Metrics
10. Run experiments and explore tests

---

## Key Insights to Internalize

### 1. Dual Diffusion Strategy
- **Atom types**: Discrete diffusion (D3PM) with categorical distributions
- **Positions/Lattice**: Continuous diffusion (SDE) with Gaussian noise
- Both are trained jointly but use different math

### 2. Configuration-Driven Design
- Everything is configurable via Hydra YAML files
- Experiment tracking through Weights & Biases
- Easy to swap components without code changes

### 3. Hierarchical Conditioning
- Unconditional generation (base model)
- Chemical system conditioning (elements only)
- Property conditioning (band gap, etc.)
- Multiple properties simultaneously

### 4. Evaluation is Complex
- Generated structures need relaxation (force fields)
- Multiple metrics required (no single "accuracy")
- Reference dataset crucial for novelty/coverage

### 5. Production-Quality Code
- Extensive type hints
- Unit tests for critical paths
- CLI interfaces for all workflows
- Documented configurations

---

## Common Gotchas

1. **Git LFS**: Checkpoints and datasets require Git LFS
2. **GPU Memory**: Generation can be memory-intensive
3. **Sampling Time**: 1000 diffusion steps → slow inference
4. **Property Ranges**: Model trained on specific property ranges
5. **Structure Matching**: Computationally expensive, needs parameters tuning

---

## Resources

### Papers to Read
- **Diffusion Models**: "Denoising Diffusion Probabilistic Models" (Ho et al., 2020)
- **D3PM**: "Structured Denoising Diffusion Models in Discrete State-Spaces" (Austin et al., 2021)
- **MatterGen**: DOI: 10.1038/s41586-025-08628-5

### External Documentation
- **PyTorch Lightning**: https://lightning.ai/docs/pytorch/
- **Hydra**: https://hydra.cc/
- **PyMatGen**: https://pymatgen.org/

### Community
- GitHub Issues: Check for common problems and solutions
- Model Card: Understand limitations and intended use

---

## Next Steps After Understanding

1. **Generate diverse structures**: Test different conditioning strategies
2. **Evaluate quality**: Run full evaluation pipeline on your generations
3. **Fine-tune on custom data**: Create a small dataset with specific properties
4. **Contribute**: Check CONTRIBUTING.md for how to submit improvements
5. **Research**: Explore novel applications (alloys, surface structures, etc.)

---

## Maintenance Notes

- **Model Updates**: Check `checkpoints/` for new pre-trained weights
- **Dataset Updates**: Monitor `data-release/` for new training data
- **Dependencies**: PyTorch ecosystem evolves rapidly, pin versions carefully
- **Testing**: Run full test suite before making significant changes

---

**Happy Learning! The codebase is complex but well-structured. Take your time with each phase.**
