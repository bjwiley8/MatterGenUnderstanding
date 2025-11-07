# GemNetTDenoiser: The Neural Network That Learns to Denoise Crystals

The **GemNetTDenoiser** is the core neural network in MatterGen that learns to predict clean crystal structures from noisy ones. It combines a powerful Graph Neural Network (GemNetT) with specialized output heads for the three components of a crystal.

---

## What is GemNetTDenoiser?

Think of it as a **crystal structure translator** that takes:
- **Input:** Noisy/corrupted crystal structure + noise level (timestep t)
- **Output:** Prediction of what the original clean structure looked like

### The Architecture

```
                    ┌─────────────────────────────────┐
                    │   GemNetTDenoiser               │
                    │                                 │
   Noisy Crystal ──>│  ┌───────────────────────────┐ │
   + Timestep t     │  │   Timestep Encoding       │ │──> Encodes t into 512-dim vector
   + Properties     │  │   (t → 512-dim vector)    │ │
                    │  └───────────────────────────┘ │
                    │            │                    │
                    │            ▼                    │
                    │  ┌───────────────────────────┐ │
                    │  │   Property Embeddings     │ │──> Encodes properties (band gap, etc.)
                    │  │   (properties → vectors)  │ │
                    │  └───────────────────────────┘ │
                    │            │                    │
                    │            ▼                    │
                    │  ┌───────────────────────────┐ │
                    │  │                           │ │
                    │  │   GemNetT Backbone        │ │──> Graph Neural Network
                    │  │   (processes graph of     │ │    (4 message-passing layers)
                    │  │    crystal structure)     │ │
                    │  │                           │ │
                    │  └───────────────────────────┘ │
                    │            │                    │
                    │            ▼                    │
                    │  ┌─────────┬─────────┬────────┐│
                    │  │ Atom    │ Lattice │ Pos    ││
                    │  │ Types   │ Head    │ Head   ││──> Three prediction heads
                    │  │ Head    │         │        ││
                    │  └─────────┴─────────┴────────┘│
                    │      │          │         │     │
                    └──────┼──────────┼─────────┼─────┘
                           ▼          ▼         ▼
                      Atom logits  Lattice  Position
                      (101 probs)   noise    noise
```

---

## Main Components

### 1. **Timestep Encoding (NoiseLevelEncoding)**

```python
t_enc = self.noise_level_encoding(t)  # t → 512-dimensional vector
```

**What it does:**
- Converts timestep number (e.g., t=734) into a 512-dimensional embedding
- Uses sinusoidal encoding (similar to transformers)
- This tells the model "how noisy is this input?"

**Why it matters:**
- At t=1000: Model knows it's pure noise → make rough chemical guess
- At t=500: Model knows it's half-corrupted → refine structure
- At t=1: Model knows it's almost clean → polish details

---

### 2. **Property Embeddings**

```python
property_embedding_values = get_property_embeddings(
    batch=x, property_embeddings=self.property_embeddings
)
```

**What it does:**
- Encodes conditioning properties (band gap, chemical system, etc.) into vectors
- Each property type has its own embedding module
- These embeddings are concatenated with the timestep encoding

**Example:**
```python
# If generating with band_gap=2.5 and chemical_system="Ca-O-Ti"
embeddings = [
    timestep_enc,        # 512 dims: "this is 73% noisy"
    band_gap_enc,        # N dims: "target band gap = 2.5 eV"
    chem_system_enc,     # M dims: "must use Ca, O, Ti only"
]
z_per_crystal = concatenate(embeddings)  # Combined conditioning vector
```

**Properties available:**
- `dft_band_gap`: Electronic band gap
- `dft_mag_density`: Magnetic density
- `chemical_system`: Which elements to use
- `space_group`: Crystal symmetry
- `ml_bulk_modulus`: Mechanical stiffness
- And more...

---

### 3. **GemNetT: The Graph Neural Network Backbone**

This is the **heart** of the model. It treats the crystal as a graph and learns representations of atoms and their interactions.

#### **How Crystals Become Graphs:**

```
Crystal Structure:
    Ca at (0.0, 0.0, 0.0)
    Ti at (0.5, 0.5, 0.5)
    O  at (0.5, 0.5, 0.0)
    O  at (0.5, 0.0, 0.5)
    O  at (0.0, 0.5, 0.5)
    Lattice: a=3.9Å, b=3.9Å, c=3.9Å

           ↓

Graph Representation:
    Nodes = Atoms (Ca, Ti, O, O, O)
    Edges = Bonds within 7Å cutoff

         O
        /│\
       / │ \
      O--Ti--O    (Ti is bonded to 6 O atoms in octahedron)
       \ │ /
        \│/
         O
```

#### **GemNetT Architecture:**

**Key Parameters:**
```python
cutoff: 7.0Å              # Only consider atoms within 7Å of each other
max_neighbors: 50         # Max edges per atom
num_blocks: 4             # 4 message-passing layers (depth)
emb_size: 512             # 512-dimensional embeddings
```

**What makes GemNetT special:**

1. **Radial Basis Functions (RBFs):** Encode distances between atoms
   ```python
   rbf = self.radial_basis(distances)  # Distance → smooth function
   ```

2. **Spherical Harmonics:** Encode angles between bonds (triplet interactions)
   ```python
   # For three atoms A-B-C, encode the angle at B
   cbf = self.cbf_basis3(distances, angles)
   ```

3. **Message Passing:** Information flows through the graph
   ```
   Iteration 1: Each atom learns about immediate neighbors
   Iteration 2: Information from 2 bonds away
   Iteration 3: Information from 3 bonds away
   Iteration 4: Information from 4 bonds away
   ```

#### **The Forward Pass Through GemNetT:**

```python
# Step 1: Embed atoms
h = self.atom_emb(atomic_numbers)  # [H=1, C=6, O=8, ...] → 512-dim vectors

# Step 2: Add timestep + property conditioning
h = cat([h, z_per_atom], dim=1)    # Merge with conditioning
h = self.atom_latent_emb(h)        # Project to final size

# Step 3: Embed edges (bonds)
m = self.edge_emb(h, rbf, source_atoms, target_atoms)

# Step 4: Message passing (4 iterations)
for interaction_block in self.int_blocks:
    h, m = interaction_block(
        h=h,              # atom embeddings
        m=m,              # edge embeddings
        rbf=rbf,          # radial basis functions
        cbf=cbf,          # circular basis functions (angles)
    )
    # h now contains information from wider neighborhood

# Step 5: Output
node_embeddings = h      # Final atom representations (512-dim each)
forces = edge_to_force(m)  # Convert edge info to position predictions
```

**What the model learns:**
- **Chemistry:** "Oxygen usually bonds with metals"
- **Geometry:** "Ti-O bonds are typically 1.9-2.1Å"
- **Coordination:** "Ti in perovskites has 6 oxygen neighbors"
- **Periodicity:** "Atoms repeat in periodic patterns"

---

### 4. **Three Prediction Heads**

After GemNetT processes the graph, three specialized heads make predictions:

#### **A. Atom Type Head**

```python
self.fc_atom = nn.Linear(hidden_dim, MAX_ATOMIC_NUM + 1)  # 512 → 101
pred_atom_types = self.fc_atom(node_embeddings)
```

**Output:** For each atom, a probability distribution over 101 categories

**Example output for one atom:**
```python
[
  P(H)=0.01, P(He)=0.00, ..., P(Ca)=0.05, ...,
  P(Ti)=0.85,  # ← 85% confident it's Titanium
  P(O)=0.08, ..., P([MASK])=0.01
]
```

**Element Masking:**
```python
# During generation, mask disallowed elements
if chemical_system == "Ca-O-Ti":
    set P(Fe)=0, P(Al)=0, P(Si)=0, ...  # Only allow Ca, O, Ti
```

This happens in `mask_disallowed_elements()` function.

#### **B. Position Head (Forces)**

```python
forces = output.forces  # Cartesian coordinates (x, y, z) in Ångströms
```

**What it predicts:**
- The **noise** added to atomic positions (in Cartesian coordinates)
- Or equivalently, which direction to move atoms to denoise them

**Example:**
```python
# Noisy position: (0.61, 0.43, 0.52)
# Model predicts noise: (0.11, -0.07, 0.02)
# Implied clean position: (0.50, 0.50, 0.50)
```

**Conversion to fractional coordinates:**
```python
# Forces are predicted in Cartesian, converted to fractional
frac_noise = lattice.inverse() @ cart_noise
```

#### **C. Lattice Head (Stress)**

```python
stress = output.stress  # 3×3 matrix per crystal
```

**What it predicts:**
- Updates to the lattice vectors (unit cell size/shape)
- Represented as a 3×3 symmetric matrix

**Example:**
```python
# Noisy lattice: a=4.7Å, b=3.2Å, c=4.1Å
# Model predicts stress tensor → implies correction
# Clean lattice: a=3.9Å, b=3.9Å, c=3.9Å
```

**How it works:**
- Uses edge embeddings (bond information)
- Applies radial basis functions (distance-dependent)
- Aggregates across all edges to get lattice update

---

## The Complete Forward Pass

Let's trace one complete denoising prediction:

### **Input:**

```python
Noisy structure at t=734:
  atoms = [Ca, [MASK], O, [MASK], O]
  positions = [(0.12, 0.08, 0.03), (0.61, 0.43, 0.52), ...]  # Noisy
  lattice = [[4.7, 0, 0], [0, 3.2, 0], [0, 0, 4.1]]         # Distorted
  t = 734
  properties = {band_gap: 2.5}
```

### **Step-by-Step Processing:**

**1. Encode Timestep:**
```python
t_enc = noise_level_encoding(734)  # → 512-dim vector
```

**2. Encode Properties:**
```python
band_gap_enc = property_embeddings(2.5)  # → N-dim vector
z_per_crystal = cat([t_enc, band_gap_enc])  # Combined conditioning
```

**3. Build Graph:**
```python
# Convert to Cartesian coordinates
cart_pos = frac_to_cart(positions, lattice)

# Find all atom pairs within 7Å
edges = radius_graph(cart_pos, cutoff=7.0)
# Result: [(0→1), (0→2), (1→0), (1→2), ...]

# Compute distances and angles
distances = ||pos[i] - pos[j]||  # For each edge
angles = angle(edge_ij, edge_ik)  # For triplets i-j-k
```

**4. Embed Atoms:**
```python
h = atom_emb([Ca, [MASK], O, [MASK], O])
# → [[emb_Ca], [emb_MASK], [emb_O], [emb_MASK], [emb_O]]

# Add conditioning
h = cat([h, z_per_crystal[batch_idx]], dim=1)
h = atom_latent_emb(h)  # → 512-dim per atom
```

**5. Embed Edges:**
```python
rbf = radial_basis(distances)  # Smooth distance encoding
m = edge_emb(h, rbf, source_idx, target_idx)  # → 512-dim per edge
```

**6. Message Passing (4 Layers):**
```python
for layer in [1, 2, 3, 4]:
    # Update atom embeddings based on neighbors
    h = interaction_block(h, m, rbf, cbf)

# After 4 layers, each atom "knows" about:
# - Immediate neighbors (layer 1)
# - 2-bond neighbors (layer 2)
# - 3-bond neighbors (layer 3)
# - 4-bond neighbors (layer 4)
```

**7. Make Predictions:**
```python
# Atom types
logits = fc_atom(h)  # 512 → 101 logits per atom
# [[P(Ca)=0.9, ...], [P(Ti)=0.85, ...], [P(O)=0.95, ...], ...]

# Positions
forces = output_block_forces(h, m, rbf)  # Cartesian noise
# [(0.12, 0.08, 0.03), (-0.11, 0.07, -0.02), ...]

# Lattice
stress = lattice_update_block(m, rbf, edges)  # 3×3 matrix
# [[0.8, 0, 0], [0, -0.7, 0], [0, 0, 0.2]]
```

**8. Apply Element Masking (During Generation):**
```python
if chemical_system == "Ca-O-Ti":
    # Zero out probabilities for elements not in the system
    mask_disallowed_elements(logits, allowed=[Ca, O, Ti])
```

### **Output:**

```python
Predicted clean structure:
  atoms = [Ca, Ti, O, O, O]  # Unmasked!
  position_noise = [(0.12, 0.08, 0.03), ...]  # To subtract
  lattice_update = [[0.8, 0, 0], ...]  # To apply
```

---

## Key Features of GemNetTDenoiser

### 1. **Equivariance**
- Predictions are **rotation/translation invariant**
- If you rotate the crystal, predictions rotate accordingly
- Uses vector representations and geometric features

### 2. **Periodic Boundary Conditions**
- Handles crystal periodicity correctly
- Atoms can interact across unit cell boundaries
- Uses `to_jimages` to track periodic images

### 3. **Conditional Generation**
- Can condition on multiple properties simultaneously
- Properties are injected at the atom level (`z_per_crystal[batch_idx]`)
- Classifier-free guidance during sampling

### 4. **Element Masking**
- Prevents generation of radioactive/unstable elements
- Respects chemical system constraints
- Applied only during sampling (not training)

---

## Comparison: Training vs. Generation

### **During Training:**

```python
# Input: Noisy crystal at random timestep t
noisy_crystal = add_noise(clean_crystal, t=random(1, 1000))

# Forward pass
prediction = denoiser(noisy_crystal, t)

# Loss: How different is prediction from TRUE clean structure?
loss = compare(prediction, clean_crystal)

# Element masking: OFF (allow model to learn all elements)
```

### **During Generation:**

```python
# Input: Pure noise at t=1000
noisy_crystal = pure_random_noise

# Forward pass (1000 times, t=1000→999→...→1)
for t in [1000, 999, ..., 1]:
    prediction = denoiser(noisy_crystal, t)
    noisy_crystal = take_step_toward(prediction)

# Element masking: ON (respect chemical system constraints)
```

---

## Computational Cost

**Parameters:**
- GemNetT backbone: ~10-50M parameters
- Atom type head: ~50K parameters
- Total: ~10-50M parameters

**Memory:**
- Depends on number of atoms and edges
- Typical crystal (20 atoms): ~1-2GB GPU memory
- Batch size limited by graph size

**Speed:**
- Forward pass: ~10-100ms per structure (GPU)
- 1000 denoising steps: ~10-100 seconds per structure
- Bottleneck: Graph construction and message passing

---

## Why This Architecture?

**Alternatives considered:**

| Approach | Why NOT Used |
|----------|--------------|
| **Simple MLP** | Can't handle variable number of atoms, ignores geometry |
| **CNN** | Doesn't handle irregular atom positions, not rotationally equivariant |
| **Transformer** | Expensive for large graphs, doesn't encode 3D geometry well |
| **GemNetT (chosen)** | ✅ Handles graphs, equivariant, proven for materials |

**GemNetT advantages:**
- Originally designed for atomistic simulations (proven for crystals)
- Encodes 3D geometry through RBFs and spherical harmonics
- Scalable to hundreds of atoms
- Respects physical symmetries (rotation, translation, permutation)

---

## Summary

**GemNetTDenoiser = Graph Neural Network + Diffusion Model**

```
Input (noisy crystal + timestep + properties)
    ↓
Timestep Encoding (t → vector)
    ↓
Property Encoding (band gap, etc. → vectors)
    ↓
GemNetT Graph Neural Network
  │
  ├─ Build graph (atoms=nodes, bonds=edges)
  ├─ Embed atoms (atomic number → vector)
  ├─ Embed edges (distance → vector via RBF)
  ├─ Message passing (4 layers, learn from neighbors)
  └─ Node embeddings (512-dim per atom)
    ↓
Three Prediction Heads
  ├─ Atom types (101 logits)
  ├─ Positions (3D noise vector)
  └─ Lattice (3×3 stress tensor)
    ↓
Output (predicted clean structure)
```

**The model learns:**
- Chemistry (which elements bond)
- Geometry (bond lengths, angles)
- Physics (stable configurations)
- From 600K training examples
- Across all noise levels (t=1 to t=1000)

**The result:**
A powerful denoiser that can generate novel crystal structures by iteratively refining random noise into chemically plausible, thermodynamically stable materials!
