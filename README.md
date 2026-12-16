# Adam & BatchNorm from scratch

An educational project: two classic deep learning building blocks written by hand in PyTorch, each checked against its built-in counterpart.

| File | What it implements | Checked against |
|---|---|---|
| `adam.py` | The Adam optimizer | `torch.optim.Adam` |
| `batchnorm.py` | Batch Normalization for 2D inputs `(N, C)` | `torch.nn.BatchNorm1d` |

## Running

Requires Python 3 and PyTorch (tested with Python 3.14 and torch 2.15).

```bash
python -m venv venv
source venv/bin/activate
pip install torch
python adam.py
python batchnorm.py
```

---

## 1. Adam (`adam.py`)

The implementation follows Algorithm 1 from Kingma & Ba, *Adam: A Method for Stochastic Optimization* (2014), [arXiv:1412.6980](https://arxiv.org/abs/1412.6980).

### What Adam does

For each parameter θ with gradient g at step t:

```
m_t = β1 · m_{t-1} + (1 − β1) · g_t        # moving average of gradients (1st moment)
v_t = β2 · v_{t-1} + (1 − β2) · g_t²       # moving average of squared gradients (2nd moment)

m̂_t = m_t / (1 − β1^t)                     # bias correction: m and v start at 0,
v̂_t = v_t / (1 − β2^t)                     # so early averages are too small

θ_t = θ_{t-1} − α · m̂_t / (√v̂_t + ε)       # update
```

- `m` acts like momentum: it smooths out noisy gradients.
- `v` measures how large a parameter's gradients usually are. Dividing by `√v̂` gives each parameter its own step size: smaller steps where gradients are large, larger steps where they are small.
- Default values: α = 1e-3, β1 = 0.9, β2 = 0.999, ε = 1e-8.

### What's in the file

| Part | Purpose |
|---|---|
| `MyAdam` | Adam as a subclass of `torch.optim.Optimizer`. It keeps `t`, `m` and `v` for each parameter in `self.state`. |
| `MLP` | A small network: Linear(10 → 32) → ReLU → Linear(32 → 1). |
| `train` | Runs the training loop with `BCEWithLogitsLoss` and returns the loss at every step. |
| `__main__` | The experiment described below. |

### The experiment

1. Create an MLP and an exact copy of it (`copy.deepcopy`), so both start with the same weights.
2. Make a toy binary classification task: 256 random 10-dimensional points, label = 1 if the first feature is positive.
3. Train one model with `MyAdam` and the other with `torch.optim.Adam`, 200 steps each, lr = 1e-3.
4. Compare the loss curves and the final weights.

Expected output of `python adam.py`:

```
loss[0], loss[-1] MyAdam: 0.696962296962738 0.27125847339630127
loss[0], loss[-1] torch : 0.696962296962738 0.2712584137916565
max |Δloss| 1.1920928955078125e-07
losses allclose: True
weights allclose: True
```

The largest loss difference is about 1.2e-7, which is float32 rounding error. The implementation matches PyTorch's.

---

## 2. Batch Normalization (`batchnorm.py`)

The implementation follows Algorithms 1 and 2 from Ioffe & Szegedy, *Batch Normalization: Accelerating Deep Network Training by Reducing Internal Covariate Shift* (2015), [arXiv:1502.03167](https://arxiv.org/abs/1502.03167).

### What BatchNorm does

**Training** (Algorithm 1). For a mini-batch of m examples, separately for each feature:

```
μ_B  = (1/m) · Σ x_i                    # batch mean
σ²_B = (1/m) · Σ (x_i − μ_B)²           # batch variance (biased)

x̂_i = (x_i − μ_B) / √(σ²_B + ε)         # normalize to mean 0, variance 1
y_i = γ · x̂_i + β                       # learnable scale and shift
```

At the same time, running estimates for inference are updated:

```
running_mean = (1 − momentum) · running_mean + momentum · μ_B
running_var  = (1 − momentum) · running_var  + momentum · σ²_B · m/(m − 1)   # unbiased
```

**Inference** (Algorithm 2). The batch statistics are replaced by `running_mean` and `running_var`, so the output for an example does not depend on the other examples in the batch. This also makes a batch of size 1 work.

- `γ` and `β` let the network undo the normalization if that is useful; with γ = √(σ² + ε) and β = μ, the layer becomes the identity.
- Normalization uses the biased variance, but the running estimate stores the unbiased one (factor m/(m − 1)). This matches the paper and PyTorch.
- Default values: ε = 1e-5, momentum = 0.1 (PyTorch's convention: the weight of the *new* value).

### What's in the file

| Part | Purpose |
|---|---|
| `MyBatchNorm1d` | BatchNorm as an `nn.Module`. `γ`, `β` are `nn.Parameter`s; `running_mean`, `running_var` are buffers (saved in `state_dict`, but not trained). Backward is left to autograd. |
| `__main__` | The test described below. |

### The test

1. Create `MyBatchNorm1d(8)` and `nn.BatchNorm1d(8)`.
2. **Train mode, 5 steps:** feed the same random batch (64 × 8, mean ≈ 2, std ≈ 3) to both, backpropagate the same random weighted sum, and compare:
   - outputs,
   - gradients with respect to the input, `γ` and `β`,
   - `running_mean` and `running_var`.
3. **Eval mode:** compare outputs on a new batch of 16, and on a batch of size 1.

Expected output of `python batchnorm.py`:

```
train step 0: {'output': True, 'grad x': True, 'grad y': True, 'grad b': True, 'run mean': True, 'run var': True}
train step 1: {'output': True, 'grad x': True, 'grad y': True, 'grad b': True, 'run mean': True, 'run var': True}
train step 2: {'output': True, 'grad x': True, 'grad y': True, 'grad b': True, 'run mean': True, 'run var': True}
train step 3: {'output': True, 'grad x': True, 'grad y': True, 'grad b': True, 'run mean': True, 'run var': True}
train step 4: {'output': True, 'grad x': True, 'grad y': True, 'grad b': True, 'run mean': True, 'run var': True}
eval output: True | eval, batch of 1: True

ALL MATCH: True
```

(`grad y` and `grad b` are the gradients of γ and β.)

---

## Ideas for further study

**Adam**
- Add weight decay, then AdamW (decoupled weight decay, Loshchilov & Hutter, 2017).
- Remove the bias correction and see how the first steps change.
- Compare Adam with SGD and SGD with momentum on the same task and plot the loss curves.
- Try other β1, β2 and learning rate values.

**BatchNorm**
- Write the backward pass by hand (a custom `torch.autograd.Function`) and compare it with autograd.
- Add `BatchNorm2d` for images `(N, C, H, W)`: statistics over `N, H, W` for each channel.
- Train the MLP from `adam.py` with and without BatchNorm and compare the loss curves.
- Implement LayerNorm and compare: it normalizes over features instead of over the batch.

## Note

Don't name your own files after standard library modules (`copy.py`, `math.py`, `random.py`, ...). Python finds the local file first, which breaks imports inside libraries such as torch.
