"""
pc_core.py -- shared code for both notebooks.

Predictive coding (PC) and backpropagation (BP) for layered networks,
following Whittington & Bogacz (2017), "An approximation of the error
back-propagation algorithm in a predictive coding network with local Hebbian
synaptic plasticity", Neural Computation 29(5).

-------------------------------------------------------------------------
INDEXING CONVENTION (read this first)
-------------------------------------------------------------------------
The paper numbers layers BACKWARDS: output = layer 0, input = layer l_max.
In code it is more natural to go input -> output, so here:

    code layer k = 0       <->  paper layer l_max   (input, clamped to the image)
    code layer k = K       <->  paper layer 0       (output, clamped to the label)
    code layer k           <->  paper layer l_max - k

W[k-1] (shape n_k x n_{k-1}) maps layer k-1 to layer k. It is the paper's
theta^(l_max - k + 1).  Prediction of layer k:

    mu_k = W_k f(x_{k-1}) + b_k                       (paper Eq. 11)

Output layer is LINEAR (paper footnote 1): its value is compared directly
with the label, no f is applied.

Input layer: the paper clamps x^(l_max) = logit(pixel), so that
f(x^(l_max)) = pixel. We store the activity a0 = f(x_0) = pixel directly,
which is mathematically identical (and avoids logit(0) = -inf).

-------------------------------------------------------------------------
SIGN CONVENTION
-------------------------------------------------------------------------
The paper MAXIMISES F = ln P and E = -1/2 sum (target - output)^2.
PyTorch optimisers MINIMISE, so every function below returns the gradient
of a LOSS (= minus the paper's objective). An "update" Delta W in the
paper's sense is therefore  -grad  here.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch


# =========================================================================
# Activation function
# =========================================================================
def f(x: torch.Tensor) -> torch.Tensor:
    """Logistic sigmoid, as in the paper's MNIST experiment."""
    return torch.sigmoid(x)


def f_prime(x: torch.Tensor) -> torch.Tensor:
    """Derivative of the sigmoid: f'(x) = f(x)(1 - f(x))."""
    s = torch.sigmoid(x)
    return s * (1.0 - s)


# =========================================================================
# Network (shared by BP and PC: the SAME weights are used by both)
# =========================================================================
class Net:
    """A layered network. sizes = [n_input, n_hidden_1, ..., n_output]."""

    def __init__(self, sizes, seed=0, device="cpu", init_gain=4.0):
        """
        Initialisation (paper, MNIST section): uniform in
        [-4 sqrt(6/N), +4 sqrt(6/N)], N = number of neurons in the two layers
        the weight connects (Glorot init scaled by 4 for sigmoids).
        Biases start at zero (the paper does not say: our choice).
        """
        g = torch.Generator().manual_seed(seed)
        self.sizes = list(sizes)
        self.W, self.b = [], []
        for k in range(1, len(sizes)):
            n_in, n_out = sizes[k - 1], sizes[k]
            r = init_gain * math.sqrt(6.0 / (n_in + n_out))
            W = (torch.rand(n_out, n_in, generator=g) * 2 - 1) * r
            self.W.append(W.to(device).requires_grad_(True))
            self.b.append(torch.zeros(n_out, device=device).requires_grad_(True))

    @property
    def K(self) -> int:
        """Index of the output layer (number of weight matrices)."""
        return len(self.W)

    def parameters(self):
        return self.W + self.b

    # ---------------------------------------------------------------------
    @torch.no_grad()
    def forward(self, a0: torch.Tensor):
        """
        Feedforward pass (the ANN of the paper, Eq. 1).
        Returns ys = [None, y_1, ..., y_K]: y_k is the input ("activity")
        of layer k; y_K is the network output (linear).
        """
        ys = [None]
        act = a0
        for k in range(1, self.K + 1):
            y = act @ self.W[k - 1].T + self.b[k - 1]
            ys.append(y)
            act = f(y)  # not used after the last layer
        return ys

    @torch.no_grad()
    def predict(self, a0):
        """Network output. (PC in prediction mode gives exactly this: Eq. 20.)"""
        return self.forward(a0)[-1]


# =========================================================================
# Backpropagation (reference)
# =========================================================================
@torch.no_grad()
def bp_grads(net: Net, a0, target):
    """
    Gradients of the loss  L = 1/(2B) * sum_batch sum_i (target_i - y_K,i)^2
    computed with the explicit BP recursion of the paper (Eqs. 8-9):

        delta_K = target - y_K
        delta_k = (delta_{k+1} W_{k+1}) * f'(y_k)        (hidden layers)
        dE/dW_k = delta_k^T f(y_{k-1})                   (E maximised)

    Returned as LOSS gradients (= -dE/dW / B), lists aligned with net.W / net.b.
    """
    B = a0.shape[0]
    ys = net.forward(a0)
    acts = [a0] + [f(ys[k]) for k in range(1, net.K)]
    deltas = [None] * (net.K + 1)
    deltas[net.K] = target - ys[net.K]
    for k in range(net.K - 1, 0, -1):
        deltas[k] = (deltas[k + 1] @ net.W[k]) * f_prime(ys[k])
    gW = [-(deltas[k].T @ acts[k - 1]) / B for k in range(1, net.K + 1)]
    gb = [-deltas[k].sum(0) / B for k in range(1, net.K + 1)]
    return gW, gb


# =========================================================================
# Predictive coding
# =========================================================================
@dataclass
class PCConfig:
    T: int = 20               # number of inference steps (paper, MNIST: 20)
    beta: float = 0.1         # inference step size (NOT given for MNIST: our choice)
    sigma0: float = 1.0       # variance of the OUTPUT layer, Sigma^(0) in the paper
    scale_by_sigma0: bool = True   # paper: errors multiplied by Sigma^(0) before the update
    error_noise: float = 0.0  # std of Gaussian noise added to error nodes (notebook 2 only)


@torch.no_grad()
def pc_inference(net: Net, a0, target, cfg: PCConfig, generator=None, record=False):
    """
    Learning-mode inference (Algorithm 1 + Eqs. 17-18).

    1. Feedforward pass with the input only: all hidden values start at the
       ANN activities, so all errors are 0 (Algorithm 1 caption).
    2. Clamp the output layer to the target.
    3. Run T Euler steps of
            dx_k = -eps_k + f'(x_k) * (eps_{k+1} W_{k+1})          (Eq. 18)
       on the hidden layers, with eps_k = (x_k - mu_k) / Sigma_k   (Eq. 17)
       Sigma_K = sigma0 (output), Sigma_k = 1 for hidden layers.

    Returns:
      xs   : [None, x_1, ..., x_K]  relaxed values (x_K = target)
      eps  : [None, eps_1, ..., eps_K]  errors at the end of inference
             (including the optional noise, which the synapse would "see")
      info : dict with the feedforward values 'ys' and, if record=True,
             the objective F after each step ('F').
    """
    K = net.K
    ys = net.forward(a0)
    xs = [None] + [ys[k].clone() for k in range(1, K)] + [target.clone()]
    sig = [None] + [1.0] * (K - 1) + [cfg.sigma0]
    F_trace = []

    def errors():
        acts = [a0] + [f(xs[k]) for k in range(1, K)]
        eps = [None]
        for k in range(1, K + 1):
            mu = acts[k - 1] @ net.W[k - 1].T + net.b[k - 1]
            e = (xs[k] - mu) / sig[k]
            if cfg.error_noise > 0:
                e = e + cfg.error_noise * torch.randn(e.shape, generator=generator,
                                                      device=e.device)
            eps.append(e)
        return eps

    def objective(eps):
        # F = -1/2 sum_k Sigma_k * eps_k^2   (= -1/2 sum (x - mu)^2 / Sigma)
        return -0.5 * sum((sig[k] * eps[k] ** 2).sum().item() for k in range(1, K + 1))

    for _ in range(cfg.T):
        eps = errors()
        if record:
            F_trace.append(objective(eps))
        for k in range(1, K):  # hidden layers only; input and output are clamped
            dx = -eps[k] + f_prime(xs[k]) * (eps[k + 1] @ net.W[k])
            xs[k] = xs[k] + cfg.beta * dx  # synchronous update (all layers at once)

    eps = errors()
    if record:
        F_trace.append(objective(eps))
    return xs, eps, {"ys": ys, "F": F_trace}


@torch.no_grad()
def pc_grads(net: Net, a0, target, cfg: PCConfig, generator=None):
    """
    PC weight update (Eq. 19), Hebbian: (post-synaptic error) x (pre-synaptic activity)

        Delta W_k = eps_k^T f(x_{k-1})          (summed over the batch)

    Following the paper, errors are multiplied by Sigma^(0) before the update,
    so that runs with different Sigma^(0) have comparable step sizes.
    Divided by B and negated to be a LOSS gradient comparable with bp_grads.
    """
    B = a0.shape[0]
    xs, eps, info = pc_inference(net, a0, target, cfg, generator=generator)
    acts = [a0] + [f(xs[k]) for k in range(1, net.K)]
    s = cfg.sigma0 if cfg.scale_by_sigma0 else 1.0
    gW = [-(s * eps[k]).T @ acts[k - 1] / B for k in range(1, net.K + 1)]
    gb = [-(s * eps[k]).sum(0) / B for k in range(1, net.K + 1)]
    return gW, gb, {"xs": xs, "eps": eps, **info}


# =========================================================================
# Diagnostics
# =========================================================================
def cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    """Cosine similarity between two tensors (flattened). nan if one is zero."""
    a, b = a.flatten(), b.flatten()
    na, nb = a.norm(), b.norm()
    if na == 0 or nb == 0:
        return float("nan")
    return float((a @ b) / (na * nb))


def layer_alignment(gW_pc, gW_bp):
    """Per-layer cosine similarity between PC and BP weight gradients
    (index 0 = first weight matrix, i.e. input -> first hidden)."""
    return [cosine(p, q) for p, q in zip(gW_pc, gW_bp)]


def global_alignment(gW_pc, gb_pc, gW_bp, gb_bp):
    """Cosine similarity of the full parameter-gradient vectors."""
    p = torch.cat([t.flatten() for t in gW_pc + gb_pc])
    q = torch.cat([t.flatten() for t in gW_bp + gb_bp])
    return cosine(p, q)


@torch.no_grad()
def error_rate(net: Net, a0, labels, batch=2000) -> float:
    """Classification error (%) using the forward pass = PC prediction mode."""
    wrong = 0
    for i in range(0, a0.shape[0], batch):
        out = net.predict(a0[i:i + batch])
        wrong += (out.argmax(1) != labels[i:i + batch]).sum().item()
    return 100.0 * wrong / a0.shape[0]


# =========================================================================
# Data
# =========================================================================
@dataclass
class Data:
    x_train: torch.Tensor
    t_train: torch.Tensor
    y_train: torch.Tensor
    x_val: torch.Tensor
    t_val: torch.Tensor
    y_val: torch.Tensor
    x_test: torch.Tensor
    t_test: torch.Tensor
    y_test: torch.Tensor
    name: str = ""


def make_targets(labels, n_classes, hi=0.97, lo=0.03):
    """One-hot-like targets with 0.97 / 0.03 (paper, MNIST section)."""
    t = torch.full((labels.shape[0], n_classes), lo)
    t[torch.arange(labels.shape[0]), labels] = hi
    return t


def load_data(name="mnist", n_val=10_000, clip=0.01, seed=0, device="cpu", root="data"):
    """
    name = "mnist"  : real experiment (downloads MNIST with torchvision).
    name = "digits" : scikit-learn's offline 8x8 digits -- ONLY for a quick
                      smoke test that the code runs; not comparable to the paper.

    Pixels are scaled to [0, 1] then clipped to [clip, 1 - clip]. This is the
    activity f(x_input); it is equivalent to the paper's inverse-logistic
    preprocessing with clipping (our choice: the paper does not give a value).

    Validation set: the last n_val images of a seeded shuffle of the training
    set (the paper says "validation" without defining it: our choice).
    The official 10k test set is kept apart and reported separately.
    """
    if name == "mnist":
        import torchvision
        tr = torchvision.datasets.MNIST(root, train=True, download=True)
        te = torchvision.datasets.MNIST(root, train=False, download=True)
        xtr = tr.data.reshape(-1, 784).float() / 255.0
        ytr = tr.targets.clone()
        xte = te.data.reshape(-1, 784).float() / 255.0
        yte = te.targets.clone()
    elif name == "digits":
        from sklearn.datasets import load_digits
        d = load_digits()
        x = torch.tensor(d.data, dtype=torch.float32) / 16.0
        y = torch.tensor(d.target)
        xtr, ytr, xte, yte = x[:1400], y[:1400], x[1400:], y[1400:]
        n_val = min(n_val, 300)
    else:
        raise ValueError(name)

    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(xtr.shape[0], generator=g)
    xtr, ytr = xtr[perm], ytr[perm]
    xva, yva = xtr[-n_val:], ytr[-n_val:]
    xtr, ytr = xtr[:-n_val], ytr[:-n_val]

    c = lambda x: x.clamp(clip, 1 - clip).to(device)
    n_cls = 10
    return Data(c(xtr), make_targets(ytr, n_cls).to(device), ytr.to(device),
                c(xva), make_targets(yva, n_cls).to(device), yva.to(device),
                c(xte), make_targets(yte, n_cls).to(device), yte.to(device),
                name=name)


# =========================================================================
# Training loop (identical for BP and PC except for the gradient function)
# =========================================================================
def train(method: str, data: Data, sizes, seed=0, epochs=1, batch=20, lr=1e-3,
          pc_cfg: PCConfig | None = None, eval_every=500, align_every=0,
          probe_size=200, device="cpu", verbose=True, epoch_callback=None):
    """
    method = "bp" or "pc".
    Both use Adam (lr 1e-3, batch 20, as in the paper) on the gradients
    returned by bp_grads / pc_grads, the same initialisation (same seed) and
    the same mini-batch order (same seed).

    Logs, every `eval_every` iterations: train error (on a fixed 10k subset,
    to save time), validation error.
    If align_every > 0 (PC only): also logs the cosine similarity between the
    PC update and the BP gradient at the CURRENT weights, on a fixed probe
    batch (global and per layer).
    """
    torch.manual_seed(seed)
    net = Net(sizes, seed=seed, device=device)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    gen = torch.Generator(device=device).manual_seed(seed + 12345)

    n = data.x_train.shape[0]
    sub = torch.randperm(n, generator=torch.Generator().manual_seed(seed))[:10_000].to(device)
    probe_x, probe_t = data.x_train[:probe_size], data.t_train[:probe_size]

    log = {"iter": [], "train_err": [], "val_err": [],
           "align_iter": [], "align_global": [], "align_layers": []}

    def evaluate(it):
        log["iter"].append(it)
        log["train_err"].append(error_rate(net, data.x_train[sub], data.y_train[sub]))
        log["val_err"].append(error_rate(net, data.x_val, data.y_val))

    def align(it):
        gWp, gbp, _ = pc_grads(net, probe_x, probe_t, pc_cfg)
        gWb, gbb = bp_grads(net, probe_x, probe_t)
        log["align_iter"].append(it)
        log["align_global"].append(global_alignment(gWp, gbp, gWb, gbb))
        log["align_layers"].append(layer_alignment(gWp, gWb))

    it = 0
    evaluate(it)
    if method == "pc" and align_every:
        align(it)
    order_gen = torch.Generator().manual_seed(seed)
    for ep in range(epochs):
        perm = torch.randperm(n, generator=order_gen).to(device)
        for i in range(0, n - batch + 1, batch):
            idx = perm[i:i + batch]
            a0, tgt = data.x_train[idx], data.t_train[idx]
            if method == "bp":
                gW, gb = bp_grads(net, a0, tgt)
            else:
                gW, gb, _ = pc_grads(net, a0, tgt, pc_cfg, generator=gen)
            for p, g in zip(net.parameters(), gW + gb):
                p.grad = g
            opt.step()
            it += 1
            if it % eval_every == 0:
                evaluate(it)
            if method == "pc" and align_every and it % align_every == 0:
                align(it)
        if epoch_callback is not None:
            epoch_callback(net, ep + 1, it)   # optional hook (used by the follow-up experiments)
        if verbose:
            print(f"  [{method}{'' if method == 'bp' else f' S0={pc_cfg.sigma0:g}'} seed {seed}] "
                  f"epoch {ep + 1}/{epochs}: train {log['train_err'][-1]:.2f}%  "
                  f"val {log['val_err'][-1]:.2f}%")
    log["test_err"] = error_rate(net, data.x_test, data.y_test)
    log["final_val_err"] = error_rate(net, data.x_val, data.y_val)
    return net, log
