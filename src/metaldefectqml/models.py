"""Hybrid quantum-classical models and parameter-matched classical baselines.

Inputs to every model in this file are already-compressed, circuit-sized vectors of n values
(angles in [0, pi] from ``compress.PCAAngleMap``), optionally together with a classical feature
vector ``c`` that is concatenated to the circuit outputs (hybrid fusion) and/or fed to the depth
controller.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .circuits import WEIGHTS_PER_QUBIT, make_circuit
from .fastsim import RingSimulator


def count_params(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters() if p.requires_grad)


class FixedDepthVQC(nn.Module):
    """Angle-encoded VQC of fixed depth -> Pauli-Z expectations -> linear readout.

    With ``fuse_dim`` > 0 the readout sees [quantum outputs, classical features c].

    With ``in_dim`` set, the input x is a full (standardised) feature vector of that length, and a
    trainable linear projection maps it to circuit angles (pi/2) * tanh(W x + b), as in Garg et al.
    (2026). Otherwise x must already be n_qubits angles (for example from ``PCAAngleMap``).
    """

    def __init__(self, n_qubits: int, depth: int, n_classes: int = 6, ansatz: str = 'ring',
                 fuse_dim: int = 0, noise: float = 0.0, seed: int = 0, in_dim: int | None = None):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.depth = depth
        self.circuit = make_circuit(n_qubits, ansatz, noise=noise)
        self.q_weights = nn.Parameter(2 * math.pi * torch.rand(depth, n_qubits, WEIGHTS_PER_QUBIT[ansatz], generator=g))
        self.fuse_dim = fuse_dim
        self.readout = nn.Linear(n_qubits + fuse_dim, n_classes)
        # created after the readout so that models without a projection keep the pilot's RNG order
        self.proj = nn.Linear(in_dim, n_qubits) if in_dim else None

    def encode(self, x):
        return x if self.proj is None else (math.pi / 2) * torch.tanh(self.proj(x))

    def quantum_features(self, x):
        return self.circuit(self.encode(x), self.q_weights, self.depth)

    def forward(self, x, c=None):
        q = self.quantum_features(x)
        if self.fuse_dim:
            q = torch.cat([q, c], dim=1)
        return self.readout(q), {}


class AdaptiveDepthVQC(nn.Module):
    """Per-sample circuit depth chosen by a classical controller (after Garg et al., 2026).

    Training: the circuit is evaluated at every depth 1..D_max (simulation only), and the outputs
    are mixed with a straight-through hard Gumbel-Softmax sample, so each sample's forward value
    uses exactly one depth while gradients reach the controller. The returned ``expected_depth``
    (sum_k k * pi_k) is used for the resource penalty  loss = CE + lambda * E[depth].

    Inference: depth = argmax pi; only that depth is executed for each sample.

    ``routing='random'`` replaces the controller with a uniform random depth (ablation); at
    inference the random depths come from a generator seeded with ``seed``, so runs are repeatable.

    ``depth_cost`` gives the cost of each depth 1..D_max used in the penalty
    loss = CE + lambda * E_pi[cost(d)]. The default, cost(d) = d, is the uniform per-layer penalty
    of Garg et al.; the noise-aware controllers pass a device-specific cost instead.

    ``simulator='fast'`` (ring ansatz, noise-free only) uses ``fastsim.RingSimulator``, which
    returns all depths in one pass and agrees with PennyLane to numerical precision
    (tests/test_fastsim.py). ``'pennylane'`` uses ``circuits.make_circuit``.
    """

    def __init__(self, n_qubits: int, max_depth: int = 4, n_classes: int = 6, ansatz: str = 'ring',
                 controller_dim: int | None = None, controller_hidden: int = 16, fuse_dim: int = 0,
                 tau: float = 1.0, routing: str = 'learned', noise: float = 0.0, seed: int = 0,
                 simulator: str = 'pennylane', depth_cost=None):
        super().__init__()
        if routing not in ('learned', 'random'):
            raise ValueError(routing)
        if simulator not in ('pennylane', 'fast'):
            raise ValueError(simulator)
        if simulator == 'fast' and (ansatz != 'ring' or noise > 0):
            raise ValueError("simulator='fast' supports the noise-free ring ansatz only")
        g = torch.Generator().manual_seed(seed)
        self.max_depth, self.tau, self.routing, self.seed = max_depth, tau, routing, seed
        self.n_qubits, self.simulator = n_qubits, simulator
        self.circuit = make_circuit(n_qubits, ansatz, noise=noise)
        self.fast = RingSimulator(n_qubits) if simulator == 'fast' else None
        self.q_weights = nn.Parameter(2 * math.pi * torch.rand(max_depth, n_qubits, WEIGHTS_PER_QUBIT[ansatz], generator=g))
        cdim = controller_dim if controller_dim is not None else n_qubits
        self.controller = None
        if routing == 'learned':
            self.controller = nn.Sequential(nn.Linear(cdim, controller_hidden), nn.ReLU(),
                                            nn.Linear(controller_hidden, max_depth))
        self.fuse_dim = fuse_dim
        self.readout = nn.Linear(n_qubits + fuse_dim, n_classes)
        self.register_buffer('depths', torch.arange(1, max_depth + 1, dtype=torch.float32))
        cost = self.depths.clone() if depth_cost is None else torch.as_tensor(depth_cost, dtype=torch.float32)
        if cost.shape != (max_depth,):
            raise ValueError(f'depth_cost must have {max_depth} entries')
        self.register_buffer('depth_cost', cost)

    def _all_depths(self, x):
        """(batch, D_max, n_qubits) expectations at every depth (simulation only)."""
        if self.fast is not None:
            return self.fast(x, self.q_weights).to(x.dtype)
        return torch.stack([self.circuit(x, self.q_weights, d) for d in range(1, self.max_depth + 1)], dim=1)

    def _depth_distribution(self, ctrl_in):
        b = ctrl_in.shape[0]
        if self.routing == 'random':
            pi = torch.full((b, self.max_depth), 1.0 / self.max_depth, device=ctrl_in.device)
            return torch.log(pi), pi
        logits = self.controller(ctrl_in)
        return logits, F.softmax(logits, dim=1)

    def forward(self, x, c=None, ctrl_in=None):
        ctrl_in = x if ctrl_in is None else ctrl_in
        logits, pi = self._depth_distribution(ctrl_in)
        if self.training:
            if self.routing == 'random':
                choice = F.one_hot(torch.randint(0, self.max_depth, (x.shape[0],)), self.max_depth).to(x.dtype)
            else:
                choice = F.gumbel_softmax(logits, tau=self.tau, hard=True)  # straight-through
            q_all = self._all_depths(x)
            q = (choice.unsqueeze(-1) * q_all).sum(dim=1)
            chosen = choice.argmax(dim=1) + 1
        else:
            if self.routing == 'random':
                if not hasattr(self, '_eval_gen'):
                    self._eval_gen = torch.Generator().manual_seed(10_000 + self.seed)
                chosen = torch.randint(1, self.max_depth + 1, (x.shape[0],), generator=self._eval_gen)
            else:
                chosen = pi.argmax(dim=1) + 1
            if self.fast is not None:
                q = self._all_depths(x)[torch.arange(x.shape[0]), chosen - 1]
            else:
                q = torch.zeros(x.shape[0], self.n_qubits, dtype=x.dtype)
                for d in chosen.unique().tolist():
                    m = chosen == d
                    q[m] = self.circuit(x[m], self.q_weights, int(d))
        if self.fuse_dim:
            q = torch.cat([q, c], dim=1)
        expected_depth = (pi * self.depths).sum(dim=1)
        expected_cost = (pi * self.depth_cost).sum(dim=1)
        return self.readout(q), {'expected_depth': expected_depth, 'expected_cost': expected_cost,
                                 'chosen_depth': chosen}


class MatchedMLP(nn.Module):
    """Classical head n -> h -> n_classes with h chosen so the parameter count matches a target."""

    def __init__(self, n_in: int, target_params: int, n_classes: int = 6, fuse_dim: int = 0, seed: int = 0):
        super().__init__()
        torch.manual_seed(seed)
        # params = n_in*h + h + (h + fuse_dim)*n_classes + n_classes
        h = max(1, round((target_params - n_classes - fuse_dim * n_classes) / (n_in + 1 + n_classes)))
        self.hidden = h
        self.fuse_dim = fuse_dim
        self.body = nn.Sequential(nn.Linear(n_in, h), nn.Tanh())
        self.head = nn.Linear(h + fuse_dim, n_classes)

    def forward(self, x, c=None):
        z = self.body(x)
        if self.fuse_dim:
            z = torch.cat([z, c], dim=1)
        return self.head(z), {}


class LinearHead(nn.Module):
    """Logistic-regression-style linear head on [x, c] (the classical-only fusion control)."""

    def __init__(self, n_in: int, n_classes: int = 6, fuse_dim: int = 0, seed: int = 0):
        super().__init__()
        torch.manual_seed(seed)
        self.fuse_dim = fuse_dim
        self.head = nn.Linear(n_in + fuse_dim, n_classes)

    def forward(self, x, c=None):
        z = torch.cat([x, c], dim=1) if self.fuse_dim else x
        return self.head(z), {}
