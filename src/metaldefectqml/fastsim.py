"""Exact batched state-vector simulation of the ring ansatz in plain PyTorch.

Computes the same circuit as ``circuits.make_circuit(n, 'ring')`` (RY angle encoding; per layer
RY(theta), RZ(theta) on every qubit and a CNOT ring q -> q+1 mod n), but returns the Pauli-Z
expectations after *every* depth 1..D in a single pass. The adaptive-depth models need all depths
during training; with PennyLane that costs 1 + 2 + ... + D layer simulations per sample, here it
costs D. ``tests/test_fastsim.py`` checks agreement with PennyLane (values and gradients) to
numerical precision.

Noise-free only. Noisy simulation uses PennyLane's mixed-state simulator (``circuits.make_circuit``).
"""
from __future__ import annotations

import numpy as np
import torch


def _cnot_ring_permutation(n: int) -> torch.Tensor:
    """Basis-state permutation implementing CNOT(0,1), CNOT(1,2), ..., CNOT(n-1,0) in that order.

    Wire 0 is the most significant bit, as in PennyLane.
    """
    idx = np.arange(2 ** n)
    bits = ((idx[:, None] >> (n - 1 - np.arange(n))) & 1).copy()     # (2^n, n), column q = wire q
    if n > 1:
        for q in range(n):
            c, t = q, (q + 1) % n
            bits[:, t] ^= bits[:, c]
    out = (bits * (1 << (n - 1 - np.arange(n)))).sum(axis=1)          # image of each basis state
    perm = np.empty(2 ** n, dtype=np.int64)
    perm[out] = idx                                                     # new[out[i]] = old[i]
    return torch.as_tensor(perm)


def _z_signs(n: int, dtype) -> torch.Tensor:
    idx = np.arange(2 ** n)
    bits = (idx[:, None] >> (n - 1 - np.arange(n))) & 1
    return torch.as_tensor(1 - 2 * bits, dtype=dtype)                  # (2^n, n): +1 for |0>, -1 for |1>


class RingSimulator:
    """Callable: sim(x, weights) -> (batch, D, n) Pauli-Z expectations after depths 1..D."""

    def __init__(self, n_qubits: int, dtype=torch.float64):
        self.n = n_qubits
        self.rdtype = dtype
        self.cdtype = torch.complex128 if dtype == torch.float64 else torch.complex64
        self.perm = _cnot_ring_permutation(n_qubits)
        self.signs = _z_signs(n_qubits, dtype)

    def _apply_1q(self, psi, gate, q):
        """psi: (B, 2, ..., 2); gate: (2, 2) or (B, 2, 2), acting on wire q."""
        psi = torch.movedim(psi, 1 + q, -1)
        if gate.dim() == 2:
            psi = psi @ gate.transpose(0, 1)
        else:
            shape = psi.shape
            psi = torch.einsum('bkj,bij->bki', psi.reshape(shape[0], -1, 2), gate).reshape(shape)
        return torch.movedim(psi, -1, 1 + q)

    @staticmethod
    def _ry(theta):
        c, s = torch.cos(theta / 2), torch.sin(theta / 2)
        return torch.stack([torch.stack([c, -s], -1), torch.stack([s, c], -1)], -2)

    @staticmethod
    def _rz(phi):
        e = torch.exp(-0.5j * phi.to(torch.complex128 if phi.dtype == torch.float64 else torch.complex64))
        z = torch.zeros_like(e)
        return torch.stack([torch.stack([e, z], -1), torch.stack([z, e.conj()], -1)], -2)

    def __call__(self, x: torch.Tensor, weights: torch.Tensor, max_depth: int | None = None) -> torch.Tensor:
        n, B = self.n, x.shape[0]
        D = weights.shape[0] if max_depth is None else max_depth
        x = x.to(self.rdtype)
        w = weights.to(self.rdtype)
        psi = torch.zeros((B,) + (2,) * n, dtype=self.cdtype)
        psi.view(B, -1)[:, 0] = 1.0
        for q in range(n):
            psi = self._apply_1q(psi, self._ry(x[:, q]).to(self.cdtype), q)
        outs = []
        for layer in range(D):
            for q in range(n):
                psi = self._apply_1q(psi, self._ry(w[layer, q, 0]).to(self.cdtype), q)
                psi = self._apply_1q(psi, self._rz(w[layer, q, 1]), q)
            flat = psi.reshape(B, -1)[:, self.perm]
            psi = flat.reshape((B,) + (2,) * n)
            prob = flat.real ** 2 + flat.imag ** 2
            outs.append(prob @ self.signs)
        return torch.stack(outs, dim=1)
