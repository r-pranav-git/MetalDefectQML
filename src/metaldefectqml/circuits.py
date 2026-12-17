"""Variational quantum circuits (PennyLane, Torch interface).

Two ansätze:
- ``sel``:  AngleEmbedding(Y) + StronglyEntanglingLayers, as in the METALYX 2.0 pilot.
            Weights have shape (depth, n_qubits, 3).
- ``ring``: RY angle encoding, then per layer RY(theta) and RZ(theta) on every qubit and a CNOT
            ring, as described by Garg et al. (2026). Weights have shape (depth, n_qubits, 2).

``make_circuit`` returns a function f(x, weights, depth) -> (batch, n_qubits) tensor of Pauli-Z
expectations. ``depth`` must be <= weights.shape[0]; layers beyond ``depth`` are not executed, so
an adaptive model can share one weight tensor across depths.
"""
from __future__ import annotations

import pennylane as qml
import torch

WEIGHTS_PER_QUBIT = {'sel': 3, 'ring': 2}


def _ring_layer(w, n_qubits):
    for q in range(n_qubits):
        qml.RY(w[q, 0], wires=q)
        qml.RZ(w[q, 1], wires=q)
    if n_qubits > 1:
        for q in range(n_qubits):
            qml.CNOT(wires=[q, (q + 1) % n_qubits])


def make_circuit(n_qubits: int, ansatz: str = 'ring', noise: float = 0.0,
                 device: str | None = None, shots: int | None = None, diff_method: str = 'backprop'):
    """Build a circuit function. ``noise`` > 0 adds a depolarising channel on every wire after
    each layer and requires the mixed-state simulator."""
    if ansatz not in WEIGHTS_PER_QUBIT:
        raise ValueError(f'unknown ansatz {ansatz!r}')
    if device is None:
        device = 'default.mixed' if noise > 0 else 'default.qubit'
    kwargs = {'wires': n_qubits}
    if shots is not None:
        kwargs['shots'] = shots
    dev = qml.device(device, **kwargs)

    @qml.qnode(dev, interface='torch', diff_method=diff_method)
    def qnode(x, weights, depth):
        qml.AngleEmbedding(x, wires=range(n_qubits), rotation='Y')
        for layer in range(depth):
            if ansatz == 'sel':
                qml.StronglyEntanglingLayers(weights[layer:layer + 1], wires=range(n_qubits))
            else:
                _ring_layer(weights[layer], n_qubits)
            if noise > 0:
                for q in range(n_qubits):
                    qml.DepolarizingChannel(noise, wires=q)
        return [qml.expval(qml.PauliZ(q)) for q in range(n_qubits)]

    def circuit(x: torch.Tensor, weights: torch.Tensor, depth: int) -> torch.Tensor:
        if not 1 <= depth <= weights.shape[0]:
            raise ValueError(f'depth {depth} outside 1..{weights.shape[0]}')
        out = qnode(x, weights, depth)
        if isinstance(out, (list, tuple)):
            out = torch.stack(list(out), dim=-1)
        return out.reshape(x.shape[0], n_qubits).to(x.dtype)

    circuit.n_qubits = n_qubits
    circuit.ansatz = ansatz
    circuit.qnode = qnode
    return circuit


def gate_counts(n_qubits: int, depth: int, ansatz: str = 'ring') -> dict[str, int]:
    """Gates executed for one sample at a given depth (excluding the encoding layer)."""
    if ansatz == 'ring':
        single = 2 * n_qubits * depth
        cnot = (n_qubits if n_qubits > 1 else 0) * depth
    else:  # StronglyEntanglingLayers: one Rot (3 angles) per qubit + n CNOTs per layer
        single = n_qubits * depth
        cnot = (n_qubits if n_qubits > 1 else 0) * depth
    return {'single_qubit': single, 'cnot': cnot, 'encoding': n_qubits}
