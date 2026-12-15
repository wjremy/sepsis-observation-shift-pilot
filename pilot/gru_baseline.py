"""Missingness-aware GRU baseline."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


class GRUBaseline(nn.Module):
    """One-layer GRU on LOCF values, masks, deltas, time, and static features.

    With ``no_testing=True`` the mask and delta inputs are replaced by zeros, so
    the model sees only values, time and static features (the no-testing-inputs
    comparison). The input width and parameters are the same in both variants.
    """

    def __init__(
        self,
        n_variables: int = 34,
        n_static: int = 6,
        hidden_dim: int = 128,
        max_hours: int = 72,
        no_testing: bool = False,
    ):
        super().__init__()
        self.n_variables = int(n_variables)
        self.n_static = int(n_static)
        self.max_hours = int(max_hours)
        self.no_testing = bool(no_testing)
        input_dim = 3 * n_variables + 1 + n_static
        self.gru = nn.GRU(input_dim, hidden_dim, num_layers=1, batch_first=True)
        self.output = nn.Linear(hidden_dim, 1)

    def forward(
        self,
        x: torch.Tensor,
        m: torch.Tensor,
        static: torch.Tensor,
        lengths: torch.Tensor,
    ) -> torch.Tensor:
        if x.ndim != 3 or tuple(m.shape) != tuple(x.shape):
            raise ValueError("x and m must have matching shape [n, T, D]")
        n, n_steps, n_variables = x.shape
        if n_variables != self.n_variables:
            raise ValueError("input variable dimension does not match model")
        if static.shape != (n, self.n_static) or lengths.shape != (n,):
            raise ValueError("static or lengths has an inconsistent shape")
        lengths = lengths.to(device=x.device, dtype=torch.long)
        if torch.any(lengths < 1) or torch.any(lengths > n_steps):
            raise ValueError("each length must be between 1 and T")

        mask = m.to(dtype=x.dtype)
        observed_values = torch.where(m.to(dtype=torch.bool), x, torch.zeros_like(x))
        locf = torch.zeros((n, n_variables), dtype=x.dtype, device=x.device)
        last_time = torch.full((n, n_variables), -1, dtype=torch.long, device=x.device)
        values: list[torch.Tensor] = []
        deltas: list[torch.Tensor] = []
        time_features: list[torch.Tensor] = []
        for t in range(n_steps):
            observed = m[:, t, :].to(dtype=torch.bool)
            locf = torch.where(observed, observed_values[:, t, :], locf)
            last_time = torch.where(observed, torch.full_like(last_time, t), last_time)
            # Before a variable's first measurement, delta is the elapsed
            # number of hours from the start of the sequence (t + 1).
            elapsed = torch.where(
                last_time >= 0,
                torch.full_like(last_time, t) - last_time,
                torch.full_like(last_time, t + 1),
            )
            values.append(locf)
            deltas.append(elapsed.to(dtype=x.dtype) / float(self.max_hours))
            time_features.append(torch.full(
                (n, 1), float(t) / float(self.max_hours), dtype=x.dtype, device=x.device
            ))

        locf_sequence = torch.stack(values, dim=1)
        delta_sequence = torch.stack(deltas, dim=1)
        time_sequence = torch.stack(time_features, dim=1)
        static_sequence = static.unsqueeze(1).expand(-1, n_steps, -1)
        if self.no_testing:
            mask = torch.zeros_like(mask)
            delta_sequence = torch.zeros_like(delta_sequence)
        features = torch.cat(
            (locf_sequence, mask, delta_sequence, time_sequence, static_sequence), dim=2
        )

        packed = pack_padded_sequence(
            features, lengths.detach().cpu(), batch_first=True, enforce_sorted=False
        )
        packed_output, _ = self.gru(packed)
        output, _ = pad_packed_sequence(packed_output, batch_first=True, total_length=n_steps)
        logits = self.output(output).squeeze(2)
        valid = torch.arange(n_steps, device=x.device).unsqueeze(0) < lengths.unsqueeze(1)
        return torch.where(valid, logits, torch.zeros_like(logits))


__all__ = ["GRUBaseline"]
