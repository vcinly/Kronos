"""From-scratch discrete K-line tokenizer and coarse-to-fine predictor."""

from __future__ import annotations

import math
import torch
from torch import nn
from torch.nn import functional as F


def _causal_mask(length: int, device: torch.device) -> torch.Tensor:
    return torch.triu(torch.ones(length, length, dtype=torch.bool, device=device), diagonal=1)


def _bits_to_ids(bits: torch.Tensor) -> torch.Tensor:
    powers = 2 ** torch.arange(bits.shape[-1], device=bits.device, dtype=torch.long)
    return ((bits > 0).to(torch.long) * powers).sum(dim=-1)


def _ids_to_bits(ids: torch.Tensor, bits: int, dtype: torch.dtype) -> torch.Tensor:
    shifts = torch.arange(bits, device=ids.device, dtype=torch.long)
    values = ((ids.unsqueeze(-1) >> shifts) & 1).to(dtype)
    return values.mul(2).sub(1)


class BinarySphericalQuantizer(nn.Module):
    """Straight-through binary quantizer with learned decode projections."""

    def __init__(self, width: int, bits: int) -> None:
        super().__init__()
        if bits < 1:
            raise ValueError("bits must be positive")
        self.bits = bits
        self.to_bits = nn.Linear(width, bits, bias=False)
        self.from_bits = nn.Linear(bits, width, bias=False)
        nn.init.normal_(self.to_bits.weight, std=width**-0.5)
        nn.init.normal_(self.from_bits.weight, std=bits**-0.5)

    def forward(self, hidden: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        projected = self.to_bits(hidden)
        soft = torch.tanh(projected)
        hard = torch.where(projected >= 0, 1.0, -1.0)
        straight_through = soft + (hard - soft).detach()
        embedding = self.from_bits(straight_through / math.sqrt(self.bits))
        commitment = F.mse_loss(projected, hard.detach())
        reduce_dims = tuple(range(soft.ndim - 1))
        bit_balance = soft.mean(dim=reduce_dims).square().mean()
        ids = _bits_to_ids(hard)
        return ids, embedding, commitment, bit_balance

    def decode_ids(self, ids: torch.Tensor) -> torch.Tensor:
        bits = _ids_to_bits(ids, self.bits, self.from_bits.weight.dtype)
        return self.from_bits(bits / math.sqrt(self.bits))


class _CausalStack(nn.Module):
    def __init__(
        self,
        *,
        width: int,
        heads: int,
        layers: int,
        dropout: float,
    ) -> None:
        super().__init__()
        layer = nn.TransformerEncoderLayer(
            d_model=width,
            nhead=heads,
            dim_feedforward=width * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.stack = nn.TransformerEncoder(layer, num_layers=layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(width)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return self.norm(self.stack(value, mask=_causal_mask(value.shape[1], value.device)))


class BSQKlineTokenizer(nn.Module):
    """Causal Transformer tokenizer that assigns coarse and fine codes per bar."""

    def __init__(
        self,
        *,
        feature_count: int = 6,
        max_context: int = 512,
        width: int = 256,
        heads: int = 4,
        layers: int = 4,
        coarse_bits: int = 10,
        fine_bits: int = 10,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if width % heads:
            raise ValueError("width must be divisible by heads")
        self.feature_count = feature_count
        self.max_context = max_context
        self.width = width
        self.coarse_bits = coarse_bits
        self.fine_bits = fine_bits
        self.input_projection = nn.Linear(feature_count, width)
        self.encoder_position = nn.Parameter(torch.empty(1, max_context, width))
        self.encoder = _CausalStack(width=width, heads=heads, layers=layers, dropout=dropout)
        self.coarse_quantizer = BinarySphericalQuantizer(width, coarse_bits)
        self.fine_quantizer = BinarySphericalQuantizer(width, fine_bits)
        self.decoder_position = nn.Parameter(torch.empty(1, max_context, width))
        self.decoder = _CausalStack(width=width, heads=heads, layers=layers, dropout=dropout)
        self.output_projection = nn.Linear(width, feature_count)
        nn.init.trunc_normal_(self.encoder_position, std=0.02)
        nn.init.trunc_normal_(self.decoder_position, std=0.02)

    def _encode_hidden(self, bars: torch.Tensor) -> torch.Tensor:
        if bars.ndim != 3 or bars.shape[-1] != self.feature_count:
            raise ValueError("bars must have shape [batch, time, feature_count]")
        if bars.shape[1] > self.max_context:
            raise ValueError(f"sequence length exceeds max_context={self.max_context}")
        value = self.input_projection(bars)
        value = value + self.encoder_position[:, : bars.shape[1]]
        return self.encoder(value)

    def encode(self, bars: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return deterministic integer coarse/fine codes for a causal bar sequence."""
        hidden = self._encode_hidden(bars)
        coarse_ids, coarse_embedding, _, _ = self.coarse_quantizer(hidden)
        residual = hidden - coarse_embedding
        fine_ids, _, _, _ = self.fine_quantizer(residual)
        return coarse_ids, fine_ids

    def decode_codes(self, coarse_ids: torch.Tensor, fine_ids: torch.Tensor) -> torch.Tensor:
        if coarse_ids.shape != fine_ids.shape or coarse_ids.ndim != 2:
            raise ValueError("coarse_ids and fine_ids must have matching [batch, time] shapes")
        if coarse_ids.shape[1] > self.max_context:
            raise ValueError(f"sequence length exceeds max_context={self.max_context}")
        hidden = self.coarse_quantizer.decode_ids(coarse_ids)
        hidden = hidden + self.fine_quantizer.decode_ids(fine_ids)
        hidden = hidden + self.decoder_position[:, : coarse_ids.shape[1]]
        return self.output_projection(self.decoder(hidden))

    def forward(self, bars: torch.Tensor) -> dict[str, torch.Tensor]:
        hidden = self._encode_hidden(bars)
        coarse_ids, coarse_embedding, coarse_commit, coarse_balance = self.coarse_quantizer(hidden)
        residual = hidden - coarse_embedding
        fine_ids, fine_embedding, fine_commit, fine_balance = self.fine_quantizer(residual)
        position = self.decoder_position[:, : bars.shape[1]]
        coarse_hidden = self.decoder(coarse_embedding + position)
        full_hidden = self.decoder(coarse_embedding + fine_embedding + position)
        return {
            "coarse_ids": coarse_ids,
            "fine_ids": fine_ids,
            "coarse_reconstruction": self.output_projection(coarse_hidden),
            "reconstruction": self.output_projection(full_hidden),
            "commitment_loss": coarse_commit + fine_commit,
            "bit_balance_loss": coarse_balance + fine_balance,
        }


class CoarseFinePredictor(nn.Module):
    """Causal discrete predictor; fine codes are conditioned on sampled coarse codes."""

    def __init__(
        self,
        *,
        coarse_bits: int = 10,
        fine_bits: int = 10,
        max_context: int = 2048,
        width: int = 256,
        heads: int = 4,
        layers: int = 4,
        dropout: float = 0.1,
        num_markets: int = 2,
        num_timeframes: int = 8,
    ) -> None:
        super().__init__()
        if width % heads:
            raise ValueError("width must be divisible by heads")
        self.coarse_bits = coarse_bits
        self.fine_bits = fine_bits
        self.coarse_vocab = 2**coarse_bits
        self.fine_vocab = 2**fine_bits
        self.max_context = max_context
        self.width = width
        self.num_markets = num_markets
        self.num_timeframes = num_timeframes
        self.coarse_embedding = nn.Embedding(self.coarse_vocab, width)
        self.fine_embedding = nn.Embedding(self.fine_vocab, width)
        self.market_embedding = nn.Embedding(num_markets, width)
        self.timeframe_embedding = nn.Embedding(num_timeframes, width)
        self.bos = nn.Parameter(torch.empty(1, 1, width))
        # BOS + two tokens per history bar + the next coarse token.
        self.position = nn.Parameter(torch.empty(1, 2 * max_context + 2, width))
        self.decoder = _CausalStack(width=width, heads=heads, layers=layers, dropout=dropout)
        self.coarse_head = nn.Linear(width, self.coarse_vocab)
        self.fine_head = nn.Linear(width, self.fine_vocab)
        self.direction_head = nn.Linear(width, 1)
        nn.init.normal_(self.market_embedding.weight, std=width**-0.5)
        nn.init.normal_(self.timeframe_embedding.weight, std=width**-0.5)
        nn.init.normal_(self.direction_head.weight, std=width**-0.5)
        nn.init.zeros_(self.direction_head.bias)
        nn.init.trunc_normal_(self.bos, std=0.02)
        nn.init.trunc_normal_(self.position, std=0.02)

    def _condition(
        self,
        batch: int,
        device: torch.device,
        market_ids: torch.Tensor | None,
        timeframe_ids: torch.Tensor | None,
    ) -> torch.Tensor:
        if market_ids is None:
            market_ids = torch.zeros(batch, dtype=torch.long, device=device)
        else:
            market_ids = market_ids.to(device=device, dtype=torch.long).reshape(-1)
        if timeframe_ids is None:
            timeframe_ids = torch.zeros(batch, dtype=torch.long, device=device)
        else:
            timeframe_ids = timeframe_ids.to(device=device, dtype=torch.long).reshape(-1)
        if market_ids.numel() != batch or timeframe_ids.numel() != batch:
            raise ValueError("market_ids and timeframe_ids must contain one id per sample")
        return self.market_embedding(market_ids) + self.timeframe_embedding(timeframe_ids)

    def _shifted_input(
        self,
        coarse: torch.Tensor,
        fine: torch.Tensor,
        coarse_context: torch.Tensor,
        condition: torch.Tensor,
    ) -> torch.Tensor:
        batch, time = coarse.shape
        if time > self.max_context:
            raise ValueError(f"sequence length exceeds max_context={self.max_context}")
        value = self.bos.expand(batch, 1, -1).new_empty(batch, 2 * time, self.width)
        value[:, 0] = self.bos[:, 0]
        value[:, 1::2] = self.coarse_embedding(coarse_context)
        if time > 1:
            value[:, 2::2] = self.fine_embedding(fine[:, :-1])
        return value + self.position[:, : 2 * time] + condition[:, None, :]

    def forward(
        self,
        coarse: torch.Tensor,
        fine: torch.Tensor,
        *,
        sample_coarse: bool | None = None,
        market_ids: torch.Tensor | None = None,
        timeframe_ids: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        if coarse.ndim != 2 or coarse.shape != fine.shape:
            raise ValueError("coarse and fine codes must have matching [batch, time] shapes")
        if sample_coarse is None:
            sample_coarse = self.training
        condition = self._condition(coarse.shape[0], coarse.device, market_ids, timeframe_ids)
        coarse_hidden = self.decoder(self._shifted_input(coarse, fine, coarse, condition))
        coarse_logits = self.coarse_head(coarse_hidden[:, ::2])
        direction_logits = self.direction_head(coarse_hidden[:, ::2]).squeeze(-1)
        if sample_coarse:
            probs = torch.softmax(coarse_logits.detach().float(), dim=-1)
            sampled = torch.multinomial(probs.reshape(-1, self.coarse_vocab), 1).reshape_as(coarse)
        else:
            sampled = coarse_logits.detach().argmax(dim=-1)
        fine_hidden = self.decoder(self._shifted_input(coarse, fine, sampled, condition))
        fine_logits = self.fine_head(fine_hidden[:, 1::2])
        return {
            "coarse_logits": coarse_logits,
            "fine_logits": fine_logits,
            "direction_logits": direction_logits,
            "sampled_coarse": sampled,
        }

    def _prefix(
        self,
        coarse: torch.Tensor,
        fine: torch.Tensor,
        condition: torch.Tensor,
    ) -> torch.Tensor:
        batch, time = coarse.shape
        if time > self.max_context:
            coarse = coarse[:, -self.max_context :]
            fine = fine[:, -self.max_context :]
            time = self.max_context
        parts = [self.bos.expand(batch, 1, -1)]
        for index in range(time):
            parts.append(self.coarse_embedding(coarse[:, index : index + 1]))
            parts.append(self.fine_embedding(fine[:, index : index + 1]))
        value = torch.cat(parts, dim=1)
        return value + self.position[:, : value.shape[1]] + condition[:, None, :]

    @torch.no_grad()
    def generate(
        self,
        coarse_history: torch.Tensor,
        fine_history: torch.Tensor,
        steps: int,
        *,
        temperature: float = 1.0,
        greedy: bool = False,
        market_ids: torch.Tensor | None = None,
        timeframe_ids: torch.Tensor | None = None,
        return_direction_logits: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if coarse_history.ndim != 2 or coarse_history.shape != fine_history.shape:
            raise ValueError("history codes must have matching [batch, time] shapes")
        if temperature <= 0:
            raise ValueError("temperature must be positive")
        if steps < 0:
            raise ValueError("steps must be non-negative")
        self.eval()
        coarse_out: list[torch.Tensor] = []
        fine_out: list[torch.Tensor] = []
        direction_out: list[torch.Tensor] = []
        coarse = coarse_history
        fine = fine_history
        condition = self._condition(coarse.shape[0], coarse.device, market_ids, timeframe_ids)
        for _ in range(steps):
            prefix = self._prefix(coarse, fine, condition)
            hidden = self.decoder(prefix)
            direction_out.append(self.direction_head(hidden[:, -1]).squeeze(-1))
            coarse_logits = self.coarse_head(hidden[:, -1]) / temperature
            next_coarse = (
                coarse_logits.argmax(dim=-1)
                if greedy
                else torch.multinomial(torch.softmax(coarse_logits, dim=-1), 1).squeeze(-1)
            )
            prefix = torch.cat(
                [prefix, self.coarse_embedding(next_coarse[:, None]) + self.position[:, prefix.shape[1] : prefix.shape[1] + 1]],
                dim=1,
            )
            hidden = self.decoder(prefix)
            fine_logits = self.fine_head(hidden[:, -1]) / temperature
            next_fine = (
                fine_logits.argmax(dim=-1)
                if greedy
                else torch.multinomial(torch.softmax(fine_logits, dim=-1), 1).squeeze(-1)
            )
            coarse_out.append(next_coarse)
            fine_out.append(next_fine)
            coarse = torch.cat([coarse, next_coarse[:, None]], dim=1)
            fine = torch.cat([fine, next_fine[:, None]], dim=1)
        if not coarse_out:
            empty = coarse_history.new_empty(coarse_history.shape[0], 0)
            if return_direction_logits:
                return empty, empty, empty.to(dtype=self.direction_head.weight.dtype)
            return empty, empty
        coarse_result = torch.stack(coarse_out, dim=1)
        fine_result = torch.stack(fine_out, dim=1)
        if return_direction_logits:
            return coarse_result, fine_result, torch.stack(direction_out, dim=1)
        return coarse_result, fine_result


def parameter_count(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters())


def tokenizer_loss(
    output: dict[str, torch.Tensor],
    target: torch.Tensor,
    *,
    commitment_weight: float = 0.25,
    bit_balance_weight: float = 0.01,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    coarse = F.smooth_l1_loss(output["coarse_reconstruction"], target)
    full = F.smooth_l1_loss(output["reconstruction"], target)
    commitment = output["commitment_loss"]
    balance = output["bit_balance_loss"]
    total = coarse + full + commitment_weight * commitment + bit_balance_weight * balance
    return total, {
        "coarse_reconstruction": coarse.detach(),
        "full_reconstruction": full.detach(),
        "commitment": commitment.detach(),
        "bit_balance": balance.detach(),
        "total": total.detach(),
    }


def predictor_loss(
    output: dict[str, torch.Tensor],
    coarse_target: torch.Tensor,
    fine_target: torch.Tensor,
    direction_target: torch.Tensor | None = None,
    *,
    direction_weight: float = 1.0,
    direction_pos_weight: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    coarse_loss = F.cross_entropy(
        output["coarse_logits"].reshape(-1, output["coarse_logits"].shape[-1]),
        coarse_target.reshape(-1),
    )
    fine_loss = F.cross_entropy(
        output["fine_logits"].reshape(-1, output["fine_logits"].shape[-1]),
        fine_target.reshape(-1),
    )
    token_loss = coarse_loss + fine_loss
    direction_loss = token_loss.new_zeros(())
    direction_accuracy = token_loss.new_tensor(float("nan"))
    direction_balanced_accuracy = token_loss.new_tensor(float("nan"))
    if direction_target is not None:
        valid = direction_target != 0
        if valid.ndim == 2 and valid.shape[1] > 0:
            # Position zero has no observed K-line token in its causal prefix.
            valid = valid.clone()
            valid[:, 0] = False
        if valid.any():
            logits = output["direction_logits"][valid]
            targets = (direction_target[valid] > 0).to(dtype=logits.dtype)
            if direction_pos_weight is not None:
                direction_pos_weight = direction_pos_weight.to(device=logits.device, dtype=logits.dtype)
            direction_loss = F.binary_cross_entropy_with_logits(
                logits, targets, pos_weight=direction_pos_weight
            )
            predicted = logits >= 0
            positive = targets == 1
            negative = ~positive
            direction_accuracy = (predicted == positive).to(logits.dtype).mean()
            positive_recall = (predicted[positive].to(logits.dtype).mean() if positive.any() else logits.new_tensor(float("nan")))
            negative_recall = ((~predicted[negative]).to(logits.dtype).mean() if negative.any() else logits.new_tensor(float("nan")))
            direction_balanced_accuracy = (positive_recall + negative_recall) / 2
    total = token_loss + float(direction_weight) * direction_loss
    return total, {
        "coarse_ce": coarse_loss.detach(),
        "fine_ce": fine_loss.detach(),
        "token_loss": token_loss.detach(),
        "direction_bce": direction_loss.detach(),
        "direction_weighted": (float(direction_weight) * direction_loss).detach(),
        "direction_accuracy": direction_accuracy.detach(),
        "direction_balanced_accuracy": direction_balanced_accuracy.detach(),
        "total": total.detach(),
    }
