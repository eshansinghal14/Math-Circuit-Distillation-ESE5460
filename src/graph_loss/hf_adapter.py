"""Adapter that exposes the MLP neurons of a Hugging Face decoder (Llama, Qwen, Gemma, Mistral) to the graph code."""

from __future__ import annotations

import contextlib
import math

import torch
import torch.nn.functional as F

from utils import bos_in_eval


def _silu_d(x: torch.Tensor) -> torch.Tensor:
    sigma = torch.sigmoid(x)
    return sigma + x * sigma * (1 - sigma)


_K = math.sqrt(2.0 / math.pi)


def _gelu_tanh(x: torch.Tensor) -> torch.Tensor:
    return F.gelu(x, approximate="tanh")


def _gelu_tanh_d(x: torch.Tensor) -> torch.Tensor:
    u = _K * (x + 0.044715 * x ** 3)
    t = torch.tanh(u)
    return 0.5 * (1 + t) + 0.5 * x * (1 - t * t) * _K * (1 + 3 * 0.044715 * x * x)


def _gelu_d(x: torch.Tensor) -> torch.Tensor:
    return 0.5 * (1 + torch.erf(x / math.sqrt(2.0))) + x * torch.exp(-0.5 * x * x) / math.sqrt(2 * math.pi)


# name in the HF config -> (activation, its derivative); the gated MLP is act(gate) * up in every family here
ACTIVATIONS = {
    "silu": (F.silu, _silu_d),
    "swish": (F.silu, _silu_d),
    "gelu_pytorch_tanh": (_gelu_tanh, _gelu_tanh_d),
    "gelu_new": (_gelu_tanh, _gelu_tanh_d),
    "gelu": (F.gelu, _gelu_d),
}


class HFLlamaGraphAdapter:
    """A model, its tokenizer and device, plus the per-neuron quantities the graph needs.

    A neuron is one unit of a gated MLP at one token position: its activation is
    ``act(gate_proj(x)) * up_proj(x)`` and it writes ``activation * down_proj[:, j]``
    to the residual stream. The graph runs on the training model itself, so the
    student's graph loss backpropagates into the weights being trained.
    """

    def __init__(self, model, tokenizer, device: torch.device):
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        self.layers = model.model.layers
        self.embed_tokens = model.model.embed_tokens
        self.lm_head = model.lm_head
        self.config = model.config

    @property
    def n_layers(self) -> int:
        return int(self.config.num_hidden_layers)

    @property
    def d_model(self) -> int:
        return int(self.config.hidden_size)

    @property
    def d_mlp(self) -> int:
        return int(self.config.intermediate_size)

    @property
    def W_U(self) -> torch.Tensor:
        """Unembedding, ``[d_model, d_vocab]``."""
        return self.lm_head.weight.T

    def autocast_context(self, dtype: torch.dtype | None):
        if dtype is None or self.device.type != "cuda":
            return contextlib.nullcontext()
        if dtype not in (torch.float16, torch.bfloat16):
            return contextlib.nullcontext()
        return torch.autocast(device_type=self.device.type, dtype=dtype)

    def ensure_tokenized(self, prompt: str | torch.Tensor | list[int]) -> torch.Tensor:
        """1-D token ids on the device, with BOS prepended when the BOS mode asks for one and it is missing."""
        if isinstance(prompt, str):
            if not prompt:
                raise ValueError("Prompt is an empty string.")
            tokens = self.tokenizer(prompt, return_tensors="pt", add_special_tokens=False)["input_ids"].squeeze(0)
        elif isinstance(prompt, torch.Tensor):
            tokens = prompt.squeeze()
        elif isinstance(prompt, list):
            tokens = torch.tensor(prompt, dtype=torch.long).squeeze()
        else:
            raise TypeError(f"Unsupported prompt type: {type(prompt)}")
        if tokens.ndim != 1:
            raise ValueError(f"Prompt tokens must be 1-D, got {tuple(tokens.shape)}")
        if tokens.numel() == 0:
            raise ValueError(f"Tokenizer produced 0 tokens from prompt {prompt!r:.100}.")
        tokens = tokens.to(self.device)
        bos_token_id = self.tokenizer.bos_token_id
        if bos_in_eval() and bos_token_id is not None and int(tokens[0].item()) != int(bos_token_id):
            tokens = torch.cat([torch.tensor([bos_token_id], device=self.device, dtype=tokens.dtype), tokens])
        return tokens

    @property
    def act_name(self) -> str:
        """The gated MLP's activation, from the config (Llama / Qwen / Mistral: silu; Gemma: gelu_pytorch_tanh)."""
        name = getattr(self.config, "hidden_activation", None) or getattr(self.config, "hidden_act", None) or "silu"
        if name not in ACTIVATIONS:
            raise NotImplementedError(
                f"MLP activation {name!r} is not supported by the graph adapter ({sorted(ACTIVATIONS)})")
        return name

    def _act(self, x: torch.Tensor) -> torch.Tensor:
        return ACTIVATIONS[self.act_name][0](x)

    def _act_derivative(self, x: torch.Tensor) -> torch.Tensor:
        return ACTIVATIONS[self.act_name][1](x)

    @property
    def mask_first_position(self) -> bool:
        """Position 0 is excluded from the graph only when it is a BOS token.

        Llama prepends one (an attention sink whose neurons are huge and
        prompt-independent); Qwen has no BOS token, and there position 0 is the
        first real token of the prompt.
        """
        return self.tokenizer.bos_token_id is not None and bos_in_eval()

    def _layer_weights(self, layer_idx: int, *, device, dtype):
        """``(gate_rows, up_rows, out_rows, gate_bias, up_bias)``, each weight ``[d_mlp, d_model]``."""
        mlp = self.layers[layer_idx].mlp
        gate_rows = mlp.gate_proj.weight.to(device=device, dtype=dtype)
        up_rows = mlp.up_proj.weight.to(device=device, dtype=dtype)
        out_rows = mlp.down_proj.weight.to(device=device, dtype=dtype).T
        gate_bias = getattr(mlp.gate_proj, "bias", None)
        up_bias = getattr(mlp.up_proj, "bias", None)
        gate_bias = (torch.zeros(self.d_mlp, device=device, dtype=dtype) if gate_bias is None
                     else gate_bias.to(device=device, dtype=dtype))
        up_bias = (torch.zeros(self.d_mlp, device=device, dtype=dtype) if up_bias is None
                   else up_bias.to(device=device, dtype=dtype))
        return gate_rows, up_rows, out_rows, gate_bias, up_bias

    def _layer_neurons(self, layer_idx: int, mlp_input: torch.Tensor):
        """Per-neuron quantities of one layer, each ``[n_pos, d_mlp]``, in the ambient grad mode.

        Returns ``(acts, gate_act, up_pre, gate_grad, weights)``. With a BOS at
        position 0 its row is zeroed out of place (in place would corrupt the views
        autograd keeps), so BOS neurons have no activation, encoder or write.
        """
        weights = self._layer_weights(layer_idx, device=mlp_input.device, dtype=mlp_input.dtype)
        gate_rows, up_rows, _, gate_bias, up_bias = weights
        gate_pre = mlp_input @ gate_rows.T + gate_bias
        up_pre = mlp_input @ up_rows.T + up_bias
        gate_act = self._act(gate_pre)
        acts = gate_act * up_pre
        gate_grad = self._act_derivative(gate_pre)
        n_pos = acts.shape[0]
        if n_pos > 0 and self.mask_first_position:
            keep = torch.ones(n_pos, 1, dtype=acts.dtype, device=acts.device)
            keep[0] = 0.0
            acts, gate_act, up_pre, gate_grad = acts * keep, gate_act * keep, up_pre * keep, gate_grad * keep
        return acts, gate_act, up_pre, gate_grad, weights

    def layer_activations(self, layer_idx: int, mlp_input: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """``(acts [n_pos, d_mlp], out_rows [d_mlp, d_model])`` of one layer, detached, for scoring neurons."""
        with torch.no_grad():
            acts, _, _, _, weights = self._layer_neurons(layer_idx, mlp_input)
        return acts, weights[2]

    def layer_member_vectors(
        self, layer_idx: int, mlp_input: torch.Tensor, cells: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Activation, target encoder and source vector of the listed neurons of one layer.

        ``cells`` holds flat ``position * d_mlp + neuron`` indices. Returns
        ``(acts [k], target_encoders [k, d_model], source_vectors [k, d_model])``:
        the target encoder is the gradient of the activation with respect to the MLP
        input, the source vector is what the neuron writes. The ``[n_pos, d_mlp,
        d_model]`` products are never formed; only the ``k`` listed rows are.

        Everything stays in the ambient grad mode, so on the student the vectors
        are differentiable functions of the MLP weights and of ``mlp_input``.
        """
        acts, gate_act, up_pre, gate_grad, (gate_rows, up_rows, out_rows, _, _) = self._layer_neurons(
            layer_idx, mlp_input)
        cells = cells.to(device=acts.device, dtype=torch.long)
        neuron = cells % self.d_mlp
        kept_acts = acts.reshape(-1)[cells]
        target_encoders = (
            gate_act.reshape(-1)[cells].unsqueeze(-1) * up_rows[neuron]
            + (up_pre * gate_grad).reshape(-1)[cells].unsqueeze(-1) * gate_rows[neuron]
        )
        source_vectors = kept_acts.unsqueeze(-1) * out_rows[neuron]
        return kept_acts, target_encoders, source_vectors
