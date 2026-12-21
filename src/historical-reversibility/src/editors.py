"""Rank-one Wake and rank-eight Sleep adapted from the Doctor Sleep editor."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from .covariance import clear_device_cache
from .data import find_last_subject_token_idx, first_target_token_id


@dataclass
class Update:
    left: torch.Tensor
    right: torch.Tensor
    scale: float = 1.0

    def dense(self):
        return (self.left.float() @ self.right.float()) * self.scale

    def compressed(self):
        return Update((self.left * self.scale).half(), self.right.half())


class Editor:
    def __init__(self, model, layers, device, backbone_dtype, precision, covariances, wake_cap=0.03):
        self.model = model
        self.layers = layers
        self.device = device
        self.backbone_dtype = backbone_dtype
        self.modules = {layer: model.model.layers[layer].mlp.down_proj for layer in layers}
        self.precision = precision
        self.covariances = covariances
        self.states = {}
        self.caps = {}
        self.high_precision_hooks = []
        for layer, module in self.modules.items():
            self.caps[layer] = wake_cap * float(module.weight.detach().float().norm())
            module.to(dtype=torch.float32 if precision == "fp32" else torch.bfloat16)
            handle = module.register_forward_pre_hook(
                lambda projection, args: (args[0].to(projection.weight.dtype), *args[1:]))
            self.high_precision_hooks.append(handle)
        self.model.requires_grad_(False)
        self.model.eval()

    def close(self):
        for hook in self.high_precision_hooks:
            hook.remove()
        self.high_precision_hooks.clear()
        for state in self.states.values():
            state.release()
        self.states.clear()
        for module in self.modules.values():
            module.to(dtype=self.backbone_dtype)
        clear_device_cache(self.device)

    def _output_hook(self, output_layers=()):
        skip = set(output_layers)
        return [module.register_forward_hook(
            lambda _module, _args, out: out.to(self.backbone_dtype))
            for layer, module in self.modules.items() if layer not in skip]

    @torch.no_grad()
    def logits(self, ids):
        handles = self._output_hook()
        try:
            return self.model(input_ids=ids.to(self.device), use_cache=False).logits.float()
        finally:
            for handle in handles:
                handle.remove()

    @torch.no_grad()
    def greedy_generate(self, ids, max_new_tokens, eos_token_id=None, *, stop=None):
        handles = self._output_hook()
        generated = []
        current = ids.to(self.device)
        try:
            for _ in range(max_new_tokens):
                next_token = self.model(input_ids=current, use_cache=False).logits[:, -1].argmax(dim=-1, keepdim=True)
                token_id = int(next_token.item())
                if eos_token_id is not None and token_id == eos_token_id:
                    break
                generated.append(token_id)
                if stop is not None and stop(token_id):
                    break
                current = torch.cat((current, next_token), dim=1)
        finally:
            for handle in handles:
                handle.remove()
        return generated

    @torch.no_grad()
    def inputs(self, ids):
        features = {}
        handles = [m.register_forward_hook(
            lambda _m, args, _out, layer=layer: features.update(
                {layer: args[0].detach().cpu().to(self.backbone_dtype)}))
            for layer, m in self.modules.items()]
        try:
            self.logits(ids)
        finally:
            for handle in handles:
                handle.remove()
        return features

    @torch.no_grad()
    def merge(self, updates, sign=1):
        for layer, update in updates.items():
            weight = self.modules[layer].weight
            delta = update.dense().to(device=weight.device, dtype=weight.dtype)
            weight.add_(delta, alpha=sign)

    @torch.no_grad()
    def subtract_trace(self, traces, block_size=128):
        # Doctor Sleep sums the reconstructed factors in FP32 before casting once.
        for layer, module in self.modules.items():
            left = torch.cat([entry[layer].left.float() for entry in traces], dim=1)
            right = torch.cat([entry[layer].right.float() for entry in traces], dim=0)
            for start in range(0, left.shape[0], block_size):
                chunk = module.weight[start:start + block_size]
                delta = left[start:start + block_size] @ right
                chunk.sub_(delta.to(device=chunk.device, dtype=chunk.dtype))

    def wake(self, tokenizer, fact, steps, seed, key_id, online, frozen=None, *, perturbation=0.0):
        ids = tokenizer(fact.prompt, return_tensors="pt")["input_ids"].to(self.device)
        target = first_target_token_id(tokenizer, fact.target_true)
        position = find_last_subject_token_idx(tokenizer, fact.prompt, fact.subject)
        keys = {}
        operators = {layer: self.states[layer].device_op(self.device) for layer in self.layers}
        updates = self._fit([ids], steps, 1, 5e-3, seed, operators, target, position, keys, frozen,
                            perturbation=perturbation)
        self.merge(updates)
        if online:
            for layer, key in keys.items():
                self.states[layer].update(key, key_id=key_id)
        return updates

    def sleep(self, chunks, steps, seed):
        for state in self.states.values():
            state.drop_device_cache()
        clear_device_cache(self.device)
        updates = self._fit(chunks, steps, 8, 2e-4, seed, {})
        self.merge(updates)
        clear_device_cache(self.device)
        return updates

    def _fit(self, chunks, steps, rank, lr, seed, operators, target=None, position=None,
             keys=None, frozen=None, *, perturbation=0.0):
        rng = torch.Generator(device="cpu").manual_seed(seed)
        factors = {}
        handles = []
        fixed_inputs = {k: value.to(self.device).float() for k, value in (frozen or {}).items()}
        for layer, module in self.modules.items():
            initial = torch.randn(rank, module.in_features, generator=rng).to(self.device) * 0.01
            if perturbation and layer == self.layers[0]:
                noise_rng = torch.Generator(device="cpu").manual_seed(seed ^ 0x9E3779B9)
                noise = torch.randn(initial.shape, generator=noise_rng).to(self.device)
                initial.add_(noise, alpha=perturbation * float(initial.norm() / noise.norm()))
            right = torch.nn.Parameter(initial)
            left = torch.nn.Parameter(torch.zeros(module.out_features, rank, device=self.device))
            factors[layer] = (left, right)
            operator = operators.get(layer)

            def hook(_module, args, output, layer=layer, left=left, right=right, operator=operator):
                features = fixed_inputs.get(layer, args[0]).float()
                if keys is not None and layer not in keys:
                    keys[layer] = features[0, position].detach().cpu()
                projected = right if operator is None else right @ operator
                delta = (features @ projected.T) @ left.T
                return (output + delta.to(output.dtype)).to(self.backbone_dtype)

            handles.append(module.register_forward_hook(hook))
        params = [p for pair in factors.values() for p in pair]
        optimizer_type = torch.optim.Adam if target is not None else torch.optim.AdamW
        optimizer = optimizer_type(params, lr=lr)
        try:
            for step in range(steps):
                ids = chunks[step % len(chunks)].to(self.device)
                logits = self.model(input_ids=ids, use_cache=False).logits.float()
                if target is None:
                    loss = F.cross_entropy(logits[:, :-1].flatten(0, 1), ids[:, 1:].flatten())
                else:
                    label = torch.tensor([target], device=self.device)
                    loss = F.cross_entropy(logits[:, -1], label)
                if not bool(torch.isfinite(loss)):
                    raise FloatingPointError("Nonfinite editing loss")
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
        finally:
            for handle in handles:
                handle.remove()
        updates = {}
        with torch.no_grad():
            for layer, (left, right) in factors.items():
                operator = operators.get(layer)
                right = right if operator is None else right @ operator
                # Rank-one Frobenius norm is the product of factor norms.
                norm = float(left.norm() * right.norm()) if target is not None else math.inf
                scale = min(1.0, self.caps[layer] / max(norm, 1e-30)) if target is not None else 1.0
                updates[layer] = Update(left.detach().cpu(), right.detach().cpu(), scale)
        del optimizer, params, factors, fixed_inputs
        return updates
