"""Native dense/sparse parametric Capacity subsystem for canonical DABSN blocks.

Capacity is not a model-builder wrapper. It is an optional peer subsystem owned by
``DABSNBlock`` and configured through the canonical DABSN config/model builders.

Dense mode executes every Capacity row. Sparse mode uses a frozen geometric address
projection and executes exactly ``active_units`` rows per token. Sparse online credit
returns row-sparse gradients for the Capacity row parameters and updates recurrent /
eligibility carry only at routed rows.
"""
from __future__ import annotations

import math
from collections.abc import Mapping

import torch
from torch import Tensor, nn
import torch.nn.functional as F

from .config import CapacityConfig, CapacityOption, coerce_capacity_config


def _row_sparse(rows: Tensor, values: Tensor, size: tuple[int, ...]) -> Tensor:
    return torch.sparse_coo_tensor(
        rows.unsqueeze(0), values, size=size, device=values.device, dtype=values.dtype
    ).coalesce()


def _rms_norm(x: Tensor, eps: float = 1e-6) -> Tensor:
    """Parameter-free RMSNorm so SwiGLU keeps bounded inputs without extra traces."""
    return x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + eps)


def _gated_activation(u: Tensor, g: Tensor, activation: str) -> tuple[Tensor, Tensor, Tensor]:
    """Return (a, da/du, da/dg) for gated Capacity activations."""
    if activation == "swiglu":
        sig = torch.sigmoid(g)
        silu_g = g * sig
        dsilu_g = sig * (1.0 + g * (1.0 - sig))
        return silu_g * u, silu_g, dsilu_g * u
    if activation == "bounded_gate":
        u_act = torch.tanh(u)
        g_act = torch.sigmoid(g)
        return g_act * u_act, g_act * (1.0 - u_act.square()), g_act * (1.0 - g_act) * u_act
    raise ValueError(f"unsupported gated activation {activation!r}")


class _TrackCapacityRows(torch.autograd.Function):
    """Keep addressed zero-gradient rows visible to sparse optimizer conversion."""
    @staticmethod
    def forward(ctx, out, final, indices, touched):
        ctx.save_for_backward(indices)
        # A mutable bookkeeping buffer, deliberately not a versioned saved
        # activation: multiple pending backwards may add to the same mask.
        ctx.touched = touched
        return out, final

    @staticmethod
    def backward(ctx, gout, gfinal):
        (indices,) = ctx.saved_tensors
        ctx.touched.index_fill_(0, indices.reshape(-1), True)
        return gout, gfinal, None, None


class _DenseOnlineCapacity(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: Tensor,
        key: Tensor,
        bias: Tensor,
        retention_logit: Tensor,
        value: Tensor,
        gain: Tensor,
        prev: Tensor,
        ekey: Tensor,
        ebias: Tensor,
        erho: Tensor,
    ):
        batch, steps, input_dim = x.shape
        state_dim = int(value.shape[-1])
        key_f = key.reshape(-1, input_dim)
        bias_f = bias.reshape(-1)
        rho = torch.sigmoid(retention_logit.reshape(-1).to(x.dtype))
        value_f = value.reshape(-1, state_dim)
        z = prev.reshape(batch, -1)
        out = x.new_empty(batch, steps, state_dim)
        acts = []
        previous = []
        states = []
        for t in range(steps):
            old = z
            a = torch.tanh(F.linear(x[:, t], key_f.to(x.dtype), bias_f.to(x.dtype)))
            z = rho * z + (1.0 - rho) * a
            out[:, t] = gain * (z @ value_f.to(x.dtype))
            acts.append(a)
            previous.append(old)
            states.append(z)
        ctx.param_shapes = (tuple(key.shape), tuple(bias.shape), tuple(value.shape))
        ctx.save_for_backward(
            x, key_f, rho, value_f, gain, ekey, ebias, erho,
            torch.stack(acts, dim=1), torch.stack(previous, dim=1),
            torch.stack(states, dim=1),
        )
        ctx.set_materialize_grads(False)
        final = z.reshape(prev.shape).detach()
        ctx.mark_non_differentiable(final)
        return out, final

    @staticmethod
    def backward(ctx, gout, gfinal):
        (x, key, rho, value, gain, ekey, ebias, erho,
         acts, previous, states) = ctx.saved_tensors
        key_shape, bias_shape, value_shape = ctx.param_shapes
        batch, _, input_dim = x.shape
        if gout is None:
            gout = torch.zeros(
                (*x.shape[:2], value.shape[1]), device=x.device, dtype=x.dtype
            )
        calc_dtype = ekey.dtype
        ek = ekey.reshape(batch, -1, input_dim)
        eb = ebias.reshape(batch, -1)
        er = erho.reshape(batch, -1)
        grad_key = torch.zeros_like(key, dtype=calc_dtype)
        grad_bias = torch.zeros_like(rho, dtype=calc_dtype)
        grad_rho = torch.zeros_like(rho, dtype=calc_dtype)
        grad_value = torch.zeros_like(value, dtype=calc_dtype)
        grad_gain = torch.zeros((), device=gain.device, dtype=calc_dtype)
        grad_x = torch.zeros_like(x)
        rho_e = rho.to(calc_dtype)
        slope_rho = rho_e * (1.0 - rho_e)
        key_e = key.to(calc_dtype)
        value_e = value.to(calc_dtype)
        gain_e = gain.to(calc_dtype)
        for t in range(x.shape[1]):
            xt = x[:, t].to(calc_dtype)
            a = acts[:, t].to(calc_dtype)
            old = previous[:, t].to(calc_dtype)
            z = states[:, t].to(calc_dtype)
            s = (1.0 - rho_e) * (1.0 - a.square())
            ek = rho_e[None, :, None] * ek + s[:, :, None] * xt[:, None, :]
            eb = rho_e[None, :] * eb + s
            er = rho_e[None, :] * er + slope_rho[None, :] * (old - a)
            cot = gout[:, t].to(calc_dtype)
            gz = gain_e * (cot @ value_e.transpose(0, 1))
            grad_key += torch.einsum("bc,bcd->cd", gz, ek)
            grad_bias += (gz * eb).sum(0)
            grad_rho += (gz * er).sum(0)
            grad_value += torch.einsum("bc,bs->cs", gain_e * z, cot)
            grad_gain += (cot * (z @ value_e)).sum()
            grad_x[:, t] = ((gz * s) @ key_e).to(x.dtype)
        # Persistent eligibility carry is detached and intentionally updated by replay.
        ekey.copy_(ek.detach().reshape(ekey.shape))
        ebias.copy_(eb.detach().reshape(ebias.shape))
        erho.copy_(er.detach().reshape(erho.shape))
        return (
            grad_x,
            grad_key.reshape(key_shape).to(key.dtype),
            grad_bias.reshape(bias_shape).to(rho.dtype),
            grad_rho.reshape(bias_shape).to(rho.dtype),
            grad_value.reshape(value_shape).to(value.dtype),
            grad_gain.to(gain.dtype),
            None, None, None, None,
        )


class _SparseOnlineCapacity(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: Tensor,
        key: Tensor,
        bias: Tensor,
        retention_logit: Tensor,
        value: Tensor,
        gain: Tensor,
        prev: Tensor,
        ekey: Tensor,
        ebias: Tensor,
        erho: Tensor,
        indices: Tensor,
    ):
        if indices.dtype != torch.long:
            raise TypeError("indices must be int64")
        batch, steps, _ = x.shape
        active = int(indices.shape[-1])
        expanded = key.ndim == 3
        state_dim = int(value.shape[-1])
        rho = torch.sigmoid(retention_logit.to(x.dtype))
        # Online state is consumed carry. Update only routed rows, avoiding O(C) copy.
        z = prev
        out = x.new_empty(batch, steps, state_dim)
        tape_shape = (batch, steps, active, int(key.shape[1])) if expanded else (batch, steps, active)
        acts = x.new_empty(tape_shape)
        previous = x.new_empty(tape_shape)
        states = x.new_empty(tape_shape)
        batch_ix = torch.arange(batch, device=x.device)[:, None]
        for t in range(steps):
            idx = indices[:, t]
            old = z[batch_ix, idx]
            krow = key[idx].to(x.dtype)
            brow = bias[idx].to(x.dtype)
            r = rho[idx]
            if expanded:
                a = torch.tanh(torch.einsum("bd,bakd->bak", x[:, t], krow) + brow)
                new = r * old + (1.0 - r) * a
                z[batch_ix, idx] = new
                out[:, t] = gain * torch.einsum("bak,baks->bs", new, value[idx].to(x.dtype))
            else:
                a = torch.tanh(torch.einsum("bd,bkd->bk", x[:, t], krow) + brow)
                new = r * old + (1.0 - r) * a
                z[batch_ix, idx] = new
                out[:, t] = gain * torch.einsum("bk,bks->bs", new, value[idx].to(x.dtype))
            acts[:, t] = a
            previous[:, t] = old
            states[:, t] = new
        ctx.save_for_backward(
            x, key, rho, value, gain, ekey, ebias, erho,
            indices, acts, previous, states,
        )
        ctx.set_materialize_grads(False)
        ctx.mark_non_differentiable(prev)
        return out, prev

    @staticmethod
    def backward(ctx, gout, gfinal):
        (x, key, rho, value, gain, ekey, ebias, erho,
         indices, acts, previous, states) = ctx.saved_tensors
        expanded = key.ndim == 3
        state_dim = int(value.shape[-1])
        if gout is None:
            gout = torch.zeros(
                (*x.shape[:2], state_dim), device=x.device, dtype=x.dtype
            )
        calc_dtype = ekey.dtype
        unique_rows = torch.unique(indices.reshape(-1), sorted=True)
        nrows = int(unique_rows.numel())
        dim = int(key.shape[-1])
        if expanded:
            width = int(key.shape[1])
            gkey_rows = torch.zeros(nrows, width, dim, device=x.device, dtype=calc_dtype)
            gbias_rows = torch.zeros(nrows, width, device=x.device, dtype=calc_dtype)
            grho_rows = torch.zeros(nrows, width, device=x.device, dtype=calc_dtype)
            gvalue_rows = torch.zeros(nrows, width, state_dim, device=x.device, dtype=calc_dtype)
        else:
            gkey_rows = torch.zeros(nrows, dim, device=x.device, dtype=calc_dtype)
            gbias_rows = torch.zeros(nrows, device=x.device, dtype=calc_dtype)
            grho_rows = torch.zeros(nrows, device=x.device, dtype=calc_dtype)
            gvalue_rows = torch.zeros(nrows, state_dim, device=x.device, dtype=calc_dtype)
        ggain = torch.zeros((), device=x.device, dtype=calc_dtype)
        gx = torch.zeros_like(x)
        ek, eb, er = ekey, ebias, erho
        batch_ix = torch.arange(x.shape[0], device=x.device)[:, None]
        rho_e = rho.to(calc_dtype)
        slope_rho = rho_e * (1.0 - rho_e)
        gain_e = gain.to(calc_dtype)
        for t in range(x.shape[1]):
            idx = indices[:, t]
            local = torch.searchsorted(unique_rows, idx.contiguous())
            r = rho_e[idx]
            a = acts[:, t].to(calc_dtype)
            old = previous[:, t].to(calc_dtype)
            z = states[:, t].to(calc_dtype)
            xt = x[:, t].to(calc_dtype)
            krow = key[idx].to(calc_dtype)
            vrow = value[idx].to(calc_dtype)
            ek_old = ek[batch_ix, idx]
            eb_old = eb[batch_ix, idx]
            er_old = er[batch_ix, idx]
            slope = (1.0 - r) * (1.0 - a.square())
            cot = gout[:, t].to(calc_dtype)
            flat = local.reshape(-1)
            if expanded:
                ek_new = r[..., None] * ek_old + slope[..., None] * xt[:, None, None, :]
                eb_new = r * eb_old + slope
                er_new = r * er_old + slope_rho[idx] * (old - a)
                gz = gain_e * torch.einsum("bs,baks->bak", cot, vrow)
                gkey_rows.index_add_(0, flat, (gz[..., None] * ek_new).reshape(-1, width, dim))
                gbias_rows.index_add_(0, flat, (gz * eb_new).reshape(-1, width))
                grho_rows.index_add_(0, flat, (gz * er_new).reshape(-1, width))
                gvalue_rows.index_add_(
                    0, flat, (gain_e * z[..., None] * cot[:, None, None, :]).reshape(-1, width, state_dim)
                )
                ggain += (cot * torch.einsum("bak,baks->bs", z, vrow)).sum()
                gx[:, t] = torch.einsum("bak,bakd->bd", gz * slope, krow).to(x.dtype)
            else:
                ek_new = r[..., None] * ek_old + slope[..., None] * xt[:, None, :]
                eb_new = r * eb_old + slope
                er_new = r * er_old + slope_rho[idx] * (old - a)
                gz = gain_e * torch.einsum("bs,bks->bk", cot, vrow)
                gkey_rows.index_add_(0, flat, (gz[..., None] * ek_new).reshape(-1, dim))
                gbias_rows.index_add_(0, flat, (gz * eb_new).reshape(-1))
                grho_rows.index_add_(0, flat, (gz * er_new).reshape(-1))
                gvalue_rows.index_add_(
                    0, flat, (gain_e * z[..., None] * cot[:, None, :]).reshape(-1, state_dim)
                )
                ggain += (cot * torch.einsum("bk,bks->bs", z, vrow)).sum()
                gx[:, t] = torch.einsum("bk,bkd->bd", gz * slope, krow).to(x.dtype)
            ek[batch_ix, idx] = ek_new.detach()
            eb[batch_ix, idx] = eb_new.detach()
            er[batch_ix, idx] = er_new.detach()
        return (
            gx,
            _row_sparse(unique_rows, gkey_rows.to(key.dtype), tuple(key.shape)),
            _row_sparse(unique_rows, gbias_rows.to(rho.dtype), tuple(rho.shape)),
            _row_sparse(unique_rows, grho_rows.to(rho.dtype), tuple(rho.shape)),
            _row_sparse(unique_rows, gvalue_rows.to(value.dtype), tuple(value.shape)),
            ggain.to(gain.dtype),
            None, None, None, None, None,
        )


class _DenseGatedOnlineCapacity(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: Tensor,
        key: Tensor,
        gate: Tensor,
        bias: Tensor,
        retention_logit: Tensor,
        value: Tensor,
        gain: Tensor,
        prev: Tensor,
        ekey: Tensor,
        egate: Tensor,
        ebias: Tensor,
        erho: Tensor,
        activation: str,
    ):
        batch, steps, input_dim = x.shape
        state_dim = int(value.shape[-1])
        key_f = key.reshape(-1, input_dim)
        gate_f = gate.reshape(-1, input_dim)
        bias_f = bias.reshape(-1)
        rho = torch.sigmoid(retention_logit.reshape(-1).to(x.dtype))
        value_f = value.reshape(-1, state_dim)
        z = prev.reshape(batch, -1)
        out = x.new_empty(batch, steps, state_dim)
        us, gs, acts, previous, states = [], [], [], [], []
        for t in range(steps):
            old = z
            u = F.linear(x[:, t], key_f.to(x.dtype), bias_f.to(x.dtype))
            g = F.linear(x[:, t], gate_f.to(x.dtype))
            a, _, _ = _gated_activation(u, g, activation)
            z = rho * z + (1.0 - rho) * a
            out[:, t] = gain * (z @ value_f.to(x.dtype))
            us.append(u)
            gs.append(g)
            acts.append(a)
            previous.append(old)
            states.append(z)
        ctx.activation = activation
        ctx.param_shapes = (tuple(key.shape), tuple(bias.shape), tuple(value.shape))
        ctx.save_for_backward(
            x, key_f, gate_f, rho, value_f, gain, ekey, egate, ebias, erho,
            torch.stack(us, dim=1), torch.stack(gs, dim=1),
            torch.stack(acts, dim=1), torch.stack(previous, dim=1),
            torch.stack(states, dim=1),
        )
        ctx.set_materialize_grads(False)
        final = z.reshape(prev.shape).detach()
        ctx.mark_non_differentiable(final)
        return out, final

    @staticmethod
    def backward(ctx, gout, gfinal):
        (x, key, gate, rho, value, gain, ekey, egate, ebias, erho,
         us, gs, acts, previous, states) = ctx.saved_tensors
        key_shape, bias_shape, value_shape = ctx.param_shapes
        batch, _, input_dim = x.shape
        if gout is None:
            gout = torch.zeros(
                (*x.shape[:2], value.shape[1]), device=x.device, dtype=x.dtype
            )
        calc_dtype = ekey.dtype
        ek = ekey.reshape(batch, -1, input_dim)
        eg = egate.reshape(batch, -1, input_dim)
        eb = ebias.reshape(batch, -1)
        er = erho.reshape(batch, -1)
        grad_key = torch.zeros_like(key, dtype=calc_dtype)
        grad_gate = torch.zeros_like(gate, dtype=calc_dtype)
        grad_bias = torch.zeros_like(rho, dtype=calc_dtype)
        grad_rho = torch.zeros_like(rho, dtype=calc_dtype)
        grad_value = torch.zeros_like(value, dtype=calc_dtype)
        grad_gain = torch.zeros((), device=gain.device, dtype=calc_dtype)
        grad_x = torch.zeros_like(x)
        rho_e = rho.to(calc_dtype)
        slope_rho = rho_e * (1.0 - rho_e)
        key_e = key.to(calc_dtype)
        gate_e = gate.to(calc_dtype)
        value_e = value.to(calc_dtype)
        gain_e = gain.to(calc_dtype)
        for t in range(x.shape[1]):
            xt = x[:, t].to(calc_dtype)
            u = us[:, t].to(calc_dtype)
            g = gs[:, t].to(calc_dtype)
            a = acts[:, t].to(calc_dtype)
            old = previous[:, t].to(calc_dtype)
            z = states[:, t].to(calc_dtype)
            _, da_du, da_dg = _gated_activation(u, g, ctx.activation)
            sk = (1.0 - rho_e) * da_du
            sg = (1.0 - rho_e) * da_dg
            ek = rho_e[None, :, None] * ek + sk[:, :, None] * xt[:, None, :]
            eg = rho_e[None, :, None] * eg + sg[:, :, None] * xt[:, None, :]
            eb = rho_e[None, :] * eb + sk
            er = rho_e[None, :] * er + slope_rho[None, :] * (old - a)
            cot = gout[:, t].to(calc_dtype)
            gz = gain_e * (cot @ value_e.transpose(0, 1))
            grad_key += torch.einsum("bc,bcd->cd", gz, ek)
            grad_gate += torch.einsum("bc,bcd->cd", gz, eg)
            grad_bias += (gz * eb).sum(0)
            grad_rho += (gz * er).sum(0)
            grad_value += torch.einsum("bc,bs->cs", gain_e * z, cot)
            grad_gain += (cot * (z @ value_e)).sum()
            grad_x[:, t] = ((gz * sk) @ key_e + (gz * sg) @ gate_e).to(x.dtype)
        ekey.copy_(ek.detach().reshape(ekey.shape))
        egate.copy_(eg.detach().reshape(egate.shape))
        ebias.copy_(eb.detach().reshape(ebias.shape))
        erho.copy_(er.detach().reshape(erho.shape))
        return (
            grad_x,
            grad_key.reshape(key_shape).to(key.dtype),
            grad_gate.reshape(key_shape).to(gate.dtype),
            grad_bias.reshape(bias_shape).to(rho.dtype),
            grad_rho.reshape(bias_shape).to(rho.dtype),
            grad_value.reshape(value_shape).to(value.dtype),
            grad_gain.to(gain.dtype),
            None, None, None, None, None, None,
        )


class _SparseGatedOnlineCapacity(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: Tensor,
        key: Tensor,
        gate: Tensor,
        bias: Tensor,
        retention_logit: Tensor,
        value: Tensor,
        gain: Tensor,
        prev: Tensor,
        ekey: Tensor,
        egate: Tensor,
        ebias: Tensor,
        erho: Tensor,
        indices: Tensor,
        activation: str,
    ):
        if indices.dtype != torch.long:
            raise TypeError("indices must be int64")
        batch, steps, _ = x.shape
        active = int(indices.shape[-1])
        expanded = key.ndim == 3
        state_dim = int(value.shape[-1])
        rho = torch.sigmoid(retention_logit.to(x.dtype))
        z = prev
        out = x.new_empty(batch, steps, state_dim)
        tape_shape = (batch, steps, active, int(key.shape[1])) if expanded else (batch, steps, active)
        us = x.new_empty(tape_shape)
        gs = x.new_empty(tape_shape)
        acts = x.new_empty(tape_shape)
        previous = x.new_empty(tape_shape)
        states = x.new_empty(tape_shape)
        batch_ix = torch.arange(batch, device=x.device)[:, None]
        for t in range(steps):
            idx = indices[:, t]
            old = z[batch_ix, idx]
            krow = key[idx].to(x.dtype)
            grow = gate[idx].to(x.dtype)
            brow = bias[idx].to(x.dtype)
            r = rho[idx]
            if expanded:
                u = torch.einsum("bd,bakd->bak", x[:, t], krow) + brow
                g = torch.einsum("bd,bakd->bak", x[:, t], grow)
                a, _, _ = _gated_activation(u, g, activation)
                new = r * old + (1.0 - r) * a
                z[batch_ix, idx] = new
                out[:, t] = gain * torch.einsum("bak,baks->bs", new, value[idx].to(x.dtype))
            else:
                u = torch.einsum("bd,bkd->bk", x[:, t], krow) + brow
                g = torch.einsum("bd,bkd->bk", x[:, t], grow)
                a, _, _ = _gated_activation(u, g, activation)
                new = r * old + (1.0 - r) * a
                z[batch_ix, idx] = new
                out[:, t] = gain * torch.einsum("bk,bks->bs", new, value[idx].to(x.dtype))
            us[:, t] = u
            gs[:, t] = g
            acts[:, t] = a
            previous[:, t] = old
            states[:, t] = new
        ctx.activation = activation
        ctx.save_for_backward(
            x, key, gate, rho, value, gain, ekey, egate, ebias, erho,
            indices, us, gs, acts, previous, states,
        )
        ctx.set_materialize_grads(False)
        ctx.mark_non_differentiable(prev)
        return out, prev

    @staticmethod
    def backward(ctx, gout, gfinal):
        (x, key, gate, rho, value, gain, ekey, egate, ebias, erho,
         indices, us, gs, acts, previous, states) = ctx.saved_tensors
        expanded = key.ndim == 3
        state_dim = int(value.shape[-1])
        if gout is None:
            gout = torch.zeros(
                (*x.shape[:2], state_dim), device=x.device, dtype=x.dtype
            )
        calc_dtype = ekey.dtype
        unique_rows = torch.unique(indices.reshape(-1), sorted=True)
        nrows = int(unique_rows.numel())
        dim = int(key.shape[-1])
        if expanded:
            width = int(key.shape[1])
            gkey_rows = torch.zeros(nrows, width, dim, device=x.device, dtype=calc_dtype)
            ggate_rows = torch.zeros(nrows, width, dim, device=x.device, dtype=calc_dtype)
            gbias_rows = torch.zeros(nrows, width, device=x.device, dtype=calc_dtype)
            grho_rows = torch.zeros(nrows, width, device=x.device, dtype=calc_dtype)
            gvalue_rows = torch.zeros(nrows, width, state_dim, device=x.device, dtype=calc_dtype)
        else:
            gkey_rows = torch.zeros(nrows, dim, device=x.device, dtype=calc_dtype)
            ggate_rows = torch.zeros(nrows, dim, device=x.device, dtype=calc_dtype)
            gbias_rows = torch.zeros(nrows, device=x.device, dtype=calc_dtype)
            grho_rows = torch.zeros(nrows, device=x.device, dtype=calc_dtype)
            gvalue_rows = torch.zeros(nrows, state_dim, device=x.device, dtype=calc_dtype)
        ggain = torch.zeros((), device=x.device, dtype=calc_dtype)
        gx = torch.zeros_like(x)
        ek, eg, eb, er = ekey, egate, ebias, erho
        batch_ix = torch.arange(x.shape[0], device=x.device)[:, None]
        rho_e = rho.to(calc_dtype)
        slope_rho = rho_e * (1.0 - rho_e)
        gain_e = gain.to(calc_dtype)
        for t in range(x.shape[1]):
            idx = indices[:, t]
            local = torch.searchsorted(unique_rows, idx.contiguous())
            r = rho_e[idx]
            u = us[:, t].to(calc_dtype)
            g = gs[:, t].to(calc_dtype)
            a = acts[:, t].to(calc_dtype)
            old = previous[:, t].to(calc_dtype)
            z = states[:, t].to(calc_dtype)
            xt = x[:, t].to(calc_dtype)
            krow = key[idx].to(calc_dtype)
            grow = gate[idx].to(calc_dtype)
            vrow = value[idx].to(calc_dtype)
            ek_old = ek[batch_ix, idx]
            eg_old = eg[batch_ix, idx]
            eb_old = eb[batch_ix, idx]
            er_old = er[batch_ix, idx]
            _, da_du, da_dg = _gated_activation(u, g, ctx.activation)
            sk = (1.0 - r) * da_du
            sg = (1.0 - r) * da_dg
            cot = gout[:, t].to(calc_dtype)
            flat = local.reshape(-1)
            if expanded:
                ek_new = r[..., None] * ek_old + sk[..., None] * xt[:, None, None, :]
                eg_new = r[..., None] * eg_old + sg[..., None] * xt[:, None, None, :]
                eb_new = r * eb_old + sk
                er_new = r * er_old + slope_rho[idx] * (old - a)
                gz = gain_e * torch.einsum("bs,baks->bak", cot, vrow)
                gkey_rows.index_add_(0, flat, (gz[..., None] * ek_new).reshape(-1, width, dim))
                ggate_rows.index_add_(0, flat, (gz[..., None] * eg_new).reshape(-1, width, dim))
                gbias_rows.index_add_(0, flat, (gz * eb_new).reshape(-1, width))
                grho_rows.index_add_(0, flat, (gz * er_new).reshape(-1, width))
                gvalue_rows.index_add_(
                    0, flat, (gain_e * z[..., None] * cot[:, None, None, :]).reshape(-1, width, state_dim)
                )
                ggain += (cot * torch.einsum("bak,baks->bs", z, vrow)).sum()
                gx[:, t] = (
                    torch.einsum("bak,bakd->bd", gz * sk, krow)
                    + torch.einsum("bak,bakd->bd", gz * sg, grow)
                ).to(x.dtype)
            else:
                ek_new = r[..., None] * ek_old + sk[..., None] * xt[:, None, :]
                eg_new = r[..., None] * eg_old + sg[..., None] * xt[:, None, :]
                eb_new = r * eb_old + sk
                er_new = r * er_old + slope_rho[idx] * (old - a)
                gz = gain_e * torch.einsum("bs,bks->bk", cot, vrow)
                gkey_rows.index_add_(0, flat, (gz[..., None] * ek_new).reshape(-1, dim))
                ggate_rows.index_add_(0, flat, (gz[..., None] * eg_new).reshape(-1, dim))
                gbias_rows.index_add_(0, flat, (gz * eb_new).reshape(-1))
                grho_rows.index_add_(0, flat, (gz * er_new).reshape(-1))
                gvalue_rows.index_add_(
                    0, flat, (gain_e * z[..., None] * cot[:, None, :]).reshape(-1, state_dim)
                )
                ggain += (cot * torch.einsum("bk,bks->bs", z, vrow)).sum()
                gx[:, t] = (
                    torch.einsum("bk,bkd->bd", gz * sk, krow)
                    + torch.einsum("bk,bkd->bd", gz * sg, grow)
                ).to(x.dtype)
            ek[batch_ix, idx] = ek_new.detach()
            eg[batch_ix, idx] = eg_new.detach()
            eb[batch_ix, idx] = eb_new.detach()
            er[batch_ix, idx] = er_new.detach()
        return (
            gx,
            _row_sparse(unique_rows, gkey_rows.to(key.dtype), tuple(key.shape)),
            _row_sparse(unique_rows, ggate_rows.to(gate.dtype), tuple(gate.shape)),
            _row_sparse(unique_rows, gbias_rows.to(rho.dtype), tuple(rho.shape)),
            _row_sparse(unique_rows, grho_rows.to(rho.dtype), tuple(rho.shape)),
            _row_sparse(unique_rows, gvalue_rows.to(value.dtype), tuple(value.shape)),
            ggain.to(gain.dtype),
            None, None, None, None, None, None, None,
        )


class DABSNCapacitySubsystem(nn.Module):
    """Recurrent contribution for a block or an independent feature stream."""

    def __init__(self, input_dim: int, state_dim: int, config: CapacityConfig) -> None:
        super().__init__()
        cfg = config.validate()
        if not cfg.enabled:
            raise ValueError("disabled Capacity must not construct a subsystem")
        self.config = cfg
        self.input_dim = int(input_dim)
        self.state_dim = int(state_dim)
        self.size = int(cfg.size)
        self.mode = cfg.mode
        self.capacity_ratio = None if cfg.capacity_ratio is None else float(cfg.capacity_ratio)
        self.activation = cfg.activation
        self._gated = self.activation in {"swiglu", "bounded_gate"}
        self._unit_width = cfg.resolve_unit_width(self.state_dim)
        self._expanded = self.capacity_ratio is not None
        if self.mode == "dense":
            self.active_units = self.size
        else:
            assert cfg.active_units is not None
            self.active_units = cfg.active_units
        self.key = nn.Parameter(torch.empty(self.key_shape))
        if self._gated:
            self.gate: nn.Parameter | None = nn.Parameter(torch.empty(self.key_shape))
            nn.init.normal_(self.gate, std=0.10)
        else:
            self.register_parameter("gate", None)
        self.bias = nn.Parameter(torch.zeros(self.feature_tail_shape))
        self.value = nn.Parameter(torch.zeros(self.value_shape))
        nn.init.normal_(self.key, std=0.10)
        self.retention_logit = nn.Parameter(torch.full(
            self.feature_tail_shape, math.log(cfg.initial_retention / (1.0 - cfg.initial_retention))
        ))
        self.gain = nn.Parameter(torch.tensor(float(cfg.injection_gain)))

        self.num_buckets = 1
        self.bucket_size = self.size
        self.address_branching: int | None = None
        self.address_levels = 1
        if self.mode == "sparse":
            self.num_buckets = self.size // self.active_units
            self.bucket_size = self.active_units
            self.address_branching = cfg.resolve_product_branching(self.num_buckets)
            gen = torch.Generator(device="cpu")
            gen.manual_seed(int(cfg.address_seed))
            if self.address_branching is None:
                proj = torch.randn(self.num_buckets, self.input_dim, generator=gen)
                proj = F.normalize(proj, dim=-1)
            else:
                n = self.num_buckets
                levels = 0
                while n > 1:
                    n //= self.address_branching
                    levels += 1
                self.address_levels = levels
                proj = torch.randn(
                    self.address_levels, self.address_branching, self.input_dim, generator=gen
                )
                proj = F.normalize(proj, dim=-1)
            self.register_buffer("address_projection", proj)
            self.register_buffer(
                "bucket_offsets", torch.arange(self.bucket_size, dtype=torch.long)
            )
            self.register_buffer("_touched_rows", torch.zeros(self.size, dtype=torch.bool),
                                 persistent=False)
            self._bind_touched_rows()

    def _bind_touched_rows(self):
        if self.mode == "sparse":
            for parameter in self.sparse_parameters():
                parameter._capacity_touched_rows = self._touched_rows

    def _apply(self, fn, recurse=True):
        result = super()._apply(fn, recurse=recurse)
        self._bind_touched_rows()
        return result

    @property
    def active_fraction(self) -> float:
        return self.active_units / self.size

    @property
    def feature_tail_shape(self) -> tuple[int, ...]:
        return (self.size, self._unit_width) if self._expanded else (self.size,)

    def feature_shape(self, batch: int) -> tuple[int, ...]:
        return (int(batch), *self.feature_tail_shape)

    @property
    def key_shape(self) -> tuple[int, ...]:
        return (
            (self.size, self._unit_width, self.input_dim)
            if self._expanded
            else (self.size, self.input_dim)
        )

    @property
    def value_shape(self) -> tuple[int, ...]:
        return (
            (self.size, self._unit_width, self.state_dim)
            if self._expanded
            else (self.size, self.state_dim)
        )

    def route(self, x: Tensor) -> Tensor:
        if self.mode != "sparse":
            raise RuntimeError("dense Capacity has no sparse route")
        if x.ndim != 3 or x.shape[-1] != self.input_dim:
            raise ValueError(f"capacity route expects [B,T,{self.input_dim}]")
        from .kernels.capacity import capacity_address, capacity_backend
        if capacity_backend(x) != "reference":
            return capacity_address(x, self.address_projection, self.bucket_size)
        calc_dtype = torch.promote_types(x.dtype, torch.float32)
        proj = self.address_projection.to(dtype=calc_dtype)
        with torch.autocast(device_type=x.device.type, enabled=False):
            xx = x.to(calc_dtype)
            if self.address_branching is None:
                bucket = F.linear(xx, proj).argmax(dim=-1)
            else:
                bucket = torch.zeros(x.shape[:2], dtype=torch.long, device=x.device)
                for level in range(self.address_levels):
                    digit = F.linear(xx, proj[level]).argmax(dim=-1)
                    bucket = bucket * self.address_branching + digit
        units = bucket[..., None] * self.bucket_size + self.bucket_offsets
        return units

    def initial_online_state(
        self,
        batch: int,
        *,
        device,
        recurrent_dtype: torch.dtype,
        eligibility_dtype: torch.dtype,
    ) -> tuple[dict[str, Tensor], dict[str, Tensor]]:
        recurrent_dtype = torch.promote_types(recurrent_dtype, torch.float32)
        eligibility_dtype = torch.promote_types(eligibility_dtype, torch.float32)
        feature_shape = self.feature_shape(batch)
        recurrent = {
            "features": torch.zeros(feature_shape, device=device, dtype=recurrent_dtype)
        }
        eligibility = {
            "key": torch.zeros(
                (int(batch), *self.key_shape), device=device, dtype=eligibility_dtype
            ),
            "bias": torch.zeros(feature_shape, device=device, dtype=eligibility_dtype),
            "retention": torch.zeros(feature_shape, device=device, dtype=eligibility_dtype),
        }
        if self._gated:
            eligibility["gate"] = torch.zeros(
                (int(batch), *self.key_shape), device=device, dtype=eligibility_dtype
            )
        return recurrent, eligibility

    @property
    def last_backend(self) -> str:
        return getattr(self, "_last_capacity_backend", "reference")

    @property
    def last_precision(self) -> dict[str, str]:
        return getattr(self, "_last_capacity_precision", {})

    def _record_precision(self, x):
        from .kernels.capacity import capacity_operand_dtype
        operand = (capacity_operand_dtype(x) if self.last_backend != "reference"
                   else torch.promote_types(x.dtype, torch.float32))
        self._last_capacity_precision = {
            "operand_dtype": str(operand),
            "accumulation_dtype": str(torch.promote_types(operand, torch.float32)),
            "output_dtype": str(operand if self.last_backend != "reference" else x.dtype),
        }

    def forward(self, x: Tensor, initial_features: Tensor | None = None, *,
                return_state: bool = False):
        """Return the contribution alone, optionally with the next feature state."""
        return self.forward_sequence(x, initial_features=initial_features, return_state=return_state)

    def forward_sequence(self, x: Tensor, initial_features: Tensor | None = None,
                         return_state: bool = False):
        partition = getattr(self, "_row_partition", None)
        if partition is not None:
            return partition.forward_sequence(self, x, initial_features=initial_features,
                                              return_state=return_state)
        if x.ndim != 3 or x.shape[-1] != self.input_dim:
            raise ValueError(f"capacity input must be [B,T,{self.input_dim}]")
        state_dtype = torch.promote_types(x.dtype, torch.float32)
        expected_features = self.feature_shape(x.shape[0])
        features = (torch.zeros(expected_features, device=x.device, dtype=state_dtype)
                    if initial_features is None else initial_features.to(dtype=state_dtype))
        if features.shape != expected_features:
            raise ValueError(f"capacity initial_features must be {list(expected_features)}")
        from .kernels.capacity import capacity_backend, capacity_gated_scan, capacity_scan
        backend = capacity_backend(x)
        if self._gated and backend == "cuda_triton" and x.dtype == torch.float64:
            backend = "reference"
        self._last_capacity_backend = backend
        self._record_precision(x)
        indices = self.route(x) if self.mode == "sparse" else x.new_empty(0, dtype=torch.long)
        if self._last_capacity_backend != "reference":
            if self._gated:
                assert self.gate is not None
                x_in = _rms_norm(x.to(state_dtype)).to(x.dtype) if self.activation == "swiglu" else x
                out, final = capacity_gated_scan(
                    x_in, self.key, self.gate, self.bias, self.retention_logit, self.value,
                    self.gain, features, indices, activation=self.activation,
                    sparse=self.mode == "sparse", bucketed=self.mode == "sparse",
                )
            else:
                out, final = capacity_scan(x, self.key, self.bias, self.retention_logit, self.value,
                                           self.gain, features, indices, sparse=self.mode == "sparse",
                                           stable_slots=self.mode == "sparse",
                                           bucketed=self.mode == "sparse")
            if self.mode == "sparse":
                out, final = _TrackCapacityRows.apply(out, final, indices, self._touched_rows)
            return (out, final) if return_state else out
        with torch.autocast(device_type=x.device.type, enabled=False):
            x_in = x.to(state_dtype)
            if self.activation == "swiglu":
                x_in = _rms_norm(x_in)
            out, features = self._reference_sequence(x_in, features, indices)
        out = out.to(x.dtype)
        if self.mode == "sparse":
            out, features = _TrackCapacityRows.apply(out, features, indices, self._touched_rows)
        return (out, features) if return_state else out

    def _reference_sequence(self, x: Tensor, features: Tensor, routes: Tensor):
        outputs = []
        rho = torch.sigmoid(self.retention_logit.to(x.dtype))
        if self.mode == "dense":
            key = self.key.to(x.dtype)
            gate = None if self.gate is None else self.gate.to(x.dtype)
            bias = self.bias.to(x.dtype)
            value = self.value.to(x.dtype)
            if self._expanded:
                key_f = key.reshape(-1, self.input_dim)
                gate_f = None if gate is None else gate.reshape(-1, self.input_dim)
                bias_f = bias.reshape(-1)
                value_f = value.reshape(-1, self.state_dim)
                batch = x.shape[0]
                for t in range(x.shape[1]):
                    u = F.linear(x[:, t], key_f, bias_f)
                    if gate_f is not None:
                        g = F.linear(x[:, t], gate_f)
                        a, _, _ = _gated_activation(u, g, self.activation)
                    else:
                        a = torch.tanh(u)
                    a = a.reshape(batch, self.size, self._unit_width)
                    features = rho * features + (1.0 - rho) * a
                    outputs.append(self.gain * (features.reshape(batch, -1) @ value_f))
            else:
                for t in range(x.shape[1]):
                    u = F.linear(x[:, t], key, bias)
                    if gate is not None:
                        g = F.linear(x[:, t], gate)
                        a, _, _ = _gated_activation(u, g, self.activation)
                    else:
                        a = torch.tanh(u)
                    features = rho * features + (1.0 - rho) * a
                    outputs.append(self.gain * (features @ value))
        else:
            batch_ix = torch.arange(x.shape[0], device=x.device)[:, None]
            for t in range(x.shape[1]):
                idx = routes[:, t]
                old = features[batch_ix, idx]
                r = rho[idx]
                if self._expanded:
                    u = (
                        torch.einsum("bd,bakd->bak", x[:, t], self.key[idx].to(x.dtype))
                        + self.bias[idx].to(x.dtype)
                    )
                    if self.gate is not None:
                        g = torch.einsum("bd,bakd->bak", x[:, t], self.gate[idx].to(x.dtype))
                        a, _, _ = _gated_activation(u, g, self.activation)
                    else:
                        a = torch.tanh(u)
                    new = r * old + (1.0 - r) * a
                    # Functional scatter keeps ordinary BPTT semantics.
                    features = features.scatter(
                        1, idx.unsqueeze(-1).expand(-1, -1, self._unit_width), new
                    )
                    outputs.append(
                        self.gain * torch.einsum("bak,baks->bs", new, self.value[idx].to(x.dtype))
                    )
                else:
                    u = (
                        torch.einsum("bd,bkd->bk", x[:, t], self.key[idx].to(x.dtype))
                        + self.bias[idx].to(x.dtype)
                    )
                    if self.gate is not None:
                        g = torch.einsum("bd,bkd->bk", x[:, t], self.gate[idx].to(x.dtype))
                        a, _, _ = _gated_activation(u, g, self.activation)
                    else:
                        a = torch.tanh(u)
                    new = r * old + (1.0 - r) * a
                    # Functional scatter keeps ordinary BPTT semantics.
                    features = features.scatter(1, idx, new)
                    outputs.append(
                        self.gain * torch.einsum("bk,bks->bs", new, self.value[idx].to(x.dtype))
                    )
        out = torch.stack(outputs, dim=1) if outputs else x.new_empty(x.shape[0], 0, self.state_dim)
        return out, features

    def forward_online(
        self,
        x: Tensor,
        recurrent: Mapping[str, Tensor],
        eligibility: Mapping[str, Tensor],
    ) -> tuple[Tensor, dict[str, Tensor], dict[str, Tensor]]:
        partition = getattr(self, "_row_partition", None)
        if partition is not None:
            return partition.forward_online(self, x, recurrent, eligibility)
        features = recurrent["features"]
        key_e = eligibility["key"]
        bias_e = eligibility["bias"]
        retention_e = eligibility["retention"]
        from .kernels.capacity import capacity_backend, capacity_gated_scan, capacity_scan
        backend = capacity_backend(x)
        if self._gated and backend == "cuda_triton" and x.dtype == torch.float64:
            backend = "reference"
        self._last_capacity_backend = backend
        self._record_precision(x)
        if self._last_capacity_backend != "reference":
            indices = self.route(x) if self.mode == "sparse" else x.new_empty(0, dtype=torch.long)
            if self._gated:
                assert self.gate is not None
                gate_e = eligibility["gate"]
                x_in = (
                    _rms_norm(x.to(torch.promote_types(x.dtype, torch.float32))).to(x.dtype)
                    if self.activation == "swiglu"
                    else x
                )
                out, final = capacity_gated_scan(
                    x_in, self.key, self.gate, self.bias, self.retention_logit, self.value,
                    self.gain, features, indices, activation=self.activation,
                    eligibility=(key_e, gate_e, bias_e, retention_e),
                    sparse=self.mode == "sparse", bucketed=self.mode == "sparse",
                )
                return (
                    out,
                    {"features": final.detach()},
                    {"key": key_e, "gate": gate_e, "bias": bias_e, "retention": retention_e},
                )
            out, final = capacity_scan(x, self.key, self.bias, self.retention_logit, self.value,
                                       self.gain, features, indices,
                                       eligibility=(key_e, bias_e, retention_e), sparse=self.mode == "sparse",
                                       stable_slots=self.mode == "sparse",
                                       bucketed=self.mode == "sparse")
            return (
                out,
                {"features": final.detach()},
                {"key": key_e, "bias": bias_e, "retention": retention_e},
            )
        calc_x = x.to(torch.promote_types(x.dtype, torch.float32))
        with torch.autocast(device_type=x.device.type, enabled=False):
            if self._gated:
                assert self.gate is not None
                gate_e = eligibility["gate"]
                x_in = _rms_norm(calc_x) if self.activation == "swiglu" else calc_x
                args = (x_in, self.key, self.gate, self.bias, self.retention_logit,
                        self.value, self.gain, features, key_e, gate_e, bias_e, retention_e)
                if self.mode == "dense":
                    out, final = _DenseGatedOnlineCapacity.apply(*args, self.activation)
                else:
                    out, final = _SparseGatedOnlineCapacity.apply(
                        *args, self.route(calc_x), self.activation
                    )
                out = out.to(x.dtype)
                return (
                    out,
                    {"features": final.detach()},
                    {"key": key_e, "gate": gate_e, "bias": bias_e, "retention": retention_e},
                )
            args = (calc_x, self.key, self.bias, self.retention_logit,
                    self.value, self.gain, features, key_e, bias_e, retention_e)
            if self.mode == "dense":
                out, final = _DenseOnlineCapacity.apply(*args)
            else:
                out, final = _SparseOnlineCapacity.apply(*args, self.route(calc_x))
        out = out.to(x.dtype)
        return (
            out,
            {"features": final.detach()},
            {"key": key_e, "bias": bias_e, "retention": retention_e},
        )

    @torch.no_grad()
    def routing_health(self, x: Tensor) -> dict[str, object]:
        if self.mode != "sparse":
            return {
                "mode": "dense",
                "active_units": self.size,
                "active_fraction": 1.0,
                "normalized_entropy": 1.0,
                "dead_buckets": 0,
                "max_to_mean_load": 1.0,
            }
        indices = self.route(x)
        buckets = torch.div(indices[..., 0], self.bucket_size, rounding_mode="floor").reshape(-1)
        counts = torch.bincount(buckets, minlength=self.num_buckets)
        total = int(counts.sum().item())
        if total == 0:
            raise ValueError("routing_health requires at least one routed token")
        p = counts.to(torch.float64) / total
        nz = p[p > 0]
        entropy = 1.0 if self.num_buckets == 1 else float(
            (-(nz * nz.log()).sum() / math.log(self.num_buckets)).item()
        )
        mean = counts.to(torch.float64).mean()
        return {
            "mode": "sparse",
            "tokens": int(x.shape[0] * x.shape[1]),
            "num_buckets": self.num_buckets,
            "active_units": self.active_units,
            "active_fraction": self.active_fraction,
            "normalized_entropy": entropy,
            "dead_buckets": int((counts == 0).sum().item()),
            "dead_fraction": float((counts == 0).to(torch.float64).mean().item()),
            "max_to_mean_load": float((counts.max().to(torch.float64) / mean).item()),
            "counts": counts.cpu(),
        }

    def sparse_parameters(self) -> tuple[nn.Parameter, ...]:
        if self.mode != "sparse":
            return ()
        if self.gate is not None:
            return (self.key, self.gate, self.bias, self.retention_logit, self.value)
        return (self.key, self.bias, self.retention_logit, self.value)


def capacity_config(value: CapacityOption) -> CapacityConfig | None:
    return coerce_capacity_config(value)


__all__ = ["DABSNCapacitySubsystem", "capacity_config"]
