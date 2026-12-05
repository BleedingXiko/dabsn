import math

import numpy as np
import pytest
import torch
from safetensors.torch import load_file

from dabsn import (
    DABSNLayerSpec,
    DABSNModel,
    build_dabsn_from_config,
    inspect_dabsn,
    load_dabsn,
    load_distributed_optimizer,
    save_dabsn,
    save_distributed_dabsn,
    setup_distributed,
)
from dabsn.config import DABSNConfig, DABSNPretrainConfig
from dabsn.pretrain import pretrain_next_token
from dabsn.runtime import build_training_optimizer, train_step


@pytest.mark.parametrize("capacity_mode", [None, "dense", "sparse"])
def test_python_trains_and_reloads_model_from_config(tmp_path, capacity_mode):
    config = DABSNConfig(
        input_dim=4, hidden_dim=4, state_dim=6, out_dim=4, geometry="seq",
        residual=True, mlp_ratio=2.0,
        capacity={"mode": capacity_mode, "size": 16, "active_units": 4} if capacity_mode else None,
    )
    model = build_dabsn_from_config(config)
    optimizer = build_training_optimizer(model, lr=1e-3)
    inputs = torch.randn(2, 5, 4)
    loss = train_step(model, inputs, torch.randn_like(inputs), optimizer)
    assert math.isfinite(loss)
    output = tmp_path / "model.safetensors"
    state = setup_distributed("none", "cpu")
    save_distributed_dabsn(model, output, state, optimizer=optimizer, step=1)
    assert inspect_dabsn(output)["config"]["model_kind"] == "model"
    torch.testing.assert_close(load_dabsn(output).forward_sequence(inputs), model.forward_sequence(inputs))
    assert (tmp_path / "model.safetensors.optimizer.pt").is_file()


def test_checkpoint_is_atomic_self_describing_safetensors(tmp_path):
    model = DABSNModel(
        4,
        3,
        DABSNLayerSpec(7, 6, "seq"),
        output_adapter="token",
    )
    path = tmp_path / "model.safetensors"
    save_dabsn(model, path, extra={"step": 9})
    metadata = inspect_dabsn(path)
    assert metadata["format"] == "dabsn-model"
    assert metadata["config"]["model_kind"] == "model"
    assert metadata["extra"] == {"step": 9}
    assert not (tmp_path / "model.safetensors.tmp").exists()

    pickle_path = tmp_path / "legacy.pt"
    torch.save({"state_dict": model.state_dict()}, pickle_path)
    with pytest.raises(ValueError, match="SafeTensors"):
        load_dabsn(pickle_path)


def test_finetune_means_weights_in_new_optimizer_run(tmp_path):
    source = tmp_path / "source.safetensors"
    output = tmp_path / "finetuned.safetensors"
    model = DABSNModel(4, 3, DABSNLayerSpec(7, 6, "seq"), output_adapter="token")
    save_dabsn(model, source)
    source_before = source.read_bytes()

    finetuned = load_dabsn(source)
    optimizer = build_training_optimizer(finetuned, lr=1e-3)
    assert not optimizer.state_dict()["state"]
    loss = train_step(finetuned, torch.randn(2, 5, 4), torch.randint(0, 3, (2, 5)), optimizer)
    assert math.isfinite(loss)
    state = setup_distributed("none", "cpu")
    save_distributed_dabsn(finetuned, output, state, optimizer=optimizer, step=1)
    assert source.read_bytes() == source_before
    restored = load_dabsn(output)
    restored_optimizer = build_training_optimizer(restored, lr=1e-3)
    assert load_distributed_optimizer(restored_optimizer, restored, output, state) == 1
    assert restored_optimizer.state_dict()["state"]


def test_pretrain_cuda_graph_flag_falls_back_cleanly_on_cpu(tmp_path):
    # cuda_graph is a CUDA-only capture; on CPU it must transparently fall back
    # to the eager path and produce bit-identical weights, so the flag is safe
    # to leave on in configs that also run CPU smoke tests.
    corpus = tmp_path / "tokens.bin"
    np.asarray(list(range(16)) * 32, dtype=np.uint8).tofile(corpus)
    common = dict(
        corpus_bin=str(corpus),
        corpus_dtype="uint8",
        vocab=16,
        hidden_dim=6,
        geometry="seq",
        state_dim=5,
        tie_embeddings=True,
        train_context=4,
        steps=4,
        batch_size=2,
        eval_batch_size=2,
        val_batches=0,
        val_fraction=0.0,
        learning_rate=1e-3,
        warmup_steps=10,
        seed=321,
        precision="fp32",
        distributed="none",
        grad_checkpoint=False,
        grad_accum_steps=2,
        checkpoint_every=0,
        log_every=0,
        val_every=0,
    )
    eager = tmp_path / "eager.safetensors"
    graph = tmp_path / "model.safetensors"
    report_eager = pretrain_next_token(
        DABSNPretrainConfig(**{**common, "cuda_graph": False}),
        eager,
        device="cpu",
        backend="cpu",
    )
    report_graph = pretrain_next_token(
        DABSNPretrainConfig(**{**common, "cuda_graph": True}),
        graph,
        device="cpu",
        backend="cpu",
    )
    assert report_eager["cuda_graph"] is None
    assert report_graph["cuda_graph"] == "skipped: cuda_graph requires a CUDA device"
    expected = load_file(str(eager))
    actual = load_file(str(graph))
    assert set(actual) == set(expected)
    for name in expected:
        torch.testing.assert_close(actual[name], expected[name], atol=0, rtol=0)


@pytest.mark.parametrize("capacity_mode", [None, "dense", "sparse"])
def test_pretrain_portable_resume_matches_uninterrupted(tmp_path, capacity_mode):
    corpus = tmp_path / "tokens.bin"
    np.asarray(list(range(16)) * 32, dtype=np.uint8).tofile(corpus)
    common = dict(
        corpus_bin=str(corpus),
        corpus_dtype="uint8",
        vocab=16,
        hidden_dim=6,
        geometry="seq",
        state_dim=5,
        tie_embeddings=True,
        train_context=4,
        steps=2,
        batch_size=2,
        eval_batch_size=2,
        val_batches=0,
        val_fraction=0.0,
        learning_rate=1e-3,
        warmup_steps=10,
        seed=321,
        precision="fp32",
        distributed="none",
        grad_checkpoint=False,
        grad_accum_steps=1,
        checkpoint_every=1,
        log_every=0,
        val_every=0,
    )
    uninterrupted = tmp_path / "uninterrupted.safetensors"
    if capacity_mode:
        common["capacity"] = {"mode": capacity_mode, "size": 16, "active_units": 4}
    resumed = tmp_path / "resumed.safetensors"
    pretrain_next_token(
        DABSNPretrainConfig(**common),
        uninterrupted,
        device="cpu",
        backend="cpu",
    )
    pretrain_next_token(
        DABSNPretrainConfig(**{**common, "steps": 1}),
        resumed,
        device="cpu",
        backend="cpu",
    )
    pretrain_next_token(
        DABSNPretrainConfig(**common),
        resumed,
        device="cpu",
        backend="cpu",
        resume=True,
    )
    expected = load_file(str(uninterrupted))
    actual = load_file(str(resumed))
    assert set(actual) == set(expected)
    for name in expected:
        torch.testing.assert_close(actual[name], expected[name], atol=0, rtol=0)
    assert inspect_dabsn(resumed)["extra"]["step"] == 2


@pytest.mark.parametrize("capacity_mode", ["dense", "sparse"])
def test_online_pretrain_accumulates_and_portable_resume_is_exact(tmp_path, capacity_mode):
    corpus = tmp_path / "online-tokens.bin"
    np.asarray(list(range(16)) * 32, dtype=np.uint8).tofile(corpus)
    common = dict(
        corpus_bin=str(corpus),
        corpus_dtype="uint8",
        vocab=16,
        hidden_dim=6,
        geometry="seq",
        state_dim=5,
        tie_embeddings=False,
        train_context=4,
        steps=2,
        batch_size=2,
        eval_batch_size=2,
        val_batches=0,
        val_fraction=0.0,
        learning_rate=1e-3,
        warmup_steps=10,
        seed=654,
        precision="fp32",
        distributed="none",
        grad_checkpoint=False,
        grad_accum_steps=1,
        checkpoint_every=1,
        log_every=0,
        val_every=0,
        temporal_credit="online",
        temporal_chunk_size=2,
        temporal_stream_policy="reset_each_batch",
        eligibility_batch_mode="lane_grouped",
        eligibility_lane_group_size=1,
    )
    uninterrupted = tmp_path / "online-uninterrupted.safetensors"
    if capacity_mode:
        common["capacity"] = {"mode": capacity_mode, "size": 16, "active_units": 4}
    resumed = tmp_path / "online-resumed.safetensors"
    report = pretrain_next_token(
        DABSNPretrainConfig(**common),
        uninterrupted,
        device="cpu",
        backend="cpu",
    )
    pretrain_next_token(
        DABSNPretrainConfig(**{**common, "steps": 1}),
        resumed,
        device="cpu",
        backend="cpu",
    )
    pretrain_next_token(
        DABSNPretrainConfig(**common),
        resumed,
        device="cpu",
        backend="cpu",
        resume=True,
    )

    assert report["temporal_credit"] == "online"
    expected = load_file(str(uninterrupted))
    actual = load_file(str(resumed))
    for name in expected:
        torch.testing.assert_close(actual[name], expected[name], atol=0, rtol=0)
    sidecar = torch.load(
        str(resumed) + ".optimizer.pt", map_location="cpu", weights_only=False
    )
    saved_states = sidecar["training_state"]["online_temporal_states"]
    assert len(saved_states) == 1
    assert saved_states[0]["temporal_credit"] == "online"
    assert load_dabsn(resumed).temporal_credit == "online"


@pytest.mark.parametrize("capacity_mode", ["dense", "sparse"])
def test_online_pretrain_sharded_resume_matches_uninterrupted(tmp_path, capacity_mode):
    corpus = tmp_path / "online-sharded-tokens.bin"
    np.asarray(list(range(8)) * 24, dtype=np.uint8).tofile(corpus)
    common = dict(
        corpus_bin=str(corpus),
        corpus_dtype="uint8",
        vocab=8,
        hidden_dim=4,
        geometry="seq",
        state_dim=3,
        tie_embeddings=False,
        train_context=3,
        steps=2,
        batch_size=1,
        eval_batch_size=1,
        val_batches=0,
        val_fraction=0.0,
        learning_rate=1e-3,
        warmup_steps=4,
        seed=777,
        precision="fp32",
        distributed="none",
        grad_checkpoint=False,
        grad_accum_steps=1,
        checkpoint_every=1,
        log_every=0,
        val_every=0,
        temporal_credit="online",
        temporal_chunk_size=1,
        temporal_stream_policy="reset_each_batch",
    )
    uninterrupted = tmp_path / "online-sharded-uninterrupted"
    if capacity_mode:
        common["capacity"] = {"mode": capacity_mode, "size": 16, "active_units": 4}
    resumed = tmp_path / "online-sharded-resumed"
    uninterrupted_export = tmp_path / "online-sharded-uninterrupted.safetensors"
    resumed_export = tmp_path / "online-sharded-resumed.safetensors"
    pretrain_next_token(
        DABSNPretrainConfig(**common),
        uninterrupted,
        device="cpu",
        backend="cpu",
        checkpoint_mode="sharded",
        final_export=uninterrupted_export,
    )
    pretrain_next_token(
        DABSNPretrainConfig(**{**common, "steps": 1}),
        resumed,
        device="cpu",
        backend="cpu",
        checkpoint_mode="sharded",
    )
    pretrain_next_token(
        DABSNPretrainConfig(**common),
        resumed,
        device="cpu",
        backend="cpu",
        checkpoint_mode="sharded",
        final_export=resumed_export,
        resume=True,
    )

    expected = load_file(str(uninterrupted_export))
    actual = load_file(str(resumed_export))
    assert set(actual) == set(expected)
    for name in expected:
        torch.testing.assert_close(actual[name], expected[name], atol=0, rtol=0)
