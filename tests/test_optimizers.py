import io
from typing import Any, Literal

import pytest
import torch
from torch import Tensor, nn
from torch.optim import Optimizer

from efficient_transformer_training_engine.training import (
    ReferenceAdam,
    ReferenceAdamW,
    ReferenceSGD,
    TrainingConfig,
)
from efficient_transformer_training_engine.training.optimizers import build_optimizer


@pytest.mark.parametrize(
    ("reference_type", "torch_type"),
    [(ReferenceSGD, torch.optim.SGD), (ReferenceAdam, torch.optim.Adam), (ReferenceAdamW, torch.optim.AdamW)],
)
@pytest.mark.parametrize("decay", [0.0, 0.12])
def test_reference_updates_match_torch_in_fp64(
    reference_type: type[Optimizer], torch_type: type[Optimizer], decay: float
) -> None:
    initial = ([0.4, -1.3, 2.0], [5.0, -3.5], [1.0])
    actual = [nn.Parameter(torch.tensor(data, dtype=torch.float64)) for data in initial]
    expected = [nn.Parameter(param.detach().clone()) for param in actual]

    def groups(params: list[nn.Parameter]) -> list[dict[str, Any]]:
        return [{"params": [params[0], params[2]]}, {"params": [params[1]], "lr": 0.03}]

    options: dict[str, Any] = {"lr": 0.01, "weight_decay": decay}
    if reference_type is not ReferenceSGD:
        options.update(betas=(0.75, 0.86), eps=2e-6)
    reference = reference_type(groups(actual), **options)
    trusted = torch_type(groups(expected), **options, foreach=False, fused=False)

    gradients = (
        ([0.2, -0.7, 0.8], None),
        ([0.0, 0.0, 0.0], [0.3, -0.4]),
        (None, [0.0, 0.0]),
        ([-0.9, 0.1, 0.05], None),
        ([0.5, -1.6, 2.0], [0.3, 0.2]),
    )
    for index, gradient_pair in enumerate(gradients):
        if index == 3:
            reference.param_groups[0]["lr"] = trusted.param_groups[0]["lr"] = 0.0
        if index == 4:
            reference.param_groups[0]["lr"] = trusted.param_groups[0]["lr"] = 0.02
        for param, target, data in zip(actual, expected, (*gradient_pair, None), strict=True):
            grad = None if data is None else torch.tensor(data, dtype=torch.float64)
            param.grad = grad
            target.grad = None if grad is None else grad.clone()
        reference.step()
        trusted.step()
        torch.testing.assert_close(actual, expected, atol=1e-14, rtol=1e-13)
        for param, target in zip(actual, expected, strict=True):
            torch.testing.assert_close(param.grad, target.grad, rtol=0, atol=0)
            state = reference.state.get(param, {})
            expected_state = trusted.state.get(target, {})
            if expected_state:
                assert state["step"] == expected_state["step"].item()
                for moment in ("exp_avg", "exp_avg_sq"):
                    torch.testing.assert_close(state[moment], expected_state[moment], atol=1e-14, rtol=1e-13)
            else:
                assert not state

    torch.testing.assert_close(actual[-1], torch.tensor(initial[-1], dtype=torch.float64))


def test_zero_grad_shows_coupled_and_decoupled_decay() -> None:
    coupled = nn.Parameter(torch.tensor([2.0], dtype=torch.float64))
    decoupled = nn.Parameter(coupled.detach().clone())
    adam = ReferenceAdam([coupled], lr=0.1, weight_decay=0.25)
    adamw = ReferenceAdamW([decoupled], lr=0.1, weight_decay=0.25)
    coupled.grad = torch.zeros_like(coupled)
    decoupled.grad = torch.zeros_like(decoupled)
    adam.step()
    adamw.step()

    assert coupled.item() == pytest.approx(2.0 - 0.1 * 0.5 / (0.5 + 1e-8))
    assert decoupled.item() == pytest.approx(2.0 * (1 - 0.1 * 0.25))
    assert adam.state[coupled]["exp_avg"].item() == pytest.approx(0.05)
    assert adam.state[coupled]["exp_avg_sq"].item() == pytest.approx(0.00025)
    assert adamw.state[decoupled]["exp_avg"].item() == 0
    assert adamw.state[decoupled]["exp_avg_sq"].item() == 0


@pytest.mark.parametrize("reference_type", [ReferenceSGD, ReferenceAdam, ReferenceAdamW])
def test_reference_state_serializes_and_closure_runs_with_gradients(
    reference_type: type[Optimizer]
) -> None:
    parameter = nn.Parameter(torch.tensor([1.3, -0.6], dtype=torch.float64))
    reference = reference_type([parameter], lr=0.02, weight_decay=0.05)

    def closure() -> Tensor:
        reference.zero_grad()
        loss = parameter.square().sum()
        loss.backward()
        return loss

    loss = reference.step(closure)
    assert loss is not None
    assert loss.item() == pytest.approx(1.3**2 + 0.6**2)
    bytes_file = io.BytesIO()
    torch.save({"parameter": parameter.detach(), "optimizer": reference.state_dict()}, bytes_file)
    bytes_file.seek(0)
    checkpoint = torch.load(bytes_file, weights_only=True)
    copy = nn.Parameter(checkpoint["parameter"])
    restored = reference_type([copy])
    restored.load_state_dict(checkpoint["optimizer"])

    parameter.grad = torch.tensor([0.5, -2.0], dtype=torch.float64)
    copy.grad = parameter.grad.clone()
    reference.step()
    restored.step()
    torch.testing.assert_close(parameter, copy, rtol=0, atol=0)
    torch.testing.assert_close(reference.state_dict(), restored.state_dict(), rtol=0, atol=0)


@pytest.mark.parametrize("reference_type", [ReferenceSGD, ReferenceAdam, ReferenceAdamW])
def test_sparse_gradient_is_rejected_before_any_parameter_changes(reference_type: type[Optimizer]) -> None:
    good = nn.Parameter(torch.ones(3))
    sparse = nn.Parameter(torch.ones(3))
    good.grad = torch.ones_like(good)
    sparse.grad = torch.sparse_coo_tensor([[0]], [1.0], size=(3,), check_invariants=True)
    optimizer = reference_type([good, sparse])

    with pytest.raises(RuntimeError, match="dense real floating-point"):
        optimizer.step()

    torch.testing.assert_close(good, torch.ones_like(good), rtol=0, atol=0)
    assert not optimizer.state


@pytest.mark.parametrize(("options", "error"), [
    ({"lr": -0.1}, "lr"),
    ({"weight_decay": float("inf")}, "weight_decay"),
    ({"eps": -1.0}, "eps"),
    ({"betas": (0.9, 1.0)}, "betas"),
])
def test_reference_rejects_invalid_group_settings(options: dict[str, Any], error: str) -> None:
    parameter = nn.Parameter(torch.ones(2))
    with pytest.raises(ValueError, match=error):
        ReferenceAdam([{"params": [parameter], **options}])


@pytest.mark.parametrize(("name", "optimizer_type"), [
    ("sgd", torch.optim.SGD),
    ("adam", torch.optim.Adam),
    ("adamw", torch.optim.AdamW),
])
def test_trainer_uses_pytorch_optimizer(
    name: Literal["sgd", "adam", "adamw"], optimizer_type: type[Optimizer]
) -> None:
    config = TrainingConfig(max_steps=5, optimizer=name, learning_rate=0.003, weight_decay=0.05)
    optimizer = build_optimizer([nn.Parameter(torch.ones(2))], config)
    assert type(optimizer) is optimizer_type
    assert optimizer.param_groups[0]["lr"] == config.learning_rate
    assert optimizer.param_groups[0]["weight_decay"] == config.weight_decay
