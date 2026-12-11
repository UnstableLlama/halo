"""One optimizer step's rank-synced gradient against a one-rank reference: the batches and adapters that step read are
recorded on every rank, then one rank runs every rank's batch on those adapters with no collective on the path."""

import torch
from torch.distributed.tensor import DTensor
from transformers import TrainerCallback

from halo.trainers.sft import DistributedSFTTrainer
from tests.common.rank_log import log
from tests.common.training_checks import step_losses


def _whole(tensor: torch.Tensor) -> torch.Tensor:
    """A detached copy of ``tensor``, an FSDP2 shard gathered first. Collective on a shard."""
    if isinstance(tensor, DTensor):
        tensor = tensor.full_tensor()
    return tensor.detach().clone()


class RecordingSFTTrainer(DistributedSFTTrainer):
    """Keeps the batch and token count each step in ``recorded_steps`` computed its loss on."""

    recorded_steps: tuple[int, ...] = ()

    def __init__(self, *args, **kwargs):
        self.recorded: dict[int, dict] = {}
        super().__init__(*args, **kwargs)

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        step = self.state.global_step
        if step in self.recorded_steps:
            self.recorded[step] = {
                "inputs": {k: v.detach().cpu() if torch.is_tensor(v) else v for k, v in inputs.items()},
                "num_items": None if num_items_in_batch is None else int(num_items_in_batch),
            }
        return super().compute_loss(
            model, inputs, return_outputs=return_outputs, num_items_in_batch=num_items_in_batch
        )


class ReferenceStep(TrainerCallback):
    """The adapters step ``step`` read, and the gradients the optimizer stepped with, each as a whole tensor: at
    ``on_optimizer_step`` every rank sync has run and no ``zero_grad`` has. Collective under FSDP2."""

    def __init__(self, model, step: int):
        self.model = model
        self.step = step
        self.before: dict[str, torch.Tensor] = {}
        self.synced: dict[str, torch.Tensor] = {}

    def _trainable(self):
        return ((name, param) for name, param in self.model.named_parameters() if param.requires_grad)

    def on_pre_optimizer_step(self, args, state, control, **kwargs):
        if state.global_step == self.step:
            self.before = {name: _whole(param) for name, param in self._trainable()}

    def on_optimizer_step(self, args, state, control, **kwargs):
        if state.global_step == self.step:
            self.synced = {name: _whole(param.grad) for name, param in self._trainable()}


def one_rank_loss(trainer, model, recorded: dict) -> torch.Tensor:
    """The forward the trainer's loss runs, as one rank. The token count is the trainer's, which under
    ``average_tokens_across_devices`` counts every rank's batch."""
    device = next(model.parameters()).device
    inputs = {k: v.to(device) if torch.is_tensor(v) else v for k, v in recorded["inputs"].items()}
    inputs["use_cache"] = False
    if trainer.aux_loss_enabled:
        inputs["output_router_logits"] = True
    if trainer.model_accepts_loss_kwargs and recorded["num_items"] is not None:
        inputs["num_items_in_batch"] = torch.tensor(recorded["num_items"], device=device)
    with trainer.compute_loss_context_manager():
        return model(**inputs).loss


def rank_loss_weight(trainer, recorded: dict, world_size: int) -> float:
    """What each rank's plain loss weighs in the averaged gradient: a loss normalized over every rank's tokens is scaled
    up by the world size before the average, so the sync leaves their plain sum; else the sync's average stays."""
    normalized_globally = (
        trainer.args.average_tokens_across_devices
        and trainer.model_accepts_loss_kwargs
        and recorded["num_items"] is not None
    )
    return 1.0 if normalized_globally else 1.0 / world_size


def _relative_gaps(actual: dict[str, torch.Tensor], reference: dict[str, torch.Tensor]) -> dict[str, float]:
    return {
        name: ((actual[name].float() - grad.float()).norm() / grad.float().norm().clamp_min(1e-30)).item()
        for name, grad in reference.items()
    }


def _relative_gap(actual: dict[str, torch.Tensor], reference: dict[str, torch.Tensor]) -> float:
    return max(_relative_gaps(actual, reference).values())


def one_rank_reference(trainer, model, step: ReferenceStep, batches: list[dict]) -> dict[str, float]:
    """One rank only: the gradient of every rank's batch on the adapters ``step`` read, taken on ``model``, whose
    trainable parameters carry the trained model's names and whose forward runs no collective. Returns the reference
    and logged losses and the largest relative gap, per adapter tensor, of the synced gradient and of the first
    batch's own gradient to the reference."""
    world_size = len(batches)
    trainable = {name: param for name, param in model.named_parameters() if param.requires_grad}
    with torch.no_grad():
        for name, param in trainable.items():
            param.copy_(step.before[name])
    model.zero_grad()
    model.train()
    weight = rank_loss_weight(trainer, batches[0], world_size)
    losses, own = [], {}
    for index, batch in enumerate(batches):
        loss = one_rank_loss(trainer, model, batch) * weight
        loss.backward()
        losses.append(loss.item())
        if index == 0:
            # The size the first rank's gradient holds before the sync averages it with its peers'.
            own = {name: param.grad.detach().clone() * world_size for name, param in trainable.items()}
    reference = {name: param.grad.detach().clone() for name, param in trainable.items()}
    for name, gap in sorted(_relative_gaps(step.synced, reference).items(), key=lambda item: -item[1]):
        log(f"    {gap:.2e}  |ref| {reference[name].float().norm():.3e}  {tuple(reference[name].shape)}  {name}")
    logged = [e["loss"] for e in trainer.state.log_history if e.get("step") == step.step + 1 and "loss" in e]
    return {
        "reference_loss": sum(losses),
        "logged_loss": logged[0] if logged else float("nan"),
        "synced_vs_reference": _relative_gap(step.synced, reference),
        "own_vs_reference": _relative_gap(own, reference),
        "first_step_logged_loss": step_losses(trainer)[0],
    }
