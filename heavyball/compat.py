"""Version-sensitive AMP protocol access, isolated from optimizer mathematics."""

import sys
from inspect import unwrap

import torch


def checkpoint_contexts():
    """Torch 2.13 checkpoints have no public forward-context hook.

    Match the actual implementation's code object, never user frame names or
    input storage: one checkpoint can execute several model forwards.
    """
    from torch.utils.checkpoint import CheckpointFunction, checkpoint

    frame = sys._getframe(1)
    try:
        contexts = []
        while frame is not None:
            if frame.f_code is CheckpointFunction.forward.__code__:
                contexts.append((frame.f_locals["ctx"], "run_function"))
            elif frame.f_code is unwrap(checkpoint).__code__ and not frame.f_locals["use_reentrant"]:
                generator = frame.f_locals["gen"].gi_frame
                if generator is not None and "new_frame" in generator.f_locals:
                    contexts.append((generator.f_locals["new_frame"], "recompute_fn"))
            frame = frame.f_back
        return contexts
    finally:
        del frame


def backward_identity():
    return torch._C._current_graph_task_id()


def record_amp_result(optimizer, scaler, found_inf):
    if scaler is not None and scaler.is_enabled():
        # The completed phase may reject beyond the scaler's original shard group.
        scaler._per_optimizer_states[id(optimizer)]["found_inf_per_device"] = {found_inf.device: found_inf}


def amp_inputs(optimizer, scaler, device):
    one = torch.ones((), device=device)
    zero = torch.zeros((), device=device)
    if scaler is None or not scaler.is_enabled():
        return one, one, (zero,)

    # The scaler-aware handshake retains the original observation scale even
    # after an explicit unscale_(optimizer). The attribute-only handshake loses it.
    from torch.amp.grad_scaler import OptState

    state = scaler._per_optimizer_states[id(optimizer)]
    if state["stage"] == OptState.READY:
        scaler._check_inf_per_device(optimizer)
    scale = scaler._get_scale_async()
    return (one if state["stage"] == OptState.UNSCALED else scale,
            scale, tuple(state["found_inf_per_device"].values()))
