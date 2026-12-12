from collections.abc import Callable
from typing import Literal

import torch as T
from PIL import Image
from torch import Tensor, nn
from torchvision.utils import make_grid

import wandb
from diffusion.pipeline.sampling import (
    build_sigma_schedule,
    euler_sample,
    heun_sample,
    sample_model,
)


def preview_samples(
    model: nn.Module,
    sigma_data: Tensor,
    x_init: Tensor,
    device: Literal["gpu", "cpu"] = "cpu",
    heun_steps: int = 10,
    guidance: float = 0.0,
) -> Image.Image:
    """Sample a fixed noise batch with both solvers, at equal NFE, as one grid.

    Args:
        model (nn.Module): The model to sample.
        sigma_data (Tensor): The standard deviation of the data distribution.
        x_init (Tensor): The fixed initial noise, already scaled by sigma_max.
        device (Literal["gpu", "cpu"]): The device on which to perform Tensor operations. Defaults to cpu.
        heun_steps (int): The number of Heun steps. Euler gets 2 * heun_steps - 1 steps, for the same NFE. Defaults to 10.
        guidance (float): The guidance parameter `w`, as propoosed in the original paper. Defaults to 0.0 (unconditional).

    Returns:
        Image.Image: A grid with one row per solver (Euler on top, Heun below), one column per noise.
    """
    was_training: bool = model.training

    rows: list[Tensor] = []
    for step_fn, steps in ((euler_sample, 2 * heun_steps - 1), (heun_sample, heun_steps)):
        samples: Tensor = sample_model(
            model=model,
            sigma_data=sigma_data,
            n_samples=x_init.shape[0],
            image_channels=x_init.shape[1],
            image_size=x_init.shape[2],
            step_fn=step_fn,
            denoising_steps=steps,
            x_init=x_init,
            guidance=guidance,
            device=device,
        )
        rows.append(samples.clamp(-1, 1).add(1).div(2).mul(255).byte().cpu())

    # revert back to
    # training if it
    # was originally
    # so
    _ = model.train(was_training)

    grid: Tensor = make_grid(T.cat(rows), nrow=x_init.shape[0])
    return Image.fromarray(grid.permute(1, 2, 0).numpy())

def make_preview_hook(
    run: wandb.Run,
    sigma_data: T.Tensor,
    x_init: T.Tensor,
    nb_epochs: int,
    every: int,
    device: Literal["gpu", "cpu"] = "cpu",
    heun_steps: int = 10,
    guidance: float = 0.0,
) -> Callable[[int, T.nn.Module], None]:
    """Build a hook logging fixed-noise samples of both solvers, at equal NFE.

    Args:
        run (wandb.Run): The wandb-associated experiment run.
        sigma_data (Tensor): The standard deviation of the data distribution.
        x_init (Tensor): The fixed initial noise, already scaled by sigma_max.
        nb_epochs (int): The total number of epochs, to always preview the last one.
        every (int): The epoch interval at which samples are generated.
        device (Literal["gpu", "cpu"]): The device on which to perform Tensor operations. Defaults to cpu.
        heun_steps (int): The number of Heun steps. Euler gets 2 * heun_steps - 1. Defaults to 10.
        guidance (float): The guidance parameter `w`, as propoosed in the original paper. Defaults to 0.0 (unconditional).

    Returns:
        Callable[[int, nn.Module], None]: The hook to pass to the training loop.
    """
    nfe: int = 2 * heun_steps - 1

    def hook(epoch: int, model: T.nn.Module) -> None:
        if epoch % every != 0 and epoch != nb_epochs - 1:
            return

        print(f"% generating {x_init.shape[0]} samples")
        image: Image.Image = preview_samples(model, sigma_data, x_init, device, heun_steps, guidance)
        run.log(
            {"preview/euler_vs_heun": wandb.Image(image, caption=f"top: Euler, bottom: Heun, {nfe} NFE each")},
            step=epoch + 1,
        )

    return hook
