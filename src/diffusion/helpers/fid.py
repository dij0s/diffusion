from collections.abc import Callable
from typing import Literal

import torch as T
from torch import Tensor, nn
from torch.utils.data import DataLoader
from torchmetrics.image.fid import FrechetInceptionDistance

from diffusion.pipeline.sampling import build_sigma_schedule, euler_sample, sample_model


def to_uint8_rgb(x: Tensor) -> Tensor:
    """Reshape and rescale an image into uint8 RGB.

    Args:
        x (Tensor): The input image of shape (B, C, H, W), and value range [-1,1].

    Returns:
        Tensor: The output image of shape (B, 3, H, W), and value range [0,255].
    """
    x = x.clamp(-1, 1).add(1).div(2).mul(255).round().to(T.uint8)
    return x.repeat(1, 3, 1, 1) if x.shape[1] == 1 else x


@T.no_grad()
def compute_fid(
    model: nn.Module,
    sigma_data: Tensor,
    loader: DataLoader,  # pyright: ignore[reportMissingTypeArgument]
    image_channels: int,
    image_size: int,
    n_samples: int = 2048,
    batch_size: int = 64,
    step_fn: Callable[[Tensor, Callable[[Tensor, Tensor | int], Tensor], tuple[Tensor, Tensor]], Tensor] = euler_sample,
    denoising_steps: int = 50,
    guidance: float = 0.0,
    seed: int | None = 0,
    device: Literal["gpu", "cpu"] = "cpu",
) -> float:
    """Compute the FID between generated and real images.

    Args:
        model (nn.Module): The model to sample images from.
        sigma_data (Tensor): The standard deviation of the data distribution.
        loader (DataLoader): The DataLoader yielding real images to compare against.
        image_channels (int): The number of channels of the generated images.
        image_size (int): The height and width of the generated images.
        n_samples (int): The number of real and generated images used to estimate the statistics. Defaults to 2048.
        batch_size (int): The number of images generated at once. Defaults to 64.
        step_fn (Callable[[Tensor, Callable[[Tensor, Tensor | int], Tensor], tuple[Tensor, Tensor]], Tensor]): The denoising step function. Defaults to Euler's method.
        denoising_steps (int): The number of denoising steps. Defaults to 50.
        guidance (float): The guidance parameter `w`, as propoosed in the original paper. Defaults to 0.0 (unconditional).
        seed (int | None): The initial noise seed, so that scores only differ through the model. Defaults to 0.
        device (Literal["gpu", "cpu"]): The device on which to perform Tensor operations. Defaults to "cpu".

    Returns:
        float: The FID, lower is better.

    Raises:
        ValueError: If guidance is requested for an unconditional model.
    """
    num_classes: int | None = getattr(model, "num_classes", None)
    if guidance != 0.0 and num_classes is None:
        raise ValueError("Guidance requires a class-conditional model.")

    was_training: bool = model.training
    fid: FrechetInceptionDistance = FrechetInceptionDistance(feature=2048).to(device)

    # compute statistics on
    # real sample, clipped
    # to n_samples
    seen: int = 0
    for y, _ in loader:
        y = y[: n_samples - seen]  # pyright: ignore[reportAny]
        fid.update(to_uint8_rgb(y.to(device)), real=True)  # pyright: ignore[reportAny]
        seen += y.shape[0]  # pyright: ignore[reportAny]
        if seen >= n_samples:
            break

    # cycle classes for
    # generated samples
    # as to make sure
    # class distribution
    # is balanced
    g: T.Generator | None = T.Generator().manual_seed(seed) if seed is not None else None
    sigma_max: float = build_sigma_schedule(2)[0].item()

    generated: int = 0
    while generated < n_samples:
        b: int = min(batch_size, n_samples - generated)
        x_init: Tensor = T.randn(b, image_channels, image_size, image_size, generator=g) * sigma_max
        labels: Tensor | None = (
            ((T.arange(b) + generated) % num_classes).to(device)
            if num_classes is not None else None
        )
        x: Tensor = sample_model(
            model=model,
            sigma_data=sigma_data,
            n_samples=b,
            image_channels=image_channels,
            image_size=image_size,
            step_fn=step_fn,
            denoising_steps=denoising_steps,
            x_init=x_init,
            labels=labels,
            guidance=guidance,
            device=device,
        )
        fid.update(to_uint8_rgb(x), real=False)
        generated += b

    _ = model.train(was_training)
    return float(fid.compute())
