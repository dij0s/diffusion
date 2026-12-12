from collections.abc import Callable
from typing import Any, Literal

import numpy as np
import torch as T
from torch import Tensor, nn
from torch.utils.data import DataLoader

import wandb
from diffusion.helpers.loss import DenoisingLoss


def sample_sigma(
    n: int,
    loc: float = -1.2,
    scale: float = 1.2,
    sigma_min: float = 2e-3,
    sigma_max: float = 80,
    generator: T.Generator | None = None
) -> Tensor:
    """Sample sigma within a log-normal distribution.

    Args:
        n (int): The output Tensor size.
        loc (float): The underlying Gaussian's distribution mean. Defaults to -1.2.
        scale (float): The underlying Gaussian's distribution standard deviation. Defaults to 1.2.
        sigma_min (float): The lower bound to which a sampled sigma is clipped. Defaults to 0.002.
        sigma_max (float): The upper bound to which a sampled sigma is clipped. Defaults to 80.
        generator (Generator): The random number generator. Defaults to None.

    Returns:
        Tensor: A Tensor of sampled sigmas.
    """

    return ((T.randn(n, generator=generator) * scale + loc)
        .exp()
        .clip(sigma_min, sigma_max))

def train_model(
    model: nn.Module,
    optimizer: T.optim.Optimizer,
    train_loader: DataLoader,  # pyright: ignore[reportMissingTypeArgument]
    valid_loader: DataLoader,  # pyright: ignore[reportMissingTypeArgument]
    sigma_data: Tensor,
    nb_epochs: int,
    run: wandb.Run,
    optimizer_kwargs: dict[str, Any] = {},  # pyright: ignore[reportExplicitAny]
    valid_loss_every: int = 100,
    on_epoch_end: Callable[[int, nn.Module], None] | None = None,
    device: Literal["gpu", "cpu"] = "cpu",
    **kwargs: dict[str, Any]
) -> nn.Module:
    """Train a model.

    Args:
        model (nn.Module): The model to train.
        optimizer (torch.optim.Optimizer): The optimizer to train the model with.
        train_loader (DataLoader): The train DataLoader.
        valid_loader (DataLoader): The validation DataLoader.
        sigma_data (Tensor): The standard deviation of the data distribution.
        nb_epochs (int): The number of epochs to train the model for.
        run (wandb.Run): The wandb-associated experiment run.
        optimizer_kwargs (dict[str, Any]): The optimizer parameters.
        valid_loss_every (int): The interval at which the validation loss should be computed, and logged. Defaults to 100.
        on_epoch_end (Callable[[int, nn.Module], None] | None): A hook called at the end of every epoch, after the losses are logged, with the epoch index and the model. Defaults to None.
        device (Literal["gpu", "cpu"]): The device on which to perform Tensor operations. Defaults to "cpu".

    Returns:
        nn.Module: The trained model.

    Raises:
        Exception: If loss is NaN.
    """
    model = model.to(device)

    criterion: DenoisingLoss = DenoisingLoss(sigma_data).to(device)
    opt: T.optim.Optimizer = optimizer(model.parameters(), **optimizer_kwargs)  # pyright: ignore[reportCallIssue]

    for e in range(nb_epochs):
        loss_train: float = 0.0
        grad_norm_sum: Tensor = T.zeros((), device=device)
        grad_norm_max: Tensor = T.zeros((), device=device)
        compute_valid_loss: bool = (e % valid_loss_every == 0) or (e == nb_epochs - 1)

        # sample a batch of images
        for y, labels in iter(train_loader):
            y = y.to(device)
            labels = labels.to(device)

            # drop labels according
            # to provided probability
            # if we train cfg model
            if model.num_classes is not None:
                p_uncond: Tensor | None = kwargs.get("p_uncond")  # pyright: ignore[reportAssignmentType]
                if p_uncond is not None:
                    drop: Tensor = T.rand(labels.shape[0], device=device) < p_uncond
                    labels = T.where(drop, T.full_like(labels, model.null_label), labels)  # pyright: ignore[reportArgumentType]

            # sample noise levels
            # and unsqueeze dimensions
            sigmas: Tensor = sample_sigma(n=y.shape[0]).to(device)
            sigmas = sigmas[:, None, None, None]
            # sample gaussian noise
            epsilons: Tensor = T.randn_like(y) * sigmas
            # degrade image
            x: Tensor = T.add(y, epsilons)

            # compute loss and
            # make backward pass
            loss: Tensor = criterion(
                model=model,
                x=x,
                sigma=sigmas,
                y=y,
                labels=labels
            )
            batch_loss: float = loss.item()
            if np.isnan(batch_loss):
                raise Exception(f"Loss at step {e} is nan.")  # noqa: TRY002
            loss_train += batch_loss

            model.zero_grad()
            loss.backward()

            # monitor L2 norm
            # of gradients
            grad_norm: Tensor = T.nn.utils.clip_grad_norm_(model.parameters(), max_norm=float("inf"))
            grad_norm_sum += grad_norm
            grad_norm_max = T.maximum(grad_norm_max, grad_norm)

            opt.step()

        # compute average train
        # loss across batches
        average_loss_train: float = loss_train / len(train_loader)
        run.log(
            {
                "train/loss": average_loss_train,
                "train/grad_norm_mean": grad_norm_sum.item() / len(train_loader),
                "train/grad_norm_max": grad_norm_max.item(),
            },
            step=e+1
        )

        # compute validation loss
        if compute_valid_loss:
            print(f"% computing valid loss@{e}")
            loss_valid: float = 0.0
            n_seen: int = 0
            # fix sigmas and noise
            # at every evaluation
            g: T.Generator = T.Generator().manual_seed(0)

            # avoid batch norm stats
            # updated on valid data
            _ = model.eval()
            with T.no_grad():
                for y_valid, labels_valid in iter(valid_loader):
                    batch_size: int = y_valid.shape[0]
                    y_valid = y_valid.to(device)
                    labels_valid = labels_valid.to(device)

                    sigmas_valid: Tensor = sample_sigma(n=batch_size, generator=g).to(device)
                    sigmas_valid = sigmas_valid[:, None, None, None]
                    # sample gaussian noise
                    epsilons_valid: Tensor = T.randn(y_valid.shape, generator=g).to(device) * sigmas_valid
                    # degrade image
                    x_valid: Tensor = T.add(y_valid, epsilons_valid)

                    # compute loss and
                    # make backward pass
                    loss_valid += criterion(  # pyright: ignore[reportAny]
                        model=model,
                        x=x_valid,
                        sigma=sigmas_valid,
                        y=y_valid,
                        labels=labels_valid
                    ).item() * batch_size
                    n_seen += batch_size

            # log average loss
            # on valid subset
            average_loss_valid: float = loss_valid / n_seen
            run.log({"valid/loss": average_loss_valid}, step=e+1)

            if on_epoch_end is not None:
                on_epoch_end(e, model)

            # ensure model is
            # in training mode
            _ = model.train()

    return model
