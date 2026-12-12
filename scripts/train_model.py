import argparse
from pathlib import Path

import torch as T
import yaml

import wandb
from diffusion.helpers.data import load_dataset_and_make_dataloaders
from diffusion.helpers.fid import compute_fid
from diffusion.helpers.preview import make_preview_hook
from diffusion.models import build_model
from diffusion.pipeline.sampling import build_sigma_schedule
from diffusion.pipeline.training import train_model


def main(run: wandb.Run, config: dict[str, dict[str, str] | str]):
    """Train and evaluate diffusion model.

    Args:
        run (wandb.Run): The wandb-associated experiment run.
        config (dict[str, dict[str, str] | str]): The configuration of the experiment.
    """
    dataloaders, info = load_dataset_and_make_dataloaders(
        dataset_name="FashionMNIST",
        root_dir="data",
        batch_size=config["batch_size"],  # pyright: ignore[reportArgumentType]
        num_workers=4,
        pin_memory=True
    )
    print(f"% dataset information {info}")

    device: str = "cuda" if T.cuda.is_available() else "cpu"

    model_config: dict[str, str] = dict(config["model"])  # pyright: ignore[reportCallIssue, reportAssignmentType, reportArgumentType]
    model = build_model(model_config.pop("name"), image_channels=info.image_channels, num_classes=info.num_classes, **model_config)

    # log optimizer
    optimizer: T.optim.Optimizer = T.optim.AdamW  # pyright: ignore[reportAssignmentType]
    run.config.update({"optimizer": optimizer.__name__}, allow_val_change=False)  # pyright: ignore[reportUnknownMemberType, reportAttributeAccessIssue]

    # log model architecture
    # and number of parameters
    rows: list[list[str]] = [  # pyright: ignore[reportAssignmentType]
        [name, type(m).__name__, sum(p.numel() for p in m.parameters(recurse=False)), repr(m)]
        for name, m in model.named_modules()
        if not any(m.children())
    ]
    run.log({"architecture": wandb.Table(columns=["layer", "type", "params", "repr"], data=rows)})

    n_params: int = sum(p.numel() for p in model.parameters())
    run.summary["model/n_params"] = n_params

    # create preview
    # sampling hook
    n_samples: int = 8
    guidance: float = config.get("guidance", 0.0)  # pyright: ignore[reportAssignmentType]
    x_preview: T.Tensor = T.randn(
        n_samples, info.image_channels, info.image_size, info.image_size,
        generator=T.Generator().manual_seed(0),
    ) * build_sigma_schedule(2)[0].item()
    on_epoch_end_hook = make_preview_hook(
        run=run,
        sigma_data=info.sigma_data,
        x_init=x_preview,
        nb_epochs=config["nb_epochs"],  # pyright: ignore[reportArgumentType]
        every=max(config["nb_epochs"] // 10, 1),  # pyright: ignore[reportUnknownArgumentType, reportOperatorIssue]
        device=device,  # pyright: ignore[reportArgumentType]
        guidance=guidance
    )

    print(f"% training on device '{device}'")
    model = train_model(
        model=model,
        optimizer=optimizer,
        train_loader=dataloaders.train,
        valid_loader=dataloaders.valid,
        sigma_data=info.sigma_data,
        nb_epochs=config["nb_epochs"],  # pyright: ignore[reportArgumentType]
        run=run,
        optimizer_kwargs={"lr": float(config["eta"])},  # pyright: ignore[reportArgumentType]
        valid_loss_every=max(config["nb_epochs"] // 10, 1),  # pyright: ignore[reportOperatorIssue, reportUnknownArgumentType]
        on_epoch_end=on_epoch_end_hook,
        device=device,  # pyright: ignore[reportArgumentType]
        p_uncond=config.get("p_uncond", None)  # pyright: ignore[reportArgumentType]
    )

    # compute fid on both
    # training and valid
    # distribution such
    # that score is compared
    # against floor
    fid_n_samples: int = 10000
    print(f"% computing fid on {fid_n_samples} samples")
    fid_score_train = compute_fid(
        model=model,
        sigma_data=info.sigma_data,
        loader=dataloaders.train,
        image_channels=info.image_channels,
        image_size=info.image_size,
        n_samples=fid_n_samples,
        guidance=guidance,
        device=device,  # pyright: ignore[reportArgumentType]
    )
    fid_score_valid = compute_fid(
        model=model,
        sigma_data=info.sigma_data,
        loader=dataloaders.valid,
        image_channels=info.image_channels,
        image_size=info.image_size,
        n_samples=fid_n_samples,
        guidance=guidance,
        device=device,  # pyright: ignore[reportArgumentType]
    )
    run.log({"fid/train": fid_score_train})
    run.log({"fid/valid": fid_score_valid})


    print("% serializing model")
    checkpoint_filepath: str = f"checkpoints/{run.id}.pt"
    T.save(model.state_dict(), checkpoint_filepath)
    checkpoint_artifact: wandb.Artifact = wandb.Artifact(
        name="checkpoint",
        type="model"
    )
    _ = checkpoint_artifact.add_file(checkpoint_filepath, name=f"{run.id}.pt")
    _ = wandb.log_artifact(checkpoint_artifact)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    _ = parser.add_argument("yaml_configuration_filepath")
    _ = parser.add_argument("--log", action="store_true")
    args = parser.parse_args()

    config: dict[str, dict[str, str] | str] | None = yaml.safe_load(  # pyright: ignore[reportAny]
        Path(args.yaml_configuration_filepath)  # pyright: ignore[reportAny]
            .read_text(encoding="utf-8")
    )
    if config is None:
        raise Exception(f"Configuration file at {args.yaml_configuration_filepath} can not be opened.")  # noqa: TRY002  # pyright: ignore[reportAny]

    _ = wandb.login()
    with wandb.init(
        entity="osd1-garden", project="diffusion",
        config=config,
        tags=[config["model"]["name"]],  # pyright: ignore[reportArgumentType]
        mode="online" if args.log else "offline",  # pyright: ignore[reportAny]
        settings=wandb.Settings(x_disable_stats=True)
    ) as run:
        main(run, config)

        run.finish()
