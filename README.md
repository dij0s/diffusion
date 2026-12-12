# Image generation with a diffusion model (FashionMNIST)

A diffusion model built from scratch, following the design of Karras et al.,
*Elucidating the Design Space of Diffusion-Based Generative Models* (EDM, NeurIPS 2022).
It is trained on FashionMNIST (32x32) and extended with class conditioning and
classifier-free guidance.

**Results and all experiment logs (public W&B project):**
<https://forge.coreweave.com/wandb/osd1-garden/diffusion?nw=nwuserosd1>

**Branches.** `main` holds the final code and is the one to review. The other branches
(`dev` and the `feat/*` branches) are side branches used during development for specific topics.

## Where to start reading

The pipeline starts in `scripts/train_model.py`, driven by a YAML configuration file:

```
config.yaml ──► scripts/train_model.py
                  1. load data                       helpers/data.py
                  2. build the model (model.name)    models/
                  3. train_model(...)                pipeline/training.py
                       per step:  sample a noise level sigma, noise the image,
                                  run the network through DenoisingLoss
                                  (preconditioning)       helpers/loss.py
                       per epoch: validation loss, gradient norm,
                                  fixed-noise sample previews -> W&B
                  4. sample_model(...)               pipeline/sampling.py
                       Euler / Heun step functions, optional classifier-free guidance
                  5. compute_fid(...)                helpers/fid.py
                  6. log metrics, images and the architecture to W&B; save a checkpoint
```

Suggested reading order: `scripts/train_model.py` (the whole flow in one file), then
`helpers/loss.py` (preconditioning and loss), `models/` (architecture),
`pipeline/training.py`, `pipeline/sampling.py`, and finally `helpers/fid.py`.

## Architecture

The network `F` is a residual convolutional network. The denoiser follows the
parametrization `D(x, sigma) = c_skip * x + c_out * F(c_in * x, c_noise, label)`.

```
noisy image x ─(x c_in)─► conv_in ─► [ residual block ] x num_blocks ─► conv_out ─► F
                                          ▲
sigma ─► c_noise ─► random Fourier features ─┐
class label ─► embedding (extra "null" label) ┴─ sum ─► cond ──► every block
```

- **Conditioning.** Each residual block contains two *conditional BatchNorm* layers:
  `BatchNorm2d(affine=False)`, followed by `(1 + a) * x + b`, where `(a, b)` is a learned
  linear map of `cond`. The scale is parametrized as `1 + a` so that each layer starts close
  to a plain batch norm. The second convolution of every block and `conv_out` are
  zero-initialized, so the network starts as the identity.
- **Class conditioning and guidance.** The class embedding has one extra row, the "null"
  label. During training, labels are replaced by the null label with probability `p_uncond`, so
  that one network learns both the conditional and the unconditional denoiser. At sampling time,
  classifier-free guidance uses `D = (1 + w) * D_cond - w * D_uncond` (`w = 0` is plain
  conditional sampling). Guidance on the denoiser is equivalent to guidance on the score.
- **Samplers.** Euler and Heun (second order) step functions share one interface and use the
  Karras sigma schedule (rho = 7). Heun costs 2N - 1 network evaluations for N steps, so
  comparisons between the two are made at equal evaluations.

## Configuration

Everything is configured through a YAML file, for example:

```yaml
model:
  name: cfg              # which architecture to build
  nb_channels: 20        # width of the residual network
  num_blocks: 20         # number of residual blocks
  cond_channels: 20      # size of the conditioning embedding

batch_size: 64
nb_epochs: 50
eta: 1e-4                # learning rate

p_uncond: 0.15           # probability of dropping the label during training
guidance: 1.0            # classifier-free guidance weight w used when sampling
```

The configuration is logged with every W&B run.

## Approach

The aim of this project was to understand how diffusion models work and to build a correct,
well-structured implementation of one, not to reach the best possible score. Experiments
therefore focused on the components themselves (preconditioning, noise and class conditioning,
samplers, guidance) and on diagnostics that make training observable. No systematic
hyperparameter search was run: the noise-level distribution and the sigma schedule use the
values from the paper, and only a small number of model and training configurations were
trained. Absolute numbers, FID in particular, should be read with that in mind.

## What is implemented

**Following the project guidelines**
- Preconditioning (`c_in`, `c_out`, `c_skip`, `c_noise`), the rescaled denoising loss, the
  log-normal noise-level distribution, and the Karras sigma schedule.
- Euler sampling.
- Noise-conditioned BatchNorm and zero initialization.
- FID evaluation of the generated images.
- Class conditioning and classifier-free guidance.

**Beyond the guidelines**
- Heun sampler, compared with Euler at equal network evaluations.
- Training diagnostics in W&B: gradient norm (mean and max per epoch), full-validation loss
  with fixed noise draws (comparable across epochs), and fixed-noise sample grids during training
  (Euler vs Heun at the same number of evaluations).
- FID computed against both the training and the validation set, with a seeded start noise and balanced classes. The gap between the two indicates how closely the generated distribution follows the training images.
- A Google Colab launcher to train on a remote GPU (see below).

## Results

All results live in the public W&B project, which is the single source of truth:
<https://forge.coreweave.com/wandb/osd1-garden/diffusion?nw=nwuserosd1>
 
Every run logs its configuration, training and validation loss, gradient norms, fixed-noise
sample previews during training (Euler vs Heun at the same number of network evaluations),
the model architecture, the final generated samples, and the FID scores. Nothing is duplicated
in this README.

FID on FashionMNIST uses an ImageNet-trained Inception network on upsampled grayscale images,
so absolute values are not very meaningful. Only comparisons between runs evaluated with
identical settings are.
It is reported against both reference sets, using the same number of real images for each (10'000). Generated samples are expected to score slightly better against the training set, so the validation number is the one to read as generalisation.

## Repository layout

```
config.yaml             an experiment configuration (any YAML file with the same keys works)
scripts/train_model.py  entry point: train, sample, evaluate, log to W&B
scripts/remote_run.py   launcher that runs the pipeline inside a Google Colab session
run.sh                  provisions a Colab GPU and runs the pipeline there (Colab CLI)
src/diffusion/
  helpers/              data loading, loss and preconditioning, FID
  models/               network architectures
  pipeline/             training loop and sampling
checkpoints/            trained models, named by the W&B run id that produced them
notebooks/instructions.py   the original project instructions
```

## Reproducing

Requires Python 3.12+ and [uv](https://docs.astral.sh/uv/).

```bash
uv sync

# .env must define WANDB_API_KEY (and WANDB_BASE_URL for a non-default W&B server)
uv run --env-file .env scripts/train_model.py config.yaml --log
```

Without `--log` the run is logged offline. Datasets are downloaded to `data/` on first use.

**Laptop and Colab runs.** Some runs were done locally, others on a free Colab GPU with
`./run.sh all` (requires the [Colab CLI](https://github.com/googlecolab/google-colab-cli)).
The Colab script uploads the code as an archive instead of using the git repository, so runs
made there show no commit hash in W&B.

## Checkpoints

Trained models are checkpointed in `checkpoints/`. Each file is named after the W&B run that
produced it, and that run holds the configuration and the training curves.

## Notes

- The validation set is a random 50k/10k split of the FashionMNIST training set.
