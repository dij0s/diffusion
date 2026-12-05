import marimo

__generated_with = "0.25.2"
app = marimo.App(app_title="Diffusion playground", auto_download=["html"])


@app.cell
def _():
    import marimo as mo

    return (mo,)


@app.cell
def _():
    from time import perf_counter

    return


@app.cell
def _():
    import torch as T
    from torch import nn
    from torch import Tensor

    return T, Tensor, nn


@app.cell
def _():
    from PIL import Image
    from torchvision.utils import make_grid

    return Image, make_grid


@app.cell
def _():
    import anywidget
    import traitlets

    return anywidget, traitlets


@app.cell
def _():
    from diffusion.helpers.data import load_dataset_and_make_dataloaders
    from diffusion.models import NoiseConditionedUNet
    from diffusion.pipeline.sampling import (
        sample_model,
        build_sigma_schedule,
        euler_sample,
        heun_sample,
    )
    from diffusion.helpers.loss import c_in, c_noise, c_out, c_skip

    return (
        NoiseConditionedUNet,
        build_sigma_schedule,
        c_in,
        c_noise,
        c_out,
        c_skip,
        euler_sample,
        heun_sample,
        load_dataset_and_make_dataloaders,
        sample_model,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Diffusion playground

    This notebook allows for a deeper understanding of diffusion models, produced in the context of this project.
    """)
    return


@app.cell
def _(T, load_dataset_and_make_dataloaders):
    device: str = "cuda" if T.cuda.is_available() else "cpu"
    dataloaders, info = load_dataset_and_make_dataloaders(
        dataset_name="FashionMNIST",
        root_dir="data",
        batch_size=32,
        num_workers=4,
        pin_memory=device == "cuda",
    )
    return dataloaders, device, info


@app.cell(hide_code=True)
def _(NoiseConditionedUNet, T, info, nn):
    def load_model(filepath: str) -> nn.Module:
        """Load model from checkpoint filepath, in inference mode."""

        model: nn.Module = NoiseConditionedUNet(
            image_channels=info.image_channels, nb_channels=12, num_blocks=12, cond_channels=20
        )
        model.load_state_dict(T.load(filepath, weights_only=True))
        print(f"% loaded model parameters at {filepath}")
        print(model)
        _ = model.eval()

        return model

    return (load_model,)


@app.cell(hide_code=True)
def _(mo):
    get_model, set_model = mo.state(None)
    return get_model, set_model


@app.cell(hide_code=True)
def _(load_model, mo, set_model):
    mo.ui.file_browser(
        initial_path="checkpoints",
        multiple=False,
        label="Select model checkpoint.",
        on_change=lambda metadata: set_model(load_model(metadata[0].path)),
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Now that the model parameters are loaded, we can play around!
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    get_step, set_step = mo.state(0)
    return get_step, set_step


@app.cell(hide_code=True)
def _(mo):
    n_steps = mo.ui.number(10, 100, 10, value=20, label="Number of sampling steps")
    seed = mo.ui.number(0, 10_000, value=42, label="Seed number")
    mo.hstack([n_steps, seed])
    return n_steps, seed


@app.cell(hide_code=True)
def _(
    T,
    Tensor,
    build_sigma_schedule,
    device: str,
    euler_sample,
    get_model,
    heun_sample,
    info,
    mo,
    n_steps,
    sample_model,
    seed,
    set_step,
):
    _model = get_model()
    mo.stop(_model is None, mo.md("Must load a checkpoint first."))

    _sigmas: Tensor = build_sigma_schedule(n_steps.value)
    _g: T.Generator = T.Generator().manual_seed(seed.value)
    _x_init: Tensor = (
        T.randn(5, info.image_channels, info.image_size, info.image_size, generator=_g)
        * _sigmas[0]
    )

    _common = dict(
        model=_model,
        sigma_data=info.sigma_data,
        n_samples=5,
        image_channels=info.image_channels,
        image_size=info.image_size,
        denoising_steps=n_steps.value,
        x_init=_x_init,
        return_trajectory=True,
        device=device,
    )
    _, traj_euler = sample_model(step_fn=euler_sample, **_common)
    _, traj_heun = sample_model(step_fn=heun_sample, **_common)
    sigmas = _sigmas
    set_step(0)
    return sigmas, traj_euler, traj_heun


@app.cell(hide_code=True)
def _(mo, n_steps, set_step):
    next_btn: mo.ui.button = mo.ui.button(
        label="Next", on_click=lambda _: set_step(lambda s: min(s + 1, n_steps.value))
    )
    prev_btn: mo.ui.button = mo.ui.button(
        label="Previous", on_click=lambda _: set_step(lambda s: max(s - 1, 0))
    )
    reset_btn: mo.ui.button = mo.ui.button(label="Reset", on_click=lambda _: set_step(0))
    return next_btn, prev_btn, reset_btn


@app.cell(hide_code=True)
def _(
    Image,
    T,
    get_step,
    make_grid,
    mo,
    n_steps,
    next_btn: "mo.ui.button",
    prev_btn: "mo.ui.button",
    reset_btn: "mo.ui.button",
    sigmas,
    traj_euler,
    traj_heun,
):
    def to_image(x: T.Tensor) -> Image.Image:
        x = x.clamp(-1, 1).add(1).div(2).mul(255).byte().cpu()
        return Image.fromarray(make_grid(x, nrow=x.shape[0]).permute(1, 2, 0).numpy())

    _n = n_steps.value
    _step = min(get_step(), _n)
    _sigma = sigmas[_step].item() if _step < _n else 0.0
    _nfe_heun = max(2 * _step - (1 if _step == _n else 0), 0)

    mo.vstack(
        [
            mo.hstack([prev_btn, next_btn, reset_btn], justify="start"),
            mo.md(f"% step {_step}/{_n}"),
            mo.center(
                mo.vstack(
                    [
                        mo.md(f"% Euler"),
                        mo.image(to_image(traj_euler[_step]), width="80vw"),
                        mo.md(f"% Heun"),
                        mo.image(to_image(traj_heun[_step]), width="80vw"),
                    ]
                )
            ),
        ]
    )
    return


@app.cell
def _():
    return


@app.cell(hide_code=True)
def _(anywidget, traitlets):
    class SketchPad(anywidget.AnyWidget):
        """32x32 drawing pad.

        `pixels` is a flat, row-major list of N*N floats in [0, 1], where 1 means black ink.
        It is synced to Python when the pointer is released (not on every move), so that
        downstream marimo cells do not re-run while a stroke is in progress.
        """

        _esm = """
        function render({ model, el }) {
          const N = model.get("size");
          const SCALE = 8;
          const px = Float32Array.from(model.get("pixels"));
          let radius = 1.5;
          let erasing = false;
          let last = null;

          const wrap = document.createElement("div");
          wrap.className = "sketchpad";

          const canvas = document.createElement("canvas");
          canvas.width = N;
          canvas.height = N;
          canvas.style.width = (N * SCALE) + "px";
          canvas.style.height = (N * SCALE) + "px";
          const ctx = canvas.getContext("2d");
          const img = ctx.createImageData(N, N);

          function paint() {
            for (let i = 0; i < N * N; i++) {
              const v = Math.round(255 * (1 - px[i]));
              img.data[4 * i] = v;
              img.data[4 * i + 1] = v;
              img.data[4 * i + 2] = v;
              img.data[4 * i + 3] = 255;
            }
            ctx.putImageData(img, 0, 0);
          }

          function commit() {
            model.set("pixels", Array.from(px));
            model.save_changes();
          }

          // soft round brush: full ink inside radius - 0.5, one pixel of anti-aliasing
          function stamp(cx, cy) {
            const x0 = Math.max(0, Math.floor(cx - radius - 1));
            const x1 = Math.min(N - 1, Math.ceil(cx + radius + 1));
            const y0 = Math.max(0, Math.floor(cy - radius - 1));
            const y1 = Math.min(N - 1, Math.ceil(cy + radius + 1));
            for (let y = y0; y <= y1; y++) {
              for (let x = x0; x <= x1; x++) {
                const d = Math.hypot(x + 0.5 - cx, y + 0.5 - cy);
                const v = Math.min(1, Math.max(0, radius + 0.5 - d));
                if (v <= 0) continue;
                const i = y * N + x;
                px[i] = erasing ? Math.min(px[i], 1 - v) : Math.max(px[i], v);
              }
            }
          }

          function pos(e) {
            const r = canvas.getBoundingClientRect();
            return [((e.clientX - r.left) / r.width) * N, ((e.clientY - r.top) / r.height) * N];
          }

          // stamp along the segment so fast strokes have no gaps
          function line(a, b) {
            const dist = Math.hypot(b[0] - a[0], b[1] - a[1]);
            const n = Math.max(1, Math.ceil(dist / 0.25));
            for (let k = 1; k <= n; k++) {
              stamp(a[0] + ((b[0] - a[0]) * k) / n, a[1] + ((b[1] - a[1]) * k) / n);
            }
          }

          function end() {
            if (last) {
              last = null;
              commit();
            }
          }

          canvas.addEventListener("pointerdown", (e) => {
            canvas.setPointerCapture(e.pointerId);
            last = pos(e);
            stamp(last[0], last[1]);
            paint();
          });
          canvas.addEventListener("pointermove", (e) => {
            if (!last) return;
            const p = pos(e);
            line(last, p);
            last = p;
            paint();
          });
          canvas.addEventListener("pointerup", end);
          canvas.addEventListener("pointercancel", end);

          const controls = document.createElement("div");
          controls.className = "sketchpad-controls";

          const label = document.createElement("span");
          label.textContent = "Brush";
          const size = document.createElement("input");
          size.type = "range";
          size.min = "0.5";
          size.max = "4";
          size.step = "0.5";
          size.value = String(radius);
          size.addEventListener("input", () => {
            radius = parseFloat(size.value);
          });

          const eraser = document.createElement("button");
          eraser.textContent = "Erase: off";
          eraser.addEventListener("click", () => {
            erasing = !erasing;
            eraser.textContent = "Erase: " + (erasing ? "on" : "off");
          });

          const clear = document.createElement("button");
          clear.textContent = "Clear";
          clear.addEventListener("click", () => {
            px.fill(0);
            paint();
            commit();
          });

          controls.append(label, size, eraser, clear);
          wrap.append(canvas, controls);
          el.append(wrap);

          // Python-side updates (ignored while a stroke is in progress)
          model.on("change:pixels", () => {
            if (last) return;
            px.set(model.get("pixels"));
            paint();
          });

          paint();
        }
        export default { render };
        """

        _css = """
        .sketchpad { display: inline-block; }
        .sketchpad canvas {
          border: 2px solid #888;
          border-radius: 4px;
          cursor: crosshair;
          touch-action: none;
          image-rendering: pixelated;
          background: white;
        }
        .sketchpad-controls {
          display: flex;
          gap: 8px;
          align-items: center;
          margin-top: 6px;
          font-size: 13px;
        }
        """

        size = traitlets.Int(32).tag(sync=True)
        pixels = traitlets.List([0.0] * (32 * 32)).tag(sync=True)

    return (SketchPad,)


@app.cell(hide_code=True)
def _(Image, make_grid):
    def to_pil(x, scale: int = 4) -> Image.Image:
        """Tensor batch in [-1, 1], shape (B, C, H, W), to a nearest-neighbour upscaled grid image."""
        x = x.detach().clamp(-1, 1).add(1).div(2).mul(255).byte().cpu()
        grid = make_grid(x, nrow=x.shape[0], padding=2)
        img = Image.fromarray(grid.permute(1, 2, 0).numpy())
        return img.resize((img.width * scale, img.height * scale), Image.NEAREST)

    return (to_pil,)


@app.cell(hide_code=True)
def _(SketchPad, mo):
    pad = mo.ui.anywidget(SketchPad())
    new_btn = mo.ui.button(value=0, on_click=lambda v: v + 1, label="New random image")
    return new_btn, pad


@app.cell(hide_code=True)
def _(T, dataloaders, new_btn):
    _click = new_btn.value  # a click re-runs this cell, which draws a new random image
    _valid = dataloaders.valid.dataset
    _names = [
        "T-shirt/top",
        "Trouser",
        "Pullover",
        "Dress",
        "Coat",
        "Sandal",
        "Shirt",
        "Sneaker",
        "Bag",
        "Ankle boot",
    ]
    target, _label = _valid[int(T.randint(len(_valid), (1,)))]
    target_name: str = _names[_label]
    return target, target_name


@app.cell(hide_code=True)
def _(mo, new_btn, pad, target, target_name: str, to_pil):
    mo.hstack(
        [
            mo.vstack(
                [
                    mo.md(f"**Target** ({target_name})"),
                    mo.image(to_pil(target[None], scale=8)),
                    new_btn,
                ]
            ),
            mo.vstack([mo.md("**Draw it** (black ink on white)"), pad]),
        ],
        justify="start",
        gap=2,
    )
    return


@app.cell(hide_code=True)
def _(mo):
    log_sigma = mo.ui.slider(
        -2.0, 1.9, step=0.05, value=0.3, debounce=True, show_value=True, label="log10(sigma)"
    )
    edit_steps = mo.ui.slider(
        2, 100, step=1, value=20, debounce=True, show_value=True, label="Sampling steps"
    )
    edit_solver = mo.ui.dropdown(["heun", "euler"], value="heun", label="Solver")
    edit_seed = mo.ui.number(0, 10_000, value=0, label="Noise seed")
    mo.hstack([log_sigma, edit_steps, edit_solver, edit_seed])
    return edit_seed, edit_solver, edit_steps, log_sigma


@app.cell(hide_code=True)
def _(
    T,
    build_sigma_schedule,
    c_in,
    c_noise,
    c_out,
    c_skip,
    device: str,
    edit_seed,
    edit_solver,
    edit_steps,
    euler_sample,
    get_model,
    heun_sample,
    info,
    log_sigma,
    mo,
    pad,
):
    _model = get_model()
    mo.stop(_model is None, mo.md("Must load a checkpoint first."))

    _px = T.tensor(pad.value["pixels"], dtype=T.float32).reshape(
        1, 1, info.image_size, info.image_size
    )
    mo.stop(_px.sum() == 0, mo.md("Draw something on the pad."))

    sigma0: float = float(10**log_sigma.value)
    _model = _model.to(device)
    _sigma_data = info.sigma_data.to(device)

    def _D(x, sigma):
        return c_skip(_sigma_data, sigma) * x + c_out(_sigma_data, sigma) * _model(
            c_in(_sigma_data, sigma) * x, c_noise(sigma)
        )

    # ink (1) -> bright object pixel (+1), blank (0) -> dark background (-1),
    # which is the FashionMNIST polarity. Several noise draws of the same drawing.
    _n = 4
    _clean = (_px * 2 - 1).repeat(_n, 1, 1, 1).to(device)
    _g = T.Generator().manual_seed(edit_seed.value)
    noisy = _clean + sigma0 * T.randn(_clean.shape, generator=_g).to(device)

    with T.no_grad():
        # single-step estimate of the clean image
        one_shot = _D(noisy, T.tensor(sigma0, device=device))

        # full ODE sampling, starting from sigma0 instead of sigma_max
        _sigmas = build_sigma_schedule(edit_steps.value, sigma_max=sigma0).to(device)
        _step_fn = {"euler": euler_sample, "heun": heun_sample}[edit_solver.value]
        generated = noisy.clone()
        for _i, _sigma in enumerate(_sigmas):
            _next = _sigmas[_i + 1] if _i < len(_sigmas) - 1 else 0
            generated = _step_fn(generated, _D, (_sigma, _next))
    return generated, noisy, one_shot, sigma0


@app.cell(hide_code=True)
def _(generated, info, mo, noisy, one_shot, sigma0: float, to_pil):
    _shown = noisy / max(1.0, sigma0)  # keep heavy noise from saturating the display
    mo.vstack(
        [
            mo.md(
                f"**sigma = {sigma0:.3f}** (sigma_data = {info.sigma_data:.2f}). "
                "The noisy row is divided by sigma when sigma > 1, for display only."
            ),
            mo.md("Noised drawing"),
            mo.image(to_pil(_shown)),
            mo.md("One-step denoiser output D(x, sigma)"),
            mo.image(to_pil(one_shot)),
            mo.md("Sampled from sigma down to 0"),
            mo.image(to_pil(generated)),
        ]
    )
    return


if __name__ == "__main__":
    app.run()
