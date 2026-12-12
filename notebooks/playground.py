import marimo

__generated_with = "0.25.2"
app = marimo.App(app_title="Diffusion playground", auto_download=["html"])


@app.cell
def _():
    import marimo as mo

    return (mo,)


@app.cell
def _():
    import torch as T
    from torch import nn

    return T, nn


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
    import matplotlib.pyplot as plt
    import numpy as np

    return np, plt


@app.cell
def _():
    from diffusion.helpers.data import load_dataset_and_make_dataloaders
    from diffusion.helpers.loss import c_in, c_noise, c_out, c_skip
    from diffusion.models import build_model
    from diffusion.pipeline.sampling import (
        build_sigma_schedule,
        euler_sample,
        heun_sample,
        sample_model,
    )

    return (
        build_model,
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

    An interactive look at the class-conditional diffusion model trained in this project:

    1. samples for every class,
    2. the ODE flow between two classes, projected on one axis,
    3. a drawing, noised and denoised by the model.

    Start by selecting a checkpoint below.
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
def _(T, build_model, info, nn):
    # Must match the configuration the checkpoint was trained with (`model` section of the YAML).
    MODEL_NAME = "cfg"
    MODEL_CFG = dict(nb_channels=20, num_blocks=20, cond_channels=20)

    def load_model(filepath: str) -> nn.Module:
        """Load a class-conditional model from checkpoint filepath, in inference mode."""

        model: nn.Module = build_model(
            MODEL_NAME,
            image_channels=info.image_channels,
            num_classes=info.num_classes,
            **MODEL_CFG,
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
def _():
    class_names = [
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
    return (class_names,)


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
def _(T, c_in, c_noise, c_out, c_skip, device, info):
    def make_denoiser(model, labels=None, guidance: float = 0.0):
        """Build D(x, sigma) from a class-conditional model.

        labels=None gives the unconditional denoiser (null label). With labels, guidance is the
        classifier-free guidance weight w: D = (1 + w) * D_cond - w * D_uncond, so w = 0 is
        plain conditional sampling.
        """
        sigma_data = info.sigma_data.to(device)

        def F(x, sigma, y):
            return c_skip(sigma_data, sigma) * x + c_out(sigma_data, sigma) * model(
                c_in(sigma_data, sigma) * x, c_noise(sigma), y
            )

        if labels is None or guidance == 0.0:
            return lambda x, sigma: F(x, sigma, labels)

        null = T.full_like(labels, model.null_label)

        def D(x, sigma):
            # one batched pass for both branches (eval mode: BatchNorm uses running statistics)
            d_cond, d_uncond = F(T.cat([x, x]), sigma, T.cat([labels, null])).chunk(2)
            return (1 + guidance) * d_cond - guidance * d_uncond

        return D

    return (make_denoiser,)


@app.cell(hide_code=True)
def _(T, dataloaders, info):
    # per-class mean image and a small bank of real images, from one pass over the validation set
    _k = info.num_classes
    _sums = T.zeros(_k, info.image_channels * info.image_size**2)
    _counts = T.zeros(_k)
    _bank: list[list[T.Tensor]] = [[] for _ in range(_k)]
    for _x, _y in dataloaders.valid:
        _sums.index_add_(0, _y, _x.flatten(1))
        _counts.index_add_(0, _y, T.ones(len(_y)))
        for _c in _y.unique().tolist():
            if sum(len(t) for t in _bank[_c]) < 64:
                _bank[_c].append(_x[_y == _c])
    class_means = _sums / _counts[:, None]
    class_bank = [T.cat(b)[:64] for b in _bank]
    return class_bank, class_means


# --------------------------------------------------------------------------------------
# 1. Samples for every class
# --------------------------------------------------------------------------------------


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. Samples for every class

    One row per class. With *same noise in every row*, column $j$ starts from the same noise
    for all classes, so a column shows what the label alone changes.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    grid_form = (
        mo.md(
            """
            {per_class} {guidance} {shared}

            {solver} {steps} {seed}
            """
        )
        .batch(
            per_class=mo.ui.slider(4, 16, step=1, value=10, show_value=True, label="Samples per class"),
            guidance=mo.ui.slider(0.0, 6.0, step=0.5, value=1.0, show_value=True, label="Guidance w"),
            shared=mo.ui.checkbox(value=True, label="Same noise in every row"),
            solver=mo.ui.dropdown(["heun", "euler"], value="heun", label="Solver"),
            steps=mo.ui.slider(5, 100, step=1, value=20, show_value=True, label="Steps"),
            seed=mo.ui.number(0, 10_000, value=0, label="Seed"),
        )
        .form(submit_button_label="Generate", bordered=False)
    )
    grid_form
    return (grid_form,)


@app.cell(hide_code=True)
def _(
    T,
    build_sigma_schedule,
    class_names,
    device,
    euler_sample,
    get_model,
    grid_form,
    heun_sample,
    info,
    make_grid,
    mo,
    plt,
    sample_model,
):
    _model = get_model()
    mo.stop(_model is None, mo.md("Must load a checkpoint first."))
    mo.stop(grid_form.value is None, mo.md("Press **Generate**."))
    _cfg = grid_form.value

    _k, _n, _steps = info.num_classes, int(_cfg["per_class"]), int(_cfg["steps"])
    _shape = (info.image_channels, info.image_size, info.image_size)
    _g = T.Generator().manual_seed(int(_cfg["seed"]))
    if _cfg["shared"]:
        _noise = T.randn(_n, *_shape, generator=_g).repeat(_k, 1, 1, 1)
    else:
        _noise = T.randn(_k * _n, *_shape, generator=_g)
    _labels = T.arange(_k).repeat_interleave(_n).to(device)  # row r = class r

    _samples = sample_model(
        model=_model,
        sigma_data=info.sigma_data,
        n_samples=_k * _n,
        image_channels=info.image_channels,
        image_size=info.image_size,
        step_fn={"euler": euler_sample, "heun": heun_sample}[_cfg["solver"]],
        denoising_steps=_steps,
        x_init=_noise * build_sigma_schedule(_steps)[0].item(),
        labels=_labels,
        guidance=float(_cfg["guidance"]),
        device=device,
    )

    _imgs = _samples.detach().clamp(-1, 1).add(1).div(2).cpu()
    _grid = make_grid(_imgs, nrow=_n, padding=2)

    _cell = info.image_size + 2
    _fig, _ax = plt.subplots(figsize=(0.75 * _n + 1.6, 0.75 * _k))
    _ax.imshow(_grid.permute(1, 2, 0).numpy(), interpolation="nearest")
    _ax.set_yticks([r * _cell + 2 + info.image_size / 2 for r in range(_k)])
    _ax.set_yticklabels(class_names)
    _ax.set_xticks([])
    for _spine in _ax.spines.values():
        _spine.set_visible(False)
    _ax.set_title(f"{_cfg['solver']}, {_steps} steps, guidance w = {_cfg['guidance']}")
    _fig.tight_layout()
    _fig
    return


# --------------------------------------------------------------------------------------
# 2. ODE flow between two classes
# --------------------------------------------------------------------------------------


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. ODE flow between two classes

    A real image has 1024 dimensions, so the flow is projected on one axis: the line from the
    mean of class A to the mean of class B. The vertical axis is the position along it
    (A's mean sits at $-g/2$, B's at $+g/2$) and the horizontal axis is the noise level $\sigma$,
    as in Fig. 3 of the EDM paper.

    - **Lines.** Trajectories from the *same* initial noises, run with the denoiser of class A
      (blue), of class B (orange), and the unconditional one (gray).
    - **Arrows.** The local direction of the ODE, $dx/d\sigma = (x - D(x, \sigma))/\sigma$,
      projected on the axis, at real validation images of A and B noised to the level of
      that column. They point toward lower $\sigma$.
    - **Dots at $\sigma = 0$.** Real images of both classes, projected on the same axis.
    """)
    return


@app.cell(hide_code=True)
def _(class_names, mo):
    ode_form = (
        mo.md(
            """
            {class_a} {class_b} {guidance}

            {solver} {steps} {sigma_max} {zoom}

            {n_traj} {field} {seed}
            """
        )
        .batch(
            class_a=mo.ui.dropdown(class_names, value="T-shirt/top", label="Class A"),
            class_b=mo.ui.dropdown(class_names, value="Sneaker", label="Class B"),
            guidance=mo.ui.slider(0.0, 6.0, step=0.5, value=1.0, show_value=True, label="Guidance w"),
            solver=mo.ui.dropdown(["heun", "euler"], value="heun", label="Solver"),
            steps=mo.ui.slider(10, 200, step=10, value=60, show_value=True, label="Steps"),
            sigma_max=mo.ui.slider(5.0, 80.0, step=5.0, value=25.0, show_value=True, label="Start sigma"),
            zoom=mo.ui.slider(0.5, 5.0, step=0.5, value=2.0, show_value=True, label="Zoom panel: sigma up to"),
            n_traj=mo.ui.slider(4, 48, step=4, value=16, show_value=True, label="Trajectories per class"),
            field=mo.ui.dropdown(
                ["unconditional", "own class", "other class", "none"],
                value="unconditional",
                label="Arrows use the denoiser",
            ),
            seed=mo.ui.number(0, 10_000, value=0, label="Seed"),
        )
        .form(submit_button_label="Plot", bordered=False)
    )
    ode_form
    return (ode_form,)


@app.cell(hide_code=True)
def _(
    T,
    build_sigma_schedule,
    class_bank,
    class_means,
    class_names,
    device,
    euler_sample,
    get_model,
    heun_sample,
    info,
    make_denoiser,
    mo,
    np,
    ode_form,
):
    _model = get_model()
    mo.stop(_model is None, mo.md("Must load a checkpoint first."))
    mo.stop(ode_form.value is None, mo.md("Choose two classes and press **Plot**."))
    _cfg = ode_form.value
    mo.stop(_cfg["class_a"] == _cfg["class_b"], mo.md("Pick two different classes."))

    _model = _model.to(device)
    _a, _b = class_names.index(_cfg["class_a"]), class_names.index(_cfg["class_b"])
    _w = float(_cfg["guidance"])
    _sigma_max = float(_cfg["sigma_max"])
    _zoom = min(float(_cfg["zoom"]), _sigma_max)
    _n = int(_cfg["n_traj"])
    _step_fn = {"euler": euler_sample, "heun": heun_sample}[_cfg["solver"]]

    # the 1D axis: through both class means, origin halfway between them
    _diff = class_means[_b] - class_means[_a]
    _gap = float(_diff.norm())
    _u = (_diff / _diff.norm()).to(device)
    _m = ((class_means[_a] + class_means[_b]) / 2).to(device)

    def _project(x):
        """(B, C, H, W) -> (B,) position along the A -> B axis."""
        return ((x.flatten(1) - _m) @ _u).cpu().numpy()

    def _labels(c, n):
        return T.full((n,), c, dtype=T.long, device=device)

    # --- trajectories, from shared initial noise
    _sigmas = build_sigma_schedule(int(_cfg["steps"]), sigma_max=_sigma_max).to(device)
    _g = T.Generator().manual_seed(int(_cfg["seed"]))
    _x0 = (
        T.randn(_n, info.image_channels, info.image_size, info.image_size, generator=_g).to(device)
        * _sigma_max
    )

    def _trajectory(D):
        x = _x0.clone()
        states = [_project(x)]
        with T.no_grad():
            for _i, _s in enumerate(_sigmas):
                _next = _sigmas[_i + 1] if _i < len(_sigmas) - 1 else 0
                x = _step_fn(x, D, (_s, _next))
                states.append(_project(x))
        return np.stack(states)  # (steps + 1, n)

    _traj_a = _trajectory(make_denoiser(_model, _labels(_a, _n), _w))
    _traj_b = _trajectory(make_denoiser(_model, _labels(_b, _n), _w))
    _traj_u = _trajectory(make_denoiser(_model, None))

    # --- local ODE directions at noised real images of both classes
    _n_field, _mode = 8, _cfg["field"]

    def _field(top):
        if _mode == "none":
            return None
        rows = np.linspace(0.05 * top, top, 14)
        g = T.Generator().manual_seed(int(_cfg["seed"]) + 1)
        sig, pos, slope = [], [], []
        for s in rows:
            for c, other in ((_a, _b), (_b, _a)):
                y = class_bank[c][:_n_field].to(device)
                x = y + float(s) * T.randn(y.shape, generator=g).to(device)
                if _mode == "unconditional":
                    lab = None
                else:
                    lab = _labels(c if _mode == "own class" else other, y.shape[0])
                sigma_t = T.tensor(float(s), device=device)
                with T.no_grad():
                    d = (x - make_denoiser(_model, lab, _w)(x, sigma_t)) / sigma_t
                sig.append(np.full(y.shape[0], s))
                pos.append(_project(x))
                slope.append((d.flatten(1) @ _u).cpu().numpy())
        return np.concatenate(sig), np.concatenate(pos), np.concatenate(slope), 0.8 * (rows[1] - rows[0])

    ode = dict(
        a=_cfg["class_a"],
        b=_cfg["class_b"],
        gap=_gap,
        guidance=_w,
        solver=_cfg["solver"],
        steps=int(_cfg["steps"]),
        sigma_max=_sigma_max,
        zoom=_zoom,
        sigmas=np.append(_sigmas.cpu().numpy(), 0.0),
        traj_a=_traj_a,
        traj_b=_traj_b,
        traj_u=_traj_u,
        real_a=_project(class_bank[_a].to(device)),
        real_b=_project(class_bank[_b].to(device)),
        fields=[_field(_sigma_max), _field(_zoom)],
    )
    return (ode,)


@app.cell(hide_code=True)
def _(np, ode, plt):
    _col_a, _col_b, _col_u = "tab:blue", "tab:orange", "tab:gray"
    _fig, _axes = plt.subplots(1, 2, figsize=(13, 5))

    for _ax, _top, _field, _title in zip(
        _axes,
        (ode["sigma_max"], ode["zoom"]),
        ode["fields"],
        ("full range", f"zoom: sigma up to {ode['zoom']:g}"),
    ):
        for _traj, _color, _alpha, _label in (
            (ode["traj_u"], _col_u, 0.35, "unconditional"),
            (ode["traj_a"], _col_a, 0.6, f"{ode['a']} (w = {ode['guidance']:g})"),
            (ode["traj_b"], _col_b, 0.6, f"{ode['b']} (w = {ode['guidance']:g})"),
        ):
            _lines = _ax.plot(ode["sigmas"], _traj, color=_color, alpha=_alpha, lw=0.9)
            _lines[0].set_label(_label)

        if _field is not None:
            _s, _p, _slope, _delta = _field
            # each arrow is a short segment of the tangent, so its slope is dp/dsigma
            _ax.quiver(
                _s,
                _p,
                np.full_like(_s, -_delta),
                -_delta * _slope,
                angles="xy",
                scale_units="xy",
                scale=1,
                color="black",
                width=0.0025,
                headwidth=4,
                alpha=0.8,
                zorder=3,
            )

        _ax.axhline(-ode["gap"] / 2, color=_col_a, ls="--", lw=0.8)
        _ax.axhline(ode["gap"] / 2, color=_col_b, ls="--", lw=0.8)
        _ax.scatter(np.zeros_like(ode["real_a"]), ode["real_a"], s=8, color=_col_a, alpha=0.5, clip_on=False, zorder=4)
        _ax.scatter(np.zeros_like(ode["real_b"]), ode["real_b"], s=8, color=_col_b, alpha=0.5, clip_on=False, zorder=4)

        # vertical range from what is visible in this panel
        _mask = ode["sigmas"] <= _top
        _vals = [ode[k][_mask].ravel() for k in ("traj_a", "traj_b", "traj_u")]
        _vals += [ode["real_a"], ode["real_b"]]
        if _field is not None:
            _vals.append(_field[1])
        _lo, _hi = min(v.min() for v in _vals), max(v.max() for v in _vals)
        _pad = 0.08 * (_hi - _lo)
        _ax.set_ylim(_lo - _pad, _hi + _pad)
        _ax.set_xlim(0, _top)
        _ax.set_xlabel("sigma")
        _ax.set_title(_title)

    _axes[0].set_ylabel(f"position along the axis {ode['a']} to {ode['b']}")
    _axes[0].legend(loc="upper left", fontsize=8)
    _fig.suptitle(f"{ode['solver']}, {ode['steps']} steps, start sigma {ode['sigma_max']:g}")
    _fig.tight_layout()
    _fig
    return


# --------------------------------------------------------------------------------------
# 3. Draw, noise, denoise
# --------------------------------------------------------------------------------------


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. Draw, noise, denoise

    Draw the target image on the pad. It is noised to the chosen level $\sigma$, then the
    unconditional denoiser of the network is applied, either once or all the way down to
    $\sigma = 0$ with the ODE sampler. Low $\sigma$ keeps your sketch, and high $\sigma$ lets the
    model reinvent it.
    """)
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
def _(SketchPad, mo):
    pad = mo.ui.anywidget(SketchPad())
    new_btn = mo.ui.button(value=0, on_click=lambda v: v + 1, label="New random image")
    return new_btn, pad


@app.cell(hide_code=True)
def _(T, class_names, dataloaders, new_btn):
    _click = new_btn.value  # a click re-runs this cell, which draws a new random image
    _valid = dataloaders.valid.dataset
    target, _label = _valid[int(T.randint(len(_valid), (1,)))]
    target_name: str = class_names[_label]
    return target, target_name


@app.cell(hide_code=True)
def _(mo, new_btn, pad, target, target_name, to_pil):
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
    device,
    edit_seed,
    edit_solver,
    edit_steps,
    euler_sample,
    get_model,
    heun_sample,
    info,
    log_sigma,
    make_denoiser,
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
    _D = make_denoiser(_model, None)  # unconditional denoiser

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
def _(generated, info, mo, noisy, one_shot, sigma0, to_pil):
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
