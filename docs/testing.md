# Tests

```bash
uv run pytest                                  # unit tests; golden tests skip without BBDOP_GOLDENS
BBDOP_GOLDENS=<golden bundle> uv run pytest    # + golden tests (fp32 on CPU; bf16 needs CUDA) and the read path
BBDOP_GOLDENS=<...> uv run pytest --release    # every reference case (see below)
```

CI (`.github/workflows/ci.yml`) runs lint and the unit tests on every push to `main` and every pull request, on
CPU; the golden and store tests skip there (no goldens or credentials).

**What the golden tests are for.** The release is a port of the training code, and a porting slip (a weight
mapping, a normalisation, a query field) would not crash: it would give a plausible, slightly worse forecast. The
reference forecasts are the only check that the release computes what the trained models compute.

- **Default (regression) suite**, for any change to the code: per shipped model (BB-DOP, BB-POP), the 12-step bf16
  case on a GPU (what users run; its longest rollout; it also checks the input read path) and the 2-step case on
  the CPU (the CPU's own attention). A GPU run takes a few minutes; without CUDA only the CPU cases run.
- **`--release`**, to qualify a new checkpoint or a large change: every case below, including fp32 on the GPU, a
  second init and the other BB-POP checkpoints in the bundle. These qualified the port once (every GPU
  case matches bit for bit), so they add little to a routine run.

| test | checks |
|---|---|
| `test_attention.py` | the CPU attention (exact cap attention over 128-point blocks) equals dense masked attention; on CUDA, compiled `flex_attention` equals it too |
| `test_channels.py` | every value and query channel of each checkpoint has a `channels.yaml` entry; checkpoint names are public |
| `test_decode.py` | point decodes: shapes, query keywords (accepted, used, unknown ones rejected with the list of valid ones), groups, the time range |
| `test_golden.py` | forecasts, point decodes and the input batch against reference forecasts (below); each shipped model's checkpoint in the bundle (`SHIPPED` in `conftest.py`) is the one `checkpoint.load` downloads (same SHA-256) |

## Reference forecasts

The release is a port of the code the models were trained with. Its **reference forecasts** ("goldens") come from
that training code, through its own read path, network and decoders, with:

- the same noise draws: each reference forecast stores the encoder and processor vectors every member drew
  (`noise.npz`), and the test passes them to the release (`run_from_inputs(..., noise=...)`)
- the same neutral query for every forecast frame

For each case, the training code saved:

- the input batch it fed the network
- its gridded forecast frames
- point decodes at 512 fixed random points of 17 products and groups

| model | init | steps | members | precision | device (attention) |
|---|---|---|---|---|---|
| BB-DOP | 2025-07-01T00 | 4 (24 h) | 1 | fp32, bf16 | H100 / H200 (flex) |
| BB-DOP | 2025-01-15T12 | 12 (72 h) | 1 | fp32, bf16 | H100 / H200 (flex) |
| BB-POP | 2025-07-01T00 | 4 | 2 | fp32, bf16 | H100 / H200 (flex) |
| BB-POP | 2025-01-15T12 | 12 | 2 | bf16 | H100 / H200 (flex) |
| BB-DOP, BB-POP | 2025-07-01T00 | 2 | 1, 2 | fp32 | CPU (exact attention) |

`test_golden.py` runs the release from the saved input batch and checks four things:

1. **Inputs.** `test_inputs_match_golden` (reading the published stores, or `BBDOP_OBS` / `BBDOP_STORES`) checks that the release's own read path rebuilds the
   batch **exactly**: QC masks, bad frames, sonde level offsets, normalisation, float16 rounding, and the neutral
   forecast-frame query.
2. **Forecast.** Every forecast frame is compared in normalised units, where 1 is one training standard deviation
   of the channel. `rms` is the worst channel's rms difference over members, steps and cells, and `max` is the
   largest single difference.
3. **Points.** Each decoded channel's largest difference, in the same normalised units.
4. **Precision.** fp32 cases run on the CPU or a GPU against the GPU fp32 references. bf16 cases need CUDA (bf16
   autocast and compiled `flex_attention`, as in training).

### Tolerances

A difference is judged against what the forecast gets wrong anyway. For each channel the test computes:

```
ratio = rms(release − reference) / the channel's 12 h forecast error
```

- The rms runs over members, steps and cells (or over the points).
- The 12 h error is the reference forecast at init + 12 h against the observations at that time, from the bundle's
  `forecast_error_12h.json`. Its median is 0.5 to 0.6 normalised units and its 5th percentile about 0.1.

Every case's forecast frames, and its points, are then held to one of two tiers. The tier depends on which
attention kernel made the reference:

| tier | when | tolerance | measured |
|---|---|---|---|
| same kernel | GPU run vs GPU reference (compiled `flex_attention`), CPU run vs CPU reference (exact attention) | every channel ≤ 0.1 %, max difference ≤ 0.01 | GPU, fp32 and bf16: **0** (bit-identical); CPU fp32: ≤ 0.003 % |
| other kernel | CPU run vs GPU reference, GPU run vs CPU reference | median channel ≤ 1 %, every channel ≤ 10 % | median 0.8 %, worst 5.9 % (`gnssro_per_level` 6–7 km) |

Why the other-kernel tier is looser: `flex_attention` in fp32 differs from exact attention by a fixed amount. That
amount is the same at +6 h and at +24 h, and it is the same for the training code and the release. The same run on
a GPU with exact (eager, blocked) attention agrees with the CPU to 3e-5 of the 12 h error. For scale, bf16 (how the
models are trained and run on GPUs) differs from fp32 by a median of 1.4 % and up to 11 %.

`--precision fp32` on a GPU is full fp32: TF32 is off in matmuls and in cuDNN (the decoders' 1×1 convolutions).
With TF32 on, the release would differ from the references by about 0.1 % of the 12 h error.

Forecasts are not bit-identical across devices or attention kernels. They are bit-identical between the release
and the training code on the same GPU kernel, in both fp32 and bf16.
