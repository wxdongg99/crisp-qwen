# Repository layout

[crisp-qwen](https://github.com/wxdongg99/crisp-qwen) is a separate checkout. CRISP supplies external LDM checkpoints, mask projection and downstream model code. Its original orphan exploration branch is historical.

```text
scripts/                 active CLI entry points and shared modules
scripts/crisp_eval/      CRISP input panels, training, selection, replay and reporting
scripts/legacy/          pilot implementations behind compatibility entry points
configs/                 protocols and portable path template
tests/                   CPU model, data, recovery, CLI and source contracts
tools/check              offline test runner
.github/workflows/       CPU checks for pushes and pull requests
analysis/vae/            maintained reconstruction and texture diagnostics
analysis/archive/        immutable historical analysis sources
analysis/SHA256SUMS      hashes of the archive only
docs/                    experiment protocols and environment notes
official/                upstream Qwen documentation and license
third_party/diffusers/   unmodified upstream training examples and license
outputs/                 ignored run trees, may be a symlink to an ext4 volume
models/                  ignored local weights and symlinks
```

## Where to make changes

- [One-command runs](../tools/experiment) use [stage definitions](../scripts/experiment.py) and a [local process runner](../scripts/experiment_runner.py). Change the [profiles](../configs/datasets), [input and export adapter](../scripts/anomaly_data.py) or [native CRISP evaluation](../scripts/crisp_evaluation.py) for a new dataset. See the [directory convention](QUICKSTART.md).
- The [batch controller](../scripts/experiment_batch.py) assigns categories to workers and merges their results. The [mask builder](../scripts/build_mask_bank.py) prepares ordinary banks. The [archive reader](../scripts/crisp_conditions.py) restores CRISP conditions for [paired evaluation](PRODUCT_BENCHMARK.md).

- [Pairs](../scripts/zju_pairs.py) exports the support pairs to Parquet. [Mask banks](../scripts/zju_maskbank.py) bind base images and synthetic masks. The [Q95 protocol](ZJU_Q95.md) defines the common negatives.
- [Training](../scripts/train_zju_lfp.py) owns the shared update and validation loop. [Adapters](../scripts/zju_adapters.py) attach, load, export and check weights. The upstream trainer wrapper and token experiment have distinct objectives and keep their own entry points.
- [Bank generation](../scripts/zju_cfg.py) and [pilot generation](../scripts/qwen_pilot.py) use the same [renderer](../scripts/zju_render.py). [Run records](../scripts/zju_run.py) preserve sample identities and resume checks.
- [Generated sets](../scripts/zju_sets.py) bind both downstream tasks to a verified manifest. See the [pipeline](ZJU_PIPELINE.md), [maintenance guide](ZJU_MAINTENANCE.md) and [environment matrix](ENVIRONMENT.md).
- [Compatibility](../scripts/qwen_compat.py) isolates internal diffusers APIs. Keep the [upstream revision](../third_party/diffusers/UPSTREAM.md) synchronized with the package pin and CPU tests.

## Attribution

Original project code is licensed under [Apache-2.0](../LICENSE). Upstream Qwen materials retain their [own license](../official/LICENSE), and vendored diffusers sources retain their [upstream license](../third_party/diffusers/LICENSE). Model weights, third-party datasets and external repositories are distributed separately under their respective terms.
