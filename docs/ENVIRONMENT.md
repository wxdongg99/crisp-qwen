# Runtime and test matrix

Copy [paths.env.example](../configs/paths.env.example) to `configs/paths.env` and set the local interpreters, data and checkout paths. From the repository root run the following commands.

```bash
source configs/paths.env
tools/check
```

|Interpreter|Workloads|Checks|
|---|---|---|
|Qwen, Python 3.11|Qwen feature caches, adapter and token training, rendering, flow-weight audits, VAE reconstruction and latent replay|All script imports and help screens, tiny-model forward/backward, routing, exports, prompt and sampler contracts|
|CRISP, Python 3.8|LDM, LFP projection, classifier and detector training, metric verification, LPIPS and plots|Shared data and recovery tests, downstream CLI and metric tests. The Qwen-only test modules explicitly skip on Python below 3.11.|
|CPU core, Python 3.11|GitHub Actions, no model weights|Compilation, lint, formatting, archived analysis hashes, source contracts, masks, rotations, Q95, dataset binding and recovery|

The older `new_crisp_qwen` Python 3.10 and diffusers 0.41 environment was used for historical inference checks. Use the [pinned training environment](TRAINING_ENV.md) for current Qwen code. The CRISP environment used for these runs has Torch 2.4.1, SciPy 1.9.1, scikit-learn 1.3.2, LPIPS 0.1.4 and Matplotlib 3.7.5.

## Checkout and revision checks

Run experiments from a source checkout including `configs`, `scripts`, `src` and `tools`. An absolute path to `tools/experiment` also works from another directory. The Python distribution provides dependencies and library modules, but a wheel alone lacks workflow resources.

For this regression, the external CRISP HEAD was `0ae8fc3a072db09d4ddab4dca36e0b1c4416ba23`. To require that exact revision, set `CRISP_COMMIT` in the local [path configuration](../configs/paths.env.example). A new plan checks the checkout. A frozen plan checks its manifest. A missing commit fails an explicit pin. Leave it unset for non-Git deployments. The pin checks HEAD only. Check `code.crisp.dirty`, `source_sha` and the frozen file manifest for local differences.

Diffusers stays pinned in [requirements.txt](../requirements.txt). The private prefix segmentation and LoRA metadata helpers are imported only through [compat.py](../src/crisp_qwen/generation/qwen/compat.py). Run [the Qwen contracts](../tests/test_qwen_contracts.py) on dependency changes.

## Dependencies

1. Use [requirements.txt](../requirements.txt) in the Qwen environment. Set the local model locations as described in [MODEL.md](MODEL.md).
2. For evaluation, start with the external CRISP environment, including its matching Torch, torchvision, OmegaConf, Lightning and taming-transformers. `"$CRISP_PYTHON" -m pip install '.[evaluation]'` adds the metric and plot dependencies from [pyproject.toml](../pyproject.toml). It does not install CRISP or replace the Qwen stack. The LPIPS measurement needs verified local AlexNet weights.
3. Install `.[dev]` for Ruff or set `RUFF` to the path of an existing binary. Setting `CRISP_PYTHON` enables the evaluation pass. Without it the runner explicitly reports that pass as skipped. The runner does not install dependencies or fetch weights.

For real LDM and detector jobs include `$CRISP_REPO:$TAMING_REPO` in PYTHONPATH. Some CRISP deployments additionally require their run folder with the matching CUDA extension loader. Keep these paths out of the Qwen interpreter. For `python -m analysis.vae.…` commands add `scripts` to PYTHONPATH and use the matrix above.
