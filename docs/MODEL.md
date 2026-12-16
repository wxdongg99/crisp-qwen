# 模型下载与本地加载

训练、生成和 P0 评测优先复用已有权重。Qwen 和 LoRA 加载仅使用本机文件或本地缓存。缺失时请先显式下载，不会在训练中自动到 Hugging Face 补齐。LPIPS 使用已核验的 AlexNet 权重，依次检查当前 Torch Hub 目录和默认的用户缓存。

## 默认 VAE

训练缓存、文本反推、LoRA、单图和批量编辑都默认使用完整 Texture-Fix 编码器和解码器。默认目录为 `models/texture-fix-vae-for-qwen-image-2.1`，也可用 `TEXTURE_FIX_VAE` 指定本地目录。程序检查权重哈希和原版模型的 VAE 配置，文件缺失或不匹配时停止。权重采用 qwen-research 许可，使用前请核对许可范围。

原版消融请在建缓存、训练和生成时统一加 `--vae original`。无 VAE 标签的历史缓存和旧渲染目录只接受原版续跑。更换 VAE 时需使用新的特征缓存和输出目录。LFP 掩膜投影依赖 CRISP 的 VAE，保持原协议。

## 国内源直连

本机 Qwen 基座来自 [ModelScope 官方仓库](https://modelscope.cn/models/Qwen/Qwen-Image-2.1)，默认位置为 `models/Qwen-Image-2.1`。已有完整模型时无需重复运行。缺少文件时，先用一个小文件测试。

```bash
python scripts/download_model.py --include model_index.json --local-dir models/probe
```

下载完整基座时执行以下命令。

```bash
python scripts/download_model.py
```

下载器使用 ModelScope 国内端点，在当前 Linux 下载进程内清除显式代理变量。默认选取路由优先级最高的物理网卡，可传 `--interface` 指定。给 ModelScope Python SDK 的网络连接设置 SO_BINDTODEVICE，拒绝虚拟网卡、非公网目标或绑定失败。没有自动代理回退。此保护只覆盖本脚本调用的 Python SDK，无法控制外部程序、局域网网关或其他设备的计费方式。不会改系统代理、路由或其他进程。

## P0 实验只取 VAE

2026-12-16 核对了三个 ModelScope 仓库的文件清单，配置和权重 SHA-256 均与[已测版本](../analysis/vae/weights.json)匹配。分支可能更新，复用实验时仍需校验哈希。将 VAE_ROOT 设为本地 VAE 父目录。Wan 仓库只需要 vae 子目录，切勿省略文件筛选。

```bash
: "${VAE_ROOT:?Set an absolute VAE cache directory}"
python scripts/download_model.py --repo madebyollin/texture-fix-vae-for-qwen-image-2.1 \
  --local-dir "$VAE_ROOT/texture-fix-vae-for-qwen-image-2.1" \
  --include config.json diffusion_pytorch_model.safetensors
for name in Wan2.1-T2V-1.3B-Diffusers Wan2.2-TI2V-5B-Diffusers; do
  python scripts/download_model.py --repo "Wan-AI/$name" --local-dir "$VAE_ROOT/$name-files" \
    --include vae/config.json vae/diffusion_pytorch_model.safetensors
  ln -s "$VAE_ROOT/$name-files/vae" "$VAE_ROOT/$name"
done
```

以上为全新目录的示例，VAE_ROOT 使用绝对路径。模型和下载缓存不会提交到 Git。
