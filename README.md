# TaoMate-RefVSR

基于 **MiniMax H3-Ref2VA** 的全序列视频超分辨率项目，支持 2×/3×/4× 空间放大、可选参考图（`--ref`）与高清首帧锚点（`--hd-reference`）引导。本仓库在原版多卡推理基础上完成了**单卡 24 GB 显存适配、推理/解码加速、色彩一致性修复、批处理与 Web 服务化**改造。

---

## 核心优化

1. **提示词缓存跳过 TextEncoder**：支持通过 `cache_prompt.py` 预计算通用提示词向量（`/path/to/weights/prompt_embeds.pt`），无 `--ref` 推理时跳过加载 62 GB 的文本编码器。
2. **自适应显存保护与 2-Slot Ping-Pong Offload**：锁定安全 CUDA 显存上限防止 WDDM 隐式换页降速；计算当前 DiT Block 的同时异步预取后续两层，并在加载阶段合并 LoRA 权重（Windows 下采用串行分片加载避免多线程冲突）。
3. **零拷贝注意力与自适应头分组**：移除冗余 Q/K/V/O 拷贝与累加缓冲；当全序列 Token 超过单组显存预算时自动切分注意力头组精确计算（数学等价无损），支持在 24 GB 单卡上跑通 5 秒 4K（`3840x2160`）输出。
4. **紧凑对齐与流式导出**：新增 `--tight-align`（16px/32px 对齐，零像素偏移）减少无效边缘 Token；优化 ViT3D 解码器线性层（约 1.56× 解码提速），并通过后台线程实现 GPU 解码与 `libx264` 单遍压制完全并行。
5. **色彩一致性修复（`--color-fix`）**：解码阶段对每帧执行低频色彩/亮度融合（保留 100% 超分高频细节、对齐原片整体色调），并在 MP4 导出时透传或按分辨率补全 `BT.709` / `BT.601` 色彩矩阵与 VUI 标签。

---

## 环境安装与权重准备

### 1. 基础环境
- Python 3.10+、NVIDIA GPU（CUDA PyTorch 2.x）
- **FFmpeg** 与 **FFprobe** 已加入系统 `PATH`

```bash
git clone https://github.com/2741913295/TaoMate-RefVSR.git
cd TaoMate-RefVSR
pip install -e .
```

如需运行 HTTP 服务或 Gradio 前端，额外安装：
```bash
pip install fastapi uvicorn python-multipart gradio
```

### 2. 模型权重放置
将基础模型 `Ref2VA`（来自 `MiniMaxAI/MiniMax-H3`）及配套超分权重 `adapter.safetensors`、`upsampler.safetensors`、`config.json`（来自 `TaoLiveAIGC/TaoMate-RefVSR`）放在同一权重目录下，例如 `/path/to/weights/`：

```text
/path/to/weights/
├── Ref2VA/
│   ├── audio_vae/
│   ├── processor/
│   ├── text_encoder/
│   ├── tokenizer/
│   ├── transformer/
│   └── video_vae/
├── adapter.safetensors
├── upsampler.safetensors
├── config.json
└── prompt_embeds.pt   # 可选：运行 cache_prompt.py 生成
```

---

## 快速开始

### 1. 预计算通用提示词缓存（推荐，仅需执行一次）
```bash
python cache_prompt.py \
  --model-root /path/to/weights \
  --output /path/to/weights/prompt_embeds.pt
```

### 2. 单条视频推理

**标准无参考图模式（自动使用 `prompt_embeds.pt`）：**
```bash
python infer.py \
  --input /path/to/input.mp4 \
  --output /path/to/output.mp4 \
  --model-root /path/to/weights \
  --weights /path/to/weights \
  --scale 2 --steps 1 --tight-align --encoder libx264
```

**首帧高清锚点模式（`--hd-reference`）：**
```bash
python infer.py \
  --input /path/to/input.mp4 \
  --hd-reference /path/to/opening_frame.png \
  --output /path/to/output.mp4 \
  --model-root /path/to/weights \
  --weights /path/to/weights \
  --scale 2 --steps 1 --tight-align --encoder libx264
```

**外观参考图模式（`--ref` + `--prompt-file`，支持重复传多个 `--ref` 对应 `<Picture 1>`、`<Picture 2>`）：**
```bash
python infer.py \
  --input /path/to/input.mp4 \
  --ref /path/to/reference.png \
  --prompt-file /path/to/prompt.txt \
  --output /path/to/output.mp4 \
  --model-root /path/to/weights \
  --weights /path/to/weights \
  --scale 2 --steps 2 --tight-align --encoder libx264
```

### 3. 批量推理与 Web 服务
- **常驻内存批量推理**：`python batch_infer.py --input-dir /path/to/inputs --output-dir /path/to/outputs --model-root /path/to/weights --weights /path/to/weights`
- **HTTP 队列服务**：`python serve.py --model-root /path/to/weights --weights /path/to/weights`
- **Gradio 可视化界面**：`python gradio_app.py`

---

## 常用参数说明

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `--scale` | `2` | 空间放大倍率：`2`、`3` 或 `4` |
| `--size` | `原图尺寸 × scale` | 可选最终中心裁剪输出尺寸（如 `1440x2560`） |
| `--steps` | `2` | 全序列 Euler 去噪步数，支持 `1` 或 `2` |
| `--sigma` | `0.5` | 起始加噪强度 |
| `--seed` | `42` | 随机种子 |
| `--tight-align` | `False` | 使用 16px/32px 紧凑对齐替代默认 128px 对齐，减少无效 Token |
| `--color-fix` / `--no-color-fix` | `True` | 低频色彩/亮度对齐与源视频色彩标签透传 |
| `--encoder` | `libx264` | 导出编码器：`libx264` 或 `nvenc` |
| `--dit-offload` / `--no-dit-offload` | 单卡自动开启 | 块级 DiT CPU Offload |
| `--dit-prefetch-blocks` | `2` | 异步预取提前加载的 DiT Block 数量 |
| `--vram-reserve-gb` | `3.0` | 预留显存保护余量（GiB） |
| `--tp` / `--ulysses` | `1` / `1` | 多卡张量并行 / 序列并行数（单卡保持 `1`） |
| `--prompt-embeds` | `/path/to/weights/prompt_embeds.pt` | 预计算提示词向量缓存路径 |

---

## 实测性能对比（RTX 4090 D 24 GB + 128 GB RAM）

### 优化前后对比（`1344x768`，`5.04s` / `121 frames`，`2x -> 2688x1536`）

| 版本 | 步数 | 总耗时 | 峰值显存 (Allocated / Reserved) | 峰值主机内存 |
| --- | --- | --- | --- | --- |
| 初始单卡移植版 | 2 | 20m 37s | 16.26 GiB / 18.63 GiB | 78.98 GiB |
| 最终优化版（常驻会话） | 2 | 12m 11s | 14.77 GiB / 17.08 GiB | 89.16 GiB |
| 最终优化版（常驻会话） | 1 | 6m 50s | 14.77 GiB / 17.08 GiB | 89.16 GiB |
| 最终优化版（单次 CLI 冷启动 + 色彩修复） | 1 | 9m 29s | 14.74 GiB / 17.03 GiB | 81.61 GiB |

### 多规格实测基准（`--scale 2 --tight-align --color-fix`）

| 输入分辨率 | 输出分辨率 | 时长（帧数） | 1 步耗时 | 2 步耗时 | 峰值显存 (Allocated) |
| --- | --- | --- | --- | --- | --- |
| `1024x576` | `2048x1152` | `4.00s` (96) | 2m 30s | 3m 49s | 10.12 GiB |
| `1024x576` | `2048x1152` | `10.04s` (241) | 8m 03s | 14m 20s | 15.82 GiB |
| `720x1280` | `1440x2560` | `3.92s` (94) | 4m 46s | 8m 04s | 12.68 GiB |
| `1280x720` | `2560x1440` | `12.00s` (288) | 23m 23s | 42m 18s | 17.99 GiB |
| `1920x1080` | `3840x2160` | `2.00s` (48) | 6m 08s | 10m 55s | 14.11 GiB |
| `1920x1080` | `3840x2160` | `4.71s` (113) | 21m 36s | 39m 37s | 17.41 GiB |
| `1920x1080`（`--hd-reference`） | `3840x2160` | `4.71s` (113) | 26m 42s | — | 18.70 GiB |
| `2048x1080` | `4096x2160` | `3.92s` (94) | 18m 47s | 34m 34s | 17.49 GiB |

---

## 单元测试

```bash
python -m unittest discover -s tests -v
```

---

## 致谢与协议
- 基于 [MiniMax H3](https://huggingface.co/MiniMaxAI/MiniMax-H3) 与 [TaoMate-RefVSR](https://github.com/TaoLiveAIGC/TaoMate-RefVSR)，3D Latent Upsampler 基于 [Comfyui_Minimax_h3_latent_Upscaler](https://github.com/LBH-123-AI/Comfyui_Minimax_h3_latent_Upscaler)。
- 模型及衍生权重需遵守 [MiniMax H3 Community License](third_party/MiniMax-H3-Community-License.txt) 及 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)，仅限学术研究与非商业用途。
