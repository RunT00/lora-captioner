# 通用 LoRA 数据集筛选与准备指南

[English](./curation_guide.md) | [简体中文](./curation_guide_zh.md)

本指南总结了一套**不绑定特定底模或训练器**的 LoRA 数据集筛选流程：如何从一批原始素材中，通过**本地自动化脚本 + 人工复核**筛选出高质量、低重复的 `train / val` 数据集（标准图片 + 同名 `.txt` 标注结构，可直接用于 **OneTrainer**、**kohya_ss / sd-scripts**、**ai-toolkit** 等主流训练器，适用于 **Flux**、**Krea 2**、**MOSS-Image**、**SDXL** 等底模）。

---

## 一、核心原则：为什么不是把所有图都塞进去？

* **有效多样性 > 图片总数**：LoRA 的泛化上限取决于视角、构图、光线和状态变化的覆盖度，而不是连拍数量。塞入大量高度相似的图只会拉长训练时间并加速过拟合。
* **推荐规模（经验起点，可按任务复杂度调整）**：
  * **训练集 (`train`)**：常见单概念/动作/角色 LoRA 优先精选 **20–40 张**；多样性很高或涉及多角度/多场景时可扩展到 **50–80 张**；画风 LoRA 视风格复杂度常在 **30–100+ 张**。
  * **验证集 (`val`)**：如果训练器支持验证集，可从最干净的候选图里切出 **5–10 张**（约 10%），用于观察 validation loss 拐点并防止过拟合。
* **避免单一构图锁死**：如果数据集几乎全是特写或同一机位，模型容易把“景别”一并绑进触发词。建议混入少量 `medium` / `full_body` 或其他角度，并在 `.txt` 标注里明确写出景别与视角词。

---

## 二、不同 LoRA 类型的标注策略

不同目标的 LoRA，决定“哪些信息该写进 `.txt`、哪些该留给 trigger word 吸收”：

| LoRA 类型 | 写进 `.txt` 的内容（希望推理时可自由变化） | 留给 trigger word 的内容（尽量不写死） |
| :--- | :--- | :--- |
| **动作 / 姿势** | 人物外貌、服装、景别、机位、背景、光影 | 目标核心动作/姿势本身 |
| **人物 / 角色** | 服装、姿势、表情、场景、构图、光影 | 固定面部与身份特征 |
| **画风 / 风格** | 主体、动作、场景、构图、色彩对象、光线 | 整体画风、笔触、渲染媒介、泛美学词 |
| **物体 / 概念** | 角度、距离、摆放位置、环境材质、打光 | 物体本身的固定特征 |

---

## 三、训练参数通用参考

以下为常见现代底模（如自然语言系 DiT / Flow-Matching 及 SDXL）的排查起点，具体仍应结合所选底模与训练器文档调整：

* **分辨率档位**：支持分桶训练的现代底模通常优先使用 **1024 档位**（约 1MP 像素面积预算）。
* **采样检查点**：与其盲目堆步数，不如定期保存权重（例如每 5–10 个 epoch 或每 200–500 步），对比不同阶段的泛化效果与验证损失。
* **结构偏软时的排查顺序**：优先检查数据集标注是否矛盾、是否存在低质/水印图；若数据已足够干净，再尝试适度提高 `rank / alpha`（如从 `32` 调整到 `64`），通常比单纯加重复图更有效。

---

## 四、本地三层筛选流水线

1. **客观硬指标与锐度初筛**：
   * 过滤短边过低（如 `< 512 px`）的图片。
   * **先按比例缩放到统一长边（默认 `1024 px`）**，再取画面中心 60% ROI 计算拉普拉斯方差（`sharpness`），避免高分辨率原图被稀释、低分辨率图虚高。
   * **注意**：锐利的水印/文字会大幅拉高 `sharpness`，柔和背景或大特写皮肤会天然偏低，因此**不能跳过水印过滤直接按分数排 Top N**，只在“无水印 + 同景别”内部横向比较。
2. **局部去重与同分辨率排查**：
   * 在人工复核页关注文件名连号、相同分辨率（`同分辨率 ×N`）及横竖转置的同套拍摄图，每组连拍只留最清晰的一两张。
3. **本地 VLM 结构化质检 + 预打标**：
   * 调用任意 OpenAI 兼容的本地 Vision API（如 Ollama / LM Studio / vLLM / llama.cpp），使用 JSON Schema 约束输出布尔/枚举字段（`action_clear`、`occluded_or_cropped`、`blur_or_artifact`、`has_watermark_or_text`、`framing`、`angle`、`note`、`caption`）。
   * 若后端是带思考模式的模型，可传入 `--disable-reasoning`（自动发送 `"reasoning_effort": "none"` 与 `"reasoning_budget_tokens": 0`），并适当放宽 `max_tokens` 防止 JSON 截断。

> 提示：`quality_filter.py` 中的提示词默认侧重动作/姿势清晰度筛选；若用于角色、画风或物体数据集，可按需调整脚本内的检查 prompt 与 `SCHEMA`。

---

## 五、`train` 与 `val` 划分原则

| 分组文件夹 | 分类规则（严格自上而下，不靠正则猜 `note`） | 适合进 `train` 吗？ | 适合进 `val` 吗？ |
| :--- | :--- | :--- | :--- |
| `train_candidates` | 无水印、无裁切、不糊、匹配主题且 `sharpness >= 阈值` | **主力来源** | **唯一推荐来源** |
| `watermark_review` | 有水印，但无裁切、不糊且匹配主题（想看背面直接筛选角度=`back`） | 去水印/裁边干净后按需补充 | **不适合** |
| `needs_review` | 无水印且匹配主题，但低锐度、疑似裁切或疑似模糊 | 肉眼确认清晰/完整后少量捞回 | 不建议 |
| `target_mismatch` | 无水印、无裁切、不糊，只是不符当前主题 | 不进本次（留给其他主题复用） | **不适合** |
| `rejected` | 其余硬伤图（如：有水印且糊/裁切/不符；不符且有缺陷） | 不建议 | **不适合** |

### 挑选 `val` 的三个底线
1. **绝对干净**：不能包含任何水印、文字或明显模糊图，否则 validation loss 失去参考意义。
2. **防同套泄漏**：与 `train` 尽量不属于同一套拍摄（注意连号、同分辨率、横竖转置分辨率）。
3. **保稀缺视角**：如果某个稀缺角度本身只有少数几张，优先保 `train`；补足后再抽 1 张进 `val`。

---

## 六、脚本使用流程与命令速查

以下默认在仓库根目录执行，数据统一放在已被 `.gitignore` 忽略的 `datasets/` 工作目录（`datasets/raw`、`datasets/reports`、`datasets/review`、`datasets/final`）。

### 1. 运行初筛与 VLM 质检（生成 CSV）
先安装可选依赖（`pip install -e ".[filter]"`，仅独立脚本 `quality_filter.py` 需要；网页工作台内置的筛选模式仅需 `Pillow` + 标准库），然后通过参数运行：

```powershell
python scripts/quality_filter.py --images ./datasets/raw --out ./datasets/reports/curation_report.csv --api-url http://127.0.0.1:11434/v1 --model qwen2.5vl:7b
```

如使用带思考模式的服务端，可追加 `--disable-reasoning`。也支持通过环境变量 `VLM_API_URL`、`VLM_API_KEY`、`VLM_MODEL` 传参。

### 2. 按 CSV 分类并生成离线 HTML 点选台
使用 **`scripts/build_review_gallery.py`**：

```powershell
# 最简默认用法（读 ./datasets/reports/curation_report.csv 和 ./datasets/raw，输出到 ./datasets/review）
python scripts/build_review_gallery.py

# 显式指定路径
python scripts/build_review_gallery.py --csv ./datasets/reports/curation_report.csv --images ./datasets/raw --out ./datasets/review

# 省磁盘空间（硬链接 + 不复制 rejected 图片，HTML 直接引用原图）
python scripts/build_review_gallery.py --csv ./datasets/reports/curation_report.csv --images ./datasets/raw --out ./datasets/review --copy-mode hardlink --skip-rejected

# 生成中文点选页（review_gallery_zh.html）或中英两份
python scripts/build_review_gallery.py --lang zh
python scripts/build_review_gallery.py --lang both

# 临时调整锐度门槛（例如将 train_candidates 阈值提到 30）
python scripts/build_review_gallery.py --sharp-threshold 30
```

跑完后双击打开 `datasets\review\review_gallery.html`（若加 `--lang zh` 则为 `review_gallery_zh.html`）进行人工点选：
* **快捷键（灯箱预览中）**：`← / →` 切换图片，`T` 设为 Train，`V` 设为 Val，`S` 设为 Skip，`Esc` 关闭。
* **状态持久化**：标记自动保存在浏览器 `localStorage`，刷新不丢失。
* **导出**：点选完成后点击页面顶部 **导出 selection.json**。

### 3. 一键导出标准 `train / val` 目录
自动创建 `train/` 与 `val/` 文件夹，并默认生成同名 `.txt` 标注文件（可直接导入 OneTrainer / ai-toolkit / kohya_ss，也可用本仓库主工具 `lora-captioner` 继续批量重打与质检）：

```powershell
python scripts/build_review_gallery.py --csv ./datasets/reports/curation_report.csv --images ./datasets/raw --apply ./selection.json --dataset-out ./datasets/final
```

* 若 `selection.json` 仍在下载目录，将 `./selection.json` 替换为 `"$HOME\Downloads\selection.json"`。
* 若打算直接交给 `lora-captioner` 重新打标、不想导出 CSV 里的初标 `.txt`，加上 `--no-captions`。
* 若想节省磁盘空间，加上 `--copy-mode hardlink`。

### 4. 参数速查表

#### `quality_filter.py`

| 参数 | 默认值 | 作用 |
| :--- | :--- | :--- |
| `--images` | `./datasets/raw` | 输入图片目录 |
| `--out` | `./datasets/reports/curation_report.csv` | 输出 CSV 报告路径 |
| `--api-url` | 环境变量 `VLM_API_URL` 或 `http://127.0.0.1:11434/v1` | OpenAI 兼容 Vision API 地址 |
| `--api-key` | 环境变量 `VLM_API_KEY` 或 `EMPTY` | API Key |
| `--model` | 环境变量 `VLM_MODEL`（必填） | 视觉模型 ID |
| `--min-side` | `512` | 短边低于该像素的图片直接标记为 `low_res` 跳过 |
| `--max-side` | `1024` | 锐度归一化与送检 VLM 的最长边像素 |
| `--timeout` | `120` | 单张请求超时秒数 |
| `--retries` | `2` | 单张失败最大重试次数 |
| `--disable-reasoning` | 关闭 | 发送 `reasoning_effort=none` 与 `reasoning_budget_tokens=0` |

#### `build_review_gallery.py`

| 参数 | 默认值 | 作用 |
| :--- | :--- | :--- |
| `--csv` | `./datasets/reports/curation_report.csv` | 输入的 CSV 报告路径 |
| `--images` | `./datasets/raw` | 原始图片所在目录 |
| `--out` | `./datasets/review` | 分类子文件夹与 `review_gallery.html` 输出目录 |
| `--sharp-threshold` | `25.0` | 干净图进入 `train_candidates` 的 `sharpness` 下限阈值 |
| `--copy-mode` | `copy` | `copy`（复制，最安全）或 `hardlink`（省空间，跨盘符自动退回复制） |
| `--skip-rejected` | 关闭 | 开启后不复制 `rejected/` 图片，HTML 里直接引用原图路径 |
| `--lang` | `en` | HTML 语言：`en` → `review_gallery.html`，`zh` → `review_gallery_zh.html`，`both` 同时生成两份 |
| `--apply` | 无 | 传入 `selection.json` 路径，切换到导出最终 `train/val` 模式 |
| `--dataset-out` | `./datasets/final` | `--apply` 模式下的最终数据集输出目录 |
| `--no-captions` | 关闭 | `--apply` 模式下不生成同名 `.txt` 标注文件 |
