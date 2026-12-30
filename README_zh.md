# lora-captioner

[English](./README.md) | [简体中文](./README_zh.md)

面向 **Krea 2** 与 **MOSS-Image**（自然语言系 DiT / Flow-Matching 底模）的本地 VLM 数据集筛选与批量 LoRA 打标工具，提供 **CLI** 与**中/英双语本地 Web 工作台**。

## 核心特点

- **纯本地、无 Docker 挂载**：直接读取本地图片文件夹，筛选/打标期间原图严格只读，仅原子写入同名 `.txt`（临时文件 + `os.replace`）。
- **一图一请求无状态调用**：支持 Ollama / LM Studio / vLLM / llama.cpp 等所有 OpenAI 兼容 Vision API，避免上下文污染、串标与长对话超时。
- **内置网页预处理、筛选 & LoRA 元数据工作台**：零额外依赖的预处理/去重（`SHA-256` + 64-bit `dHash` 聚类、并排对比切换主副本、子目录排除与限额、FPS 均衡抽样、原图只读导出缩放副本与来源映射 CSV）、浏览器免 OpenCV 筛选（锐度/VLM 质检、模板保存、景别 × 角度矩阵筛选、分层抽 `Val`、Train/Val 与分桶导出、安全删图）；并内置 **LoRA 元数据** 标签页，可扫描 `.safetensors` 文件/目录、查看与编辑 `__metadata__`、复用网页设置调用 VLM 生成预览（确认后才写盘），以及一键移除内嵌训练配置 / 含本机路径字段。
- **中 / 英双语界面 (`zh-CN` / `en`)**：点击左上角品牌名旁的 `EN / 中` 标签一键切换，默认跟随浏览器语言并保存在 `localStorage`。
- **Trigger Word 硬拼接**：由 Python 统一校验去重并在开头强制插入（支持 `prefix` / `placeholder` / `none` 模式），不靠模型“记住”触发词。
- **针对 Krea 2 与 MOSS-Image 调优的自然语言预设**：
  - `krea2_action` / `krea2_character` / `krea2_style` / `krea2_object`
  - `moss_action` / `moss_character` / `moss_style` / `moss_detailed`（保留画面可见文字原文引号，适配 Qwen 文本编码器）
  - `general_natural`
  - 支持在项目根目录放 `presets.local.json`（已被 `.gitignore` 忽略）扩展或覆盖自定义预设，示例见 [presets.example.json](./presets.example.json)。
- **送检图按需缩放与轻量懒加载**：自动处理 EXIF 旋转与透明背景转白底，按 `max_image_side`（默认 `1024`）压缩送检，磁盘原图不动。打开目录时跳过同步读图片头（宽高在生成缩略图或点开预览时按需回填），列表缩略图统一 `loading="lazy"` + `decoding="async"`，JPEG 缩略图启用 `draft()` 降采样解码与 `BILINEAR`，并支持内存 + 磁盘有界 LRU 缩略图缓存（存于已忽略的 `.lora_captioner_cache/thumbs/`）。
- **断点续跑与原子写入**：打标默认跳过已有非空 `.txt`，筛选默认跳过已完成/低清记录，中断后重跑无缝继续。
- **质检与批量词条编辑**：一键检查缺 `.txt`、空文件、含中日韩字符、缺触发词、残留标记与长度异常；支持批量查找替换（含正则）、去禁用词、补触发词前缀（默认先预览再写入）。
- **独立 `scripts/` 命令行工具**：提供精确（SHA-256）+ 近似（64-bit dHash）图片去重脚本（`dedupe_images.py`）、通用 LoRA `.safetensors` metadata 自动写入脚本（`auto_lora_metadata.py`，内置原子写入器，兼容任意训练器；可选读取 OneTrainer 工作目录与调用本地 VLM 结合样图总结），以及旧版独立初筛（`quality_filter.py`）和离线 HTML 点选页脚本（`build_review_gallery.py`）。

## 安装依赖

```powershell
pip install -r requirements.txt
```

或通过 `pyproject.toml` 按需安装：

```powershell
pip install -e ".[web]"      # CLI + 本地 Web 画廊
pip install -e ".[face]"     # 可选：预处理 Tab 的 InsightFace / ArcFace 扫脸筛选插件
pip install -e ".[filter]"   # 可选 scripts/quality_filter.py 依赖
```

> 仅使用 CLI 时只需 `Pillow`；使用本地 Web 画廊需要 `fastapi`、`uvicorn`、`pydantic`。

## 快速上手

### 1. 启动本地 Web 工作台（推荐）

Windows 下可直接双击运行 `run_gallery.bat`，或执行：

```powershell
python -m lora_captioner serve --open
```

也可以直接传入数据集目录：

```powershell
python -m lora_captioner serve "/path/to/my_lora_dataset" --open
```

默认仅监听 `127.0.0.1:7868`。进入界面后：
1. 点击右上角 **设置**，配置三个工作台共用的本地 VLM 接口参数：API URL（如 `http://127.0.0.1:11434/v1`）、API Key、模型名（点 **探测**）与超时秒数；可用左上角品牌旁的 **EN / 中** 切换界面语言。
2. 粘贴图片文件夹路径（或点 **浏览**），点击 **打开**。
3. 在顶部切换 **预处理** / **筛选** / **打标** / **元数据**：
   - **预处理**：打开目录后，未扫描前即可在左侧 **全部** 中直接浏览和预览已加载图片。右侧各模块支持独立运行，无需先执行去重扫描（扫脸插件改为仅在点击 **开始扫脸** 或点击 **待检测** 徽章时按需探测；**移走重复图** 仍需先去重识别重复簇）。扫描/导出阶段保持原图严格只读（右上角显示 **自动保存**，保留/跳过操作落盘时闪示 **已保存**），执行精确（`SHA-256`）与近似（64-bit `dHash`）去重聚类。支持并排对比聚类成员（设为主副本或手动保留/跳过），点进聚类中的单张图片后会停留在聚类视图并可在右上角使用 **← 上一张 / 下一张 →**（或键盘 `←/→`）与 **返回聚类** 按钮在同聚类内前后翻图；可选启用 **InsightFace / ArcFace 扫脸筛选插件**（`pip install -e ".[face]"`，或在未安装时直接点卡片里的 **安装扫脸插件** 自动安装缺失包并重新加载，自动标出无脸、多人、低相似度、脸过小与大侧角图，支持手动设参考脸或自动主角脸），支持勾选排除子目录或设置单目录限额、配置跨套均衡抽样（总目标数、横图占比 %、剔除最糊 %、dHash 最远点采样 FPS），安全导出缩放 JPG 副本（或复制/硬链接）与 `prep_manifest.csv`（含可选人脸/姿态/景别列；**目标非空时**默认「询问并清空覆盖」，也可切为「保留并追加（自动重命名）」以保留已有文件、自动避开重名/同名 `.txt` 冲突并合并 `prep_manifest.csv`），并支持**复用 `scripts/dedupe_images.py` 一键将重复原图移入隔离目录**（二次确认、保留相对路径、可选同步移动 `.txt` 并写出 `dedupe_move_report.csv`）。导出与隔离默认目录始终跟随当前打开的数据集，且去重扫描、扫脸筛选、安装插件、导出副本和移走重复图均复用顶部进度条显示（支持安全取消）。完成后可一键切到 **筛选** 或 **打标**。
   - **筛选**：点击 **质检 / CSV** 跑锐度 + VLM 结构化质检（支持保存、覆盖、删除模板，底表 CSV 跳过硬伤图，以及 **仅非候选** 选项——只重跑除候选外的所有图片并保留现有候选记录；右上角显示 **自动保存**，标记或改分组落盘时闪示 **已保存**），用快捷键逐张标记（`T` Train · `V` Val · `S` Skip · `←/→` 切图），点击 **重新质检** 支持多图排队执行（实时显示缩略图角标、排队状态栏和取消按钮，跑重检或批量质检时再点其他图不再报 409 拒绝），点右侧 **改分组** 可手动修改当前图分组并写入 CSV 的 `bucket_override` 列（也可恢复自动；在锐度框按回车可重算自动分桶），支持景别 × 角度矩阵筛选与分层抽 `Val`，最后点 **导出** 生成 `train/` 与 `val/` 或按分桶导出文件夹（**目标非空时**默认「询问并清空覆盖」，也可切为「保留并追加（自动重命名）」以保留已有文件并自动避开重名/同名 `.txt` 冲突；分桶覆盖另可选先清空输出目录）并一键切回打标。
   - **打标**：点击 **批量打标**，选预设（如 `Krea 2 · 人物 / 角色` 或 `MOSS-Image · 人物 / 角色`）、填触发词（可按需设置 **思考预算** / **关闭思考模式**，或勾选 **同时生成中文对照**——译文单独存于已忽略的 `caption_translations.local.json` 并在英文编辑区下方以可收起的只读区域展示，绝不写入 `.txt`，英文被手动修改后会自动提示可能过期；导出 `train/` 与 `val/` 时会自动继承译文记录，且在移动/复制后的目录中会按英文正文 hash 自动匹配找回，手动清除仅影响当前目录；补充指令支持保存、覆盖、删除模板），开始运行。在按区域划分的三栏编辑器中逐张复核修改（`Ctrl+S` 保存，`Ctrl+Enter` 保存并下一张，`Alt+←/→` 切图，预处理/筛选/打标预览图均支持点击放大并拖拽移动），标注区顶部实时显示 **已保存 / 未保存** 状态并在无改动时禁用 **保存 / 撤销**；点击「VLM 重打」旁的 **参数** 可复用同一个参数弹窗（自动隐藏纯批量选项），也可在 **修改意见** 区域输入中英文意见，按 `Ctrl+Enter` 或点 **按意见重打** 让 VLM 结合原图与当前标注定点修正。单并发批量打标运行期间，单图重打会进入**高优先级插队队列**（等当前正在生成的那一张结束后立即优先执行，实时显示第几位、正在等待哪张图、等待/生成耗时与取消按钮，缩略图左上角同步显示角标且不锁死其他图片；批量任务后续轮到该图时会自动跳过，避免覆盖刚重打好的结果）。当前目录存在运行中或刚结束的批量打标任务时，左侧会临时出现 **本轮待跑 / 本轮完成 / 本轮失败** 筛选及缩略图角标（`✓ 本轮` / `失败`），在不改动原有 `.txt` 状态的前提下区分本轮进度。标注中成对引号内的短引用文字不再误报 `contains_cjk`，且异常徽章旁提供 **标为正常 / 恢复检测** 按钮（按文本 hash 记录在 `caption_overrides.local.json`，修改或重打后自动恢复检测，不修改 `.txt`）。
   - **元数据**：扫描单个 `.safetensors` 或整个 LoRA 目录（通过 **浏览** 选目录会自动扫描并默认替换左侧列表；勾选 **追加** 可将新结果置顶合并多目录，点 **清空** 可一键清空列表不删磁盘文件，点单卡 `×` 移除单项；右上角 **刷新** 可移除不存在的文件并加入新增文件），支持按状态与文件名搜索，直观标出缺 `trigger_word` / `description` 与含内嵌配置/本机路径的文件。右上角 **模型设置** 可统一配置常用根目录、默认训练器 / `author` / `license` / 推荐权重、默认勾选移除内嵌配置、默认抽样数、样图最长边、标注截断、触发词识别阈值、是否纳入验证集标注/图片、输出语言与句数提示、`temperature` / `max_tokens`、关闭思考模式以及自定义 VLM 规则。编辑区顶部实时显示 **已保存 / 未保存** 状态，并在切换不同 LoRA 时保留各自的未保存草稿（点 **重读** 可丢弃草稿）；每个模型独立记忆路径与补充提示词；所有目录框均带 **浏览** 按钮、历史下拉与实时加载状态提示，并支持按根目录自动匹配 `workspace` / `train` / `val` / `samples`。全界面采用简洁文案与悬停说明，输入框占满对应区域且不再直接拖拽拉伸输入框本身——拖拽各栏或区域分隔线即可调整宽高（自动限制最大高度以免挤压相邻区域和按钮，双击重置）；常见操作（浏览目录、刷新/重读、全局设置、上下张、撤销、保存、参数、删除、清除及折叠箭头）统一使用带悬停提示的紧凑图标按钮，预处理右侧卡片、筛选左侧高级筛选与右侧质检详情 / 匹配说明 / 初标、打标右侧中文对照 / 修改意见、元数据右侧关联目录等次要区域均支持折叠，尺寸与折叠状态会自动持久化在 `localStorage`；审阅修改后点 **写入** 才落盘。

> **API Key 保护**：`config.local.json` 已加入 `.gitignore`。Web UI 会对已保存的 API Key 脱敏显示（`****`）；留空保存会保留原 Key，填入 `EMPTY` 可清除。

### 2. CLI 常用命令

```powershell
# 初始化配置
python -m lora_captioner init-config --api-url http://127.0.0.1:11434/v1 --model qwen2.5vl:7b

# 查看可用预设 / 探测接口模型
python -m lora_captioner presets
python -m lora_captioner models

# 批量打标（默认断点续跑跳过已有非空 .txt）
python -m lora_captioner caption "/path/to/dataset" --preset krea2_character --trigger ohwx_char

# 覆盖重打 / 仅预览不写盘
python -m lora_captioner caption "/path/to/dataset" --preset moss_character --trigger linchar --overwrite
python -m lora_captioner caption "/path/to/dataset" --dry-run

# 质检
python -m lora_captioner qc "/path/to/dataset" --trigger ohwx_char

# 批量查找替换 / 去禁用词 / 补触发词（默认预览，加 --apply 才写入）
python -m lora_captioner replace "/path/to/dataset" --remove "masterpiece, best quality" --prepend-trigger ohwx_char
python -m lora_captioner replace "/path/to/dataset" --remove "masterpiece, best quality" --prepend-trigger ohwx_char --apply
```

### 3. 独立工具脚本 (`scripts/`)

> 说明：网页工作台内置的「筛选工作台」（`lora_captioner/curation.py`）、`scripts/dedupe_images.py` 与 `scripts/auto_lora_metadata.py` 仅需 `Pillow` + 标准库；只有单独运行旧版脚本 `scripts/quality_filter.py` 时才需要安装下面的可选依赖。

```powershell
# 精确 (SHA-256) + 近似 (64-bit dHash) 去重（默认 dry-run 预览，不改动文件）
python scripts/dedupe_images.py --images ./datasets/raw --report ./datasets/reports/dedupe_report.csv
python scripts/dedupe_images.py --images ./datasets/raw --move-to ./datasets/raw/_dupes

# 通用写法（不绑定训练器，默认 dry-run）：直接读取 LoRA + 数据集 .txt 写入 __metadata__
python scripts/auto_lora_metadata.py /path/to/my_lora.safetensors --dataset ./datasets/final/my_run/train --val-dataset ./datasets/final/my_run/val
# 写入并启用本地 VLM 结合样图润色描述（自动读取 config.local.json；可用 --extra-instructions 让 VLM 着重强调指定方面）
python scripts/auto_lora_metadata.py /path/to/my_lora.safetensors --dataset ./datasets/final/my_run/train --samples /path/to/samples --use-vlm --disable-reasoning --extra-instructions "Emphasize lighting mood and fabric textures." --apply
# 可选：OneTrainer 工作目录 + 本地 VLM 总结（自动读取 config、step/epoch、concepts 与 samples/）
python scripts/auto_lora_metadata.py /path/to/my_lora.safetensors --workspace /path/to/trainer/workspace/my_run --dataset ./datasets/final/my_run/train --val-dataset ./datasets/final/my_run/val --use-vlm --disable-reasoning --apply

# 对比多个 LoRA 的权重改动范数 (||B @ A||_F；需安装 torch 与 safetensors)
python scripts/check_lora_norm.py /path/to/lora_a.safetensors /path/to/lora_b.safetensors

# 旧版独立 CLI 初筛（可选依赖：opencv-python, numpy, requests）
pip install -e ".[filter]"

# 1. 计算锐度指标 + 调用 VLM 结构化质检 -> datasets/reports/curation_report.csv
python scripts/quality_filter.py --images ./datasets/raw --out ./datasets/reports/curation_report.csv --api-url http://127.0.0.1:11434/v1 --model qwen2.5vl:7b

# 2. 按 CSV 分类并生成离线 HTML 点选页 -> datasets/review/review_gallery.html（加 --lang zh 生成 review_gallery_zh.html，或 --lang both 同时生成）
python scripts/build_review_gallery.py --csv ./datasets/reports/curation_report.csv --images ./datasets/raw --out ./datasets/review

# 3. 导出 train/val 目录与 .txt 标注 -> datasets/final/
python scripts/build_review_gallery.py --csv ./datasets/reports/curation_report.csv --images ./datasets/raw --apply ./selection.json --dataset-out ./datasets/final
```

`auto_lora_metadata.py` 兼容任意训练器（如 kohya_ss / sd-scripts、ai-toolkit、OneTrainer）：会直接解析 `.safetensors` header 实测 `lora_rank` 与是否含 text encoder 权重，统计 `train`/`val` 张数并自动识别占比 ≥ 70% 的 `trigger_word`；传入 `--workspace` 时可额外自动读取 OneTrainer 的 `config/*.json` 与 `backup/*/meta.json`（也可直接用 `--trainer` / `--samples` 指定）。默认内置原子写入器直接更新 `__metadata__`（若存在或通过 `--set-meta-script` 指定了 OneTrainer 的 `set_lora_metadata.py`，则自动复用它），不修改权重 payload，且默认不写入任何本地绝对路径（`--embed-config` 需显式开启）。

`check_lora_norm.py` 利用恒等式 `sqrt(sum((B^T B) * (A A^T)))` 计算所有 `lora_A`/`lora_B`（或 `lora_down`/`lora_up`）层对的 Frobenius 范数 `||B @ A||_F`，无需展开完整大矩阵即可横向对比同一底模下不同检查点的权重改动幅度。注意：该指标只反映改动“推力”而非画质或过拟合本身；若 `alpha != rank`，实际生效幅度需再乘上 `alpha / rank`。

完整筛选流程说明见 [scripts/curation_guide_zh.md](./scripts/curation_guide_zh.md)（[English](./scripts/curation_guide.md)）。

## 自定义预设

你可以直接在网页工作台中新建、复制、编辑或删除自定义预设：在 **批量打标** 弹窗点击 **存为新预设** 或 **管理预设**。改动会原子写入 `presets.local.json`（已被 `.gitignore` 忽略），CLI 与网页端共用同一份配置。

也可以手动将 `presets.example.json` 复制为 `presets.local.json` 编辑。若 `id` 与内置预设相同，将优先使用本地覆盖（删除覆盖后会自动恢复内置默认）。

## 目录结构

```text
lora_captioner/
├── config.py        # 配置读写、URL 规范化、API Key 脱敏、筛选偏好持久化
├── presets.py       # Krea 2 / MOSS-Image 自然语言预设 + presets.local.json 加载
├── image_utils.py   # 目录扫描、安全路径校验、EXIF/RGB 处理、VLM 编码与缩略图
├── vlm_client.py    # 零第三方依赖 OpenAI 兼容 VLM 客户端（urllib.request）
├── text_utils.py    # 输出清洗、Trigger 硬拼接、原子写 .txt、质检与批量编辑
├── engine.py        # 无状态批量打标引擎
├── prep.py          # 零依赖去重聚类、均衡抽样、副本导出与隔离移动辅助
├── face_filter.py   # 可选 InsightFace / ArcFace 人脸筛查插件
├── curation.py      # 内置锐度/VLM 质检引擎、分桶、标记、CSV/meta 读写与导出
├── lora_metadata.py # 通用 safetensors metadata 解析、VLM 总结与原子写入器
├── i18n.py          # 请求级双语后端提示辅助（en / zh-CN）
├── cli.py           # CLI 入口
└── web/             # FastAPI 后端 + 原生 HTML/CSS/JS 工作台（含 i18n.js 中英双语）
scripts/             # 独立工具脚本（dedupe_images.py、auto_lora_metadata.py、check_lora_norm.py）与旧版初筛/点选脚本
datasets/            # 本地数据工作目录，已加入 .gitignore（raw/, reports/, review/, final/）
tests/               # 单元测试与端到端 API 测试（无需联网或监听端口）
```

## 运行测试

```powershell
python -m unittest discover -s tests -v
```

## 开源协议

[MIT](./LICENSE)
