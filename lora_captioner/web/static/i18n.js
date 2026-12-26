(function () {
  const STORAGE_KEY = "lora_captioner.lang";
  const SUPPORTED = ["zh-CN", "en"];

  const DICTS = {
    "zh-CN": {
      // Meta & Topbar
      "page.title": "LoRA Captioner · 本地画廊",
      "mode.aria": "工作模式",
      "mode.caption": "打标画廊",
      "mode.curation": "筛选工作台",
      "mode.metadata": "LoRA 元数据",
      "topbar.folderPlaceholder": "粘贴图片数据集目录路径，如 /path/to/my_lora",
      "topbar.browse": "浏览",
      "topbar.browseTitle": "选择文件夹",
      "topbar.recursive": "子目录",
      "topbar.recursiveTitle": "递归扫描子目录",
      "topbar.open": "打开",
      "topbar.refresh": "刷新",
      "topbar.refreshTitle": "重新扫描当前目录（同步磁盘新增/删除/外部修改）",
      "topbar.batchCaption": "批量打标",
      "topbar.qcBulk": "质检 / 批改",
      "topbar.curationRun": "开始质检 / CSV",
      "topbar.curationExport": "导出数据集 / 分桶",
      "topbar.settings": "设置",
      "topbar.langTitle": "切换界面语言 (中文 / English)",

      // Job Banner
      "job.stop": "停止",
      "job.status.running": "运行中",
      "job.status.done": "已完成",
      "job.status.cancelled": "已停止",
      "job.status.error": "出错",
      "job.stats": "成功 {done} · 跳过 {skipped} · 失败 {failed} · {elapsed}s",

      // Caption Workspace
      "filter.all": "全部",
      "filter.missing": "未标",
      "filter.ok": "正常",
      "filter.issue": "异常",
      "caption.searchPlaceholder": "搜索文件名或标注内容...",
      "caption.emptyFolder": "打开一个文件夹开始浏览与打标",
      "caption.noMatch": "当前筛选无匹配图片",
      "viewer.noneSelected": "未选择图片",
      "viewer.prev": "← 上一张",
      "viewer.prevTitle": "快捷键 ←",
      "viewer.next": "下一张 →",
      "viewer.nextTitle": "快捷键 →",
      "viewer.selectHint": "从左侧选择图片预览",
      "editor.header": "标注内容 (.txt)",
      "editor.triggerPlaceholder": "如 ohwx_char（用于校验与打标）",
      "editor.insertPrefix": "插前缀",
      "editor.insertPrefixTitle": "在开头插入触发词",
      "editor.textareaPlaceholder": "在这里编辑英文自然语言标注...（Ctrl+S 保存，Ctrl+Enter 保存并下一张）",
      "editor.revert": "撤销",
      "editor.save": "保存",
      "editor.saveNext": "保存并下一张",
      "editor.delete": "删除原图",
      "editor.deleteTitle": "永久物理删除磁盘上的图片及同名 .txt（不可恢复）",
      "editor.recaptionOne": "VLM 重打当前图",
      "editor.recaptionRunning": "正在调用 VLM...",
      "editor.hint": "快捷键：Ctrl+S 保存 · Ctrl+Enter 保存并下一张 · Alt+←/→ 切图",
      "status.ok": "正常",
      "status.missing": "未标注",
      "charCount": "{n} chars{dirty}",
      "listSep": "、",

      // Issue Labels
      "issue.missing_txt": "缺 .txt",
      "issue.empty": "空文件",
      "issue.contains_cjk": "含中日韩字符",
      "issue.missing_trigger": "缺触发词",
      "issue.raw_markup": "含残留标记",
      "issue.too_short": "过短",
      "issue.too_long": "过长",

      // Curation Workspace
      "cur.dec.all": "全部",
      "cur.dec.train": "Train",
      "cur.dec.val": "Val",
      "cur.dec.skip": "Skip",
      "cur.dec.unset": "未标",
      "cur.framingAll": "全部景别",
      "cur.framingTitle": "按景别筛选",
      "cur.angleAll": "全部角度",
      "cur.angleTitle": "按角度筛选",
      "cur.noBlur": "无模糊",
      "cur.noWm": "无水印",
      "cur.dupRes": "重复分辨率",
      "cur.onlyMatch": "仅主题匹配",
      "cur.scoreTitle": "最低主题匹配分",
      "cur.scoreAll": "全部分数",
      "cur.score3": "≥3 分",
      "cur.score4": "≥4 分",
      "cur.score5": "5 分",
      "cur.searchPlaceholder": "搜索路径 / 备注 / 初标...",
      "cur.bulk": "批量",
      "cur.bulkTrain": "全 Train",
      "cur.bulkTrainTitle": "将当前筛选结果全部设为 Train",
      "cur.bulkSkip": "全 Skip",
      "cur.bulkSkipTitle": "将当前筛选结果全部设为 Skip",
      "cur.bulkClear": "清标记",
      "cur.bulkClearTitle": "清除当前筛选结果的标记",
      "cur.autoVal": "抽 Val",
      "cur.autoValTitle": "从干净 Train 中按景别/角度分层抽选 Val",
      "cur.matrixSummary": "景别 × 角度分布（点击单元格筛选）",
      "cur.matrixCorner": "景\\角",
      "cur.emptyFolder": "打开图片目录后切换到筛选工作台",
      "cur.noMatch": "当前筛选无匹配图片",
      "cur.inspectorHeader": "筛选判定 & VLM 质检报告",
      "cur.progressSummary": "{checked} / {total} 已质检",
      "cur.btnTrainTitle": "快捷键 T",
      "cur.btnValTitle": "快捷键 V",
      "cur.btnSkipTitle": "快捷键 S",
      "cur.btnClear": "清除",
      "cur.btnClearTitle": "清除标记",
      "cur.autoNext": "标记后自动下一张",
      "cur.sharpLabel": "锐度阈值",
      "cur.sharpApply": "重分桶",
      "cur.noteHeader": "主题匹配说明 (match_reason) & 质检备注 (note)",
      "cur.captionHeader": "VLM 初标描述 (caption)",
      "cur.recheckOne": "重新质检当前图",
      "cur.refresh": "刷新列表",
      "cur.hint": "快捷键：T Train · V Val · S Skip · ←/→ 切图 · 点击图片缩放",
      "cur.pendingBadge": "待检",
      "cur.meta.status": "状态",
      "cur.meta.unchecked": "尚未质检（点右上角「开始质检」）",
      "cur.meta.res": "分辨率",
      "cur.meta.sharp": "锐度",
      "cur.meta.sharpCenter": "锐度 (中心60%)",
      "cur.meta.bucket": "分组桶",
      "cur.meta.targetMatch": "主题匹配",
      "cur.meta.matched": "匹配",
      "cur.meta.mismatch": "不符",
      "cur.meta.score": "匹配评分",
      "cur.meta.framing": "景别 (framing)",
      "cur.meta.angle": "角度 (angle)",
      "cur.meta.resCluster": "分辨率 / 同簇",
      "cur.meta.cropped": "裁切/遮挡",
      "cur.meta.blur": "模糊/伪影",
      "cur.meta.watermark": "水印/文字",
      "cur.yes": "是",
      "cur.no": "否",
      "cur.matchReasonPrefix": "匹配说明：{text}",
      "cur.notePrefix": "备注：{text}",
      "cur.noNote": "（无备注）",
      "cur.noCaption": "（无初标）",

      // Buckets
      "bucket.all": "全部",
      "bucket.train_candidates": "候选",
      "bucket.check_low_sharp": "低锐度",
      "bucket.target_mismatch": "主题不符",
      "bucket.check_cropped_rescue": "裁切待救",
      "bucket.back_watermark_candidates": "背面水印",
      "bucket.edge_watermark_backup": "边缘水印",
      "bucket.clean_watermark_rescue": "仅水印待审",
      "bucket.rejected": "淘汰",
      "bucket.unchecked": "未质检",
      "bucket.skipped": "跳过/失败",

      // Batch Modal
      "batch.title": "批量自动打标",
      "batch.preset": "打标预设",
      "batch.trigger": "Trigger Word（Python 硬拼接，防漏写）",
      "batch.triggerPlaceholder": "留空则不插入",
      "batch.triggerMode": "Trigger 插入方式",
      "batch.triggerMode.prefix": "前缀硬拼接（trigger, ...）",
      "batch.triggerMode.placeholder": "占位符模式（无则回退前缀）",
      "batch.triggerMode.none": "不自动插入",
      "batch.concurrency": "并发数（本地单卡建议 1）",
      "batch.extra": "额外补充指令（可选）",
      "batch.extraPlaceholder": "例如：Do not describe hair color or eye color. Focus on clothing and lighting.",
      "batch.systemPrompt": "System Prompt（默认使用所选预设，可临时微调）",
      "batch.overwrite": "覆盖已有非空 .txt（默认关闭，断点续跑跳过已标图）",
      "batch.onlyMissing": "仅运行当前筛选为“未标/异常”的图",
      "batch.cancel": "取消",
      "batch.start": "开始批量打标",
      "batch.saveAsPreset": "存为新预设",
      "batch.saveAsPresetTitle": "将当前 System Prompt 保存为 presets.local.json 中的自定义预设",

      // Tools Modal
      "tools.title": "质检与批量词条编辑",
      "tools.tabQc": "质检报告",
      "tools.tabBulk": "批量查找替换 / 补前缀",
      "tools.runQc": "重新质检",
      "tools.qcSummary": "共 {total} 张 · 已标 {captioned} · 问题 {issues}",
      "tools.qcClean": "未发现问题，全部标注干净！",
      "tools.find": "查找内容",
      "tools.findPlaceholder": "留空则跳过替换",
      "tools.replace": "替换为",
      "tools.prepend": "补全 Trigger 前缀（防重）",
      "tools.prependPlaceholder": "如 ohwx_char",
      "tools.remove": "删除禁用词（逗号分隔）",
      "tools.removePlaceholder": "如 masterpiece, best quality, 8k",
      "tools.regex": "使用正则表达式",
      "tools.preview": "预览改动",
      "tools.apply": "确认写入所有改动",
      "tools.bulkSummaryPreview": "预览：扫描 {scanned}，将修改 {changed} 条",
      "tools.bulkSummaryApplied": "已写入：扫描 {scanned}，已修改 {changed} 条",

      // Settings Modal
      "settings.title": "VLM 接口与默认设置",
      "settings.apiUrl": "API URL（OpenAI 兼容，如 Ollama / LM Studio / vLLM）",
      "settings.apiKey": "API Key（本地一般填 EMPTY）",
      "settings.apiKeySaved": "已保存（留空保留原 Key，填 EMPTY 清除）",
      "settings.model": "模型名（Model ID）",
      "settings.modelPlaceholder": "如 qwen2.5vl:7b",
      "settings.detect": "探测",
      "settings.detecting": "探测中",
      "settings.defaultPreset": "默认预设",
      "settings.maxSide": "送检图最长边 px（0=原图，原文件永不修改）",
      "settings.concurrency": "默认并发数",
      "settings.temperature": "Temperature",
      "settings.maxTokens": "Max Tokens",
      "settings.timeout": "超时秒数",
      "settings.close": "关闭",
      "settings.save": "保存设置",
      "settings.tabVlm": "VLM 接口",
      "settings.tabPresets": "自定义预设",
      "presets.hint": "写入项目根目录 presets.local.json（已加入 .gitignore），CLI 与网页端共用。",
      "presets.new": "+ 新建",
      "presets.source.builtin": "内置",
      "presets.source.custom": "自定义",
      "presets.source.override": "已覆盖",
      "presets.id": "Preset ID（字母/数字/_/-）",
      "presets.idPlaceholder": "如 my_style_custom",
      "presets.name": "显示名称",
      "presets.namePlaceholder": "如 自定义 · 胶片人像",
      "presets.family": "底模系列",
      "presets.category": "类别",
      "presets.description": "简短说明（可选）",
      "presets.systemPrompt": "System Prompt",
      "presets.userPrompt": "User Prompt（留空使用默认）",
      "presets.duplicate": "复制为自定义",
      "presets.save": "保存预设",
      "presets.delete": "删除预设",
      "presets.restore": "恢复内置",
      "presets.builtinReadonly": "内置预设只读；点击「复制为自定义」可基于它创建新预设，或手动保留相同 ID 进行覆盖。",
      "toast.presetSaved": "已保存预设「{name}」到 presets.local.json",
      "toast.presetDeleted": "已删除自定义预设「{id}」",
      "toast.presetRestored": "已移除本地覆盖，恢复内置预设「{id}」",
      "confirm.deletePreset": "确定从 presets.local.json 中删除自定义预设「{name}」({id}) 吗？",
      "confirm.restorePreset": "确定移除「{id}」的本地覆盖并恢复内置默认内容吗？",

      // Curation Run Modal
      "curRun.title": "VLM 质检任务 & 报告 CSV",
      "curRun.csvLabel": "本次任务报告 CSV 路径（不同主题用不同 CSV，自动配对独立的 .selection.json）",
      "curRun.loadCsv": "仅载入 CSV",
      "curRun.baseCsvLabel": "可选：底表 CSV（跳过底表里已判低清/模糊/裁切的硬伤图，加速新主题重筛）",
      "curRun.baseCsvPlaceholder": "留空则全部按当前标准检查，如 datasets/reports/base_2048.csv",
      "curRun.preset": "筛选预设（自动持久化）",
      "curRun.minSide": "最小短边 px（低于此值标 low_res 跳过）",
      "curRun.maxSide": "送检 & 锐度归一化最长边 px（默认继承设置）",
      "curRun.sharpThreshold": "锐度阈值（train_candidates 下限）",
      "curRun.concurrency": "并发数（默认继承设置，单卡建议 1）",
      "curRun.maxTokens": "Max Tokens（默认继承设置）",
      "curRun.recursive": "递归扫描子目录",
      "curRun.disableReasoning": "禁用思考模式 (reasoning_effort=none)",
      "curRun.overwrite": "覆盖已有 CSV 记录（否则断点续跑）",
      "curRun.extraLabel": "主题目标 / 额外筛选标准（自动持久化，刷新不丢失）",
      "curRun.savedTemplatesTitle": "选择已保存的筛选标准模板",
      "curRun.savedEmpty": "暂无已保存标准",
      "curRun.savedCount": "已保存标准（{n}）…",
      "curRun.saveCurrent": "保存当前",
      "curRun.saveCurrentTitle": "将当前预设与筛选标准存为可复用模板",
      "curRun.deleteTpl": "删除",
      "curRun.deleteTplTitle": "删除选中的已保存模板",
      "curRun.extraPlaceholder": "例如：仅筛选主体特写、自然光线、无重水印；在 note 中写明水印位置与大小。",
      "curRun.restoreMeta": "恢复报告标准",
      "curRun.metaMatch": "当前标准与报告元信息一致{time}",
      "curRun.metaDiff": "当前输入与该报告上次记录的标准不同{time}",
      "curRun.start": "开始质检",

      // Curation Export Modal
      "curExp.title": "导出数据集 / 分桶文件夹",
      "curExp.tabSplit": "导出 Train / Val",
      "curExp.tabBuckets": "按分组桶导出文件夹",
      "curExp.counts": "当前已标记：Train {train} · Val {val} · Skip {skip}",
      "curExp.outDir": "导出目录（将自动创建 train/ 与 val/ 子目录，原图永不改动）",
      "curExp.copyMode": "文件模式",
      "curExp.modeCopy": "copy（复制，最安全）",
      "curExp.modeHardlink": "hardlink（硬链接，省空间）",
      "curExp.modeHardlinkBuckets": "hardlink（硬链接，不占双倍空间）",
      "curExp.writeCaptions": "同时导出 CSV 初标 .txt",
      "curExp.openTrain": "打开 train 目录去打标",
      "curExp.confirmSplit": "确认导出 Train/Val",
      "curExp.bucketsHint": "按当前分组桶复制或硬链接到独立子文件夹（例如只导出「边缘水印 / 仅水印待审」去批量消水印）。原图保持不动。",
      "curExp.bucketsOutDir": "输出目录（默认 datasets/review/目录名）",
      "curExp.bucketsSelect": "选择要导出的分组桶：",
      "curExp.confirmBuckets": "确认导出分桶文件夹",
      "curExp.splitDone": "导出完成！Train: {train} 张 · Val: {val} 张 -> {dir}",
      "curExp.bucketsDone": "已导出 {total} 张（{mode}）-> {dir}\n{parts}",

      // Toasts, Confirms, Prompts
      "err.requestFailed": "请求失败 (HTTP {status})",
      "err.initFailed": "初始化失败: {msg}",
      "toast.enterFolder": "请输入文件夹路径",
      "toast.openedFolder": "已打开 {n} 张图片",
      "toast.refreshedFolder": "已刷新：共 {n} 张图片",
      "toast.saved": "已保存 {name}",
      "toast.recaptioned": "已重打 {name} ({sec}s)",
      "toast.openFolderFirst": "请先打开图片文件夹",
      "toast.noMissingOrIssue": "当前没有未标或异常的图片",
      "toast.enterTriggerFirst": "请先填入 Trigger Word",
      "toast.cancelSent": "已发送停止信号...",
      "toast.settingsSaved": "设置已保存",
      "toast.modelsFound": "探测到 {n} 个模型",
      "toast.bulkApplied": "批量修改完成，共更新 {n} 个文件",
      "toast.batchDone": "批量完成：成功 {done}，跳过 {skipped}，失败 {failed}",
      "toast.batchStatus": "批量任务状态：{status}",
      "toast.curDone": "质检完成：成功 {done}，跳过/低清 {skipped}，失败 {failed}",
      "toast.curStatus": "质检任务状态：{status}",
      "toast.curListEmpty": "当前筛选列表为空",
      "toast.curBulkUpdated": "已批量更新 {n} 张 -> {label}",
      "toast.curNoValEligible": "没有符合条件的干净 Train 图（需无水印、无裁切、无模糊）",
      "toast.curAutoValDone": "已分层抽选 {n} 张作为 Val（请顺便确认未与 Train 撞同套连拍）",
      "toast.curEnterExtraPrompt": "请先填写主题目标 / 额外筛选标准",
      "toast.curTplUpdated": "已更新模板「{name}」",
      "toast.curTplSaved": "已保存模板「{name}」",
      "toast.curTplDeleted": "已删除模板「{name}」",
      "toast.curMetaRestored": "已恢复该报告记录的筛选标准",
      "toast.curCsvLoaded": "已载入 CSV：{checked} / {total} 张已匹配{tail}",
      "toast.curCsvMetaRestoredTail": "（已回填该报告筛选标准）",
      "toast.deleted": "已永久删除 {path}{extra}",
      "toast.deletedSidecar": "（含同名 .txt）",
      "toast.selectBucketFirst": "请至少勾选一个分组桶",
      "toast.exportedBuckets": "已导出分桶共 {n} 张",
      "toast.exportedSplit": "已导出 Train {train} / Val {val}",
      "confirm.unsavedSwitch": "当前标注有未保存修改，确定切换吗？",
      "confirm.bulkDecision": "确定将当前筛选出的 {n} 张图片批量设为「{label}」吗？",
      "confirm.clearLabel": "清除标记",
      "confirm.deleteTpl": "确定删除已保存的筛选标准模板「{name}」吗？",
      "confirm.deleteCaption": "确定要永久物理删除磁盘上的图片吗？\n\n{path}\n\n此操作不可恢复（若存在同名 .txt 标注也会一并删除），并会同步从筛选报告与标记中移除。",
      "confirm.deleteCuration": "确定要永久物理删除磁盘上的图片吗？\n\n{path}\n\n此操作不可恢复（若存在同名 .txt 标注也会一并删除），并会同步从当前 CSV 报告与标记中移除。",
      "prompt.autoVal": "将从 {eligible} 张干净 Train 图中，按景别×角度分层优先选锐度更高的图作为 Val。\n请输入要抽取的 Val 张数：",
      "prompt.saveTpl": "给这套筛选标准起个简短名称（同名将覆盖更新）：",
      "meta.scanPlaceholder": "粘贴 .safetensors 文件或 LoRA 目录，如 /path/to/loras",
      "meta.scan": "扫描",
      "meta.filterMissing": "缺描述",
      "meta.filterConfig": "含内嵌配置",
      "meta.emptyList": "输入 .safetensors 文件或目录并点击扫描",
      "meta.noMatch": "当前筛选无匹配 LoRA",
      "meta.noneSelected": "未选择 LoRA",
      "meta.reload": "重新读取",
      "meta.save": "写入 .safetensors",
      "meta.saving": "写入中...",
      "meta.fieldTitle": "标题 (modelspec.title)",
      "meta.fieldTrigger": "触发词 (trigger_word)",
      "meta.fieldWeight": "推荐权重 (recommended_weight)",
      "meta.fieldResolution": "分辨率 (modelspec.resolution)",
      "meta.fieldArch": "架构（只读）",
      "meta.fieldDesc": "能力描述 (modelspec.description)",
      "meta.descPlaceholder": "2-3 句讲清楚这个 LoRA 能生成什么（不必重复训练超参数）...",
      "meta.fieldUsage": "使用提示 (modelspec.usage_hint)",
      "meta.usagePlaceholder": "触发词 + 建议搭配的具体 prompt 维度...",
      "meta.stripConfig": "写入时同时移除内嵌训练配置（去除可能包含本机路径的字段）",
      "meta.techFields": "其余元数据与训练字段（hash 等只读字段自动保留）",
      "meta.genHeader": "自动提取 & VLM 总结预览",
      "meta.genHint": "生成结果仅填入中间表单供你审阅修改，不会直接写入磁盘。",
      "meta.wsLabel": "训练工作目录（可选，如 OneTrainer workspace）",
      "meta.dsLabel": "训练集目录（可选，含 .txt 标注）",
      "meta.valDsLabel": "验证集目录（可选）",
      "meta.samplesLabel": "样图目录（可选，默认 <workspace>/samples）",
      "meta.trainerLabel": "训练器标签（可选，如 kohya_ss / ai-toolkit）",
      "meta.maxCaps": "抽样标注数 (0=全量)",
      "meta.maxSamples": "抽样样图数",
      "meta.extractOnly": "仅提取事实",
      "meta.generateVlm": "VLM 生成预览",
      "meta.generating": "生成中...",
      "meta.toastScanned": "已扫描到 {n} 个 LoRA 文件",
      "meta.toastGenerated": "已生成预览（未写盘）：{caps} 条标注 · {samps} 张样图",
      "meta.toastSaved": "已写入 metadata：{name}",
      "meta.toastSelectFirst": "请先选择左侧一个 .safetensors 文件",
      "meta.confirmStripConfig": "确定写入 metadata 并同时永久移除以下字段吗？（权重和 hash 不会改变）\n\n{keys}",
      "meta.removeFromListTitle": "仅从列表移除（不删除磁盘文件）",
      "meta.rootsSummary": "常用根目录（选 LoRA 时自动匹配路径）",
      "meta.wsRootLabel": "训练工作根目录",
      "meta.dsRootLabel": "数据集根目录",
      "meta.autoMatch": "按根目录自动匹配当前模型",
      "meta.toastMatched": "已自动匹配：{fields}",
      "meta.toastNoMatch": "未在根目录中找到匹配目录",
      "meta.toastRootsFirst": "请先在「常用根目录」里填至少一个根目录",
    },

    en: {
      // Meta & Topbar
      "page.title": "LoRA Captioner · Local Gallery",
      "mode.aria": "Workspace Mode",
      "mode.caption": "Caption Gallery",
      "mode.curation": "Curation",
      "mode.metadata": "LoRA Metadata",
      "topbar.folderPlaceholder": "Paste image dataset folder path, e.g. /path/to/my_lora",
      "topbar.browse": "Browse",
      "topbar.browseTitle": "Choose folder",
      "topbar.recursive": "Subdirs",
      "topbar.recursiveTitle": "Scan subdirectories recursively",
      "topbar.open": "Open",
      "topbar.refresh": "Refresh",
      "topbar.refreshTitle": "Rescan current folder to sync added, deleted, or externally edited files",
      "topbar.batchCaption": "Batch Caption",
      "topbar.qcBulk": "QC / Bulk Edit",
      "topbar.curationRun": "Run QC / CSV",
      "topbar.curationExport": "Export / Buckets",
      "topbar.settings": "Settings",
      "topbar.langTitle": "Switch UI language (中文 / English)",

      // Job Banner
      "job.stop": "Stop",
      "job.status.running": "Running",
      "job.status.done": "Done",
      "job.status.cancelled": "Stopped",
      "job.status.error": "Error",
      "job.stats": "OK {done} · Skipped {skipped} · Failed {failed} · {elapsed}s",

      // Caption Workspace
      "filter.all": "All",
      "filter.missing": "Empty",
      "filter.ok": "OK",
      "filter.issue": "Issue",
      "caption.searchPlaceholder": "Search filename or caption...",
      "caption.emptyFolder": "Open a folder to browse and caption images",
      "caption.noMatch": "No images match current filter",
      "viewer.noneSelected": "No image selected",
      "viewer.prev": "← Prev",
      "viewer.prevTitle": "Shortcut ←",
      "viewer.next": "Next →",
      "viewer.nextTitle": "Shortcut →",
      "viewer.selectHint": "Select an image on the left to preview",
      "editor.header": "Caption (.txt)",
      "editor.triggerPlaceholder": "e.g. ohwx_char (used for QC & captioning)",
      "editor.insertPrefix": "Prepend",
      "editor.insertPrefixTitle": "Insert trigger word at start",
      "editor.textareaPlaceholder": "Edit English natural-language caption here... (Ctrl+S save, Ctrl+Enter save & next)",
      "editor.revert": "Revert",
      "editor.save": "Save",
      "editor.saveNext": "Save & Next",
      "editor.delete": "Delete",
      "editor.deleteTitle": "Permanently delete image and sidecar .txt from disk (irreversible)",
      "editor.recaptionOne": "Re-caption with VLM",
      "editor.recaptionRunning": "Calling VLM...",
      "editor.hint": "Shortcuts: Ctrl+S Save · Ctrl+Enter Save & Next · Alt+←/→ Navigate",
      "status.ok": "OK",
      "status.missing": "Missing",
      "charCount": "{n} chars{dirty}",
      "listSep": ", ",

      // Issue Labels
      "issue.missing_txt": "Missing .txt",
      "issue.empty": "Empty",
      "issue.contains_cjk": "Contains CJK",
      "issue.missing_trigger": "Missing trigger",
      "issue.raw_markup": "Raw markup",
      "issue.too_short": "Too short",
      "issue.too_long": "Too long",

      // Curation Workspace
      "cur.dec.all": "All",
      "cur.dec.train": "Train",
      "cur.dec.val": "Val",
      "cur.dec.skip": "Skip",
      "cur.dec.unset": "Unset",
      "cur.framingAll": "All framing",
      "cur.framingTitle": "Filter by framing",
      "cur.angleAll": "All angles",
      "cur.angleTitle": "Filter by camera angle",
      "cur.noBlur": "No blur",
      "cur.noWm": "No watermark",
      "cur.dupRes": "Dup res",
      "cur.onlyMatch": "Target match",
      "cur.scoreTitle": "Minimum target score",
      "cur.scoreAll": "All scores",
      "cur.score3": "≥3",
      "cur.score4": "≥4",
      "cur.score5": "5",
      "cur.searchPlaceholder": "Search path / note / caption...",
      "cur.bulk": "Bulk",
      "cur.bulkTrain": "All Train",
      "cur.bulkTrainTitle": "Mark all filtered images as Train",
      "cur.bulkSkip": "All Skip",
      "cur.bulkSkipTitle": "Mark all filtered images as Skip",
      "cur.bulkClear": "Clear",
      "cur.bulkClearTitle": "Clear marks for all filtered images",
      "cur.autoVal": "Pick Val",
      "cur.autoValTitle": "Stratified Val sampling from clean Train images",
      "cur.matrixSummary": "Framing × Angle matrix (click cell to filter)",
      "cur.matrixCorner": "F\\A",
      "cur.emptyFolder": "Open an image folder and switch to Curation",
      "cur.noMatch": "No images match current filter",
      "cur.inspectorHeader": "Triage & VLM QC Report",
      "cur.progressSummary": "{checked} / {total} checked",
      "cur.btnTrainTitle": "Shortcut T",
      "cur.btnValTitle": "Shortcut V",
      "cur.btnSkipTitle": "Shortcut S",
      "cur.btnClear": "Clear",
      "cur.btnClearTitle": "Clear mark",
      "cur.autoNext": "Auto-advance after marking",
      "cur.sharpLabel": "Sharpness",
      "cur.sharpApply": "Re-bucket",
      "cur.noteHeader": "Match Reason (match_reason) & QC Note (note)",
      "cur.captionHeader": "VLM Draft Caption (caption)",
      "cur.recheckOne": "Re-check Image",
      "cur.refresh": "Refresh",
      "cur.hint": "Shortcuts: T Train · V Val · S Skip · ←/→ Navigate · Click image to zoom",
      "cur.pendingBadge": "NEW",
      "cur.meta.status": "Status",
      "cur.meta.unchecked": "Not checked yet (click Run QC / CSV)",
      "cur.meta.res": "Resolution",
      "cur.meta.sharp": "Sharpness",
      "cur.meta.sharpCenter": "Sharpness (center 60%)",
      "cur.meta.bucket": "Bucket",
      "cur.meta.targetMatch": "Target match",
      "cur.meta.matched": "Yes",
      "cur.meta.mismatch": "No",
      "cur.meta.score": "Target score",
      "cur.meta.framing": "Framing",
      "cur.meta.angle": "Angle",
      "cur.meta.resCluster": "Resolution / cluster",
      "cur.meta.cropped": "Cropped / occluded",
      "cur.meta.blur": "Blur / artifacts",
      "cur.meta.watermark": "Watermark / text",
      "cur.yes": "Yes",
      "cur.no": "No",
      "cur.matchReasonPrefix": "Match: {text}",
      "cur.notePrefix": "Note: {text}",
      "cur.noNote": "(no note)",
      "cur.noCaption": "(no draft caption)",

      // Buckets
      "bucket.all": "All",
      "bucket.train_candidates": "Candidates",
      "bucket.check_low_sharp": "Low Sharp",
      "bucket.target_mismatch": "Mismatch",
      "bucket.check_cropped_rescue": "Cropped",
      "bucket.back_watermark_candidates": "Back WM",
      "bucket.edge_watermark_backup": "Edge WM",
      "bucket.clean_watermark_rescue": "WM Rescue",
      "bucket.rejected": "Rejected",
      "bucket.unchecked": "Unchecked",
      "bucket.skipped": "Skipped/Err",

      // Batch Modal
      "batch.title": "Batch Auto-Caption",
      "batch.preset": "Caption Preset",
      "batch.trigger": "Trigger Word (enforced in Python)",
      "batch.triggerPlaceholder": "Leave blank to skip insertion",
      "batch.triggerMode": "Trigger Insertion Mode",
      "batch.triggerMode.prefix": "Prefix (trigger, ...)",
      "batch.triggerMode.placeholder": "Placeholder (fallback to prefix)",
      "batch.triggerMode.none": "Do not insert",
      "batch.concurrency": "Concurrency (1 recommended for local GPU)",
      "batch.extra": "Extra Instructions (optional)",
      "batch.extraPlaceholder": "e.g. Do not describe hair color or eye color. Focus on clothing and lighting.",
      "batch.systemPrompt": "System Prompt (loaded from preset, editable per run)",
      "batch.overwrite": "Overwrite existing non-empty .txt (off by default to resume)",
      "batch.onlyMissing": "Only run on currently Empty / Issue images",
      "batch.cancel": "Cancel",
      "batch.start": "Start Batch Caption",
      "batch.saveAsPreset": "Save as Preset",
      "batch.saveAsPresetTitle": "Save current System Prompt as a custom preset in presets.local.json",

      // Tools Modal
      "tools.title": "QC & Bulk Caption Edit",
      "tools.tabQc": "QC Report",
      "tools.tabBulk": "Find & Replace / Prepend",
      "tools.runQc": "Re-run QC",
      "tools.qcSummary": "{total} total · {captioned} captioned · {issues} with issues",
      "tools.qcClean": "No issues found — all captions look clean!",
      "tools.find": "Find",
      "tools.findPlaceholder": "Leave blank to skip replace",
      "tools.replace": "Replace with",
      "tools.prepend": "Prepend Trigger (deduped)",
      "tools.prependPlaceholder": "e.g. ohwx_char",
      "tools.remove": "Remove Phrases (comma-separated)",
      "tools.removePlaceholder": "e.g. masterpiece, best quality, 8k",
      "tools.regex": "Use regular expression",
      "tools.preview": "Preview Changes",
      "tools.apply": "Apply All Changes",
      "tools.bulkSummaryPreview": "Preview: scanned {scanned}, would change {changed}",
      "tools.bulkSummaryApplied": "Applied: scanned {scanned}, modified {changed}",

      // Settings Modal
      "settings.title": "VLM API & Default Settings",
      "settings.apiUrl": "API URL (OpenAI-compatible: Ollama / LM Studio / vLLM)",
      "settings.apiKey": "API Key (usually EMPTY for local)",
      "settings.apiKeySaved": "Saved (leave blank to keep, type EMPTY to clear)",
      "settings.model": "Model ID",
      "settings.modelPlaceholder": "e.g. qwen2.5vl:7b",
      "settings.detect": "Detect",
      "settings.detecting": "Detecting",
      "settings.defaultPreset": "Default Preset",
      "settings.maxSide": "Max Inference Side px (0=original, files never modified)",
      "settings.concurrency": "Default Concurrency",
      "settings.temperature": "Temperature",
      "settings.maxTokens": "Max Tokens",
      "settings.timeout": "Timeout (sec)",
      "settings.close": "Close",
      "settings.save": "Save Settings",
      "settings.tabVlm": "VLM API",
      "settings.tabPresets": "Custom Presets",
      "presets.hint": "Saved to presets.local.json (gitignored) and shared by both the CLI and Web Workbench.",
      "presets.new": "+ New",
      "presets.source.builtin": "Built-in",
      "presets.source.custom": "Custom",
      "presets.source.override": "Override",
      "presets.id": "Preset ID (letters/digits/_/-)",
      "presets.idPlaceholder": "e.g. my_style_custom",
      "presets.name": "Display Name",
      "presets.namePlaceholder": "e.g. Custom · Film Portrait",
      "presets.family": "Model Family",
      "presets.category": "Category",
      "presets.description": "Description (optional)",
      "presets.systemPrompt": "System Prompt",
      "presets.userPrompt": "User Prompt (blank uses default)",
      "presets.duplicate": "Duplicate as Custom",
      "presets.save": "Save Preset",
      "presets.delete": "Delete Preset",
      "presets.restore": "Restore Built-in",
      "presets.builtinReadonly": "Built-in presets are read-only; click Duplicate as Custom to create a new preset based on it, or keep the same ID to override locally.",
      "toast.presetSaved": "Saved preset \"{name}\" to presets.local.json",
      "toast.presetDeleted": "Deleted custom preset \"{id}\"",
      "toast.presetRestored": "Removed local override; restored built-in \"{id}\"",
      "confirm.deletePreset": "Delete custom preset \"{name}\" ({id}) from presets.local.json?",
      "confirm.restorePreset": "Remove local override for \"{id}\" and restore the built-in preset?",

      // Curation Run Modal
      "curRun.title": "VLM QC Job & Report CSV",
      "curRun.csvLabel": "Report CSV path (each theme uses its own CSV paired with .selection.json)",
      "curRun.loadCsv": "Load CSV",
      "curRun.baseCsvLabel": "Optional: Base CSV (skip hard-failed low-res/blur/cropped images to speed up re-screening)",
      "curRun.baseCsvPlaceholder": "Leave blank to check all images, e.g. datasets/reports/base_2048.csv",
      "curRun.preset": "Curation Preset (auto-saved)",
      "curRun.minSide": "Min Short Side px (smaller marked low_res)",
      "curRun.maxSide": "Max Side px for VLM & Sharpness Norm",
      "curRun.sharpThreshold": "Sharpness Threshold (train_candidates floor)",
      "curRun.concurrency": "Concurrency (1 recommended for local GPU)",
      "curRun.maxTokens": "Max Tokens (inherits Settings)",
      "curRun.recursive": "Scan subdirectories recursively",
      "curRun.disableReasoning": "Disable reasoning (reasoning_effort=none)",
      "curRun.overwrite": "Overwrite existing CSV rows (off to resume)",
      "curRun.extraLabel": "Target Criteria / Extra Prompt (auto-saved)",
      "curRun.savedTemplatesTitle": "Choose a saved criteria template",
      "curRun.savedEmpty": "No saved templates",
      "curRun.savedCount": "Saved ({n})…",
      "curRun.saveCurrent": "Save",
      "curRun.saveCurrentTitle": "Save current preset & criteria as a reusable template",
      "curRun.deleteTpl": "Delete",
      "curRun.deleteTplTitle": "Delete selected template",
      "curRun.extraPlaceholder": "e.g. Only keep close-ups with natural lighting and no heavy watermarks; describe watermark position & size in note.",
      "curRun.restoreMeta": "Restore CSV Criteria",
      "curRun.metaMatch": "Matches this report's saved criteria{time}",
      "curRun.metaDiff": "Differs from this report's last saved criteria{time}",
      "curRun.start": "Start QC",

      // Curation Export Modal
      "curExp.title": "Export Dataset / Bucket Folders",
      "curExp.tabSplit": "Export Train / Val",
      "curExp.tabBuckets": "Export by Bucket",
      "curExp.counts": "Marked: Train {train} · Val {val} · Skip {skip}",
      "curExp.outDir": "Output directory (creates train/ & val/, source images stay untouched)",
      "curExp.copyMode": "File Mode",
      "curExp.modeCopy": "copy (safest)",
      "curExp.modeHardlink": "hardlink (saves disk space)",
      "curExp.modeHardlinkBuckets": "hardlink (no extra disk space)",
      "curExp.writeCaptions": "Also export draft .txt captions from CSV",
      "curExp.openTrain": "Open train/ to caption",
      "curExp.confirmSplit": "Export Train/Val",
      "curExp.bucketsHint": "Copy or hardlink images into per-bucket folders (e.g. export only Edge WM / WM Rescue for batch cleanup). Originals are untouched.",
      "curExp.bucketsOutDir": "Output directory (default datasets/review/<folder>)",
      "curExp.bucketsSelect": "Select buckets to export:",
      "curExp.confirmBuckets": "Export Bucket Folders",
      "curExp.splitDone": "Export complete! Train: {train} · Val: {val} -> {dir}",
      "curExp.bucketsDone": "Exported {total} image(s) ({mode}) -> {dir}\n{parts}",

      // Toasts, Confirms, Prompts
      "err.requestFailed": "Request failed (HTTP {status})",
      "err.initFailed": "Initialization failed: {msg}",
      "toast.enterFolder": "Please enter a folder path",
      "toast.openedFolder": "Opened {n} image(s)",
      "toast.refreshedFolder": "Refreshed: {n} image(s)",
      "toast.saved": "Saved {name}",
      "toast.recaptioned": "Re-captioned {name} ({sec}s)",
      "toast.openFolderFirst": "Please open an image folder first",
      "toast.noMissingOrIssue": "No empty or flagged images found",
      "toast.enterTriggerFirst": "Please enter a Trigger Word first",
      "toast.cancelSent": "Stop signal sent...",
      "toast.settingsSaved": "Settings saved",
      "toast.modelsFound": "Found {n} model(s)",
      "toast.bulkApplied": "Bulk edit complete: updated {n} file(s)",
      "toast.batchDone": "Batch done: OK {done}, skipped {skipped}, failed {failed}",
      "toast.batchStatus": "Batch job status: {status}",
      "toast.curDone": "QC done: OK {done}, skipped/low-res {skipped}, failed {failed}",
      "toast.curStatus": "QC job status: {status}",
      "toast.curListEmpty": "Filtered list is empty",
      "toast.curBulkUpdated": "Updated {n} image(s) -> {label}",
      "toast.curNoValEligible": "No clean Train images available (need no watermark, crop, or blur)",
      "toast.curAutoValDone": "Selected {n} stratified Val image(s) (please check for duplicate shoots vs Train)",
      "toast.curEnterExtraPrompt": "Please enter target criteria / extra prompt first",
      "toast.curTplUpdated": "Updated template \"{name}\"",
      "toast.curTplSaved": "Saved template \"{name}\"",
      "toast.curTplDeleted": "Deleted template \"{name}\"",
      "toast.curMetaRestored": "Restored criteria saved with this report",
      "toast.curCsvLoaded": "Loaded CSV: {checked} / {total} matched{tail}",
      "toast.curCsvMetaRestoredTail": " (criteria restored from report)",
      "toast.deleted": "Permanently deleted {path}{extra}",
      "toast.deletedSidecar": " (including .txt)",
      "toast.selectBucketFirst": "Select at least one bucket",
      "toast.exportedBuckets": "Exported {n} image(s) into bucket folders",
      "toast.exportedSplit": "Exported Train {train} / Val {val}",
      "confirm.unsavedSwitch": "Current caption has unsaved changes. Switch anyway?",
      "confirm.bulkDecision": "Mark all {n} filtered image(s) as \"{label}\"?",
      "confirm.clearLabel": "Clear mark",
      "confirm.deleteTpl": "Delete saved criteria template \"{name}\"?",
      "confirm.deleteCaption": "Permanently delete this image from disk?\n\n{path}\n\nThis cannot be undone (sidecar .txt will also be deleted) and removes it from curation CSV/marks.",
      "confirm.deleteCuration": "Permanently delete this image from disk?\n\n{path}\n\nThis cannot be undone (sidecar .txt will also be deleted) and removes it from the current CSV/marks.",
      "prompt.autoVal": "Pick stratified Val images (prioritizing sharpness per framing×angle) from {eligible} clean Train images.\nEnter number of Val images:",
      "prompt.saveTpl": "Enter a short name for this criteria template (overwrites same name):",
      "meta.scanPlaceholder": "Paste .safetensors file or LoRA folder, e.g. /path/to/loras",
      "meta.scan": "Scan",
      "meta.filterMissing": "No Desc",
      "meta.filterConfig": "Has Config",
      "meta.emptyList": "Enter a .safetensors file or folder and click Scan",
      "meta.noMatch": "No matching LoRA files",
      "meta.noneSelected": "No LoRA selected",
      "meta.reload": "Reload",
      "meta.save": "Write .safetensors",
      "meta.saving": "Writing...",
      "meta.fieldTitle": "Title (modelspec.title)",
      "meta.fieldTrigger": "Trigger word (trigger_word)",
      "meta.fieldWeight": "Recommended weight (recommended_weight)",
      "meta.fieldResolution": "Resolution (modelspec.resolution)",
      "meta.fieldArch": "Architecture (read-only)",
      "meta.fieldDesc": "Description (modelspec.description)",
      "meta.descPlaceholder": "2-3 sentences explaining what this LoRA generates (no need to repeat hyperparameters)...",
      "meta.fieldUsage": "Usage hint (modelspec.usage_hint)",
      "meta.usagePlaceholder": "Trigger word + concrete prompt dimensions to specify...",
      "meta.stripConfig": "Also remove embedded training config (strips fields that may hold local paths)",
      "meta.techFields": "Other metadata & training fields (hash & read-only fields preserved)",
      "meta.genHeader": "Auto-Extract & VLM Summary",
      "meta.genHint": "Results only populate the form for review; nothing is written to disk until you click Write.",
      "meta.wsLabel": "Training workspace (optional, e.g. OneTrainer)",
      "meta.dsLabel": "Train dataset dir (optional, with .txt captions)",
      "meta.valDsLabel": "Validation dataset dir (optional)",
      "meta.samplesLabel": "Samples dir (optional, default <workspace>/samples)",
      "meta.trainerLabel": "Trainer label (optional, e.g. kohya_ss / ai-toolkit)",
      "meta.maxCaps": "Max captions (0=all)",
      "meta.maxSamples": "Max sample images",
      "meta.extractOnly": "Extract Facts Only",
      "meta.generateVlm": "Generate with VLM",
      "meta.generating": "Generating...",
      "meta.toastScanned": "Found {n} LoRA file(s)",
      "meta.toastGenerated": "Preview ready (not saved): {caps} caption(s) · {samps} sample(s)",
      "meta.toastSaved": "Saved metadata to {name}",
      "meta.toastSelectFirst": "Select a .safetensors file on the left first",
      "meta.confirmStripConfig": "Write metadata and permanently remove these fields? (weights & hash remain unchanged)\n\n{keys}",
      "meta.removeFromListTitle": "Remove from list only (does not delete file on disk)",
      "meta.rootsSummary": "Default root folders (auto-match paths per LoRA)",
      "meta.wsRootLabel": "Training workspace root",
      "meta.dsRootLabel": "Datasets root",
      "meta.autoMatch": "Auto-match current LoRA",
      "meta.toastMatched": "Auto-matched: {fields}",
      "meta.toastNoMatch": "No matching subdirectory found under root folders",
      "meta.toastRootsFirst": "Set at least one root folder first",
    },
  };

  // Optional localized display names/descriptions for built-in caption presets
  const CAPTION_PRESET_I18N = {
    en: {
      krea2_action: {
        name: "Krea 2 · Action / Pose (natural)",
        description: "For Krea 2 action/pose LoRAs: explicitly describe appearance, outfit, framing, angle, setting, and lighting so only the core action binds to the trigger word.",
      },
      krea2_character: {
        name: "Krea 2 · Character (natural)",
        description: "For Krea 2 character LoRAs: describe outfit, pose, expression, setting, and lighting while leaving permanent identity traits to the trigger word.",
      },
      krea2_style: {
        name: "Krea 2 · Style (natural)",
        description: "For Krea 2 style LoRAs: describe content, composition, and lighting while avoiding global style keywords.",
      },
      krea2_object: {
        name: "Krea 2 · Object / Concept (natural)",
        description: "For Krea 2 object/prop LoRAs: emphasize angle, placement, surroundings, and lighting.",
      },
      moss_action: {
        name: "MOSS-Image · Action / Pose (natural)",
        description: "For MOSS-Image action LoRAs (Qwen encoder): detailed objective framing, angle, appearance, outfit, setting, lighting, and verbatim visible text.",
      },
      moss_character: {
        name: "MOSS-Image · Character (natural)",
        description: "For MOSS-Image character LoRAs (Qwen encoder): cohesive natural paragraph preserving visible text verbatim in quotes.",
      },
      moss_style: {
        name: "MOSS-Image · Style / Layout (natural)",
        description: "For MOSS-Image style/design LoRAs: accurate content & layout, preserving visible text verbatim while avoiding target style buzzwords.",
      },
      moss_detailed: {
        name: "MOSS-Image · Detailed General (natural)",
        description: "For MOSS-Image general fine-tuning: complete objective description of subject, pose, materials, setting, lighting, and text.",
      },
      general_natural: {
        name: "General · Concise Natural Language",
        description: "Concise 2-3 sentence description for general natural-language base models.",
      },
    },
  };

  // Optional localized display names/descriptions for built-in curation presets
  const CURATION_PRESET_I18N = {
    en: {
      action_pose: {
        name: "Action / Pose Clarity",
        description: "For action/pose LoRAs: checks whether the target action is clear and unobstructed, plus framing/angle diversity.",
      },
      character_portrait: {
        name: "Character / Subject",
        description: "For character LoRAs: checks face/subject clarity, natural lighting, and occlusion.",
      },
      style_aesthetic: {
        name: "Style / Lighting / Composition",
        description: "For style, mood, or lighting LoRAs: checks style consistency, lighting, and framing quality.",
      },
      object_product: {
        name: "Object / Outfit / Prop",
        description: "For object, clothing, or prop LoRAs: checks intact shape, details, and texture.",
      },
      custom: {
        name: "Custom Criteria",
        description: "Evaluates target_match and target_score freely based on your Extra Prompt criteria.",
      },
    },
  };

  function detectInitialLang() {
    try {
      const saved = localStorage.getItem(STORAGE_KEY);
      if (saved && SUPPORTED.includes(saved)) return saved;
    } catch (_) {
      // ignore storage errors
    }
    const nav = (navigator.language || "").toLowerCase();
    return nav.startsWith("zh") ? "zh-CN" : "en";
  }

  let currentLang = detectInitialLang();

  function getLang() {
    return currentLang;
  }

  function setLang(lang) {
    currentLang = SUPPORTED.includes(lang) ? lang : "zh-CN";
    try {
      localStorage.setItem(STORAGE_KEY, currentLang);
    } catch (_) {
      // ignore storage errors
    }
    document.documentElement.lang = currentLang;
    applyDomTranslations();
  }

  function toggleLang() {
    setLang(currentLang === "zh-CN" ? "en" : "zh-CN");
    return currentLang;
  }

  function t(key, vars) {
    const dict = DICTS[currentLang] || DICTS["zh-CN"];
    let text = dict[key];
    if (text === undefined) {
      text = DICTS["zh-CN"][key] !== undefined ? DICTS["zh-CN"][key] : key;
    }
    if (vars) {
      Object.keys(vars).forEach((k) => {
        text = text.replace(new RegExp(`\\{${k}\\}`, "g"), String(vars[k]));
      });
    }
    return text;
  }

  function applyDomTranslations() {
    document.title = t("page.title");
    document.querySelectorAll("[data-i18n]").forEach((el) => {
      el.textContent = t(el.dataset.i18n);
    });
    document.querySelectorAll("[data-i18n-placeholder]").forEach((el) => {
      el.placeholder = t(el.dataset.i18nPlaceholder);
    });
    document.querySelectorAll("[data-i18n-title]").forEach((el) => {
      el.title = t(el.dataset.i18nTitle);
    });
    document.querySelectorAll("[data-i18n-aria-label]").forEach((el) => {
      el.setAttribute("aria-label", t(el.dataset.i18nAriaLabel));
    });
    const langBtn = document.getElementById("langToggleBtn");
    if (langBtn) {
      langBtn.textContent = currentLang === "zh-CN" ? "EN" : "中";
      langBtn.title = t("topbar.langTitle");
    }
  }

  function presetName(preset) {
    if (!preset) return "";
    if (preset.source === "custom" || preset.source === "override") {
      return preset.name || preset.id;
    }
    const loc = CAPTION_PRESET_I18N[currentLang];
    return (loc && loc[preset.id] && loc[preset.id].name) || preset.name || preset.id;
  }

  function presetDesc(preset) {
    if (!preset) return "";
    if (preset.source === "custom" || preset.source === "override") {
      return preset.description || "";
    }
    const loc = CAPTION_PRESET_I18N[currentLang];
    return (loc && loc[preset.id] && loc[preset.id].description) || preset.description || "";
  }

  function curationPresetName(preset) {
    if (!preset) return "";
    const loc = CURATION_PRESET_I18N[currentLang];
    return (loc && loc[preset.id] && loc[preset.id].name) || preset.name || preset.id;
  }

  function curationPresetDesc(preset) {
    if (!preset) return "";
    const loc = CURATION_PRESET_I18N[currentLang];
    return (loc && loc[preset.id] && loc[preset.id].description) || preset.description || "";
  }

  function bucketLabel(key, fallback) {
    const dict = DICTS[currentLang] || DICTS["zh-CN"];
    return dict[`bucket.${key}`] || fallback || key;
  }

  function issueLabel(code, fallback) {
    const dict = DICTS[currentLang] || DICTS["zh-CN"];
    return dict[`issue.${code}`] || fallback || code;
  }

  window.LC_I18N = {
    getLang,
    setLang,
    toggleLang,
    t,
    applyDomTranslations,
    presetName,
    presetDesc,
    curationPresetName,
    curationPresetDesc,
    bucketLabel,
    issueLabel,
  };
})();
