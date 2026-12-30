# WW 建筑工具箱（ww_arch_toolbox）

> 当前版本：**v1.0.1** ｜ 更新记录见文末「版本记录」 ｜ [English README](./README.md)

ComfyUI 自定义节点包：面向建筑效果图工作流，用本地 VLM / 文本编码器把「底图 + 风格样本」两张图融合成一段可直接送进 Qwen-Image 2.1 的提示词。
室内、室外两个风格迁移节点共用同一套槽口顺序、参数名、清洗、退化检测、重试与卸载逻辑。

## 目录结构

```
ww_arch_toolbox/
├── __init__.py                       # 插件入口，只暴露节点映射
├── textgen.py                        # 共用：CLIP 流式生成、图片展开、思考段剥离
├── llmgen.py                         # 共用：GGUF + mmproj 视觉推理、结果清洗、退化检测、卸载（室内路线）
├── clipgen.py                        # 共用：Qwen-Image 文本编码器列举/加载/缓存/卸载（室外 CLIP 路线）
├── nodes/
│   ├── __init__.py                   # 节点注册汇总
│   ├── outdoor_style_prompt.py       # 室外节点（CLIP 后端）：WW_ArchOutdoorStylePrompt
│   ├── outdoor_style_prompt_gguf.py  # 室外节点（GGUF 后端）：WW_ArchOutdoorStylePromptGGUF
│   ├── indoor_style_prompt.py        # 室内节点（GGUF 后端）：WW_ArchIndoorStylePrompt
│   └── base.py                       # 旧 CLIP 路线基类（已不再被引用，仅留档）
├── prompts/
│   ├── __init__.py
│   ├── outdoor.py                    # 室外四段内置提示词
│   └── indoor.py                     # 室内四段内置提示词
├── LICENSE
└── README.md
```

## 现有节点

分类统一为 `WW/建筑工具箱`。

| 节点 ID | 显示名 | 后端路线 |
| --- | --- | --- |
| `WW_ArchOutdoorStylePrompt` | WW 建筑·室外风格迁移提示词 | 节点内自选 Qwen-Image PE-I2I safetensors（`models/text_encoders`，`clip_type=qwen_image`） |
| `WW_ArchOutdoorStylePromptGGUF` | WW 建筑·室外风格迁移提示词（GGUF） | 与室内同模型同后端：节点内自选 PE-I2I GGUF + mmproj（`llama-cpp-python` + `Qwen35ChatHandler`），文案用 `outdoor.py` |
| `WW_ArchIndoorStylePrompt` | WW 建筑·室内风格迁移提示词（GGUF） | 节点内自选 PE-I2I GGUF + mmproj（`llama-cpp-python` + `Qwen35ChatHandler`），文案用 `indoor.py` |

> **推荐路线（v1.0.1 起）**：室外风格迁移优先使用非 GGUF 节点 `WW_ArchOutdoorStylePrompt`（9B `int8_convrot` safetensors，ComfyUI 原生 CLIP 后端）。实测对玻璃六项、天况与材质颜色规则的遵循度明显更稳，缺词与天况告警显著少于 Q5_K_S GGUF 版；室外 GGUF 节点保留作低显存/对照回退，室内仍使用 GGUF 节点。

---

## 室内 / 室外共同约定

1. **槽口顺序一致**：从上到下为 `base_image`（底图：线稿/白模/毛坯）→ `style_image`（风格样本）。
   送入模型顺序与槽口一致：**第 1 张 = 底图、第 2 张 = 风格样本**（提示词中「第 1 张/第 2 张」含义与此对应）。
2. **选项顺序一致**（模型后端专有项除外）：

   | 顺序 | 选项 | 说明 |
   | --- | --- | --- |
   | 1 | `base_image` / `style_image` | 底图在上、风格图在下 |
   | 2 | `model`（室内与室外 GGUF 另有 `mmproj`） | 节点内下拉选择，不依赖外接 CLIPLoader |
   | 3 | `max_tokens` | 融合段生成上限（室内默认 2048，室外默认 3072） |
   | 4 | `temperature` / `top_k` / `top_p` / `min_p` | 采样（室内 0.3/30/0.9/0.05，室外 0.4/64/0.95/0.05） |
   | 5 | `repeat_penalty` | 重复惩罚（默认 1.05；室外 CLIP 路线映射到 `repetition_penalty`） |
   | 6 | `presence_penalty` | 存在惩罚（默认 0.0；GGUF 路线映射到 llama.cpp 的 `present_penalty`，为 0 时不传） |
   | 7 | `seed` | 默认 666，64 位范围；前端自动插入 `control_after_generate`（默认 randomize） |
   | 8 | `thinking` | 默认 False；开启后思考段从正文剥离并由 `thinking` 输出 |
   | 9 | `unload_mode` | `运行后自动卸载`（默认）/ `保持加载` |
   | 10 | `min_chars` | 融合段最少字数（默认 500；0 = 只做退化检测） |
   | 11 | `max_attempts` | 最多生成次数（默认 2，含首次；重试 seed 依次 +1） |
   | 12 | 后端专有项 | 室外 CLIP：`use_default_template`(True)、`mtp`(auto)；GGUF 路线：`n_ctx`(16384)、`image_max_side`(768) |
   | 可选 | `head_text` / `system_text` / `task_text` / `tail_text` | STRING 强制输入，覆盖内置四段文案 |
   | 可选 | `extra_prompt` | 多行附加要求（只允许叠加材质/色彩/灯光/软装/氛围/配景，结构锁定）；留空时保持原行为 |

3. **输出一致**：`final_prompt`（头段 + 融合段 + 尾段，接 `TextEncodeQwenImage21.prompt`）、
   `fused_segment`（清洗后的融合段）、`raw`（模型原文，未清洗，排查用）、`thinking`（剥离出的思考段）。
4. **清洗规则一致**（`llmgen.clean_fused`）：
   剥离思考段/代码围栏 → 剥 JSON 外壳（含非法 `{"正文"}`）→ 图像标签转中文 →
   `效果图/渲染图/示意图/概念图` →「实景图」、`灯光渲染` →「灯光营造」、`渲染效果/渲染质感` →「画面效果/画面质感」→
   去首尾引号/换行/重复空格 → 误拼进融合段的头尾段裁掉 → 去掉段尾复述格式的元指令句与泄漏的任务元指令。
5. **容错策略一致**：输出退化（中文不足 20 字、无实质内容、引号占比过高、超过 2000 字的草稿式长文、
   混入成段英文自检 / ASCII 字母多于 48 个）或清洗后不足 `min_chars`
   → `seed+1` 重试（第 2 次起在提示词末尾追加 `LENGTH_TEXT` 强调句）；有有效段但偏短则取最长者继续并提示；
   全部退化/为空才报错。

---

### WW 建筑·室外风格迁移提示词（CLIP 后端）

- 节点 ID：`WW_ArchOutdoorStylePrompt`；分类：`WW/建筑工具箱`
- 后端：节点内用 `comfy.sd.load_clip(clip_type=qwen_image)` 加载 `model` 下拉开选的 PE-I2I safetensors，
  缓存最近一次模型（`clipgen.py`）；`unload_mode=运行后自动卸载` 时卸载并释放。
- 选项默认：`max_tokens` 3072、`temperature` 0.4、`top_k` 64、`top_p` 0.95、`min_p` 0.05、
  `repeat_penalty` 1.05、`presence_penalty` 0.0、`seed` 666、`thinking` False、
  `unload_mode` 运行后自动卸载、`min_chars` 500、`max_attempts` 2、
  `use_default_template` True（ComfyUI 默认对话模板）、`mtp` auto（`auto/off/2/3/4/5`）。
- 模型下拉只列 `models/text_encoders` 下文件名含 `pe_i2i/qwen_image_2.1` 的 safetensors；
  没有命中时退回列出全部 safetensors。
- `use_default_template` 与 `mtp` 是 CLIP 后端专有项，GGUF 后端没有对应实现，故仅室外 CLIP 版保留。
- 文案：`prompts/outdoor.py`（168 / 1459 / 1136 / 141 字，玻璃幕墙为主）；末尾收尾指令 `CLOSING_TEXT` 与重试强调句 `LENGTH_TEXT` 在节点文件内。

---

### WW 建筑·室外风格迁移提示词（GGUF）

- 节点 ID：`WW_ArchOutdoorStylePromptGGUF`；分类：`WW/建筑工具箱`
- 后端与室内完全一致（`llama-cpp-python` + `Qwen35ChatHandler`，PE-I2I GGUF + mmproj），文案换用 `prompts/outdoor.py`；
  收尾语、字数重试语、`extra_prompt` 引导语复用室外 CLIP 节点中的同一组常量。
- 选项默认：`max_tokens` 3072、`temperature` 0.4、`top_k` 64、`top_p` 0.95、`min_p` 0.05、
  `repeat_penalty` 1.05、`presence_penalty` 0.0、`seed` 666、`thinking` False、
  `unload_mode` 运行后自动卸载、`min_chars` 500、`max_attempts` 2、`n_ctx` 16384、`image_max_side` 768。
- 与 CLIP 版相比：全程运行在 GGUF 后端，不加载 safetensors 文本编码器；无 `use_default_template` / `mtp`。

---

### WW 建筑·室内风格迁移提示词（GGUF）

- 节点 ID：`WW_ArchIndoorStylePrompt`；分类：`WW/建筑工具箱`
- 后端：`llama-cpp-python` + `Qwen35ChatHandler`，`model` 下拉选 `models/LLM/*.gguf`（默认 `Qwen-Image-2.1-PE-I2I.Q5_K_S.gguf`），
  `mmproj` 下拉选 `*mmproj*`（默认 `Qwen-Image-2.1-PE-I2I.mmproj-bf16.gguf`）；
  **不注入** `<imageN>` 编号规则与 JSON 契约。模型卸载后保留缓存键，下次同参数复用加载。
- 内部流程：`system + task + [第1张底图, 第2张风格样本] + closing` → 模型 → 清洗 → 退化/字数校验 → `seed+1` 重试 → `头段 + 融合段 + 尾段`。
- 选项默认：`max_tokens` 2048、`temperature` 0.3、`top_k` 30、`top_p` 0.9、`min_p` 0.05、
  `repeat_penalty` 1.05、`presence_penalty` 0.0、`seed` 666、`thinking` False、
  `unload_mode` 运行后自动卸载、`min_chars` 500、`max_attempts` 2、
  `n_ctx` 16384、`image_max_side` 768。
- `thinking=True` 会以 `Qwen35ChatHandler(enable_thinking=True)` 加载；思考段若出现会被
  `clean_fused` 剥离，并单独由 `thinking` 输出（默认关，保持既有稳定结果）。
- `presence_penalty` 映射到 llama.cpp 的 `present_penalty`（0 时不传，行为与旧版一致）。
- `n_ctx` / `image_max_side` 是 GGUF 后端专有项，室外 CLIP 版没有对应实现。
- 文案：`prompts/indoor.py`（185 / 1785 / 1190 / 155 字）；收尾指令 `CLOSING_TEXT` 与重试强调句 `LENGTH_TEXT` 在节点文件内。

> 已知文案层遗留（非节点缺陷）：模型偶发以「主体家具与布局严格来自底图：」这类元话语开头，或沿用风格样本的俯视视角。
> 这些由提示词约束，清洗故意不替换「底图」以免产生病句（早前把「底图→画面」会造出「严格来自画面」这种元话语）。

---

## 接线参考

```
底图缩放节点（线稿/白模/毛坯） ──► base_image（槽口最上）
风格图缩放节点（参考图）       ──► style_image（底图下方）
可选文本节点                   ──► head_text / system_text / task_text / tail_text（不接用内置文案）

final_prompt   ──► TextEncodeQwenImage21.prompt
fused_segment  ──► 预览 / 调试用（清洗后融合段）
raw            ──► 预览 / 调试用（模型原文，未清洗）
thinking       ──► 思考段（默认关时为空）

底图 ──► TextEncodeQwenImage21.images.image_1（image_2 留空，风格图不进扩散）
```

> ⚠️ 前端 `seed` 控件会自动插入 `control_after_generate`，手写工作流 JSON 时 `widgets_values` 必须包含这一位，否则后续控件整体错位。

---

## 安装

### 1. 放入插件

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/comgra/ww_arch_toolbox.git
```

### 2. 依赖

- ComfyUI（需包含 Qwen-Image 2.1 相关节点，例如 `TextEncodeQwenImage21`、`comfy.sd.load_clip(clip_type=qwen_image)` 能识别 Qwen-Image PE-I2I safetensors）。
- Python 包：`llama-cpp-python`（GGUF 路线，需含 `Qwen35ChatHandler` 的较新版本）、`numpy`、`Pillow`；其余（`torch`、`comfy`）由 ComfyUI 自带。

### 3. 模型放置

| 后端 | 目录 | 文件 |
| --- | --- | --- |
| GGUF（室内 / 室外回退） | `ComfyUI/models/LLM/` | `Qwen-Image-2.1-PE-I2I.Q5_K_S.gguf`、`Qwen-Image-2.1-PE-I2I.mmproj-bf16.gguf`（同系列 PE-I2I GGUF + 对应 mmproj） |
| CLIP（室外推荐） | `ComfyUI/models/text_encoders/` | `qwen3.5_9b_qwen_image_2.1_pe_i2i.*.safetensors`（文件名含 `pe_i2i` / `qwen_image_2.1` 的会被下拉优先列出） |

### 4. 生效

改代码后需重启 ComfyUI；只改文案（`prompts/*.py`）也需重启。页面改了参数结构时浏览器按 F5 重新加载。

---

## 已知限制

- 室外节点在 `min_chars=500` 下有时融合段为 420–530 字，易触发第二次重试（耗时增加）；可把 `min_chars` 降到 450 或 0。
- 以上节点面向建筑室内/室外效果图提示词，输出语言为简体中文。
- 默认采样参数针对 PE-I2I 系列模型调过，换用其他 GGUF 模型时请自行调整。

## 版本记录

| 版本 | 日期 | 变更 |
| --- | --- | --- |
| v1.0.1 | 2026-12-30 | 室外提示词规则定型（主要面向非 GGUF 室外节点，并推荐其作为首选）：天况与云量中立化、非玻璃实体材质与颜色迁移、玻璃固定六项光学描述、基于清洗正文的一次通过判定、强化 JSON/元说明/编辑指令清洗与质检告警 |
| v1.0.0 | 2026-12-27 | 首个公开版本：室内 GGUF、室外 CLIP、室外 GGUF 三个风格迁移提示词节点；统一槽口/参数/清洗/重试；`extra_prompt` 附加要求；关闭流式文本框 |

版本号规则（语义化版本 `主.次.修`）：
- **主版本**：节点 ID、槽口顺序或输出发生变化，旧工作流需要迁移；
- **次版本**：新增参数/节点/能力，向后兼容；
- **修订**：提示词文案、清洗规则、默认值等小改动。

代码内版本号位置：`__init__.py` 的 `__version__`、`pyproject.toml` 的 `version`；GitHub 对应 tag 为 `vX.Y.Z`（当前 `v1.0.1`）。

## 许可

MIT，见 [LICENSE](LICENSE)。
