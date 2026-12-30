# WW Arch Toolbox (ww_arch_toolbox)

> Current version: **v1.0.1** — see [Version History](#version-history) · [中文说明](./README_zh.md)

A ComfyUI custom node pack for architectural visualization: it feeds a **base image** (line drawing / white model / raw structure) plus a **style reference** into a local VLM or text encoder, and produces a Chinese prompt ready for **Qwen-Image 2.1**. The base image locks structure, camera angle and composition; the style image only supplies materials, colors, lighting and soft-furnishing cues, and never enters the diffusion pass.

## Node Overview

All nodes live under the category `WW/建筑工具箱` and expose the same slot order, parameter names, outputs, cleaning and retry logic.

| Node ID | Display name | Backend | Recommended |
| --- | --- | --- | --- |
| `WW_ArchIndoorStylePrompt` | WW 建筑·室内风格迁移提示词（GGUF） | `llama-cpp-python` + `Qwen35ChatHandler`, GGUF + mmproj | ★★★ Interior |
| `WW_ArchOutdoorStylePromptGGUF` | WW 建筑·室外风格迁移提示词（GGUF） | Same as interior, uses `prompts/outdoor.py` | ★☆ Exterior fallback / comparison |
| `WW_ArchOutdoorStylePrompt` | WW 建筑·室外风格迁移提示词 | Node-local Qwen-Image PE-I2I safetensors (`models/text_encoders`, `clip_type=qwen_image`) | ★★★ Exterior (recommended, v1.0.1+) |

> **Recommended path since v1.0.1**: use the non-GGUF `WW_ArchOutdoorStylePrompt` (9B `int8_convrot` safetensors on the native ComfyUI CLIP backend) for all exterior work. In side-by-side tests it followed the glass/atmosphere/material rules more reliably, with substantially fewer missing-term and sky warnings than the Q5_K_S GGUF node. Keep `WW_ArchOutdoorStylePromptGGUF` as a lower-VRAM / comparison fallback; interior still uses the GGUF node. Node display names are in Chinese by design.

## Directory Layout

```
ww_arch_toolbox/
├── __init__.py                       # Entry point: exposes node mappings + __version__
├── textgen.py                        # Shared: token-stream generation, image flattening, thinking split
├── llmgen.py                         # Shared: GGUF + mmproj inference, cleaning, degenerate detection, unload
├── clipgen.py                        # Shared: Qwen-Image text encoder listing / loading / caching / unload
├── nodes/
│   ├── __init__.py                   # Node registration
│   ├── outdoor_style_prompt.py       # CLIP exterior node: WW_ArchOutdoorStylePrompt
│   ├── outdoor_style_prompt_gguf.py  # GGUF exterior node: WW_ArchOutdoorStylePromptGGUF
│   ├── indoor_style_prompt.py        # GGUF interior node: WW_ArchIndoorStylePrompt
│   └── base.py                       # Legacy CLIP base class (no longer referenced)
├── prompts/
│   ├── __init__.py
│   ├── outdoor.py                    # Built-in four-part prompt for exteriors
│   └── indoor.py                     # Built-in four-part prompt for interiors
├── pyproject.toml                    # Package metadata (version, description, repository)
├── LICENSE                           # MIT
└── README.md
```

## Common Conventions

1. **Slot order is identical everywhere**: `base_image` on top (the base drawing) → `style_image` below (the style reference). Images are sent to the model in exactly that order: **1st image = base, 2nd image = style reference** — matching the wording of the built-in prompts.
2. **Shared parameter layout** (backend-specific options excepted):

   | # | Input | Notes |
   | --- | --- | --- |
   | 1 | `base_image` / `style_image` | Base on top, style reference below |
   | 2 | `model` (GGUF nodes also have `mmproj`) | Selected from a dropdown; no external CLIPLoader needed |
   | 3 | `max_tokens` | Output cap for the fused segment (interior default 2048, exterior default 3072) |
   | 4 | `temperature` / `top_k` / `top_p` / `min_p` | Sampling (interior 0.3/30/0.9/0.05, exterior 0.4/64/0.95/0.05) |
   | 5 | `repeat_penalty` | Default 1.05; mapped to `repetition_penalty` on the CLIP path |
   | 6 | `presence_penalty` | Default 0.0; mapped to llama.cpp `present_penalty` (omitted when 0) |
   | 7 | `seed` | Default 666, 64-bit range; the UI inserts `control_after_generate` (default randomize) |
   | 8 | `thinking` | Default False; when enabled, the thinking block is stripped from the text and returned via `thinking` |
   | 9 | `unload_mode` | `运行后自动卸载` (unload after run, default) / `保持加载` (keep loaded) |
   | 10 | `min_chars` | Minimum length of the fused segment (default 500; 0 = degeneration check only) |
   | 11 | `max_attempts` | Max generation attempts including the first (default 2; retries use `seed + 1`) |
   | 12 | Backend-specific | CLIP: `use_default_template` (True), `mtp` (auto). GGUF: `n_ctx` (16384), `image_max_side` (768) |
   | optional | `head_text` / `system_text` / `task_text` / `tail_text` | Force-input strings that override the built-in prompt sections |
   | optional | `extra_prompt` | Multi-line extra requirements (additive only: materials, colors, lighting, soft furnishings, atmosphere, surroundings — structure stays locked). Empty = default behavior |

3. **Identical outputs**: `final_prompt` (head + fused segment + tail, connect to `TextEncodeQwenImage21.prompt`), `fused_segment` (cleaned fused text), `raw` (raw model text, for debugging), `thinking` (separated reasoning text).
4. **Identical cleaning** (`llmgen.clean_fused`): strip thinking blocks and code fences → strip JSON wrappers (including malformed `{"正文"}`) → turn image tags into Chinese → normalize terms (`效果图/渲染图/示意图/概念图` → 「实景图」, `灯光渲染` → 「灯光营造」, etc.) → trim quotes, newlines and duplicate whitespace → drop head/tail fragments leaked into the fused segment → remove meta-instructions that leak format or task constraints.
5. **Identical retry logic**: an output is considered degenerate when it has fewer than 20 Chinese characters, has no real content, has an excessive quote ratio, exceeds 2000 characters (draft-style essay), or contains large English/ASCII runs (more than 48 ASCII letters). Degenerate output, or a cleaned segment shorter than `min_chars`, triggers a retry with `seed + 1` (from the 2nd attempt on, `LENGTH_TEXT` is appended). If a valid but short segment exists, the longest one is used and a warning is logged; only all-degenerate runs raise an error.

## Nodes in Detail

### WW 建筑·室内风格迁移提示词（GGUF） — `WW_ArchIndoorStylePrompt`

- **Backend**: `llama-cpp-python` + `Qwen35ChatHandler`. `model` lists `models/LLM/*.gguf` (default `Qwen-Image-2.1-PE-I2I.Q5_K_S.gguf`); `mmproj` lists `*mmproj*` (default `Qwen-Image-2.1-PE-I2I.mmproj-bf16.gguf`).
- **Pipeline**: `system + task + [1st: base, 2nd: style] + closing` → model → clean → degeneration / length check → retry with `seed + 1` → `head + fused segment + tail`.
- **Defaults**: `max_tokens` 2048, `temperature` 0.3, `top_k` 30, `top_p` 0.9, `min_p` 0.05, `repeat_penalty` 1.05, `presence_penalty` 0.0, `seed` 666, `thinking` False, `unload_mode` unload after run, `min_chars` 500, `max_attempts` 2, `n_ctx` 16384, `image_max_side` 768.
- `thinking=True` loads the model with `Qwen35ChatHandler(enable_thinking=True)`; the thinking block is separated from the text and returned via `thinking` (default off to preserve stable output).
- Built-in prompt: `prompts/indoor.py`; `CLOSING_TEXT` and `LENGTH_TEXT` live in the node file.

### WW 建筑·室外风格迁移提示词（GGUF） — `WW_ArchOutdoorStylePromptGGUF`

- **Backend**: identical to the interior GGUF node (same model and code path); prompt comes from `prompts/outdoor.py` (glass-curtain-wall oriented).
- **Defaults**: `max_tokens` 3072, `temperature` 0.4, `top_k` 64, `top_p` 0.95, `min_p` 0.05, `repeat_penalty` 1.05, `presence_penalty` 0.0, `seed` 666, `thinking` False, `unload_mode` unload after run, `min_chars` 500, `max_attempts` 2, `n_ctx` 16384, `image_max_side` 768.
- No `use_default_template` / `mtp` (those are specific to the CLIP backend).

### WW 建筑·室外风格迁移提示词 — `WW_ArchOutdoorStylePrompt` (CLIP)

- **Backend**: loads the PE-I2I safetensors selected in `model` via `comfy.sd.load_clip(clip_type=qwen_image)`, caches the most recent model (`clipgen.py`), and unloads it when `unload_mode=运行后自动卸载`.
- **Defaults**: `max_tokens` 3072, `temperature` 0.4, `top_k` 64, `top_p` 0.95, `min_p` 0.05, `repeat_penalty` 1.05, `presence_penalty` 0.0, `seed` 666, `thinking` False, `unload_mode` unload after run, `min_chars` 500, `max_attempts` 2, `use_default_template` True, `mtp` auto (`auto/off/2/3/4/5`).
- The `model` dropdown prefers safetensors under `models/text_encoders` whose names contain `pe_i2i` or `qwen_image_2.1`; falls back to all safetensors when nothing matches.
- Built-in prompt: `prompts/outdoor.py`.

## Wiring Example

```
scaled base image  ──► base_image (top slot)
scaled style image ──► style_image (below base)
optional text nodes ──► head_text / system_text / task_text / tail_text (leave unconnected to use built-ins)
optional text node  ──► extra_prompt (additive requirements)

final_prompt   ──► TextEncodeQwenImage21.prompt
fused_segment  ──► preview / debugging (cleaned fused segment)
raw            ──► preview / debugging (raw model output)
thinking       ──► reasoning text (empty when thinking is off)

base image ──► TextEncodeQwenImage21.images.image_1  (leave image_2 empty — the style image never enters diffusion)
```

> ⚠️ The frontend injects a `control_after_generate` widget right after `seed`. When authoring workflow JSON by hand, include that extra value in `widgets_values` or every following widget shifts.

## Installation

### 1. Clone into ComfyUI

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/comgra/ww_arch_toolbox.git
```

### 2. Requirements

- ComfyUI with Qwen-Image 2.1 support (`TextEncodeQwenImage21`, `clip_type=qwen_image` recognizing PE-I2I safetensors).
- `llama-cpp-python` with `Qwen35ChatHandler` (for GGUF nodes), `numpy`, `Pillow`. `torch` and `comfy` come with ComfyUI.

### 3. Models

| Backend | Folder | Files |
| --- | --- | --- |
| GGUF (interior / exterior fallback) | `ComfyUI/models/LLM/` | `Qwen-Image-2.1-PE-I2I.Q5_K_S.gguf` + `Qwen-Image-2.1-PE-I2I.mmproj-bf16.gguf` (matching PE-I2I GGUF + mmproj) |
| CLIP (exterior recommended) | `ComfyUI/models/text_encoders/` | `qwen3.5_9b_qwen_image_2.1_pe_i2i.*.safetensors` (names containing `pe_i2i` / `qwen_image_2.1` are listed first) |

### 4. Restart

Restart ComfyUI after changing code or `prompts/*.py`. Press F5 in the browser when node parameters change.

## Known Limitations

- Prompt output is Simplified Chinese; the nodes target architectural interior/exterior rendering prompts.
- Default sampling values are tuned for the Qwen-Image 2.1 PE-I2I family; adjust them for other GGUF models.
- With `min_chars=500`, exterior fused segments are sometimes 420–530 characters and trigger a second attempt (longer runtime). Lower `min_chars` to 450 or 0 if needed.
- Live streaming text under the node is disabled (`STREAM_PROGRESS_TEXT = False` in `textgen.py`); connect `raw` or `final_prompt` to a preview node to inspect output.

## Version History

| Version | Date | Changes |
| --- | --- | --- |
| v1.0.1 | 2026-12-30 | Stabilized outdoor prompt rules (primarily for the non-GGUF exterior node, now the recommended primary path): neutral sky/cloud descriptions, material & color transfer for non-glass parts, fixed six-item glass optics, single-pass acceptance judged on cleaned text, stronger JSON/meta/edit-instruction stripping and quality warnings |
| v1.0.0 | 2026-12-27 | First public release: interior GGUF, exterior GGUF, exterior CLIP prompt nodes; unified slots, parameters, cleaning and retry; `extra_prompt`; streaming text disabled |

Semantic versioning `MAJOR.MINOR.PATCH`:
- **MAJOR** — node IDs, slot order or outputs change (existing workflows need migration);
- **MINOR** — new parameters, nodes or capabilities, backward compatible;
- **PATCH** — prompt text, cleaning rules, default values and other small fixes.

The version is stored in `__init__.py` (`__version__`) and `pyproject.toml` (`version`); GitHub tags use the `vX.Y.Z` form.

## License

MIT — see [LICENSE](LICENSE).
