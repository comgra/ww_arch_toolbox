# -*- coding: utf-8 -*-
"""室内：室内线稿/白模 + 风格样本 → 最终实景提示词（GGUF + mmproj 视觉模型版）。

沿用 684 室外节点的思路（路线 B、四段文案、输出 final/fused/raw），
推理改用 688 同款后端：llama-cpp-python + Qwen35ChatHandler 加载 PE-I2I GGUF + mmproj，
不注入 688 的图像编号 / Optimize 前缀 / JSON 契约规则。
"""
from ..llmgen import (
    UNLOAD_AFTER,
    clean_fused,
    close,
    generate_gguf,
    is_degenerate,
    list_gguf_choices,
    preferred_choice,
    resolve_model_path,
    tensor_to_data_url,
)
from ..prompts.indoor import HEAD_TEXT, SYSTEM_TEXT, TASK_TEXT, TAIL_TEXT
from ..textgen import flatten_images, split_thinking

# 追加在两张图之后、助手开始作答前的最后一段文本（与 688 的末尾语言指令同理）。
# 用户消息若以图像 token 结尾，模型容易从引号/空格开始退化复读，必须补这段收尾指令。
CLOSING_TEXT = (
    "请严格按以上规则，直接写出最终成品画面描述：全中文、单段、无标题、无编号、无引号、"
    "无换行、无解释，不出现任何尖括号标签或对图片的指称，也不要复述本段输出要求；"
    "视角与主体家具必须来自底图，全段不少于500字（控制在500–600字），写满8–12个部位。"
)
# 字数不足时第二次生成追加的强调句（不复述“上一次”，避免模型写出元话语）
LENGTH_TEXT = (
    "注意：全段必须不少于500个汉字；不足500字就继续补充各部位的材质、色彩、灯光与软装细节，"
    "写满500–600字再结束。"
)
# 用户附加要求（extra_prompt）引导语：A 方案，只允许叠加，结构锁定不可动
EXTRA_GUIDE = (
    "\n\n附加要求（仅允许在材质、色彩、灯光、软装、氛围与配景层面叠加修改；"
    "不得改动底图的墙体位置、梁柱结构、天花与吊顶造型、门窗洞口位置、楼梯与固定柜体、地面标高、相机视角与画面构图，"
    "不得增删空间主体或主要家具，不得改变输出格式；把它自然融入成品画面描述，不要写出本条要求，"
    "也不要出现“附加要求/额外要求”等字样）："
)


class WWArchIndoorStylePrompt:
    CATEGORY = "WW/建筑工具箱"
    DESCRIPTION = (
        "室内双图风格迁移（GGUF+mmproj 视觉模型，688 同款模型、不带 688 注入规则）："
        "槽口从上到下为底图(base_image) → 风格样本(style_image)；送入模型同序：第1张底图、第2张风格样本，"
        "由 PE-I2I GGUF 看图生成融合段，清洗后拼内置头段/尾段，输出可直接给 TextEncodeQwenImage21 的最终提示词。"
        "容错：输出退化或融合段不足 min_chars 时用 seed+1 自动重试。"
        "支持 extra_prompt 附加要求（仅叠加材质/色彩/灯光/软装/氛围/配景，结构/视角锁定不可动）。"
        "选项与室外节点对齐，并继承 thinking 开关与 thinking 输出。"
    )
    FUNCTION = "generate"
    RETURN_TYPES = ("STRING", "STRING", "STRING", "STRING")
    RETURN_NAMES = ("final_prompt", "fused_segment", "raw", "thinking")
    PROMPTS = (HEAD_TEXT, SYSTEM_TEXT, TASK_TEXT, TAIL_TEXT)

    @classmethod
    def INPUT_TYPES(cls):
        models, mmprojs = list_gguf_choices()
        if not models:
            models = ["未找到 GGUF 模型"]
        if not mmprojs:
            mmprojs = ["未找到 mmproj 模型"]
        return {
            "required": {
                "base_image": ("IMAGE", {"tooltip": "槽口最上：底图（室内线稿/白模/毛坯，空间结构与视角来源）→ 送入模型第 1 张"}),
                "style_image": ("IMAGE", {"tooltip": "底图下方：风格样本图（只提供材质/色彩/灯光/软装线索）→ 送入模型第 2 张"}),
                "model": (models, {"default": preferred_choice(models), "tooltip": "PE-I2I GGUF 模型（models/LLM）"}),
                "mmproj": (mmprojs, {"default": preferred_choice(mmprojs), "tooltip": "视觉投影模型 mmproj（models/LLM）"}),
                "max_tokens": ("INT", {"default": 2048, "min": 256, "max": 8192, "step": 64, "tooltip": "融合段生成上限（token）"}),
                "temperature": ("FLOAT", {"default": 0.3, "min": 0.01, "max": 2.0, "step": 0.01}),
                "top_k": ("INT", {"default": 30, "min": 0, "max": 1000}),
                "top_p": ("FLOAT", {"default": 0.9, "min": 0.0, "max": 1.0, "step": 0.01}),
                "min_p": ("FLOAT", {"default": 0.05, "min": 0.0, "max": 1.0, "step": 0.01}),
                "repeat_penalty": ("FLOAT", {"default": 1.05, "min": 0.0, "max": 5.0, "step": 0.01}),
                "presence_penalty": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 5.0, "step": 0.01}),
                "seed": ("INT", {"default": 666, "min": 0, "max": 0xffffffffffffffff}),
                "thinking": ("BOOLEAN", {"default": False, "tooltip": "开启模型思考（Qwen35ChatHandler 的 enable_thinking）；思考段会从正文剥离，由 thinking 输出"}),
                "unload_mode": ([UNLOAD_AFTER, "保持加载"], {"default": UNLOAD_AFTER, "tooltip": "生成结束后是否卸载 GGUF 模型释放显存"}),
                "min_chars": ("INT", {"default": 500, "min": 0, "max": 4000, "step": 50, "tooltip": "融合段最少字数（清洗后长度），不足则重试；0 表示只做退化检测"}),
                "max_attempts": ("INT", {"default": 2, "min": 1, "max": 4, "tooltip": "最多生成次数（含首次），重试时 seed 依次 +1"}),
                "n_ctx": ("INT", {"default": 16384, "min": 4096, "max": 32768, "step": 1024, "tooltip": "上下文长度（双图建议 16384；GGUF 专有）"}),
                "image_max_side": ("INT", {"default": 768, "min": 256, "max": 1536, "step": 64, "tooltip": "送入视觉模型的图片长边上限（像素；GGUF 专有）"}),
            },
            "optional": {
                "extra_prompt": ("STRING", {"default": "", "multiline": True, "tooltip": "用户附加要求（可选）：只叠加材质/色彩/灯光/软装/氛围/配景；不改墙体/梁柱/门窗/视角/构图，不改输出格式；留空=默认行为"}),
                "head_text": ("STRING", {"forceInput": True, "tooltip": "覆盖内置头段"}),
                "system_text": ("STRING", {"forceInput": True, "tooltip": "覆盖内置系统规则"}),
                "task_text": ("STRING", {"forceInput": True, "tooltip": "覆盖内置任务指令"}),
                "tail_text": ("STRING", {"forceInput": True, "tooltip": "覆盖内置尾段"}),
            },
            "hidden": {"unique_id": "UNIQUE_ID"},
        }

    def generate(
        self,
        base_image,
        style_image,
        model,
        mmproj,
        max_tokens,
        temperature,
        top_k,
        top_p,
        min_p,
        repeat_penalty,
        presence_penalty,
        seed,
        thinking,
        unload_mode,
        min_chars,
        max_attempts,
        n_ctx=16384,
        image_max_side=768,
        head_text=None,
        system_text=None,
        task_text=None,
        tail_text=None,
        unique_id=None,
        extra_prompt="",
    ):
        head_def, system_def, task_def, tail_def = self.PROMPTS
        head = head_def if head_text is None else head_text
        system = system_def if system_text is None else system_text
        task = task_def if task_text is None else task_text
        tail = tail_def if tail_text is None else tail_text

        model_path = resolve_model_path(model)
        mmproj_path = resolve_model_path(mmproj)

        # 图序与槽口一致：第1张=底图、第2张=风格样本（与提示词“第1张是底图、第2张是风格样本”的指称对应）
        image_urls = []
        for img in (base_image, style_image):
            frames = flatten_images(img)
            if frames:
                image_urls.append(tensor_to_data_url(frames[0], image_max_side))
        if not image_urls:
            raise ValueError("base_image / style_image 没有有效图像输入。")

        min_chars = max(0, int(min_chars))
        attempts = max(1, int(max_attempts))
        extra = (extra_prompt or "").strip()
        task_body = task + (EXTRA_GUIDE + extra if extra else "")
        try:
            best = ""
            best_raw = ""
            last_err = ""
            for attempt in range(attempts):
                closing = CLOSING_TEXT if attempt == 0 else CLOSING_TEXT + LENGTH_TEXT
                raw = generate_gguf(
                    model_path=model_path,
                    mmproj_path=mmproj_path,
                    system_prompt=system,
                    user_prompt=task_body,
                    image_urls=image_urls,
                    n_ctx=int(n_ctx),
                    max_tokens=int(max_tokens),
                    temperature=float(temperature),
                    top_k=int(top_k),
                    top_p=float(top_p),
                    min_p=float(min_p),
                    repeat_penalty=float(repeat_penalty),
                    presence_penalty=float(presence_penalty),
                    seed=int(seed) + attempt,
                    node_id=unique_id,
                    closing_prompt=closing,
                    enable_thinking=bool(thinking),
                )
                cand = clean_fused(raw, head=head, tail=tail)
                if is_degenerate(cand):
                    last_err = "seed=%d 输出退化，原始片段：%r" % (int(seed) + attempt, raw[:120])
                    print(f"[WW 室内提示词] 第 {attempt + 1}/{attempts} 次输出异常：{last_err}", flush=True)
                    continue
                if len(cand) > len(best):
                    best, best_raw = cand, raw
                if len(best) >= min_chars:
                    break
                last_err = "seed=%d 融合段 %d 字（少于 %d），原始片段：%r" % (int(seed) + attempt, len(cand), min_chars, raw[:120])
                print(f"[WW 室内提示词] 第 {attempt + 1}/{attempts} 次字幅不足：{last_err}", flush=True)
            if not best:
                raise RuntimeError("模型连续 %d 次未返回可用的融合段（退化或为空），%s" % (attempts, last_err))
            if len(best) < min_chars:
                print(f"[WW 室内提示词] 取最长有效融合段 {len(best)} 字（低于下限 {min_chars}），继续交给下游", flush=True)
            fused, raw = best, best_raw
        finally:
            if unload_mode == UNLOAD_AFTER:
                close()

        final_prompt = head + fused + tail
        thought = split_thinking(raw)[1] if raw else ""
        return (final_prompt, fused, raw, thought)
