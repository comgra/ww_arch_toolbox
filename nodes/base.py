# -*- coding: utf-8 -*-
"""建筑风格迁移提示词节点的公共基类。

子类只需定义：
  PROMPTS = (HEAD_TEXT, SYSTEM_TEXT, TASK_TEXT, TAIL_TEXT)
  以及 CATEGORY / DESCRIPTION / 显示名映射。
"""
from ..textgen import flatten_images, generate_text, resolve_mtp, split_thinking


class ArchStylePromptBase:
    CATEGORY = "WW/建筑工具箱"
    FUNCTION = "generate"
    RETURN_TYPES = ("STRING", "STRING", "STRING")
    RETURN_NAMES = ("final_prompt", "fused_segment", "thinking")
    PROMPTS = None  # (head, system, task, tail)

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "clip": ("CLIP",),
                "base_image": ("IMAGE", {"tooltip": "槽口最上：底图（建筑线稿、白模或实景底图，建筑主体来源）→ 送入模型第 2 张"}),
                "style_image": ("IMAGE", {"tooltip": "底图下方：风格样本图（只提供材质/色彩/光影/配景线索）→ 送入模型第 1 张"}),
                "max_length": ("INT", {"default": 3072, "min": 256, "max": 8192, "step": 64, "tooltip": "含思考段的生成上限（token）"}),
                "temperature": ("FLOAT", {"default": 0.4, "min": 0.01, "max": 2.0, "step": 0.01}),
                "top_k": ("INT", {"default": 64, "min": 0, "max": 1000}),
                "top_p": ("FLOAT", {"default": 0.95, "min": 0.0, "max": 1.0, "step": 0.01}),
                "min_p": ("FLOAT", {"default": 0.05, "min": 0.0, "max": 1.0, "step": 0.01}),
                "repetition_penalty": ("FLOAT", {"default": 1.05, "min": 0.0, "max": 5.0, "step": 0.01}),
                "presence_penalty": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 5.0, "step": 0.01}),
                "seed": ("INT", {"default": 666, "min": 0, "max": 0xffffffffffffffff}),
                "thinking": ("BOOLEAN", {"default": False}),
                "use_default_template": ("BOOLEAN", {"default": True}),
                "mtp": (["auto", "off", "2", "3", "4", "5"], {"default": "auto"}),
            },
            "optional": {
                "head_text": ("STRING", {"forceInput": True, "tooltip": "覆盖内置头段"}),
                "system_text": ("STRING", {"forceInput": True, "tooltip": "覆盖内置系统规则"}),
                "task_text": ("STRING", {"forceInput": True, "tooltip": "覆盖内置任务指令"}),
                "tail_text": ("STRING", {"forceInput": True, "tooltip": "覆盖内置尾段"}),
            },
            "hidden": {"unique_id": "UNIQUE_ID"},
        }

    def generate(
        self,
        clip,
        base_image,
        style_image,
        max_length,
        temperature,
        top_k,
        top_p,
        min_p,
        repetition_penalty,
        presence_penalty,
        seed,
        thinking,
        use_default_template,
        mtp,
        head_text=None,
        system_text=None,
        task_text=None,
        tail_text=None,
        unique_id=None,
    ):
        head_def, system_def, task_def, tail_def = self.PROMPTS
        head = head_def if head_text is None else head_text
        system = system_def if system_text is None else system_text
        task = task_def if task_text is None else task_text
        tail = tail_def if tail_text is None else tail_text

        # 槽口顺序为 底图→风格，但送入模型仍为 第1张风格图、第2张底图（与旧 666 的 image1 / image2 顺序一致）
        images = flatten_images(style_image) + flatten_images(base_image)

        tokens = clip.tokenize(
            task,
            image=None,
            images=images,
            skip_template=not use_default_template,
            min_length=1,
            thinking=bool(thinking),
            system_prompt=system if use_default_template else "",
        )

        generated = generate_text(
            clip,
            tokens,
            unique_id,
            do_sample=True,
            max_length=max_length,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            min_p=min_p,
            repetition_penalty=repetition_penalty,
            presence_penalty=presence_penalty,
            seed=seed,
            mtp=resolve_mtp(mtp),
        )

        fused, reasoning = split_thinking(generated)
        final_prompt = head + fused + tail
        return (final_prompt, fused, reasoning)
