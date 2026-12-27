# -*- coding: utf-8 -*-
"""室外：建筑线稿/白模 + 风格样本 → 最终实景提示词（ComfyUI 原生 CLIP 文本编码器版）。

与室内节点（WW_ArchIndoorStylePrompt）对齐：模型在节点下拉框里选，槽口与选项一致，
并继承室内节点的结果清洗、退化检测、seed+1 重试与卸载策略；
同时保留 CLIP 后端专有选项（thinking / use_default_template / mtp）。
"""
from ..clipgen import close_clip, ensure_qwen_clip, list_clip_choices, preferred_clip
from ..llmgen import UNLOAD_AFTER, clean_fused, is_degenerate
from ..prompts.outdoor import HEAD_TEXT, SYSTEM_TEXT, TASK_TEXT, TAIL_TEXT
from ..textgen import flatten_images, generate_text, resolve_mtp, split_thinking

# 末尾收尾指令（与室内 CLOSING_TEXT 对应）：抑制模型写前言/自检草稿/英文解释
CLOSING_TEXT = (
    "请严格按以上规则，直接写出最终成品外观描述：全中文、单段、无标题、无编号、无引号、"
    "无换行、无解释，不出现任何尖括号标签或对图片的指称（第1张、第2张、图1、图2、底图、风格图），"
    "也不要复述本段输出要求；全段不少于500字（控制在500–600字），写满8–12个部位。"
)
# 字数不足时重试追加的强调句（与室内 LENGTH_TEXT 对应，语义贴合室外）
LENGTH_TEXT = (
    "注意：全段必须不少于500个汉字；不足500字就继续补充各部位的材料、色彩、光影、绿化与配景细节，"
    "写满500–600字再结束。"
)
# 用户附加要求（extra_prompt）引导语：A 方案，只允许叠加，建筑主体与视角锁定不可动
EXTRA_GUIDE = (
    "\n\n附加要求（仅允许在材质、色彩、光影、绿植、人物与配景环境氛围层面叠加修改；"
    "不得改动底图建筑的体量、层数、层高、立面分格位置、屋顶轮廓、相机视角与画面构图，"
    "不得新增或改动开口、不得增删建筑主体，不得改变输出格式；把它自然融入成品外观描述，不要写出本条要求，"
    "也不要出现“附加要求/额外要求”等字样）："
)


class WWArchOutdoorStylePrompt:
    CATEGORY = "WW/建筑工具箱"
    DESCRIPTION = (
        "室外双图风格迁移（ComfyUI 原生 CLIP 后端，Qwen-Image PE-I2I safetensors 在节点下拉框里选）："
        "槽口从上到下为底图(base_image) → 风格样本(style_image)；送入模型同序：第1张底图、第2张风格样本，"
        "生成融合段后清洗并拼内置头段/尾段，输出可直接给 TextEncodeQwenImage21 的最终提示词（玻璃幕墙为主）。"
        "容错：输出退化或融合段不足 min_chars 时用 seed+1 自动重试。"
        "支持 extra_prompt 附加要求（仅叠加材质/色彩/光影/绿植/人物/配景，建筑主体与视角锁定不可动）。"
    )
    FUNCTION = "generate"
    RETURN_TYPES = ("STRING", "STRING", "STRING", "STRING")
    RETURN_NAMES = ("final_prompt", "fused_segment", "raw", "thinking")
    PROMPTS = (HEAD_TEXT, SYSTEM_TEXT, TASK_TEXT, TAIL_TEXT)

    @classmethod
    def INPUT_TYPES(cls):
        models = list_clip_choices()
        if not models:
            models = ["未找到文本编码器模型"]
        return {
            "required": {
                "base_image": ("IMAGE", {"tooltip": "槽口最上：底图（建筑线稿、白模或实景底图，建筑主体来源）→ 送入模型第 1 张"}),
                "style_image": ("IMAGE", {"tooltip": "底图下方：风格样本图（只提供材质/色彩/光影/绿植/人物/环境氛围线索）→ 送入模型第 2 张"}),
                "model": (models, {"default": preferred_clip(models), "tooltip": "Qwen-Image PE-I2I 文本编码器 safetensors（models/text_encoders，clip_type=qwen_image）"}),
                "max_tokens": ("INT", {"default": 3072, "min": 256, "max": 8192, "step": 64, "tooltip": "融合段生成上限（token）"}),
                "temperature": ("FLOAT", {"default": 0.4, "min": 0.01, "max": 2.0, "step": 0.01}),
                "top_k": ("INT", {"default": 64, "min": 0, "max": 1000}),
                "top_p": ("FLOAT", {"default": 0.95, "min": 0.0, "max": 1.0, "step": 0.01}),
                "min_p": ("FLOAT", {"default": 0.05, "min": 0.0, "max": 1.0, "step": 0.01}),
                "repeat_penalty": ("FLOAT", {"default": 1.05, "min": 0.0, "max": 5.0, "step": 0.01}),
                "presence_penalty": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 5.0, "step": 0.01}),
                "seed": ("INT", {"default": 666, "min": 0, "max": 0xffffffffffffffff}),
                "thinking": ("BOOLEAN", {"default": False, "tooltip": "开启模型思考：思考段会剥离出正文并单独由 thinking 输出，不影响最终提示词"}),
                "unload_mode": ([UNLOAD_AFTER, "保持加载"], {"default": UNLOAD_AFTER, "tooltip": "生成结束后是否卸载文本编码器（释放内存/显存）"}),
                "min_chars": ("INT", {"default": 500, "min": 0, "max": 4000, "step": 50, "tooltip": "融合段最少字数（清洗后长度），不足则重试；0 表示只做退化检测"}),
                "max_attempts": ("INT", {"default": 2, "min": 1, "max": 4, "tooltip": "最多生成次数（含首次），重试时 seed 依次 +1"}),
                "use_default_template": ("BOOLEAN", {"default": True, "tooltip": "使用 ComfyUI 默认对话模板（system 独立传入）；关闭时把 task 当完整模板"}),
                "mtp": (["auto", "off", "2", "3", "4", "5"], {"default": "auto", "tooltip": "多 token 预测（CLIP 后端专有参数）"}),
            },
            "optional": {
                "extra_prompt": ("STRING", {"default": "", "multiline": True, "tooltip": "用户附加要求（可选）：只叠加材质/色彩/光影/绿植/人物/配景；不改建筑体量/层数/分格/视角/构图，不改输出格式；留空=默认行为"}),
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
        use_default_template=True,
        mtp="auto",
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

        # 图序与槽口一致：第1张=底图、第2张=风格样本（与提示词“第1张是底图、第2张是风格样本”的指称对应）
        images = flatten_images(base_image) + flatten_images(style_image)
        if not images:
            raise ValueError("base_image / style_image 没有有效图像输入。")

        min_chars = max(0, int(min_chars))
        attempts = max(1, int(max_attempts))
        extra = (extra_prompt or "").strip()
        task_body = task + (EXTRA_GUIDE + extra if extra else "")
        clip = ensure_qwen_clip(model)
        try:
            best = ""
            best_raw = ""
            best_thinking = ""
            last_err = ""
            for attempt in range(attempts):
                task_cur = task_body + "\n" + CLOSING_TEXT
                if attempt > 0:
                    task_cur = task_cur + "\n" + LENGTH_TEXT
                tokens = clip.tokenize(
                    task_cur,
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
                    max_length=int(max_tokens),
                    temperature=float(temperature),
                    top_k=int(top_k),
                    top_p=float(top_p),
                    min_p=float(min_p),
                    repetition_penalty=float(repeat_penalty),
                    presence_penalty=float(presence_penalty),
                    seed=int(seed) + attempt,
                    mtp=resolve_mtp(mtp),
                )
                cand = clean_fused(generated, head=head, tail=tail)
                _, reasoning = split_thinking(generated)
                if is_degenerate(cand):
                    last_err = "seed=%d 输出退化，原始片段：%r" % (int(seed) + attempt, generated[:120])
                    print(f"[WW 室外提示词] 第 {attempt + 1}/{attempts} 次输出异常：{last_err}", flush=True)
                    continue
                if len(cand) > len(best):
                    best, best_raw, best_thinking = cand, generated, reasoning
                if len(best) >= min_chars:
                    break
                last_err = "seed=%d 融合段 %d 字（少于 %d），原始片段：%r" % (int(seed) + attempt, len(cand), min_chars, generated[:120])
                print(f"[WW 室外提示词] 第 {attempt + 1}/{attempts} 次字幅不足：{last_err}", flush=True)
            if not best:
                raise RuntimeError("模型连续 %d 次未返回可用的融合段（退化或为空），%s" % (attempts, last_err))
            if len(best) < min_chars:
                print(f"[WW 室外提示词] 取最长有效融合段 {len(best)} 字（低于下限 {min_chars}），继续交给下游", flush=True)
            fused, raw, thought = best, best_raw, best_thinking
        finally:
            if unload_mode == UNLOAD_AFTER:
                close_clip()

        final_prompt = head + fused + tail
        return (final_prompt, fused, raw, thought)
