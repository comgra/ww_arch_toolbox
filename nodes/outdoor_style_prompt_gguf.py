# -*- coding: utf-8 -*-
"""室外 GGUF 版：建筑线稿/白模 + 风格样本 → 最终实景提示词（GGUF + mmproj 视觉模型）。

与室内节点（WW_ArchIndoorStylePrompt）同后端、同接口：llama-cpp-python + Qwen35ChatHandler
加载 PE-I2I GGUF + mmproj；文案改用 prompts/outdoor.py 内置四段，收尾/重试/附加要求
沿用室外节点的 CLOSING_TEXT / LENGTH_TEXT / EXTRA_GUIDE。
"""
from ..llmgen import (
    UNLOAD_AFTER,
    clean_fused,
    close,
    ensure_outdoor_terms,
    generate_gguf,
    is_degenerate,
    list_gguf_choices,
    outdoor_has_vegetation,
    outdoor_has_people,
    outdoor_has_atmosphere,
    outdoor_has_material_color,
    outdoor_has_weather_light,
    outdoor_building_parts,
    outdoor_has_enough_parts,
    outdoor_is_edit_instruction,
    outdoor_is_rule_echo,
    outdoor_veg_detailed,
    outdoor_missing_terms,
    preferred_choice,
    resolve_model_path,
    tensor_to_data_url,
)
from ..prompts.outdoor import HEAD_TEXT, SYSTEM_TEXT, TASK_TEXT, TAIL_TEXT
from ..textgen import flatten_images, split_thinking
from .outdoor_style_prompt import CLOSING_TEXT, EXTRA_GUIDE, GLASS_FIX_TEXT, LENGTH_TEXT, VEG_FIX_TEXT, glass_fix_text


class WWArchOutdoorStylePromptGGUF:
    CATEGORY = "WW/建筑工具箱"
    DESCRIPTION = (
        "室外双图风格迁移（GGUF+mmproj 视觉模型，与室内节点同模型同后端）："
        "槽口从上到下为底图(base_image) → 风格样本(style_image)；送入模型同序：第1张底图、第2张风格样本，"
        "由 PE-I2I GGUF 看图生成融合段，清洗后拼内置头段/尾段，输出可直接给 TextEncodeQwenImage21 的最终提示词（超白低铁 Low-E 玻璃幕墙为主）。"
        "容错：输出退化或融合段不足 min_chars 时用 seed+1 自动重试。"
        "支持 extra_prompt 附加要求（仅叠加材质/色彩/光影/绿植/人物/配景，建筑主体与视角锁定不可动）。"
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
                "base_image": ("IMAGE", {"tooltip": "槽口最上：底图（建筑线稿、白模或实景底图，建筑主体来源）→ 送入模型第 1 张"}),
                "style_image": ("IMAGE", {"tooltip": "底图下方：风格样本图（只提供材质/色彩/光影/绿植/人物/环境氛围线索）→ 送入模型第 2 张"}),
                "model": (models, {"default": preferred_choice(models), "tooltip": "PE-I2I GGUF 模型（models/LLM，与室内同款）"}),
                "mmproj": (mmprojs, {"default": preferred_choice(mmprojs), "tooltip": "视觉投影模型 mmproj（models/LLM）"}),
                "max_tokens": ("INT", {"default": 3072, "min": 256, "max": 8192, "step": 64, "tooltip": "融合段生成上限（token）"}),
                "temperature": ("FLOAT", {"default": 0.3, "min": 0.01, "max": 2.0, "step": 0.01}),
                "top_k": ("INT", {"default": 64, "min": 0, "max": 1000}),
                "top_p": ("FLOAT", {"default": 0.9, "min": 0.0, "max": 1.0, "step": 0.01}),
                "min_p": ("FLOAT", {"default": 0.05, "min": 0.0, "max": 1.0, "step": 0.01}),
                "repeat_penalty": ("FLOAT", {"default": 1.08, "min": 0.0, "max": 5.0, "step": 0.01}),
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
        glass_rule = "超白低铁" in (system + task)
        try:
            best = ""
            best_raw = ""
            best_score = None
            last_err = ""
            # 一次通过优先：清洗后只要不是编辑指令式且不过短（下限为 min_chars 的一半，最低 120 字）即接受；
            # 缺玻璃词靠结尾兜底补齐，字数略低于 min_chars、植被笼统、天况/人物偏差均只警告不重试。
            hard_min = max(120, min_chars // 2)
            for attempt in range(attempts):
                closing = CLOSING_TEXT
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
                cand = clean_fused(raw, head=head, tail=tail, outdoor=True)
                if is_degenerate(cand):
                    last_err = "seed=%d 输出退化，原始片段：%r" % (int(seed) + attempt, raw[:120])
                    print(f"[WW 室外提示词 GGUF] 第 {attempt + 1}/{attempts} 次输出异常：{last_err}", flush=True)
                    continue
                # 判定对象是清洗后的正文：开头的元说明/JSON 外壳/复述收尾指令句已由 clean_fused 剥掉
                rule_echo = outdoor_is_rule_echo(cand) if glass_rule else False
                if rule_echo:
                    last_err = "seed=%d 清洗后仍复述规则/重试要求，片段：%r" % (int(seed) + attempt, cand[:120])
                    print(f"[WW 室外提示词 GGUF] 第 {attempt + 1}/{attempts} 次规则复述，判无效：{last_err}", flush=True)
                    continue
                edit_instr = outdoor_is_edit_instruction(cand) if glass_rule else False
                missing = outdoor_missing_terms(cand) if glass_rule else []
                has_veg = outdoor_has_vegetation(cand) if glass_rule else True
                veg_detail = outdoor_veg_detailed(cand) if glass_rule else True
                has_air = (outdoor_has_atmosphere(cand) or (bool(extra) and outdoor_has_weather_light(cand))) if glass_rule else True
                has_people = outdoor_has_people(cand) if glass_rule else True
                parts_ok = outdoor_has_enough_parts(cand) if glass_rule else True
                score = (len(missing) == 0, veg_detail, has_veg, not edit_instr, parts_ok, has_air, has_people, len(cand))
                if best_score is None or score > best_score:
                    best, best_raw, best_score = cand, str(raw), score
                if not edit_instr and len(cand) >= hard_min:
                    break
                if edit_instr:
                    last_err = "seed=%d 清洗后仍为编辑指令式（将…改写为/替换为/移除），片段：%r" % (int(seed) + attempt, cand[:100])
                    print(f"[WW 室外提示词 GGUF] 第 {attempt + 1}/{attempts} 次编辑指令式，尝试重试：{last_err}", flush=True)
                else:
                    last_err = "seed=%d 融合段 %d 字（低于接受下限 %d），片段：%r" % (int(seed) + attempt, len(cand), hard_min, cand[:100])
                    print(f"[WW 室外提示词 GGUF] 第 {attempt + 1}/{attempts} 次字幅过短，尝试重试：{last_err}", flush=True)
            if not best:
                raise RuntimeError("模型连续 %d 次未返回可用的融合段（退化或为空），%s" % (attempts, last_err))
            if glass_rule and outdoor_missing_terms(best):
                print(f"[WW 室外提示词 GGUF] 兜底补齐玻璃必含词：{'、'.join(outdoor_missing_terms(best))}", flush=True)
                best = ensure_outdoor_terms(best)
            if glass_rule and outdoor_missing_terms(best):
                print(f"[WW 室外提示词 GGUF] 警告：融合段仍缺玻璃关键词：{'、'.join(outdoor_missing_terms(best))}，继续交给下游", flush=True)
            if glass_rule and not outdoor_has_vegetation(best):
                print("[WW 室外提示词 GGUF] 警告：融合段仍未写到植被（树/乔木/灌木/地被/草丛），继续交给下游；可把 max_attempts 调到 3 再试", flush=True)
            elif glass_rule and not outdoor_veg_detailed(best):
                print("[WW 室外提示词 GGUF] 警告：融合段植被描写笼统（缺具体品类/形态：针叶/阔叶、树干、树冠、叶色等），继续交给下游；可把 max_attempts 调到 3 再试", flush=True)
            if glass_rule and not (outdoor_has_atmosphere(best) or (bool(extra) and outdoor_has_weather_light(best))):
                print("[WW 室外提示词 GGUF] 警告：融合段未写明具体天况（晴空、蓝天白云、多云/阴、雾、雨、雪、晚霞、夜景、空气通透或朦胧等），风格迁移可能只落在材质上；建议检查第2张风格图或调高温度重试", flush=True)
            if glass_rule and not outdoor_has_enough_parts(best):
                _parts = outdoor_building_parts(best)
                print("[WW 室外提示词 GGUF] 警告：融合段建筑主体描写偏少（仅识别到 %d 个建筑部位词：%s），附加要求可能挤占了建筑本体描述，继续交给下游" % (len(_parts), "、".join(_parts) or "无"), flush=True)
            if glass_rule and not outdoor_has_people(best):
                print("[WW 室外提示词 GGUF] 警告：融合段未写到人物（行人/游客/驻足等）；若第2张风格图有人物，人物迁移缺失", flush=True)
            if glass_rule and not outdoor_has_material_color(best):
                print("[WW 室外提示词 GGUF] 警告：融合段未写到建筑实体的材质与颜色（石材/金属/木/砖/混凝土 + 颜色/质感），第2张的颜色与质感可能未迁移", flush=True)
            if len(best) < min_chars:
                print(f"[WW 室外提示词 GGUF] 取最长有效融合段 {len(best)} 字（低于下限 {min_chars}），继续交给下游", flush=True)
            fused, raw = best, best_raw
        finally:
            if unload_mode == UNLOAD_AFTER:
                close()

        final_prompt = head + fused + tail
        thought = split_thinking(raw)[1] if raw else ""
        return (final_prompt, fused, raw, thought)
