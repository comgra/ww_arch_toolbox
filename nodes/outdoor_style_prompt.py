# -*- coding: utf-8 -*-
"""室外：建筑线稿/白模 + 风格样本 → 最终实景提示词（ComfyUI 原生 CLIP 文本编码器版）。

与室内节点（WW_ArchIndoorStylePrompt）对齐：模型在节点下拉框里选，槽口与选项一致，
并继承室内节点的结果清洗、退化检测、seed+1 重试与卸载策略；
同时保留 CLIP 后端专有选项（thinking / use_default_template / mtp）。
"""
from ..clipgen import close_clip, ensure_qwen_clip, list_clip_choices, preferred_clip
from ..llmgen import (
    UNLOAD_AFTER,
    clean_fused,
    ensure_outdoor_terms,
    is_degenerate,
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
)
from ..prompts.outdoor import HEAD_TEXT, SYSTEM_TEXT, TASK_TEXT, TAIL_TEXT
from ..textgen import flatten_images, generate_text, resolve_mtp, split_thinking

# 末尾收尾指令（与室内 CLOSING_TEXT 对应）：只保留格式约束与玻璃必含词锚点，其余规则在 SYSTEM/TASK，不重复堆叠
CLOSING_TEXT = (
    "只输出成品正文：全中文单段，550–900字，首字直接写建筑部位；不写标题、编号、引号、说明、JSON、键名或字数统计，"
    "不以「这是一段」「以下为」开头。带窗部位玻璃句只写一次，须含超白低铁、Low-E、极细框等距分格、极淡冷蓝紫、"
    "室内暖光、吊顶灯带、家具陈设、外冷内暖；配景写第2张具体植被；按第2张实际天况照实写；实体部位写第2张的材质、颜色与质感。"
)
# 字数不足时重试追加的短句（不陈列可照抄的清单，避免小模型整段复述）
LENGTH_TEXT = (
    "注意：上一次成品不足550字。请补足各部位的材料、色彩、光影与配景细节，直接重新输出完整成品段，"
    "写满550字以上再结束；不要解释或复述本段要求，不得为凑字数新增底图没有的建筑构件。"
)
# 玻璃必含词缺失时重试追加的短句（无缺失词列表时的默认句；有列表时用 glass_fix_text(missing)）
GLASS_FIX_TEXT = (
    "注意：上一次成品缺少玻璃必含关键词。请把六项关键词自然写进带窗部位的玻璃句里"
    "（同材质多部位可并列写一次），直接重新输出完整成品段，不要解释、不要另起清单句、不要复述本条要求。"
)


def glass_fix_text(missing=()):
    """玻璃缺失重试句：只点名缺失的关键词，不重列六项全文（避免被小模型当模板抄进成品）。"""
    terms = [str(x).strip() for x in (missing or ()) if str(x).strip()]
    if not terms:
        return GLASS_FIX_TEXT
    return (
        "注意：上一次成品缺少这些玻璃关键词：%s。请把它们按上述要求自然写进带窗部位的玻璃句里"
        "（同材质多部位可并列写一次），直接重新输出完整成品段，不要解释、不要另起清单句、不要复述本条要求。"
        % "、".join(terms)
    )


# 配景植被缺失或只写笼统词时重试追加的短句（草坪/草坡/小径/天空不能顶替第2张的植被迁移）
VEG_FIX_TEXT = (
    "注意：上一次成品没有写出具体植被。请按第2张在配景里写出具体植被的品类与形态"
    "（针叶或阔叶、乔木或灌木或地被、树干、树冠、叶色等），不得只用乔木、树木、绿化或草坪草坡带过；"
    "直接重新输出完整成品段，不要复述本条要求。"
)
# 用户附加要求（extra_prompt）引导语：只允许叠加；附加要求指定的天气/时段/季节优先于第2张风格迁移
EXTRA_GUIDE = (
    "\n\n附加要求（只允许叠加在材质、色彩、光影、绿植、人物与配景环境氛围上；"
    "若附加要求指定了天气、时段、季节（如雪景、晴天、夜景、黄昏、冬季），它优先于第2张风格样本的对应内容，"
    "直接覆盖成品中的时段、天气、色温、光照与配景表现，不再按第2张迁移这些项；"
    "附加要求里的改动必须写成已完成的成品外观（如「屋顶平台为覆雪的常绿针叶树」「街道上为积雪步道与暖黄路灯」），"
    "不得写成「将……改写为」「替换为」「移除，代之以」「保留……」这类修改底图的指令；"
    "附加要求不得替代建筑主体描述，成品仍须写出至少 3 个建筑部位（塔楼、平台、基座、入口、屋顶等）的材质与形态；"
    "不得改动底图建筑的体量、层数、层高、立面分格位置、屋顶轮廓、相机视角与画面构图，"
    "不得新增或改动开口、不得增删建筑主体，不得改变输出格式；把它自然融入成品外观描述，不要写出本条要求，"
    "也不要出现“附加要求/额外要求”等字样）："
)


class WWArchOutdoorStylePrompt:
    CATEGORY = "WW/建筑工具箱"
    DESCRIPTION = (
        "室外双图风格迁移（ComfyUI 原生 CLIP 后端，Qwen-Image PE-I2I safetensors 在节点下拉框里选）："
        "槽口从上到下为底图(base_image) → 风格样本(style_image)；送入模型同序：第1张底图、第2张风格样本，"
        "生成融合段后清洗并拼内置头段/尾段，输出可直接给 TextEncodeQwenImage21 的最终提示词（超白低铁 Low-E 玻璃幕墙为主）。"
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
                "temperature": ("FLOAT", {"default": 0.3, "min": 0.01, "max": 2.0, "step": 0.01}),
                "top_k": ("INT", {"default": 64, "min": 0, "max": 1000}),
                "top_p": ("FLOAT", {"default": 0.9, "min": 0.0, "max": 1.0, "step": 0.01}),
                "min_p": ("FLOAT", {"default": 0.05, "min": 0.0, "max": 1.0, "step": 0.01}),
                "repeat_penalty": ("FLOAT", {"default": 1.08, "min": 0.0, "max": 5.0, "step": 0.01}),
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
        glass_rule = "超白低铁" in (system + task)
        try:
            best = ""
            best_raw = ""
            best_thinking = ""
            best_score = None
            last_err = ""
            # 一次通过优先：清洗后只要不是编辑指令式且不过短（下限为 min_chars 的一半，最低 120 字）即接受；
            # 缺玻璃词靠结尾兜底补齐，字数略低于 min_chars、植被笼统、天况/人物偏差均只警告不重试。
            hard_min = max(120, min_chars // 2)
            for attempt in range(attempts):
                task_cur = task_body + "\n" + CLOSING_TEXT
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
                cand = clean_fused(generated, head=head, tail=tail, outdoor=True)
                _, reasoning = split_thinking(generated)
                if is_degenerate(cand):
                    last_err = "seed=%d 输出退化，原始片段：%r" % (int(seed) + attempt, generated[:120])
                    print(f"[WW 室外提示词] 第 {attempt + 1}/{attempts} 次输出异常：{last_err}", flush=True)
                    continue
                # 判定对象是清洗后的正文：开头的元说明/JSON 外壳/复述收尾指令句已由 clean_fused 剥掉
                rule_echo = outdoor_is_rule_echo(cand) if glass_rule else False
                if rule_echo:
                    last_err = "seed=%d 清洗后仍复述规则/重试要求，片段：%r" % (int(seed) + attempt, cand[:120])
                    print(f"[WW 室外提示词] 第 {attempt + 1}/{attempts} 次规则复述，判无效：{last_err}", flush=True)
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
                    best, best_raw, best_thinking, best_score = cand, generated, reasoning, score
                if not edit_instr and len(cand) >= hard_min:
                    break
                if edit_instr:
                    last_err = "seed=%d 清洗后仍为编辑指令式（将…改写为/替换为/移除），片段：%r" % (int(seed) + attempt, cand[:100])
                    print(f"[WW 室外提示词] 第 {attempt + 1}/{attempts} 次编辑指令式，尝试重试：{last_err}", flush=True)
                else:
                    last_err = "seed=%d 融合段 %d 字（低于接受下限 %d），片段：%r" % (int(seed) + attempt, len(cand), hard_min, cand[:100])
                    print(f"[WW 室外提示词] 第 {attempt + 1}/{attempts} 次字幅过短，尝试重试：{last_err}", flush=True)
            if not best:
                raise RuntimeError("模型连续 %d 次未返回可用的融合段（退化或为空），%s" % (attempts, last_err))
            if glass_rule and outdoor_missing_terms(best):
                print(f"[WW 室外提示词] 兜底补齐玻璃必含词：{'、'.join(outdoor_missing_terms(best))}", flush=True)
                best = ensure_outdoor_terms(best)
            if glass_rule and outdoor_missing_terms(best):
                print(f"[WW 室外提示词] 警告：融合段仍缺玻璃关键词：{'、'.join(outdoor_missing_terms(best))}，继续交给下游", flush=True)
            if glass_rule and not outdoor_has_vegetation(best):
                print("[WW 室外提示词] 警告：融合段仍未写到植被（树/乔木/灌木/地被/草丛），继续交给下游；可把 max_attempts 调到 3 再试", flush=True)
            elif glass_rule and not outdoor_veg_detailed(best):
                print("[WW 室外提示词] 警告：融合段植被描写笼统（缺具体品类/形态：针叶/阔叶、树干、树冠、叶色等），继续交给下游；可把 max_attempts 调到 3 再试", flush=True)
            if glass_rule and not (outdoor_has_atmosphere(best) or (bool(extra) and outdoor_has_weather_light(best))):
                print("[WW 室外提示词] 警告：融合段未写明具体天况（晴空、蓝天白云、多云/阴、雾、雨、雪、晚霞、夜景、空气通透或朦胧等），风格迁移可能只落在材质上；建议检查第2张风格图或调高温度重试", flush=True)
            if glass_rule and not outdoor_has_enough_parts(best):
                _parts = outdoor_building_parts(best)
                print("[WW 室外提示词] 警告：融合段建筑主体描写偏少（仅识别到 %d 个建筑部位词：%s），附加要求可能挤占了建筑本体描述，继续交给下游" % (len(_parts), "、".join(_parts) or "无"), flush=True)
            if glass_rule and not outdoor_has_people(best):
                print("[WW 室外提示词] 警告：融合段未写到人物（行人/游客/驻足等）；若第2张风格图有人物，人物迁移缺失", flush=True)
            if glass_rule and not outdoor_has_material_color(best):
                print("[WW 室外提示词] 警告：融合段未写到建筑实体的材质与颜色（石材/金属/木/砖/混凝土 + 颜色/质感），第2张的颜色与质感可能未迁移", flush=True)
            if len(best) < min_chars:
                print(f"[WW 室外提示词] 取最长有效融合段 {len(best)} 字（低于下限 {min_chars}），继续交给下游", flush=True)
            fused, raw, thought = best, best_raw, best_thinking
        finally:
            if unload_mode == UNLOAD_AFTER:
                close_clip()

        final_prompt = head + fused + tail
        return (final_prompt, fused, raw, thought)
