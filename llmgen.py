# -*- coding: utf-8 -*-
"""工具箱共用：llama-cpp-python 加载 PE-I2I GGUF + mmproj 视觉模型，双图生成提示词。

与 688（Goohaitools QwenImagePromptOptimizer）用同款模型与推理后端（llama-cpp + Qwen35ChatHandler），
但不注入它的图像编号 / Optimize 前缀 / JSON 契约规则——规则完全由本工具箱的四段文案控制，
输出为可直接给 TextEncodeQwenImage21 的成品画面描述。
"""
from __future__ import annotations

import base64
import gc
import io
import json
import os
import re
import threading
from time import monotonic

_LOCK = threading.RLock()
_CACHE = {"llm": None, "sig": None}

UNLOAD_AFTER = "运行后自动卸载"
UNLOAD_KEEP = "保持加载"

# 用 chr 拼尖括号，避免源码里出现图像标签字面量
_IMAGE_TAG_RE = re.compile(
    chr(60) + r"\s*/?\s*image[^" + chr(62) + r"]*" + chr(62),
    re.IGNORECASE,
)
_FENCE_RE = re.compile(r"^\s*```(?:json|text)?\s*|\s*```\s*$", re.IGNORECASE)
# 规则禁用的词：统一改称“实景图”
_BANNED_TERM_RE = re.compile(r"效果图|渲染图|示意图|概念图")
_BANNED_TERM_FIX = (
    ("灯光渲染", "灯光营造"),
    ("渲染效果", "画面效果"),
    ("渲染质感", "画面质感"),
    ("渲染为", "呈现为"),
    ("渲染成", "呈现为"),
    ("渲染出", "呈现出"),
    ("改为", "为"),
    ("隐约可见", "可见"),
    ("隐约透出", "透出"),
    ("隐约", ""),
    ("蓝色玻璃幕墙", "超白低铁高透玻璃幕墙"),
    ("蓝色玻璃", "超白低铁高透玻璃"),
    ("细密的深灰金属框格", "极细深灰金属框"),
    ("细密的深灰金属框", "极细深灰金属框"),
    ("细密深灰金属框格", "极细深灰金属框"),
    ("细密金属框", "极细金属框"),
)
# 仅室外节点启用（outdoor=True）：室内不动，保持与旧版一致
_OUTDOOR_TERM_FIX = (
    ("超白低铁高透玻璃", "超白低铁、高透低反射 Low-E 镀膜玻璃"),
    ("超白低铁的高透低反射", "超白低铁、高透低反射"),
    ("超白低铁高透低反射", "超白低铁、高透低反射"),
    ("高透低反射镀膜玻璃", "高透低反射 Low-E 镀膜玻璃"),
    ("摄影效果", "实景效果"),
)


# ---------------------------------------------------------------- 模型发现

def _comfy_root():
    # .../ComfyUI/custom_nodes/ww_arch_toolbox/llmgen.py -> .../ComfyUI
    here = os.path.dirname(os.path.abspath(__file__))
    return os.path.dirname(os.path.dirname(here))


def _llm_roots():
    roots = []
    try:
        import folder_paths
        base = getattr(folder_paths, "models_dir", None)
        if base:
            roots += [os.path.join(base, "LLM"), os.path.join(base, "llm")]
        reg = getattr(folder_paths, "folder_names_and_paths", {}).get("LLM")
        if reg:
            roots += list(reg[0])
    except Exception:
        pass
    root = _comfy_root()
    roots += [os.path.join(root, "models", "LLM"), os.path.join(root, "models", "llm")]
    seen, out = set(), []
    for r in roots:
        try:
            r = os.path.normpath(os.path.abspath(r))
        except Exception:
            continue
        if r not in seen and os.path.isdir(r):
            seen.add(r)
            out.append(r)
    return out


def list_llm_models():
    """列出 models/LLM 下的全部 gguf（相对名，正斜杠）。"""
    names = set()
    try:
        import folder_paths
        for n in folder_paths.get_filename_list("LLM"):
            if str(n).lower().endswith(".gguf"):
                names.add(str(n).replace("\\", "/"))
    except Exception:
        pass
    for root in _llm_roots():
        for dp, _dn, fs in os.walk(root):
            for f in fs:
                if f.lower().endswith(".gguf"):
                    rel = os.path.relpath(os.path.join(dp, f), root).replace("\\", "/")
                    names.add(rel)
    return sorted(names)


def list_gguf_choices():
    """返回 (模型列表, mmproj 列表)。"""
    all_names = list_llm_models()
    mmproj = [n for n in all_names if "mmproj" in os.path.basename(n).lower()]
    models = [n for n in all_names if n not in mmproj]
    return models, mmproj


def preferred_choice(choices, keywords=("PE-I2I", "pe_i2i", "I2I")):
    if not choices:
        return ""
    for kw in keywords:
        for c in choices:
            if kw.lower() in c.lower():
                return c
    return choices[0]


def resolve_model_path(name):
    """把下拉框里的相对名解析成磁盘绝对路径。"""
    name = str(name or "").strip()
    if not name:
        raise ValueError("模型文件名为空。")
    if os.path.isabs(name) and os.path.isfile(name):
        return name
    try:
        import folder_paths
        p = folder_paths.get_full_path("LLM", name)
        if p and os.path.isfile(p):
            return p
    except Exception:
        pass
    for root in _llm_roots():
        p = os.path.join(root, name)
        if os.path.isfile(p):
            return p
    raise FileNotFoundError(f"找不到 GGUF 模型：{name}（已搜索 models/LLM）")


# ---------------------------------------------------------------- 图片编码

def tensor_to_data_url(img, max_side=768):
    """ComfyUI IMAGE 切片 [1,H,W,C] -> JPEG data URL（长边限制）。"""
    import numpy as np
    from PIL import Image

    if img is None:
        return ""
    t = img
    if getattr(t, "dim", lambda: 0)() == 4:
        t = t[0]
    arr = t.detach().cpu().numpy() if hasattr(t, "detach") else np.asarray(t)
    arr = np.clip(arr * 255.0, 0, 255).astype(np.uint8)
    if arr.ndim == 2:
        arr = np.stack([arr] * 3, axis=-1)
    if arr.shape[-1] == 1:
        arr = np.repeat(arr, 3, axis=-1)
    if arr.shape[-1] >= 4:
        arr = arr[..., :3]
    pil = Image.fromarray(arr)
    w, h = pil.size
    if max_side and max(w, h) > int(max_side):
        scale = float(max_side) / float(max(w, h))
        pil = pil.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.LANCZOS)
    buf = io.BytesIO()
    pil.save(buf, format="JPEG", quality=92, optimize=False)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


# ---------------------------------------------------------------- 推理

def _interrupt_checker():
    try:
        import comfy.model_management as mm
        fn = getattr(mm, "throw_exception_if_processing_interrupted", None)
        return fn if callable(fn) else None
    except Exception:
        return None


def _maybe_free_comfy_memory(required_bytes):
    """显存不够放下 GGUF + mmproj 时，让 ComfyUI 先腾出显存（沿用 688 的思路）。"""
    try:
        import comfy.model_management as mm
        dev = mm.get_torch_device()
        free = int(mm.get_free_memory(dev))
        if required_bytes > 0 and free > 0 and free < required_bytes:
            mm.free_memory(1e30, dev)
    except Exception:
        pass


def _vision_use_gpu(model_path, mmproj_path):
    try:
        import torch
        if not torch.cuda.is_available():
            return False
        free, _total = torch.cuda.mem_get_info()
    except Exception:
        return False
    required = 0
    for p in (model_path, mmproj_path):
        if p and os.path.isfile(p):
            required += os.path.getsize(p)
    return required > 0 and int(free) > int(required * 1.25)


def _close_llm():
    with _LOCK:
        llm = _CACHE.get("llm")
        _CACHE["llm"] = None
        _CACHE["sig"] = None
        if llm is not None:
            try:
                llm.close()
            except Exception:
                pass
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass
    try:
        import comfy.model_management as mm
        mm.soft_empty_cache()
    except Exception:
        pass


def _ensure_llm(model_path, mmproj_path, n_ctx, enable_vision=True, enable_thinking=False):
    try:
        from llama_cpp import Llama
        from llama_cpp.llama_chat_format import Qwen35ChatHandler
    except Exception as exc:  # pragma: no cover
        raise RuntimeError(f"llama-cpp-python 不可用：{exc}") from exc

    sig = (
        os.path.abspath(model_path),
        os.path.abspath(mmproj_path) if mmproj_path else "",
        int(n_ctx),
        bool(enable_vision),
        bool(enable_thinking),
    )
    with _LOCK:
        if _CACHE.get("llm") is not None and _CACHE.get("sig") == sig:
            return _CACHE["llm"]
        _close_llm()
        required = 0
        for p in (model_path, mmproj_path):
            if p and os.path.isfile(p):
                required += os.path.getsize(p)
        _maybe_free_comfy_memory(int(required * 1.25))
        handler = None
        if enable_vision and mmproj_path:
            handler = Qwen35ChatHandler(
                mmproj_path=mmproj_path,
                use_gpu=_vision_use_gpu(model_path, mmproj_path),
                add_vision_id=True,
                enable_thinking=bool(enable_thinking),
                verbose=False,
            )
        try:
            llm = Llama(
                model_path=model_path,
                chat_handler=handler,
                n_gpu_layers=-1,
                n_ctx=int(n_ctx),
                n_batch=2048,
                n_ubatch=512,
                verbose=False,
            )
        except Exception:
            _close_llm()
            raise
        _CACHE["llm"] = llm
        _CACHE["sig"] = sig
        return llm


def _send_progress(text, node_id):
    try:
        from .textgen import STREAM_PROGRESS_TEXT
        if not STREAM_PROGRESS_TEXT:
            return
    except Exception:
        pass
    if not node_id:
        return
    try:
        from server import PromptServer
        server = getattr(PromptServer, "instance", None)
        if server is None:
            return
        client_id = getattr(server, "client_id", None)
        if client_id is not None:
            server.send_progress_text(text, str(node_id), client_id)
    except Exception:
        pass


def _normalize_messages(system_prompt, user_prompt, image_urls, closing_prompt=""):
    if image_urls:
        content = [{"type": "text", "text": user_prompt}]
        for url in image_urls:
            content.append({"type": "image_url", "image_url": {"url": url}})
        # 视觉 token 之后必须再跟一段文本作为“当前问题”，与 688 的末尾语言指令同理；
        # 否则用户消息以图像结尾，模型容易从引号/空格开始退化复读。
        if closing_prompt:
            content.append({"type": "text", "text": closing_prompt})
        user_content = content
    else:
        user_content = user_prompt
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_content},
    ]


def generate_gguf(
    *,
    model_path,
    mmproj_path,
    system_prompt,
    user_prompt,
    image_urls,
    n_ctx=16384,
    max_tokens=2048,
    temperature=0.3,
    top_k=30,
    top_p=0.9,
    min_p=0.05,
    repeat_penalty=1.05,
    presence_penalty=0.0,
    seed=666,
    node_id=None,
    closing_prompt="",
    enable_thinking=False,
):
    """与 688 同后端（llama-cpp + Qwen35ChatHandler）的纯文本生成，带流式预览。

    不注入任何图像编号 / JSON 契约规则；messages 完全来自调用方给的 system / user 文案。
    closing_prompt 会追加在图像之后，作为助手作答前的最后一段文本指令。
    enable_thinking=True 时开启模型思考段（Qwen35ChatHandler 的 enable_thinking）；
    presence_penalty 透传给 llama.cpp 的 present_penalty（为 0 时不传，保持默认行为）。
    """
    checkpoint = _interrupt_checker()
    llm = _ensure_llm(
        model_path,
        mmproj_path,
        n_ctx,
        enable_vision=bool(image_urls),
        enable_thinking=bool(enable_thinking),
    )
    messages = _normalize_messages(system_prompt, user_prompt, image_urls, closing_prompt)
    kwargs = dict(
        messages=messages,
        temperature=float(temperature),
        top_p=float(top_p),
        top_k=int(top_k),
        min_p=float(min_p),
        repeat_penalty=float(repeat_penalty),
        max_tokens=int(max_tokens),
        seed=int(seed) & 0xFFFFFFFF,
        stream=True,
    )
    if float(presence_penalty) != 0.0:
        kwargs["present_penalty"] = float(presence_penalty)

    def _cleanup_state():
        try:
            if hasattr(llm, "n_tokens"):
                llm.n_tokens = 0
        except Exception:
            pass
        ctx = getattr(llm, "_ctx", None)
        if ctx is not None:
            for name, args in (("kv_cache_clear", ()), ("memory_clear", (True,))):
                fn = getattr(ctx, name, None)
                if callable(fn):
                    try:
                        fn(*args)
                        break
                    except Exception:
                        continue

    try:
        if checkpoint:
            checkpoint()
        try:
            stream = llm.create_chat_completion(**kwargs)
        except Exception:
            if checkpoint:
                checkpoint()
            _cleanup_state()
            fallback = dict(kwargs)
            fallback.pop("stream", None)
            resp = llm.create_chat_completion(**fallback)
            text = (resp.get("choices", [{}])[0].get("message", {}) or {}).get("content", "") or ""
            _send_progress(text, node_id)
            return text

        if isinstance(stream, dict):
            text = (stream.get("choices", [{}])[0].get("message", {}) or {}).get("content", "") or ""
            _send_progress(text, node_id)
            return text

        parts = []
        next_push = 0.0
        for chunk in stream:
            if checkpoint:
                checkpoint()
            if not isinstance(chunk, dict) and hasattr(chunk, "model_dump"):
                chunk = chunk.model_dump()
            choice = chunk.get("choices", [{}])[0] if isinstance(chunk, dict) else {}
            delta = choice.get("delta", {}) if isinstance(choice, dict) else {}
            content = delta.get("content") if isinstance(delta, dict) else None
            if content:
                parts.append(str(content))
                now = monotonic()
                if now >= next_push:
                    next_push = now + 0.1
                    _send_progress("".join(parts), node_id)
        text = "".join(parts)
        _send_progress(text, node_id)
        return text
    finally:
        _cleanup_state()


# ---------------------------------------------------------------- 结果清洗

def _tag_to_words(match):
    """模型回写的图像引用标签 → 自然中文（1=底图/画面，2=风格样本/参考风格）。"""
    m = re.search(r"(\d+)", match.group(0))
    n = int(m.group(1)) if m else 1
    return "画面" if n == 1 else "参考风格"


_TRAILING_META_HINTS = (
    "只输出", "不要标题", "不要解释", "不要换行", "不要编号",
    "不输出解释", "不要引号", "不输出", "无需解释", "不要前言",
    "不要复述", "输出要求", "不要输出",
)


def _strip_trailing_meta(t):
    """去掉模型复述的输出格式要求（只允许出现在段尾的元指令分句）。"""
    s = t.strip()
    for _ in range(3):
        if not s:
            break
        # 只在最后一句里找元指令提示词
        core = s.rstrip("。！？!? ")
        cuts = [m.start() for m in re.finditer(r"[。！？!?]", core)]
        cut = cuts[-1] if cuts else -1
        head, last = s[: cut + 1], s[cut + 1:]
        pos = -1
        for h in _TRAILING_META_HINTS:
            p = last.rfind(h)
            if p >= 0 and (pos < 0 or p < pos):
                pos = p
        if pos < 0:
            break
        # 往前找到该分句的分隔符（逗号/分号/冒号），整句元指令一起砍掉
        seg = last[:pos]
        m = None
        for sep in ("，", "；", ",", ";", "：", ":"):
            i = seg.rfind(sep)
            if i > (m if m is not None else -1):
                m = i
        if m is None:
            # 元指令独占最后一句：直接删除该句
            s = head.strip()
            continue
        kept = last[:m]
        tail_punct = "。" if kept and kept[-1] not in "。！？!?" else ""
        s = (head + kept + tail_punct).strip()
    return s


def is_degenerate(text):
    """判断输出是否异常/退化（空、复读引号/空格、几乎没有中文正文、超长、混入英文自检草稿）。"""
    t = str(text or "")
    stripped = re.sub(r"[\s\"'“”‘’「」『』，。、；：:,.!?！？()（）\[\]【】]", "", t)
    cjk = len(re.findall(r"[\u4e00-\u9fff]", t))
    if cjk < 20:
        return True
    if not stripped:
        return True
    # 成品融合段目标 500–800 字；超过 2000 字说明模型在输出草稿/自检复述，不直接采用
    if len(t) > 2000:
        return True
    # 全中文要求：混入成段英文（如 "Let me check the constraints…"）同样视为异常
    if len(re.findall(r"[A-Za-z]", t)) > 48:
        return True
    q = t.count('"') + t.count("'")
    if q > max(8, len(t) // 2):
        return True
    return False


def _fix_terms(t, outdoor=False):
    """把规则禁用的“效果图/渲染图”等词统一改称“实景图”，并把残留的“渲染”改成“营造/呈现”。"""
    t = _BANNED_TERM_RE.sub("实景图", t)
    for a, b in _BANNED_TERM_FIX:
        t = t.replace(a, b)
    if outdoor:
        for a, b in _OUTDOOR_TERM_FIX:
            t = t.replace(a, b)
    return t


_JSON_TEXT_KEYS = (
    "rewritten_prompt", "final_prompt", "final output", "final_output", "finalOutput",
    "prompt", "output", "content", "text", "description", "result",
)
# JSON 外壳残片：键名前缀（"final output": ...）与结尾计数尾巴（, "char count": 620}）
_JSON_KEY_PREFIX_RE = re.compile(
    r'^\s*["\'“]?(?:final[\s_]?output|final_output|output|result|answer|正文|成品正文|成品)["\'”]?\s*[:：]\s*["\'“]?\s*',
    re.I,
)
_JSON_COUNT_TAIL_RE = re.compile(
    r'\s*["\'”]?\s*[,，]\s*["\'“]?(?:char\s*count|char_count|word\s*count|字数统计|字数统计值|字数)["\'”]?\s*[:：]\s*\d+\s*[}"\'”]?\s*$|'
    r'\s*["\'”]?\s*[,，]?\s*\}\s*$',
    re.I,
)


def _strip_json_shell(s):
    """去掉残留的 JSON 键名前缀（"final output":）与计数尾巴（, "char count": 620}）。"""
    t = str(s or "")
    t = _JSON_KEY_PREFIX_RE.sub("", t)
    for _ in range(4):
        t2 = _JSON_COUNT_TAIL_RE.sub("", t)
        if t2 == t:
            break
        t = t2
    return t.strip()


def _extract_json_field(s):
    """从键值外壳（可能是 {"output": "..."} 残片、缺花括号或尾部截断）里取出文本字段。"""
    for key in _JSON_TEXT_KEYS:
        m = re.search(r'(?:^|[{,]\s*)"?' + re.escape(key) + r'"?\s*:\s*["“]?', s)
        if not m:
            continue
        i = m.end()
        buf = []
        while i < len(s):
            ch = s[i]
            if ch == "\\" and i + 1 < len(s):
                nxt = s[i + 1]
                buf.append("\n" if nxt == "n" else nxt)
                i += 2
                continue
            if ch == '"':
                break
            buf.append(ch)
            i += 1
        val = "".join(buf).strip().rstrip("，,").strip()
        if val:
            return val
    return ""


def _unwrap_jsonish(t):
    """剥掉模型包上的 JSON 外壳（含 "output": "..." 残片、缺花括号、键值尾部截断）。

    合法对象（{"rewritten_prompt": "..."}）取文本字段；
    非法对象（{"正文"}，没有键名）也要去掉最外层花括号与首尾引号，不能原样留进提示词。
    """
    s = str(t or "").strip()
    if not s:
        return t
    obj = None
    try:
        obj = json.loads(s if s.startswith("{") else "{" + s + "}")
    except Exception:
        m = re.search(r"\{[\s\S]*\}", s)
        if m:
            try:
                obj = json.loads(m.group(0))
            except Exception:
                obj = None
    if isinstance(obj, dict):
        for key in _JSON_TEXT_KEYS:
            val = obj.get(key) or obj.get(key.replace(" ", "_"))
            if isinstance(val, str) and val.strip():
                return _strip_json_shell(val.strip())
    # 非 JSON / 残片：按 "key": "..." 抽取值（含开头就是 output": "..." 的情况）
    if ":" in s and '"' in s:
        val = _extract_json_field(s)
        if val:
            return _strip_json_shell(val)
    # 没有花括号但有键名前缀（如 '"final output": 左侧塔楼…'）：剥掉前缀后直接当正文
    if _JSON_KEY_PREFIX_RE.match(s):
        core = _strip_json_shell(s)
        if core:
            return core
    if not s.startswith("{"):
        return t
    core = s[1:].strip()
    if core.endswith("}"):
        core = core[:-1].strip()
    core = core.replace('\\"', '"').replace("\\n", "")
    if len(core) >= 2 and core[0] in "\"“「" and core[-1] in "\"”」":
        core = core[1:-1].strip()
    core = _strip_json_shell(core)
    return core if core else t


_LEAK_META_RE = re.compile(
    r"(?:不少于|不多于|至少|最多|全段|整段)\s*\d+\s*汉?字|"
    r"(?:全段|整段)(?:文字|内容|篇幅)?(?:必须)?(?:不少于|至少)\s*\d+\s*汉?字|"
    r"\d+\s*[至到\-–—~]\s*\d+\s*汉?字|"
    r"控制在\s*\d+\s*[字个]|"
    r"\d+\s*[至到\-–—~]\s*\d+\s*个?部位|"
    r"逐项写满|逐项写足|逐项覆盖|写满\s*\d|写足\s*\d|字数|"
    r"(?:不写|不出现|不输出|严禁|禁用|不得|不要)[^，。；]*(?:分辨率|比例|画幅|相机型号|编号|标题|引号|尖括号|输出要求|检查过程|草稿)|"
    r"(?:每个部位|同一材质|各部位)[^，。；]{0,12}(?:只写|同名同色|同一颜色|一种确定|唯一)|"
    r"(?:材质|颜色|元素)[^，。；]{0,8}(?:直接落|落在|写在)(?:具体)?部位|"
    r"^(?:具体)?(?:部位|材质|颜色|色彩|画面|外观)[^，。；]{0,10}(?:描述|说明)$|"
    r"成品(?:外观|画面|实景|图像)?描述|成品(?:外观|画面)|(?:外观|画面)描述正文|"
    r"全段文字只描述|只描述上述|只描述可见部位|(?:全段|整段)(?:文字|内容)?只(?:描述|写)|"
    r"(?:机位高度|机位|镜头角度|朝向|透视关系|取景范围)[^，。；]{0,16}(?:保持不变|不变|一致)|"
    r"(?:不新增|不添加|不加)[^，。；]{0,8}(?:门洞|台阶|雨棚|挑檐|阳台栏杆|屋顶构筑|屋顶天窗)|"
    r"(?:写实|建筑|实景)?摄影质感"
)
# 仅室外节点启用（outdoor=True）：室外新增的元指令拦截规则
_OUTDOOR_LEAK_META_RE = re.compile(
    r"一律不(?:写|提|描述|出现|赘述)|均不(?:写|描写|描述)|不(?:写|提)底图[^，。；]{0,6}(?:没有|无)|"
    r"(?:配景|环境|植被|建筑|材质|色彩)(?:按|照)[^，。；]{0,10}(?:迁移|写实迁移)|写实迁移|"
    r"(?:以|将)[^，。；]{0,14}(?:底图|第1张|输入图)[^，。；]{0,14}(?:为主体|为唯一|为准)|"
    r"(?:全段|整段)(?:文字|内容|描述)?[^，。；]{0,12}(?:作?主语|组织为|依次为|顺序为|由主到次|从主到次)|"
    r"组织为|依次为|罗列如下|清单如下|按顺序(?:写|列出)|"
    r"没有(?:任何|出现|设置)?(?:底图|风格图|参考图)?的?[^，。；]{0,10}(?:门洞|台阶|雨棚|挑檐|屋顶构筑)|"
    r"只(?:呈现|写|保留|出现|画)[^，。；]{0,8}(?:底图|第1张|输入图|原图)|"
    r"逐字(?:写为|写出|呈现|出现|照抄|照写|抄写)|照抄|"
    # 2026-12-28 补漏：字数约束（含中文数字）、套话开场、按图辨认/书写的任务复述
    r"(?:全段|整段|本段)(?:文字|内容|篇幅|描述)?[^，。；]{0,6}"
    r"(?:不少于|至少|不多于|最多|控制在|写满|写足|达到)[^，。；]{0,8}(?:[一二三四五六七八九十百千0-9]+)\s*(?:个)?(?:汉)?字|"
    r"(?:不少于|至少|控制在)\s*[一二三四五六七八九十百千0-9]+\s*(?:个)?(?:汉)?字|"
    r"^(?:这|那)?是一?(?:张|段|份|个)[^，。；]{0,18}(?:成品图|成品描述|实景图|实景描述|摄影图|摄影成品|效果图|画面描述)$|"
    r"^一?(?:张|段)[^，。；]{0,16}(?:成品图|成品描述|实景图|实景描述)$|"
    r"(?:按|照|依据|依照)[^，。；]{0,8}(?:第[12一二]张|底图|风格图|参考图)[^，。；]{0,12}"
    r"(?:辨认|识别|提取|迁移|写实呈现|呈现|书写|写)|"
    r"单一视角|单一主光方向|主光方向唯一|时段与主光方向唯一|数量克制|每个部位只写一种|同一材质同名同色|"
    # 2026-12-28 补漏：过程用词（按辨认出的…写实 / 照实）
    r"按辨认出的|照实(?:写|呈现|描述)?|"
    # 2026-12-29 补漏：规则/重试要求复述（逐字写全、以部位为主语写全、按实际部位写全、不得复述本条要求等）
    r"按[^，。；]{0,8}(?:实际)?部位写全|按画面实际部位|"
    r"不得复述本条要求|不得以无主语的清单句开头|不必每处重复|材质与六项一次写全|"
    r"逐字写全|逐字落实|以部位为主语写全|不得遗漏任何带窗部位|"
    r"(?:以部位名?为(?:主体|主语))|逐处写全|"
    r"请严格按以上规则|输出前(?:最后)?核对|上一次(?:输出|成品)|"
    r"保留[^，。；]{0,8}(?:原有|原状|原样|底图)|原样保留|保持原样|"
    # 2026-12-29 补漏：复述收尾指令/重试句（核对要点、不得改写拆项、直接重新输出成品段等）
    r"核对要点|带窗部位不遗漏|玻璃句只在带窗部位|玻璃句只写一次|首字直接写建筑部位|键名或字数统计|"
    r"按第2张实际天况照实写|只输出成品正文|不得改写[、，]?拆项|重复补写|"
    r"配景写出第2张|按第2张实际天况(?:照实写|（)|直接写出最终成品|全中文单段|不复述输出要求|"
    r"写满\s*[0-9一二三四五六七八九十]+\s*字|不得为凑字数|直接重新输出完整成品段|"
    r"注意：上一次|请把[^，。；]{0,30}自然写进|「（部位）为超白低铁|字数约?\s*\d+\s*[–\-~至]\s*\d+\s*字|"
    r"玻璃句只写一次|首字直接写建筑部位|键名或字数统计|按第2张实际天况照实写|只输出成品正文|不写标题[、，]?编号"
)
# 室外：整句均为元指令/规则复述时整句删除（先分句删会留下半截套话）
_OUTDOOR_META_SENT_RE = re.compile(
    r"(?:按|照|依据|依照)[^，。；]{0,8}(?:底图|原图|输入图|输入画面|输入图像|第[12一二]张)[^。！？]{0,20}"
    r"(?:书写|描写|描述|排列|组织)|"
    r"各部位按[^。！？]{0,14}(?:书写|描述|排列)|"
    r"单一视角|主光方向唯一|时段与主光方向唯一|"
    # 2026-12-28 补漏：复述输出格式要求（全段单成文，无标题、无编号、无引号、无换行）
    r"单成文|无标题|无编号|无引号|无换行|输出格式[：:]?|"
    # 2026-12-29 补漏：整句删除规则/重试要求复述
    r"逐字写全|逐字落实|以部位为主语写全|按[^。！？]{0,8}(?:实际)?部位写全|"
    r"不得复述本条要求|不得以无主语的清单句开头|不必每处重复|"
    r"不得遗漏任何带窗部位|材质与六项一次写全|上一次(?:输出|成品)|"
    r"玻璃句只写一次|首字直接写建筑部位|键名或字数统计|按第2张实际天况照实写|只输出成品正文|"
    r"(?:全段|整段|本段)[^。！？]{0,12}(?:以部位名?为(?:主体|主语)|逐处写全)"
)
# 模型把底图线稿的线条当成成品风格时写出的画风词（与“实景摄影”矛盾），整句删除
_LEAK_STYLE_RE = re.compile(
    r"手绘|插画|卡通|漫画|描边|平涂|笔触|线稿质感|线条感|画风|"
    r"线条(?:清晰|利落|流畅|规整|简洁)"
)
_LEAK_IMG_WORDS = re.compile(r"(底图|线稿|白模|输入图|输入图像|参考图|风格图|草图|参考样本|风格样本)")
_LEAK_META_CUES = re.compile(
    r"(取自|来自|对应|渲染为|渲染成|呈现为|呈现出|转为|转化为|变成|保持|不得|严禁|严格|一致|还原|生成|一一|改写|替换|补齐|保真|不新增|不添加|不加|不做|不出现|完整呈现)"
)
# 仅室外节点启用（outdoor=True）：成品里不应出现任何对图张/输入/底图的指称，含中文数字写法与“输入画面”
_OUTDOOR_IMG_REFS = re.compile(
    r"底图|原图|线稿|白模|输入画面|输入图像|输入图|第[12一二]张(?:图)?|图[12一二]|风格图|参考图|风格样本|参考样本|草图"
)
# 仅室外节点启用（outdoor=True）
_OUTDOOR_LEAK_CUES = re.compile(
    r"(为主体|没有|不含|均无|未设|不写|不描述|只写|只出现|仅出现|仅保留|只保留|沿用|参照|书写|辨认|识别)"
)
# 整句都是元指令（部位清单/排布说明）时按句删除，避免逗号/冒号切分后残留清单（仅室外）
_LEAK_SENT_RE = re.compile(
    r"(?:全段|整段)(?:文字|内容|描述)[^。！？!?]*(?:作?主语|组织为|依次为|顺序为|罗列|清单|由主到次|从主到次)|"
    r"(?:组织|排列|罗列)(?:为|如下)[：:]|依次为[：:]|按[^，。；]{0,6}顺序[：:]"
)
_LEAK_HARD_LOCK = re.compile(
    r"(不得|严禁|不许|不要|不可)\s*(增删|改变|拆改|移动|挪动|变动|修改|改动)"
    r"(?:[^，。；]*)(家具|主体|墙体|墙体位置|梁柱|天花|吊顶|门窗|视角|构图|结构|位置)"
)


def _is_leak_clause(seg, outdoor=False):
    """判断一个分句是否属于模型抄回来的“写作/结构约束”元指令（应从成品提示词中剔除）。"""
    s = seg.strip()
    if not s:
        return False
    if _LEAK_META_RE.search(s):
        return True
    if outdoor and _OUTDOOR_LEAK_META_RE.search(s):
        return True
    if outdoor and _OUTDOOR_IMG_REFS.search(s):
        return True
    if _LEAK_IMG_WORDS.search(s) and _LEAK_META_CUES.search(s):
        return True
    if outdoor and _LEAK_IMG_WORDS.search(s) and _OUTDOOR_LEAK_CUES.search(s):
        return True
    if _LEAK_HARD_LOCK.search(s):
        return True
    if _LEAK_STYLE_RE.search(s):
        return True
    return False


def _strip_leaked_meta(t, outdoor=False):
    """按分句剔除模型泄漏的规则复述（字数/部位数要求、底图锁定口令、画风跑偏句等），保留纯画面描述。"""
    parts = re.split(r"([，,；;。！？!?：:])", t)
    out = []
    for i in range(0, len(parts), 2):
        seg = parts[i]
        sep = parts[i + 1] if i + 1 < len(parts) else ""
        if seg.strip() and _is_leak_clause(seg, outdoor=outdoor):
            continue
        if seg or sep:
            out.append(seg + sep)
    s = "".join(out)
    s = re.sub(r"^[，,；;。：:、\s]+", "", s)
    s = re.sub(r"^[一二三四五六七八九十]+、\s*", "", s)
    s = re.sub(r"([；;。！？!?，,：:])\s*[一二三四五六七八九十]+、\s*", r"\1", s)
    s = re.sub(r"[，,；;、]+([。！？!?])", r"\1", s)
    s = re.sub(r"([，,；;。])+(?=[，,；;。])", "", s)
    s = re.sub(r"[，,；;、]+$", "", s).strip()
    if s and s[-1] not in "。！？!?":
        s += "。"
    return s


def _drop_meta_sentences(t):
    """整句删除复述写作规则/部位清单的元指令句（如“全段文字以部位为主语，由主到次组织为：…”）；室外另删按图书写/单一视角等句。"""
    parts = re.split(r"([。！？!?])", t)
    out = []
    for i in range(0, len(parts), 2):
        sent = parts[i]
        sep = parts[i + 1] if i + 1 < len(parts) else ""
        if sent.strip() and (_LEAK_SENT_RE.search(sent) or _OUTDOOR_META_SENT_RE.search(sent)):
            continue
        if sent or sep:
            out.append(sent + sep)
    return "".join(out)


# 重试时模型会把必含词单独抄成开头清单句（无部位主语）；整句删除，正文仍靠后续重试补齐
_OUTDOOR_PART_WORDS = re.compile(
    r"立面|幕墙|窗|墙体|墙面|塔楼|体块|建筑|办公楼|厂房|住宅|屋面|屋顶|门厅|入口|首层|基座|女儿墙|檐口|雨棚|台阶|中庭|天井|楼层|阳台|塔|楼|厅|廊|墙"
)


def _drop_leading_checklist(t):
    """删除开头那句“纯玻璃必含词清单”（含 4 个以上玻璃必含词、且不含任何建筑部位词/主语）。"""
    parts = re.split(r"([。！？!?])", t)
    for i in range(0, len(parts), 2):
        s = parts[i]
        if not s.strip():
            continue
        hit = sum(1 for k in OUTDOOR_GLASS_TERMS if k in s)
        if hit >= 4 and not _OUTDOOR_PART_WORDS.search(s):
            return "".join(parts[i + 2:]).lstrip("，,；;。 ")
        break
    return t


# 模型把玻璃六项写成“部位句一遍 + 通用句再补一遍”时，删掉后一句（仅当删后其余文本仍含玻璃且必含词完整，否则保留）
_OUTDOOR_GENERIC_GLASS_RE = re.compile(
    r"带窗部位(?:一律|均|统一)|所有(?:的)?(?:带窗)?玻璃|全部玻璃|各处玻璃|玻璃(?:一律|均|统一)为"
)


def _dedupe_generic_glass(t):
    parts = re.split(r"([。！？!?])", t)
    idxs = []
    for i in range(0, len(parts), 2):
        s = parts[i]
        if s.strip() and _OUTDOOR_GENERIC_GLASS_RE.search(s):
            if sum(1 for k in OUTDOOR_GLASS_TERMS if k in s) >= 4:
                idxs.append(i)
    if not idxs:
        return t
    rest = "".join(
        parts[i] + (parts[i + 1] if i + 1 < len(parts) else "")
        for i in range(0, len(parts), 2)
        if i not in idxs
    ).strip()
    if "玻璃" in rest and not outdoor_missing_terms(rest):
        return rest
    return t


# ---------------------------------------------------------------- 编辑指令式表述（室外专用）
# 模型会把附加要求写成对底图的修改指令（将A改写为B、将C替换为、将D移除代之以、保留…剪影），
# 这是过程指令而非成品外观。清洗时轻量改写成“A为B/为B”的成品句；节点评分把这种输出判低并鼓励重试。
_OUTDOOR_EDIT_INSTR_RE = re.compile(
    r"将[^，。；]{2,40}?(?:统一)?(?:改写为|改为|替换为|替换成|改造成|改造为|填充为|填充成|更新为|置换为|"
    r"移除|删除|去掉|清除|拆除|拆掉|撤销)|"
    r"(?:统一)?(?:改写为|替换为|替换成|改造成|改造为|填充为|填充成|置换为)|"
    r"(?:移除|删除|去掉|清除|拆除|拆掉|撤销)[，,]?代之以|代之以|"
    r"保留[^，。；]{0,16}(?:剪影|身影|轮廓)|原样保留|保持原样"
)
_SET_TO_RE = re.compile(
    r"(?:统一)?(?:改写为|改为|替换为|替换成|改造成|改造为|填充为|填充成|更新为|置换为)"
)


def outdoor_is_edit_instruction(text):
    """输出是否是“将A改写为B/替换为/移除/代之以/保留…”这类对底图的修改指令，而非成品外观描述。"""
    return bool(_OUTDOOR_EDIT_INSTR_RE.search(str(text or "")))


def _rewrite_edit_instructions(t):
    """把“将A改写为B”“将A替换为B”“将A移除，代之以B”等轻量改写成“A为B/…为B”的成品句（室外专用）。"""
    s = str(t or "")
    if not _OUTDOOR_EDIT_INSTR_RE.search(s):
        return s
    # 将街道上的车辆移除，代之以X → 街道上为X（保留地点）
    s = re.sub(
        r"将([^，。；]{0,16}?)的[^，。；]{1,14}?(?:移除|删除|去掉|清除|拆除|拆掉|撤销)[，,]?代之以",
        r"\1为",
        s,
    )
    s = re.sub(
        r"将([^，。；]{2,40}?)(?:移除|删除|去掉|清除|拆除|拆掉|撤销)[，,]?代之以",
        r"\1为",
        s,
    )
    s = re.sub(
        r"将([^，。；]{2,40}?)(?:统一)?(?:改写为|改为|替换为|替换成|改造成|改造为|填充为|填充成|更新为|置换为)",
        r"\1为",
        s,
    )
    s = re.sub(r"保留([^，。；]{1,18})", r"可见\1", s)
    s = _SET_TO_RE.sub("为", s)
    s = re.sub(r"(?:原样保留|保持原样)", "维持原貌", s)
    return s


# ---------------------------------------------------------------- 长输出提取定稿（室外专用）
# 模型偶发进入“草稿→自检→定稿”模式（含英文思考、字数统计、多版重写）。这里从长输出中
# 只取一个完整、纯中文的成品段；取不到才返回空，让节点继续走重试/退化判定。
_FINAL_MARKER_RE = re.compile(
    r"(?:最终(?:成品|文本|版本|输出|结果)?(?:外观)?(?:描述)?|成品(?:外观)?描述|定稿|最终版|"
    r"输出如下|结果如下|最终答案|Final version)\s*[：:]\s*",
    re.IGNORECASE,
)
_PREAMBLE_PREFIX_RE = re.compile(
    r"^\s*(?:好的[，,]?\s*)?(?:这|以下|下面)?是(?:一|1)?(?:段|份|张|个)[^。！？\n]{0,80}[：:]\s*"
)
_SELFCHECK_START_RE = re.compile(
    r"^\s*(?:\*\*)?(?:字数|再次核对|重新核对|最终核对|自检|检查|校对|复核|修订|修改说明|备注|"
    r"重写|重新改写|补充(?:内容)?|合并后|总计|合计|精简|"
    r"final version|character count|one more check|the instruction|the final|let me|hmm|given|"
    r"actually|so final|ok here|to keep|i think|now|this satisfies|let me weigh)",
    re.IGNORECASE,
)
_CJK_RE = re.compile(r"[\u4e00-\u9fff]")
_SENT_END = "。！？!?…"


def _split_paras(t):
    return [p.strip() for p in re.split(r"\n+", str(t or "")) if p.strip()]


def _para_clean(p):
    s = p.strip()
    s = re.sub(r"^(?:\*\*|#+|[-*•]|\d+[.、)])\s*", "", s).strip()
    s = _PREAMBLE_PREFIX_RE.sub("", s).strip()
    if len(s) >= 2 and s[0] in "\"“「" and s[-1] in "\"”」":
        s = s[1:-1].strip()
    return s


def _para_is_content(s):
    if len(s) < 150:
        return False
    cjk = len(_CJK_RE.findall(s))
    asc = len(re.findall(r"[A-Za-z]", s))
    if cjk < 120:
        return False
    if asc > 48 and asc > cjk * 0.5:
        return False  # 英文自检段
    if _SELFCHECK_START_RE.match(s):
        return False  # 中文自检/字数统计/修订说明段
    return True


def _para_complete(s):
    s = s.rstrip().rstrip("\"”」'’）)")
    return bool(s) and s[-1] in _SENT_END


def _looks_like_draft_run(t):
    if _FINAL_MARKER_RE.search(t):
        return True
    paras = _split_paras(t)
    for p in paras:
        cjk = len(_CJK_RE.findall(p))
        asc = len(re.findall(r"[A-Za-z]", p))
        if asc >= 48 and asc > cjk * 2:
            return True
    if len(t) > 900 and re.search(r"字数|核对|自检|草稿|定稿|Final version|Let me|Character count", t):
        return True
    if _PREAMBLE_PREFIX_RE.match(t) and len(t) > 260:
        return True
    return False


def extract_final(text):
    """从“草稿→自检→定稿”长输出中提取成品段；正常短输出原样返回。

    返回完整、纯中文的成品段（取最后一段完整的成品描述）；若长输出中没有完整成品段，
    返回空串，交由调用方按退化处理并重试。
    """
    t = str(text or "")
    if not _looks_like_draft_run(t):
        return t
    paras = [_para_clean(p) for p in _split_paras(t)]
    marked = [i for i, p in enumerate(paras) if _FINAL_MARKER_RE.search(p)]
    candidates = []
    for i, p in enumerate(paras):
        s = _para_clean(_FINAL_MARKER_RE.sub("", p)) if _FINAL_MARKER_RE.search(p) else p
        if not _para_is_content(s):
            continue
        if not _para_complete(s):
            continue
        candidates.append((i, s))
    if not candidates:
        return ""
    # 优先取最后一个定稿标记之后的完整成品段；若标记后的定稿被截断，则退而取它之前最近的完整段
    if marked:
        last_mark = marked[-1]
        after = [c for c in candidates if c[0] >= last_mark]
        if after:
            return after[-1][1]
    return candidates[-1][1]


# 室外玻璃六项必含关键词（逐字检查；缺项触发重试，仍缺则兜底补齐）
OUTDOOR_GLASS_TERMS = (
    "超白低铁",
    "Low-E",
    "极细框等距分格",
    "极淡冷蓝紫",
    "室内暖光",
    "吊顶灯带",
    "家具陈设",
    "外冷内暖",
)


_GLASS_TERM_ALIASES = {
    "室内暖光": ("室内暖光", "室内透出温暖", "室内温暖", "室内灯光", "室内暖黄的灯光"),
}


def outdoor_missing_terms(text):
    """返回正文中缺失的玻璃必含关键词列表（空列表=全部命中）。"""
    t = str(text or "")
    out = []
    for k in OUTDOOR_GLASS_TERMS:
        if k in t:
            continue
        if any(a in t for a in _GLASS_TERM_ALIASES.get(k, ())):
            continue
        out.append(k)
    return out


# 规则/重试要求复述检测：原始输出若带这些指令原文，判无效（不参与候选 best、触发重试）
_OUTDOOR_RULE_ECHO_RE = re.compile(
    r"逐字写全|逐字落实|以部位为主语写全|按[^，。；]{0,10}(?:实际)?部位写全|照抄|"
    r"不得复述本条要求|不得以无主语的清单句开头|不必每处重复|材质与六项一次写全|"
    r"不得遗漏任何带窗部位|输出前(?:最后)?核对|上一次(?:输出|成品)|本条要求|"
    r"请严格按以上规则|严格遵循|复杂指令"
)


def outdoor_is_rule_echo(text):
    """原始输出是否在复述提示词/重试要求（抄规则清单、复述核对句、自称按指令执行等）。"""
    return bool(_OUTDOOR_RULE_ECHO_RE.search(str(text or "")))


# 开头整句复述收尾指令/收尾要求（如把 CLOSING_TEXT 原样抄在正文前）；用于整句删除
_OUTDOOR_ECHO_SENT_RE = re.compile(
    r"核对要点|带窗部位不遗漏|玻璃句只在带窗部位|不得改写[、，]?拆项|重复补写|"
    r"配景写出第2张|按第2张实际天况|直接写出最终成品|全中文单段|不复述输出要求|"
    r"写满\s*[0-9一二三四五六七八九十]+\s*字|不得为凑字数|直接重新输出完整成品段|"
    r"注意：上一次|请把[^。！？]{0,30}自然写进|「（部位）为超白低铁|"
    r"^这是一?段|^以下为(?:成品|画面|正文)|^画面呈现为[^。！？]{0,16}(?:成品|摄影|实景)|"
    r"^成品正文[:：]|^只输出成品正文|^直接输出成品正文|"
    r"玻璃句只写一次|首字直接写建筑部位|键名或字数统计|按第2张实际天况照实写|只输出成品正文|不写标题[、，]?编号"
)


def _drop_leading_rule_echo(t):
    """删除开头整句复述收尾指令/规则要求的句子（模型把 CLOSING 原样抄到正文前）。"""
    parts = re.split(r"([。！？!?\n]+)", t)
    drop_until = -1
    for i in range(0, len(parts), 2):
        sent = parts[i]
        if not sent.strip():
            continue
        if (
            _OUTDOOR_ECHO_SENT_RE.search(sent)
            or _OUTDOOR_RULE_ECHO_RE.search(sent)
            or _OUTDOOR_META_SENT_RE.search(sent)
        ):
            drop_until = i + 2
            continue
        break
    if drop_until < 0 or drop_until >= len(parts):
        return t
    rest = "".join(parts[drop_until:]).lstrip("，,；;：:。！？!? \n\t")
    return rest if rest.strip() else t


# 室外配景植被词：融合段必须写到从第2张迁移的植被（乔木/灌木/地被/草丛等）；草坪、草地、草坡、小径、天空不算
OUTDOOR_VEG_RE = re.compile(
    r"树|乔木|灌木|灌丛|地被|草丛|针叶|阔叶|绿篱|花境|棕榈|竹林|蕨|苔藓|芦苇|藤蔓|林"
)


def outdoor_has_vegetation(text):
    """融合段是否写到了植被（树/乔木/灌木/地被/草丛等）；空/纯草坡=未写到。"""
    return bool(OUTDOOR_VEG_RE.search(str(text or "")))


# 植被具体描写词：具体树种/品类 + 形态（树干、树冠、枝叶、疏密、叶色、冠形等）
# 只写“乔木、灌木、绿化”这类笼统词不算；用来区分“有没有写植被”与“是否按辨认出的品类形态写”
OUTDOOR_VEG_DETAIL_RE = re.compile(
    r"针叶|阔叶|松树|松林|杉|柏树|柏木|杨树|柳树|槐树|香樟|樟树|枫树|樱树|银杏|梧桐"
    r"|女贞|黄杨|冬青|竹|棕榈|芦苇|芒草|狼尾草|蕨|苔藓|藤蔓|绿篱|花境"
    r"|树干|树冠|枝条|枝叶|树皮|叶色|树形|冠形|尖塔|圆锥|伞形|柱形|垂枝|塔形|球形|锥形|丛生|匍匐|羽状"
)


def outdoor_veg_detailed(text):
    """融合段是否按具体品类与形态写了植被（有植被且含树种/形态细节）；仅笼统写“乔木/灌木/绿化”=False。"""
    t = str(text or "")
    return outdoor_has_vegetation(t) and bool(OUTDOOR_VEG_DETAIL_RE.search(t))


# 人物（第2张有人物时必须迁移，只作中远景；仅警告级检查，不触发重试）
OUTDOOR_PEOPLE_RE = re.compile(
    r"行人|人物|人影|身影|背影|人群|游客|访客|路人|市民|居民|儿童|孩子|老者|老人|情侣|"
    r"漫步|散步|步行|行走|驻足|交谈|驻留|撑伞"
)


def outdoor_has_people(text):
    """融合段是否写到人物（行人/游客/漫步/驻足等）；空、“无人物”类否定句=未写到。"""
    t = re.sub(
        r"(?:没有|无|未(?:出现|见)?|不见|不出现|不含|空缺)(?:任何)?(?:人物|行人|人影|人群|游客|访客|路人|市民|人)",
        "",
        str(text or ""),
    )
    return bool(OUTDOOR_PEOPLE_RE.search(t))


# 天气与天况/天空状态（必须写出实际天况；单写时段如“傍晚/清晨”不算；仅警告级检查）
# 系统化中立词表：晴/云/阴/雾/雨/雪/霞/夜景/空气通透或朦胧，不偏向任何单一天气模板
OUTDOOR_AIR_RE = re.compile(
    r"晴|晴朗|晴空|碧空|蓝天|湛蓝|蔚蓝|白云|云朵|云层|云量|厚云|薄云|絮状|积云|卷云|无云|少云|多云|云海|云霞|"
    r"阴天|阴云|阴沉|天色|天光|雾|薄雾|浓雾|雾气|雾霭|薄霭|暮霭|晨雾|朦胧|氤氲|空气透视|水汽|湿润|潮湿|"
    r"细雨|阵雨|雨后|雨天|降雨|雨滴|雨水|雨景|大雨|小雨|"
    r"积雪|覆雪|降雪|阵雪|雪后|雪景|雪地|飘雪|落雪|初雪|雪天|大雪|小雪|飞雪|冰雪|"
    r"晚霞|朝霞|霞光|彩霞|彩虹|余晖|月光|星光|星空|夜空|夜色|夜景|"
    r"通透|澄澈|能见度|逆光"
)


def outdoor_has_atmosphere(text):
    """融合段是否写到了具体天况/天空状态（晴、蓝天白云、阴、雾、雨、雪、晚霞、夜景、空气通透或朦胧等）。"""
    return bool(OUTDOOR_AIR_RE.search(str(text or "")))


# 附加上下文指定天气/时段/季节时，用“明确的天气与光影状态”判定（雪、晴、阴、雾、主光、色温等）
OUTDOOR_WEATHER_LIGHT_RE = re.compile(
    r"雪|积雪|覆雪|降雪|阵雪|晴|晴朗|晴空|蓝天|白云|多云|云|阴天|阴云|雾|薄雾|雾霭|空气通透|通透|"
    r"雨|黄昏|傍晚|暮色|暮霭|清晨|早晨|晨光|午后|正午|晚霞|朝霞|霞光|"
    r"夜色|夜景|月光|星光|阳光|日光|晨光|夕照|夕阳|斜阳|光照|光线|主光|光向|色温|天光|逆光|漫射"
)


def outdoor_has_weather_light(text):
    """融合段是否写出了明确的天气与光影状态（雪/晴/阴/雾/雨、时段、主光方向、色温等）。"""
    return bool(OUTDOOR_WEATHER_LIGHT_RE.search(str(text or "")))


# 建筑实体材质与颜色（第2张实体的材质/颜色/质感应逐部位迁移；仅警告级检查，不触发重试）
# 玻璃句自带“超白低铁/深灰金属框料/冷蓝紫”，必须先排除玻璃分句再判定，否则永远命中
_OUTDOOR_GLASS_CLAUSE_RE = re.compile(r"玻璃|Low-E|镀膜|幕墙|窗|框料")
_CLAUSE_SPLIT_RE = re.compile(r"[。；;！？!?\n]+")
OUTDOOR_MATERIAL_RE = re.compile(
    r"花岗岩|大理石|石灰石|洞石|板岩|砂岩|青石|石材|水刷石|水磨石|清水混凝土|混凝土|"
    r"红砖|面砖|陶砖|青砖|砖墙|砖砌|瓷砖|"
    r"真石漆|涂料|氟碳喷涂|乳胶漆|"
    r"木饰面|木格栅|木板|木材|原木|防腐木|"
    r"铝板|铝制|不锈钢|钛锌板|耐候钢|黄铜|铜板|金属板|金属|"
    r"拉丝|抛光|哑光|磨砂|粗糙|木纹|锈蚀"
)
OUTDOOR_COLOR_RE = re.compile(
    r"深灰|浅灰|炭灰|灰白|暖灰|冷灰|银灰|青灰|中灰|灰|"
    r"米白|米黄|暖米|象牙|乳白|米色|暖白|纯白|哑白|"
    r"白色|黑色|黑色系|深色|浅色|"
    r"深棕|浅棕|棕褐|红棕|棕色|褐色|赭|砖红|暗红|赤陶|朱红|"
    r"暖黄|淡黄|土黄|鹅黄|金黄|古铜|青铜|金色|银色|"
    r"深绿|墨绿|青绿|蓝灰|深蓝|暖橙|"
    r"红色|黄色|绿色|蓝色|白色|黑色|棕色|褐色|灰色|橙色"
)


def outdoor_has_material_color(text):
    """融合段是否写到非玻璃实体的“材质+颜色/质感”（排除玻璃分句后，材质词 16 字窗口内有颜色词）。"""
    t = str(text or "")
    parts = [c for c in _CLAUSE_SPLIT_RE.split(t) if c.strip() and not _OUTDOOR_GLASS_CLAUSE_RE.search(c)]
    body = "。".join(parts)
    if not body:
        return False
    for m in OUTDOOR_MATERIAL_RE.finditer(body):
        win = body[max(0, m.start() - 16): m.end() + 16]
        if OUTDOOR_COLOR_RE.search(win):
            return True
    return False


# 建筑主体部位词：检查附加要求是否挤占了建筑本体描述（仅评分与警告，不阻断）
OUTDOOR_PART_RE = re.compile(
    r"塔楼|主楼|裙楼|塔冠|标准层|立面|幕墙|基座|入口|门厅|大堂|屋顶|屋面|檐口|挑檐|雨棚|露台|平台|栏板|栏杆|"
    r"女儿墙|墙体|墙面|实墙|立柱|柱廊|楼板|层间|悬挑|体块|框架|格栅|百叶|窗带|窗洞|玻璃窗|中庭|天井|台阶|踏步|"
    r"首层|底层|顶层|上部|下部|中部"
)


def outdoor_building_parts(text):
    """返回融合段中出现的建筑部位词（去重排序）。"""
    return sorted(set(OUTDOOR_PART_RE.findall(str(text or ""))))


def outdoor_has_enough_parts(text, min_parts=3):
    """融合段是否写到至少 min_parts 个建筑部位词（默认 3）。"""
    return len(outdoor_building_parts(text)) >= int(min_parts)


def ensure_outdoor_terms(t):
    """兜底补齐玻璃必含关键词：Low-E 补英文，缺框料分格/镀膜色时插进第一句玻璃描述。"""
    t = str(t or "")
    t = re.sub(r"高透低反射(?!\s*Low-E)(?=\s*镀膜玻璃)", "高透低反射 Low-E", t)
    turn = []
    if "极细框" not in t:
        turn.append("极细框等距分格")
    if "冷蓝紫" not in t:
        turn.append("极淡冷蓝紫镀膜色")
    if not turn:
        return t
    m = re.search(r"[^。！？!?]*玻璃[^。！？!?]*[。！？!?]?", t)
    if not m:
        return t
    seg = m.group(0)
    punct = seg[-1] if seg[-1] in "。！？!?" else ""
    body = seg[:-1] if punct else seg
    for a in turn:
        if a == "极淡冷蓝紫镀膜色":
            body += "，带" + a
        else:
            body += "，" + a
    return t[:m.start()] + body + punct + t[m.end():]


def clean_fused(text, head="", tail="", strip_meta=True, outdoor=False):
    """去掉思考段、代码围栏、JSON 外壳、图像引用标签（转中文）、首尾引号与结尾元指令；禁用词改称实景图；融合段保持单段。

    outdoor=True 时额外启用室外专用的元指令拦截与术语修正（室内节点保持默认 False，行为不变）。
    """
    from .textgen import split_thinking

    t = str(text or "")
    t = split_thinking(t)[0] or ""
    t = _FENCE_RE.sub("", t).strip()
    t = _unwrap_jsonish(t)
    t = _strip_json_shell(t)
    t = _IMAGE_TAG_RE.sub(_tag_to_words, t)
    if outdoor:
        t = re.sub(r"^(?:好的|好|嗯)[，,：:]\s*", "", t)
        # 先把开头复述收尾指令的整句删掉，避免被误判成长输出草稿而抽错段
        t = _strip_json_shell(_drop_leading_rule_echo(t))
        # 长输出（草稿/自检/多版重写）先提取最终成品段；取不到返回空，下面会按退化重试
        t = extract_final(t)
        t = _strip_json_shell(_drop_leading_rule_echo(t))
    if strip_meta:
        # 先于措辞修正剔除泄漏元指令，避免“渲染成品描述”被修正词拆开后识别不到
        if outdoor:
            t = _drop_leading_rule_echo(t)
            t = _drop_meta_sentences(t)
            t = _drop_leading_checklist(t)
            t = _rewrite_edit_instructions(t)
        t = _strip_leaked_meta(t, outdoor=outdoor)
    t = _fix_terms(t, outdoor=outdoor)
    if outdoor:
        t = _dedupe_generic_glass(t)
    t = t.strip()
    if len(t) >= 2 and t[0] in "\"“「" and t[-1] in "\"”」":
        t = t[1:-1].strip()
    # 单段：去掉换行与制表符；压缩连续空格
    t = re.sub(r"[\r\n\t]+", "", t)
    t = re.sub(r" {2,}", " ", t).strip()
    # 误把头/尾段也写进融合段时裁掉
    if head and t.startswith(head.strip()[:12]):
        t = t[len(head):].lstrip()
    if tail and t.endswith(tail.strip()[-12:]):
        t = t[: -len(tail)].rstrip()
    t = _strip_trailing_meta(t)
    if strip_meta:
        if outdoor:
            t = _drop_meta_sentences(t)
            t = _rewrite_edit_instructions(t)
        t = _strip_leaked_meta(t, outdoor=outdoor)
    return t


def close():
    _close_llm()
