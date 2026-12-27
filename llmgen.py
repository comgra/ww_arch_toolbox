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
    # 成品融合段目标 500–600 字；超过 2000 字说明模型在输出草稿/自检复述，不直接采用
    if len(t) > 2000:
        return True
    # 全中文要求：混入成段英文（如 "Let me check the constraints…"）同样视为异常
    if len(re.findall(r"[A-Za-z]", t)) > 48:
        return True
    q = t.count('"') + t.count("'")
    if q > max(8, len(t) // 2):
        return True
    return False


def _fix_terms(t):
    """把规则禁用的“效果图/渲染图”等词统一改称“实景图”，并把残留的“渲染”改成“营造/呈现”。"""
    t = _BANNED_TERM_RE.sub("实景图", t)
    for a, b in _BANNED_TERM_FIX:
        t = t.replace(a, b)
    return t


def _unwrap_jsonish(t):
    """剥掉模型包上的 JSON 外壳。

    合法对象（{"rewritten_prompt": "..."}）取文本字段；
    非法对象（{"正文"}，没有键名）也要去掉最外层花括号与首尾引号，不能原样留进提示词。
    """
    s = str(t or "").strip()
    if not s.startswith("{"):
        return t
    obj = None
    try:
        obj = json.loads(s)
    except Exception:
        m = re.search(r"\{[\s\S]*\}", s)
        if m:
            try:
                obj = json.loads(m.group(0))
            except Exception:
                obj = None
    if isinstance(obj, dict):
        for key in ("rewritten_prompt", "final_prompt", "prompt", "text", "description"):
            val = obj.get(key)
            if isinstance(val, str) and val.strip():
                return val.strip()
    core = s
    if core.startswith("{"):
        core = core[1:].strip()
    if core.endswith("}"):
        core = core[:-1].strip()
    core = core.replace('\\"', '"').replace("\\n", "")
    if len(core) >= 2 and core[0] in "\"“「" and core[-1] in "\"”」":
        core = core[1:-1].strip()
    return core if core else t


_LEAK_META_RE = re.compile(
    r"(?:不少于|不多于|至少|最多|全段|整段)\s*\d+\s*字|"
    r"\d+\s*[至到\-–—~]\s*\d+\s*字|"
    r"控制在\s*\d+\s*[字个]|"
    r"\d+\s*[至到\-–—~]\s*\d+\s*个?部位|"
    r"逐项写满|逐项写足|逐项覆盖|写满\s*\d|写足\s*\d|字数|"
    r"成品(?:外观|画面|实景|图像)?描述|成品(?:外观|画面)|(?:外观|画面)描述正文"
)
_LEAK_IMG_WORDS = re.compile(r"(底图|线稿|白模|输入图|输入图像|参考图|风格图|草图|参考样本|风格样本)")
_LEAK_META_CUES = re.compile(
    r"(取自|来自|对应|渲染为|渲染成|呈现为|呈现出|转为|转化为|变成|保持|不得|严禁|严格|一致|还原|生成|一一|改写|替换|补齐|保真)"
)
_LEAK_HARD_LOCK = re.compile(
    r"(不得|严禁|不许|不要|不可)\s*(增删|改变|拆改|移动|挪动|变动|修改|改动)"
    r"(?:[^，。；]*)(家具|主体|墙体|墙体位置|梁柱|天花|吊顶|门窗|视角|构图|结构|位置)"
)


def _is_leak_clause(seg):
    """判断一个分句是否属于模型抄回来的“写作/结构约束”元指令（应从成品提示词中剔除）。"""
    s = seg.strip()
    if not s:
        return False
    if _LEAK_META_RE.search(s):
        return True
    if _LEAK_IMG_WORDS.search(s) and _LEAK_META_CUES.search(s):
        return True
    if _LEAK_HARD_LOCK.search(s):
        return True
    return False


def _strip_leaked_meta(t):
    """按分句剔除模型泄漏的规则复述（字数/部位数要求、底图锁定口令等），保留纯画面描述。"""
    parts = re.split(r"([，,；;。！？!?：:])", t)
    out = []
    for i in range(0, len(parts), 2):
        seg = parts[i]
        sep = parts[i + 1] if i + 1 < len(parts) else ""
        if seg.strip() and _is_leak_clause(seg):
            continue
        if seg or sep:
            out.append(seg + sep)
    s = "".join(out)
    s = re.sub(r"^[，,；;。：:、\s]+", "", s)
    s = re.sub(r"[，,；;、]+([。！？!?])", r"\1", s)
    s = re.sub(r"([，,；;。])+(?=[，,；;。])", "", s)
    s = re.sub(r"[，,；;、]+$", "", s).strip()
    if s and s[-1] not in "。！？!?":
        s += "。"
    return s


def clean_fused(text, head="", tail="", strip_meta=True):
    """去掉思考段、代码围栏、JSON 外壳、图像引用标签（转中文）、首尾引号与结尾元指令；禁用词改称实景图；融合段保持单段。"""
    from .textgen import split_thinking

    t = str(text or "")
    t = split_thinking(t)[0] or ""
    t = _FENCE_RE.sub("", t).strip()
    t = _unwrap_jsonish(t)
    t = _IMAGE_TAG_RE.sub(_tag_to_words, t)
    if strip_meta:
        # 先于措辞修正剔除泄漏元指令，避免“渲染成品描述”被修正词拆开后识别不到
        t = _strip_leaked_meta(t)
    t = _fix_terms(t)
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
        t = _strip_leaked_meta(t)
    return t


def close():
    _close_llm()
