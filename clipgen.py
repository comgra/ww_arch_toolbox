# -*- coding: utf-8 -*-
"""工具箱共用：ComfyUI 文本编码器（Qwen-Image PE-I2I safetensors）的列举、加载、缓存与卸载。

室外节点不再外接 CLIPLoader：在节点下拉框（model）里选模型，
内部用 comfy.sd.load_clip(clip_type=QWEN_IMAGE) 加载，缓存最近一次模型避免重复读盘；
unload_mode=运行后自动卸载时释放（卸载该模型并清缓存）。
"""
from __future__ import annotations

import gc
import os
import threading

_LOCK = threading.RLock()
_CACHE = {"clip": None, "key": None}

# 优先推荐的 PE-I2I 文本编码器关键词（命中任一即优先）
_PE_KEYS = ("pe_i2i", "pe-i2i", "qwen_image_2.1", "qwen-image-2.1")


def list_clip_choices():
    """列出 text_encoders 下的 safetensors；有 PE-I2I 候选时只列这些，否则列全部。"""
    names = []
    try:
        import folder_paths
        for n in folder_paths.get_filename_list("text_encoders"):
            n = str(n)
            if n.lower().endswith(".safetensors"):
                names.append(n)
    except Exception:
        pass
    pe = [n for n in names if any(k in n.lower() for k in _PE_KEYS)]
    out = pe if pe else names
    return sorted(set(out))


def preferred_clip(choices):
    if not choices:
        return ""
    for kw in _PE_KEYS:
        for c in choices:
            if kw in c.lower():
                return c
    return choices[0]


def resolve_clip_path(name):
    name = str(name or "").strip()
    if not name:
        raise ValueError("文本编码器文件名为空。")
    if os.path.isabs(name) and os.path.isfile(name):
        return name
    try:
        import folder_paths
        p = folder_paths.get_full_path("text_encoders", name)
        if p and os.path.isfile(p):
            return p
    except Exception:
        pass
    raise FileNotFoundError(f"找不到文本编码器：{name}（models/text_encoders）")


def _close_locked():
    clip = _CACHE.get("clip")
    _CACHE["clip"] = None
    _CACHE["key"] = None
    if clip is None:
        return
    try:
        import comfy.model_management as mm
        patcher = getattr(clip, "patcher", None)
        if patcher is not None:
            mm.unload_model_and_clones(patcher)
    except Exception as exc:
        print(f"[WW CLIP] 卸载模型时忽略异常：{exc}", flush=True)
    del clip


def ensure_qwen_clip(name):
    """按下拉框文件名加载并缓存 Qwen-Image 文本编码器（clip_type=qwen_image）。"""
    try:
        import comfy.sd
    except Exception as exc:
        raise RuntimeError(f"comfy.sd 不可用：{exc}") from exc
    path = resolve_clip_path(name)
    key = (os.path.abspath(path), os.path.getmtime(path))
    with _LOCK:
        if _CACHE.get("clip") is not None and _CACHE.get("key") == key:
            return _CACHE["clip"]
        _close_locked()
        clip_type = getattr(comfy.sd.CLIPType, "QWEN_IMAGE", None)
        if clip_type is None:
            raise RuntimeError("当前 ComfyUI 未提供 CLIPType.QWEN_IMAGE，无法加载 Qwen-Image 文本编码器。")
        embedding_directory = None
        try:
            import folder_paths
            embedding_directory = folder_paths.get_folder_paths("embeddings")
        except Exception:
            embedding_directory = None
        clip = comfy.sd.load_clip(
            ckpt_paths=[path],
            embedding_directory=embedding_directory,
            clip_type=clip_type,
        )
        _CACHE["clip"] = clip
        _CACHE["key"] = key
        print(f"[WW CLIP] 已加载文本编码器：{name}", flush=True)
        return clip


def close_clip():
    """释放已缓存的文本编码器并清显存缓存。"""
    with _LOCK:
        _close_locked()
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
