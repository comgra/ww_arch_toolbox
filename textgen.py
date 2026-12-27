# -*- coding: utf-8 -*-
"""工具箱共用：双图文本生成的流式执行（与 ComfyUI 核心 TextGenerateV2 行为对齐）。

后续新增室内等节点时，只需要提供新的提示词常量并继承 base.ArchStylePromptBase，
生成、流式预览与思考段剥离逻辑全部复用本模块。
"""
from concurrent.futures import ThreadPoolExecutor
from time import monotonic

import torch

# 流式文本预览开关：True=生成过程中把已解码文本推到前端（节点下方会出现滚动的提示词/原始输出框）；
# False=不推送，节点上不再显示该文本框（生成与结果不受影响）。
STREAM_PROGRESS_TEXT = False


def _get_stream_helper():
    try:
        from comfy.text_encoders.token_stream import stream_generated_tokens
        return stream_generated_tokens
    except Exception:
        return None


def flatten_images(img):
    """按 batch 拆成单张列表（与核心 TextGenerateV2 一致）。"""
    if img is None or not isinstance(img, torch.Tensor):
        return []
    if img.dim() == 3:
        img = img.unsqueeze(0)
    return [img[i:i + 1] for i in range(img.shape[0])]


def resolve_mtp(mtp):
    """把界面上的 auto/off 映射成核心 clip.generate 可接受的值。"""
    if isinstance(mtp, str):
        return {"off": False, "auto": True}.get(mtp, mtp)
    return mtp


def generate_text(clip, tokens, node_id=None, **sampling):
    """调用 clip.generate 生成文本；约每 0.1s 向前端推送已解码内容做流式预览。"""
    stream_helper = _get_stream_helper()
    server = None
    try:
        from server import PromptServer
        server = getattr(PromptServer, "instance", None)
    except Exception:
        server = None
    client_id = server.client_id if server is not None and node_id is not None else None

    if not STREAM_PROGRESS_TEXT or client_id is None or stream_helper is None:
        return clip.decode(clip.generate(tokens, **sampling))

    def decode_and_send(ids, final=False):
        text = clip.decode(ids)
        server.send_progress_text(text if final else text.rstrip("\ufffd"), node_id, client_id)
        return text

    with ThreadPoolExecutor(max_workers=1) as decoder:
        pending = None
        next_preview = 0.0

        def preview_tokens(ids):
            nonlocal pending, next_preview
            now = monotonic()
            if now < next_preview:
                return
            next_preview = now + 0.1
            if pending is not None:
                if not pending.done():
                    return
                pending.result()
            pending = decoder.submit(decode_and_send, ids[:])

        with stream_helper(preview_tokens):
            generated_ids = clip.generate(tokens, **sampling)
        if pending is not None:
            pending.result()
        return decoder.submit(decode_and_send, generated_ids, final=True).result()


THINK_OPEN = "\x3cthink\x3e"
THINK_CLOSE = "\x3c/think\x3e"


def split_thinking(generated):
    """与核心 TextGenerateV2 相同的思考段剥离逻辑，返回 (正文, 思考内容)。"""
    reasoning, sep, text = generated.partition(THINK_CLOSE)
    if not sep and not reasoning.lstrip().startswith(THINK_OPEN):
        reasoning, text = "", generated
    return text.strip(), reasoning.replace(THINK_OPEN, "", 1).strip()
