# -*- coding: utf-8 -*-
"""节点注册汇总：新增节点后在 NODE_MODULES 里加一行导入即可。"""
from .outdoor_style_prompt import WWArchOutdoorStylePrompt
from .outdoor_style_prompt_gguf import WWArchOutdoorStylePromptGGUF
from .indoor_style_prompt import WWArchIndoorStylePrompt

NODE_CLASS_MAPPINGS = {
    "WW_ArchOutdoorStylePrompt": WWArchOutdoorStylePrompt,
    "WW_ArchOutdoorStylePromptGGUF": WWArchOutdoorStylePromptGGUF,
    "WW_ArchIndoorStylePrompt": WWArchIndoorStylePrompt,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "WW_ArchOutdoorStylePrompt": "WW 建筑·室外风格迁移提示词",
    "WW_ArchOutdoorStylePromptGGUF": "WW 建筑·室外风格迁移提示词（GGUF）",
    "WW_ArchIndoorStylePrompt": "WW 建筑·室内风格迁移提示词（GGUF）",
}

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
