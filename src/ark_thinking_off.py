"""LLM 调用补丁（monkey-patch）：token 统计 + 按模型注入思考/推理控制参数。

背景：
1. 当前 langchain-openai 0.1.25 的 ChatOpenAI 不支持 extra_body，无法直接透传
   厂商专属参数；用 model_kwargs 又会错放位置报错。
2. 豆包 doubao-seed-evolving 默认开深度思考，烧大量 reasoning token，需要
   thinking.type=disabled 关闭。
3. 智谱 GLM-5.3-FlashX 不支持关闭思考（thinking.type 传 disabled 会报错），
   只能通过 reasoning_effort=low 把思考调到最低（仅 GLM-5.3 系列支持 low）。

方案：包装底层 openai SDK 的 chat.completions.create，做两件事：
- 始终：统计每次调用的 token 用量（prompt/completion/total）
- 按环境变量 THINKING_MODE 注入厂商参数：
  - disabled（豆包用）：extra_body={"thinking": {"type": "disabled"}}
  - minimal（智谱 GLM-5.3 系列用）：extra_body={"thinking": {"type": "enabled",
    "reasoning_effort": "low"}}
  - 未设置：不注入任何 thinking 参数（通用）

用法：
    import ark_thinking_off
    ark_thinking_off.install()
    # ... 跑评估 ...
    print(ark_thinking_off.usage_report())

注意：本补丁只影响当前进程，不修改 .env、不修改业务源码，零依赖。
"""
from __future__ import annotations

import os

import openai.resources.chat.completions as _chat_completions

_installed = False
_orig_create = _chat_completions.Completions.create

# 全局 token 统计
prompt_tokens = 0
completion_tokens = 0
total_tokens = 0
call_count = 0


def install() -> None:
    """包装 openai SDK：统计 token + 按需注入厂商思考参数。幂等。"""
    global _installed
    if _installed:
        return

    # 主动加载项目 .env（避免调用方在 install 前尚未 import config 导致读不到 THINKING_MODE）
    try:
        from dotenv import load_dotenv

        _base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        load_dotenv(os.path.join(_base, ".env"))
    except Exception:
        pass

    mode = os.environ.get("THINKING_MODE", "").strip().lower()

    def _patched_create(self, *args, **kwargs):
        global prompt_tokens, completion_tokens, total_tokens, call_count
        if mode in ("disabled", "minimal"):
            eb = kwargs.get("extra_body")
            if eb is None:
                eb = {}
            if "thinking" not in eb:
                if mode == "disabled":
                    # 豆包：直接关思考
                    eb["thinking"] = {"type": "disabled"}
                else:
                    # 智谱 GLM-5.3 系列：思考调到最低（reasoning_effort=low）
                    eb["thinking"] = {"type": "enabled", "reasoning_effort": "low"}
            kwargs["extra_body"] = eb
        resp = _orig_create(self, *args, **kwargs)
        # 统计 token（响应里带 usage）
        try:
            usage = getattr(resp, "usage", None)
            if usage is not None:
                pt = getattr(usage, "prompt_tokens", 0) or 0
                ct = getattr(usage, "completion_tokens", 0) or 0
                prompt_tokens += pt
                completion_tokens += ct
                total_tokens += pt + ct
                call_count += 1
        except Exception:
            pass
        return resp

    _chat_completions.Completions.create = _patched_create
    _installed = True


def usage_report() -> str:
    """返回当前进程累计 token 用量。"""
    return (
        f"LLM 调用 {call_count} 次 | prompt {prompt_tokens} | "
        f"completion {completion_tokens} | 合计 {total_tokens} token"
    )


def reset_usage() -> None:
    """清零统计（如需分段统计）。"""
    global prompt_tokens, completion_tokens, total_tokens, call_count
    prompt_tokens = completion_tokens = total_tokens = 0
    call_count = 0
