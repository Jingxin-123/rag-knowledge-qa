"""Gradio 前端入口（自绘消息流 · 三栏布局）。

布局：
- 左侧栏：新建对话 / 历史会话（分组、重命名、删除、搜索）/ 知识库多选 / 设置
- 中间区：可折叠系统简介 + 自绘消息流（用户右·深色气泡 / AI 左·浅色气泡+头像+徽章，
  悬停操作栏、流式光标、停止生成、失败重试）+ 底部输入区
- 右侧栏：引用抽屉（文档名 / 页码 / 相关度 / 高亮片段 / 展开原文 / 复制引用 / 跳转锚点）

Markdown 渲染：表格 / 列表 / 加粗 / 链接 / 代码块（Pygments 高亮 + 行号 + 复制）/ LaTeX 公式。
"""
import html
import json
import os
import re
import shutil
import time
from datetime import datetime
from pathlib import Path

# 必须在 import gradio 之前设置：gradio 内部会导入 huggingface_hub 并缓存
# HF_ENDPOINT / HF_HUB_OFFLINE（模块导入时读取一次），若在其后设置将不生效，
# 模型加载会直连 huggingface.co 反复超时（每次卡 30-60 秒）。
# 若未来清空了模型缓存，注释掉 HF_HUB_OFFLINE 一行即可走镜像重新下载。
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import gradio as gr
from langchain_core.documents import Document

try:  # 包方式导入
    from .config import DATA_DIR, EMBEDDING_MODEL_ID, LLM_MODEL, RERANK_MODEL_ID
    from .chunker import TextChunker
    from .embedding import EmbeddingIndex
    from .loader import DocumentLoader
    from .llm_chat import LLMChat
    from .reranker import Reranker
    from .retriever import HybridRetriever
except ImportError:  # 脚本方式运行（python src/app.py）
    from config import DATA_DIR, EMBEDDING_MODEL_ID, LLM_MODEL, RERANK_MODEL_ID
    from chunker import TextChunker
    from embedding import EmbeddingIndex
    from loader import DocumentLoader
    from llm_chat import LLMChat
    from reranker import Reranker
    from retriever import HybridRetriever

# 界面展示用的模型名。取原始模型 ID 的最后一段，避免把解析后的本地快照绝对路径显示到页面上。
_LLM_LABEL = LLM_MODEL or "未配置（见 .env）"
_EMB_LABEL = EMBEDDING_MODEL_ID.split("/")[-1]
_RERANK_LABEL = RERANK_MODEL_ID.split("/")[-1]

# 全局流水线（懒加载，避免启动即下载模型）
_pipeline = None

# 流式生成停止标记（单用户场景够用，多用户并发需换成按请求隔离）
_stop_flag = False

# 失败消息前缀：气泡内渲染为"生成失败，点击重试"
FAIL_MARK = "\u0000FAIL\u0000"


def get_pipeline() -> tuple:
    """懒加载：EmbeddingIndex + HybridRetriever + Reranker + LLMChat。"""
    global _pipeline
    if _pipeline is None:
        embed = EmbeddingIndex()
        embed.load()
        retriever = HybridRetriever(embed)
        reranker = Reranker()
        llm = LLMChat()
        _pipeline = (embed, retriever, reranker, llm)
    return _pipeline


def reset_pipeline() -> None:
    """索引变化（入库/清空）后强制重建流水线。"""
    global _pipeline
    _pipeline = None


def _esc(text, quote: bool = False) -> str:
    return html.escape(str(text or ""), quote=quote)


# ============================================================
# Markdown / 代码 / LaTeX 渲染
# ============================================================

import markdown as _md_lib
import latex2mathml.converter as _l2m
from pygments import highlight as _pyg_highlight
from pygments.formatters import HtmlFormatter
from pygments.lexers import get_lexer_by_name, guess_lexer

_md_conv = _md_lib.Markdown(
    extensions=["fenced_code", "tables", "sane_lists", "nl2br"],
    output_format="html5",
)
_pyg_formatter = HtmlFormatter(linenos=True, cssclass="hl", style="friendly")


def _convert_latex(text: str) -> str:
    """$$...$$ → 块级 MathML；\\(...\\) → 行内 MathML（失败则保留原文）。"""
    def repl_disp(m):
        try:
            return _l2m.convert(m.group(1), display="block")
        except Exception:  # noqa: BLE001
            return m.group(0)

    def repl_inline(m):
        try:
            return _l2m.convert(m.group(1), display="inline")
        except Exception:  # noqa: BLE001
            return m.group(0)

    text = re.sub(r"\$\$(.+?)\$\$", repl_disp, text, flags=re.S)
    text = re.sub(r"\\\((.+?)\\\)", repl_inline, text)
    return text


def _pygmentize_blocks(html_out: str) -> str:
    """fenced code 块 → Pygments 高亮（行号）+ 头部（语言名 + 复制按钮）。"""

    def repl(m):
        lang = html.unescape(m.group(1) or "")
        code = html.unescape(m.group(2))
        try:
            lexer = get_lexer_by_name(lang) if lang else guess_lexer(code)
            body = _pyg_highlight(code, lexer, _pyg_formatter)
        except Exception:  # noqa: BLE001
            body = f"<pre><code>{_esc(code)}</code></pre>"
        copy = _esc(code[:2000], quote=True)
        return (
            '<div class="code-block"><div class="code-head">'
            f"<span>{_esc(lang or 'code')}</span>"
            f"<button onclick=\"navigator.clipboard.writeText('{copy}')\">复制</button>"
            f"</div>{body}</div>"
        )

    return re.sub(
        r'<pre><code class="language-([^"]*)">(.*?)</code></pre>',
        repl, html_out, flags=re.S,
    )


def _linkify_refs(html_out: str) -> str:
    """把回答中的 [n] 变成可点击的引用角标（跳转右侧抽屉对应条目）。"""

    def repl(m):
        n = m.group(1)
        return (
            f'<a class="ref-link" onclick="var e=document.getElementById(\'ref-{n}\');'
            "if(e){e.scrollIntoView({behavior:'smooth'});e.style.outline='2px solid #4c8bf5';"
            "setTimeout(function(){e.style.outline=''},2000)}\">[{n}]</a>"
        )

    return re.sub(r"\[(\d+)\]", repl, html_out)


def render_md(text: str) -> str:
    """完整 Markdown 渲染：公式 → 表格/代码块 → 引用角标。"""
    t = _convert_latex(str(text or ""))
    _md_conv.reset()
    out = _md_conv.convert(t)
    out = _pygmentize_blocks(out)
    out = _linkify_refs(out)
    return out


# ============================================================
# 会话管理（内存 + sessions.json 持久化）
# ============================================================

SESSIONS_FILE = os.path.join(os.path.dirname(DATA_DIR), "sessions.json")
sessions: dict[str, dict] = {}


def _load_sessions() -> None:
    global sessions
    if os.path.exists(SESSIONS_FILE):
        try:
            with open(SESSIONS_FILE, encoding="utf-8") as f:
                sessions = json.load(f)
        except Exception:  # noqa: BLE001
            sessions = {}


def _save_sessions() -> None:
    try:
        with open(SESSIONS_FILE, "w", encoding="utf-8") as f:
            json.dump(sessions, f, ensure_ascii=False, indent=2)
    except Exception:  # noqa: BLE001
        pass


def _day_group(ts: float) -> str:
    dt = datetime.fromtimestamp(ts)
    now = datetime.now()
    days = (now.date() - dt.date()).days
    if days <= 0:
        return "今天"
    if days == 1:
        return "昨天"
    if days < 7:
        return "近7天"
    return "更早"


def _session_choices(filter_text: str = "") -> list:
    """按时间分组的历史会话（含搜索过滤），返回 [(显示名, session_id)]。"""
    groups: dict[str, list] = {"今天": [], "昨天": [], "近7天": [], "更早": []}
    for sid, s in sessions.items():
        title = s.get("title", "未命名")
        if filter_text and filter_text.lower() not in title.lower():
            continue
        g = _day_group(s.get("updated_at", 0))
        groups.setdefault(g, []).append((sid, title))
    choices = []
    for g in ("今天", "昨天", "近7天", "更早"):
        for sid, title in groups.get(g, []):
            choices.append((f"（{g}）{title}", sid))
    return choices


def _new_session() -> str:
    sid = f"s{int(time.time() * 1000)}"
    sessions[sid] = {"title": "新对话", "messages": [], "updated_at": time.time()}
    _save_sessions()
    return sid


def new_session_fn():
    """新建对话：创建会话并选中，清空聊天区。"""
    sid = _new_session()
    return gr.update(value=sid, choices=_session_choices()), WELCOME_HTML


def load_session_chat(sid: str) -> str:
    """加载选中会话的消息流 HTML。"""
    if not sid:
        return WELCOME_HTML
    s = sessions.get(sid)
    return render_chat(s["messages"]) if s else WELCOME_HTML


def rename_session(sid: str, new_title: str):
    if sid in sessions and new_title and new_title.strip():
        sessions[sid]["title"] = new_title.strip()
        _save_sessions()
    return gr.update(choices=_session_choices())


def delete_session(sid: str):
    """删除会话：移除记录，清空聊天区。"""
    if sid in sessions:
        del sessions[sid]
        _save_sessions()
    return gr.update(choices=_session_choices()), WELCOME_HTML


def filter_sessions(text: str):
    return gr.update(choices=_session_choices(text or ""))


# ============================================================
# 知识库（多选过滤）
# ============================================================

def _kb_options() -> list:
    try:
        embed, _, _, _ = get_pipeline()
        return sorted({c["filename"] for c in embed.chunks})
    except Exception:  # noqa: BLE001
        return []


# ============================================================
# 自绘消息流
# ============================================================

def _user_bubble(i: int, text: str) -> str:
    copy = _esc(text[:200], quote=True)
    return (
        '<div class="msg-row user">'
        f'<div class="bubble user"><div class="msg-text">{render_md(text)}</div>'
        '<div class="msg-actions">'
        f"<button onclick=\"navigator.clipboard.writeText('{copy}')\">复制</button>"
        "<button onclick=\"var t=document.querySelector('textarea');"
        "if(t){var s=Object.getOwnPropertyDescriptor(HTMLTextAreaElement.prototype,'value').set;"
        f"s.call(t,'{copy}');t.dispatchEvent(new Event('input',{{bubbles:true}}));t.focus()}}\">编辑</button>"
        "</div></div>"
        '<div class="avatar user-avatar">我</div>'
        "</div>"
    )


def _ai_bubble(i: int, text: str, streaming: bool = False) -> str:
    if text.startswith(FAIL_MARK):
        reason = _esc(text[len(FAIL_MARK):][:120])
        return (
            '<div class="msg-row ai">'
            '<div class="avatar ai-avatar">🤖</div>'
            '<div class="bubble ai fail-box">生成失败，'
            "<a onclick=\"document.getElementById('regen-btn').click()\" "
            'style="cursor:pointer;color:#dc2626;text-decoration:underline">点击重试</a>'
            f'<div style="color:#999;font-size:12px;margin-top:2px">{reason}</div>'
            "</div></div>"
        )

    badge = ""
    if re.search(r"\[[0-9]+\]", text) or "引用角标" in text:
        badge = '<div class="kb-badge">依据知识库</div>'
    body = render_md(text)
    if streaming:
        body += '<span class="cursor"></span>'
    copy = _esc(text[:200], quote=True)
    actions = (
        '<div class="msg-actions">'
        f"<button onclick=\"navigator.clipboard.writeText('{copy}')\">复制</button>"
        "<button onclick=\"document.getElementById('regen-btn').click()\">重新生成</button>"
        "<button onclick=\"this.textContent='已赞';this.style.color='#2563eb'\">点赞</button>"
        "<button onclick=\"this.textContent='已踩';this.style.color='#dc2626'\">点踩</button>"
        "<button onclick=\"var e=document.getElementById('ref-1');"
        "if(e){e.scrollIntoView({behavior:'smooth'});e.style.outline='2px solid #4c8bf5';"
        "setTimeout(function(){e.style.outline=''},2000)}\">引用</button>"
        "</div>"
    )
    return (
        '<div class="msg-row ai">'
        '<div class="avatar ai-avatar">🤖</div>'
        f'<div class="bubble ai">{badge}{body}{actions}</div>'
        "</div>"
    )


def render_chat(messages: list, streaming: bool = False) -> str:
    """把会话历史渲染为完整消息流 HTML。"""
    if not messages:
        return WELCOME_HTML
    parts = ['<div class="chat-scroll">']
    last = len(messages) - 1
    for i, (u, a) in enumerate(messages):
        parts.append(_user_bubble(i, u))
        parts.append(_ai_bubble(i, a, streaming=streaming and i == last and bool(a)))
    parts.append("</div>")
    return "".join(parts)


def _send_quick_js(question: str) -> str:
    """推荐问题点击 → 回填输入框并触发发送。"""
    q = _esc(question, quote=True)
    return (
        "onclick=\"var t=document.querySelector('textarea');"
        "if(t){var s=Object.getOwnPropertyDescriptor(HTMLTextAreaElement.prototype,'value').set;"
        f"s.call(t,'{q}');t.dispatchEvent(new Event('input',{{bubbles:true}}));"
        "var b=document.getElementById('send-btn');if(b)b.click()}\""
    )


WELCOME_HTML = (
    '<div class="empty-state">'
    '<div class="empty-logo">📚</div>'
    '<div class="empty-title">你好，我是知识库问答助手</div>'
    '<div class="empty-sub">基于已上传的知识库回答问题，支持多轮追问、引用溯源与拒答</div>'
    '<div class="rec-cards">'
    f'<button class="rec-card" {_send_quick_js("HashMap 的原理是什么？")}>'
    '<span class="rec-ico">🗺️</span>HashMap 的原理</button>'
    f'<button class="rec-card" {_send_quick_js("线程池的核心参数有哪些？")}>'
    '<span class="rec-ico">⚙️</span>线程池核心参数</button>'
    f'<button class="rec-card" {_send_quick_js("JVM 的类加载机制是怎样的？")}>'
    '<span class="rec-ico">☕</span>JVM 类加载机制</button>'
    f'<button class="rec-card" {_send_quick_js("什么是索引失效？如何优化 SQL？")}>'
    '<span class="rec-ico">🔍</span>SQL 索引优化</button>'
    "</div></div>"
)


# ============================================================
# 引用抽屉
# ============================================================

_STOP_TOKENS = {"是什么", "什么", "如何", "怎么", "为什么", "原理", "机制", "一下", "一个", "哪些", "多少", "介绍", "说说"}


def _highlight(text: str, query: str) -> str:
    """对原文做 HTML 转义，并高亮 query 中的核心词（中文连续片段 / 英文 token）。"""
    tokens = re.findall(r"[A-Za-z][A-Za-z0-9]{1,}|[\u4e00-\u9fff]{2,}", query or "")
    tokens = [t for t in tokens if t not in _STOP_TOKENS][:6]
    out = html.escape(text)
    for t in tokens:
        et = html.escape(t)
        idx = out.find(et)
        if idx >= 0:
            out = out[:idx] + "<mark>" + et + "</mark>" + out[idx + len(et):]
    return out


def build_drawer_html(contexts: list, query: str) -> str:
    """右侧引用抽屉：文档名 / 页码 / 相关度 / 高亮片段 / 展开原文 / 复制引用。"""
    if not contexts:
        return '<p style="color:#94a3b8;text-align:center;padding:20px 0">（本次检索无命中）</p>'
    parts = [
        f'<div style="display:flex;align-items:center;gap:6px;margin-bottom:4px">'
        f'<span style="font-size:12px;font-weight:600;color:var(--brand-600);'
        f'background:var(--brand-soft);border:1px solid var(--brand-tint);'
        f'border-radius:6px;padding:2px 8px">引用 Top{len(contexts)}</span>'
        f'<span style="font-size:11px;color:var(--ink-4)">点击角标可定位</span></div>'
    ]
    for i, c in enumerate(contexts, 1):
        score = float(c.get("rerank_score", c.get("score", 0.0)))
        fname = _esc(c.get("filename", "未知"))
        page = _esc(c.get("page", "-"))
        snippet = _highlight(c["text"], query)
        copy_text = _esc(c["text"][:200], quote=True)
        # 相关度分级：≥0.9 高（绿）/ 0.7-0.9 中（橙）/ <0.7 低（灰）
        if score >= 0.9:
            bar_color, level = "#00b42a", "高相关"
        elif score >= 0.7:
            bar_color, level = "#ff7d00", "中相关"
        else:
            bar_color, level = "#9ca3af", "低相关"
        pct = max(5, min(100, int(score * 100)))
        parts.append(
            f'<div id="ref-{i}" class="ref-card">'
            '<div style="display:flex;justify-content:space-between;align-items:center;gap:6px">'
            f'<b style="font-size:13px;color:var(--ink)">[{i}] {fname}</b>'
            f"<button onclick=\"navigator.clipboard.writeText('{copy_text}')\" "
            'style="border:1px solid var(--brand-tint);color:var(--brand);background:var(--surface);'
            'border-radius:6px;padding:2px 10px;cursor:pointer;font-size:12px;flex-shrink:0">复制引用</button></div>'
            f'<div style="color:var(--ink-4);font-size:12px;margin:2px 0 6px">📄 页码 {page}</div>'
            '<div class="score-row">'
            f'<span class="score-label" style="color:{bar_color}">{level}</span>'
            f'<div class="score-bar"><div style="width:{pct}%;background:{bar_color}"></div></div>'
            f'<span class="score-num">{score:.3f}</span></div>'
            f'<div class="ref-snippet" style="color:var(--ink-2);font-size:13px;line-height:1.7">{snippet}</div>'
            '<details style="margin-top:6px">'
            '<summary style="cursor:pointer;color:var(--brand);font-size:12px;user-select:none">查看原文</summary>'
            f'<div style="font-size:12px;color:var(--ink-3);line-height:1.7;max-height:240px;overflow:auto;'
            f'white-space:pre-wrap;margin-top:6px;padding:8px;background:#f8fafc;border-radius:6px;'
            f'border:1px solid var(--line-2)">{_esc(c["text"])}</div>'
            "</details></div>"
        )
    return "".join(parts)


# ============================================================
# 对话逻辑（流式 + 停止 + 失败重试）
# ============================================================

def stop_gen() -> None:
    """停止当前生成（respond 循环检查该标志）。"""
    global _stop_flag
    _stop_flag = True


def _generate_stream(sid: str, message: str, selected_kb: list | None):
    """流式生成器：检索 → 重排 → 逐段产出 (answer_partial, contexts, done, stopped)。"""
    global _stop_flag
    _, retriever, reranker, llm = get_pipeline()
    candidates = retriever.retrieve(message, top_k=20)
    if selected_kb:
        candidates = [c for c in candidates if c.get("filename") in selected_kb]
    contexts = reranker.rerank(message, candidates)

    gen, _rejected, _sources = llm.answer(message, contexts, stream=True)
    answer = ""
    n = 0
    for delta in gen:
        if _stop_flag:
            break
        answer += delta
        n += 1
        if n % 3 == 0:  # 节流渲染，降低前端压力
            yield answer, contexts, False, False
    stopped = _stop_flag
    _stop_flag = False
    yield answer, contexts, True, stopped


def respond(message: str, sid: str | None, selected_kb: list | None):
    """发送消息：追加 [q, ""] → 流式生成（光标 + 正在生成状态）→ 更新会话与抽屉。"""
    global _stop_flag
    _stop_flag = False
    if not message or not message.strip():
        yield gr.skip(), gr.skip(), gr.skip(), gr.skip(), gr.skip()
        return
    sid = sid or _new_session()
    s = sessions.setdefault(sid, {"title": "新对话", "messages": [], "updated_at": time.time()})
    s["messages"].append([message.strip(), ""])
    s["updated_at"] = time.time()
    _save_sessions()
    yield (
        render_chat(s["messages"], streaming=True),
        "",
        gr.update(choices=_session_choices()),
        gr.update(visible=True, value='<span class="gen-status">正在生成<span class="gen-dots"><span></span><span></span><span></span></span></span>'),
        gr.update(visible=True),
    )

    contexts: list = []
    stopped = False
    try:
        for answer, contexts, done, stopped in _generate_stream(sid, message, selected_kb):
            s["messages"][-1][1] = answer
            if done:
                break
            _save_sessions()
            yield (
                render_chat(s["messages"], streaming=True),
                "",
                gr.update(choices=_session_choices()),
                gr.update(visible=True, value='<span class="gen-status">正在生成<span class="gen-dots"><span></span><span></span><span></span></span></span>'),
                gr.update(visible=True),
            )
    except FileNotFoundError as e:
        s["messages"][-1][1] = FAIL_MARK + f"知识库尚未入库：{e}"
        _save_sessions()
        yield render_chat(s["messages"]), "", gr.update(choices=_session_choices()), gr.update(visible=False), gr.update(visible=False)
        return
    except ValueError as e:
        s["messages"][-1][1] = FAIL_MARK + str(e)
        _save_sessions()
        yield render_chat(s["messages"]), "", gr.update(choices=_session_choices()), gr.update(visible=False), gr.update(visible=False)
        return
    except Exception as e:  # noqa: BLE001
        s["messages"][-1][1] = FAIL_MARK + f"生成失败：{type(e).__name__} {e}"
        _save_sessions()
        yield render_chat(s["messages"]), "", gr.update(choices=_session_choices()), gr.update(visible=False), gr.update(visible=False)
        return

    if contexts and not stopped:
        markers = " ".join(f"[{i}]" for i in range(1, len(contexts) + 1))
        answer = answer + f"\n\n引用角标：{markers}"
    s["messages"][-1][1] = answer
    s["updated_at"] = time.time()
    _save_sessions()
    yield (
        render_chat(s["messages"]),
        build_drawer_html(contexts, message),
        gr.update(choices=_session_choices()),
        gr.update(visible=False),
        gr.update(visible=False),
    )


def regen(sid: str | None, selected_kb: list | None):
    """重新生成 / 失败重试：移除最后一条 [q, a]，用原问题重跑。"""
    if not sid:
        return
    s = sessions.get(sid)
    if not s or not s["messages"]:
        return
    last_q = s["messages"][-1][0]
    s["messages"] = s["messages"][:-1]
    _save_sessions()
    yield from respond(last_q, sid, selected_kb)


# ============================================================
# 知识库页 / 上传页（保留原功能）
# ============================================================

def kb_stats():
    try:
        embed, _, _, _ = get_pipeline()  # 复用已加载的模型实例，刷新秒回
    except (FileNotFoundError, ValueError) as e:
        return f"### 知识库为空\n> {e}", []
    docs = {}
    for c in embed.chunks:
        docs.setdefault(c["document_id"], c["filename"])
    rows = [[d, f] for d, f in sorted(docs.items())]
    md = f"### 已入库 **{len(docs)}** 篇文档 / **{len(embed.chunks)}** 个文本块"
    return md, rows


def clear_kb() -> str:
    try:
        embed = EmbeddingIndex()
        embed.clear()
        reset_pipeline()
        return "✅ 知识库已清空（data/ 下的原始文档保留，可随时重新入库）"
    except Exception as e:  # noqa: BLE001
        return f"清空失败：{e}"


def upload_and_index(file_path: str | None, text: str, chunk_size: int, chunk_overlap: int):
    docs: list[Document] = []
    msgs: list[str] = []

    # 1) 文件上传：复制到 data/ 持久化，再走 loader 清洗
    if file_path:
        fp = Path(file_path)
        name = Path(fp.name).name  # 仅取 basename，防路径穿越
        # 后端类型/大小校验（前端限制可绕过，必须后端再查一遍）
        if Path(name).suffix.lower() not in (".pdf", ".txt"):
            return f"不支持的文件类型（{Path(name).suffix}），仅支持 PDF / TXT。", gr.update(choices=_kb_options())
        if fp.stat().st_size > 20 * 1024 * 1024:
            return "文件超过 20MB 上限，请压缩后再上传。", gr.update(choices=_kb_options())
        dest = Path(DATA_DIR) / name
        shutil.copy2(fp, dest)
        try:
            page_docs = DocumentLoader().load_one(dest)
            docs.extend(page_docs)
            msgs.append(f"文件 {name}：{len(page_docs)} 页")
        except Exception as e:  # noqa: BLE001
            return f"文件解析失败：{e}", gr.update(choices=_kb_options())

    # 2) 文本粘贴入库
    if text and text.strip():
        doc_id = f"paste_{int(time.time())}"
        docs.append(
            Document(
                page_content=text.strip(),
                metadata={
                    "source": "paste",
                    "page": 1,
                    "document_id": doc_id,
                    "filename": f"{doc_id}.txt",
                },
            )
        )
        msgs.append(f"粘贴文本：1 份（{len(text)} 字符）")

    if not docs:
        return "请先上传文件或输入文本。", gr.update(choices=_kb_options())

    # 3) 分块（本次入库使用临时参数） + 增量入向量库
    chunks = TextChunker(chunk_size=chunk_size, chunk_overlap=chunk_overlap).chunk_documents(docs)
    if not chunks:
        return "分块结果为空，请检查文档内容。", gr.update(choices=_kb_options())

    embed: EmbeddingIndex
    try:
        embed, _, _, _ = get_pipeline()  # 复用已加载实例
    except (FileNotFoundError, ValueError):
        embed = EmbeddingIndex()  # 首次入库：向量库尚不存在，新建空索引
    n = embed.add(chunks)
    reset_pipeline()
    status = "、".join(msgs) + f" → 成功入库 {n} 个文本块（chunk_size={chunk_size}, overlap={chunk_overlap}）。现在可以去对话页提问了。"
    return status, gr.update(choices=_kb_options())


def _warmup() -> str:
    """页面加载时后台预载模型，首次提问无需等待模型加载。"""
    try:
        get_pipeline()
        return "模型已预热"
    except Exception as e:  # noqa: BLE001
        return f"预热失败（问答时仍可正常加载）：{e}"


def _init_page():
    """页面加载：预热模型 + 加载会话列表 + 知识库选项 + 知识库统计。"""
    _warmup()
    choices = _session_choices()
    first = choices[0][1] if choices else None
    stats_md, kb_rows = kb_stats()
    return gr.update(choices=choices, value=first), _kb_options(), stats_md, kb_rows


# ============================================================
# 界面样式
# ============================================================

CHAT_CSS = """
/* ============================================================
   设计令牌（现代极简 · 清爽蓝）
   主色 #2563eb 系列 ｜ 中性灰阶 slate ｜ 圆角 8/12/16 ｜ 柔和阴影
   ============================================================ */
:root{
  --brand:#2563eb;--brand-600:#1d4ed8;--brand-soft:#eff6ff;--brand-tint:#dbeafe;
  --ink:#0f172a;--ink-2:#334155;--ink-3:#64748b;--ink-4:#94a3b8;
  --line:#e5e7eb;--line-2:#eef2f7;--bg:#f6f8fb;--surface:#ffffff;
  --shadow-sm:0 1px 2px rgba(15,23,42,.05);
  --shadow-md:0 2px 8px rgba(15,23,42,.06);
  --shadow-lg:0 8px 24px rgba(15,23,42,.08);
  --r-sm:8px;--r-md:12px;--r-lg:16px;
  --ok:#00b42a;--warn:#ff7d00;--low:#94a3b8;
  --font:-apple-system,BlinkMacSystemFont,"Segoe UI","PingFang SC","Microsoft YaHei",sans-serif;
}

/* ---------- 全局基础 ---------- */
.gradio-container{font-family:var(--font)!important;background:var(--bg)!important;max-width:100%!important}
.gradio-container *{font-family:var(--font)}
body{background:var(--bg)}
/* 去掉 gradio 默认卡片描边，统一我们的卡片体系 */
.gr-box,.gr-form,.block{border-radius:var(--r-md)!important;border-color:var(--line)!important}

/* ---------- 顶栏品牌区（横贯全宽，左右贴边，无圆角） ---------- */
#topbar{align-items:center;border:none!important;border-radius:0!important;
  padding:18px 28px!important;margin:0!important;
  background:linear-gradient(120deg,#2563eb 0%,#1e40af 100%)!important;
  color:#fff;gap:0!important}
#topbar .topbar-title p,#topbar .topbar-title{font-size:17px!important;font-weight:700!important;
  color:#fff!important;margin:0;letter-spacing:.2px}
#topbar .topbar-info p{font-size:12px!important;color:rgba(255,255,255,.82)!important;
  margin:0!important;text-align:right;font-weight:400}
.brand{display:flex;align-items:center;gap:12px}
.brand-logo{width:40px;height:40px;border-radius:12px;background:rgba(255,255,255,.18);
  display:flex;align-items:center;justify-content:center;font-size:22px;flex-shrink:0;
  backdrop-filter:blur(4px);box-shadow:inset 0 0 0 1px rgba(255,255,255,.2)}
.brand-title{font-size:17px;font-weight:700;color:#fff;letter-spacing:.2px;line-height:1.2}
.brand-sub{font-size:12px;color:rgba(255,255,255,.78);margin-top:2px;letter-spacing:.3px}
/* 顶栏下缘与主体区域无缝衔接：去掉下方内容区的顶部间隙 */
#main-wrap{padding:16px 20px!important;gap:16px!important}
/* 主体三栏：去掉各列默认边框/背景，让内容自然排列 */
#main-wrap>.column,
#main-wrap>.gr-column,
#main-wrap .form,
#main-wrap .block{
  border:none!important;background:transparent!important;box-shadow:none!important;
  padding:0!important;border-radius:0!important}
/* 侧栏按钮与输入框统一圆角/宽度 */
#main-wrap button,
#main-wrap .gr-button{border-radius:var(--r-md)!important;
  min-width:0!important;max-width:100%!important;box-sizing:border-box!important}
#main-wrap input,
#main-wrap textarea{border-radius:var(--r-md)!important;min-width:0!important;
  max-width:100%!important;box-sizing:border-box!important}
/* 新建对话按钮：撑满侧栏宽度，绝不溢出 */
#new-chat-btn{width:100%!important;min-width:0!important;max-width:100%!important;
  justify-content:center!important;box-sizing:border-box!important}
/* 关键：约束每列宽度，禁止子元素横向溢出（修复按钮压到主面板） */
#main-wrap>.column,#main-wrap>.gr-column,#main-wrap>div{
  min-width:0!important;overflow:visible!important}
#main-wrap .column,#main-wrap .form,#main-wrap .block{overflow:visible!important}
/* 三栏 gap 由 Row 自身控制，各列间不留额外 margin */
#main-wrap>.column+.column,#main-wrap>.gr-column+.gr-column{margin-left:0!important}
/* 防止三栏最小宽度之和超出视口导致横向溢出/重叠 */
#main-wrap{flex-wrap:nowrap!important;min-width:0!important;overflow:hidden!important}
#main-wrap>.column,#main-wrap>.gr-column{flex:1 1 0%!important}

/* ---------- 侧栏（会话/知识库）卡片化 ---------- */
#chat-area{border:none!important;border-radius:var(--r-lg)!important;padding:18px 20px!important;
  background:var(--surface)!important;box-shadow:var(--shadow-md)!important;min-height:160px}
/* 侧栏标题与分组视觉 */
.side-section-title{font-size:12px;font-weight:600;color:var(--ink-4);letter-spacing:.6px;
  text-transform:uppercase;margin:14px 2px 6px}

/* ---------- 空状态与推荐问题 ---------- */
.empty-state{text-align:center;padding:64px 24px;color:var(--ink)}
.empty-logo{width:56px;height:56px;margin:0 auto 18px;border-radius:18px;
  background:linear-gradient(135deg,#2563eb,#3b82f6);display:flex;align-items:center;
  justify-content:center;font-size:26px;color:#fff;box-shadow:0 6px 18px rgba(37,99,235,.3)}
.empty-title{font-size:22px;font-weight:700;margin-bottom:10px;letter-spacing:-.2px}
.empty-sub{font-size:14px;color:var(--ink-3);margin-bottom:34px;line-height:1.6}
.rec-cards{display:flex;gap:12px;justify-content:center;flex-wrap:wrap}
.rec-card{font-size:13.5px;color:var(--brand);background:var(--surface);border:1px solid var(--line);
  border-radius:var(--r-md);padding:12px 20px;cursor:pointer;transition:all .18s;line-height:1.5;
  box-shadow:var(--shadow-sm);display:inline-flex;align-items:center;gap:8px}
.rec-ico{font-size:16px}
.rec-card:hover{background:var(--brand-soft);border-color:var(--brand-tint);
  transform:translateY(-2px);box-shadow:var(--shadow-md)}
.rec-card:active{transform:translateY(0)}

/* ---------- 消息气泡 ---------- */
.msg-row{display:flex;margin:16px 0;align-items:flex-start;gap:10px;animation:fadeup .3s ease}
@keyframes fadeup{from{opacity:0;transform:translateY(6px)}to{opacity:1;transform:none}}
.msg-row.user{justify-content:flex-end}
.msg-row.ai{justify-content:flex-start}
.avatar{width:36px;height:36px;border-radius:12px;display:flex;align-items:center;
  justify-content:center;font-size:13px;font-weight:600;color:#fff;flex-shrink:0;
  box-shadow:var(--shadow-sm)}
.ai-avatar{background:linear-gradient(135deg,#2563eb,#3b82f6);font-size:15px}
.user-avatar{background:linear-gradient(135deg,#64748b,#94a3b8)}
.bubble{max-width:82%;padding:12px 16px;border-radius:var(--r-lg);font-size:14.5px;line-height:1.75}
.bubble.user{background:linear-gradient(135deg,#2563eb,#1d4ed8);color:#fff;
  border-top-right-radius:6px;box-shadow:0 2px 8px rgba(37,99,235,.25)}
.bubble.user .msg-text{color:#fff}
.bubble.user a,.bubble.user .ref-link{color:#dbeafe}
.bubble.user code{background:rgba(255,255,255,.22);padding:2px 6px;border-radius:6px;font-size:13px}
.bubble.ai{background:var(--surface);color:var(--ink);border:1px solid var(--line);
  border-top-left-radius:6px;box-shadow:var(--shadow-sm)}
.bubble.ai .msg-text p{margin:0 0 8px}
.bubble.ai .msg-text p:last-child{margin-bottom:0}
.bubble.ai ul,.bubble.ai ol{margin:6px 0;padding-left:22px}
.bubble.ai li{margin:3px 0}
.bubble.ai h1,.bubble.ai h2,.bubble.ai h3,.bubble.ai h4{margin:12px 0 6px;color:var(--ink)}

/* ---------- 知识库徽章 ---------- */
.kb-badge{display:inline-flex;align-items:center;gap:4px;font-size:11px;padding:3px 12px;
  border-radius:20px;background:var(--brand-soft);color:var(--brand-600);
  border:1px solid var(--brand-tint);margin-bottom:8px;letter-spacing:.3px;font-weight:600}
.kb-badge::before{content:"✓";font-weight:700}

/* ---------- 悬停操作栏 ---------- */
.msg-actions{display:none;gap:6px;margin-top:8px;justify-content:flex-end;flex-wrap:wrap}
.msg-row:hover .msg-actions{display:flex}
.msg-actions button{height:28px;padding:0 10px;display:inline-flex;align-items:center;
  justify-content:center;font-size:12px;border:1px solid var(--line);border-radius:var(--r-sm);
  background:var(--surface);color:var(--ink-3);cursor:pointer;transition:all .15s;line-height:1}
.msg-actions button:hover{background:var(--brand-soft);color:var(--brand);border-color:var(--brand-tint)}
.bubble.user .msg-actions button{background:rgba(255,255,255,.12);
  border-color:rgba(255,255,255,.28);color:#fff}
.bubble.user .msg-actions button:hover{background:rgba(255,255,255,.26);color:#fff}

/* ---------- 引用相关度进度条 ---------- */
.score-row{display:flex;align-items:center;gap:8px;margin:4px 0 8px}
.score-bar{flex:1;background:var(--line-2);border-radius:4px;height:5px;overflow:hidden}
.score-bar>div{height:5px;border-radius:4px;transition:width .4s ease}
.score-label{font-size:11px;font-weight:600;white-space:nowrap}
.score-num{font-size:11px;color:var(--ink-4);white-space:nowrap;font-variant-numeric:tabular-nums}
.ref-snippet{display:-webkit-box;-webkit-line-clamp:3;-webkit-box-orient:vertical;overflow:hidden}

/* ---------- 引用链接角标 ---------- */
.ref-link{color:var(--brand);text-decoration:none;cursor:pointer;font-weight:600;
  padding:0 2px;border-radius:4px}
.ref-link:hover{background:var(--brand-soft)}

/* ---------- 流式光标 / 生成状态 ---------- */
.cursor::after{content:"▍";animation:blink 1s infinite;color:var(--brand);margin-left:2px}
@keyframes blink{50%{opacity:0}}
.gen-status{color:var(--brand);font-size:13px;font-weight:600;display:inline-flex;
  align-items:center;gap:6px;background:var(--brand-soft);border:1px solid var(--brand-tint);
  padding:5px 14px;border-radius:20px}
.gen-dots span{display:inline-block;width:5px;height:5px;border-radius:50%;
  background:var(--brand);margin:0 2px;animation:gbounce 1.2s infinite}
.gen-dots span:nth-child(2){animation-delay:.15s}
.gen-dots span:nth-child(3){animation-delay:.3s}
@keyframes gbounce{0%,60%,100%{opacity:.25;transform:translateY(0)}
  30%{opacity:1;transform:translateY(-2px)}}
#stop-btn{font-size:12px;padding:2px 12px;min-width:0;line-height:1.6;border-radius:20px}
#gen-status-row{gap:12px;align-items:center;justify-content:center;margin:4px 0}

/* ---------- 代码块 ---------- */
.code-block{border:1px solid var(--line);border-radius:var(--r-md);margin:10px 0;overflow:hidden}
.code-head{display:flex;justify-content:space-between;align-items:center;background:#f8fafc;
  padding:6px 12px;font-size:12px;color:var(--ink-3);border-bottom:1px solid var(--line)}
.code-head button{border:1px solid var(--line);background:var(--surface);border-radius:var(--r-sm);
  padding:2px 10px;font-size:11px;cursor:pointer;color:var(--ink-2)}
.code-head button:hover{background:var(--brand-soft);color:var(--brand)}
.code-block pre{margin:0;overflow:auto;background:#fcfcfd;padding:10px 12px}

/* ---------- 滚动条 ---------- */
.chat-scroll{max-height:540px;overflow-y:auto;padding-right:6px}
.chat-scroll::-webkit-scrollbar{width:6px}
.chat-scroll::-webkit-scrollbar-thumb{background:#cbd5e1;border-radius:3px}
.chat-scroll::-webkit-scrollbar-thumb:hover{background:#94a3b8}
.chat-scroll::-webkit-scrollbar-track{background:transparent}

/* ---------- 其它 ---------- */
.fail-box{color:#dc2626;border-color:#fecaca!important;background:#fef2f2!important}
mark{background:#fde68a;border-radius:3px;padding:0 3px;color:inherit}
table{border-collapse:collapse;margin:8px 0;width:100%;font-size:13.5px}
table td,table th{border:1px solid var(--line);padding:8px 12px}
table th{background:#f8fafc;font-weight:600;color:var(--ink-2)}
table tr:nth-child(even) td{background:#fafbfd}

/* ---------- 引用抽屉卡片 ---------- */
.ref-card{border:1px solid var(--line);border-left:3px solid var(--brand);margin:10px 0;
  padding:12px 14px;border-radius:var(--r-md);background:var(--surface);
  transition:outline .2s,box-shadow .2s;box-shadow:var(--shadow-sm)}
.ref-card:hover{box-shadow:var(--shadow-md)}

/* ---------- 响应式 ---------- */
@media(max-width:1100px){.rec-cards{flex-direction:column;align-items:center}
  .chat-scroll{max-height:65vh}}
"""


# ============================================================
# 界面（三栏布局）
# ============================================================

def build_demo() -> gr.Blocks:
    with gr.Blocks(title="基于 LangChain 的混合检索中文知识库问答系统", css=CHAT_CSS) as demo:
        with gr.Tab("对话"):
            # ---------- 顶栏 ----------
            with gr.Row(elem_id="topbar"):
                with gr.Column(scale=1, min_width=0):
                    gr.HTML(
                        '<div class="brand">'
                        '<div class="brand-logo">📚</div>'
                        '<div class="brand-text">'
                        '<div class="brand-title">RAG 知识库问答系统</div>'
                        '<div class="brand-sub">混合检索 · 引用溯源 · 流式作答</div>'
                        "</div></div>",
                        elem_classes="brand-wrap",
                    )
                gr.Markdown(
                    f"模型：{_LLM_LABEL} ｜ 向量：{_EMB_LABEL} ｜ 重排：{_RERANK_LABEL}",
                    elem_classes="topbar-info",
                )
            with gr.Row(equal_height=False, elem_id="main-wrap"):
                # ---------- 左侧：会话与知识库 ----------
                with gr.Column(scale=5, min_width=180):
                    new_btn = gr.Button("＋ 新建对话", variant="primary", elem_id="new-chat-btn")
                    search_tb = gr.Textbox(
                        placeholder="🔍 搜索会话…", show_label=False, container=False
                    )
                    gr.HTML('<div class="side-section-title">历史会话</div>')
                    sess_radio = gr.Radio(choices=[], label="", interactive=True)
                    with gr.Row():
                        rename_tb = gr.Textbox(
                            placeholder="新标题", show_label=False, container=False, scale=3
                        )
                        rename_btn = gr.Button("重命名", scale=1)
                        del_btn = gr.Button("删除", variant="stop", scale=1)
                    gr.HTML('<div class="side-section-title">检索范围</div>')
                    kb_dd = gr.Dropdown(
                        choices=[], multiselect=True,
                        label="知识库", info="留空 = 全部文档",
                    )
                    with gr.Accordion("系统信息", open=False):
                        gr.Markdown(
                            f"- 模型：{_LLM_LABEL}\n"
                            f"- 向量：{_EMB_LABEL}\n"
                            f"- 重排：{_RERANK_LABEL}\n"
                            "- 会话记录保存在项目根目录 sessions.json"
                        )

                # ---------- 中间：对话区 ----------
                with gr.Column(scale=13, min_width=360):
                    with gr.Accordion("关于本系统", open=False):
                        gr.Markdown(
                            "基于 LangChain 的混合检索中文知识库问答系统："
                            "向量语义检索 + BM25 关键词检索 → bge-reranker 重排精筛 → "
                            "大模型流式作答，带溯源与拒答。"
                        )
                    chat_html = gr.HTML(value=WELCOME_HTML, elem_id="chat-area")
                    with gr.Row(elem_id="gen-status-row"):
                        status_md = gr.Markdown(visible=False)
                        stop_btn = gr.Button("停止生成", variant="secondary", visible=False, scale=1, elem_id="stop-btn")
                    with gr.Row():
                        msg = gr.Textbox(
                            placeholder="输入问题，例如：HashMap 的原理是什么？",
                            scale=4, show_label=False, container=False,
                        )
                        btn = gr.Button("发送", variant="primary", scale=1, elem_id="send-btn")

                # ---------- 右侧：引用抽屉 ----------
                with gr.Column(scale=6, min_width=280):
                    gr.HTML('<div class="side-section-title" style="margin-top:0">引用溯源</div>')
                    gr.Markdown(
                        "回答后展示引用片段，可展开原文、复制引用",
                        elem_classes="drawer-hint",
                    )
                    drawer = gr.HTML('<p style="color:#94a3b8;text-align:center;padding:20px 0">提问后在此查看引用详情</p>')

            # 隐藏按钮：供 JS 触发"重新生成 / 失败重试"
            regen_btn = gr.Button("重新生成", visible=False, elem_id="regen-btn")

            # 事件绑定
            new_btn.click(new_session_fn, None, [sess_radio, chat_html])
            search_tb.change(filter_sessions, search_tb, sess_radio)
            sess_radio.change(load_session_chat, sess_radio, chat_html)
            rename_btn.click(rename_session, [sess_radio, rename_tb], sess_radio)
            del_btn.click(delete_session, sess_radio, [sess_radio, chat_html])
            stop_btn.click(stop_gen, None, None)
            regen_btn.click(regen, [sess_radio, kb_dd], [chat_html, drawer, sess_radio, status_md, stop_btn])
            btn.click(
                respond, [msg, sess_radio, kb_dd], [chat_html, drawer, sess_radio, status_md, stop_btn]
            )
            msg.submit(
                respond, [msg, sess_radio, kb_dd], [chat_html, drawer, sess_radio, status_md, stop_btn]
            )

        # ---------- 知识库页 ----------
        with gr.Tab("知识库"):
            stats_md = gr.Markdown()
            kb_df = gr.Dataframe(
                headers=["document_id", "文件名"],
                datatype=["str", "str"],
                interactive=False,
                label="已入库文档",
            )
            with gr.Row():
                refresh_btn = gr.Button("刷新")
                clear_btn = gr.Button("清空知识库", variant="stop")
            refresh_btn.click(kb_stats, None, [stats_md, kb_df])
            clear_btn.click(clear_kb, None, stats_md)

        # ---------- 上传页 ----------
        with gr.Tab("上传"):
            file = gr.File(label="上传 PDF / TXT 文档", file_types=[".pdf", ".txt"])
            gr.Markdown("或者")
            text = gr.Textbox(label="粘贴文本（作为一份新文档入库）", lines=6)
            with gr.Row():
                cs = gr.Slider(200, 1000, value=500, step=50, label="chunk_size")
                ov = gr.Slider(0, 200, value=50, step=10, label="chunk_overlap")
            upload_btn = gr.Button("入库", variant="primary")
            status = gr.Markdown()
            upload_btn.click(
                upload_and_index, [file, text, cs, ov], [status, kb_dd]
            )

        # 页面加载：预热 + 初始化
        demo.load(_init_page, None, [sess_radio, kb_dd, stats_md, kb_df])

    return demo


if __name__ == "__main__":
    _load_sessions()
    demo = build_demo()
    demo.queue().launch(server_name="127.0.0.1", server_port=7860, inbrowser=False)
