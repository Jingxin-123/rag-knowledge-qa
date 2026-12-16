"""全局配置：统一从项目根目录 .env 读取，未设置时使用默认值。

所有可调参数（分块、检索权重、阈值）集中在这里，方便做对比实验。
"""
import os

# 国内网络环境：默认走 Hugging Face 镜像下载/校验模型（已在环境变量设置则不覆盖）
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
# 离线模式默认关闭，保证别人克隆后首次运行能正常下载模型。
# 模型已缓存到本机后，在 .env 里设 HF_HUB_OFFLINE=1 可跳过联网校验（加载快 30-60 秒）。
if os.getenv("HF_HUB_OFFLINE", "0").lower() in ("1", "true", "yes"):
    os.environ["HF_HUB_OFFLINE"] = "1"
    # sentence-transformers 2.7.0 的 SentenceTransformer 不认 HF_HUB_OFFLINE，
    # 必须额外设 TRANSFORMERS_OFFLINE 才能让 embedding（bge-base-zh）完全离线加载，
    # 否则会去连 huggingface.co 下载 config.json 被墙、卡 30-60 秒后报 SSLError。
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

from dotenv import load_dotenv

# 项目根目录 = src/ 的上一级
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
load_dotenv(os.path.join(BASE_DIR, ".env"))

# ---------- 路径 ----------
DATA_DIR = os.getenv("DATA_DIR", os.path.join(BASE_DIR, "data"))
VECTOR_DIR = os.getenv("VECTOR_DIR", os.path.join(BASE_DIR, "vector_db"))
EVAL_DIR = os.getenv("EVAL_DIR", os.path.join(BASE_DIR, "evaluate"))

# ---------- 模型 ----------
# *_ID 为原始模型名，仅用于界面展示；*_MODEL 可能被解析成本地快照绝对路径，不应外露。
EMBEDDING_MODEL_ID = os.getenv("EMBEDDING_MODEL", "BAAI/bge-base-zh-v1.5")
RERANK_MODEL_ID = os.getenv("RERANK_MODEL", "BAAI/bge-reranker-base")
EMBEDDING_MODEL = EMBEDDING_MODEL_ID
RERANK_MODEL = RERANK_MODEL_ID


def _resolve_local_model(model_name: str) -> str:
    """把 HuggingFace 模型名解析为本地缓存快照的绝对路径。

    背景：sentence-transformers 2.7.0 加载 bge-base-zh 时，transformers 默认优先找
    model.safetensors，而本地缓存里是 pytorch_model.bin，导致 has_file 联网去
    huggingface.co 查（被墙、卡 30-60s、报 SSLError）。直接传本地快照绝对路径，
    transformers 会看到只有 pytorch_model.bin 就直接离线用，不再联网。
    找不到本地缓存则原样返回模型名（回退到联网/镜像下载）。
    """
    try:
        hf_home = os.environ.get("HF_HOME") or os.path.join(
            os.path.expanduser("~"), ".cache", "huggingface"
        )
        repo_dir = os.path.join(hf_home, "hub", "models--" + model_name.replace("/", "--"))
        ref_file = os.path.join(repo_dir, "refs", "main")
        if os.path.isfile(ref_file):
            with open(ref_file, "r", encoding="utf-8") as f:
                commit = f.read().strip()
            snap = os.path.join(repo_dir, "snapshots", commit)
            # 校验是完整快照（含权重文件）
            has_bin = os.path.isfile(os.path.join(snap, "pytorch_model.bin"))
            has_safetensors = os.path.isfile(os.path.join(snap, "model.safetensors"))
            if os.path.isdir(snap) and (has_bin or has_safetensors):
                return snap
    except Exception:
        pass
    return model_name


EMBEDDING_MODEL = _resolve_local_model(EMBEDDING_MODEL)
RERANK_MODEL = _resolve_local_model(RERANK_MODEL)

# 模型是否已解析到本地缓存快照（决定加载时能否强制 local_files_only）
MODEL_IS_LOCAL = os.path.isabs(EMBEDDING_MODEL) and os.path.isabs(RERANK_MODEL)

# bge 官方建议：检索时给 query 加指令前缀（passage 不加）
QUERY_INSTRUCTION = os.getenv(
    "QUERY_INSTRUCTION", "为这个句子生成表示以用于检索相关文章："
)

# ---------- 分块 ----------
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "500"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "50"))

# ---------- 检索 ----------
VECTOR_WEIGHT = float(os.getenv("VECTOR_WEIGHT", "0.5"))
BM25_WEIGHT = float(os.getenv("BM25_WEIGHT", "0.5"))
RETRIEVE_TOP_K = int(os.getenv("RETRIEVE_TOP_K", "10"))
RERANK_TOP_K = int(os.getenv("RERANK_TOP_K", "3"))
RERANK_FILTER_THRESHOLD = float(os.getenv("RERANK_FILTER_THRESHOLD", "0.1"))
REJECT_THRESHOLD = float(os.getenv("REJECT_THRESHOLD", "0.3"))

# ---------- 查询缓存（可选） ----------
# 相同问题（含相同上下文指纹）直接返回缓存答案，降低延迟与 API 成本
# 注意：知识库更新后，上下文指纹变化会自动失效缓存，无需手动清理
CACHE_ENABLED = os.getenv("CACHE_ENABLED", "0").lower() in ("1", "true", "yes")
CACHE_MAX_ITEMS = int(os.getenv("CACHE_MAX_ITEMS", "100"))

# ---------- 大模型（OpenAI 兼容协议） ----------
# 变量名沿用 DEEPSEEK_* 前缀，实际可指向任何 OpenAI 兼容接口（DeepSeek / 火山方舟 / 通义千问等）
LLM_API_KEY = os.getenv("DEEPSEEK_API_KEY") or os.getenv("DASHSCOPE_API_KEY")
LLM_BASE_URL = (
    os.getenv("DEEPSEEK_BASE_URL")
    or os.getenv("DASHSCOPE_BASE_URL")
    or "https://api.deepseek.com"
)
LLM_MODEL = (
    os.getenv("DEEPSEEK_MODEL") or os.getenv("DASHSCOPE_MODEL") or "deepseek-chat"
)
