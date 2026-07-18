# =============================================================================
# 项目配置中心 — 所有敏感信息从这里统一读取
# 优先级：.env 文件 > 系统环境变量 > 默认值
# =============================================================================

import os
from pathlib import Path
from dotenv import load_dotenv

# 加载项目根目录下的 .env 文件
BASE_DIR = Path(__file__).parent
env_file = BASE_DIR / ".env"
if env_file.exists():
    load_dotenv(env_file)
else:
    # 如果 .env 不存在，尝试从系统环境变量读取
    load_dotenv()

# ── LLM 配置（DeepSeek） ──────────────────────────────────────
DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY", "")
DEEPSEEK_BASE_URL = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
MODEL_NAME = os.getenv("MODEL_NAME", "deepseek-chat")

# ── 嵌入模型 ──────────────────────────────────────────────────
EMBEDDING_MODEL_NAME = os.getenv(
    "EMBEDDING_MODEL_NAME", "shibing624/text2vec-base-chinese"
)

# ── 知识库路径 ────────────────────────────────────────────────
KNOWLEDGE_DIR = BASE_DIR / "knowledge_docs"
CHROMA_DB_DIR = BASE_DIR / "chroma_db"

# ── 文本分块参数 ──────────────────────────────────────────────
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "500"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "100"))
TOP_K_RETRIEVAL = int(os.getenv("TOP_K_RETRIEVAL", "5"))

# ── 运行时校验 ────────────────────────────────────────────────
if not DEEPSEEK_API_KEY:
    raise RuntimeError(
        "未找到 DEEPSEEK_API_KEY！请检查：\n"
        "  1. 在项目根目录创建 .env 文件，写入 DEEPSEEK_API_KEY=你的密钥\n"
        "  2. 或在系统环境变量中设置 DEEPSEEK_API_KEY"
    )
