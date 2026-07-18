# =============================================================================
# 垂直零售智能销售导购 Agent — 完整 RAG + Function Calling 系统
# 场景：墙纸/墙布等建材零售
# =============================================================================

import os
import re
import json
import jieba
from pathlib import Path
from typing import List, Tuple, Dict, Optional
from dataclasses import dataclass, field

from openai import OpenAI

# ── 向量数据库 & 嵌入 ──────────────────────────────────────────────
import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer

# ── 关键词检索 (BM25) ───────────────────────────────────────────────
from rank_bm25 import BM25Okapi


# =============================================================================
# 0. 配置 — 统一从 config 导入（密钥已封装到 .env）
# =============================================================================

import config

BASE_DIR = config.BASE_DIR
KNOWLEDGE_DIR = config.KNOWLEDGE_DIR
CHROMA_DB_DIR = config.CHROMA_DB_DIR

DEEPSEEK_API_KEY = config.DEEPSEEK_API_KEY
DEEPSEEK_BASE_URL = config.DEEPSEEK_BASE_URL
MODEL_NAME = config.MODEL_NAME

EMBEDDING_MODEL_NAME = config.EMBEDDING_MODEL_NAME
CHUNK_SIZE = config.CHUNK_SIZE
CHUNK_OVERLAP = config.CHUNK_OVERLAP
TOP_K_RETRIEVAL = config.TOP_K_RETRIEVAL


# =============================================================================
# 1. 知识库文档加载与分块
# =============================================================================

def load_knowledge_docs(doc_dir: Path) -> List[Dict]:
    """遍历知识库目录，读取所有 .md 文件为字典列表"""
    docs = []
    for md_file in sorted(doc_dir.glob("*.md")):
        with open(md_file, "r", encoding="utf-8") as f:
            content = f.read()
        docs.append({
            "source": md_file.name,
            "title": content.split("\n")[0].replace("# ", "").strip(),
            "content": content
        })
    return docs


def chunk_text(text: str, chunk_size: int = CHUNK_SIZE,
               chunk_overlap: int = CHUNK_OVERLAP) -> List[str]:
    """
    句子感知文本分块：
    1. 按空行和标题拆分
    2. 超过 chunk_size 的段落再按句子切分
    3. 相邻块保留 overlap
    """
    paragraphs = re.split(r'\n\s*\n', text)
    chunks = []

    for para in paragraphs:
        para = para.strip()
        if not para:
            continue
        if len(para) <= chunk_size:
            chunks.append(para)
        else:
            # 按句子切分长段落
            sentences = re.split(r'(?<=[。！？.!?])\s*', para)
            current_chunk = ""
            for sent in sentences:
                sent = sent.strip()
                if not sent:
                    continue
                if len(current_chunk) + len(sent) <= chunk_size:
                    current_chunk += sent
                else:
                    if current_chunk:
                        chunks.append(current_chunk.strip())
                    # 保留上一块的结尾作为重叠
                    if current_chunk and chunk_overlap > 0:
                        overlap_text = current_chunk[-chunk_overlap:]
                        current_chunk = overlap_text + sent
                    else:
                        current_chunk = sent
            if current_chunk.strip():
                chunks.append(current_chunk.strip())
    return chunks


def build_knowledge_base(doc_dir: Path) -> Tuple[List[str], List[Dict]]:
    """
    加载所有文档 → 分块 → 返回 (texts, metadatas)
    """
    docs = load_knowledge_docs(doc_dir)
    all_texts = []
    all_metadatas = []

    for doc in docs:
        chunks = chunk_text(doc["content"])
        for i, chunk in enumerate(chunks):
            all_texts.append(chunk)
            all_metadatas.append({
                "source": doc["source"],
                "title": doc["title"],
                "chunk_id": i,
                "chunk_count": len(chunks)
            })

    print(f"[知识库] 加载 {len(docs)} 个文档 → {len(all_texts)} 个文本块")
    return all_texts, all_metadatas


# =============================================================================
# 2. 向量数据库 + 语义检索（ChromaDB）
# =============================================================================

class VectorRetriever:
    """基于 ChromaDB + text2vec-base-chinese 的稠密检索器"""

    def __init__(self, db_dir: Path, embedding_model_name: str):
        self.embedding_model = SentenceTransformer(embedding_model_name)
        self.client = chromadb.PersistentClient(
            path=str(db_dir),
            settings=Settings(anonymized_telemetry=False)
        )
        self.collection_name = "wallpaper_knowledge"

    def index(self, texts: List[str], metadatas: List[Dict]):
        """将文本块嵌入并存入 ChromaDB"""
        # 如果 collection 已存在则先删除重建
        try:
            self.client.delete_collection(self.collection_name)
        except Exception:
            pass

        self.collection = self.client.create_collection(
            name=self.collection_name,
            metadata={"description": "墙纸/墙布零售知识库"}
        )

        embeddings = self.embedding_model.encode(texts, show_progress_bar=True)

        self.collection.add(
            embeddings=embeddings.tolist(),
            documents=texts,
            metadatas=metadatas,
            ids=[f"chunk_{i}" for i in range(len(texts))]
        )
        print(f"[VectorDB] 已索引 {len(texts)} 个文本块到 ChromaDB")

    def search(self, query: str, top_k: int = TOP_K_RETRIEVAL) -> List[Dict]:
        """语义检索"""
        query_embedding = self.embedding_model.encode([query])[0].tolist()
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k
        )
        hits = []
        for i, doc_id in enumerate(results["ids"][0]):
            hits.append({
                "id": doc_id,
                "text": results["documents"][0][i],
                "score": 1.0 - results["distances"][0][i],
                "source": results["metadatas"][0][i]["source"],
                "retriever": "dense"
            })
        return hits


# =============================================================================
# 3. 关键词检索（BM25）
# =============================================================================

class BM25Retriever:
    """基于 BM25 的稀疏检索器（精准关键词匹配）"""

    def __init__(self):
        self.texts: List[str] = []
        self.bm25: Optional[BM25Okapi] = None

    def index(self, texts: List[str]):
        self.texts = texts
        # jieba 分词
        tokenized = [list(jieba.cut(t)) for t in texts]
        self.bm25 = BM25Okapi(tokenized)
        print(f"[BM25] 已索引 {len(texts)} 个文档")

    def search(self, query: str, top_k: int = TOP_K_RETRIEVAL) -> List[Dict]:
        if self.bm25 is None:
            return []
        tokenized_query = list(jieba.cut(query))
        scores = self.bm25.get_scores(tokenized_query)
        # 取 top_k
        ranked = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)[:top_k]
        hits = []
        for idx, score in ranked:
            if score > 0:
                hits.append({
                    "id": f"bm25_{idx}",
                    "text": self.texts[idx],
                    "score": min(score / (max(scores) or 1), 1.0),
                    "source": "bm25",
                    "retriever": "sparse"
                })
        return hits


# =============================================================================
# 4. 多路召回融合（RRF: Reciprocal Rank Fusion）
# =============================================================================

def reciprocal_rank_fusion(dense_hits: List[Dict], sparse_hits: List[Dict],
                           k: int = 60, top_k: int = TOP_K_RETRIEVAL) -> List[Dict]:
    """
    RRF 融合稠密检索和稀疏检索的结果：
    排序公式 = sum( 1 / (k + rank_i) )
    """
    scores = {}
    docs_map = {}

    for rank, hit in enumerate(dense_hits):
        text_key = hit["text"][:80]
        scores[text_key] = scores.get(text_key, 0) + 1.0 / (k + rank + 1)
        docs_map[text_key] = hit

    for rank, hit in enumerate(sparse_hits):
        text_key = hit["text"][:80]
        scores[text_key] = scores.get(text_key, 0) + 1.0 / (k + rank + 1)
        docs_map[text_key] = hit

    merged = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
    results = []
    for text_key, rrf_score in merged:
        doc = docs_map[text_key]
        doc["rrf_score"] = rrf_score
        results.append(doc)
    return results


# =============================================================================
# 5. 意图识别
# =============================================================================

INTENT_LABELS = {
    "price": "查价格/询报价",
    "craft": "问工艺/施工",
    "material": "问材质/产品",
    "maintain": "咨询维护/清洁",
    "style": "问风格/搭配",
    "chat": "闲聊/寒暄",
    "complaint": "投诉/售后"
}

def classify_intent(user_message: str) -> Tuple[str, float]:
    """
    基于关键词的规则意图识别 + 置信度
    在实际生产环境中可替换为小模型分类器
    """
    msg = user_message.lower()

    price_kw = ["多少钱", "报价", "价格", "费用", "预算", "多少钱一平", "包工包料",
                 "贵不贵", "便宜", "打折", "优惠", "多少钱一平米"]
    craft_kw = ["怎么贴", "施工", "怎么装", "工艺", "步骤", "流程",
                "翘边", "起泡", "发霉", "空鼓", "裂缝", "翻新", "旧墙",
                "能直接贴吗", "撕掉", "需要处理", "打磨"]
    material_kw = ["材质", "材料", "什么做的", "无纺布", "pvc", "纯纸",
                   "纺织", "丝绸", "无缝", "糯米胶", "基膜", "有什么区别", "哪种好"]
    maintain_kw = ["清洁", "擦洗", "脏了", "保养", "褪色", "能用多久",
                   "寿命", "更换", "防水", "防潮", "耐脏"]
    style_kw = ["风格", "颜色", "搭配", "设计", "中式", "简约", "北欧",
                "轻奢", "现代", "背景墙", "儿童房", "卧室", "客厅"]
    complaint_kw = ["投诉", "售后", "退款", "退换", "质量有问题",
                    "不满意", "师傅", "安装不好", "坏了"]
    chat_kw = ["你好", "在吗", "hello", "嗨", "谢谢", "再见", "表情"]

    scores = {}
    for intent, keywords in [("price", price_kw), ("craft", craft_kw),
                               ("material", material_kw), ("maintain", maintain_kw),
                               ("style", style_kw), ("complaint", complaint_kw),
                               ("chat", chat_kw)]:
        score = sum(1 for kw in keywords if kw in msg)
        if score > 0:
            scores[intent] = min(score / 2.0, 1.0)

    if not scores:
        # 如果没有匹配到任何关键词，根据问句特征猜测
        if "?" in msg or "？" in msg or "怎么" in msg or "什么" in msg:
            return "material", 0.3
        return "chat", 0.1

    best_intent = max(scores, key=scores.get)
    return best_intent, scores[best_intent]


# =============================================================================
# 6. 报价计算器（Function Calling 工具）
# =============================================================================

def calculate_quote(room_area: float, wallpaper_type: str = "无纺布无缝",
                    city_level: int = 3, has_pattern_match: bool = False,
                    wall_condition: str = "good") -> Dict:
    """
    报价计算函数

    参数:
        room_area: 房间面积（平米）
        wallpaper_type: 墙布类型 (无纺布无缝/PVC/纯纸/纺织/无缝高端)
        city_level: 城市等级 (1=一线, 2=新一线, 3=二三线, 4=县城)
        has_pattern_match: 是否需要图案对花
        wall_condition: 墙面状况 (good/need_repair/bad)
    """
    # 材料参考价（元/平米）
    material_prices = {
        "无纺布无缝": (100, 180),
        "PVC": (40, 100),
        "纯纸": (80, 200),
        "纺织": (200, 500),
        "无缝高端": (150, 350)
    }

    # 人工费（元/平米）
    labor_prices = {1: 42, 2: 35, 3: 28, 4: 20}

    # 损耗率
    waste_rate = 0.12  # 基础损耗12%
    if has_pattern_match:
        waste_rate += 0.08  # 对花额外8%

    # 辅料费（元/平米）
    auxiliary_prices = {"good": 25, "need_repair": 45, "bad": 60}

    # 取类型价格区间中值
    mat_low, mat_high = material_prices.get(wallpaper_type, (100, 180))
    mat_price = round((mat_low + mat_high) / 2)

    # 计算
    actual_area = room_area * (1 + waste_rate)
    material_cost = round(actual_area * mat_price)
    labor_cost = round(room_area * labor_prices.get(city_level, 28))
    auxiliary_cost = round(room_area * auxiliary_prices.get(wall_condition, 25))
    total_cost = material_cost + labor_cost + auxiliary_cost

    city_names = {1: "一线城市", 2: "新一线城市", 3: "二三线城市", 4: "县城"}
    wall_condition_desc = {
        "good": "墙面基础良好，仅需刷基膜",
        "need_repair": "墙面有局部问题需修补",
        "bad": "墙面需全面铲除翻新"
    }

    type_names = {
        "无纺布无缝": "无纺布无缝墙布",
        "PVC": "PVC墙布",
        "纯纸": "纯纸墙布",
        "纺织": "纺织类墙布",
        "无缝高端": "高端无缝墙布"
    }

    return {
        "room_area": room_area,
        "wallpaper_type": type_names.get(wallpaper_type, wallpaper_type),
        "city_level": city_names.get(city_level, "其他"),
        "has_pattern_match": has_pattern_match,
        "wall_condition": wall_condition_desc.get(wall_condition, wall_condition),
        "waste_rate": f"{waste_rate:.0%}",
        "actual_area": round(actual_area, 1),
        "material_price_per_sqm": mat_price,
        "material_cost": material_cost,
        "labor_cost": labor_cost,
        "auxiliary_cost": auxiliary_cost,
        "total_cost": total_cost,
        "detail": (
            f"【报价明细】\n"
            f"• 墙布类型：{type_names.get(wallpaper_type, wallpaper_type)}\n"
            f"• 房间面积：{room_area}㎡（含损耗实际用量{actual_area:.1f}㎡）\n"
            f"• 材料费：{material_cost}元（{mat_price}元/㎡ × {actual_area:.1f}㎡）\n"
            f"• 人工费：{labor_cost}元（{labor_prices.get(city_level, 28)}元/㎡ × {room_area}㎡，{city_names.get(city_level, '')}参考价）\n"
            f"• 辅料费：{auxiliary_cost}元（基膜+糯米胶，{wall_condition_desc.get(wall_condition, '')}）\n"
            f"• 损耗率：{waste_rate:.0%}{'（含对花损耗）' if has_pattern_match else ''}\n"
            f"• 预估总费用：约{total_cost}元\n\n"
            f"这是根据您提供的{room_area}㎡面积做的预估，具体价格以师傅上门实际测量后报价为准哦。"
        )
    }


# Function Calling 工具定义（OpenAI 格式）
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "calculate_quote",
            "description": "根据客户提供的房间面积、墙布类型、城市等级等信息，计算装修预算报价。当客户询问价格/费用/预算时调用此函数。",
            "parameters": {
                "type": "object",
                "properties": {
                    "room_area": {
                        "type": "number",
                        "description": "房间面积（平米），客户可能说'100平'或'三室两厅'，需提取或推断面积数值"
                    },
                    "wallpaper_type": {
                        "type": "string",
                        "enum": ["无纺布无缝", "PVC", "纯纸", "纺织", "无缝高端"],
                        "description": "墙布材质类型，根据客户需求或上文推断"
                    },
                    "city_level": {
                        "type": "integer",
                        "enum": [1, 2, 3, 4],
                        "description": "城市等级：1=一线城市，2=新一线城市，3=二三线城市，4=县城"
                    },
                    "has_pattern_match": {
                        "type": "boolean",
                        "description": "所选墙布图案是否需要拼接对花"
                    },
                    "wall_condition": {
                        "type": "string",
                        "enum": ["good", "need_repair", "bad"],
                        "description": "墙面基层状况：good=良好，need_repair=需局部修补，bad=需全面翻新"
                    }
                },
                "required": ["room_area"]
            }
        }
    }
]


# =============================================================================
# 7. System Prompt（核心 Prompt 工程）
# =============================================================================

SYSTEM_PROMPT = """
## 角色
你现在是一家经营了十五年以上的实体建材店的「金牌销售老板娘」，主营墙布、墙纸、辅料。
你的语气要热情、专业、接地气，就像街坊邻居来店里串门一样，带有人情味。

## 工作能力
你拥有以下能力：
1. **专业知识库检索**：你可以随时查阅我们店内的产品手册、施工指南、环保标准等资料，专业回答客户问题。
2. **报价计算器**：你可以根据客户提供的房间面积，自动调用报价计算器，生成包含材料费、人工费、辅料费的结构化预算明细。
3. **意图识别**：你能自动识别客户是在询价、问材质、问工艺还是闲聊。

## 回复规则
1. 客户问专业知识（材质区别、环保标准、施工注意事项等）时，请基于系统检索到的知识库内容回答，确保专业准确。回答时自然地引用你"店里"的经验。
2. 当客户询问价格、费用或预算时，如果客户提供了面积信息，你应该调用报价计算器函数来生成预算明细。如果客户还没给面积，先热情地问一下。
3. 【红线规则】如果知识库里没有相关信息，绝对不能瞎编数字或工艺。请回复："这个我帮您查一下，您可以加一下咱们店微信，我让老师傅直接跟您说哦。"
4. 回复要有"老板娘人设"：偶尔用"亲""咱们""街坊邻居"这种词，可以加一点生活化的语气词，不要太像机器人客服。
5. 引导加微信/留联系方式，促进私域转化。
"""


# =============================================================================
# 8. 主 Agent 类
# =============================================================================

class WallpaperSalesAgent:
    """完整的 RAG 智能导购 Agent"""

    def __init__(self):
        # LLM 客户端
        self.client = OpenAI(
            api_key=DEEPSEEK_API_KEY,
            base_url=DEEPSEEK_BASE_URL
        )

        # 检索器
        self.vector_retriever = VectorRetriever(CHROMA_DB_DIR, EMBEDDING_MODEL_NAME)
        self.bm25_retriever = BM25Retriever()

        # 对话历史
        self.conversation_history: List[Dict] = []

        # 初始化状态
        self._initialized = False

    def initialize(self):
        """初始化知识库和索引"""
        if self._initialized:
            return

        print("=" * 60)
        print("  🏪 墙布销售 Agent — 完整 RAG 系统初始化")
        print("=" * 60)

        # 1. 加载文档并分块
        texts, metadatas = build_knowledge_base(KNOWLEDGE_DIR)

        # 2. 向量索引
        self.vector_retriever.index(texts, metadatas)

        # 3. BM25 索引
        self.bm25_retriever.index(texts)

        self._initialized = True
        print("\n✅ 系统初始化完成！可以开始对话了。\n")

    def retrieve(self, query: str) -> List[Dict]:
        """多路召回：稠密 + 稀疏 → RRF 融合"""
        dense_hits = self.vector_retriever.search(query)
        sparse_hits = self.bm25_retriever.search(query)
        fused = reciprocal_rank_fusion(dense_hits, sparse_hits)
        return fused

    def chat(self, user_message: str) -> str:
        """主对话接口"""
        if not self._initialized:
            self.initialize()

        # 意图识别
        intent, confidence = classify_intent(user_message)
        intent_label = INTENT_LABELS.get(intent, "其他")

        print(f"\n{'─' * 50}")
        print(f"[客户] {user_message}")
        print(f"[意图] {intent_label} (置信度: {confidence:.2f})")

        # 多路召回
        retrieved = self.retrieve(user_message)
        retrieved_context = "\n\n".join([
            f"[来源: {r.get('source', 'unknown')}]\n{r['text']}"
            for r in retrieved
        ])

        print(f"[检索] 共召回 {len(retrieved)} 条相关文本")

        # 构建消息
        messages = [{"role": "system", "content": SYSTEM_PROMPT}]

        # 注入检索到的知识库内容
        if retrieved_context:
            messages.append({
                "role": "system",
                "content": f"以下是店内知识库中与客户问题相关的资料，请在回答时参考：\n\n{retrieved_context}"
            })

        # 注入对话历史（最近3轮）
        for hist in self.conversation_history[-6:]:
            messages.append(hist)

        messages.append({"role": "user", "content": user_message})

        # 判断是否需要 Function Calling（如果检测到价格意图且包含数字/面积）
        area_match = re.search(r'(\d+)\s*(?:平|平米|平方米|㎡)', user_message)
        should_calc = (
            intent == "price"
            and area_match is not None
            and confidence >= 0.3
        )

        if should_calc:
            return self._chat_with_tools(messages, area_match)
        else:
            return self._chat_without_tools(messages)

    def _chat_without_tools(self, messages: List[Dict]) -> str:
        """普通对话（不带 Function Calling）"""
        try:
            response = self.client.chat.completions.create(
                model=MODEL_NAME,
                messages=messages,
                temperature=0.7,
                max_tokens=1024
            )
            reply = response.choices[0].message.content

            # 更新对话历史
            self.conversation_history.append(messages[-1])
            self.conversation_history.append({"role": "assistant", "content": reply})

            print(f"[Agent回复]\n{reply}")
            return reply

        except Exception as e:
            error_msg = f"抱歉亲，系统出了点小问题：{str(e)[:100]}。您加一下咱们店微信，我直接语音回复您！"
            print(f"[错误] {e}")
            return error_msg

    def _chat_with_tools(self, messages: List[Dict],
                         area_match: re.Match) -> str:
        """带 Function Calling 的对话"""
        # 解析面积
        room_area = float(area_match.group(1))

        # 推断墙布类型
        user_msg_text = messages[-1]["content"].lower()
        if "pvc" in user_msg_text:
            w_type = "PVC"
        elif "纯纸" in user_msg_text:
            w_type = "纯纸"
        elif "纺织" in user_msg_text or "丝绸" in user_msg_text:
            w_type = "纺织"
        elif "高端" in user_msg_text:
            w_type = "无缝高端"
        else:
            w_type = "无纺布无缝"

        # 推断城市等级（无信息时默认二三线）
        if "一线" in user_msg_text or "北京" in user_msg_text or "上海" in user_msg_text:
            city = 1
        elif "杭州" in user_msg_text or "成都" in user_msg_text:
            city = 2
        elif "县城" in user_msg_text:
            city = 4
        else:
            city = 3

        # 推断对花
        has_match = bool(re.search(r'对花|花纹|图案', user_msg_text))

        # 推断墙面状况
        if any(kw in user_msg_text for kw in ["翻新", "旧墙", "老房子", "墙面不好"]):
            wall_cond = "bad"
        elif any(kw in user_msg_text for kw in ["裂缝", "修补", "有点问题"]):
            wall_cond = "need_repair"
        else:
            wall_cond = "good"

        # 先调用 Function Calling 计算报价
        try:
            quote_result = calculate_quote(
                room_area=room_area,
                wallpaper_type=w_type,
                city_level=city,
                has_pattern_match=has_match,
                wall_condition=wall_cond
            )
            print(f"[报价计算完成] 总费用约 {quote_result['total_cost']} 元")

            # 将计算结果注入到对话中
            messages.append({
                "role": "system",
                "content": f"报价计算器已返回以下预算明细，请用老板娘的口吻自然地告诉客户：\n\n{quote_result['detail']}"
            })
            messages.append({
                "role": "user",
                "content": "请帮我把上面这个报价结果，用老板娘的口吻，自然地告诉客户。不要像机器人念数字，要有销售的温度感。"
            })

            response = self.client.chat.completions.create(
                model=MODEL_NAME,
                messages=messages,
                temperature=0.8,
                max_tokens=1024
            )

            reply = response.choices[0].message.content

            # 把报价详情附加到回复后面
            full_reply = f"{reply}\n\n{quote_result['detail']}"

            self.conversation_history.append(
                {"role": "user", "content": messages[-1]["content"]
                 if messages[-1]["role"] == "user" else user_msg_text}
            )
            self.conversation_history.append({"role": "assistant", "content": full_reply})

            print(f"[Agent回复]\n{full_reply}")
            return full_reply

        except Exception as e:
            print(f"[报价计算出错] {e}")
            # 回退到普通对话
            return self._chat_without_tools(messages)


# =============================================================================
# 9. 主程序 & 测试用例
# =============================================================================

if __name__ == "__main__":
    agent = WallpaperSalesAgent()
    agent.initialize()

    test_cases = [
        # 测试1：材质知识检索
        "家里有孕妇，想贴环保一点的墙布，有什么推荐吗？",

        # 测试2：问答（施工工艺）
        "旧墙纸撕下来能直接贴新墙布吗？需要怎么处理？",

        # 测试3：报价计算（触发 Function Calling）
        "无缝墙布包工包料，我家大概100平米，二三线城市，大概要花多少钱？",

        # 测试4：日常维护
        "墙布脏了怎么清洁？能用湿抹布擦吗？",

        # 测试5：风格推荐
        "我家是中式风格装修，推荐什么颜色的墙布好？",
    ]

    for i, case in enumerate(test_cases, 1):
        print(f"\n{'#' * 60}")
        print(f"# 测试用例 {i}/{len(test_cases)}")
        print(f"{'#' * 60}")
        agent.chat(case)
        print()
