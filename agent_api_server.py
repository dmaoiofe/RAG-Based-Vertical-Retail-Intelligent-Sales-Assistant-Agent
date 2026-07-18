# =============================================================================
# 墙布销售 Agent — FastAPI 后端服务
# 支持：Web 聊天 UI、微信小程序、企业微信 三种前端接入
# =============================================================================

import json
import re
from pathlib import Path
from typing import Optional
from datetime import datetime

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, StreamingResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import uvicorn

# 导入 RAG Agent 核心逻辑
import sys
sys.path.insert(0, str(Path(__file__).parent))
from wallpaper_agent_full import (
    WallpaperSalesAgent, classify_intent, calculate_quote,
    KNOWLEDGE_DIR, CHROMA_DB_DIR, EMBEDDING_MODEL_NAME,
    INTENT_LABELS, TOOLS
)

# =============================================================================
# FastAPI 应用
# =============================================================================

app = FastAPI(title="墙布销售导购 Agent API", version="2.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# 单例 Agent（延迟初始化）
agent: Optional[WallpaperSalesAgent] = None


def get_agent() -> WallpaperSalesAgent:
    global agent
    if agent is None:
        agent = WallpaperSalesAgent()
        agent.initialize()
    return agent


# =============================================================================
# 数据模型
# =============================================================================

class ChatRequest(BaseModel):
    message: str
    session_id: str = "default"
    include_quote_detail: bool = True


class ChatResponse(BaseModel):
    reply: str
    intent: str
    intent_label: str
    confidence: float
    quote: Optional[dict] = None
    retrieved_count: int


class QuoteRequest(BaseModel):
    room_area: float
    wallpaper_type: str = "无纺布无缝"
    city_level: int = 3
    has_pattern_match: bool = False
    wall_condition: str = "good"


# =============================================================================
# API 路由
# =============================================================================

@app.get("/")
async def root():
    return {"service": "墙布销售导购 Agent", "version": "2.0", "status": "running"}


@app.post("/api/chat", response_model=ChatResponse)
async def chat(req: ChatRequest):
    """
    核心对话接口 — 供 Web 前端 / 微信小程序 调用

    功能：意图识别 → 知识检索 → （可选）Function Calling 报价 → 自然语言回复
    """
    ag = get_agent()
    user_msg = req.message.strip()
    if not user_msg:
        return ChatResponse(
            reply="亲，想问什么尽管说，咱们店里啥墙布都有！",
            intent="chat", intent_label="闲聊", confidence=0.0,
            retrieved_count=0
        )

    # 1. 意图识别
    intent, confidence = classify_intent(user_msg)
    intent_label = INTENT_LABELS.get(intent, "其他")

    # 2. 多路检索
    retrieved = ag.retrieve(user_msg)
    retrieved_context = "\n\n".join([
        f"[来源: {r.get('source', 'unknown')}]\n{r['text']}"
        for r in retrieved
    ])

    # 3. 判断是否需要 Function Calling（报价计算）
    area_match = re.search(r'(\d+)\s*(?:平|平米|平方米|㎡)', user_msg)
    quote_result = None

    if intent == "price" and area_match and confidence >= 0.3:
        # 解析参数
        room_area = float(area_match.group(1))

        # 推断墙布类型
        msg_lower = user_msg.lower()
        if "pvc" in msg_lower:
            w_type = "PVC"
        elif "纯纸" in msg_lower:
            w_type = "纯纸"
        elif "纺织" in msg_lower or "丝绸" in msg_lower:
            w_type = "纺织"
        elif "高端" in msg_lower:
            w_type = "无缝高端"
        else:
            w_type = "无纺布无缝"

        # 推断城市等级
        if any(k in msg_lower for k in ["一线", "北京", "上海", "深圳", "广州"]):
            city = 1
        elif any(k in msg_lower for k in ["杭州", "成都", "武汉", "南京"]):
            city = 2
        elif "县城" in msg_lower:
            city = 4
        else:
            city = 3

        has_match = bool(re.search(r'对花|花纹|图案', user_msg))

        if any(k in user_msg for k in ["翻新", "旧墙", "老房子", "墙面不好"]):
            wall_cond = "bad"
        elif any(k in user_msg for k in ["裂缝", "修补", "有点问题"]):
            wall_cond = "need_repair"
        else:
            wall_cond = "good"

        try:
            quote_result = calculate_quote(
                room_area=room_area,
                wallpaper_type=w_type,
                city_level=city,
                has_pattern_match=has_match,
                wall_condition=wall_cond
            )
        except Exception as e:
            quote_result = {"error": str(e)}

    # 4. 调用 LLM 生成回复
    messages = [
        {"role": "system", "content": ag._agent_system_prompt() if hasattr(ag, '_agent_system_prompt') else
         """你是一家经营了十五年以上的实体建材店的金牌销售老板娘，主营墙布、墙纸。
         用热情、专业、接地气的语气回复客户，像街坊邻居聊天一样。
         基于系统提供的知识库资料回答专业问题，不知道的不要瞎编。"""
         }
    ]

    if retrieved_context:
        messages.append({
            "role": "system",
            "content": f"店内知识库相关资料：\n\n{retrieved_context}"
        })

    if quote_result and "error" not in quote_result:
        messages.append({
            "role": "system",
            "content": f"报价计算器返回结果，请用老板娘口吻自然告知：\n\n{quote_result['detail']}"
        })
        messages.append({
            "role": "user",
            "content": f"请用老板娘口吻把上面的报价结果告诉客户。客户说的是：{user_msg}"
        })
    else:
        messages.append({"role": "user", "content": user_msg})

    try:
        response = ag.client.chat.completions.create(
            model="deepseek-chat",
            messages=messages,
            temperature=0.8 if quote_result else 0.7,
            max_tokens=1024
        )
        reply = response.choices[0].message.content
    except Exception as e:
        reply = f"亲，系统忙了一小会儿，您再说一遍试试？或者加微信直接找我！"

    # 如果计算了报价，把明细附后
    if quote_result and "error" not in quote_result and req.include_quote_detail:
        reply += f"\n\n{quote_result['detail']}"

    return ChatResponse(
        reply=reply,
        intent=intent,
        intent_label=intent_label,
        confidence=round(confidence, 2),
        quote=quote_result if quote_result and "error" not in quote_result else None,
        retrieved_count=len(retrieved)
    )


@app.post("/api/quote")
async def quote(req: QuoteRequest):
    """独立的报价计算接口"""
    result = calculate_quote(
        room_area=req.room_area,
        wallpaper_type=req.wallpaper_type,
        city_level=req.city_level,
        has_pattern_match=req.has_pattern_match,
        wall_condition=req.wall_condition
    )
    return result


@app.get("/api/intents")
async def get_intents():
    """获取支持的意图类型列表"""
    return {"intents": INTENT_LABELS}


@app.get("/api/health")
async def health():
    """健康检查 — 供微信服务器验证 / 负载均衡探测"""
    return {"status": "ok", "timestamp": datetime.now().isoformat()}


# =============================================================================
# 企业微信回调验证（可选）
# =============================================================================

@app.get("/api/wecom/callback")
async def wecom_verify(msg_signature: str, timestamp: str, nonce: str, echostr: str):
    """
    企业微信 URL 验证接口
    实际部署时需接入 WXBizMsgCrypt 解密 echo
    """
    # 生产环境请按照企业微信文档实现签名校验
    # 此处仅做示例：直接返回 echostr
    return PlainTextResponse(echostr)


# =============================================================================
# 静态文件 — Web 聊天 UI
# =============================================================================

@app.get("/chat", response_class=HTMLResponse)
async def chat_ui():
    """返回 Web 聊天界面"""
    return get_chat_html()


def get_chat_html():
    return r"""
<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>墙布销售导购 — 智能客服</title>
<style>
    :root {
        --bg: #f0f2f5;
        --white: #ffffff;
        --primary: #c89b5e;
        --primary-dark: #a67c4a;
        --text: #333333;
        --text-light: #666;
        --bubble-user: #c89b5e;
        --bubble-agent: #ffffff;
        --border: #e5e5e5;
        --shadow: 0 2px 12px rgba(0,0,0,0.08);
    }

    * { margin: 0; padding: 0; box-sizing: border-box; }

    body {
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang SC", "Microsoft YaHei", sans-serif;
        background: var(--bg);
        height: 100vh;
        display: flex;
        justify-content: center;
        align-items: center;
    }

    .chat-container {
        width: 420px;
        height: 720px;
        max-height: 95vh;
        background: var(--bg);
        border-radius: 16px;
        box-shadow: var(--shadow);
        display: flex;
        flex-direction: column;
        overflow: hidden;
    }

    /* 顶部导航栏 */
    .chat-header {
        background: linear-gradient(135deg, #c89b5e, #d4a76a);
        color: white;
        padding: 16px 20px;
        display: flex;
        align-items: center;
        gap: 12px;
        flex-shrink: 0;
    }
    .chat-header .avatar {
        width: 44px; height: 44px;
        border-radius: 50%;
        background: rgba(255,255,255,0.25);
        display: flex; align-items: center; justify-content: center;
        font-size: 24px;
    }
    .chat-header .info h3 { font-size: 16px; font-weight: 600; margin-bottom: 2px; }
    .chat-header .info span { font-size: 12px; opacity: 0.85; }

    /* 能力标签 */
    .capability-bar {
        background: var(--white);
        padding: 10px 16px;
        display: flex;
        gap: 8px;
        overflow-x: auto;
        flex-shrink: 0;
        border-bottom: 1px solid var(--border);
    }
    .capability-bar .tag {
        white-space: nowrap;
        padding: 4px 12px;
        border-radius: 14px;
        font-size: 12px;
        background: #fdf3e7;
        color: var(--primary-dark);
        cursor: pointer;
        transition: all 0.2s;
        border: 1px solid transparent;
    }
    .capability-bar .tag:hover {
        background: var(--primary);
        color: white;
    }

    /* 消息列表 */
    .messages {
        flex: 1;
        overflow-y: auto;
        padding: 16px;
        display: flex;
        flex-direction: column;
        gap: 12px;
        scroll-behavior: smooth;
    }
    .messages::-webkit-scrollbar { width: 4px; }
    .messages::-webkit-scrollbar-thumb { background: #ccc; border-radius: 2px; }

    /* 消息气泡 */
    .message {
        display: flex;
        gap: 10px;
        animation: fadeIn 0.3s ease;
    }
    @keyframes fadeIn { from { opacity: 0; transform: translateY(10px); } to { opacity: 1; transform: translateY(0); } }

    .message.user { flex-direction: row-reverse; }
    .message.agent { flex-direction: row; }

    .message .bubble-avatar {
        width: 36px; height: 36px;
        border-radius: 50%;
        flex-shrink: 0;
        display: flex; align-items: center; justify-content: center;
        font-size: 18px;
    }
    .message.agent .bubble-avatar { background: #fdf3e7; }
    .message.user .bubble-avatar { background: var(--primary); color: white; }

    .message .bubble {
        max-width: 75%;
        padding: 12px 16px;
        border-radius: 16px;
        font-size: 14px;
        line-height: 1.6;
        word-break: break-word;
        position: relative;
    }
    .message.agent .bubble {
        background: var(--bubble-agent);
        color: var(--text);
        border-top-left-radius: 4px;
        box-shadow: 0 1px 3px rgba(0,0,0,0.06);
    }
    .message.user .bubble {
        background: var(--bubble-user);
        color: white;
        border-top-right-radius: 4px;
    }

    /* 意图标签 */
    .intent-tag {
        display: inline-block;
        font-size: 11px;
        padding: 2px 8px;
        border-radius: 10px;
        background: #f0f0f0;
        color: #999;
        margin-bottom: 6px;
    }

    /* 报价卡片 */
    .quote-card {
        margin-top: 8px;
        background: #fdf8f3;
        border: 1px solid #e8d5ba;
        border-radius: 10px;
        padding: 12px;
        font-size: 13px;
        line-height: 1.8;
    }
    .quote-card .total {
        font-size: 18px;
        font-weight: 700;
        color: var(--primary-dark);
        margin-top: 8px;
        padding-top: 8px;
        border-top: 1px dashed #e8d5ba;
    }

    /* 输入区域 */
    .input-area {
        background: var(--white);
        padding: 12px 16px;
        display: flex;
        gap: 10px;
        align-items: flex-end;
        flex-shrink: 0;
        border-top: 1px solid var(--border);
    }
    .input-area textarea {
        flex: 1;
        border: 1px solid var(--border);
        border-radius: 20px;
        padding: 10px 16px;
        font-size: 14px;
        resize: none;
        outline: none;
        font-family: inherit;
        max-height: 100px;
        line-height: 1.4;
        transition: border-color 0.2s;
    }
    .input-area textarea:focus { border-color: var(--primary); }
    .input-area button {
        width: 40px; height: 40px;
        border-radius: 50%;
        background: var(--primary);
        color: white;
        border: none;
        cursor: pointer;
        font-size: 18px;
        flex-shrink: 0;
        transition: all 0.2s;
        display: flex; align-items: center; justify-content: center;
    }
    .input-area button:hover { background: var(--primary-dark); transform: scale(1.05); }
    .input-area button:disabled { opacity: 0.5; cursor: not-allowed; transform: none; }

    /* 欢迎消息 */
    .welcome {
        text-align: center;
        color: #999;
        font-size: 13px;
        padding: 20px;
    }

    /* 响应式 */
    @media (max-width: 440px) {
        .chat-container { width: 100%; height: 100vh; border-radius: 0; max-height: none; }
    }
</style>
</head>
<body>

<div class="chat-container">
    <!-- 头部 -->
    <div class="chat-header">
        <div class="avatar">🏪</div>
        <div class="info">
            <h3>温馨墙布 · 金牌导购</h3>
            <span>24小时在线 | 15年老店</span>
        </div>
    </div>

    <!-- 能力标签 -->
    <div class="capability-bar" id="capabilityBar">
        <span class="tag" onclick="sendQuick('墙布和墙纸有什么区别？')">🔍 材质对比</span>
        <span class="tag" onclick="sendQuick('无缝墙布包工包料，100平米大概多少钱？')">💰 在线报价</span>
        <span class="tag" onclick="sendQuick('家里有孕妇，推荐什么墙布？')">🌿 环保推荐</span>
        <span class="tag" onclick="sendQuick('墙布施工后多久能入住？')">🔧 施工指南</span>
    </div>

    <!-- 消息区 -->
    <div class="messages" id="messages">
        <div class="message agent">
            <div class="bubble-avatar">🏪</div>
            <div>
                <div class="bubble">
                    <b>欢迎光临温馨墙布！</b> 🎉<br><br>
                    我是您的专属导购 <b>张姐</b>，咱们店在本地做了 <b>15年</b>，街坊邻居都爱来。您想了解墙布的什么问题？<br><br>
                    👉 材质区别、环保、施工、预算——只要您问，我都能帮您！<br>
                    👉 告诉我房间面积，还能<b>立刻帮您算报价</b>～
                </div>
                <div class="intent-tag" style="margin-top:4px">开场问候</div>
            </div>
        </div>
    </div>

    <!-- 输入区 -->
    <div class="input-area">
        <textarea id="userInput" rows="1" placeholder="输入您的问题..."
                  onkeydown="if(event.key==='Enter'&&!event.shiftKey){event.preventDefault();sendMessage();}"></textarea>
        <button id="sendBtn" onclick="sendMessage()">➤</button>
    </div>
</div>

<script>
    // ── 配置 ──────────────────────────
    const API_BASE = '';
    let isLoading = false;
    let sessionId = 'web_' + Date.now() + '_' + Math.random().toString(36).substr(2, 8);

    const messagesEl = document.getElementById('messages');
    const inputEl = document.getElementById('userInput');
    const sendBtn = document.getElementById('sendBtn');

    // ── 自动调整输入框高度 ─────────────
    inputEl.addEventListener('input', function() {
        this.style.height = 'auto';
        this.style.height = Math.min(this.scrollHeight, 100) + 'px';
    });

    // ── 滚动到底部 ────────────────────
    function scrollToBottom() {
        messagesEl.scrollTop = messagesEl.scrollHeight;
    }

    // ── 添加消息 ──────────────────────
    function addMessage(role, content, intentLabel, quoteData) {
        const div = document.createElement('div');
        div.className = 'message ' + role;

        const avatar = role === 'user' ? '👤' : '🏪';
        const avatarBg = role === 'user' ? 'user' : 'agent';

        let intentHtml = '';
        if (intentLabel && role === 'agent') {
            intentHtml = `<div class="intent-tag">🤖 ${intentLabel}</div>`;
        }

        let quoteHtml = '';
        if (quoteData && quoteData.total_cost) {
            quoteHtml = `
            <div class="quote-card">
                <div>📋 <b>${quoteData.wallpaper_type}</b></div>
                <div>📐 房间面积：${quoteData.room_area}㎡（实际用量 ${quoteData.actual_area}㎡）</div>
                <div>🧱 材料费：¥${quoteData.material_cost}</div>
                <div>👷 人工费：¥${quoteData.labor_cost}</div>
                <div>🔧 辅料费：¥${quoteData.auxiliary_cost}</div>
                <div class="total">💰 预估总费用：约 ¥${quoteData.total_cost}</div>
                <div style="color:#999;font-size:11px;margin-top:4px;">*实际以师傅上门测量后报价为准</div>
            </div>`;
        }

        div.innerHTML = `
            <div class="bubble-avatar">${avatar}</div>
            <div>
                ${intentHtml}
                <div class="bubble">${content.replace(/\n/g, '<br>')}</div>
                ${quoteHtml}
            </div>
        `;

        messagesEl.appendChild(div);
        scrollToBottom();
    }

    // ── 显示加载状态 ──────────────────
    function setLoading(loading) {
        isLoading = loading;
        sendBtn.disabled = loading;
        sendBtn.textContent = loading ? '⏳' : '➤';
        inputEl.disabled = loading;

        if (loading) {
            const loadingDiv = document.createElement('div');
            loadingDiv.className = 'message agent';
            loadingDiv.id = 'loadingMsg';
            loadingDiv.innerHTML = `
                <div class="bubble-avatar">🏪</div>
                <div class="bubble" style="color:#999;">
                    <span class="dot-pulse">正在为您查询</span>...
                </div>
            `;
            messagesEl.appendChild(loadingDiv);
            scrollToBottom();
        } else {
            const loadingEl = document.getElementById('loadingMsg');
            if (loadingEl) loadingEl.remove();
        }
    }

    // ── 发送消息 ──────────────────────
    async function sendMessage() {
        const msg = inputEl.value.trim();
        if (!msg || isLoading) return;

        inputEl.value = '';
        inputEl.style.height = 'auto';

        addMessage('user', msg);
        setLoading(true);

        try {
            const resp = await fetch(API_BASE + '/api/chat', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ message: msg, session_id: sessionId })
            });

            if (!resp.ok) throw new Error('网络错误');

            const data = await resp.json();

            // 分离报价明细（如果 API 已经在 reply 里附带了明细内容）
            let replyText = data.reply;
            let quoteData = data.quote;
            let intentLabel = data.intent_label;

            // 如果 reply 末尾包含报价明细，截取处理
            const detailIdx = replyText.indexOf('【报价明细】');
            if (detailIdx > 0) {
                // 报价明细已在卡片中展示，这里只保留对话部分
                replyText = replyText.substring(0, detailIdx).trim();
            }

            setLoading(false);
            addMessage('agent', replyText, intentLabel, quoteData);

        } catch (err) {
            setLoading(false);
            addMessage('agent', '哎呀亲，网络不太稳定，您再说一遍呗？或者直接加咱们微信聊！', '系统提示');
        }
    }

    // ── 快捷回复 ──────────────────────
    function sendQuick(msg) {
        inputEl.value = msg;
        sendMessage();
    }

    // ── 聚焦输入框 ────────────────────
    inputEl.focus();
</script>
</body>
</html>
"""


# =============================================================================
# 启动入口
# =============================================================================

if __name__ == "__main__":
    print("=" * 55)
    print("  🏪 墙布销售导购 Agent — API 服务启动")
    print("=" * 55)
    print(f"  📡 API 接口:    http://localhost:8000")
    print(f"  💬 聊天 UI:     http://localhost:8000/chat")
    print(f"  📖 API 文档:    http://localhost:8000/docs")
    print(f"  🔍 健康检查:    http://localhost:8000/api/health")
    print("=" * 55)

    uvicorn.run(app, host="0.0.0.0", port=8000)
