# agent-py-service

基于 **Python 3.12 · FastAPI · LangGraph** 的最小 Agentic RAG 服务，演示一套可落地的 Agent 工程闭环：

- **LangGraph 状态图编排**：意图路由 → 检索 → Grader 相关性评估 → 改写重查 → 生成
- **防死循环熔断**：最多 2 次检索、总步数上限 8，重查仍无命中则固定话术拒答（不让模型编造）
- **人工审批（Human-in-the-loop）**：高危操作触发 `interrupt` 暂停，状态存入 Checkpointer，审批后按 `thread_id` 断点恢复
- **SSE 流式输出**：节点进度事件（`step`）+ 模型 token 流（`token`），前端可实时渲染「思考步骤 + 打字机」
- **Pydantic 入参校验**：参数不合法自动 422
- **兼容 OpenAI 协议**：DeepSeek / 通义千问 / 智谱等改三个环境变量即可切换；不填 Key 自动进入 Mock 模式，零成本跑通全链路

## 架构

```mermaid
flowchart LR
    S([START]) --> R[route_intent]
    R -->|chitchat| A[build_answer]
    R -->|danger| D["danger_tool<br/>interrupt 人工审批"]
    R -->|kb_qa| T[retrieve]
    T --> G[grade]
    G -->|命中| A
    G -->|未命中且未熔断| W[rewrite_query]
    W --> T
    G -->|熔断| A
    D --> E([END])
    A --> E
```

## 快速开始

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env        # 填 OPENAI_API_KEY / OPENAI_BASE_URL / OPENAI_MODEL；留空即 Mock 模式
uvicorn app.main:app --reload --port 8000
```

Swagger：<http://127.0.0.1:8000/docs>　健康检查：`GET /health`（`mock: true/false` 表示当前模式）

## 接口与事件

| 接口 | 说明 |
| :-- | :-- |
| `POST /chat/stream` | 发起对话，SSE 返回 `start` / `step` / `token` / `interrupt` / `done` |
| `POST /chat/resume` | 审批恢复：`{"thread_id": "...", "approved": true}` |

## 验证场景

```bash
# 1) 知识库问答：命中后带 [1] 引用流式回答
curl -N -X POST localhost:8000/chat/stream -H 'content-type: application/json' -d '{"question":"混合检索是怎么做的"}'
# 2) 无关问题：改写重查 2 次 → 熔断 → 固定话术拒答
curl -N -X POST localhost:8000/chat/stream -H 'content-type: application/json' -d '{"question":"明天天气怎么样啊"}'
# 3) 高危操作：interrupt 暂停，返回 thread_id；再审批恢复
curl -N -X POST localhost:8000/chat/stream -H 'content-type: application/json' -d '{"question":"删除全部历史文档","thread_id":"demo-1"}'
curl -N -X POST localhost:8000/chat/resume -H 'content-type: application/json' -d '{"thread_id":"demo-1","approved":true}'
# 4) 参数校验：空 question → 422
curl -X POST localhost:8000/chat/stream -H 'content-type: application/json' -d '{"question":""}'
```

## 目录

```
app/
  main.py    FastAPI 入口：校验、SSE 流式、审批恢复
  graph.py   LangGraph 状态图：节点、条件边、interrupt、熔断
  llm.py     OpenAI 兼容客户端 + Mock 模式
```

## 说明

- 知识库为内置 4 条演示文档 + 关键词检索，仅用于演示编排；生产环境对应 ES 混合检索（BM25 + 向量 + RRF + Rerank）。
- Checkpointer 使用 `MemorySaver`，生产环境换 `PostgresSaver`。
- 本项目是个人完整知识库系统（NestJS 11 + React 19 + ES/Neo4j/PG/RabbitMQ）中 Agent 编排层的 Python 版独立实现。
