"""LangGraph 编排：意图路由 → 检索 → Grader 评估 → 改写重查(≤2次) → 生成；
高危工具走 interrupt 人工审批，Checkpointer 断点恢复。

TS 对照：State(TypedDict) ≈ 共享状态对象；Node ≈ 纯函数；条件边 ≈ 路由函数。
"""
import re
from typing import Any, Dict, List, Optional, TypedDict

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from . import llm

MAX_RETRIEVE = 2  # 最多检索 2 次，防死循环
MAX_STEPS = 8  # 总步数熔断

# ---- 假知识库（实战里换成 ES 混合检索 / pgvector） ----
KB = [
    {"id": "d1", "text": "混合检索：BM25 关键词召回与 1024 维向量召回并行，RRF 融合后再 Rerank 精排，按 0.4 阈值截断。"},
    {"id": "d2", "text": "权限隔离：在 ES filter 与 Cypher 层前置注入用户/团队可见性过滤，权限调整无需重算向量。"},
    {"id": "d3", "text": "上下文管理：Redis 保留近 20 条对话原文，超 12 轮自动摘要压缩，故障时回源 PG。"},
    {"id": "d4", "text": "文档解析：MinerU 解析复杂表格/公式 PDF，经 RabbitMQ 三条队列异步解耦全文、向量与图谱入库。"},
]
SYNONYMS = {"检索": "混合检索 召回", "权限": "权限隔离 可见性", "上下文": "上下文管理 摘要", "解析": "文档解析 MinerU"}

DANGEROUS = ("删除", "清空", "导出全部")


class AgentState(TypedDict, total=False):
    question: str
    intent: str  # chitchat | kb_qa | danger
    query: str
    docs: List[Dict[str, str]]
    relevant: bool
    retrieve_count: int
    steps: int
    approved: Optional[bool]
    answer_messages: List[Dict[str, str]]
    mock_text: str
    canned: bool


STOP = {"怎么", "是怎", "么做", "做的", "么处", "处理", "理的", "怎样", "如何", "什么", "么样", "样啊", "的吗", "是什", "么是"}


def _tokens(s: str) -> List[str]:
    """中文按 2 字滑窗(bigram)切，英文/数字按词；无需分词库即可做粗粒度关键词匹配。"""
    out: List[str] = []
    for w in re.findall(r"[\u4e00-\u9fa5]+|[A-Za-z0-9]+", s):
        if re.match(r"[\u4e00-\u9fa5]", w):
            out += [w[i : i + 2] for i in range(len(w) - 1) if w[i : i + 2] not in STOP]
        else:
            out.append(w.lower())
    return out


# ---------------- Nodes ----------------
async def route_intent(state: AgentState) -> Dict[str, Any]:
    q = state["question"]
    intent = ""
    if not llm.MOCK:
        intent = await llm.complete(
            [
                {"role": "system", "content": "把用户输入分类，只输出一个词：chitchat / kb_qa / danger（删除、清空、导出全部数据类操作）"},
                {"role": "user", "content": q},
            ]
        )
    if intent not in ("chitchat", "kb_qa", "danger"):  # 规则兜底（Mock 或模型输出异常）
        if any(k in q for k in DANGEROUS):
            intent = "danger"
        elif any(k in q for k in ("你好", "谢谢", "在吗", "hi", "hello")):
            intent = "chitchat"
        else:
            intent = "kb_qa"
    return {"intent": intent, "query": q, "canned": False, "docs": [], "retrieve_count": 0, "steps": state.get("steps", 0) + 1}


async def retrieve(state: AgentState) -> Dict[str, Any]:
    qt = set(_tokens(state["query"]))
    scored = []
    for d in KB:
        score = sum(1 for t in qt if t in d["text"].lower())
        if score >= 1:  # 去掉停用词元后，命中任何关键词元即召回
            scored.append((score, d))
    scored.sort(key=lambda x: -x[0])
    return {
        "docs": [d for _, d in scored[:3]],
        "retrieve_count": state["retrieve_count"] + 1,
        "steps": state["steps"] + 1,
    }


async def grade(state: AgentState) -> Dict[str, Any]:
    # Grader：此处用「是否召回到文档」做轻量判定；实战可换 LLM-as-Judge
    return {"relevant": len(state.get("docs", [])) > 0, "steps": state["steps"] + 1}


async def rewrite_query(state: AgentState) -> Dict[str, Any]:
    q = state["query"]
    new_q = ""
    if not llm.MOCK:
        new_q = await llm.complete(
            [
                {"role": "system", "content": "把问题改写成更适合知识库检索的关键词短句，只输出改写结果。"},
                {"role": "user", "content": q},
            ]
        )
    if not new_q:
        extra = " ".join(v for k, v in SYNONYMS.items() if k in q)
        new_q = f"{q} {extra}".strip()
    return {"query": new_q, "steps": state["steps"] + 1}


async def danger_tool(state: AgentState) -> Dict[str, Any]:
    # ★ 人工审批：执行到这里图会暂停，状态落 Checkpointer；resume 后从此处继续
    decision = interrupt(
        {"type": "approval_required", "action": state["question"], "tip": "高危操作，请确认是否执行"}
    )
    approved = bool(decision.get("approved")) if isinstance(decision, dict) else bool(decision)
    result = "已执行（演示环境，仅模拟，未真实删除）" if approved else "已被审批人驳回，未执行"
    return {
        "approved": approved,
        "mock_text": f"操作「{state['question']}」{result}。",
        "answer_messages": [
            {"role": "system", "content": "你是运维助手，用一句话向用户转述操作结果。"},
            {"role": "user", "content": f"操作：{state['question']}；结果：{result}"},
        ],
        "steps": state["steps"] + 1,
    }


async def build_answer(state: AgentState) -> Dict[str, Any]:
    intent = state["intent"]
    if intent == "chitchat":
        return {
            "mock_text": "你好！我是知识库助手，可以问我检索、权限、上下文管理等问题。",
            "answer_messages": [
                {"role": "system", "content": "你是简洁友好的知识库助手。"},
                {"role": "user", "content": state["question"]},
            ],
        }
    docs = state.get("docs", [])
    if not docs:  # 重查后仍无命中 → 体面拒答，不胡说
        return {
            "mock_text": "抱歉，知识库里没有找到相关资料，建议换个问法或联系管理员补充文档。",
            "canned": True,  # 固定话术直出，不再交给模型，杜绝胡编
            "answer_messages": [],
        }
    ctx = "\n".join(f"[{i + 1}] {d['text']}" for i, d in enumerate(docs))
    return {
        "mock_text": "根据知识库：" + docs[0]["text"] + " [1]",
        "answer_messages": [
            {"role": "system", "content": "只依据下列资料回答，并用 [n] 标注引用；资料没有就说不知道。\n" + ctx},
            {"role": "user", "content": state["question"]},
        ],
    }


# ---------------- 条件边 ----------------
def after_intent(state: AgentState) -> str:
    return {"chitchat": "build_answer", "danger": "danger_tool"}.get(state["intent"], "retrieve")


def after_grade(state: AgentState) -> str:
    if state["relevant"]:
        return "build_answer"
    if state["retrieve_count"] >= MAX_RETRIEVE or state["steps"] >= MAX_STEPS:
        return "build_answer"  # 熔断：不再重查，走兜底
    return "rewrite_query"


def build_graph():
    g = StateGraph(AgentState)
    g.add_node("route_intent", route_intent)
    g.add_node("retrieve", retrieve)
    g.add_node("grade", grade)
    g.add_node("rewrite_query", rewrite_query)
    g.add_node("danger_tool", danger_tool)
    g.add_node("build_answer", build_answer)

    g.add_edge(START, "route_intent")
    g.add_conditional_edges("route_intent", after_intent, ["build_answer", "danger_tool", "retrieve"])
    g.add_edge("retrieve", "grade")
    g.add_conditional_edges("grade", after_grade, ["build_answer", "rewrite_query"])
    g.add_edge("rewrite_query", "retrieve")
    g.add_edge("danger_tool", END)  # 危险操作结果已在节点内组装好回答
    g.add_edge("build_answer", END)
    return g.compile(checkpointer=MemorySaver())  # 生产换 PostgresSaver


graph = build_graph()
