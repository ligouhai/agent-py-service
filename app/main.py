"""FastAPI 入口：Pydantic 校验 + SSE 流式输出 + interrupt 审批恢复。

TS 对照：BaseModel ≈ Nest DTO + class-validator（校验失败自动 422）；
StreamingResponse + async generator yield ≈ res.write 逐段推送。
"""
import json
import uuid
from typing import Any, AsyncIterator, Dict, Optional

from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from langgraph.types import Command
from pydantic import BaseModel, Field

from . import llm
from .graph import graph

app = FastAPI(title="Agent Service (FastAPI + LangGraph)")


class ChatReq(BaseModel):
    question: str = Field(min_length=1, max_length=500)
    thread_id: Optional[str] = None  # 会话 ID，同时是 Checkpointer 的存档 key


class ResumeReq(BaseModel):
    thread_id: str
    approved: bool


def sse(event: str, data: Dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


async def run_graph(inp: Any, thread_id: str) -> AsyncIterator[str]:
    cfg = {"configurable": {"thread_id": thread_id}}
    yield sse("start", {"thread_id": thread_id, "mock": llm.MOCK})

    # stream_mode="updates"：每个节点跑完推一次增量 → 前端展示「思考步骤」
    async for chunk in graph.astream(inp, cfg, stream_mode="updates"):
        for node, update in chunk.items():
            if node == "__interrupt__":
                payload = update[0].value
                yield sse("interrupt", {"thread_id": thread_id, **payload})
                return  # 暂停，等待 /chat/resume
            yield sse("step", {"node": node})

    # 图跑完后，读最终状态，流式吐出回答
    state = (await graph.aget_state(cfg)).values
    async for token in llm.stream(
        state["answer_messages"], state.get("mock_text", ""), force_text=state.get("canned", False)
    ):
        yield sse("token", {"text": token})
    yield sse("done", {"thread_id": thread_id})


HEADERS = {"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}


@app.post("/chat/stream")
async def chat_stream(req: ChatReq):
    tid = req.thread_id or uuid.uuid4().hex
    return StreamingResponse(
        run_graph({"question": req.question, "steps": 0}, tid),
        media_type="text/event-stream",
        headers=HEADERS,
    )


@app.post("/chat/resume")
async def chat_resume(req: ResumeReq):
    # 人工审批后恢复：从 Checkpointer 取回暂停时的状态继续跑
    return StreamingResponse(
        run_graph(Command(resume={"approved": req.approved}), req.thread_id),
        media_type="text/event-stream",
        headers=HEADERS,
    )


@app.get("/health")
async def health():
    return {"ok": True, "mock": llm.MOCK, "model": llm.MODEL}
