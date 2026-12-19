"""Streamlit 前端：上传文档 + 基于引用回答问题。

后端地址通过环境变量 API_BASE_URL 配置，默认 http://localhost:8000。
"""

from __future__ import annotations

import os
from typing import Dict, List

import requests
import streamlit as st

API_BASE_URL = os.getenv("API_BASE_URL", "http://localhost:8000").rstrip("/")
REQUEST_TIMEOUT = 120

st.set_page_config(page_title="rag-doc-qa 文档问答", page_icon="📚", layout="wide")


def api_get(path: str) -> Dict:
    response = requests.get("{0}{1}".format(API_BASE_URL, path), timeout=30)
    response.raise_for_status()
    return response.json()


def api_post_file(path: str, filename: str, data: bytes) -> Dict:
    files = {"file": (filename, data)}
    response = requests.post(
        "{0}{1}".format(API_BASE_URL, path), files=files, timeout=REQUEST_TIMEOUT
    )
    if response.status_code >= 400:
        detail = response.json().get("detail", response.text)
        raise RuntimeError(detail)
    return response.json()


def api_post_json(path: str, payload: Dict) -> Dict:
    response = requests.post(
        "{0}{1}".format(API_BASE_URL, path), json=payload, timeout=REQUEST_TIMEOUT
    )
    if response.status_code >= 400:
        try:
            detail = response.json().get("detail", response.text)
        except ValueError:
            detail = response.text
        raise RuntimeError(detail)
    return response.json()


def render_citations(citations: List[Dict]) -> None:
    if not citations:
        st.info("本次回答没有引用来源。")
        return
    for index, citation in enumerate(citations, start=1):
        title = "[{0}] {1} · {2}".format(
            index, citation.get("source", ""), citation.get("section", "")
        )
        with st.expander(title, expanded=index == 1):
            st.caption("chunk_id: {0}".format(citation.get("chunk_id", "")))
            st.write(citation.get("text", ""))


def render_retrieved(retrieved: List[Dict]) -> None:
    if not retrieved:
        st.info("没有检索到相关片段。")
        return
    rows = [
        {
            "来源": item.get("source", ""),
            "章节": item.get("section", ""),
            "chunk_id": item.get("chunk_id", ""),
            "向量分数": round(float(item.get("vector_score", 0.0)), 4),
            "BM25 分数": round(float(item.get("bm25_score", 0.0)), 4),
            "融合分数": round(float(item.get("fusion_score", 0.0)), 6),
            "片段": (item.get("text", "")[:120] + "…")
            if len(item.get("text", "")) > 120
            else item.get("text", ""),
        }
        for item in retrieved
    ]
    st.dataframe(rows, use_container_width=True, hide_index=True)


st.title("📚 rag-doc-qa · 文档问答")
st.caption("混合检索（向量 + BM25 + RRF）· 回答带引用 · 依据不足时拒答")

with st.sidebar:
    st.subheader("配置")
    st.write("后端地址：`{0}`".format(API_BASE_URL))
    top_k = st.slider("检索片段数 Top-K", min_value=1, max_value=10, value=5)
    if st.button("检查后端状态"):
        try:
            st.success("后端可用：{0}".format(api_get("/health")))
        except Exception as exc:  # noqa: BLE001 - 前端直接展示错误
            st.error("无法连接后端：{0}".format(exc))
    if st.button("刷新已入库文档"):
        try:
            st.session_state["documents"] = api_get("/documents").get("documents", [])
        except Exception as exc:  # noqa: BLE001
            st.error("获取文档列表失败：{0}".format(exc))
    documents = st.session_state.get("documents")
    if documents:
        st.dataframe(documents, use_container_width=True, hide_index=True)

upload_tab, query_tab = st.tabs(["文档入库", "提问"])

with upload_tab:
    st.write("支持 PDF、DOCX、TXT、Markdown，可一次上传多个文件。")
    uploaded_files = st.file_uploader(
        "选择文档",
        type=["pdf", "docx", "txt", "md", "markdown"],
        accept_multiple_files=True,
    )
    if st.button("上传并建立索引", disabled=not uploaded_files):
        for uploaded in uploaded_files or []:
            try:
                with st.spinner("正在解析并索引 {0} …".format(uploaded.name)):
                    result = api_post_file(
                        "/ingest", uploaded.name, uploaded.getvalue()
                    )
                st.success(
                    "已入库 {source}：{chunks} 个片段（doc_id={doc_id}）".format(
                        source=result.get("source", uploaded.name),
                        chunks=result.get("chunks", 0),
                        doc_id=result.get("doc_id", ""),
                    )
                )
            except Exception as exc:  # noqa: BLE001
                st.error("入库失败：{0}".format(exc))

with query_tab:
    question = st.text_area(
        "请输入问题", placeholder="例如：出差住宿标准是多少？", height=100
    )
    if st.button("提交问题", type="primary", disabled=not question.strip()):
        try:
            with st.spinner("正在检索并生成回答 …"):
                result = api_post_json(
                    "/query", {"question": question.strip(), "top_k": top_k}
                )
        except Exception as exc:  # noqa: BLE001
            st.error("请求失败：{0}".format(exc))
        else:
            if result.get("refused"):
                st.warning("已拒答：{0}".format(result.get("answer", "")))
            else:
                st.markdown("### 回答")
                st.write(result.get("answer", ""))

            meta_cols = st.columns(3)
            meta_cols[0].metric("generator", result.get("generator", "-"))
            meta_cols[1].metric(
                "degraded", "是" if result.get("degraded") else "否"
            )
            meta_cols[2].metric(
                "refused", "是" if result.get("refused") else "否"
            )
            if result.get("degraded"):
                st.info("LLM 调用失败，已降级为抽取式回答。")

            st.markdown("### 引用来源")
            render_citations(result.get("citations", []))

            st.markdown("### 检索片段")
            render_retrieved(result.get("retrieved", []))
