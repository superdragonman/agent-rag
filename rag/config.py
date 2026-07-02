"""
RAG 模块专用配置 —— 涵盖知识库构建、检索、LLM、MCP 连接。
与项目根目录 config.py（仅服务于 agent_test.py / 独立 MCP 测试）职责分离。
"""
import os
import re
from dataclasses import dataclass, field
from dotenv import load_dotenv

import httpx

load_dotenv()


@dataclass
class RAGConfig:
    """
    RAG + MCP 一体化配置。

    读这个项目时可以把它当成“参数总开关”：知识库路径、文本切分策略、
    检索 Top-K、模型名称、MCP 工具地址都从这里取，其他模块只负责使用。
    """

    # ========== 路径 ==========
    data_dir: str = "data"                         # 原始知识文档目录
    chroma_persist_dir: str = "./rag/chroma_db"    # ChromaDB 本地持久化目录
    collection_name: str = "agent_knowledge"       # ChromaDB 中的集合名
    md5_record_path: str = "./rag/md5.text"        # 已入库文档的 MD5 记录文件
    chat_history_dir: str = "./rag/chat_history"   # 多轮对话历史保存目录

    # ========== 文本分割 ==========
    # chunk_size 决定每个知识片段有多长；chunk_overlap 用来避免知识点在切分边界处断掉。
    chunk_size: int = 500
    chunk_overlap: int = 50
    separators: list = field(default_factory=lambda: [
        "\n\n", "\n", ".", "!", "?", "。", "！", "？", " ", ""
    ])
    # 短文本没必要再切分，否则会增加向量库碎片。
    max_split_threshold: int = 500

    # ========== 检索 ==========
    # 用户提问时，从向量库返回最相似的几个知识片段。
    retrieval_top_k: int = 3

    # ========== 模型 ==========
    # embedding_model 用于“文本 -> 向量”；chat_model 用于最终生成回答。
    embedding_model: str = "text-embedding-v4"
    chat_model: str = "qwen3-max"

    # ========== MCP 连接 ==========
    # MCP Server 暴露高德地图工具；Agent 会把这些工具当成可调用函数。
    mcp_transport: str = "http"
    mcp_url: str = "https://dashscope.aliyuncs.com/api/v1/mcps/amap-maps/mcp"
    tool_domains: dict = field(default_factory=lambda: {
        "location": ["maps_ip_location"],
        "weather": ["maps_weather"],
    })

    # ========== 用户 IP ==========
    # 可以在 .env 中写 IP=xxx 手动指定；留空则运行时自动检测。
    ip: str = field(default_factory=lambda: os.getenv("IP", ""))

    # ========== API 密钥 ==========
    @property
    def api_key(self) -> str:
        return os.getenv("DASHSCOPE_API_KEY", "")

    def __post_init__(self):
        if not self.api_key:
            raise ValueError("请配置 DASHSCOPE_API_KEY 环境变量")

    @staticmethod
    async def get_public_ip() -> str:
        """自动获取当前公网 IPv4 地址，多服务容灾。"""
        services = [
            ("https://myip.ipip.net", "text"),
            ("https://cip.cc", "text"),
            ("https://api.ipify.org", "text"),
            ("https://ifconfig.me/ip", "text"),
        ]
        async with httpx.AsyncClient(timeout=5) as client:
            for url, _ in services:
                try:
                    # 不同服务返回格式不一致，所以统一用正则抽取第一个 IPv4。
                    resp = await client.get(url)
                    resp.raise_for_status()
                    match = re.search(
                        r"\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}", resp.text
                    )
                    if match:
                        ip = match.group(0)
                        print(f"[IP检测] {url} → {ip}")
                        return ip
                except Exception:
                    continue
        return ""
