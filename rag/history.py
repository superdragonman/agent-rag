"""
会话历史管理 —— 基于本地文件的持久化存储。
"""
import json
import os
from typing import Sequence

from langchain_core.chat_history import BaseChatMessageHistory
from langchain_core.messages import BaseMessage, message_to_dict, messages_from_dict


class FileChatHistory(BaseChatMessageHistory):
    """
    每次会话存为一个 JSON 文件，按 session_id 隔离。

    LangChain 的消息对象不是普通 dict，不能直接 json.dump。
    因此写入前用 message_to_dict 转换，读出后再用 messages_from_dict 还原。
    """

    def __init__(self, session_id: str, storage_dir: str):
        self.session_id = session_id
        self.storage_dir = storage_dir
        self.file_path = os.path.join(storage_dir, session_id)
        os.makedirs(storage_dir, exist_ok=True)

    def add_messages(self, messages: Sequence[BaseMessage]) -> None:
        # 先读旧消息，再追加新消息；这样每轮问答都会保留完整上下文。
        all_messages = self.messages
        all_messages.extend(messages)
        serialized = [message_to_dict(m) for m in all_messages]
        with open(self.file_path, "w", encoding="utf-8") as f:
            json.dump(serialized, f, ensure_ascii=False)

    @property
    def messages(self) -> list[BaseMessage]:
        try:
            with open(self.file_path, "r", encoding="utf-8") as f:
                return messages_from_dict(json.load(f))
        except (FileNotFoundError, json.JSONDecodeError):
            # 第一次会话或历史文件损坏时，返回空历史，避免整个问答流程崩掉。
            return []

    def clear(self) -> None:
        with open(self.file_path, "w", encoding="utf-8") as f:
            json.dump([], f)


class HistoryManager:
    """创建/获取不同 session 的历史记录；本身不保存消息，只负责定位文件。"""

    def __init__(self, storage_dir: str = "./chat_history"):
        self.storage_dir = storage_dir

    def get(self, session_id: str) -> FileChatHistory:
        return FileChatHistory(session_id, self.storage_dir)
