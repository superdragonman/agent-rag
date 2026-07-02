"""
文档加载器 —— 支持 TXT / PDF，工厂模式按扩展名分发。
"""
import os
from typing import List
from langchain_core.documents import Document


class DocumentLoader:
    """
    统一的文档加载入口，内部按扩展名分发到具体加载器。

    这个类使用“注册表”思想：.txt 交给 TxtLoader，.pdf 交给 PdfLoader。
    后续如果要支持 .docx，只要再写一个 Loader 并注册即可，不需要改 load() 主逻辑。
    """

    LOADERS = {}  # ext → handler 注册表

    @classmethod
    def register(cls, ext: str):
        """装饰器：把某个 Loader 类注册到指定扩展名。"""
        def decorator(loader_cls):
            for e in ext if isinstance(ext, (list, tuple)) else [ext]:
                cls.LOADERS[e.lower()] = loader_cls
            return loader_cls
        return decorator

    @classmethod
    def load(cls, file_path: str) -> List[Document]:
        # 根据文件后缀找到对应加载器；找不到就说明该格式暂不支持。
        ext = os.path.splitext(file_path)[1].lower()
        loader_cls = cls.LOADERS.get(ext)
        if loader_cls is None:
            raise ValueError(f"不支持的文件格式: {ext}")
        return loader_cls().load(file_path)

    @classmethod
    def load_directory(cls, directory: str) -> List[Document]:
        """加载目录下所有支持的文件，并跳过不支持或读取失败的文件。"""
        all_docs = []
        for filename in os.listdir(directory):
            file_path = os.path.join(directory, filename)
            if not os.path.isfile(file_path):
                continue
            ext = os.path.splitext(filename)[1].lower()
            if ext not in cls.LOADERS:
                print(f"  [跳过] 不支持格式: {filename}")
                continue
            try:
                docs = cls.load(file_path)
                all_docs.extend(docs)
                print(f"  [加载] {filename} → {len(docs)} 个文档片段")
            except Exception as e:
                print(f"  [失败] {filename}: {e}")
        return all_docs


@DocumentLoader.register([".txt", ".text"])
class TxtLoader:
    def load(self, file_path: str) -> List[Document]:
        # TXT 文件通常作为一个整体文档读入，后续再由 TextSplitter 切成小片段。
        with open(file_path, "r", encoding="utf-8") as f:
            content = f.read()
        filename = os.path.basename(file_path)
        return [Document(page_content=content, metadata={"source": filename})]


@DocumentLoader.register(".pdf")
class PdfLoader:
    def load(self, file_path: str) -> List[Document]:
        try:
            from langchain_community.document_loaders import PyPDFLoader
        except ImportError:
            raise ImportError("请安装 pypdf: pip install pypdf")
        # PyPDFLoader 会按页读取 PDF，每一页会带上自己的 metadata。
        loader = PyPDFLoader(file_path)
        return loader.load()
