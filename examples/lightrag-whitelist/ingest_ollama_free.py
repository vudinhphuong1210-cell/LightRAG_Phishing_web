"""
Nạp dữ liệu website tiếng Việt vào LightRAG bằng OLLAMA (chạy cục bộ, MIỄN PHÍ).
LLM: qwen2.5:3b | Embedding: bge-m3 (1024 chiều)
(Bản ĐÃ SỬA cho lightrag-hku mới: dùng EmbeddingFunc + hàm hấp thụ **kwargs.)

Chuẩn bị:
    # cài Ollama: https://ollama.com/download
    ollama pull qwen2.5:3b
    ollama pull bge-m3
    pip install "lightrag-hku" ollama
    python ingest_ollama_free.py
"""
import os, json, asyncio
import numpy as np
from lightrag import LightRAG, QueryParam
from lightrag.llm.ollama import ollama_model_complete, ollama_embed
from lightrag.utils import EmbeddingFunc, setup_logger
from lightrag.kg.shared_storage import initialize_pipeline_status

setup_logger("lightrag", level="INFO")
WORKING_DIR = "./rag_storage_vn_benign"
DOCS_FILE   = "lightrag_docs.jsonl"
OLLAMA_HOST = "http://localhost:11434"
EMBED_DIM   = 1024   # bge-m3 = 1024 chiều

# --- Embedding: hàm hấp thụ mọi kwargs thừa (embedding_dim,...) do LightRAG truyền vào ---
async def _embed(texts: list[str], **kwargs) -> np.ndarray:
    return await ollama_embed.func(
        texts,
        embed_model="bge-m3",
        host=OLLAMA_HOST,
    )

embedding_func = EmbeddingFunc(
    embedding_dim=EMBED_DIM,
    max_token_size=8192,
    func=_embed,
)

async def build_rag() -> LightRAG:
    rag = LightRAG(
        working_dir=WORKING_DIR,
        llm_model_func=ollama_model_complete,
        llm_model_name="qwen2.5:3b",
        llm_model_kwargs={"host": OLLAMA_HOST, "options": {"num_ctx": 4096}},
        embedding_func=embedding_func,
        llm_model_max_async=1,              # chay tuan tu cho nhe may
        entity_extract_max_gleaning=0,      # bo luot "moi them" -> nhanh hon, tranh treo
        default_llm_timeout=300,            # noi rong thoi gian cho moi lan goi LLM
    )
    await rag.initialize_storages()
    await initialize_pipeline_status()
    return rag

async def main():
    os.makedirs(WORKING_DIR, exist_ok=True)
    docs = [json.loads(l) for l in open(DOCS_FILE, encoding="utf-8")]
    contents   = [d["content"]   for d in docs]
    ids        = [d["id"]        for d in docs]
    file_paths = [d["file_path"] for d in docs]

    rag = await build_rag()
    BATCH = 50
    for i in range(0, len(contents), BATCH):
        await rag.ainsert(
            input=contents[i:i+BATCH],
            ids=ids[i:i+BATCH],
            file_paths=file_paths[i:i+BATCH],
        )
        print(f"inserted {min(i+BATCH,len(contents))}/{len(contents)}")

    print("\n--- QUERY TEST ---")
    ans = await rag.aquery(
        "Liet ke vai ten mien .gov.vn hop le va cho biet chung co dung HTTPS khong.",
        param=QueryParam(mode="mix"),
    )
    print(ans)
    await rag.finalize_storages()

if __name__ == "__main__":
    asyncio.run(main())
