import os, json, asyncio
from lightrag import LightRAG, QueryParam
from lightrag.llm.openai import gpt_4o_mini_complete, openai_embed
from lightrag.kg.shared_storage import initialize_pipeline_status
from lightrag.utils import setup_logger

setup_logger("lightrag", level="INFO")
WORKING_DIR = "./rag_storage_whitelist"
DOCS_FILE   = "lightrag_docs.jsonl"

async def build_rag() -> LightRAG:
    rag = LightRAG(
        working_dir=WORKING_DIR,
        embedding_func=openai_embed,
        llm_model_func=gpt_4o_mini_complete,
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
        track = await rag.ainsert(
            input=contents[i:i+BATCH],
            ids=ids[i:i+BATCH],
            file_paths=file_paths[i:i+BATCH],
        )
        print(f"inserted {i+1}-{min(i+BATCH,len(contents))}/{len(contents)}  track_id={track}")

    print("\n--- QUERY TEST ---")
    ans = await rag.aquery(
        "Liệt kê vài tên miền .gov.vn hợp lệ và cho biết chúng có dùng HTTPS không.",
        param=QueryParam(mode="mix"),
    )
    print(ans)
    await rag.finalize_storages()

if __name__ == "__main__":
    asyncio.run(main())