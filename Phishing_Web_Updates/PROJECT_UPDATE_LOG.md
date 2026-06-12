# LightRAG Project Update Log

Ngay cap nhat: 2026-06-12

Tai lieu nay ghi lai cac thay doi da thuc hien trong du an LightRAG, gom file da tao/sua, noi dung code quan trong, cau hinh hien tai, cach chay, va trang thai nap du lieu.

> Luu y bao mat: API key va password trong `.env` da duoc che bang `***`. Khong dua secret that vao file Markdown.

## Tom Tat Da Lam

- Cau hinh LightRAG dung Neo4j lam graph storage.
- Cau hinh Neo4j local:
  - `NEO4J_URI=neo4j://localhost:7687`
  - `NEO4J_DATABASE=neo4j`
  - `NEO4J_WORKSPACE=PhishingWeb`
- Cai Python driver `neo4j`.
- Sua moi script `ingest_data.py` de doc data moi:
  - `Data/seed_dataset.jsonl`
  - `Data/seed_features.jsonl`
- Script merge du lieu theo `record_id`.
- Script sua loi mojibake tieng Viet co ban.
- Doi LLM chat/extract/query sang OpenAI-compatible endpoint:
  - `https://quatmo-api.iahn.hanoi.vn/v1`
  - model `gemma-4`
- Giu embedding la Gemini vi endpoint moi chua thay model embedding hop le.
- Sua `run_project.bat` de server khoi dong truoc, doi 15 giay roi moi mo WebUI.
- Sua moi truong `.venv` bi thieu/hong package:
  - `annotated-doc`
  - `PyJWT`
  - `aiofiles`
  - `bcrypt`
- Da nap lai thanh cong 1 record dau tien:
  - `phish_d2c7e6ec6d1f`
  - status: `processed`

## Trang Thai Hien Tai

Server da kiem tra:

```text
STATUS=healthy
LLM_BINDING=openai
LLM_MODEL=gemma-4
GRAPH_STORAGE=Neo4JStorage
GRAPH_WORKSPACE=PhishingWeb
EMBEDDING_BINDING=gemini
EMBEDDING_MODEL=gemini-embedding-001
```

Record da nap lai thanh cong:

```text
doc_id: phish_d2c7e6ec6d1f
status: processed
chunks_count: 2
```

## File Da Tao/Sua

### 1. `ingest_data.py`

Muc dich:

- Doc du lieu JSONL moi trong `Data/`.
- Merge `seed_dataset.jsonl` voi `seed_features.jsonl`.
- Tao document text de LightRAG co the ingest.
- Dung Neo4j graph storage.
- Ho tro LLM OpenAI-compatible hoac Gemini tuy theo `.env`.
- Tiep tuc dung Gemini embedding qua `EMBEDDING_BINDING_API_KEY`.
- Co `--dry-run`, `--clear`, `--limit`, `--delay`, `--graph-storage`.

Noi dung code hien tai:

```python
import argparse
import asyncio
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np
from dotenv import load_dotenv

from lightrag import LightRAG
from lightrag.llm.gemini import gemini_embed, gemini_model_complete
from lightrag.llm.openai import openai_complete_if_cache
from lightrag.utils import wrap_embedding_func_with_attrs


load_dotenv(dotenv_path=".env", override=False)

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

WORKING_DIR = os.getenv("WORKING_DIR", "./rag_storage")
DEFAULT_DATA_DIR = "./Data"

LLM_BINDING = os.getenv("LLM_BINDING", "gemini").lower()
LLM_API_KEY = os.getenv("LLM_BINDING_API_KEY")
EMBEDDING_API_KEY = os.getenv("GEMINI_API_KEY") or os.getenv("EMBEDDING_BINDING_API_KEY")

if LLM_BINDING in ("openai", "openai-ollama") and not LLM_API_KEY:
    print("WARNING: LLM_BINDING_API_KEY is not set.")
    print("Please configure your OpenAI-compatible API key in the .env file.")
    sys.exit(1)

if LLM_BINDING == "gemini" and not LLM_API_KEY:
    print("WARNING: LLM_BINDING_API_KEY (or GEMINI_API_KEY) is not set.")
    print("Please configure your Gemini API key in the .env file.")
    sys.exit(1)

if not EMBEDDING_API_KEY:
    print("WARNING: GEMINI_API_KEY (or EMBEDDING_BINDING_API_KEY) is not set.")
    print("Please configure your Gemini embedding API key in the .env file.")
    sys.exit(1)


async def llm_model_func(prompt, system_prompt=None, history_messages=None, **kwargs):
    history_messages = history_messages or []
    model_name = os.getenv("LLM_MODEL", "gemini-2.5-flash")

    if LLM_BINDING in ("openai", "openai-ollama"):
        return await openai_complete_if_cache(
            model_name,
            prompt,
            system_prompt=system_prompt,
            history_messages=history_messages,
            api_key=LLM_API_KEY,
            base_url=os.getenv("LLM_BINDING_HOST"),
            **kwargs,
        )

    return await gemini_model_complete(
        prompt,
        system_prompt=system_prompt,
        history_messages=history_messages,
        api_key=LLM_API_KEY,
        model_name=model_name,
        **kwargs,
    )


embedding_model = os.getenv("EMBEDDING_MODEL", "gemini-embedding-001")
embedding_dim = int(os.getenv("EMBEDDING_DIM", "768"))
send_dimensions = os.getenv("EMBEDDING_SEND_DIM", "true").lower() == "true"


@wrap_embedding_func_with_attrs(
    embedding_dim=embedding_dim,
    send_dimensions=send_dimensions,
    max_token_size=int(os.getenv("EMBEDDING_TOKEN_LIMIT", "2048")),
    model_name=embedding_model,
)
async def embedding_func(texts: list[str], embedding_dim: int = None, **kwargs) -> np.ndarray:
    return await gemini_embed.func(
        texts,
        api_key=EMBEDDING_API_KEY,
        model=embedding_model,
        embedding_dim=embedding_dim,
        **kwargs,
    )


def repair_mojibake(value):
    """Repair common UTF-8 text that was decoded as Latin-1/Windows-1252."""
    if not isinstance(value, str) or not any(marker in value for marker in ("Ãƒ", "Ã‚", "Ã¢")):
        return value
    try:
        return value.encode("latin1").decode("utf-8")
    except UnicodeError:
        return value


def format_list(items):
    if not items:
        return "None"
    return ", ".join(str(item) for item in items)


def load_jsonl_records(file_path):
    records = []
    if not file_path.exists():
        print(f"Warning: File {file_path} does not exist.")
        return records

    print(f"Loading records from {file_path}...")
    with open(file_path, "r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, 1):
            try:
                records.append(json.loads(line.strip()))
            except Exception as e:
                print(f"Error parsing line {line_num} in {file_path}: {e}")
    return records


def normalize_brand_matches(brand_matches):
    brands = []
    for item in brand_matches or []:
        brand = item.get("brand")
        if not brand:
            continue
        evidence = "; ".join(item.get("evidence") or [])
        sector = item.get("sector", "unknown")
        category = item.get("category", "unknown")
        brands.append(f"{brand} ({sector}/{category}; evidence: {evidence})")
    return brands


def build_document(record, feature=None):
    feature = feature or {}
    record_id = record.get("record_id") or feature.get("record_id")
    url = record.get("url") or feature.get("url") or "unknown_url"
    domain = record.get("domain") or feature.get("domain") or "unknown_domain"
    label = record.get("label", feature.get("label", "unknown"))
    source = record.get("source") or feature.get("source") or "unknown"
    title = repair_mojibake(feature.get("title") or "")
    text = repair_mojibake(feature.get("text") or "")
    meta_description = repair_mojibake(feature.get("meta_description") or "")
    evidence = record.get("evidence") or []
    brand_matches = normalize_brand_matches(feature.get("brand_matches"))

    if label == 1:
        label_name = "phishing/blacklist"
    elif label == 0:
        label_name = "legitimate/whitelist"
    else:
        label_name = str(label)

    content_parts = [
        f"Record ID: {record_id}",
        f"URL: {url}",
        f"Domain: {domain}",
        f"Label: {label_name}",
        f"Source: {source}",
        f"Observed At: {record.get('observed_at', 'unknown')}",
        f"Title: {title}",
        f"Meta Description: {meta_description}",
        f"Evidence: {format_list(evidence)}",
        f"Suspicious Tokens: {format_list(feature.get('suspicious_tokens'))}",
        f"Brand Matches: {format_list(brand_matches)}",
        f"URL Length: {feature.get('url_length', 'unknown')}",
        f"Domain Length: {feature.get('domain_length', 'unknown')}",
        f"Subdomain Count: {feature.get('subdomain_count', 'unknown')}",
        f"TLD: {feature.get('tld', 'unknown')}",
        f"Forms Count: {feature.get('forms_count', 'unknown')}",
        f"Has Password Field: {feature.get('has_password_field', 'unknown')}",
        f"External Link Count: {feature.get('external_link_count', 'unknown')}",
        f"Links To Domains: {format_list(feature.get('links_to_domains'))}",
        f"Content:\n{text}",
    ]
    return "\n".join(content_parts), record_id or url


def load_documents_from_data_dir(data_dir, limit=None):
    data_dir = Path(data_dir)
    dataset_path = data_dir / "seed_dataset.jsonl"
    features_path = data_dir / "seed_features.jsonl"

    dataset_records = load_jsonl_records(dataset_path)
    feature_records = load_jsonl_records(features_path)
    features_by_id = {item.get("record_id"): item for item in feature_records}

    documents = []
    for record in dataset_records:
        if limit and len(documents) >= limit:
            break
        document, doc_id = build_document(record, features_by_id.get(record.get("record_id")))
        documents.append({"id": doc_id, "content": document, "file_path": f"{doc_id}.txt"})

    if not documents and feature_records:
        for feature in feature_records:
            if limit and len(documents) >= limit:
                break
            document, doc_id = build_document(feature, feature)
            documents.append({"id": doc_id, "content": document, "file_path": f"{doc_id}.txt"})

    print(f"Successfully loaded {len(documents)} valid documents from {data_dir}.")
    return documents


def validate_neo4j_config(graph_storage):
    if graph_storage != "Neo4JStorage":
        return

    required = ("NEO4J_URI", "NEO4J_USERNAME", "NEO4J_PASSWORD", "NEO4J_DATABASE")
    missing = [name for name in required if not os.getenv(name)]
    password = (os.getenv("NEO4J_PASSWORD") or "").strip("'\"")
    if password in ("", "your_password"):
        missing.append("NEO4J_PASSWORD(real value, not placeholder)")

    if missing:
        raise RuntimeError(
            "Neo4j is selected but the configuration is incomplete: "
            + ", ".join(missing)
            + ". Update .env before running ingestion."
        )


async def main():
    parser = argparse.ArgumentParser(description="Ingest Data/*.jsonl into LightRAG")
    parser.add_argument(
        "--data-dir",
        default=DEFAULT_DATA_DIR,
        help="Directory containing seed_dataset.jsonl and seed_features.jsonl",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=10,
        help="Maximum number of documents to load (default: 10, set to 0 for unlimited)",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=15.0,
        help="Delay in seconds between insertions to avoid rate limits",
    )
    parser.add_argument(
        "--clear",
        action="store_true",
        help="Clear existing local LightRAG storage before ingestion",
    )
    parser.add_argument(
        "--graph-storage",
        default=os.getenv("LIGHTRAG_GRAPH_STORAGE", "Neo4JStorage"),
        help="Graph storage class, e.g. Neo4JStorage",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Load and preview data without calling LLM/embedding APIs",
    )
    args = parser.parse_args()

    limit = None if args.limit <= 0 else args.limit

    if args.clear:
        if os.path.exists(WORKING_DIR):
            print(f"Clearing existing storage directory: {WORKING_DIR}")
            shutil.rmtree(WORKING_DIR)
        os.makedirs(WORKING_DIR, exist_ok=True)

    all_docs = load_documents_from_data_dir(args.data_dir, limit=limit)
    if not all_docs:
        print("No valid documents found to ingest.")
        return

    print(f"Total documents to ingest: {len(all_docs)}")
    print(f"Graph storage: {args.graph_storage}")

    if args.dry_run:
        print("\nDry run preview of first document:")
        print(all_docs[0]["content"][:1200])
        return

    validate_neo4j_config(args.graph_storage)

    print(f"Initializing LightRAG with working directory: {WORKING_DIR}...")
    rag = LightRAG(
        working_dir=WORKING_DIR,
        graph_storage=args.graph_storage,
        llm_model_func=llm_model_func,
        embedding_func=embedding_func,
        llm_model_name=os.getenv("LLM_MODEL", "gemini-2.5-flash"),
        max_parallel_insert=1,
        llm_model_max_async=1,
        embedding_func_max_async=1,
    )

    await rag.initialize_storages()

    try:
        for index, doc in enumerate(all_docs, 1):
            print(f"\n[{index}/{len(all_docs)}] Ingesting document {doc['id']}...")
            await rag.ainsert(
                doc["content"],
                ids=[doc["id"]],
                file_paths=[doc["file_path"]],
            )
            print(f"Document {index} completed.")

            if index < len(all_docs) and args.delay > 0:
                print(f"Waiting {args.delay} seconds to avoid hitting rate limits...")
                await asyncio.sleep(args.delay)

        print("\nData ingestion completed successfully.")

    except Exception as e:
        print(f"\nAn error occurred during ingestion: {e}")
        raise
    finally:
        print("Finalizing storage connections...")
        await rag.finalize_storages()


if __name__ == "__main__":
    asyncio.run(main())
```

### 2. `run_project.bat`

Muc dich:

- Khoi dong LightRAG server.
- Dat encoding UTF-8 de tranh loi Unicode tren Windows console.
- Doi server khoi dong 15 giay roi moi mo WebUI, tranh loi `localhost refused to connect`.

Noi dung code hien tai:

```bat
@echo off
title LightRAG API Server & WebUI
echo ====================================================
echo   Khoi dong LightRAG API Server & Giao dien WebUI...
echo ====================================================

:: Thiet lap encoding UTF-8 de tranh loi hien thi tren Windows Console
set PYTHONIOENCODING=utf-8

:: Chay may chu LightRAG trong cua so rieng
start "LightRAG Server" cmd /k ".venv\Scripts\lightrag-server.exe"

:: Doi server khoi dong truoc khi mo trinh duyet
echo Dang doi server khoi dong...
timeout /t 15 /nobreak >nul

:: Tu dong mo trinh duyet den giao dien WebUI
echo Dang mo trinh duyet den: http://localhost:9621/webui/
start "" "http://localhost:9621/webui/"

pause
```

### 3. `.env`

Muc dich:

- Doi LLM sang endpoint OpenAI-compatible moi.
- Giu embedding Gemini vi endpoint moi chua co model embedding hop le.
- Doi graph storage sang Neo4j.
- Dat workspace Neo4j la `PhishingWeb`.

Doan cau hinh quan trong hien tai, da che secret:

```env
LLM_BINDING=openai
LLM_BINDING_HOST=https://quatmo-api.iahn.hanoi.vn/v1
LLM_BINDING_API_KEY=***
LLM_MODEL=gemma-4

EMBEDDING_BINDING=gemini
EMBEDDING_BINDING_HOST=DEFAULT_GEMINI_ENDPOINT
EMBEDDING_BINDING_API_KEY=***
EMBEDDING_MODEL=gemini-embedding-001
EMBEDDING_DIM=768
EMBEDDING_SEND_DIM=true

LIGHTRAG_GRAPH_STORAGE=Neo4JStorage
NEO4J_URI=neo4j://localhost:7687
NEO4J_USERNAME=neo4j
NEO4J_PASSWORD=***
NEO4J_DATABASE=neo4j
NEO4J_WORKSPACE=PhishingWeb
```

## Package Da Sua/Cai Them Trong `.venv`

Cac package da cai/sua de server chay lai:

```text
neo4j==6.2.0
annotated-doc==0.0.4
PyJWT==2.13.0
aiofiles==25.1.0
bcrypt==5.0.0
lightrag-hku==1.5.1 editable tu local repo
```

Ly do:

- `neo4j`: can cho `Neo4JStorage`.
- `annotated-doc`, `PyJWT`, `aiofiles`: can cho FastAPI/API server.
- `bcrypt`: bi hong metadata trong `.venv`, da xoa thu muc hong va cai lai.
- `lightrag-hku`: cai lai editable voi extra API.

## Lenh Da Dung/Can Dung

Chay WebUI/API:

```powershell
cd E:\LightRAG
.\run_project.bat
```

Kiem tra server:

```powershell
(Invoke-RestMethod http://localhost:9621/health).configuration.graph_storage
```

Ket qua dung phai la:

```text
Neo4JStorage
```

Nap thu 1 record:

```powershell
.\.venv\Scripts\python.exe .\ingest_data.py --clear --limit 1 --delay 0
```

Nap toan bo data:

```powershell
.\.venv\Scripts\python.exe .\ingest_data.py --limit 0 --delay 60
```

Dry-run xem data truoc khi nap:

```powershell
.\.venv\Scripts\python.exe .\ingest_data.py --limit 2 --dry-run
```

Kiem tra Neo4j:

```cypher
MATCH (n:PhishingWeb) RETURN count(n);
```

```cypher
MATCH (n:PhishingWeb)-[r]->(m:PhishingWeb)
RETURN n, r, m
LIMIT 25;
```

## Ket Qua Nap Du Lieu Gan Nhat

Lenh da chay:

```powershell
.\.venv\Scripts\python.exe .\ingest_data.py --clear --limit 1 --delay 0
```

Ket qua:

```text
Successfully loaded 1 valid documents from Data.
Graph storage: Neo4JStorage
Connected to neo4j at neo4j://localhost:7687
Completed processing file 1/1: seed_dataset.jsonl
Successfully finalized 12 storages
```

Document da nap:

```text
doc_id: phish_d2c7e6ec6d1f
url: http://acb.chamsocthekhachhang-tructuyen-thang8.com.vn
domain: acb.chamsocthekhachhang-tructuyen-thang8.com.vn
label: phishing/blacklist
source: local_blacklist
status: processed
chunks: 2
```

## Luu Y Con Lai

- Endpoint moi `quatmo-api.iahn.hanoi.vn` da test chat OK voi model `gemma-4`.
- `/v1/models` hien chi thay cac model chat:

```text
qwen3-coder
foundation-sec
whiterabbitneo-70b
gemma-4
```

- Chua thay model embedding hop le tren endpoint moi.
- Vi vay embedding van dang dung Gemini.
- Neu Gemini embedding het quota, ingest toan bo van co the cham/fail.
- Neu co model embedding rieng, can cap nhat:

```env
EMBEDDING_BINDING=openai
EMBEDDING_BINDING_HOST=https://quatmo-api.iahn.hanoi.vn/v1
EMBEDDING_BINDING_API_KEY=***
EMBEDDING_MODEL=<ten_model_embedding>
EMBEDDING_DIM=<so_chieu_embedding>
```
