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
    if not isinstance(value, str) or not any(marker in value for marker in ("Ã", "Â", "â")):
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
        max_parallel_insert=int(os.getenv("MAX_PARALLEL_INSERT", "1")),
        max_parallel_parse_native=int(os.getenv("MAX_PARALLEL_INSERT", "1")),
        max_parallel_parse_mineru=1,
        max_parallel_parse_docling=1,
        max_parallel_analyze=int(os.getenv("MAX_PARALLEL_INSERT", "1")),
        llm_model_max_async=int(os.getenv("MAX_ASYNC", "4")),
        embedding_func_max_async=int(os.getenv("EMBEDDING_FUNC_MAX_ASYNC", "8")),
    )

    await rag.initialize_storages()

    try:
        contents = [doc["content"] for doc in all_docs]
        doc_ids = [doc["id"] for doc in all_docs]
        file_paths = [doc["file_path"] for doc in all_docs]

        print(f"\nIngesting all {len(all_docs)} documents in a single parallel batch...")
        await rag.ainsert(
            contents,
            ids=doc_ids,
            file_paths=file_paths,
        )
        print("\nData ingestion completed successfully.")

    except Exception as e:
        print(f"\nAn error occurred during ingestion: {e}")
        raise
    finally:
        print("Finalizing storage connections...")
        await rag.finalize_storages()


if __name__ == "__main__":
    asyncio.run(main())
