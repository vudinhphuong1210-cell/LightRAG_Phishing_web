import os
import json
from dotenv import load_dotenv

load_dotenv(".env")

print("====================================================")
print("             LIGHTRAG INGESTION PROGRESS             ")
print("====================================================")

# 1. Check doc status
status_file = "rag_storage/kv_store_doc_status.json"
if os.path.exists(status_file):
    try:
        with open(status_file, "r", encoding="utf-8") as f:
            data = json.load(f)
        counts = {}
        for doc_id, doc in data.items():
            status = doc.get("status", "unknown")
            counts[status] = counts.get(status, 0) + 1
        
        print("Document Status:")
        print(f"  - Total Registered: {len(data)} / 150")
        for status in ["processed", "processing", "analyzing", "parsing", "pending", "failed"]:
            if status in counts:
                print(f"  - {status.capitalize()}: {counts[status]}")
    except Exception as e:
        print(f"Error reading doc status: {e}")
else:
    print("Document status file not found (ingestion may not have started or cleared).")

# 2. Check Neo4j
print("\nGraph Database (Neo4j) Stats:")
uri = os.getenv("NEO4J_URI", "neo4j://localhost:7687")
user = os.getenv("NEO4J_USERNAME", "neo4j")
password = (os.getenv("NEO4J_PASSWORD") or "").strip("'\"")
database = os.getenv("NEO4J_DATABASE", "PhishingWeb")

try:
    from neo4j import GraphDatabase
    with GraphDatabase.driver(uri, auth=(user, password)) as driver:
        with driver.session(database=database) as session:
            res_nodes = session.run("MATCH (n) RETURN count(n) as count")
            node_count = res_nodes.single()["count"]
            res_rels = session.run("MATCH ()-[r]->() RETURN count(r) as count")
            rel_count = res_rels.single()["count"]
            print(f"  - Nodes (Entities) in Neo4j: {node_count}")
            print(f"  - Relationships in Neo4j: {rel_count}")
except Exception as e:
    print(f"  - Could not connect to Neo4j: {e}")

print("====================================================")
