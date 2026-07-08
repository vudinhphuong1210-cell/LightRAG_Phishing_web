# VN Benign Websites → LightRAG

Xây dựng một LightRAG knowledge base từ tập **962 website tiếng Việt hợp lệ (benign / non-phishing)**
trong `alive_vietnamese.xlsx`. Dùng làm tri thức tham chiếu cho bài toán phát hiện phishing.

## Nội dung thư mục

| File | Vai trò |
|------|---------|
| `alive_vietnamese.xlsx` | Dữ liệu gốc (url, alive, vietnamese, status, final_url, error) |
| `convert.py` | Chuyển mỗi dòng xlsx → 1 document ngôn ngữ tự nhiên |
| `lightrag_docs.jsonl` | Kết quả convert: `{id, file_path, content}` mỗi dòng (dùng để `ainsert`) |
| `lightrag_corpus.md` | Bản gộp toàn bộ mô tả — upload thẳng qua Web UI của LightRAG |
| `ingest_to_lightrag.py` | Nạp vào LightRAG bằng OpenAI (`gpt-4o-mini` + `openai_embed`) |
| `ingest_ollama_free.py` | Nạp bằng Ollama, chạy cục bộ miễn phí (`qwen2.5:7b` + `bge-m3`) |

## Cách chạy

### 1. (tuỳ chọn) tạo lại dữ liệu từ xlsx
```bash
pip install pandas openpyxl
python convert.py           # sinh lại lightrag_docs.jsonl + lightrag_corpus.md
```

### 2. Nạp vào LightRAG — OpenAI
```bash
pip install "lightrag-hku"
export OPENAI_API_KEY=sk-...
python ingest_to_lightrag.py
```
### 2'. Nạp vào LightRAG — GEMINI
```bash
pip install "lightrag-hku" google-genai numpy
$env:GEMINI_API_KEY="AIza..."
python ingest_gemini.py
```

### 2''. Hoặc miễn phí — Ollama
```bash
ollama pull qwen2.5:3b && ollama pull bge-m3
python ingest_ollama_free.py
```

Kết quả tạo thư mục `rag_storage_vn_benign/` (knowledge graph + vector + KV). Thư mục này
đã được `.gitignore` bỏ qua vì nặng và có thể sinh lại; muốn commit thì xoá dòng tương ứng
trong `.gitignore`.

## Nếu chạy bị lỗi 
```bash
Remove-Item -Recurse -Force ./rag_storage_whitelist
```