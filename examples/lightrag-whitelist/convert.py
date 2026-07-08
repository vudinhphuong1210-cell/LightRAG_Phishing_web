import pandas as pd, json, re, hashlib
from urllib.parse import urlparse

df = pd.read_excel('alive_vietnamese.xlsx')

def tld_category(url):
    u = url.lower()
    if '.gov.vn' in u: return 'Vietnamese government', '.gov.vn'
    if '.edu.vn' in u: return 'Vietnamese education', '.edu.vn'
    if '.org.vn' in u: return 'Vietnamese organization', '.org.vn'
    if '.com.vn' in u: return 'Vietnamese commercial', '.com.vn'
    if '.net.vn' in u: return 'Vietnamese network', '.net.vn'
    if u.endswith('.org') or '.org/' in u: return 'organization', '.org'
    if u.endswith('.net') or '.net/' in u: return 'network', '.net'
    if u.endswith('.com') or '.com/' in u: return 'commercial', '.com'
    if u.endswith('.vn') or '.vn/' in u: return 'Vietnamese generic', '.vn'
    m = re.search(r'\.([a-z]+)$', u.split('/')[0])
    return 'other', ('.'+m.group(1) if m else 'unknown')

def describe(row):
    url = str(row['url']).strip()
    final = str(row['final_url']).strip()
    cat, tld = tld_category(url)
    scheme = urlparse(final).scheme or 'unknown'
    https = (scheme == 'https')
    ssl_err = (str(row['error']).strip().lower() == 'sslerror')
    parts = [f"The website {url} is a live, active Vietnamese website ({cat} domain, top-level domain {tld})."]
    parts.append(f"It responded successfully with HTTP status code {int(row['status'])}.")
    if https and not ssl_err:
        parts.append(f"The domain serves its content over HTTPS and its canonical address is {final}, with a valid TLS/SSL certificate.")
    elif https and ssl_err:
        parts.append(f"The domain is reachable over HTTPS at {final}, but an SSL/TLS certificate error was observed during verification (certificate may be self-signed, expired, or have hostname mismatch).")
    else:
        parts.append(f"Its resolved address after redirects is {final} (scheme: {scheme}).")
    if final.rstrip('/') != ('https://'+url).rstrip('/') and final.rstrip('/') != ('http://'+url).rstrip('/'):
        parts.append(f"Accessing {url} redirects to {final}.")
    parts.append("This site is classified as legitimate (benign, non-phishing).")
    return " ".join(parts)

docs = []
for _, row in df.iterrows():
    url = str(row['url']).strip()
    content = describe(row)
    doc_id = "doc-" + hashlib.md5(url.encode()).hexdigest()[:16]
    docs.append({"id": doc_id, "file_path": f"alive_vietnamese/{url}", "content": content})

with open('lightrag_docs.jsonl','w',encoding='utf-8') as f:
    for d in docs:
        f.write(json.dumps(d, ensure_ascii=False)+"\n")

with open('lightrag_corpus.md','w',encoding='utf-8') as f:
    f.write("# Legitimate Vietnamese Websites (benign / non-phishing) — reference corpus\n\n")
    for d in docs:
        f.write(d['content']+"\n\n")

print("rows:", len(df), "| docs:", len(docs))