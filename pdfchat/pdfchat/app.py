import ast, json, math, operator, os, re, time
import httpx, numpy as np
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from sklearn.feature_extraction.text import TfidfVectorizer
from ingest import build

load_dotenv()
app = FastAPI(title="PDF chatbot")
try:
    CHUNKS, LOAD_ERROR = build(), None
except Exception as e:
    CHUNKS, LOAD_ERROR = [], str(e)

DOCS = [f"{c['section']} {c['label']}\n{c['text']}" for c in CHUNKS]
if DOCS:
    tfidf = TfidfVectorizer(stop_words="english", sublinear_tf=True)
    matrix = tfidf.fit_transform(DOCS)
try:
    import faiss
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer("all-MiniLM-L6-v2")
    index = faiss.IndexFlatIP(384)
    index.add(model.encode(DOCS, normalize_embeddings=True))
except ImportError:
    index = None
    print("WARNING: embeddings not installed, using keyword search only")

def search(q, k=7):
    """Reciprocal rank fusion of keyword and embedding rankings."""
    ranks = [np.argsort(-(matrix @ tfidf.transform([q]).T).toarray().ravel())[:20]]
    if index:
        ranks.append(index.search(model.encode([q], normalize_embeddings=True), 20)[1][0])
    score = {}
    for r in ranks:
        for pos, i in enumerate(r):
            score[int(i)] = score.get(int(i), 0) + 1 / (60 + pos)
    return [CHUNKS[i] for i in sorted(score, key=score.get, reverse=True)[:k]]

OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
       ast.Div: operator.truediv, ast.Pow: operator.pow, ast.USub: operator.neg}
FUNCS = {"exp": math.exp, "log": math.log, "log2": math.log2, "sqrt": math.sqrt}

def calc(expr):
    """Safe arithmetic: no eval()."""
    def ev(n):
        if isinstance(n, ast.Constant) and type(n.value) in (int, float): return float(n.value)
        if isinstance(n, ast.BinOp): return OPS[type(n.op)](ev(n.left), ev(n.right))
        if isinstance(n, ast.UnaryOp): return OPS[type(n.op)](ev(n.operand))
        if isinstance(n, ast.Call): return FUNCS[n.func.id](*map(ev, n.args))
        raise ValueError("unsupported expression")
    if len(expr) > 200: raise ValueError("too long")
    return ev(ast.parse(expr, mode="eval").body)

PROMPT = """Answer ONLY from the CONTEXT. Never use outside knowledge.
If the context does not contain the answer, set found=false.
If the question assumes something false, set found=true, state what the book says, and mention which method in the context actually has that property if applicable.
Applying the book's formula, worked example rates, model, tree or table to new numbers (such as in an exercise) is allowed.
Never mention internal chunk IDs like "chunk 62" in your answer text.
For direct lookup values already stated in the text/table/figure (like an AUC of 0.95 or 46 parameters), write the number directly in "answer" and set "expression": null.
ONLY when arithmetic calculation is required: do NOT compute the number yourself—put one Python expression in "expression" (+ - * / ** exp log log2 sqrt) and write {result} in "answer" where the calculated number goes. Mention units.
In "used", return ONLY integer chunk IDs (e.g. [12, 15]), never strings like "chunk 12".
Reply as JSON: {"found": bool, "answer": str, "expression": str or null, "used": [int]}"""

def parse_chunk_id(val):
    if isinstance(val, int):
        return val
    m = re.search(r"\d+", str(val))
    return int(m.group()) if m else -1

def ask_llm(question, chunks):
    context = "\n\n".join(
        f"[chunk {c['id']} | {c['section']} | PDF page {c['page']} | {c['label']}]\n{c['text']}"
        for c in chunks
    )
    api_key = os.environ["LLM_API_KEY"].strip()
    model_name = os.getenv("LLM_MODEL", "gemini-3.5-flash-lite").strip()
    url = os.getenv(
        "LLM_URL",
        f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent",
    )
    payload = {
        "systemInstruction": {"parts": [{"text": PROMPT}]},
        "contents": [
            {
                "role": "user",
                "parts": [{"text": f"CONTEXT:\n{context}\n\nQUESTION: {question}"}],
            }
        ],
        "generationConfig": {
            "temperature": 0,
            "responseMimeType": "application/json",
        },
    }
    for attempt in range(4):
        try:
            r = httpx.post(
                url,
                params={"key": api_key},
                headers={"Content-Type": "application/json"},
                timeout=60,
                json=payload,
            )
        except httpx.RequestError:
            if attempt < 3:
                time.sleep(2 * (attempt + 1))
                continue
            raise
        if r.status_code in (429, 503) and attempt < 3:
            time.sleep(2 * (attempt + 1))
            continue
        r.raise_for_status()
        return json.loads(r.json()["candidates"][0]["content"]["parts"][0]["text"])

class Question(BaseModel):
    question: str = Field(min_length=1, max_length=1000)

UNKNOWN = {"answer": "I don't know. The book does not answer this.", "sources": []}

@app.post("/ask")
def ask(body: Question):
    q = body.question.strip()
    if not q: raise HTTPException(422, "Question is empty")
    if LOAD_ERROR: raise HTTPException(503, f"Could not read the PDF: {LOAD_ERROR}")
    chunks = search(q)
    try:
        out = ask_llm(q, chunks)
        if not out["found"]: return UNKNOWN
        answer = out["answer"]
        if out.get("expression"):
            try:
                value = f"{round(calc(out['expression']), 4):g}"
                if "{result}" in answer:
                    answer = answer.replace("{result}", value)
                else:
                    answer = f"{value} — {answer}"
                answer += f"\nWorking: {out['expression']} = {value}"
            except Exception:
                pass
        used = {parse_chunk_id(i) for i in out.get("used", [])}
    except httpx.HTTPStatusError as e:
        raise HTTPException(502, f"LLM HTTP {e.response.status_code}: {e.response.text}")
    except Exception as e:
        raise HTTPException(502, f"LLM error: {type(e).__name__}: {e}")
    sources = [{k: c[k] for k in ("section", "page", "type", "label")} for c in chunks if c["id"] in used]
    if not sources: return UNKNOWN  # never return an unsupported answer
    return {"answer": answer, "sources": sources}