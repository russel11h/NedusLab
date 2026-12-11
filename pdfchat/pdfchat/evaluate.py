import json, time, httpx
rows = json.load(open("tests.json"))
ok = 0
for kind, q, expected in rows:
    res = httpx.post("http://127.0.0.1:8000/ask", json={"question": q}, timeout=90).json()
    ans = res.get("answer", str(res))
    good = (all(any(a.lower() in ans.lower() for a in e.split("|")) for e in expected)
            if expected else res.get("sources") == [])
    ok += good
    print(f"{'PASS' if good else 'FAIL'} [{kind}] {q}\n  -> {ans}\n  {res.get('sources')}")
    time.sleep(5)  # free-tier rate limit
print(f"{ok}/{len(rows)}. Keyword check only: read every answer yourself.")
