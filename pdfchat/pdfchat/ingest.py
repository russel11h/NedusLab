"""PDF -> chunks (text, table, figure, formula), each with section, page and label."""
import json, re
import pdfplumber

def build(path="Machine_Learning_Essentials.pdf", max_chars=900):
    figs = json.load(open("figures.json"))
    chunks, section = [], "Preface"
    def add(text, page, kind="text", label=""):
        chunks.append(dict(id=len(chunks), text=text, section=section, page=page, type=kind, label=label))
    with pdfplumber.open(path) as pdf:
        for n, page in enumerate(pdf.pages, 1):
            if n in (3, 4):  # contents pages only add noise
                continue
            clean = page.filter(lambda o: "DejaVu" not in o.get("fontname", ""))  # drop plot axis text
            rules = sorted((o for o in page.lines + page.rects if o["height"] < 2 and o["width"] > 150), key=lambda o: o["top"])
            buf, skip_to = "", 0
            def flush():
                nonlocal buf
                if buf:
                    add(buf, n, "formula" if re.search(r"\(\d\.\d\.\d\)|sigmoid\(z\)", buf) else "text")
                buf = ""
            block = []
            def close():
                nonlocal buf, block
                b = "\n".join(block); block = []
                if len(buf) + len(b) > max_chars: flush()
                if b: buf += ("\n" if buf else "") + b
            for line in clean.extract_text_lines(x_tolerance=1.5):
                t = line["text"]
                if line["top"] < skip_to or re.match(r"^(\d+ CHAPTER|\d\.\d .+ \d+$)", t) and line["top"] < 90:
                    continue
                head = re.match(r"^([1-9A]\.\d) (\D.+)", t)
                table = re.match(r"^Table ?([\dA]\.\d\.\d)\.", t)
                figure = re.match(r"^Figure ?([\dA]\.\d\.\d)\.", t)
                if head and "Bold" in line["chars"][0]["fontname"]:
                    close(); flush(); section = f"{head[1]} {head[2]}"
                if table:
                    below = [r for r in rules if r["top"] > line["top"]]
                    same = [r for r in below if abs(r["width"] - below[0]["width"]) < 3][:3]
                    if same:
                        skip_to = same[-1]["bottom"] + 1
                        body = page.crop((0, line["top"] - 1, page.width, skip_to)).extract_text(layout=True, x_tolerance=1.5)
                        add(body, n, "table", f"Table {table[1]}")
                        continue
                if figure:
                    add(f"Figure {figure[1]}. {t}\n{figs.get(figure[1], '')}", n, "figure", f"Figure {figure[1]}")
                if "Bold" in line["chars"][0]["fontname"]:  # new definition / term / example
                    close()
                block.append(t)
            close(); flush()
    return chunks
