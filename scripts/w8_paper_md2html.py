"""论文 md -> 学术版式 HTML（复用论文一 CSS 与结构）。

用法：python w8_paper_md2html.py [md路径] [html输出路径]
不带参数时默认处理论文二（保持旧行为兼容）。
"""
import re
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parents[2]
MD = BASE / "output/w8p2/stage1/final_draft.md"
OUT = BASE / "output/w8p2/stage2/formatted-论文二初稿.html"
if len(sys.argv) >= 2:
    MD = Path(sys.argv[1])
if len(sys.argv) >= 3:
    OUT = Path(sys.argv[2])

CSS = """
  :root {
    --ink: #1a1a1a;
    --muted: #555;
    --accent: #1f4e79;
    --rule: #d9d9d9;
    --paper: #ffffff;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    font-family: "Songti SC", "SimSun", "Times New Roman", serif;
    color: var(--ink);
    background: #f2f2f2;
    line-height: 1.85;
    font-size: 16px;
  }
  .page {
    max-width: 860px;
    margin: 24px auto;
    background: var(--paper);
    padding: 56px 64px;
    box-shadow: 0 1px 6px rgba(0,0,0,0.08);
  }
  h1 {
    font-size: 22px;
    text-align: center;
    line-height: 1.5;
    margin-bottom: 24px;
    font-weight: 700;
  }
  .abstract, .keywords {
    font-size: 15px;
    text-align: justify;
    margin-bottom: 10px;
  }
  .abstract b, .keywords b { font-weight: 700; }
  h2 {
    font-size: 17px;
    margin: 28px 0 12px;
    color: var(--accent);
    font-weight: 700;
  }
  h3 {
    font-size: 15.5px;
    margin: 18px 0 8px;
    font-weight: 700;
  }
  p {
    text-align: justify;
    text-indent: 2em;
    margin-bottom: 8px;
  }
  p.no-indent { text-indent: 0; }
  table {
    border-collapse: collapse;
    width: 100%;
    margin: 14px 0;
    font-size: 14px;
  }
  th, td {
    border: 1px solid var(--rule);
    padding: 6px 10px;
    text-align: center;
  }
  th { background: #f0f4f8; font-weight: 700; }
  ol, ul { padding-left: 2.5em; margin-bottom: 8px; }
  li { text-align: justify; margin-bottom: 4px; }
  blockquote {
    border-left: 3px solid var(--accent);
    padding: 6px 14px;
    margin: 14px 0;
    background: #f7f9fb;
    color: var(--muted);
    font-size: 14px;
  }
  .refs p { text-indent: 0; font-size: 14px; margin-bottom: 4px; }
  .table-cap {
    text-align: center;
    font-size: 14px;
    color: var(--muted);
    text-indent: 0;
    margin: 10px 0 2px;
  }
"""


def esc(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def inline(s: str) -> str:
    """行内格式：**粗体** -> <b>；R\\* -> R*；代码 `x` -> <code>。"""
    s = esc(s)
    s = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", s)
    s = re.sub(r"`(.+?)`", r"<code>\1</code>", s)
    s = s.replace("R\\*", "R*")
    return s


def table_html(rows: list[list[str]]) -> str:
    head = rows[0]
    body = rows[1:]
    out = ["<table>", "<thead><tr>"]
    for c in head:
        out.append(f"<th>{inline(c.strip())}</th>")
    out.append("</tr></thead><tbody>")
    for r in body:
        out.append("<tr>")
        for c in r:
            out.append(f"<td>{inline(c.strip())}</td>")
        out.append("</tr>")
    out.append("</tbody></table>")
    return "\n".join(out)


def parse_table_block(lines: list[str]) -> str:
    rows = []
    for ln in lines:
        ln = ln.strip()
        if not ln.startswith("|"):
            continue
        cells = [c for c in ln.strip("|").split("|")]
        if all(set(c.strip()) <= set("-: ") for c in cells):
            continue  # 分隔行
        rows.append(cells)
    return table_html(rows) if rows else ""


def main():
    text = MD.read_text(encoding="utf-8")
    lines = text.splitlines()

    html: list[str] = []
    html.append('<!DOCTYPE html>\n<html lang="zh-CN">\n<head>')
    html.append('<meta charset="UTF-8">')
    html.append('<meta name="viewport" content="width=device-width, initial-scale=1.0">')
    html.append("<title>面向低空监管的无人机双窄带通道语义保障型联合资源分配方法</title>")
    html.append(f"<style>{CSS}</style>\n</head>\n<body>\n<div class=\"page\">")

    i = 0
    n = len(lines)
    title_done = False
    in_refs = False
    tbl_buf: list[str] = []

    def flush_table():
        nonlocal tbl_buf
        if tbl_buf:
            t = parse_table_block(tbl_buf)
            if t:
                html.append(t)
            tbl_buf = []

    while i < n:
        ln = lines[i]
        s = ln.strip()

        # 表格缓冲
        if s.startswith("|"):
            tbl_buf.append(s)
            i += 1
            continue
        flush_table()

        if not s:
            i += 1
            continue

        # 标题
        if s.startswith("# ") and not title_done:
            html.append(f"  <h1>{inline(s[2:].strip())}</h1>\n")
            title_done = True
            i += 1
            continue

        # 摘要 / 关键词
        if s.startswith("摘要："):
            html.append(f'  <div class="abstract"><b>摘要：</b>{inline(s[3:].strip())}</div>\n')
            i += 1
            continue
        if s.startswith("关键词："):
            html.append(f'  <div class="keywords"><b>关键词：</b>{inline(s[4:].strip())}</div>\n')
            i += 1
            continue

        # 参考文献区
        if s.startswith("# 参考文献"):
            in_refs = True
            html.append('  <h2>参考文献</h2>\n  <div class="refs">\n')
            i += 1
            continue

        if in_refs:
            m = re.match(r"\[(\d+)\]\s*(.+)", s)
            if m:
                html.append(f'  <p>[{m.group(1)}] {inline(m.group(2))}</p>')
            else:
                html.append(f"  <p>{inline(s)}</p>")
            i += 1
            continue

        # 二三级标题
        if s.startswith("### "):
            html.append(f"  <h3>{inline(s[4:].strip())}</h3>\n")
            i += 1
            continue
        if s.startswith("## "):
            html.append(f"  <h2>{inline(s[3:].strip())}</h2>\n")
            i += 1
            continue

        # 表标题行（**表 N xxx**）
        if re.match(r"\*\*表\s*\d+", s):
            html.append(f'  <p class="table-cap">{inline(s)}</p>\n')
            i += 1
            continue

        # 有序列表
        if re.match(r"^\d+\.\s", s):
            items = []
            while i < n and re.match(r"^\d+\.\s", lines[i].strip()):
                items.append(f"    <li>{inline(re.sub(r'^\d+\.\s+', '', lines[i].strip()))}</li>")
                i += 1
            html.append("  <ol>\n" + "\n".join(items) + "\n  </ol>\n")
            continue

        # 普通段落
        html.append(f"  <p>{inline(s)}</p>\n")
        i += 1

    flush_table()
    html.append('  </div>\n</div>\n</body>\n</html>')

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(html), encoding="utf-8")
    print("生成:", OUT)
    print("行数:", len(html))
    # 校验表格与关键内容
    txt = OUT.read_text(encoding="utf-8")
    print("表格数:", txt.count("<table>"))
    print("h2 数:", txt.count("<h2>"))
    print("h3 数:", txt.count("<h3>"))
    print("参考文献条数:", txt.count('<div class="refs">') and len(re.findall(r'<p>\[\d+\]', txt)))


if __name__ == "__main__":
    main()
