"""博士大论文 md -> 学术版式 HTML（章节体，支持中英摘要/目录/插图）。

用法：python w9_thesis_md2html.py [md路径] [html输出路径]
"""
import re
import sys
from pathlib import Path

BASE = Path(r"C:/Users/Administrator/WorkBuddy/博士论文")
MD = BASE / "output/w9p1/thesis_full.md"
OUT = BASE / "output/w9p1/stage2/formatted-博士论文.html"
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
    line-height: 1.9;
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
    line-height: 1.6;
    margin-bottom: 28px;
    font-weight: 700;
  }
  h2.chapter {
    font-size: 19px;
    margin: 40px 0 16px;
    color: var(--accent);
    font-weight: 700;
    border-bottom: 2px solid var(--accent);
    padding-bottom: 6px;
    text-align: center;
  }
  h2.plain {
    font-size: 17px;
    margin: 28px 0 12px;
    color: var(--accent);
    font-weight: 700;
  }
  h3 {
    font-size: 15.5px;
    margin: 20px 0 8px;
    font-weight: 700;
  }
  h4 {
    font-size: 15px;
    margin: 14px 0 6px;
    font-weight: 700;
    color: #333;
  }
  p { text-align: justify; text-indent: 2em; margin-bottom: 8px; }
  .abstract, .keywords, .abstract-en, .keywords-en {
    font-size: 15px;
    text-align: justify;
    margin-bottom: 10px;
  }
  .abstract b, .keywords b, .abstract-en b, .keywords-en b { font-weight: 700; }
  .abstract-en { text-indent: 0; }
  .toc {
    background: #f7f9fb;
    border: 1px solid var(--rule);
    padding: 18px 26px;
    margin: 20px 0 32px;
  }
  .toc p { text-indent: 0; margin-bottom: 4px; font-size: 15px; }
  table {
    border-collapse: collapse;
    width: 100%;
    margin: 14px 0;
    font-size: 13.5px;
  }
  th, td { border: 1px solid var(--rule); padding: 6px 8px; text-align: center; }
  th { background: #f0f4f8; font-weight: 700; }
  ol, ul { padding-left: 2.5em; margin-bottom: 8px; }
  li { text-align: justify; margin-bottom: 4px; }
  .refs p { text-indent: 0; font-size: 14px; margin-bottom: 4px; }
  .table-cap {
    text-align: center;
    font-size: 14px;
    color: var(--muted);
    text-indent: 0;
    margin: 12px 0 2px;
    font-weight: 700;
  }
  figure { margin: 16px 0; text-align: center; }
  figure img { max-width: 100%; border: 1px solid var(--rule); }
  figcaption {
    text-align: center;
    font-size: 14px;
    color: var(--muted);
    margin-top: 6px;
    text-indent: 0;
  }
  .placeholder {
    border: 1px dashed var(--accent);
    background: #f7f9fb;
    color: var(--muted);
    padding: 10px 16px;
    font-size: 14px;
    text-indent: 0;
  }
"""


def esc(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def inline(s: str) -> str:
    s = esc(s)
    s = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", s)
    s = re.sub(r"`(.+?)`", r"<code>\1</code>", s)
    s = s.replace("R\\*", "R*")
    return s


def table_html(rows: list[list[str]]) -> str:
    head, body = rows[0], rows[1:]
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
            continue
        rows.append(cells)
    return table_html(rows) if rows else ""


def main():
    text = MD.read_text(encoding="utf-8")
    lines = text.splitlines()

    html: list[str] = []
    html.append('<!DOCTYPE html>\n<html lang="zh-CN">\n<head>')
    html.append('<meta charset="UTF-8">')
    html.append('<meta name="viewport" content="width=device-width, initial-scale=1.0">')
    html.append("<title>面向低空监管的无人机极窄带语义感知资源分配与端侧语义提炼方法研究</title>")
    html.append(f"<style>{CSS}</style>\n</head>\n<body>\n<div class=\"page\">")

    i, n = 0, len(lines)
    title_done = False
    in_refs = False
    in_toc = False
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

        if s.startswith("|"):
            tbl_buf.append(s)
            i += 1
            continue
        flush_table()

        if not s:
            i += 1
            continue

        # 插图：![图 2-1 说明](../assets/x.png)
        m = re.match(r"!\[(.+?)\]\((.+?)\)", s)
        if m:
            cap, src = m.group(1).strip(), m.group(2).strip()
            if src.startswith(("../", "./")) or not src.startswith(("/", "C:")):
                # 相对路径一律解析为绝对路径（html-to-docx 对相对路径会静默丢图）
                src = str((MD.parent / src).resolve()).replace("\\", "/")
            html.append(f'  <figure>\n    <img src="{esc(src)}" alt="{esc(cap)}">\n'
                        f'    <figcaption>{inline(cap)}</figcaption>\n  </figure>\n')
            i += 1
            continue

        # 大标题（仅第一个 # ）
        if s.startswith("# ") and not title_done:
            html.append(f"  <h1>{inline(s[2:].strip())}</h1>\n")
            title_done = True
            i += 1
            continue

        # 摘要 / 关键词（中英）
        if s.startswith("摘要："):
            html.append(f'  <div class="abstract"><b>摘要：</b>{inline(s[3:].strip())}</div>\n')
            i += 1
            continue
        if s.startswith("关键词："):
            html.append(f'  <div class="keywords"><b>关键词：</b>{inline(s[4:].strip())}</div>\n')
            i += 1
            continue
        if s.startswith("Abstract："):
            html.append(f'  <div class="abstract-en"><b>Abstract: </b>{inline(s[9:].strip())}</div>\n')
            i += 1
            continue
        if s.startswith("Key words："):
            html.append(f'  <div class="keywords-en"><b>Key words: </b>{inline(s[10:].strip())}</div>\n')
            i += 1
            continue

        # 目录
        if s.startswith("# 目录"):
            in_toc = True
            html.append('  <div class="toc">\n    <p><b>目 录</b></p>\n')
            i += 1
            continue
        if in_toc:
            if s.startswith("#") or s.startswith("##"):
                in_toc = False
                html.append("  </div>\n")
                # 不消费本行，继续走下方分支
            else:
                html.append(f"    <p>{inline(s)}</p>\n")
                i += 1
                continue

        # 参考文献区
        if s.startswith("# 参考文献"):
            in_refs = True
            html.append('  <h2 class="plain">参考文献</h2>\n  <div class="refs">\n')
            i += 1
            continue
        if s.startswith("# 致谢") or s.startswith("# 作者简介"):
            in_refs = False
            html.append(f'  <h2 class="plain">{inline(s[2:].strip())}</h2>\n')
            i += 1
            continue

        if in_refs:
            m = re.match(r"\[(\d+)\]\s*(.+)", s)
            if m:
                html.append(f'  <p>[{m.group(1)}] {inline(m.group(2))}</p>')
            else:
                html.append(f'  <p class="placeholder">{inline(s)}</p>')
            i += 1
            continue

        # 章节标题
        if s.startswith("### "):
            html.append(f"  <h3>{inline(s[4:].strip())}</h3>\n")
            i += 1
            continue
        if s.startswith("## "):
            html.append(f'  <h2 class="chapter">{inline(s[3:].strip())}</h2>\n')
            i += 1
            continue

        # 表标题
        if re.match(r"\*\*表\s*\d+", s):
            html.append(f'  <p class="table-cap">{inline(s)}</p>\n')
            i += 1
            continue

        # 占位说明（致谢/作者简介）
        if s.startswith("（此处为"):
            html.append(f'  <p class="placeholder">{inline(s)}</p>\n')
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

        html.append(f"  <p>{inline(s)}</p>\n")
        i += 1

    flush_table()
    if in_toc:
        html.append("  </div>\n")
    html.append('  </div>\n</div>\n</body>\n</html>')

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(html), encoding="utf-8")
    print("生成:", OUT)
    txt = OUT.read_text(encoding="utf-8")
    print("表格数:", txt.count("<table>"))
    print("章节数:", txt.count('<h2 class="chapter">'))
    print("三级标题数:", txt.count("<h3>"))
    print("插图数:", txt.count("<figure>"))
    print("参考文献条数:", len(re.findall(r"<p>\[\d+\]", txt)))
    print("目录块:", txt.count('<div class="toc">'))

if __name__ == "__main__":
    main()
