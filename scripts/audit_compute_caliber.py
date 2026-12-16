# -*- coding: utf-8 -*-
"""一次性口径审计：核验算力口径在各交付物中是否一致。"""
import io
import json
import sys

from docx import Document

ROOT = r"C:\Users\Administrator\WorkBuddy\博士论文"

OLD_PHI = ["(0.277, 0.92, 1.0)", "(0.277,0.92,1.0)"]
#: 真废值：1.46 与 0.036 为旧主口径，任何生效文件中都不得出现
BAD = ["1.46 TOPS", "0.036 ms"]
#: 1.459 可作为「t 类全量提炼上界」保留，但所在行必须带上下文说明
UPPER = "1.459 TOPS"
UPPER_CTX = ("全量提炼", "φ=1")
GOOD_TOPS = "0.759"
GOOD_LAT = "0.037"


def upper_without_context(text):
    """返回缺少上界上下文说明的 1.459 段落。

    中文 Markdown 的换行是排版需要，一句话可能跨多行，
    故按空行分隔的段落为单位判断，而非按物理行。
    """
    bad = []
    for block in text.split("\n\n"):
        if UPPER in block and not any(k in block for k in UPPER_CTX):
            bad.append(" ".join(block.split())[:70])
    return bad


def read_text(path):
    return io.open(path, encoding="utf-8").read()


def docx_text(path):
    doc = Document(path)
    parts = [p.text for p in doc.paragraphs]
    for tb in doc.tables:
        for row in tb.rows:
            parts.append("\t".join(c.text for c in row.cells))
    return "\n".join(parts)


def count_all(s, keys):
    return sum(s.count(k) for k in keys)


CASES = [
    ("v4 md", ROOT + r"\output\4f332dd1-9125-4525-9e0e-31dbbb7e3c22\stage1\final_draft.md", "text"),
    ("v4 html", ROOT + r"\output\4f332dd1-9125-4525-9e0e-31dbbb7e3c22\stage2\formatted-开题报告v4.html", "text"),
    ("v4 docx", ROOT + r"\output\4f332dd1-9125-4525-9e0e-31dbbb7e3c22\stage3\面向低空监管_无人机极窄带语义通信_开题报告_v4.docx", "docx"),
    ("W3.6 doc", ROOT + r"\uavsc\docs\W3.6_端侧语义提炼.md", "text"),
    ("W4.6 doc", ROOT + r"\uavsc\docs\W4.6_假设检验报告.md", "text"),
    ("README", ROOT + r"\uavsc\README.md", "text"),
    ("w5_opt.yaml", ROOT + r"\uavsc\params\w5_opt.yaml", "text"),
    ("w46 script", ROOT + r"\uavsc\scripts\w46_hypotheses.py", "text"),
    ("w36 script", ROOT + r"\uavsc\scripts\w36_extract.py", "text"),
    ("kt-liti s1", ROOT + r"\output\kt-liti-20261030\stage1\final_draft.md", "text"),
    ("kt-liti src", ROOT + r"\output\kt-liti-20261030\working\source.md", "text"),
    ("kt-chuangxin s1", ROOT + r"\output\kt-chuangxin-20261030\stage1\final_draft.md", "text"),
    ("kt-chuangxin src", ROOT + r"\output\kt-chuangxin-20261030\working\source.md", "text"),
    ("kt-fangan s1", ROOT + r"\output\kt-fangan-20261030\stage1\final_draft.md", "text"),
    ("kt-neirong s1", ROOT + r"\output\kt-neirong-20261030\stage1\final_draft.md", "text"),
]

print("%-18s %6s %6s %8s %8s  %s" % ("文件", "0.759", "0.037", "旧φ", "1.46/0.036", "判定"))
print("-" * 78)
bad_files = []
for name, path, kind in CASES:
    s = read_text(path) if kind == "text" else docx_text(path)
    n_tops = s.count(GOOD_TOPS)
    n_lat = s.count(GOOD_LAT)
    n_old = count_all(s, OLD_PHI)
    n_bad = count_all(s, BAD)
    no_ctx = upper_without_context(s)
    verdict = "OK" if (n_old == 0 and n_bad == 0 and not no_ctx) else "CHECK"
    if verdict != "OK":
        bad_files.append(name)
    print("%-18s %6d %6d %8d %8d  %s" % (name, n_tops, n_lat, n_old, n_bad, verdict))
    for line in no_ctx:
        print("      缺上界上下文: %s" % line)

print()
h = json.load(io.open(ROOT + r"\uavsc\result\tables\w46_hypotheses.json", encoding="utf-8"))["H3"]
print("json H3: tops=%.4f  threshold=%.1f  holds=%s" % (h["tops"], h["threshold"], h["holds"]))
print("待核文件:", bad_files if bad_files else "无")
sys.exit(1 if bad_files else 0)
