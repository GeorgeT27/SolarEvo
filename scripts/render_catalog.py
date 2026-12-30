"""Regenerate the historic 30-paper preview from its corpus and retrieval report."""

import argparse
import json
import html
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import solarevo_kb  # noqa: E402, F401
from solarevo.paper_rag import load_papers  # noqa: E402

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("root", type=Path)
parser.add_argument("--out", required=True, type=Path)
args = parser.parse_args()
root = args.root
if args.out.exists():
    parser.error("Use a new HTML output path")
args.out.parent.mkdir(parents=True, exist_ok=True)
data = json.loads((root / "verification.json").read_text())
cases = json.loads((root / "cases.json").read_text())
papers = {p.paper_id: p for p in load_papers([root / "papers"])}
esc = html.escape
urls = {
    "dropout": "https://www.jmlr.org/papers/v15/srivastava14a.html",
    "revin": "https://openreview.net/pdf?id=cGDAkQo1C0p",
    "fforma": "https://www.sciencedirect.com/science/article/pii/S0169207019300895",
    "solar_quantile": "https://www.mdpi.com/1996-1073/10/10/1591",
    "clear_sky_index": "https://www.mdpi.com/1996-1073/13/11/3005",
    "weather_ensemble": "https://www.mdpi.com/1996-1073/15/11/4171",
    "issued_profile_residual": "https://www.mdpi.com/3043-1336/1/1/3",
    "peak_attention": "https://www.mdpi.com/2079-9292/15/5/1019",
}
names = {
    "pv_post": "光伏集合预报校准",
    "solar_emos": "分时效辐照度校准",
    "quantile_super": "分位数集成",
    "pv_combo": "分时效组合预报",
    "autopv": "AutoPV",
    "solar_ramps": "光伏爬坡事件",
    "revin": "RevIN",
    "nonstationary": "非平稳 Transformer",
    "dropout": "Dropout",
    "sparse_moe": "稀疏专家路由",
    "dilate": "DILATE",
    "fredf": "FreDF",
    "fforma": "FFORMA",
    "fraug": "FrAug",
    "cora": "CoRA",
    "exo_dropout": "外生通道遮蔽",
    "clear_sky_index": "晴空指数",
    "weather_ensemble": "天气分组集成",
    "solar_quantile": "太阳辐照度分位数",
    "issued_profile_residual": "整窗预报残差修正",
    "peak_attention": "高出力时序注意力",
    "timexer": "TimeXer",
    "tft": "TFT",
    "timesnet": "TimesNet",
    "dlinear": "DLinear",
    "autoformer": "Autoformer",
    "itransformer": "iTransformer",
    "patchtst": "PatchTST",
    "fedformer": "FEDformer",
    "informer": "Informer",
}
if set(names) != set(papers):
    raise ValueError("需要原始 30 篇语料")


def links(ids):
    return "　".join(f'<a href="#p-{esc(k)}">{esc(names[k])}</a>' for k in ids)


out = [
    """<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>SolarEvo · 离线方法库</title>
<style>
*{box-sizing:border-box}html{scroll-padding-top:28px}body{margin:0;background:#f3f6f6;color:#17303b;font:16px/1.7 system-ui,"PingFang SC","Microsoft YaHei",sans-serif}header{background:#0d3442;color:#f8fcfd;padding:38px 0 36px;border-bottom:4px solid #e3af54}main,header div,footer{width:min(1080px,92%);margin:auto}header small{letter-spacing:1.8px;color:#8fdbd5;font-weight:650}h1{font-size:clamp(30px,4.7vw,47px);margin:10px 0 4px;line-height:1.25}header p{color:#d8e8ec;margin:8px 0 0}h2{font-size:24px;margin:32px 0 8px}p{margin:5px 0 10px}a{color:#006a65;text-decoration-thickness:1px;text-underline-offset:4px}a:hover{color:#9b4806}code,.tag{color:#506570;font:13px/1.55 ui-monospace,monospace;overflow-wrap:anywhere}section,article{background:white;border:1px solid #d7e2e5;border-radius:10px;overflow:hidden}section{margin-top:18px}section>div{display:grid;grid-template-columns:26% 45% 29%;padding:13px 19px;gap:0;align-items:center;border-top:1px solid #e1e8e8}section>div:first-child{background:#e1eeed;border:0}section small{font-size:14px;line-height:1.65;padding-right:18px;color:#435661}section a{display:inline-block;font-weight:550;font-size:15px}section b{line-height:1.4;font-size:16px}aside{padding:14px 19px;background:#fff4dc;border-left:4px solid #d09634;margin:16px 0;font-size:15px}.grid{display:grid;grid-template-columns:1fr 1fr;gap:14px}article{display:flex;flex-direction:column;padding:20px 23px;scroll-margin-top:8px}article:target{border-color:#087c79;box-shadow:0 0 0 3px #86cfc6}article h3{margin:4px 0;font-size:21px}article .title{font-size:14px;line-height:1.43;font-weight:500;color:#536673}article .title a{color:inherit}article strong{color:#035f5c;white-space:nowrap}article .line{font-size:15px;display:flex;gap:12px;margin:4px 0}article .foot{border-top:1px solid #e1ebea;padding-top:10px;margin-top:auto;font-size:13px;color:#4e5f68}.foot a{float:right}article .sub{flex:1;margin:4px 0 14px}details{margin:12px 0;color:#51606a;font-size:14px}summary{cursor:pointer;color:#006a65;font-weight:600}footer{margin:30px auto 60px;color:#546571}a:focus-visible,summary:focus-visible{outline:3px solid #d6962a}
@media(max-width:800px){.grid{grid-template-columns:1fr}section>div{grid-template-columns:1fr;gap:4px}section>div:first-child{display:none}section br{display:none}code{margin-left:10px}article{padding:16px}header{padding:25px 0}body{font-size:15px}}@media print{body{background:#fff}article{break-inside:avoid}a{color:#183641}}
</style></head><body>
<header><div><small>SOLAREVO　 /　 OFFLINE RAG　 ·　 01</small><h1>光伏预测离线方法库</h1>
<p>30 篇论文　·　11 类诊断　·　55 条已核实引用　·　开发版 96b2c2e</p></div></header>
<main><h2 id="index">按诊断查方法</h2>
<p>点击方法名查看对应卡片。下表来自本地索引的单症状检索，每行都从新的 episode 开始。线上论文链接仅在点击时访问。</p>
<section><div><b>诊断症状</b><b>可观察的现象</b><b>前两项结果，按排序列出</b></div>"""
]
order = []
for s in [
    "ramp_late",
    "ramp_amplitude",
    "day_two_decay",
    "worse_than_hint",
    "steady_sky_level",
    "mean_bias",
    "peak_bias",
    "daily_residual",
    "unused_input",
    "overfitting",
    "regime_conflict",
]:
    case = cases[s]
    pair = data["default"]["top2"][s]
    order.extend(pair)
    out.append(
        f"<div><b>{esc(case['label'])}<br><code>{s}</code></b><small>{esc(case['example'])}</small><span>{links(pair)}</span></div>"
    )
out.append("""</section><aside><b>如何理解这些结果</b>　预设候选与语料一起编写。带标签的 22 项均符合预设，去掉标签后为 19 项。9 篇尚无库内引文连接。当前前两项都来自关键词检索，尚未验证实站预测收益。</aside>
<h2>全部方法卡</h2>
<p>“机制”概括公开论文。“试验”和“检查”是面向 M6 的建议。涉及七天历史和两天预测时，假设每 15 分钟一步。可用浏览器的查找功能搜索名称或关键词。</p><div class="grid">""")
for i, k in enumerate(dict.fromkeys(order + sorted(papers)), 1):
    p = papers[k]
    url = "https://arxiv.org/abs/" + p.arxiv_id if p.arxiv_id else urls[k]
    out.append(
        f'<article id="p-{esc(k)}"><div class="tag">{i:02}　/　{esc(k)}　·　{p.year}</div><h3>{esc(names[k])}</h3><p class="title"><a href="{esc(url)}" target="_blank" rel="noopener noreferrer">{esc(p.title)} ↗</a></p><div class="sub">'
    )
    for line in p.digest.splitlines():
        role, value = line.split("｜", 1)
        out.append(f'<div class="line"><strong>{role}</strong><span>{esc(value)}</span></div>')
    out.append(
        '<details><summary>研究范围与关联论文</summary><p lang="en">' + esc(p.experiments_text) + "</p>"
    )
    out.append("模型区域　" + esc(" / ".join(r.value for r in p.regions)))
    if p.cites:
        out.append("<p>引用　" + links(p.cites) + "</p>")
    cited_by = [a.paper_id for a in papers.values() if k in a.cites]
    if cited_by:
        out.append("<p>被引　" + links(cited_by) + "</p>")
    out.append(
        '</details></div><div class="foot"><a href="#index">回到索引 ↑</a>'
        + esc(" · ".join(cases[s.value]["label"] for s in p.symptoms))
        + "</div></article>"
    )
out.append(
    "</div></main><footer>本页是随库提供的离线快照。更新语料后，使用 verify.py 查看最新检索结果。</footer></body></html>"
)
args.out.write_text("\n".join(out), encoding="utf-8")
