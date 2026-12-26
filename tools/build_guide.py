"""Render an offline Chinese reading copy of README.md. Requires markdown-it-py.
Only trusted project Markdown is used. The two diagrams use fixed layouts.
SPDX-License-Identifier: AGPL-3.0-only
"""
from pathlib import Path
from html import escape
import re
from markdown_it import MarkdownIt

BASE = Path(__file__).resolve().parents[1]
DOC = (BASE/'README.md').read_text('utf8')
PALETTE = {
    'main': ('#f3f0ff', '#6943be', '#2e1d62'),
    'good': ('#e1faf5', '#128574', '#07594d'),
    'warm': ('#fff1e1', '#c46a08', '#81420a'),
    'dark': ('#2e1d62', '#493385', '#ffffff'),
    'pink': ('#fff0f7', '#d52979', '#982060'),
}


def diagram(source, index):
    labels = dict(re.findall(r'([A-Z])[\[{]"([^"]+)"', source))
    tags = re.findall(r'-->\|"([^"]+)"\|', source)
    key = f'd{index}'
    title = ['一段视频如何变成复盘', '一组样本如何成为模型'][index]
    height = (1160, 1235)[index]
    pieces = [f'<svg role="img" aria-label="{title}" viewBox="0 0 1060 {height}" xmlns="http://www.w3.org/2000/svg"><title>{title}</title><defs>']
    for name, (_, color, _) in PALETTE.items():
        pieces.append(f'<marker id="{key}{name}" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0 0L8 4L0 8L2 4Z" fill="{color}"/></marker>')
    pieces.append('</defs>')
    cards, lines, notes = [], [], []
    used = set()

    def box(name, x, y, w, style='main'):
        bg, color, ink = PALETTE[style]
        txt = labels[name]
        used.add(name)
        cards.append(f'<rect x="{x-w/2}" y="{y-29}" width="{w}" height="58" rx="16" fill="{bg}" stroke="{color}" stroke-width="1.6"/>')
        size = min(20, (w-28)/len(txt))
        cards.append(f'<text x="{x}" y="{y+1}" font-size="{size:.2f}" fill="{ink}">{escape(txt)}</text>')

    def arrow(path, style='main', dotted=False):
        color = PALETTE[style][1]
        dash = 'stroke-dasharray="8 6"' if dotted else ''
        lines.append(f'<path d="{path}" {dash} marker-end="url(#{key}{style})" stroke="{color}" stroke-width="2.6" fill="none" stroke-linejoin="round"/>')

    def caption(i, x, y, style):
        notes.append(f'<text x="{x}" y="{y}" fill="{PALETTE[style][1]}" font-size="15.5">{escape(tags[i])}</text>')

    if index == 0:
        box('A',500,52,480,'dark')
        box('B',500,145,510)
        box('C',285,245,433,'good')
        box('D',772,245,453,'warm')
        box('E',285,336,433,'good')
        box('F',285,427,433,'good')
        box('G',500,532,524,'dark')
        box('H',270,636,423,'pink')
        box('I',823,636,389,'warm')
        box('K',823,744,389,'warm')
        box('J',270,829,438,'good')
        box('L',270,921,438,'good')
        box('M',270,1013,384,'pink')
        box('N',270,1105,438,'dark')
        arrow('M500 81V113')
        arrow('M500 174V195H285V213','good')
        arrow('M500 195H772V213','warm')
        arrow('M285 274V304','good')
        arrow('M285 365V395','good')
        arrow('M285 456V481H355V500','good')
        arrow('M772 274V481H645V500','warm')
        arrow('M395 561V606')
        arrow('M482 636H625','pink')
        caption(0,555,619,'pink')
        arrow('M823 607V532H765','warm',True)
        arrow('M270 665V797','good')
        caption(1,304,785,'good')
        arrow('M385 665V744H625','warm')
        caption(2,504,727,'warm')
        arrow('M823 773V829H492','warm')
        arrow('M270 858V889','good')
        arrow('M270 950V981','good')
        arrow('M462 1013H1033V484H731V500','main',True)
        caption(3,740,988,'main')
        arrow('M270 1042V1073')
        caption(4,312,1060,'good')
    else:
        box('V',513,50,540,'dark')
        box('H',513,140,540)
        box('P',513,230,540)
        box('R',355,326,521,'pink')
        box('U',835,326,316,'warm')
        box('B',267,462,433,'good')
        box('C',732,462,437,'good')
        box('S',495,565,554,'dark')
        box('T',495,653,554)
        box('E',495,741,554)
        box('O',495,829,554)
        box('Q',495,917,554,'pink')
        box('J',267,1073,433,'good')
        box('K',732,1073,437,'warm')
        arrow('M513 79V108')
        arrow('M513 169V198')
        arrow('M513 259V282H355V294')
        arrow('M616 326H674','warm')
        caption(0,807,278,'warm')
        arrow('M260 355V430','good')
        caption(1,160,401,'good')
        arrow('M480 355V382H732V430','good')
        caption(2,596,409,'good')
        arrow('M267 491V510H343V533','good')
        arrow('M732 491V510H647V533','good')
        arrow('M495 594V621')
        arrow('M495 682V709')
        arrow('M218 741H70V653H215','main',True)
        caption(3,143,695,'main')
        arrow('M495 770V797')
        arrow('M495 858V885')
        arrow('M495 946V978H267V1041','good')
        caption(4,159,1013,'good')
        arrow('M495 978H732V1041','warm')
        caption(5,839,1013,'warm')
        arrow('M732 1102V1149H1026V140H786','main',True)
    if used != set(labels) or len(lines) != source.count('-->') or len(tags) != len(notes):
        raise ValueError('The flowchart changed. Update the offline reading layout.')
    pieces.extend(lines+cards+notes+['</svg>'])
    return '<figure><figcaption>'+title+'</figcaption><div class="map">'+''.join(pieces)+'</div></figure>'


def render():
    md = MarkdownIt('commonmark', {'html':False}).enable('table')
    tokens = md.parse(DOC)
    chapters, seen = [], set()
    index = 0
    for i,t in enumerate(tokens):
        if t.type == 'heading_open' and t.tag in ('h2','h3'):
            title = tokens[i+1].content
            anchor = re.sub(r'[^\w\u4e00-\u9fff-]+','-',title).strip('-').lower()
            if anchor in seen:
                raise ValueError(anchor)
            seen.add(anchor)
            t.attrSet('id',anchor)
            if t.tag == 'h2':
                chapters.append(f'<a href="#{anchor}"><b>{len(chapters)+1:02d}</b>{escape(title)}</a>')
        if t.type == 'fence' and t.info == 'mermaid':
            t.content = diagram(t.content,index)
            t.type = 'html_block'
            index += 1
    if index != 2:
        raise ValueError('Expected two diagrams.')
    content = md.renderer.render(tokens, md.options, {})
    content = content.replace('<table>', '<div class="tablewrap"><table>').replace('</table>', '</table></div>')
    return ''.join(chapters), content

STYLE = """
:root{--ink:#281d4f;--accent:#5c38ae;--muted:#675f85;--paper:#f7f6fc;--rule:#e3dff0}
*{box-sizing:border-box}
html{scroll-padding-top:25px}
body{margin:0;font-family:"Segoe UI","Microsoft YaHei UI","PingFang SC",sans-serif;color:var(--ink);background:var(--paper);line-height:1.86;font-size:16px;overflow-wrap:anywhere}
a{color:var(--accent);text-decoration-color:#b9a6e9;text-underline-offset:4px}a:hover{color:#b31561}
header{display:flex;align-items:center;gap:14px;background:#211540;color:white;margin:0;padding:18px max(calc((100% - 1290px)/2),4%);font-weight:750;font-size:23px;letter-spacing:-.5px}
header span{font:600 13px Consolas,monospace;border:1px solid #a28cca;border-radius:15px;padding:5px 11px;color:#e3d5ff}
header a{font-size:14px;letter-spacing:0;color:#fff}header a:first-of-type{margin-left:auto}header a:hover{color:#ffb4d9}
.ring{height:31px;width:31px;border:5px solid #ff57ae;border-radius:50%;background:radial-gradient(circle,#31e2dd 0 36%,white 40% 54%,transparent 55%)}
.wrap{width:min(1290px,92%);margin:32px auto 80px;display:grid;grid-template-columns:244px minmax(0,1fr);gap:34px}
nav{position:sticky;top:20px;align-self:start;padding:12px 0;max-height:95vh;overflow:auto}
nav p{color:var(--muted);font-weight:700;font-size:12px;letter-spacing:2.1px;margin:4px 0 12px 13px}nav a{display:flex;gap:11px;align-items:baseline;text-decoration:none;color:var(--ink);font-weight:650;font-size:15px;padding:10px 12px;border-radius:10px;line-height:1.54}nav b{font:600 13px Consolas,monospace;color:#8867ca}nav a:hover{background:#ede7fb}
nav footer{margin:15px 12px;border-top:1px solid var(--rule);padding-top:14px;font-size:13px;color:var(--muted)}
main{background:#fff;border:1px solid var(--rule);border-radius:24px;padding:42px clamp(26px,4.1vw,58px);min-width:0;box-shadow:0 10px 36px #2b165606}
h1,h2,h3{font-weight:800;line-height:1.36;text-wrap:balance}
h1{font-size:clamp(35px,4vw,51px);letter-spacing:-1.1px;margin:4px 0 20px;color:#2b1757}
h2{font-size:29px;letter-spacing:-.3px;margin:58px 0 22px;border-top:1px solid var(--rule);padding-top:32px}
h2::before{content:"";display:inline-block;vertical-align:-2px;height:27px;margin-right:13px;border-left:6px solid #f24b9e;border-radius:10px}h3{font-size:21px;margin:30px 0 16px}
p{margin:12px 0 19px}h1+p{font-size:18px;line-height:1.95}h1+p+p{font-size:15px;line-height:2.35}
blockquote{margin:24px 0;background:#f4f0fc;padding:8px 24px;border-left:4px solid #8954d8;border-radius:0 15px 15px 0}
strong{color:#351d70}ul,ol{padding-left:24px}li{margin:10px 0;padding-left:5px}li::marker{font-weight:800;color:#7948bf}
code{font: .91em/1.7 Consolas,"Microsoft YaHei UI",monospace;letter-spacing:0;padding:2px 5px;background:#f0eef8;border-radius:5px;color:#462587}
pre{background:#211c39;line-height:1.65;padding:18px 22px;border-radius:13px;overflow:auto;color:#faf9ff}
pre code{font-size:14px;color:inherit;letter-spacing:0;padding:0;background:transparent}pre:has(.language-powershell)::before{content:"POWERSHELL";display:block;font:700 11.5px/2.2 Consolas,monospace;color:#90e2d9;letter-spacing:1px}
.tablewrap{border:1px solid #dcd7ee;border-radius:14px;overflow:auto;margin:22px 0}
table{border-collapse:collapse;min-width:min(680px,98vw);width:100%;font-size:14.5px;line-height:1.66}
th,td{padding:12px 14px;border-bottom:1px solid #e8e3f3;vertical-align:top;text-align:left}
th{background:#332456;color:#fff;white-space:nowrap}td[style*="right"]{font-variant-numeric:tabular-nums;white-space:nowrap}
tbody tr:nth-child(even){background:#f8f7fd}tbody tr:last-child td{border:0}tbody tr:hover{background:#f1ecfb}
figure{margin:25px 0;padding:10px 12px;background:#fcfbff;border:1px solid var(--rule);border-radius:18px}
figcaption{padding:10px 14px;color:var(--accent);font-size:16px;font-weight:800}
.map{overflow:auto}.map svg{width:100%;display:block;min-width:720px}
svg text{font-family:"Microsoft YaHei UI","PingFang SC",sans-serif;font-weight:700;dominant-baseline:central;text-anchor:middle}
.to-top{display:block;text-align:right}
@media(max-width:1060px){.wrap{grid-template-columns:minmax(0,1fr);gap:5px;margin-top:12px}nav{position:static;display:flex;gap:4px;max-height:none;white-space:nowrap;overflow-x:auto}nav p,nav footer{display:none}nav a{flex:none;background:#eeeafa;font-size:14px;padding:8px 12px}}
@media(max-width:690px){body{font-size:15px}header{gap:9px;font-size:19px;padding:14px 4%}header span{font-size:11px}header a{font-size:12px}.ring{width:24px;height:24px;border:4px solid #ff57ae}.wrap{width:96%}main{padding:24px 17px;border-radius:17px}h1{font-size:30px}h1+p{font-size:16px}h2{font-size:22px;margin-top:37px;padding-top:24px}h3{font-size:18px}blockquote{padding:3px 14px}th,td{padding:10px}table{min-width:620px}figure{margin:14px 0;padding:3px 5px}figcaption::after{content:" · 左右滑动查看";font-size:11px;font-weight:500}}
@media print{.wrap{display:block;width:100%;margin:0}body{font-size:10pt;background:white}header,nav,.to-top{display:none}main,figure{border:0;box-shadow:none;padding:0}h1{font-size:24pt}h2,h3{break-after:avoid}tr,pre,figure{break-inside:avoid}.tablewrap,.map,pre{overflow:visible}pre code{white-space:pre-wrap;color:black}table{min-width:0;font-size:9pt}td,th{padding:5px}th{color:black;white-space:normal}.map svg{min-width:0;max-height:227mm}}
"""


def build():
    nav,body = render()
    return f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="referrer" content="no-referrer">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
<title>NoteScope v1.0.1.4 · 使用与训练指南</title>
<style>{STYLE}</style></head><body id="top">
<header><i class="ring" aria-hidden="true"></i>NoteScope<span>v1.0.1.4</span><a href="models/">模型目录</a><a href="README.md">Markdown</a></header>
<div class="wrap"><nav aria-label="目录"><p>使用与训练指南</p>{nav}
<footer>Windows · macOS · Linux<br>页面和图表可离线阅读。</footer></nav>
<main>{body}<a class="to-top" href="#top">回到顶部 ↑</a></main></div>
</body></html>
"""


if __name__ == '__main__':
    (BASE/'README.html').write_text(build(), 'utf8', newline='\n')
