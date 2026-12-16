from pathlib import Path
import json
r=Path(__file__).parent
rows={row['key']:row for row in json.loads((r/'data/preview.json').read_text())}
page="""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><style>*{box-sizing:border-box}body{background:#fff;color:#183347;margin:0;padding:19px 25px;font:16px/1.5 system-ui,sans-serif;width:1360px}
header{display:flex;justify-content:space-between;align-items:center;font-weight:650;font-size:24px;margin-bottom:14px}small{font-size:16px;color:#466170;font-weight:450}main{display:grid;grid-template-columns:110px repeat(4,296px);column-gap:5px;row-gap:7px;align-items:center}b{font-size:18px}div{position:relative;overflow:hidden;width:296px;height:156px}img{width:512px;height:512px;position:absolute;image-rendering:pixelated}label{font-weight:600;font-size:18px;color:#067364}em{display:block;font-size:15px;font-style:normal;color:#4e6878;font-weight:400}footer{margin-top:11px;color:#506675;font-size:15px}</style>
<header>Qwen-Image-2.1　·　织物缺陷局部对照 <small>全图 LoRA　/　40 步　/　同一行底图、掩膜与随机种子相同</small></header>
<main><b>布种</b><b>洋红标注输入</b><b>AdamW 2k　·　CFG 1</b><b>AdamW 2k　·　CFG 3</b><b>AdamW 8k　·　CFG 3</b>"""
for key,x,y in [('pattern16_273',0,108),('pattern17_310',17,92),('pattern18_380',27,83),('pattern19_490',0,163)]:
 row=rows[key]
 page+=f'<label>布 {row["label"][7:]}<em>#{row["number"]} · {100*row["area"]/65536:.2f}%</em></label>'
 for f in [f'data/pairs/{key}/guide.png',f'adam_2k_sweep/cfg-1/{key}.png',f'adam_2k_sweep/cfg-3/{key}.png',f'adam/cfg-3/{key}.png']:
  assert (r/f).is_file()
  page+=f'<div><img src="{f}" style="left:{-2*x}px;top:{-2*y}px"></div>'
page+='</main><footer>每行取相同位置的 148 × 78 像素区域，放大 2 倍展示。未增强对比度。百分比为整张图的掩膜面积占比。</footer></html>'
(r/'VERSIONS.html').write_text(page)
