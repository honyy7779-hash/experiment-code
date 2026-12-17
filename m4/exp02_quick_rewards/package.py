from pathlib import Path
import markdown,zipfile
root=Path(__file__).resolve().parent
body=markdown.markdown((root/'REPORT.md').read_text(),extensions=['tables'])
html='''<!DOCTYPE html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>模块四轻量验证</title>
<style>body{max-width:1040px;margin:38px auto;padding:0 20px;font:16px/1.7 system-ui,sans-serif;color:#193448}
table{font-size:15px;width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums;white-space:nowrap}
th,td{padding:9px 12px;border-bottom:1px solid #dae3eb}th{color:white;background:#174960}
tr:nth-child(even){background:#f0f6f8}h1,h2{line-height:1.3;color:#123b52}h2{margin-top:32px}
li{margin-bottom:10px}section{overflow-x:auto}small{color:#196963;font-weight:650;letter-spacing:1px}
@media print{body{margin:0;font-size:12px}table{font-size:11px}th,td{padding:5px}th{color:#111}section{break-inside:avoid}}
</style><body><small>MULTIDISMANTLER　/　实验记录　2026-12-16</small>'''+body.replace('<table>','<section><table>').replace('</table>','</table></section>')+'</body></html>'
out=Path('/mnt/data')
out.mkdir(exist_ok=True,parents=True)
(out/'module4_quick.html').write_text(html)
with zipfile.ZipFile(out/'module4_quick_results.zip','w',zipfile.ZIP_DEFLATED) as archive:
    for pattern in ('*.md','*.csv','*.txt','*.log','*/*.json','*/*.csv','*/seconds','report.py'):
        for p in root.glob(pattern):archive.write(p,p.relative_to(root))
    archive.write(out/'module4_quick.html','module4_quick.html')
