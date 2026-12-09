#!/usr/bin/env python3
"""生成 evaluation/index.html —— 单文件, 内联数据, GitHub Pages 零依赖"""
import os, sys, json, glob
from datetime import datetime

EVAL_DIR = sys.argv[1] if len(sys.argv) > 1 else '/workspace/schoolx1-vl/eval_results'
OUT_DIR  = sys.argv[2] if len(sys.argv) > 2 else '/workspace/schoolx1-vl/evaluation'

os.makedirs(OUT_DIR, exist_ok=True)

# ---------- 加载所有评估结果 ----------
all_data = {}
for f in sorted(glob.glob(os.path.join(EVAL_DIR, '*.json'))):
    name = os.path.splitext(os.path.basename(f))[0]
    try:
        all_data[name] = json.load(open(f))
    except Exception as e:
        print(f"⚠️ {f}: {e}")

# ---------- 主指标映射 ----------
METRIC_MAP = {
    'ifeval': ('pass_rate', 'Pass Rate'),
    'infobench': ('avg_score', 'Avg Score'),
    'followbench': ('pass_rate', 'Pass Rate'),
    'cmmmu': ('accuracy', 'Accuracy'),
    'mmbench_cn': ('accuracy', 'Accuracy'),
    'ai2d': ('accuracy', 'Accuracy'),
    'docvqa': ('accuracy', 'Accuracy'),
}
BENCH_LABEL = {
    'ifeval': 'IFEval', 'infobench': 'InfoBench', 'followbench': 'FollowBench',
    'cmmmu': 'CMMMU', 'mmbench_cn': 'MMBench-CN', 'ai2d': 'AI2D', 'docvqa': 'DocVQA',
}
MODEL_LABEL = {
    'base': 'Base', 'qwen3-4b-lora': 'LoRA (r16/s42)',
    'qwen3-4b-lora-r16-s123': 'LoRA (r16/s123)', 'qwen3-4b-lora-r16-s456': 'LoRA (r16/s456)',
    'qwen3-4b-lora-r8-s42': 'LoRA (r8/s42)', 'qwen3-4b-lora-r32-s42': 'LoRA (r32/s42)',
    'qwen3-4b-lora-r64-s42': 'LoRA (r64/s42)',
}

# ---------- 构建表格数据 ----------
models_sorted = sorted(all_data.keys())
benchmarks_all = sorted(set(
    b for m_res in all_data.values() for b in m_res.keys()
    if 'error' not in m_res.get(b, {})
))

table_rows = []
for bench in benchmarks_all:
    metric_key, metric_label = METRIC_MAP.get(bench, ('score', 'Score'))
    row = {'bench': BENCH_LABEL.get(bench, bench), 'bench_raw': bench}
    for m in models_sorted:
        res = all_data.get(m, {}).get(bench, {})
        val = res.get('metrics', {}).get(metric_key)
        row[m] = val
        row[f'{m}_n'] = res.get('metrics', {}).get('n_samples', res.get('metrics', {}).get('n', res.get('metrics', {}).get('total')))
    row['metric_label'] = metric_label
    table_rows.append(row)

# ---------- 汇总 JSON (嵌入 HTML) ----------
summary = {
    'generated_at': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
    'models': models_sorted,
    'model_labels': MODEL_LABEL,
    'benchmarks': benchmarks_all,
    'bench_labels': BENCH_LABEL,
    'metric_map': {k: v[0] for k, v in METRIC_MAP.items()},
    'table_rows': table_rows,
    'raw_data': all_data,
}

data_json = json.dumps(summary, ensure_ascii=False)

# ---------- HTML 模板 ----------
html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>SchoolX · Qwen3-4B LoRA SFT 评估</title>
<script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.0/dist/chart.umd.min.js"></script>
<style>
:root {{
    --c-bg: #ffffff;
    --c-surface: #f8f9fb;
    --c-border: #e4e7ec;
    --c-text: #1a1d23;
    --c-muted: #6b7280;
    --c-primary: #2563eb;
    --c-green: #16a34a;
    --c-red: #dc2626;
    --font: -apple-system, BlinkMacSystemFont, "Segoe UI", "Noto Sans SC", sans-serif;
}}
* {{ box-sizing: border-box; }}
body {{ margin:0; font-family: var(--font); background: var(--c-bg); color: var(--c-text); line-height:1.6; }}
.container {{ max-width: 1100px; margin: 0 auto; padding: 24px 20px; }}
header {{ border-bottom: 1px solid var(--c-border); padding: 16px 0 24px; margin-bottom: 28px; }}
h1 {{ font-size: 24px; font-weight: 700; margin: 0 0 6px; }}
.subtitle {{ color: var(--c-muted); font-size: 13px; margin: 0; }}
.section {{ margin-bottom: 32px; }}
.section h2 {{ font-size: 16px; font-weight: 600; margin: 0 0 12px; padding-bottom: 8px; border-bottom: 2px solid var(--c-primary); display: inline-block; }}

/* 表格 */
.table-wrap {{ overflow-x: auto; border: 1px solid var(--c-border); border-radius: 8px; }}
table {{ width: 100%; border-collapse: collapse; font-size: 14px; }}
th, td {{ padding: 10px 14px; text-align: center; border-bottom: 1px solid var(--c-border); white-space: nowrap; }}
th {{ background: var(--c-surface); font-weight: 600; color: var(--c-muted); font-size: 12px; text-transform: uppercase; letter-spacing: 0.5px; position: sticky; top: 0; }}
td:first-child, th:first-child {{ text-align: left; }}
tbody tr:hover {{ background: #f0f5ff; }}
.best {{ font-weight: 700; color: var(--c-primary); }}
.delta-pos {{ color: var(--c-green); font-weight: 600; }}
.delta-neg {{ color: var(--c-red); font-weight: 600; }}
.n-sample {{ color: var(--c-muted); font-size: 11px; }}

/* 图表 */
.chart-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(320px, 1fr)); gap: 20px; }}
.chart-card {{ background: var(--c-surface); border: 1px solid var(--c-border); border-radius: 10px; padding: 16px; }}
.chart-card h3 {{ font-size: 13px; font-weight: 600; margin: 0 0 10px; color: var(--c-muted); }}
canvas {{ max-height: 260px; }}

/* Badge */
.badge {{ display: inline-block; padding: 2px 8px; border-radius: 10px; font-size: 11px; font-weight: 600; }}
.badge-lora {{ background: #dbeafe; color: #1e40af; }}
.badge-base {{ background: #f3f4f6; color: #4b5563; }}

footer {{ border-top: 1px solid var(--c-border); padding: 16px 0; color: var(--c-muted); font-size: 12px; text-align: center; margin-top: 40px; }}
</style>
</head>
<body>
<div class="container">
<header>
<h1>🎓 SchoolX · Qwen3-4B LoRA SFT 评估</h1>
<p class="subtitle">Generated {summary['generated_at']} · {len(models_sorted)} models × {len(benchmarks_all)} benchmarks</p>
</header>

<!-- 主结果表 -->
<div class="section">
<h2>📊 Main Results</h2>
<div class="table-wrap">
<table id="main-table">
<thead><tr id="table-head"></tr></thead>
<tbody id="table-body"></tbody>
</table>
</div>
</div>

<!-- 图表 -->
<div class="section">
<h2>📈 Benchmark Comparison</h2>
<div class="chart-grid" id="charts"></div>
</div>

<!-- 模型信息 -->
<div class="section">
<h2>🔬 Models Evaluated</h2>
<div id="model-info" style="display:flex;flex-wrap:wrap;gap:12px;"></div>
</div>

<footer>
SchoolX-8.2B · LoRA rank ablation study · Made with ❤️ for AAAI 2026
</footer>
</div>

<script>
const DATA = {data_json};

// ---------- 渲染表头 ----------
const head = document.getElementById('table-head');
const body = document.getElementById('table-body');
let h = '<th>Benchmark</th><th>Metric</th>';
DATA.models.forEach(m => {{
    const label = DATA.model_labels[m] || m;
    const cls = m === 'base' ? 'badge-base' : 'badge-lora';
    h += `<th><span class="badge ${{cls}}">${{label}}</span></th>`;
}});
head.innerHTML = h;

// ---------- 渲染表体 ----------
DATA.table_rows.forEach(row => {{
    const tr = document.createElement('tr');
    let html = `<td><b>${{row.bench}}</b></td><td style="color:var(--c-muted)">${{row.metric_label}}</td>`;
    
    // 找最优
    const vals = DATA.models.map(m => row[m]).filter(v => v !== undefined && v !== null);
    const best = vals.length > 0 ? Math.max(...vals) : null;
    
    DATA.models.forEach(m => {{
        const v = row[m];
        if (v === undefined || v === null) {{
            html += '<td style="color:var(--c-muted)">—</td>';
        }} else {{
            const n = row[`${{m}}_n`] ? ` <span class="n-sample">n=${{row[m+'_n']}}</span>` : '';
            const cls = v === best && best !== null && vals.length > 1 ? 'best' : '';
            html += `<td class="${{cls}}">${{(v*100).toFixed(1)}}%${{n}}</td>`;
        }}
    }});
    tr.innerHTML = html;
    body.appendChild(tr);
}});

// ---------- 渲染图表 ----------
const chartArea = document.getElementById('charts');
const colors = ['#2563eb', '#16a34a', '#dc2626', '#9333ea', '#ea580c', '#0891b2', '#65a30d'];

DATA.table_rows.forEach((row, bi) => {{
    const card = document.createElement('div');
    card.className = 'chart-card';
    card.innerHTML = `<h3>${{row.bench}} — ${{row.metric_label}}</h3><canvas id="chart-${{bi}}"></canvas>`;
    chartArea.appendChild(card);
    
    const ctx = document.getElementById(`chart-${{bi}}`);
    const labels = DATA.models.map(m => DATA.model_labels[m] || m);
    const values = DATA.models.map(m => row[m] !== undefined && row[m] !== null ? row[m] * 100 : 0);
    const display = DATA.models.map(m => row[m] !== undefined && row[m] !== null);
    
    new Chart(ctx, {{
        type: 'bar',
        data: {{
            labels: labels,
            datasets: [{{
                label: row.metric_label,
                data: values,
                backgroundColor: DATA.models.map((m, i) => 
                    m === 'base' ? '#9ca3af' : colors[bi % colors.length]),
                borderRadius: 4,
                borderSkipped: false,
            }}]
        }},
        options: {{
            responsive: true,
            maintainAspectRatio: false,
            plugins: {{ legend: {{ display: false }} }},
            scales: {{
                y: {{ beginAtZero: true, max: Math.max(...values.filter(v=>v>0), 100), ticks: {{ callback: v => v + '%' }} }},
                x: {{ ticks: {{ maxRotation: 30, minRotation: 0, font: {{ size: 10 }} }} }}
            }}
        }}
    }});
}});

// ---------- 模型卡片 ----------
const modelInfo = document.getElementById('model-info');
DATA.models.forEach(m => {{
    const label = DATA.model_labels[m] || m;
    const isBase = m === 'base';
    const card = document.createElement('div');
    card.style.cssText = `padding:12px 16px;border-radius:8px;border:1px solid var(--c-border);background:${{isBase ? '#f3f4f6' : '#dbeafe'}};min-width:180px;`;
    card.innerHTML = `<div style="font-weight:700;color:${{isBase ? '#4b5563' : '#1e40af'}}">${{label}}</div>
                     <div style="font-size:12px;color:var(--c-muted);margin-top:4px">${{isBase ? '基座模型 (Qwen3-4B)' : 'LoRA SFT 微调'}}</div>`;
    modelInfo.appendChild(card);
}});
</script>
</body>
</html>"""

out_path = os.path.join(OUT_DIR, 'index.html')
with open(out_path, 'w', encoding='utf-8') as f:
    f.write(html)

size_kb = os.path.getsize(out_path) / 1024
print(f"✅ evaluation/index.html 生成: {out_path} ({size_kb:.1f} KB)")
print(f"   models={len(models_sorted)}, benchmarks={len(benchmarks_all)}")
for b in benchmarks_all:
    print(f"     • {BENCH_LABEL.get(b,b)}")
