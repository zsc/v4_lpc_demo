from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch


def _downsample(audio: torch.Tensor, max_points: int = 2000) -> list[float]:
    if audio.ndim != 1:
        raise ValueError(f"Expected mono audio shape [N], got {tuple(audio.shape)}")
    n = audio.shape[0]
    if n <= max_points:
        return audio.detach().cpu().float().tolist()
    idx = torch.linspace(0, n - 1, steps=max_points, device=audio.device).round().long()
    return audio[idx].detach().cpu().float().tolist()


def write_html_report(
    path: str,
    title: str,
    report: dict[str, Any],
    original_audio: torch.Tensor,
    recon_audio: torch.Tensor,
    sr: int,
    original_relpath: str = "original.wav",
    recon_relpath: str = "recon.wav",
) -> None:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    orig_plot = _downsample(original_audio)
    recon_plot = _downsample(recon_audio)
    report_str = json.dumps(report, ensure_ascii=False, indent=2)
    orig_json = json.dumps(orig_plot)
    recon_json = json.dumps(recon_plot)

    html = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>{title}</title>
  <style>
    :root {{
      --bg: #f7f4ee;
      --fg: #202020;
      --card: #ffffff;
      --line: #d6d0c5;
      --accent: #1f6d8f;
      --accent2: #a63f2b;
    }}
    body {{
      margin: 0;
      font-family: "IBM Plex Sans", "Noto Sans", sans-serif;
      color: var(--fg);
      background:
        radial-gradient(circle at 20% -20%, #fff6d0 0%, transparent 40%),
        radial-gradient(circle at 100% 0%, #dbeeff 0%, transparent 32%),
        var(--bg);
      min-height: 100vh;
    }}
    .wrap {{
      max-width: 1080px;
      margin: 0 auto;
      padding: 24px;
    }}
    h1 {{
      margin: 0 0 16px;
      font-size: 32px;
      letter-spacing: 0.3px;
    }}
    .grid {{
      display: grid;
      gap: 16px;
      grid-template-columns: repeat(auto-fit, minmax(320px, 1fr));
    }}
    .card {{
      background: var(--card);
      border: 1px solid var(--line);
      border-radius: 16px;
      padding: 14px;
      box-shadow: 0 10px 24px rgba(22, 22, 22, 0.08);
    }}
    h2 {{
      margin: 0 0 10px;
      font-size: 18px;
    }}
    audio {{
      width: 100%;
      margin-bottom: 10px;
    }}
    canvas {{
      width: 100%;
      height: 128px;
      border-radius: 10px;
      background: #fafafa;
      border: 1px solid #ece8de;
      display: block;
    }}
    pre {{
      margin: 0;
      white-space: pre-wrap;
      word-break: break-word;
      font-family: "IBM Plex Mono", "Consolas", monospace;
      font-size: 12px;
      max-height: 520px;
      overflow: auto;
    }}
    .hint {{
      margin-top: 8px;
      font-size: 12px;
      color: #575757;
    }}
  </style>
</head>
<body>
  <div class="wrap">
    <h1>{title}</h1>
    <div class="grid">
      <section class="card">
        <h2>Original</h2>
        <audio controls preload="metadata" src="{original_relpath}"></audio>
        <canvas id="orig"></canvas>
        <div class="hint">Sample rate: {sr} Hz</div>
      </section>
      <section class="card">
        <h2>Reconstructed</h2>
        <audio controls preload="metadata" src="{recon_relpath}"></audio>
        <canvas id="recon"></canvas>
        <div class="hint">Direct A/B listening is supported above.</div>
      </section>
    </div>
    <section class="card" style="margin-top:16px">
      <h2>Run Report</h2>
      <pre>{report_str}</pre>
    </section>
  </div>
  <script>
    const orig = {orig_json};
    const recon = {recon_json};

    function draw(canvasId, data, color) {{
      const canvas = document.getElementById(canvasId);
      const rect = canvas.getBoundingClientRect();
      const dpr = window.devicePixelRatio || 1;
      canvas.width = Math.max(1, Math.floor(rect.width * dpr));
      canvas.height = Math.max(1, Math.floor(rect.height * dpr));
      const ctx = canvas.getContext("2d");
      const w = canvas.width;
      const h = canvas.height;
      ctx.clearRect(0, 0, w, h);
      ctx.strokeStyle = color;
      ctx.lineWidth = Math.max(1, Math.floor(dpr));
      const half = h / 2;
      ctx.beginPath();
      const n = data.length;
      if (n === 0) {{
        return;
      }}
      for (let i = 0; i < n; i++) {{
        const x = (i / (n - 1)) * w;
        const y = half - Math.max(-1, Math.min(1, data[i])) * (half * 0.92);
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }}
      ctx.stroke();
      ctx.strokeStyle = "rgba(50,50,50,0.20)";
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(0, half);
      ctx.lineTo(w, half);
      ctx.stroke();
    }}

    function redraw() {{
      draw("orig", orig, "#1f6d8f");
      draw("recon", recon, "#a63f2b");
    }}
    window.addEventListener("resize", redraw);
    redraw();
  </script>
</body>
</html>
"""
    out_path.write_text(html, encoding="utf-8")

