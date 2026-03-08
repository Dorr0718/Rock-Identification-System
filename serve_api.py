#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import base64
from io import BytesIO
from pathlib import Path

import torch
import torch.nn as nn
from PIL import Image
from fastapi import FastAPI, File, UploadFile, Form
from fastapi.responses import HTMLResponse
from torchvision import models, transforms


def build_preprocess() -> transforms.Compose:
    imagenet_mean = (0.485, 0.456, 0.406)
    imagenet_std = (0.229, 0.224, 0.225)
    return transforms.Compose(
        [
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=imagenet_mean, std=imagenet_std),
        ]
    )


def load_model(ckpt_path: Path, device: torch.device) -> tuple[torch.nn.Module, list[str]]:
    ckpt = torch.load(str(ckpt_path), map_location="cpu")
    classes = ckpt.get("classes")
    if not isinstance(classes, list) or not classes:
        raise ValueError("checkpoint 中缺少 classes（训练脚本保存时会自动写入）")
    num_classes = int(ckpt.get("num_classes"))

    model = models.resnet50(weights=None)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    model.load_state_dict(ckpt["model"])
    model = model.to(device).eval()
    return model, classes


def make_app(model: torch.nn.Module, classes: list[str], device: torch.device) -> FastAPI:
    app = FastAPI(title="岩石标本识别（ResNet50）", version="0.1")
    preprocess = build_preprocess()

    @app.get("/", response_class=HTMLResponse)
    def index() -> str:
        return """
<!doctype html>
<html lang="zh-CN">
  <head>
    <meta charset="utf-8"/>
    <meta name="viewport" content="width=device-width, initial-scale=1"/>
    <title>岩石标本识别（ResNet50）</title>
    <style>
      body {
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Arial, sans-serif;
        background: #f5f7fb;
        margin: 0;
        padding: 40px 16px;
      }
      .page {
        max-width: 960px;
        margin: 0 auto;
        background: #fff;
        border-radius: 12px;
        box-shadow: 0 8px 30px rgba(15, 23, 42, 0.08);
        padding: 32px 40px 40px;
      }
      h2 {
        margin-top: 0;
        font-size: 24px;
        letter-spacing: 0.03em;
      }
      .subtitle {
        color: #6b7280;
        margin-bottom: 24px;
      }
      .form-row {
        margin-bottom: 16px;
      }
      label {
        display: inline-block;
        margin-bottom: 6px;
        font-weight: 500;
      }
      input[type="file"],
      input[type="number"] {
        font-size: 14px;
      }
      .btn {
        display: inline-flex;
        align-items: center;
        justify-content: center;
        padding: 8px 18px;
        border-radius: 999px;
        border: none;
        background: #2563eb;
        color: #fff;
        font-size: 14px;
        font-weight: 500;
        cursor: pointer;
      }
      .btn:hover {
        background: #1d4ed8;
      }
      .tips {
        margin-top: 20px;
        font-size: 13px;
        color: #6b7280;
      }
    </style>
  </head>
  <body>
    <div class="page">
      <h2>岩石标本识别（ResNet50）</h2>
      <p class="subtitle">上传一张岩石照片，模型会给出最有可能的至少 3 种岩石类型及其百分比。</p>
      <form action="/predict" method="post" enctype="multipart/form-data">
        <div class="form-row">
          <label for="file">选择图片文件：</label><br/>
          <input id="file" type="file" name="file" accept="image/*" required />
        </div>
        <div class="form-row">
          <label for="topk">TopK（想看前几名）：</label><br/>
          <input id="topk" type="number" name="topk" value="3" min="3" max="9" />
        </div>
        <button class="btn" type="submit">开始识别</button>
      </form>
      <div class="tips">
        小提示：TopK 至少为 3，页面会展示前 K 名的预测结果和对应概率（百分比）。
      </div>
    </div>
  </body>
</html>
""".strip()

    @app.post("/predict", response_class=HTMLResponse)
    async def predict(file: UploadFile = File(...), topk: int = Form(3)):
        content = await file.read()
        img = Image.open(BytesIO(content)).convert("RGB")
        x = preprocess(img).unsqueeze(0).to(device)

        with torch.no_grad():
            logits = model(x)
            probs = torch.softmax(logits, dim=1).squeeze(0)

        # 至少展示 3 个类别，最多不超过总类别数
        k = max(3, min(int(topk), probs.numel()))
        values, indices = torch.topk(probs, k=k)

        rows = []
        for rank, (p, idx) in enumerate(zip(values.tolist(), indices.tolist()), start=1):
            name = classes[idx]
            percent = p * 100.0
            rows.append(
                f"<tr><td>{rank}</td><td>{name}</td><td>{percent:.2f}%</td></tr>"
            )
        rows_html = "\n".join(rows)

        # 预览上传的图片（转为 base64）
        buf = BytesIO()
        img.save(buf, format="JPEG")
        img_b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
        img_tag = (
            '<img src="data:image/jpeg;base64,'
            + img_b64
            + '" alt="上传图片预览" '
            + 'style="max-width:260px; border-radius:8px; box-shadow:0 4px 16px rgba(15,23,42,0.18);" />'
        )

        html = f"""
<!doctype html>
<html lang="zh-CN">
  <head>
    <meta charset="utf-8"/>
    <meta name="viewport" content="width=device-width, initial-scale=1"/>
    <title>识别结果 - 岩石标本识别</title>
    <style>
      body {{
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Arial, sans-serif;
        background: #f5f7fb;
        margin: 0;
        padding: 40px 16px;
      }}
      .page {{
        max-width: 960px;
        margin: 0 auto;
        background: #fff;
        border-radius: 12px;
        box-shadow: 0 8px 30px rgba(15, 23, 42, 0.08);
        padding: 32px 40px 40px;
      }}
      h2 {{
        margin-top: 0;
        font-size: 24px;
        letter-spacing: 0.03em;
      }}
      .subtitle {{
        color: #6b7280;
        margin-bottom: 20px;
      }}
      .layout {{
        display: grid;
        grid-template-columns: minmax(0, 1.1fr) minmax(0, 1fr);
        gap: 32px;
        align-items: flex-start;
      }}
      table {{
        border-collapse: collapse;
        width: 100%;
        font-size: 14px;
      }}
      th, td {{
        border-bottom: 1px solid #e5e7eb;
        padding: 8px 10px;
        text-align: left;
      }}
      th {{
        background: #f3f4f6;
        font-weight: 600;
      }}
      .btn {{
        display: inline-flex;
        align-items: center;
        justify-content: center;
        padding: 8px 18px;
        border-radius: 999px;
        border: none;
        background: #2563eb;
        color: #fff;
        font-size: 14px;
        font-weight: 500;
        text-decoration: none;
        margin-top: 20px;
      }}
      .btn:hover {{
        background: #1d4ed8;
      }}
      @media (max-width: 768px) {{
        .layout {{
          grid-template-columns: 1fr;
        }}
      }}
    </style>
  </head>
  <body>
    <div class="page">
      <h2>识别结果</h2>
      <p class="subtitle">模型返回了前 {k} 个最可能的岩石类型及其预测概率（百分比）。</p>
      <div class="layout">
        <div>
          <table>
            <thead>
              <tr>
                <th>排名</th>
                <th>岩石类型</th>
                <th>预测概率</th>
              </tr>
            </thead>
            <tbody>
              {rows_html}
            </tbody>
          </table>
          <a class="btn" href="/">← 返回继续识别</a>
        </div>
        <div>
          {img_tag}
        </div>
      </div>
    </div>
  </body>
</html>
""".strip()

        return HTMLResponse(content=html)

    @app.post("/api/predict")
    async def api_predict(file: UploadFile = File(...), topk: int = Form(3)):
        """返回 JSON 的预测结果，便于程序化调用。"""
        content = await file.read()
        img = Image.open(BytesIO(content)).convert("RGB")
        x = preprocess(img).unsqueeze(0).to(device)

        with torch.no_grad():
            logits = model(x)
            probs = torch.softmax(logits, dim=1).squeeze(0)

        k = max(1, min(int(topk), probs.numel()))
        values, indices = torch.topk(probs, k=k)

        results = []
        for p, idx in zip(values.tolist(), indices.tolist()):
            results.append({"class": classes[idx], "prob": float(p), "index": int(idx)})

        return {"topk": k, "results": results}

    return app


def create_app(ckpt_path: Path | None = None, device_str: str = "auto") -> FastAPI:
    """创建一个可直接被 uvicorn 导入的 FastAPI app。

    - ckpt_path 为空时，默认使用 checkpoints/best.pt
    - device_str 默认为 "auto"（优先用 cuda，其次 cpu）
    """
    if ckpt_path is None:
        ckpt_path = Path("checkpoints/best.pt")

    if not ckpt_path.exists():
        raise FileNotFoundError(f"ckpt 不存在：{ckpt_path}（先跑 train_rocks.py 训练生成 best.pt）")

    if device_str == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_str if (device_str == "cpu" or torch.cuda.is_available()) else "cpu")

    model, classes = load_model(ckpt_path, device=device)
    return make_app(model, classes, device=device)


# 供 uvicorn CLI 使用的全局 app（开发阶段推荐命令：uvicorn serve_api:app --reload）
app = create_app()


def main() -> None:
    parser = argparse.ArgumentParser(description="FastAPI：岩石标本识别（上传图片 -> 预测）")
    parser.add_argument("--ckpt", type=str, default="checkpoints/best.pt", help="训练得到的 best.pt")
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--device", type=str, default="auto", help="auto / cpu / cuda")
    args = parser.parse_args()

    ckpt_path = Path(args.ckpt)
    local_app = create_app(ckpt_path=ckpt_path, device_str=args.device)

    import uvicorn

    uvicorn.run(local_app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()

