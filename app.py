"""
FastAPI Web Server cho ứng dụng OCR Hóa đơn Tiếng Việt End-to-End (Pipeline v2).
Phục vụ chung cả REST API (/api/*) và Giao diện Web tương tác (/) trên cổng 7860.
"""

from __future__ import annotations

try:
    import spaces  # type: ignore  # Must be imported before CUDA/ONNXRuntime libs

    _HAS_SPACES = True
except ImportError:
    spaces = None  # type: ignore
    _HAS_SPACES = False

import os
import re
import threading
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from kie_extractor import extract_receipt_kie
from ocr_engine import ReceiptOCREngine

try:
    import gradio as gr  # type: ignore

    _HAS_GRADIO = True
except ImportError:
    gr = None  # type: ignore
    _HAS_GRADIO = False

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
SAMPLES_DIR = BASE_DIR / "samples"
STATIC_DIR = BASE_DIR / "static"

MAX_UPLOAD_BYTES = 25 * 1024 * 1024  # 25 MB
ALLOWED_IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

_engine: ReceiptOCREngine | None = None
_engine_init_lock = threading.Lock()


def get_engine() -> ReceiptOCREngine:
    global _engine
    if _engine is None:
        with _engine_init_lock:
            if _engine is None:
                _engine = ReceiptOCREngine(models_dir=MODELS_DIR)
    return _engine


if _HAS_SPACES:

    @spaces.GPU(duration=60)
    def _run_ocr_bytes(data: bytes, filename: str) -> dict[str, Any]:
        return get_engine().infer_bytes(data, filename)

    @spaces.GPU(duration=60)
    def _run_ocr_path(sample_path_str: str) -> dict[str, Any]:
        return get_engine().infer_path(Path(sample_path_str))

    @spaces.GPU(duration=60)
    def _gradio_ocr_file(image_path: str | None) -> tuple[str, dict[str, Any]]:
        if not image_path:
            return "", {}
        res = get_engine().infer_path(Path(image_path))
        return res.get("full_text", ""), res.get("kie", {})

else:

    def _run_ocr_bytes(data: bytes, filename: str) -> dict[str, Any]:
        return get_engine().infer_bytes(data, filename)

    def _run_ocr_path(sample_path_str: str) -> dict[str, Any]:
        return get_engine().infer_path(Path(sample_path_str))

    def _gradio_ocr_file(image_path: str | None) -> tuple[str, dict[str, Any]]:
        if not image_path:
            return "", {}
        res = get_engine().infer_path(Path(image_path))
        return res.get("full_text", ""), res.get("kie", {})


def _natural_sort_key(p: Path) -> list[Any]:
    return [int(tok) if tok.isdigit() else tok.lower() for tok in re.split(r"(\d+)", p.stem)]


def _get_sample_map() -> dict[str, Path]:
    if not SAMPLES_DIR.exists():
        return {}
    files = sorted(
        [p for p in SAMPLES_DIR.iterdir() if p.is_file() and p.suffix.lower() in ALLOWED_IMG_EXTS],
        key=_natural_sort_key,
    )
    return {p.stem: p for p in files}


@asynccontextmanager
async def lifespan(_app: FastAPI):
    # On Hugging Face ZeroGPU, GPU is only allocated inside @spaces.GPU calls
    if not _HAS_SPACES:
        await run_in_threadpool(get_engine)
    yield


app = FastAPI(
    title="OCR Hóa đơn Tiếng Việt",
    description="Nhận dạng văn bản và trích xuất thông tin hóa đơn tiếng Việt",
    version="2.0.0",
    lifespan=lifespan,
)


@app.middleware("http")
async def disable_static_cache(request: Request, call_next):
    response = await call_next(request)
    if request.url.path == "/" or request.url.path.startswith("/static/"):
        response.headers["Cache-Control"] = "no-cache, no-store, must-revalidate"
        response.headers["Pragma"] = "no-cache"
        response.headers["Expires"] = "0"
    return response

STATIC_DIR.mkdir(parents=True, exist_ok=True)
SAMPLES_DIR.mkdir(parents=True, exist_ok=True)

app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
app.mount("/samples", StaticFiles(directory=str(SAMPLES_DIR)), name="samples")


@app.get("/", include_in_schema=False)
async def serve_index() -> FileResponse:
    index_path = STATIC_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="Chưa tìm thấy giao diện static/index.html.")
    return FileResponse(str(index_path), headers={"Cache-Control": "no-cache"})


@app.get("/api/health")
async def health_check() -> dict[str, Any]:
    if _HAS_SPACES and _engine is None:
        return {
            "status": "ok",
            "ready": True,
            "detector": "PP-OCRv6_MEDIUM (ONNXRuntime ZeroGPU)",
            "crnn_providers": ["CUDAExecutionProvider", "CPUExecutionProvider"],
            "crnn_epoch": 22,
            "crnn_val_cer": 3.46,
        }
    eng = await run_in_threadpool(get_engine)
    return {
        "status": "ok",
        "ready": True,
        "detector": eng.det_desc,
        "crnn_providers": eng.crnn_sess.get_providers(),
        "crnn_epoch": eng.crnn_meta.get("epoch"),
        "crnn_val_cer": round(float(eng.crnn_meta.get("val_cer", 0.0)), 2),
    }


@app.get("/api/samples")
async def list_samples() -> dict[str, Any]:
    sample_map = _get_sample_map()
    items = []
    for idx, (sample_id, path) in enumerate(sample_map.items(), start=1):
        items.append(
            {
                "id": sample_id,
                "filename": path.name,
                "label": f"Mẫu {idx}",
                "url": f"/samples/{path.name}",
            }
        )
    return {"samples": items}


@app.post("/api/ocr")
async def ocr_upload(file: UploadFile = File(...)) -> dict[str, Any]:
    filename = (file.filename or "upload.jpg").strip() or "upload.jpg"
    data = await file.read(MAX_UPLOAD_BYTES + 1)
    if not data:
        raise HTTPException(status_code=400, detail="File tải lên đang rỗng.")
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Dung lượng ảnh vượt quá giới hạn 25 MB.")

    try:
        return await run_in_threadpool(_run_ocr_bytes, data, filename)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Lỗi xử lý OCR: {exc}") from exc


@app.post("/api/ocr/sample/{sample_id}")
async def ocr_sample(sample_id: str) -> dict[str, Any]:
    sample_map = _get_sample_map()
    sample_path = sample_map.get(sample_id)
    if sample_path is None:
        raise HTTPException(status_code=404, detail=f"Không tìm thấy hóa đơn mẫu: {sample_id}")

    try:
        return await run_in_threadpool(_run_ocr_path, str(sample_path))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Lỗi xử lý hóa đơn mẫu: {exc}") from exc


class KieRecomputePayload(BaseModel):
    rows: list[dict[str, Any]]
    items: list[dict[str, Any]]


@app.post("/api/kie")
async def recompute_kie(payload: KieRecomputePayload) -> dict[str, Any]:
    return {"kie": extract_receipt_kie(payload.rows, payload.items)}


if _HAS_GRADIO:
    with gr.Blocks(title="Vietnamese Receipt OCR (Gradio)") as demo:
        gr.Markdown("### OCR Hóa đơn Tiếng Việt (PP-OCRv6_MEDIUM + CRNN v2)")
        with gr.Row():
            gr_img = gr.Image(type="filepath", label="Ảnh hóa đơn")
            with gr.Column():
                gr_txt = gr.Textbox(label="Văn bản nhận dạng", lines=12)
                gr_kie = gr.JSON(label="Thông tin trích xuất (KIE)")
        gr_btn = gr.Button("Nhận dạng hóa đơn", variant="primary")
        gr_btn.click(fn=_gradio_ocr_file, inputs=gr_img, outputs=[gr_txt, gr_kie])

    app = gr.mount_gradio_app(app, demo, path="/gradio")


if __name__ == "__main__":
    import uvicorn

    port = int(os.environ.get("PORT", "7860"))
    uvicorn.run(app, host="0.0.0.0", port=port, reload=False)
