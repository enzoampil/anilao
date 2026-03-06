"""
Anilao Reef Monitor - FastAPI Application.

Web application for underwater video analysis and marine species
population estimation in Anilao, Batangas.
"""

import logging
import shutil
import threading
import uuid
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from .config import ALLOWED_VIDEO_EXTENSIONS, MAX_UPLOAD_SIZE_MB, OUTPUT_DIR, UPLOAD_DIR
from .video_processor import VideoProcessor, get_all_jobs, get_job

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="Anilao Reef Monitor",
    description=(
        "Underwater video analysis for marine species detection and "
        "population estimation in Anilao, Batangas, Philippines."
    ),
    version="0.1.0",
)

# Static files and templates
FRONTEND_DIR = Path(__file__).parent.parent.parent / "frontend"
app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR / "static")), name="static")
templates = Jinja2Templates(directory=str(FRONTEND_DIR / "templates"))

# Initialize processor (lazy - model loads on first use)
_processor: VideoProcessor | None = None


def get_processor() -> VideoProcessor:
    """Get or create the video processor (singleton)."""
    global _processor
    if _processor is None:
        _processor = VideoProcessor()
    return _processor


# --- Web Routes ---


@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    """Serve the main page."""
    return templates.TemplateResponse("index.html", {"request": request})


# --- API Routes ---


@app.post("/api/upload")
async def upload_video(file: UploadFile = File(...)):
    """Upload a video file for processing.

    Returns a job ID that can be used to track processing status.
    """
    # Validate file extension
    suffix = Path(file.filename).suffix.lower()
    if suffix not in ALLOWED_VIDEO_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid file type '{suffix}'. Allowed: {ALLOWED_VIDEO_EXTENSIONS}",
        )

    # Generate job ID and save file
    job_id = str(uuid.uuid4())[:8]
    upload_path = UPLOAD_DIR / f"{job_id}_{file.filename}"

    try:
        with open(upload_path, "wb") as f:
            shutil.copyfileobj(file.file, f)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to save file: {e}")

    # Check file size
    file_size_mb = upload_path.stat().st_size / (1024 * 1024)
    if file_size_mb > MAX_UPLOAD_SIZE_MB:
        upload_path.unlink()
        raise HTTPException(
            status_code=400,
            detail=f"File too large ({file_size_mb:.1f}MB). Max: {MAX_UPLOAD_SIZE_MB}MB",
        )

    logger.info(f"Uploaded: {file.filename} ({file_size_mb:.1f}MB) -> job {job_id}")

    # Start processing in background thread
    thread = threading.Thread(
        target=_process_video_background,
        args=(upload_path, job_id),
        daemon=True,
    )
    thread.start()

    return JSONResponse(
        {
            "job_id": job_id,
            "filename": file.filename,
            "size_mb": round(file_size_mb, 1),
            "status": "processing",
            "message": "Video uploaded and processing started.",
        }
    )


@app.post("/api/process-local")
async def process_local_video(request: Request):
    """Process a video file from a local path (for development)."""
    body = await request.json()
    video_path = body.get("path")

    if not video_path:
        raise HTTPException(status_code=400, detail="Missing 'path' in request body")

    path = Path(video_path)
    if not path.exists():
        raise HTTPException(status_code=404, detail=f"File not found: {video_path}")

    job_id = str(uuid.uuid4())[:8]
    logger.info(f"Processing local file: {video_path} -> job {job_id}")

    # Start processing in background
    thread = threading.Thread(
        target=_process_video_background,
        args=(path, job_id),
        daemon=True,
    )
    thread.start()

    return JSONResponse(
        {
            "job_id": job_id,
            "filename": path.name,
            "status": "processing",
            "message": "Processing started.",
        }
    )


@app.get("/api/jobs")
async def list_jobs():
    """List all processing jobs."""
    jobs = get_all_jobs()
    return JSONResponse({"jobs": [j.to_dict() for j in jobs]})


@app.get("/api/jobs/{job_id}")
async def job_status(job_id: str):
    """Get the status of a processing job."""
    job = get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Job not found: {job_id}")
    return JSONResponse(job.to_dict())


@app.get("/api/jobs/{job_id}/results")
async def job_results(job_id: str):
    """Get the full results of a completed job."""
    job = get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Job not found: {job_id}")

    if job.status != "completed":
        raise HTTPException(
            status_code=400,
            detail=f"Job not completed. Status: {job.status}",
        )

    # Read and return the results JSON
    import json

    with open(job.output_data_path, "r") as f:
        results = json.load(f)

    return JSONResponse(results)


@app.get("/api/jobs/{job_id}/video")
async def job_video(job_id: str):
    """Download the annotated output video."""
    job = get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Job not found: {job_id}")

    if job.status != "completed":
        raise HTTPException(
            status_code=400,
            detail=f"Job not completed. Status: {job.status}",
        )

    if job.output_video_path is None or not job.output_video_path.exists():
        raise HTTPException(status_code=404, detail="Output video not found")

    return FileResponse(
        path=str(job.output_video_path),
        media_type="video/mp4",
        filename=job.output_video_path.name,
    )


@app.get("/api/jobs/{job_id}/csv")
async def job_csv(job_id: str):
    """Download the population summary CSV."""
    job = get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Job not found: {job_id}")

    if job.status != "completed":
        raise HTTPException(
            status_code=400,
            detail=f"Job not completed. Status: {job.status}",
        )

    csv_path = OUTPUT_DIR / job.job_id / "population_summary.csv"
    if not csv_path.exists():
        raise HTTPException(status_code=404, detail="CSV file not found")

    return FileResponse(
        path=str(csv_path),
        media_type="text/csv",
        filename=f"population_{job.job_id}.csv",
    )


def _process_video_background(video_path: Path, job_id: str) -> None:
    """Process video in a background thread."""
    try:
        processor = get_processor()
        processor.process_video(video_path, job_id=job_id)
    except Exception as e:
        logger.error(f"Background processing failed for {job_id}: {e}", exc_info=True)
        job = get_job(job_id)
        if job:
            job.status = "failed"
            job.error = str(e)
