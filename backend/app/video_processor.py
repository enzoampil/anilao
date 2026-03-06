"""
Video processing pipeline for underwater species detection.

Handles video ingestion, frame extraction, detection, annotation,
and output video generation.
"""

import json
import logging
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path

import cv2

from .config import FRAME_SAMPLE_RATE, OUTPUT_DIR
from .detector import Detection, MarineDetector
from .population import PopulationEstimator

logger = logging.getLogger(__name__)


@dataclass
class ProcessingJob:
    """Represents a video processing job."""

    job_id: str
    input_path: Path
    status: str = "pending"  # pending, processing, completed, failed
    progress: float = 0.0
    error: str | None = None
    output_video_path: Path | None = None
    output_data_path: Path | None = None
    all_detections: list[Detection] = field(default_factory=list)
    total_frames: int = 0
    processed_frames: int = 0
    fps: float = 0.0
    duration_sec: float = 0.0
    start_time: float = 0.0
    end_time: float = 0.0

    def to_dict(self) -> dict:
        return {
            "job_id": self.job_id,
            "status": self.status,
            "progress": round(self.progress, 2),
            "error": self.error,
            "output_video_path": str(self.output_video_path)
            if self.output_video_path
            else None,
            "output_data_path": str(self.output_data_path)
            if self.output_data_path
            else None,
            "total_frames": self.total_frames,
            "processed_frames": self.processed_frames,
            "fps": self.fps,
            "duration_sec": round(self.duration_sec, 2),
            "processing_time_sec": round(self.end_time - self.start_time, 2)
            if self.end_time
            else 0,
        }


# In-memory job store (replace with DB for production)
_jobs: dict[str, ProcessingJob] = {}


def get_job(job_id: str) -> ProcessingJob | None:
    """Get a processing job by ID."""
    return _jobs.get(job_id)


def get_all_jobs() -> list[ProcessingJob]:
    """Get all processing jobs."""
    return list(_jobs.values())


class VideoProcessor:
    """Processes underwater videos for marine species detection."""

    def __init__(self, detector: MarineDetector | None = None):
        """Initialize the video processor.

        Args:
            detector: MarineDetector instance. If None, creates a new one.
        """
        self.detector = detector or MarineDetector()
        self.population_estimator = PopulationEstimator()

    def process_video(
        self,
        input_path: str | Path,
        frame_sample_rate: int = FRAME_SAMPLE_RATE,
        job_id: str | None = None,
    ) -> ProcessingJob:
        """Process a video file for marine species detection.

        Args:
            input_path: Path to the input video file.
            frame_sample_rate: Process every Nth frame.
            job_id: Optional job ID. If None, generates a UUID.

        Returns:
            ProcessingJob with results and output paths.
        """
        input_path = Path(input_path)
        if job_id is None:
            job_id = str(uuid.uuid4())[:8]

        job = ProcessingJob(
            job_id=job_id,
            input_path=input_path,
            status="processing",
            start_time=time.time(),
        )
        _jobs[job_id] = job

        try:
            self._run_processing(job, frame_sample_rate)
        except Exception as e:
            logger.error(f"Processing failed for job {job_id}: {e}", exc_info=True)
            job.status = "failed"
            job.error = str(e)
            job.end_time = time.time()

        return job

    def _run_processing(self, job: ProcessingJob, frame_sample_rate: int) -> None:
        """Internal processing pipeline."""
        input_path = job.input_path

        # Open video
        cap = cv2.VideoCapture(str(input_path))
        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {input_path}")

        # Get video properties
        job.fps = cap.get(cv2.CAP_PROP_FPS)
        job.total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        job.duration_sec = job.total_frames / job.fps if job.fps > 0 else 0

        logger.info(
            f"Processing video: {input_path.name} "
            f"({width}x{height}, {job.fps:.1f}fps, {job.total_frames} frames, "
            f"{job.duration_sec:.1f}s)"
        )

        # Set up output video writer
        output_dir = OUTPUT_DIR / job.job_id
        output_dir.mkdir(parents=True, exist_ok=True)

        output_video_path = output_dir / f"annotated_{input_path.stem}.mp4"
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        out_writer = cv2.VideoWriter(
            str(output_video_path), fourcc, job.fps, (width, height)
        )

        all_detections: list[Detection] = []
        frame_results: list[dict] = []
        frame_number = 0
        last_annotated_frame = None

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if frame_number % frame_sample_rate == 0:
                # Run detection with tracking
                frame_result = self.detector.detect_frame_with_tracking(
                    frame, frame_number
                )
                frame_result.timestamp_sec = frame_number / job.fps

                # Update detections with timestamp
                for det in frame_result.detections:
                    all_detections.append(det)

                # Store frame result summary
                frame_results.append(
                    {
                        "frame_number": frame_number,
                        "timestamp_sec": round(frame_result.timestamp_sec, 3),
                        "detection_count": len(frame_result.detections),
                        "detections": [d.to_dict() for d in frame_result.detections],
                    }
                )

                # Write annotated frame
                if frame_result.annotated_frame is not None:
                    last_annotated_frame = frame_result.annotated_frame
                    out_writer.write(frame_result.annotated_frame)
                else:
                    out_writer.write(frame)
            else:
                # For non-sampled frames, write the last annotated version
                # or the original frame
                if last_annotated_frame is not None:
                    out_writer.write(last_annotated_frame)
                else:
                    out_writer.write(frame)

            frame_number += 1
            job.processed_frames = frame_number
            job.progress = frame_number / job.total_frames if job.total_frames > 0 else 0

            # Log progress every 100 frames
            if frame_number % 100 == 0:
                logger.info(
                    f"Job {job.job_id}: {frame_number}/{job.total_frames} frames "
                    f"({job.progress:.0%})"
                )

        # Release resources
        cap.release()
        out_writer.release()

        # Generate population estimate
        population_data = self.population_estimator.estimate(
            all_detections, job.duration_sec, job.fps
        )

        # Save output data
        output_data_path = output_dir / "results.json"
        output_data = {
            "job_id": job.job_id,
            "input_file": input_path.name,
            "video_properties": {
                "resolution": f"{width}x{height}",
                "fps": job.fps,
                "total_frames": job.total_frames,
                "duration_sec": round(job.duration_sec, 2),
                "frame_sample_rate": frame_sample_rate,
            },
            "detection_summary": {
                "total_detections": len(all_detections),
                "frames_with_detections": sum(
                    1 for fr in frame_results if fr["detection_count"] > 0
                ),
                "frames_processed": len(frame_results),
            },
            "population_estimate": population_data,
            "frame_results": frame_results,
        }

        with open(output_data_path, "w") as f:
            json.dump(output_data, f, indent=2)

        # Also save CSV summary
        csv_path = output_dir / "population_summary.csv"
        self.population_estimator.save_csv(population_data, csv_path)

        # Update job
        job.all_detections = all_detections
        job.output_video_path = output_video_path
        job.output_data_path = output_data_path
        job.status = "completed"
        job.progress = 1.0
        job.end_time = time.time()

        logger.info(
            f"Job {job.job_id} completed: {len(all_detections)} total detections, "
            f"output at {output_dir}"
        )
