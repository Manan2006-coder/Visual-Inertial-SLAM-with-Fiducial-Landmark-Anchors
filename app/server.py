"""FastAPI server for Architecture 4.3 (Phone-Laptop Hybrid) Visual-Inertial SLAM."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import shutil
import socket
import time
from typing import Any
import zipfile

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from calibration.calibrate import load_calibration
from evaluation.metrics import evaluate_session
from slam.pipeline import run_session_pipeline


ROOT_DIR = Path(__file__).resolve().parent.parent
DATASETS_DIR = ROOT_DIR / "datasets"
CALIB_PATH = ROOT_DIR / "calibration" / "calib.json"
STATIC_DIR = Path(__file__).resolve().parent / "static"

DATASETS_DIR.mkdir(parents=True, exist_ok=True)
STATIC_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="IE415 Visual-Inertial SLAM Hybrid Server")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

# Live acquisition state for Moto G64 5G companion / Sensor Logger HTTP push
LIVE_STATE: dict[str, Any] = {
    "recording": False,
    "session_name": None,
    "started_at": None,
    "imu_packets": 0,
    "last_imu": None,
    "imu_rows": [],
}


class ProcessRequest(BaseModel):
    session: str
    mode: str = "slam"
    marker_mm: float = 115.0
    anchor_id: int = 0
    anchor_map_session: str | None = None
    manual_sync_offset_sec: float | None = None
    closed_loop: bool = False


class AcquireStartRequest(BaseModel):
    session_name: str


def _local_ip() -> str:
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        return "127.0.0.1"


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    return HTMLResponse((STATIC_DIR / "index.html").read_text(encoding="utf-8"))


@app.get("/api/status")
def system_status() -> dict[str, Any]:
    calib_info = None
    if CALIB_PATH.exists():
        c = load_calibration(CALIB_PATH)
        calib_info = {
            "loaded": True,
            "resolution": f"{c['image_width']}x{c['image_height']}",
            "rms_error_px": round(float(c["rms_reprojection_error_px"]), 4),
            "orientation": c.get("phone_orientation", "landscape_left"),
        }
    else:
        calib_info = {"loaded": False}

    return {
        "laptop_ip": _local_ip(),
        "port": 8000,
        "calibration": calib_info,
        "live_acquisition": {
            "recording": LIVE_STATE["recording"],
            "session_name": LIVE_STATE["session_name"],
            "imu_packets": LIVE_STATE["imu_packets"],
            "last_imu": LIVE_STATE["last_imu"],
        },
    }


@app.post("/api/acquire/start")
def start_acquisition(req: AcquireStartRequest) -> dict[str, Any]:
    safe_name = "".join(c for c in req.session_name if c.isalnum() or c in "-_").strip() or f"run_{int(time.time())}"
    sdir = DATASETS_DIR / safe_name
    sdir.mkdir(parents=True, exist_ok=True)
    LIVE_STATE.update(
        {
            "recording": True,
            "session_name": safe_name,
            "started_at": time.time(),
            "imu_packets": 0,
            "last_imu": None,
            "imu_rows": [],
        }
    )
    return {"status": "recording", "session": safe_name}


@app.post("/api/acquire/stop")
def stop_acquisition() -> dict[str, Any]:
    sname = LIVE_STATE.get("session_name")
    LIVE_STATE["recording"] = False
    saved_imu = 0
    if sname and LIVE_STATE["imu_rows"]:
        imu_path = DATASETS_DIR / sname / "imu.csv"
        with imu_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["t_sec", "ax", "ay", "az", "gx", "gy", "gz"])
            writer.writerows(LIVE_STATE["imu_rows"])
        saved_imu = len(LIVE_STATE["imu_rows"])
    return {"status": "stopped", "session": sname, "saved_imu_samples": saved_imu}


@app.post("/api/live/imu")
async def ingest_live_imu(request: Request) -> dict[str, Any]:
    """Accept live IMU JSON from Moto G64 5G (Sensor Logger HTTP Push or browser)."""
    payload = await request.json()
    records = payload.get("payload", payload if isinstance(payload, list) else [payload])

    t_now = time.time() - (LIVE_STATE["started_at"] or time.time())
    latest_acc = [0.0, 0.0, 9.81]
    latest_gyr = [0.0, 0.0, 0.0]

    for item in records:
        if "ax" in item and "gx" in item:
            t_sec = float(item.get("t_sec", t_now))
            row = [t_sec, float(item["ax"]), float(item["ay"]), float(item["az"]),
                   float(item["gx"]), float(item["gy"]), float(item["gz"])]
            if LIVE_STATE["recording"]:
                LIVE_STATE["imu_rows"].append(row)
            LIVE_STATE["imu_packets"] += 1
            LIVE_STATE["last_imu"] = {"ax": row[1], "ay": row[2], "az": row[3], "gx": row[4], "gy": row[5], "gz": row[6]}
        elif "name" in item and "values" in item:
            # Sensor Logger HTTP push schema
            vals = item["values"]
            name = item["name"].lower()
            if "accel" in name:
                latest_acc = [float(vals.get("x", 0)), float(vals.get("y", 0)), float(vals.get("z", 0))]
            elif "gyro" in name:
                latest_gyr = [float(vals.get("x", 0)), float(vals.get("y", 0)), float(vals.get("z", 0))]
                t_sec = float(item.get("time", 0)) * 1e-9 if float(item.get("time", 0)) > 1e12 else t_now
                row = [t_sec, *latest_acc, *latest_gyr]
                if LIVE_STATE["recording"]:
                    LIVE_STATE["imu_rows"].append(row)
                LIVE_STATE["imu_packets"] += 1
                LIVE_STATE["last_imu"] = {"ax": row[1], "ay": row[2], "az": row[3], "gx": row[4], "gy": row[5], "gz": row[6]}

    return {"ok": True, "packets": LIVE_STATE["imu_packets"]}


@app.get("/api/sessions")
def list_sessions() -> list[dict[str, Any]]:
    sessions = []
    for d in sorted(DATASETS_DIR.iterdir()):
        if not d.is_dir():
            continue
        has_video = any(d.glob("*.mp4")) or any(d.glob("*.mov"))
        has_imu = (d / "imu.csv").exists() or ((d / "Accelerometer.csv").exists() and (d / "Gyroscope.csv").exists())
        has_output = (d / "output" / "diagnostics.json").exists()
        has_map = (d / "output" / "marker_map.json").exists()
        sessions.append(
            {
                "name": d.name,
                "has_video": has_video,
                "has_imu": has_imu,
                "processed": has_output,
                "has_map": has_map,
            }
        )
    return sessions


@app.post("/api/sessions/upload")
async def upload_session(
    session_name: str = Form(...),
    video: UploadFile = File(...),
    sensor_zip: UploadFile | None = File(None),
    imu_file: UploadFile | None = File(None),
    accel_file: UploadFile | None = File(None),
    gyro_file: UploadFile | None = File(None),
    ground_truth: UploadFile | None = File(None),
) -> dict[str, Any]:
    """Upload phone-recorded video & IMU CSVs (or Sensor Logger .zip) directly from Moto G64 5G."""
    safe_name = "".join(c for c in session_name if c.isalnum() or c in "-_").strip()
    if not safe_name:
        raise HTTPException(status_code=400, detail="Invalid session name.")

    sdir = DATASETS_DIR / safe_name
    sdir.mkdir(parents=True, exist_ok=True)

    video_dest = sdir / (Path(video.filename or "video.mp4").name)
    with video_dest.open("wb") as f:
        shutil.copyfileobj(video.file, f)

    if sensor_zip is not None and sensor_zip.filename:
        zip_path = sdir / "sensor_logger.zip"
        with zip_path.open("wb") as f:
            shutil.copyfileobj(sensor_zip.file, f)
        with zipfile.ZipFile(zip_path, "r") as zf:
            for member in zf.infolist():
                base = Path(member.filename).name
                if base in ("Accelerometer.csv", "Gyroscope.csv", "imu.csv", "Gravity.csv"):
                    with zf.open(member) as src, (sdir / base).open("wb") as dst:
                        shutil.copyfileobj(src, dst)

    if imu_file is not None and imu_file.filename:
        with (sdir / "imu.csv").open("wb") as f:
            shutil.copyfileobj(imu_file.file, f)
    if accel_file is not None and accel_file.filename:
        with (sdir / "Accelerometer.csv").open("wb") as f:
            shutil.copyfileobj(accel_file.file, f)
    if gyro_file is not None and gyro_file.filename:
        with (sdir / "Gyroscope.csv").open("wb") as f:
            shutil.copyfileobj(gyro_file.file, f)
    if ground_truth is not None and ground_truth.filename:
        with (sdir / "ground_truth.json").open("wb") as f:
            shutil.copyfileobj(ground_truth.file, f)

    meta = {"session_name": safe_name, "uploaded_at": time.strftime("%Y-%m-%d %H:%M:%S")}
    (sdir / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return {"status": "uploaded", "session": safe_name}


@app.post("/api/process")
def process_session(req: ProcessRequest) -> dict[str, Any]:
    sdir = DATASETS_DIR / req.session
    if not sdir.exists():
        raise HTTPException(status_code=404, detail=f"Session '{req.session}' not found.")
    session_calib = sdir / "calib.json"
    calib_file = session_calib if session_calib.exists() else CALIB_PATH
    if not calib_file.exists():
        raise HTTPException(status_code=400, detail="calibration/calib.json not found. Calibrate camera first.")

    anchor_map = None
    if req.anchor_map_session:
        candidate = DATASETS_DIR / req.anchor_map_session / "output" / "marker_map.json"
        if candidate.exists():
            anchor_map = candidate

    diag = run_session_pipeline(
        session_dir=sdir,
        calib_path=calib_file,
        mode=req.mode,
        marker_size_m=req.marker_mm / 1000.0,
        anchor_map_path=anchor_map,
        anchor_marker_id=req.anchor_id,
        manual_sync_offset_sec=req.manual_sync_offset_sec,
    )
    gt_path = sdir / "ground_truth.json"
    eval_summary = evaluate_session(
        session_dir=sdir,
        ground_truth_path=gt_path if gt_path.exists() else None,
        closed_loop=req.closed_loop,
    )
    return {"diagnostics": diag, "evaluation": eval_summary}


@app.get("/api/sessions/{session}/results")
def get_session_results(session: str) -> dict[str, Any]:
    out_dir = DATASETS_DIR / session / "output"
    if not (out_dir / "diagnostics.json").exists():
        raise HTTPException(status_code=404, detail="Session has not been processed yet.")

    diag = json.loads((out_dir / "diagnostics.json").read_text(encoding="utf-8"))
    traj = json.loads((out_dir / "trajectories.json").read_text(encoding="utf-8"))
    mmap = json.loads((out_dir / "marker_map.json").read_text(encoding="utf-8"))
    eval_sum = (
        json.loads((out_dir / "evaluation_summary.json").read_text(encoding="utf-8"))
        if (out_dir / "evaluation_summary.json").exists()
        else None
    )
    return {
        "diagnostics": diag,
        "trajectories": traj,
        "marker_map": mmap,
        "evaluation": eval_sum,
    }


@app.get("/api/sessions/{session}/previews/{filename}")
def get_preview_image(session: str, filename: str) -> FileResponse:
    img_path = DATASETS_DIR / session / "output" / "previews" / filename
    if not img_path.exists():
        raise HTTPException(status_code=404, detail="Preview not found.")
    return FileResponse(str(img_path))
