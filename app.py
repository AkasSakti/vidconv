from __future__ import annotations

import io
import time
import zipfile
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path, PurePosixPath
from threading import Lock

import cv2
import numpy as np
import pandas as pd
import streamlit as st

try:
    import av
    from streamlit_webrtc import RTCConfiguration, VideoProcessorBase, WebRtcMode, webrtc_streamer
except ImportError:  # streamlit-webrtc / av tidak terpasang -> pakai fallback snapshot
    av = None
    RTCConfiguration = None
    VideoProcessorBase = object
    WebRtcMode = None
    webrtc_streamer = None

from src.config import CLASS_NAMES, IMAGE_EXTENSIONS, MODELS_DIR, RAW_DATASET_DIR, RUNS_DIR
from src.detector import ProductDetector, draw_overlay
from src.tracker import CentroidTracker, LineCounter


MODEL_CANDIDATES = [
    MODELS_DIR / "best.pt",
    RUNS_DIR / "beverage_yolov8n" / "weights" / "best.pt",
]
DEFAULT_MODEL_PATH = next((path for path in MODEL_CANDIDATES if path.exists()), MODEL_CANDIDATES[0])
DEFAULT_ICE_SERVERS = [{"urls": ["stun:stun.l.google.com:19302"]}]

MODE_UPLOAD = "Upload gambar / folder"
MODE_BROWSER = "Browser camera - Streamlit Cloud"
MODE_OPENCV = "OpenCV camera - local runtime"

MAX_IMAGES_PER_BATCH = 300


# --------------------------------------------------------------------------- #
# Utilitas umum
# --------------------------------------------------------------------------- #
def _streamlit_version() -> tuple[int, int]:
    try:
        major, minor = st.__version__.split(".")[:2]
        return int(major), int(minor)
    except ValueError:
        return 0, 0


# Streamlit >= 1.50 memakai width="stretch"; versi lama memakai use_container_width.
STRETCH = {"width": "stretch"} if _streamlit_version() >= (1, 50) else {"use_container_width": True}


@dataclass
class SnapshotTrack:
    """Track sederhana untuk gambar tunggal (tanpa tracking antar frame)."""

    track_id: int
    centroid: tuple[int, int]


def unknown_log_row(unknown: dict, source: str | None = None) -> dict:
    row = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "confidence": round(unknown["confidence"], 3),
        "reason": unknown["reason"],
        "area": unknown["area"],
        "aspect_ratio": round(unknown["aspect_ratio"], 3),
    }
    if source is not None:
        row = {"file": source, **row}
    return row


def get_ice_servers() -> list[dict]:
    """Ambil ICE server (STUN/TURN) dari .streamlit/secrets.toml jika ada."""
    try:
        servers = st.secrets.get("ice_servers")
    except Exception:  # secrets.toml tidak ada
        servers = None
    return [dict(item) for item in servers] if servers else DEFAULT_ICE_SERVERS


# --------------------------------------------------------------------------- #
# State & resource
# --------------------------------------------------------------------------- #
def init_state(class_names: list[str]) -> None:
    st.session_state.setdefault("running", False)
    st.session_state.setdefault("tracker", CentroidTracker())
    st.session_state.setdefault("counter", LineCounter(class_names))
    st.session_state.setdefault("unknown_logs", [])
    st.session_state.setdefault("chart_rows", [])
    st.session_state.setdefault("upload_results", None)


def reset_runtime(class_names: list[str]) -> None:
    st.session_state.tracker = CentroidTracker()
    st.session_state.counter = LineCounter(class_names)
    st.session_state.unknown_logs = []
    st.session_state.chart_rows = []
    st.session_state.upload_results = None


@st.cache_resource(show_spinner="Memuat model YOLO...")
def load_detector(model_path: str, class_names: tuple[str, ...]) -> ProductDetector:
    return ProductDetector(model_path, list(class_names))


# --------------------------------------------------------------------------- #
# Sidebar & tampilan metrik
# --------------------------------------------------------------------------- #
def sidebar() -> dict:
    st.sidebar.header("Konfigurasi")
    input_mode = st.sidebar.radio("Mode input", [MODE_UPLOAD, MODE_BROWSER, MODE_OPENCV])
    model_path = st.sidebar.text_input("Path model YOLO", value=str(DEFAULT_MODEL_PATH))
    confidence = st.sidebar.slider("Confidence threshold", 0.05, 0.95, 0.50, 0.05)
    min_area = st.sidebar.number_input("Minimum area bbox", min_value=100, max_value=100_000, value=1_500, step=100)
    line_position = 55
    camera_index = 0
    if input_mode != MODE_UPLOAD:
        line_position = st.sidebar.slider("Posisi garis counting (%)", 10, 90, 55, 1)
    if input_mode == MODE_OPENCV:
        camera_index = st.sidebar.number_input("Camera index", min_value=0, max_value=10, value=0, step=1)
    return {
        "mode": input_mode,
        "model_path": Path(model_path),
        "confidence": confidence,
        "line_position": line_position,
        "min_area": int(min_area),
        "camera_index": int(camera_index),
    }


def render_state_metrics(counts: dict[str, int], unknown_count: int) -> None:
    total_known = sum(counts.values())
    total_all = total_known + unknown_count
    error_rate = (unknown_count / total_all) if total_all else 0.0

    cols = st.columns(4)
    cols[0].metric("Total produk", total_known)
    cols[1].metric("Unknown", unknown_count)
    cols[2].metric("Total objek", total_all)
    cols[3].metric("Error rate", f"{error_rate:.2%}")

    if counts:
        count_cols = st.columns(min(len(counts), 6))
        for idx, (name, value) in enumerate(counts.items()):
            count_cols[idx % len(count_cols)].metric(name, value)


def render_metrics() -> None:
    counter: LineCounter = st.session_state.counter
    render_state_metrics(counter.counts, counter.unknown_count)


def render_logs(logs: list[dict]) -> None:
    if logs:
        st.dataframe(pd.DataFrame(logs[-50:]), hide_index=True, **STRETCH)
    else:
        st.info("Belum ada objek unknown.")


def render_model_missing() -> None:
    st.warning(
        "Model belum ditemukan. Jalankan training di Colab, salin best.pt ke models/best.pt, "
        "lalu deploy via GitHub/Streamlit Cloud."
    )
    st.code(
        "python -m src.dataset_generator --samples-per-class 200\n"
        "python train_yolo.py --data generated_dataset/dataset.yaml --epochs 80 --batch 8\n"
        "mkdir -p models\n"
        "cp runs/beverage_yolov8n/weights/best.pt models/best.pt\n"
        "# push app.py, src/, requirements.txt, packages.txt, .streamlit/, models/best.pt ke GitHub",
        language="bash",
    )


# --------------------------------------------------------------------------- #
# Mode 1: Upload gambar / folder
# --------------------------------------------------------------------------- #
def is_image_name(name: str) -> bool:
    return PurePosixPath(name).suffix.lower() in IMAGE_EXTENSIONS


def infer_expected_class(relative_path: str, class_names: list[str]) -> str | None:
    """Tebak label asli dari nama folder (mis. Good_Day/foto1.jpg) atau nama file."""
    lookup = {name.lower(): name for name in class_names}
    path = PurePosixPath(relative_path.replace("\\", "/"))
    for part in reversed(path.parts[:-1]):
        if part.lower() in lookup:
            return lookup[part.lower()]
    stem = path.stem.lower()
    for key in sorted(lookup, key=len, reverse=True):
        if stem.startswith(key):
            return lookup[key]
    return None


def collect_uploaded_images(uploaded_files) -> list[tuple[str, bytes]]:
    """Kumpulkan (nama, bytes) dari file gambar dan isi arsip ZIP."""
    items: list[tuple[str, bytes]] = []
    for uploaded in uploaded_files or []:
        name = uploaded.name
        data = uploaded.getvalue()
        if name.lower().endswith(".zip"):
            try:
                with zipfile.ZipFile(io.BytesIO(data)) as archive:
                    for info in archive.infolist():
                        if info.is_dir() or "__MACOSX" in info.filename or not is_image_name(info.filename):
                            continue
                        items.append((f"{name}/{info.filename}", archive.read(info)))
            except zipfile.BadZipFile:
                st.error(f"File ZIP rusak: {name}")
        elif is_image_name(name):
            items.append((name, data))
    return items


def collect_folder_images(folder: Path) -> list[tuple[str, bytes]]:
    items: list[tuple[str, bytes]] = []
    for path in sorted(folder.rglob("*")):
        if path.is_file() and is_image_name(path.name):
            items.append((path.relative_to(folder).as_posix(), path.read_bytes()))
    return items


def analyze_image(
    detector: ProductDetector,
    name: str,
    data: bytes,
    settings: dict,
    class_names: list[str],
) -> dict:
    frame = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    expected = infer_expected_class(name, class_names)
    if frame is None:
        return {"name": name, "error": "Gambar tidak dapat dibaca", "expected": expected}

    detections, unknowns = detector.detect(
        frame,
        confidence_threshold=settings["confidence"],
        min_area=settings["min_area"],
    )
    known = [item for item in detections if item["class_name"] != "unknown"]
    best = max(known, key=lambda item: item["confidence"]) if known else None
    if best is not None:
        predicted = best["class_name"]
    elif detections:
        predicted = "unknown"
    else:
        predicted = "tidak terdeteksi"

    counts = {cls: 0 for cls in class_names}
    for item in known:
        counts[item["class_name"]] = counts.get(item["class_name"], 0) + 1

    tracks = [SnapshotTrack(idx + 1, item["centroid"]) for idx, item in enumerate(detections)]
    output = draw_overlay(frame, detections, tracks, line_y=-10)  # garis di luar frame
    ok, encoded = cv2.imencode(".jpg", output)

    return {
        "name": name,
        "error": None,
        "expected": expected,
        "predicted": predicted,
        "confidence": best["confidence"] if best else None,
        "counts": counts,
        "unknown_count": len(unknowns),
        "num_objects": len(detections),
        "unknown_logs": [unknown_log_row(item, source=name) for item in unknowns],
        "detections": [
            {
                "kelas": item["class_name"],
                "confidence": round(item["confidence"], 3),
                "bbox": item["bbox"],
                "alasan_unknown": item["reason"] or "-",
            }
            for item in detections
        ],
        "annotated": encoded.tobytes() if ok else None,
    }


def render_upload_results(results: list[dict], class_names: list[str]) -> None:
    valid = [item for item in results if not item["error"]]
    failed = [item for item in results if item["error"]]

    total_counts = {cls: 0 for cls in class_names}
    unknown_total = 0
    for item in valid:
        for cls, value in item["counts"].items():
            total_counts[cls] = total_counts.get(cls, 0) + value
        unknown_total += item["unknown_count"]

    st.subheader("Ringkasan")
    render_state_metrics(total_counts, unknown_total)

    summary = pd.DataFrame(
        [
            {
                "file": item["name"],
                "label folder/nama": item["expected"] or "-",
                "prediksi": item["predicted"],
                "confidence": round(item["confidence"], 3) if item["confidence"] is not None else None,
                "jumlah objek": item["num_objects"],
                "unknown": item["unknown_count"],
                "sesuai": (
                    ("✅" if item["predicted"] == item["expected"] else "❌") if item["expected"] else "-"
                ),
            }
            for item in valid
        ]
    )

    labeled = [item for item in valid if item["expected"]]
    if labeled:
        correct = sum(item["predicted"] == item["expected"] for item in labeled)
        st.success(
            f"Akurasi terhadap label folder/nama file: {correct}/{len(labeled)} "
            f"({correct / len(labeled):.1%})"
        )
        per_class = (
            pd.DataFrame(
                [{"kelas": item["expected"], "benar": item["predicted"] == item["expected"]} for item in labeled]
            )
            .groupby("kelas")["benar"]
            .agg(["sum", "count"])
            .rename(columns={"sum": "benar", "count": "total"})
        )
        per_class["akurasi"] = (per_class["benar"] / per_class["total"]).map("{:.1%}".format)
        st.dataframe(per_class, **STRETCH)

    if not summary.empty:
        st.dataframe(summary, hide_index=True, **STRETCH)
        st.download_button(
            "Download hasil (CSV)",
            summary.to_csv(index=False).encode("utf-8"),
            file_name=f"hasil_deteksi_{datetime.now():%Y%m%d_%H%M%S}.csv",
            mime="text/csv",
        )
        st.bar_chart(pd.Series(total_counts, name="jumlah"))

    if failed:
        st.error("Gagal dibaca: " + ", ".join(item["name"] for item in failed))

    unknown_logs = [row for item in valid for row in item["unknown_logs"]]
    if unknown_logs:
        st.subheader("Log unknown")
        render_logs(unknown_logs)

    st.subheader("Detail per gambar")
    per_page = 12
    pages = max(1, (len(valid) + per_page - 1) // per_page)
    page = st.number_input("Halaman", min_value=1, max_value=pages, value=1, step=1) if pages > 1 else 1
    grid = st.columns(3)
    for idx, item in enumerate(valid[(page - 1) * per_page : page * per_page]):
        with grid[idx % 3]:
            caption = f"{item['name']} → {item['predicted']}"
            if item["confidence"] is not None:
                caption += f" ({item['confidence']:.2f})"
            if item["annotated"]:
                st.image(item["annotated"], caption=caption, **STRETCH)
            if item["detections"]:
                with st.expander("Detail deteksi"):
                    st.dataframe(pd.DataFrame(item["detections"]), hide_index=True, **STRETCH)


def run_upload_mode(detector: ProductDetector, settings: dict, class_names: list[str]) -> None:
    st.markdown(
        "Unggah satu/lebih gambar bungkus produk, **pilih semua file di dalam folder** (Ctrl+A pada dialog), "
        "atau unggah **folder yang di-ZIP**. Jika gambar berada di subfolder bernama kelas "
        f"(`{', '.join(class_names)}`) atau nama filenya diawali nama kelas, app menghitung akurasinya."
    )

    source = st.radio(
        "Sumber gambar",
        ["Upload file / ZIP", "Folder di server (path lokal)"],
        horizontal=True,
    )

    items: list[tuple[str, bytes]] = []
    if source == "Upload file / ZIP":
        uploaded = st.file_uploader(
            "Pilih gambar (jpg, jpeg, png, bmp, webp) atau ZIP berisi folder gambar",
            type=sorted(ext.lstrip(".") for ext in IMAGE_EXTENSIONS) + ["zip"],
            accept_multiple_files=True,
        )
        items = collect_uploaded_images(uploaded)
    else:
        folder_text = st.text_input("Path folder gambar", value=str(RAW_DATASET_DIR))
        folder = Path(folder_text).expanduser()
        if folder.is_dir():
            items = collect_folder_images(folder)
        else:
            st.error("Folder tidak ditemukan di server.")

    if items:
        st.caption(f"{len(items)} gambar siap diproses.")
    if len(items) > MAX_IMAGES_PER_BATCH:
        st.warning(f"Hanya {MAX_IMAGES_PER_BATCH} gambar pertama yang diproses.")
        items = items[:MAX_IMAGES_PER_BATCH]

    cols = st.columns([1, 1, 4])
    process = cols[0].button("Proses deteksi", type="primary", disabled=not items)
    if cols[1].button("Hapus hasil"):
        st.session_state.upload_results = None

    if process:
        results = []
        progress = st.progress(0.0, text="Memproses gambar...")
        for idx, (name, data) in enumerate(items, start=1):
            results.append(analyze_image(detector, name, data, settings, class_names))
            progress.progress(idx / len(items), text=f"Memproses {idx}/{len(items)}: {name}")
        progress.empty()
        st.session_state.upload_results = results

    if st.session_state.upload_results:
        render_upload_results(st.session_state.upload_results, class_names)
    elif not items:
        st.info("Belum ada gambar dipilih.")


# --------------------------------------------------------------------------- #
# Mode 2: Kamera browser (WebRTC) + fallback snapshot
# --------------------------------------------------------------------------- #
class BrowserCameraProcessor(VideoProcessorBase):
    def __init__(self, detector: ProductDetector, settings: dict, class_names: list[str]) -> None:
        self.detector = detector
        self.settings = dict(settings)
        self.tracker = CentroidTracker()
        self.counter = LineCounter(class_names)
        self.unknown_logs: list[dict] = []
        self.chart_rows: list[dict] = []
        self.lock = Lock()

    def update_settings(self, settings: dict) -> None:
        with self.lock:
            self.settings = dict(settings)

    def recv(self, frame):
        image = frame.to_ndarray(format="bgr24")
        with self.lock:
            settings = dict(self.settings)
        line_y = int(image.shape[0] * settings["line_position"] / 100)
        detections, unknowns = self.detector.detect(
            image,
            confidence_threshold=settings["confidence"],
            min_area=settings["min_area"],
        )

        with self.lock:
            tracks = self.tracker.update(detections)
            self.counter.apply(tracks, line_y)
            self.unknown_logs.extend(unknown_log_row(item) for item in unknowns)
            self.unknown_logs = self.unknown_logs[-200:]
            self.chart_rows.append({**self.counter.counts, "unknown": self.counter.unknown_count})
            self.chart_rows = self.chart_rows[-300:]

        output = draw_overlay(image, detections, tracks, line_y)
        return av.VideoFrame.from_ndarray(output, format="bgr24")

    def snapshot(self) -> dict:
        with self.lock:
            return {
                "counts": dict(self.counter.counts),
                "unknown_count": self.counter.unknown_count,
                "unknown_logs": list(self.unknown_logs[-50:]),
                "chart_rows": list(self.chart_rows[-100:]),
            }


def run_browser_camera(detector: ProductDetector, settings: dict, class_names: list[str]) -> None:
    if webrtc_streamer is None or av is None:
        run_browser_snapshot(detector, settings, class_names)
        return

    st.info(
        "Kamera dibuka dari browser pengguna (WebRTC). Jika video tidak muncul di Streamlit Cloud, "
        "tambahkan TURN server di secrets (`ice_servers`) atau gunakan mode Upload gambar."
    )
    ctx = webrtc_streamer(
        key="browser-camera",
        mode=WebRtcMode.SENDRECV,
        rtc_configuration=RTCConfiguration({"iceServers": get_ice_servers()}),
        video_processor_factory=lambda: BrowserCameraProcessor(detector, settings, class_names),
        media_stream_constraints={"video": True, "audio": False},
        async_processing=True,
    )

    if ctx.video_processor:
        ctx.video_processor.update_settings(settings)
        st.button("Refresh metrik kamera browser")
        state = ctx.video_processor.snapshot()
        render_state_metrics(state["counts"], state["unknown_count"])
        if state["chart_rows"]:
            st.line_chart(pd.DataFrame(state["chart_rows"]))
        st.subheader("Log unknown")
        render_logs(state["unknown_logs"])


def run_browser_snapshot(detector: ProductDetector, settings: dict, class_names: list[str]) -> None:
    st.warning(
        "WebRTC tidak tersedia di environment ini. Mode fallback memakai kamera browser bawaan Streamlit "
        "untuk deteksi per snapshot."
    )
    image_file = st.camera_input("Ambil gambar dari kamera browser")
    if image_file is None:
        render_state_metrics({name: 0 for name in class_names}, 0)
        return

    result = analyze_image(detector, "kamera.jpg", image_file.getvalue(), settings, class_names)
    if result["error"]:
        st.error("Gambar kamera tidak dapat dibaca.")
        return

    st.image(result["annotated"], caption=f"Prediksi: {result['predicted']}", **STRETCH)
    render_state_metrics(result["counts"], result["unknown_count"])
    if result["unknown_logs"]:
        st.subheader("Log unknown")
        render_logs(result["unknown_logs"])


# --------------------------------------------------------------------------- #
# Mode 3: Kamera OpenCV (hanya runtime lokal)
# --------------------------------------------------------------------------- #
def run_opencv_camera(detector: ProductDetector, settings: dict, class_names: list[str]) -> None:
    controls = st.columns([1, 1, 1, 3])
    if controls[0].button("Start kamera", type="primary"):
        st.session_state.running = True
    if controls[1].button("Stop kamera"):
        st.session_state.running = False
    if controls[2].button("Reset counter"):
        reset_runtime(class_names)

    left, right = st.columns([3, 2])
    video_slot = left.empty()
    metrics_slot = right.empty()
    chart_slot = right.empty()
    log_slot = right.empty()

    with metrics_slot.container():
        render_metrics()
    with log_slot.container():
        st.subheader("Log unknown")
        render_logs(st.session_state.unknown_logs)

    if not st.session_state.running:
        video_slot.info("Klik Start kamera untuk memulai deteksi real-time (hanya untuk menjalankan di komputer lokal).")
        return

    capture = cv2.VideoCapture(settings["camera_index"])
    if not capture.isOpened():
        st.session_state.running = False
        st.error(
            "Kamera tidak dapat dibuka. Cek camera index/izin kamera. "
            "Di Streamlit Cloud gunakan mode Browser camera atau Upload gambar."
        )
        return

    frame_idx = 0
    try:
        while st.session_state.running:
            ok, frame = capture.read()
            if not ok:
                st.error("Frame kamera tidak dapat dibaca.")
                break

            line_y = int(frame.shape[0] * settings["line_position"] / 100)
            detections, unknowns = detector.detect(
                frame,
                confidence_threshold=settings["confidence"],
                min_area=settings["min_area"],
            )
            tracks = st.session_state.tracker.update(detections)
            st.session_state.counter.apply(tracks, line_y)
            st.session_state.unknown_logs.extend(unknown_log_row(item) for item in unknowns)
            st.session_state.unknown_logs = st.session_state.unknown_logs[-200:]

            output = cv2.cvtColor(draw_overlay(frame, detections, tracks, line_y), cv2.COLOR_BGR2RGB)
            video_slot.image(output, channels="RGB", **STRETCH)

            counter = st.session_state.counter
            st.session_state.chart_rows.append({**counter.counts, "unknown": counter.unknown_count})
            st.session_state.chart_rows = st.session_state.chart_rows[-300:]

            # Update panel kanan tiap 5 frame agar UI tidak berat.
            frame_idx += 1
            if frame_idx % 5 == 0:
                chart_slot.line_chart(pd.DataFrame(st.session_state.chart_rows[-100:]))
                with metrics_slot.container():
                    render_metrics()
                with log_slot.container():
                    st.subheader("Log unknown")
                    render_logs(st.session_state.unknown_logs)

            time.sleep(0.01)
    finally:
        capture.release()


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main() -> None:
    st.set_page_config(page_title="Deteksi Bungkus Minuman", page_icon="🥤", layout="wide")
    st.title("Deteksi dan Counting Bungkus Produk Minuman")

    settings = sidebar()

    if not CLASS_NAMES:
        st.error("Daftar kelas kosong. Cek folder dataset per kelas.")
        return

    if not settings["model_path"].exists():
        init_state(CLASS_NAMES)
        render_model_missing()
        render_metrics()
        return

    try:
        detector = load_detector(str(settings["model_path"]), tuple(CLASS_NAMES))
    except Exception as exc:  # file model rusak / tidak kompatibel
        st.error(f"Gagal memuat model: {exc}")
        return

    # Nama kelas diambil dari model agar selalu cocok dengan hasil training.
    class_names = detector.class_names
    init_state(class_names)

    with st.sidebar.expander("Kelas yang dikenali model"):
        for name in class_names:
            st.write(f"- {name}")

    if settings["mode"] == MODE_UPLOAD:
        run_upload_mode(detector, settings, class_names)
    elif settings["mode"] == MODE_BROWSER:
        run_browser_camera(detector, settings, class_names)
    else:
        run_opencv_camera(detector, settings, class_names)


if __name__ == "__main__":
    main()
