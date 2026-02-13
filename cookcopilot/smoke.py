"""Smoke test entrypoint for local setup validation.

Day-0 smoke = MP4 -> model.infer(frame) -> overlay -> annotated MP4 + JSONL log.
"""

import json
import os
import site
import sys
import time
from pathlib import Path

import cv2
import supervision as sv
from tqdm import tqdm

from cookcopilot.config import settings
from cookcopilot.vision.roboflow_run import load_roboflow_model


def _bootstrap_conda_libstdcpp() -> None:
    """Re-exec with Conda libstdc++ preloaded when available on Linux."""
    if os.name != "posix":
        return
    if os.getenv("COOKCOPILOT_LIBSTDCPP_BOOTSTRAPPED") == "1":
        return

    conda_prefix = os.getenv("CONDA_PREFIX")
    if not conda_prefix:
        return

    conda_libstdcpp = Path(conda_prefix) / "lib" / "libstdc++.so.6"
    if not conda_libstdcpp.exists():
        return

    # pip-installed CUDA runtime wheels place libs under site-packages/nvidia/*/lib
    # and ORT CUDA provider needs these directories on LD_LIBRARY_PATH.
    nvidia_lib_paths: list[str] = []
    for sp in site.getsitepackages():
        for rel in ("nvidia/cudnn/lib", "nvidia/cublas/lib"):
            candidate = Path(sp) / rel
            if candidate.exists():
                nvidia_lib_paths.append(str(candidate))

    env = os.environ.copy()
    current_preload = env.get("LD_PRELOAD", "").strip()
    preload_parts = [p for p in current_preload.split() if p]
    if str(conda_libstdcpp) not in preload_parts:
        preload_parts.insert(0, str(conda_libstdcpp))
    env["LD_PRELOAD"] = " ".join(preload_parts)

    current_ld_library_path = env.get("LD_LIBRARY_PATH", "")
    existing_ld_paths = [p for p in current_ld_library_path.split(":") if p]
    for path in reversed(nvidia_lib_paths):
        if path not in existing_ld_paths:
            existing_ld_paths.insert(0, path)
    env["LD_LIBRARY_PATH"] = ":".join(existing_ld_paths)
    env["COOKCOPILOT_LIBSTDCPP_BOOTSTRAPPED"] = "1"

    os.execvpe(sys.executable, [sys.executable, "-m", "cookcopilot.smoke"], env)


def _ensure_parent(path: str) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)


def _get_annotators():
    # Supervision renamed some annotators across versions; be resilient.
    box_annotator_cls = getattr(sv, "BoxAnnotator", None) or getattr(
        sv, "BoundingBoxAnnotator"
    )
    return box_annotator_cls(), sv.LabelAnnotator()


def _extract_labels(result: dict) -> list[str]:
    labels: list[str] = []
    for pred in result.get("predictions", []) or []:
        class_name = pred.get("class") or pred.get("class_name") or "obj"
        confidence = pred.get("confidence")
        labels.append(f"{class_name} {confidence:.2f}" if confidence else class_name)
    return labels


def _result_to_dict(result) -> dict:
    """Normalize inference response object to plain dict."""
    if isinstance(result, dict):
        return result
    if hasattr(result, "model_dump"):
        return result.model_dump()
    if hasattr(result, "dict"):
        return result.dict()
    return {}


def _normalize_prediction_schema(result: dict) -> dict:
    """Map inference response prediction keys to supervision-expected format."""
    preds = result.get("predictions", []) or []
    normalized: list[dict] = []
    for pred in preds:
        if not isinstance(pred, dict):
            continue
        updated = dict(pred)
        if "class" not in updated and "class_name" in updated:
            updated["class"] = updated["class_name"]
        if updated.get("tracker_id") is None:
            updated.pop("tracker_id", None)
        normalized.append(updated)
    result["predictions"] = normalized
    return result


def main() -> None:
    """Run end-to-end local smoke pipeline over one video."""
    _bootstrap_conda_libstdcpp()

    print("ROBOFLOW_MODEL_ID =", settings.roboflow_model_id)
    print("ROBOFLOW_API_KEY set =", bool(settings.roboflow_api_key))
    print("VIDEO_PATH =", settings.video_path)
    print("OUTPUT_VIDEO_PATH =", settings.output_video_path)
    print("OUTPUT_LOG_PATH =", settings.output_log_path)

    if not Path(settings.video_path).exists():
        raise FileNotFoundError(f"Video not found: {settings.video_path}")

    _ensure_parent(settings.output_video_path)
    _ensure_parent(settings.output_log_path)

    model = load_roboflow_model(
        model_id=settings.roboflow_model_id,
        api_key=settings.roboflow_api_key,
    )

    cap = cv2.VideoCapture(settings.video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {settings.video_path}")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS)) or 30.0
    total_input_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    expected_frames = (
        min(total_input_frames, settings.max_frames)
        if settings.max_frames and total_input_frames
        else (settings.max_frames or total_input_frames)
    )

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(settings.output_video_path, fourcc, fps, (width, height))
    box_annotator, label_annotator = _get_annotators()

    frames = 0
    frames_with_dets = 0
    start_time = time.time()
    last_tick = start_time

    with open(settings.output_log_path, "w", encoding="utf-8") as log_file:
        progress = tqdm(
            total=expected_frames if expected_frames > 0 else None,
            unit="frame",
            desc="smoke",
            dynamic_ncols=True,
        )
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break

                if settings.stride > 1 and (frames % settings.stride) != 0:
                    writer.write(frame)
                    frames += 1
                    progress.update(1)
                    continue

                infer_start = time.time()
                results = model.infer(
                    frame,
                    confidence=settings.confidence,
                    iou_threshold=settings.iou_threshold,
                )
                infer_ms = (time.time() - infer_start) * 1000.0

                result = results[0] if isinstance(results, list) else results
                result_dict = _result_to_dict(result)
                result_dict = _normalize_prediction_schema(result_dict)
                detections = sv.Detections.from_inference(result_dict)
                if len(detections) > 0:
                    frames_with_dets += 1

                labels = _extract_labels(result_dict)
                annotated = box_annotator.annotate(scene=frame, detections=detections)
                annotated = label_annotator.annotate(
                    scene=annotated, detections=detections, labels=labels
                )

                now = time.time()
                inst_fps = 1.0 / max(now - last_tick, 1e-6)
                last_tick = now
                hud = (
                    f"{settings.roboflow_model_id} | fps={inst_fps:.1f} | "
                    f"dets={len(detections)} | infer={infer_ms:.1f}ms"
                )
                cv2.putText(
                    annotated,
                    hud,
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255, 255, 255),
                    2,
                    cv2.LINE_AA,
                )

                writer.write(annotated)

                classes = sorted(
                    {
                        p.get("class") or p.get("class_name")
                        for p in (result_dict.get("predictions", []) or [])
                        if p.get("class") or p.get("class_name")
                    }
                )
                log_file.write(
                    json.dumps(
                        {
                            "frame_index": frames,
                            "num_detections": int(len(detections)),
                            "classes": classes[:12],
                            "inst_fps": inst_fps,
                            "infer_ms": infer_ms,
                            "model_id": settings.roboflow_model_id,
                        }
                    )
                    + "\n"
                )

                if settings.display:
                    cv2.imshow("cookcopilot-smoke", annotated)
                    if (cv2.waitKey(1) & 0xFF) == ord("q"):
                        break

                frames += 1
                progress.update(1)
                progress.set_postfix(
                    dets=int(len(detections)),
                    infer_ms=f"{infer_ms:.1f}",
                )
                if settings.max_frames and frames >= settings.max_frames:
                    break
        finally:
            progress.close()
            cap.release()
            writer.release()
            cv2.destroyAllWindows()

    elapsed = max(time.time() - start_time, 1e-6)
    avg_fps = frames / elapsed
    input_duration_s = (frames / fps) if fps else 0.0
    realtime_factor = (elapsed / input_duration_s) if input_duration_s else 0.0

    print("\n[SMOKE SUMMARY]")
    print("frames_processed =", frames)
    print("frames_with_detections =", frames_with_dets)
    print(f"avg_fps = {avg_fps:.2f}")
    print(f"elapsed_s = {elapsed:.2f}")
    print(f"input_duration_s = {input_duration_s:.2f}")
    print(f"realtime_factor = {realtime_factor:.2f}x")
    print("wrote_video =", settings.output_video_path)
    print("wrote_log =", settings.output_log_path)


if __name__ == "__main__":
    main()
