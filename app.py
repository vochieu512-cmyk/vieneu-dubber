from __future__ import annotations

import json
import gc
import importlib.util
import logging
import os
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from uuid import uuid4

_DLL_DIRECTORY_HANDLES: list[Any] = []


def _register_cuda_dll_directories() -> None:
    if os.name != "nt" or not hasattr(os, "add_dll_directory"):
        return

    directories: set[Path] = set()
    for package in ("nvidia.cublas", "nvidia.cudnn"):
        try:
            spec = importlib.util.find_spec(package)
        except (ImportError, ModuleNotFoundError, ValueError):
            spec = None
        if spec and spec.submodule_search_locations:
            for location in spec.submodule_search_locations:
                package_dir = Path(location)
                directories.update((package_dir / "bin", package_dir / "lib"))

    bundle_root = getattr(sys, "_MEIPASS", None)
    if bundle_root:
        root = Path(bundle_root)
        directories.update(
            root / package / folder
            for package in ("nvidia/cublas", "nvidia/cudnn")
            for folder in ("bin", "lib")
        )
    for directory in directories:
        if directory.is_dir():
            os.environ["PATH"] = str(directory) + os.pathsep + os.environ.get("PATH", "")
            try:
                _DLL_DIRECTORY_HANDLES.append(os.add_dll_directory(str(directory)))
            except OSError:
                logging.exception("Could not register CUDA DLL directory %s", directory)


def _configure_logging() -> None:
    candidates = [
        Path.cwd() / "logs" / "app.log",
        Path(os.getenv("LOCALAPPDATA") or Path.home()) / "VieNeuDubber" / "logs" / "app.log",
        Path.home() / "VieNeuDubber" / "logs" / "app.log",
    ]
    for log_path in candidates:
        try:
            log_path.parent.mkdir(parents=True, exist_ok=True)
            logging.basicConfig(
                level=logging.INFO,
                format="%(asctime)s %(levelname)s %(name)s: %(message)s",
                handlers=[
                    logging.FileHandler(log_path, encoding="utf-8"),
                    logging.StreamHandler(),
                ],
                force=True,
            )
            logging.info("Logging to %s", log_path)
            return
        except OSError:
            continue
    logging.basicConfig(level=logging.INFO)
    logging.error("Unable to create logs/app.log in the working or home directory.")


_configure_logging()
_register_cuda_dll_directories()

import gradio as gr

from srt_parser import parse_srt
from srt_writer import format_srt

DEFAULT_MODEL = "pnnbao-ump/VieNeu-TTS-0.3B-lora-ngoc-huyen"
BASE_MODEL = "pnnbao-ump/VieNeu-TTS-0.3B"
_DATA_ROOT = (
    Path(os.getenv("LOCALAPPDATA") or Path.home()) / "VieNeuDubber"
    if os.name == "nt"
    else Path(os.path.abspath(os.getcwd()))
)
OUTPUT_DIR = _DATA_ROOT / "outputs"
_GPU_TTS_LOADED = False


@dataclass
class TTSRuntime:
    model: Any
    repository: str
    device: str


def _tts_backbone(tts: Any) -> tuple[str | None, Any]:
    for attribute in ("backbone", "backbone_model", "model"):
        backbone = getattr(tts, attribute, None)
        if backbone is not None and callable(getattr(backbone, "to", None)):
            return attribute, backbone
    return None, None


def _require_media_tools() -> tuple[str, str]:
    frozen = getattr(sys, "frozen", False)
    app_dir = Path(sys.executable).resolve().parent if frozen else Path(__file__).resolve().parent
    bundled_ffmpeg = app_dir / "ffmpeg.exe"
    bundled_ffprobe = app_dir / "ffprobe.exe"
    if frozen:
        ffmpeg = str(bundled_ffmpeg) if bundled_ffmpeg.is_file() else None
        ffprobe = str(bundled_ffprobe) if bundled_ffprobe.is_file() else None
    else:
        ffmpeg = str(bundled_ffmpeg) if bundled_ffmpeg.is_file() else shutil.which("ffmpeg")
        ffprobe = str(bundled_ffprobe) if bundled_ffprobe.is_file() else shutil.which("ffprobe")
    if not ffmpeg or not ffprobe:
        if frozen:
            logging.error("Packaged FFmpeg tools are missing from %s.", app_dir)
            raise RuntimeError("Bản ứng dụng thiếu ffmpeg.exe hoặc ffprobe.exe trong thư mục cài đặt.")
        logging.error("FFmpeg and FFprobe are not available beside the app or on PATH.")
        raise RuntimeError("Cần cài FFmpeg và FFprobe, rồi thêm chúng vào PATH.")
    return ffmpeg, ffprobe


def _probe_video(path: str, ffprobe: str) -> tuple[float, bool]:
    result = subprocess.run(
        [ffprobe, "-v", "error", "-show_entries", "format=duration:stream=codec_type", "-of", "json", path],
        capture_output=True, text=True, check=True,
    )
    info = json.loads(result.stdout)
    duration = float(info["format"]["duration"])
    has_audio = any(stream.get("codec_type") == "audio" for stream in info["streams"])
    if duration <= 0:
        raise RuntimeError("Không xác định được thời lượng video.")
    return duration, has_audio


def _merge_lora(tts: Any, repo: str, original_error: Exception | None = None) -> None:
    attribute, backbone = _tts_backbone(tts)
    if backbone is not None and callable(getattr(backbone, "merge_and_unload", None)):
        setattr(tts, attribute, backbone.merge_and_unload())
        return
    if original_error is None:
        return

    if backbone is None or attribute is None:
        raise RuntimeError(
            "VieNeu không cung cấp backbone để hợp nhất LoRA sau lỗi PEFT."
        ) from original_error
    try:
        from peft import PeftModel

        setattr(tts, attribute, PeftModel.from_pretrained(backbone, repo).merge_and_unload())
    except Exception as merge_error:
        raise RuntimeError(
            f"Không nạp được LoRA bằng PEFT ({original_error}) và không thể merge_and_unload "
            f"({merge_error})."
        ) from merge_error


def _set_tts_precision(tts: Any, device: str, torch: Any) -> None:
    _, backbone = _tts_backbone(tts)
    if backbone is not None:
        if device == "cuda":
            backbone.to(device="cuda", dtype=torch.float16)
        else:
            backbone.to(device="cpu")


def _load_tts_runtime(repo: str, device: str, torch: Any) -> TTSRuntime:
    logging.info("TTS load step 2/5: importing vieneu (device=%s).", device)
    try:
        from vieneu import Vieneu
    except Exception as exc:
        logging.exception("TTS load step 2/5 failed: could not import vieneu.")
        raise RuntimeError(f"Không import được vieneu: {exc}") from exc

    logging.info("TTS load step 3/5: initializing base model %s (device=%s).", BASE_MODEL, device)
    try:
        tts = Vieneu(
            mode="standard",
            backbone_repo=BASE_MODEL,
            backbone_device=device,
            codec_device="cpu",
            gguf_filename=None,
        )
        if tts is None:
            raise RuntimeError("Vieneu trả về None khi khởi tạo base model.")
    except Exception as exc:
        logging.exception("TTS load step 3/5 failed: could not initialize the base model.")
        raise RuntimeError(f"Không khởi tạo được base model {BASE_MODEL}: {exc}") from exc

    logging.info("TTS load step 4/5: loading LoRA adapter %s.", repo)
    try:
        tts.load_lora_adapter(repo)
    except Exception as exc:
        logging.exception("PEFT adapter load failed; trying to merge the LoRA directly.")
        try:
            _merge_lora(tts, repo, exc)
        except Exception:
            logging.exception("TTS load step 4/5 failed: could not load or merge LoRA %s.", repo)
            raise
    else:
        try:
            _merge_lora(tts, repo)
        except Exception:
            logging.exception("TTS load step 4/5 failed: could not merge LoRA %s.", repo)
            raise

    logging.info("TTS load step 5/5: setting model precision (device=%s).", device)
    try:
        _set_tts_precision(tts, device, torch)
    except Exception:
        logging.exception("TTS load step 5/5 failed: could not set model precision.")
        raise
    return TTSRuntime(tts, repo, device)


def _release_cuda_memory(torch: Any) -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _is_cuda_oom(error: Exception) -> bool:
    import torch

    return isinstance(error, torch.cuda.OutOfMemoryError)


def _fallback_tts_to_cpu(runtime: TTSRuntime) -> TTSRuntime:
    global _GPU_TTS_LOADED
    import torch

    runtime.model = None
    _GPU_TTS_LOADED = False
    _release_cuda_memory(torch)
    try:
        return _load_tts_runtime(runtime.repository, "cpu", torch)
    except Exception as exc:
        logging.exception("Could not reload TTS on CPU.")
        raise gr.Error(f"Không thể chuyển model TTS sang CPU: {exc}") from exc


def load_model(model_repo: str, previous_runtime: Any = None) -> tuple[Any, str]:
    global _GPU_TTS_LOADED
    repo = model_repo.strip()
    if not repo:
        raise gr.Error("Nhập LoRA model repository trên Hugging Face.")
    if "lora" not in repo.lower():
        raise gr.Error("Model Ngọc Huyền cần một repository LoRA tương thích với VieNeu-TTS-0.3B.")

    if isinstance(previous_runtime, TTSRuntime) and previous_runtime.model is not None:
        release_tts_model(previous_runtime)

    logging.info("TTS load step 1/5: importing torch.")
    try:
        import torch
    except Exception as exc:
        logging.exception("TTS load step 1/5 failed: could not import torch.")
        raise gr.Error(f"Không import được PyTorch: {exc}") from exc

    device = "cuda" if torch.cuda.is_available() else "cpu"
    try:
        runtime = _load_tts_runtime(repo, device, torch)
    except torch.cuda.OutOfMemoryError as exc:
        logging.exception("CUDA ran out of memory while loading TTS; retrying on CPU.")
        _release_cuda_memory(torch)
        if device != "cuda":
            raise gr.Error("Hết bộ nhớ GPU khi nạp model TTS.") from exc
        try:
            runtime = _load_tts_runtime(repo, "cpu", torch)
        except Exception as cpu_error:
            logging.exception("Could not load TTS on CPU after CUDA OOM.")
            raise gr.Error(f"Hết VRAM khi nạp model; chuyển sang CPU cũng thất bại: {cpu_error}") from cpu_error
    except Exception as exc:
        logging.exception("Could not load the TTS model.")
        raise gr.Error(
            "Không tải được LoRA Ngọc Huyền. Hãy kiểm tra model ID/quyền truy cập, "
            f"kết nối Internet và base model {BASE_MODEL}. Chi tiết: {exc}"
        ) from exc

    _GPU_TTS_LOADED = runtime.device == "cuda"
    return runtime, f"Đã nạp LoRA: {repo} trên base model {BASE_MODEL} ({runtime.device})."


def _new_asr_model(model_size: str, device: str, compute_type: str) -> Any:
    from faster_whisper import WhisperModel

    return WhisperModel(model_size, device=device, compute_type=compute_type)


def _transcribe_segments(model_size: str, audio_path: Path, language: str | None) -> tuple[list[tuple[float, float, str]], Any, str]:
    import ctranslate2
    import torch

    use_cuda = ctranslate2.get_cuda_device_count() > 0
    attempts = [("cuda", "int8_float16"), ("cuda", "int8"), ("cpu", "int8")] if use_cuda else [("cpu", "int8")]
    last_error: Exception | None = None
    for device, compute_type in attempts:
        model = None
        segments = None
        try:
            logging.info("Loading Faster-Whisper model=%s device=%s compute_type=%s", model_size, device, compute_type)
            model = _new_asr_model(model_size, device, compute_type)
            segments, info = model.transcribe(
                str(audio_path), language=language or None, beam_size=5, vad_filter=True
            )
            rows = [(segment.start, segment.end, segment.text) for segment in segments]
            return rows, info, device
        except torch.cuda.OutOfMemoryError as exc:
            last_error = exc
            logging.exception("CUDA OOM using Faster-Whisper %s/%s.", device, compute_type)
            if device != "cuda":
                raise
        except Exception as exc:
            last_error = exc
            logging.exception("Faster-Whisper failed using %s/%s.", device, compute_type)
            if device == "cpu":
                raise
        finally:
            if segments is not None:
                del segments
            if model is not None:
                del model
            _release_cuda_memory(torch)
    raise RuntimeError(f"Không thể chạy Faster-Whisper với cấu hình GPU hoặc CPU: {last_error}") from last_error


def release_tts_model(runtime: Any) -> tuple[None, str]:
    global _GPU_TTS_LOADED
    if isinstance(runtime, TTSRuntime) and runtime.model is not None:
        import torch

        runtime.model = None
        _release_cuda_memory(torch)
        logging.info("Released TTS model from %s.", runtime.device)
    _GPU_TTS_LOADED = False
    return None, "Đã giải phóng model TTS khỏi bộ nhớ."


def transcribe_to_srt(
    video_path: str | None,
    model_size: str,
    language: str | None,
    tts_runtime: Any = None,
    progress: gr.Progress = gr.Progress(),
) -> tuple[str, str]:
    if not video_path:
        raise gr.Error("Hãy chọn video trước.")
    if _GPU_TTS_LOADED or (
        isinstance(tts_runtime, TTSRuntime) and tts_runtime.model is not None and tts_runtime.device == "cuda"
    ):
        raise gr.Error("Hãy giải phóng model TTS trước khi tạo SRT để dành VRAM cho Whisper.")
    if model_size not in {"small", "medium", "large-v3-turbo"}:
        raise gr.Error("Kích thước model nhận dạng không hợp lệ.")

    ffmpeg, _ = _require_media_tools()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    audio_path = OUTPUT_DIR / f"asr-{uuid4().hex}.wav"
    srt_path = OUTPUT_DIR / f"subtitles-{uuid4().hex}.srt"

    try:
        extraction = subprocess.run(
            [ffmpeg, "-y", "-i", video_path, "-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(audio_path)],
            capture_output=True, text=True,
        )
        if extraction.returncode:
            logging.error(
                "FFmpeg audio extraction failed (exit %s):\n%s",
                extraction.returncode,
                extraction.stderr,
            )
            details = extraction.stderr.strip().splitlines()
            message = details[-1] if details else "Không trích được âm thanh."
            raise gr.Error(f"Không đọc được âm thanh video: {message}")

        progress(0, desc="Đang nạp model nhận dạng tiếng nói")
        rows, info, device = _transcribe_segments(model_size, audio_path, language)
        progress(0.9, desc=f"Đã nhận dạng {len(rows)} đoạn")

        contents = format_srt(rows)
        if not contents:
            raise gr.Error("Không nhận diện được lời nói trong video.")

        srt_path.write_text(contents, encoding="utf-8")
        logging.info("Created SRT with %s cues using %s on %s.", len(rows), model_size, device)
        return str(srt_path), (
            f"Đã tạo {len(rows)} đoạn phụ đề (ngôn ngữ: {info.language}, model: {model_size}, "
            f"thiết bị: {'NVIDIA CUDA' if device == 'cuda' else 'CPU'}). Bạn có thể sửa SRT rồi tạo video lồng tiếng."
        )
    except gr.Error:
        raise
    except Exception as exc:
        logging.exception("Speech recognition failed.")
        if "OutOfMemoryError" in type(exc).__name__:
            raise gr.Error(f"Không đủ bộ nhớ khi nhận dạng tiếng nói: {exc}") from exc
        raise gr.Error(f"Lỗi nhận dạng tiếng nói: {exc}") from exc
    finally:
        audio_path.unlink(missing_ok=True)


def dub_video(
    video_path: str | None,
    srt_path: str | None,
    tts: Any,
    reference_audio: str | None,
    reference_text: str,
    original_volume: float,
    voice_volume: float,
    progress: gr.Progress = gr.Progress(),
) -> tuple[str | None, str]:
    if tts is None:
        raise gr.Error("Hãy nạp model trước.")
    if not isinstance(tts, TTSRuntime):
        raise gr.Error("Trạng thái model TTS không hợp lệ. Hãy nạp lại model.")
    if tts.model is None:
        raise gr.Error("Model TTS đã được giải phóng. Hãy nạp lại model trước khi lồng tiếng.")
    if not video_path or not srt_path:
        raise gr.Error("Hãy chọn cả video và file SRT.")
    if not reference_audio:
        raise gr.Error("Hãy tải audio mẫu giọng Ngọc Huyền lên.")
    if not reference_text.strip():
        raise gr.Error("Nhập chính xác nội dung được nói trong audio mẫu.")

    ffmpeg, ffprobe = _require_media_tools()

    try:
        srt_contents = Path(srt_path).read_text(encoding="utf-8-sig")
    except (OSError, UnicodeError) as exc:
        logging.exception("Could not read the selected SRT file.")
        raise gr.Error(f"Không đọc được file SRT: {exc}") from exc

    cues = parse_srt(srt_contents)
    if not cues:
        raise gr.Error("Không tìm thấy câu thoại hợp lệ trong file SRT.")

    import numpy as np
    import soundfile as sf

    try:
        duration, has_audio = _probe_video(video_path, ffprobe)
    except (subprocess.CalledProcessError, KeyError, ValueError, json.JSONDecodeError) as exc:
        logging.exception("Could not probe the input video.")
        details = getattr(exc, "stderr", None)
        message = details.strip().splitlines()[-1] if details and details.strip() else str(exc)
        raise gr.Error(f"Không đọc được video: {message}") from exc

    runtime = tts
    model = runtime.model
    sample_rate = int(getattr(model, "sample_rate", 48_000))
    track = np.zeros(int(np.ceil(duration * sample_rate)), dtype=np.float32)

    try:
        reference_codes = model.encode_reference(reference_audio)
    except Exception as exc:
        logging.exception("Could not encode the reference voice.")
        if _is_cuda_oom(exc):
            del model
            runtime = _fallback_tts_to_cpu(runtime)
            model = runtime.model
            try:
                reference_codes = model.encode_reference(reference_audio)
            except Exception as cpu_error:
                logging.exception("Could not encode the reference voice on CPU.")
                raise gr.Error(f"Hết VRAM và xử lý audio mẫu trên CPU cũng thất bại: {cpu_error}") from cpu_error
        else:
            raise gr.Error(f"Không xử lý được audio mẫu giọng: {exc}") from exc

    import torch

    for index, cue in enumerate(cues, start=1):
        progress(index / len(cues), desc=f"Đang đọc câu {index}/{len(cues)}")
        if cue.start_ms / 1000 >= duration:
            continue
        try:
            speech = model.infer(
                cue.text,
                ref_codes=reference_codes,
                ref_text=reference_text.strip(),
                show_progress=False,
                apply_watermark=False,
            )
        except torch.cuda.OutOfMemoryError as exc:
            logging.exception("CUDA OOM while generating cue %s; retrying TTS on CPU.", index)
            if runtime.device != "cuda":
                raise gr.Error(f"Không đủ bộ nhớ khi tạo giọng ở câu {index}: {exc}") from exc
            del model
            del reference_codes
            runtime = _fallback_tts_to_cpu(runtime)
            model = runtime.model
            try:
                reference_codes = model.encode_reference(reference_audio)
                speech = model.infer(
                    cue.text,
                    ref_codes=reference_codes,
                    ref_text=reference_text.strip(),
                    show_progress=False,
                    apply_watermark=False,
                )
            except Exception as cpu_error:
                logging.exception("TTS retry failed on CPU at cue %s.", index)
                raise gr.Error(f"Lỗi tạo giọng ở câu {index} sau khi chuyển sang CPU: {cpu_error}") from cpu_error
        except Exception as exc:
            logging.exception("TTS inference failed at cue %s.", index)
            raise gr.Error(f"Lỗi tạo giọng ở câu {index}: {exc}") from exc
        try:
            if hasattr(speech, "detach"):
                speech = speech.detach().float().cpu().numpy()
            speech = np.asarray(speech, dtype=np.float32).reshape(-1)
            start = int(cue.start_ms * sample_rate / 1000)
            count = min(len(speech), len(track) - start)
            if count > 0:
                track[start : start + count] += speech[:count]
        finally:
            del speech
            _release_cuda_memory(torch)

    peak = float(np.max(np.abs(track))) if track.size else 0.0
    if peak > 1:
        track /= peak

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(prefix="narration-", suffix=".wav", dir=OUTPUT_DIR, delete=False) as wav_file:
        narration_path = Path(wav_file.name)
    output_path = OUTPUT_DIR / f"dubbed-{uuid4().hex}.mp4"
    sf.write(str(narration_path), track, sample_rate, subtype="PCM_16")

    narration_gain = max(0.0, float(voice_volume)) / 100
    original_gain = max(0.0, float(original_volume)) / 100
    filters = (
        f"[0:a]volume={original_gain}[original];"
        f"[1:a]volume={narration_gain}[voice];"
        "[original][voice]amix=inputs=2:duration=longest:dropout_transition=0,"
        "alimiter=limit=0.95[mix]"
        if has_audio
        else f"[1:a]volume={narration_gain},alimiter=limit=0.95[mix]"
    )
    command = [ffmpeg, "-y", "-i", video_path, "-i", str(narration_path)]
    command += ["-filter_complex", filters, "-map", "0:v:0", "-map", "[mix]"]
    command += [
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "22", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "192k", "-t", f"{duration:.3f}", "-movflags", "+faststart", str(output_path),
    ]

    try:
        result = subprocess.run(command, capture_output=True, text=True)
        if result.returncode:
            logging.error("FFmpeg render failed (exit %s):\n%s", result.returncode, result.stderr)
            details = result.stderr.strip().splitlines()
            raise RuntimeError(details[-1] if details else "FFmpeg không xuất được video.")
        if not output_path.is_file() or output_path.stat().st_size == 0:
            raise RuntimeError("FFmpeg kết thúc nhưng không tạo được file video.")
    except Exception as exc:
        logging.exception("Video rendering failed.")
        output_path.unlink(missing_ok=True)
        raise gr.Error(f"Lỗi ghép video: {exc}") from exc
    finally:
        narration_path.unlink(missing_ok=True)

    return str(output_path), f"Hoàn tất: {len(cues)} câu thoại. Âm thanh gốc được giữ ở mức {original_volume:.0f}%."


def run_self_test() -> int:
    print(f"Python: {sys.version.split()[0]}")
    try:
        import llama_cpp

        llama_cpp_version = getattr(llama_cpp, "__version__", "unknown")
        print(f"llama_cpp: {llama_cpp_version}")
    except Exception as exc:
        logging.exception("Unable to import llama_cpp.")
        print(f"llama_cpp: FAILED to import ({type(exc).__name__}: {exc})")

    try:
        import torch

        print(f"torch: {torch.__version__}")
        cuda_visible = torch.cuda.is_available()
        print(f"CUDA visible to PyTorch: {cuda_visible}")
        if cuda_visible:
            try:
                free_bytes, total_bytes = torch.cuda.mem_get_info()
                print(f"VRAM free: {free_bytes / 1024**3:.2f} GiB / {total_bytes / 1024**3:.2f} GiB")
            except Exception:
                logging.exception("Unable to query free CUDA VRAM.")
                print("VRAM free: unavailable (see logs/app.log)")
    except Exception:
        logging.exception("Unable to import PyTorch.")
        print("torch: unavailable (see logs/app.log)")
        return 1

    try:
        import ctranslate2

        ctranslate2_version = getattr(ctranslate2, "__version__", "unknown")
        cuda_count = ctranslate2.get_cuda_device_count()
        print(f"ctranslate2: {ctranslate2_version}; CUDA devices: {cuda_count}")
    except Exception:
        logging.exception("Unable to load CTranslate2.")
        print("ctranslate2: unavailable (see logs/app.log)")
        return 1

    try:
        ffmpeg, _ = _require_media_tools()
        result = subprocess.run([ffmpeg, "-version"], capture_output=True, text=True, timeout=15)
        if result.returncode:
            raise RuntimeError(result.stderr.strip() or f"exit code {result.returncode}")
        print(f"FFmpeg: OK ({ffmpeg})")
    except Exception as exc:
        logging.exception("FFmpeg self-test failed.")
        print(f"FFmpeg: FAILED ({exc})")
        return 1

    last_error: Exception | None = None
    attempts = [("cuda", "int8_float16"), ("cuda", "int8"), ("cpu", "int8")] if cuda_count else [("cpu", "int8")]
    for device, compute_type in attempts:
        model = None
        try:
            model = _new_asr_model("tiny", device, compute_type)
            print(f"Faster-Whisper tiny: loaded ({device}, {compute_type})")
            return 0
        except Exception as exc:
            last_error = exc
            logging.exception("Faster-Whisper tiny model load failed using %s/%s.", device, compute_type)
        finally:
            if model is not None:
                del model
            _release_cuda_memory(torch)
    print(f"Faster-Whisper tiny: FAILED ({last_error})")
    return 1


with gr.Blocks(title="VieNeu Dubber") as app:
    gr.Markdown(
        "# VieNeu Dubber\n"
        "Tạo SRT từ tiếng video, đọc phụ đề bằng VieNeu-TTS, ghép giọng và chỉnh âm lượng tiếng gốc."
    )
    model_state = gr.State(None)

    with gr.Row():
        model_repo = gr.Textbox(
            label="Ngọc Huyền LoRA (Hugging Face model)",
            value=os.getenv("VIENEU_MODEL_REPO", DEFAULT_MODEL),
            info=f"LoRA dùng chung base model {BASE_MODEL}.",
        )
        load_button = gr.Button("Nạp model", variant="primary")
        unload_button = gr.Button("Giải phóng model")
    model_status = gr.Markdown("Model chưa được nạp.")
    load_button.click(load_model, inputs=[model_repo, model_state], outputs=[model_state, model_status])
    unload_button.click(release_tts_model, inputs=model_state, outputs=[model_state, model_status])

    with gr.Row():
        video_input = gr.File(label="Video", file_types=["video"], type="filepath")
        srt_input = gr.File(label="Phụ đề .srt", file_types=[".srt"], type="filepath")

    with gr.Accordion("Tạo phụ đề tự động từ tiếng video", open=True):
        with gr.Row():
            asr_model = gr.Dropdown(
                choices=[
                    ("Nhẹ, nhanh (small)", "small"),
                    ("Cân bằng (medium)", "medium"),
                    ("Chính xác hơn (large-v3-turbo)", "large-v3-turbo"),
                ],
                value="large-v3-turbo",
                label="Model nhận dạng",
            )
            asr_language = gr.Dropdown(
                choices=[("Tự nhận diện", ""), ("Tiếng Việt", "vi"), ("English", "en")],
                value="",
                label="Ngôn ngữ âm thanh",
            )
        transcribe_button = gr.Button("Nghe video và tạo SRT")
        transcribe_status = gr.Markdown()
        transcribe_button.click(
            transcribe_to_srt,
            inputs=[video_input, asr_model, asr_language, model_state],
            outputs=[srt_input, transcribe_status],
        )

    reference_audio = gr.Audio(
        label="Audio mẫu giọng Ngọc Huyền (nên dùng đoạn rõ tiếng)",
        type="filepath",
        format="wav",
    )
    reference_text = gr.Textbox(
        label="Nội dung chính xác trong audio mẫu",
        placeholder="Gõ đúng từng từ được nói trong audio mẫu",
    )
    original_volume = gr.Slider(0, 150, value=20, step=1, label="Âm lượng tiếng gốc (%)")
    voice_volume = gr.Slider(0, 200, value=100, step=1, label="Âm lượng giọng đọc (%)")
    render_button = gr.Button("Tạo video lồng tiếng", variant="primary")
    output_video = gr.Video(label="Video hoàn tất")
    status = gr.Markdown()
    render_button.click(
        dub_video,
        inputs=[
            video_input, srt_input, model_state, reference_audio, reference_text,
            original_volume, voice_volume,
        ],
        outputs=[output_video, status],
    )


if __name__ == "__main__":
    if "--self-test" in sys.argv:
        raise SystemExit(run_self_test())
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    app.queue(default_concurrency_limit=1).launch(
        server_name="127.0.0.1",
        inbrowser=True,
        allowed_paths=[str(OUTPUT_DIR)],
    )
