import base64
import logging
import os
import platform
import re
import shutil
import subprocess
import tempfile
from typing import List, Optional, Tuple, Union

import imageio_ffmpeg
import requests

from .ASRData import ASRDataSeg, aggregate_words_to_segments
from .BaseASR import BaseASR


# 默认阿里云百炼 Token Plan API Key（公开发布版本保持为空，由用户自行配置）
DEFAULT_QWEN_API_KEY = ""

# 阿里云百炼 Token Plan 语音识别原生多模态接口地址
DEFAULT_QWEN_ENDPOINT = "https://token-plan.cn-beijing.maas.aliyuncs.com/api/v1/services/aigc/multimodal-generation/generation"

# 千问非实时语音识别模型
QWEN_ASR_MODEL = "qwen-audio-3.0-asr-flash"

# 支持的音频 MIME 类型映射
AUDIO_MIME_TYPES = {
    "aac": "audio/aac",
    "amr": "audio/amr",
    "flac": "audio/flac",
    "m4a": "audio/mp4",
    "mp3": "audio/mpeg",
    "ogg": "audio/ogg",
    "opus": "audio/opus",
    "wav": "audio/wav",
    "webm": "audio/webm",
}


class QwenASR(BaseASR):
    """阿里云百炼千问语音识别接口 (千问接口 / qwen-audio-3.0-asr-flash)"""

    def __init__(
        self,
        audio_path: Union[str, bytes],
        use_cache: bool = False,
        api_key: Optional[str] = None,
        endpoint: Optional[str] = None,
        model_name: str = QWEN_ASR_MODEL,
        max_chars_per_line: int = 18,
        max_chunk_seconds: int = 240,
    ):
        super().__init__(audio_path, use_cache=use_cache)
        self.api_key = self._resolve_api_key(api_key)
        self.endpoint = endpoint or os.environ.get("QWEN_ASR_ENDPOINT") or DEFAULT_QWEN_ENDPOINT
        self.model_name = model_name
        self.max_chars_per_line = max_chars_per_line
        self.max_chunk_seconds = max_chunk_seconds

    def _resolve_api_key(self, api_key: Optional[str] = None) -> str:
        """
        按以下优先级获取千问 API Key：
        1. 构造函数显式传入的 api_key
        2. 环境变量 TOKEN_PLAN_API_KEY 或 QWEN_API_KEY
        3. 项目根目录或当前工作目录下的 qwen_key.txt 文件
        4. 本模块硬编码的 DEFAULT_QWEN_API_KEY
        """
        if api_key and api_key.strip():
            return api_key.strip()

        env_key = os.environ.get("TOKEN_PLAN_API_KEY") or os.environ.get("QWEN_API_KEY")
        if env_key and env_key.strip():
            return env_key.strip()

        candidate_dirs = [
            os.getcwd(),
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        ]
        for c_dir in candidate_dirs:
            key_file = os.path.join(c_dir, "qwen_key.txt")
            if os.path.exists(key_file):
                try:
                    with open(key_file, "r", encoding="utf-8") as f:
                        content = f.read().strip()
                        if content:
                            return content
                except Exception:
                    pass

        return DEFAULT_QWEN_API_KEY or ""

    def _get_audio_format(self) -> str:
        """获取音频格式扩展名"""
        if isinstance(self.audio_path, str):
            ext = self.audio_path.rsplit(".", 1)[-1].lower()
            if ext in AUDIO_MIME_TYPES:
                return ext
        return "mp3"

    @staticmethod
    def _get_ffmpeg_bin() -> str:
        """获取可用的 ffmpeg 可执行文件路径"""
        return shutil.which("ffmpeg") or imageio_ffmpeg.get_ffmpeg_exe()

    @staticmethod
    def _subprocess_kwargs() -> dict:
        if platform.system() == "Windows":
            return {"creationflags": subprocess.CREATE_NO_WINDOW}
        return {}

    def _probe_duration_sec(self, file_path: str) -> Optional[float]:
        """使用 ffmpeg 探测音频总时长（秒）"""
        ffmpeg_bin = self._get_ffmpeg_bin()
        try:
            proc = subprocess.run(
                [ffmpeg_bin, "-i", file_path],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                encoding="utf-8",
                errors="replace",
                timeout=30,
                **self._subprocess_kwargs(),
            )
            match = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", proc.stderr or "")
            if not match:
                return None
            hours, minutes, seconds = int(match.group(1)), int(match.group(2)), float(match.group(3))
            return hours * 3600 + minutes * 60 + seconds
        except Exception as e:
            logging.warning(f"[QwenASR] 探测音频时长失败: {e}")
            return None

    def _detect_silences(self, file_path: str) -> List[float]:
        """使用 ffmpeg silencedetect 检测静音结束时间点（秒），用于长音频自然切分"""
        ffmpeg_bin = self._get_ffmpeg_bin()
        try:
            proc = subprocess.run(
                [ffmpeg_bin, "-i", file_path, "-af", "silencedetect=noise=-35dB:d=0.4", "-f", "null", "-"],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                encoding="utf-8",
                errors="replace",
                timeout=120,
                **self._subprocess_kwargs(),
            )
            return [float(m.group(1)) for m in re.finditer(r"silence_end:\s*(\d+(?:\.\d+)?)", proc.stderr or "")]
        except Exception as e:
            logging.warning(f"[QwenASR] 静音检测失败，将按固定时长分段: {e}")
            return []

    def _compute_split_windows(self, total_sec: float, silences: List[float]) -> List[Tuple[float, float]]:
        """计算分段窗口 [(start_sec, end_sec), ...]，确保每段不超过 max_chunk_seconds"""
        windows: List[Tuple[float, float]] = []
        cursor = 0.0
        min_chunk = min(30.0, self.max_chunk_seconds * 0.5)

        while cursor < total_sec - 0.1:
            target_end = min(cursor + self.max_chunk_seconds, total_sec)
            if target_end >= total_sec - 0.5:
                windows.append((cursor, total_sec))
                break

            # 在 [cursor + min_chunk, target_end] 区间内优先选取最接近上限的静音点
            candidates = [s for s in silences if cursor + min_chunk <= s <= target_end]
            split_point = candidates[-1] if candidates else target_end
            windows.append((cursor, split_point))
            cursor = split_point

        return windows

    def _extract_audio_slice(self, src_path: str, start_sec: float, end_sec: float, out_path: str) -> None:
        """截取指定时间段的单声道 MP3 音频分片"""
        ffmpeg_bin = self._get_ffmpeg_bin()
        cmd = [
            ffmpeg_bin,
            "-ss", f"{start_sec:.3f}",
            "-to", f"{end_sec:.3f}",
            "-i", src_path,
            "-vn",
            "-ac", "1",
            "-f", "mp3",
            "-y",
            out_path,
        ]
        proc = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            encoding="utf-8",
            errors="replace",
            timeout=120,
            **self._subprocess_kwargs(),
        )
        if proc.returncode != 0 or not os.path.exists(out_path) or os.path.getsize(out_path) == 0:
            err_tail = (proc.stderr or "").strip()[-300:]
            raise RuntimeError(f"ffmpeg 音频切片失败 ({start_sec:.1f}s-{end_sec:.1f}s): {err_tail}")

    def _request_chunk(self, audio_bytes: bytes, audio_format: str) -> dict:
        """向百炼 Token Plan 原生多模态接口提交单段音频转写请求"""
        mime_type = AUDIO_MIME_TYPES.get(audio_format, f"audio/{audio_format}")
        data_uri = f"data:{mime_type};base64,{base64.b64encode(audio_bytes).decode('ascii')}"

        payload = {
            "model": self.model_name,
            "input": {
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "input_audio", "input_audio": {"data": data_uri}}
                        ],
                    }
                ]
            },
            "parameters": {"format": audio_format},
        }
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

        logging.info(
            f"[QwenASR] 请求转写: model={self.model_name}, format={audio_format}, bytes={len(audio_bytes)}"
        )

        try:
            resp = requests.post(self.endpoint, headers=headers, json=payload, timeout=300)
        except requests.exceptions.ProxyError:
            # 若本地代理环境变量异常，回退直连阿里云国内节点
            logging.warning("[QwenASR] 代理连接失败，尝试直连请求")
            resp = requests.post(
                self.endpoint,
                headers=headers,
                json=payload,
                proxies={"http": None, "https": None},
                timeout=300,
            )
        except requests.RequestException as e:
            raise RuntimeError(f"请求千问语音识别接口发生网络错误: {e}")

        if resp.status_code != 200:
            err_msg = resp.text
            try:
                err_json = resp.json()
                err_msg = (
                    err_json.get("message")
                    or err_json.get("error", {}).get("message")
                    or resp.text
                )
            except Exception:
                pass
            raise RuntimeError(f"千问语音识别 API 调用失败 (HTTP {resp.status_code}): {err_msg}")

        return resp.json()

    def _run(self) -> dict:
        """执行音频转写（自动处理 <=5 分钟单次限制的长音频分段）"""
        if not self.api_key:
            raise ValueError(
                "未检测到有效的千问 API Key！\n"
                "请通过以下任一方式配置：\n"
                "1. 在项目根目录下创建 qwen_key.txt 文件并填入您的 API Key（推荐）\n"
                "2. 在 bk_asr/QwenASR.py 中设置 DEFAULT_QWEN_API_KEY = '您的Key'\n"
                "3. 设置系统或终端环境变量 TOKEN_PLAN_API_KEY 或 QWEN_API_KEY\n"
                "4. 在代码中传入 api_key 参数：QwenASR(audio_path, api_key='...')"
            )

        if not self.file_binary:
            raise ValueError("音频数据为空，无法识别")

        audio_format = self._get_audio_format()
        temp_files: List[str] = []

        try:
            if isinstance(self.audio_path, str) and os.path.isfile(self.audio_path):
                src_path = self.audio_path
            else:
                tmp_src = tempfile.NamedTemporaryFile(suffix=f".{audio_format}", delete=False)
                tmp_src.write(self.file_binary)
                tmp_src.close()
                src_path = tmp_src.name
                temp_files.append(src_path)

            duration_sec = self._probe_duration_sec(src_path)

            # 短音频（<= max_chunk_seconds）直接单次请求，零切片开销
            if duration_sec is None or duration_sec <= self.max_chunk_seconds:
                resp_json = self._request_chunk(self.file_binary, audio_format)
                duration_ms = int(round((duration_sec or 0) * 1000))
                return {"chunks": [{"offset_ms": 0, "duration_ms": duration_ms, "response": resp_json}]}

            logging.info(f"[QwenASR] 音频时长 {duration_sec:.1f}s 超过单次限制 {self.max_chunk_seconds}s，开始自动切片")
            silences = self._detect_silences(src_path)
            windows = self._compute_split_windows(duration_sec, silences)
            chunks = []

            for idx, (start_sec, end_sec) in enumerate(windows, 1):
                slice_file = tempfile.NamedTemporaryFile(suffix=".mp3", delete=False)
                slice_file.close()
                temp_files.append(slice_file.name)

                logging.info(f"[QwenASR] 处理分片 {idx}/{len(windows)}: {start_sec:.2f}s -> {end_sec:.2f}s")
                self._extract_audio_slice(src_path, start_sec, end_sec, slice_file.name)
                with open(slice_file.name, "rb") as f:
                    slice_bytes = f.read()

                resp_json = self._request_chunk(slice_bytes, "mp3")
                chunks.append({
                    "offset_ms": int(round(start_sec * 1000)),
                    "duration_ms": int(round((end_sec - start_sec) * 1000)),
                    "response": resp_json,
                })

            return {"chunks": chunks}
        finally:
            for path in temp_files:
                if os.path.exists(path):
                    try:
                        os.remove(path)
                    except Exception:
                        pass

    def _extract_words_from_chunk(self, chunk: dict) -> List[dict]:
        """从单个分片响应中提取词级时间戳列表，并叠加分片起始时间偏移"""
        offset_ms = int(chunk.get("offset_ms", 0))
        resp_data = chunk.get("response", {})

        # Token Plan 实测返回顶层 sentence，同时兼容标准 DashScope 的 output.sentence
        sentence = resp_data.get("sentence") or resp_data.get("output", {}).get("sentence") or {}
        raw_words = sentence.get("words") or []

        words: List[dict] = []
        for w in raw_words:
            text_part = (w.get("text") or "").strip()
            punct_part = (w.get("punctuation") or "").strip()
            combined = f"{text_part}{punct_part}"
            if not combined:
                continue

            start_ms = offset_ms + int(w.get("begin_time", 0))
            end_ms = offset_ms + int(w.get("end_time", start_ms))
            words.append({
                "text": combined,
                "start_ms": start_ms,
                "end_ms": max(end_ms, start_ms + 10),
            })

        # 兜底：若接口未返回 words 数组但存在整句文本
        if not words:
            fallback_text = (
                sentence.get("text")
                or resp_data.get("text")
                or resp_data.get("output", {}).get("text")
                or ""
            ).strip()
            if fallback_text:
                begin_ms = offset_ms + int(sentence.get("begin_time") or 0)
                end_ms = offset_ms + int(sentence.get("end_time") or chunk.get("duration_ms") or (begin_ms + 1000))
                words.append({
                    "text": fallback_text,
                    "start_ms": begin_ms,
                    "end_ms": max(end_ms, begin_ms + 10),
                })

        return words

    def _make_segments(self, resp_data: dict) -> List[ASRDataSeg]:
        """将识别响应（兼容分片结构与单次响应）转换为 ASRDataSeg 列表"""
        chunks = resp_data.get("chunks")
        if chunks is None:
            chunks = [{"offset_ms": 0, "duration_ms": 0, "response": resp_data}]

        segments: List[ASRDataSeg] = []
        for chunk in chunks:
            words = self._extract_words_from_chunk(chunk)
            segments.extend(
                aggregate_words_to_segments(words, max_chars_per_line=self.max_chars_per_line)
            )
        return segments
