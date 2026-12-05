"""ONNX 本地 tagger 共享基础设施。

WD14 和 CLTagger 都走本地 onnxruntime 的同一套 batch / CUDA fallback /
preprocess 线程池逻辑；差异在模型文件结构、tag 元数据格式、preprocess 流程、
postprocess 阈值规则。基类封住共性，子类填具体。
"""
from __future__ import annotations

import contextlib
import logging
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Iterator, Optional

import numpy as np
from PIL import Image

from ..runtime import onnxruntime as onnxruntime_setup
from ..models.paths import safe_dir_name  # noqa: F401  (re-exported for shim consumers)
from .base import ProgressFn, TagResult

logger = logging.getLogger(__name__)


@contextlib.contextmanager
def silenced_fd_stderr():
    """临时把 fd 2 重定向到 devnull，吞掉 C++ 库直写到 fd 2 的输出。

    onnxruntime 在 CUDA dlopen 失败（缺 cublasLt64_12.dll / libcurand 等）时，
    会把彩色 ANSI + Windows 下额外的 NUL 字节直接吐到 fd 2，绕过 Python
    sys.stderr —— 我们已经接住 InferenceSession 的 Python 异常并回填到
    Settings UI 的 cuda_load_error，这些原始字节只会污染 worker 日志。
    """
    try:
        sys.stderr.flush()
    except Exception:  # noqa: BLE001
        pass
    saved = os.dup(2)
    devnull = open(os.devnull, "wb")
    try:
        os.dup2(devnull.fileno(), 2)
        yield
    finally:
        os.dup2(saved, 2)
        os.close(saved)
        devnull.close()


class OnnxTaggerBase:
    """ONNX 本地 tagger 共享逻辑（CUDA fallback / batch 决议 / preprocess 线程池）。

    子类需要实现：
    - `prepare()`：解析模型文件 → 调 `_create_session(model_path)` → 装 metadata
    - `_preprocess(img) -> ndarray`：单张图预处理
    - `_postprocess_one(logits) -> (tags, raw_scores)`：单张后处理
    - `_get_batch_size_cfg() -> int`：从 secrets 读 batch_size

    子类必须设 `name`，用于日志 / 线程命名。
    """
    name: str = "onnx_base"
    requires_service = False

    def __init__(self) -> None:
        self._session = None
        self._input_name: Optional[str] = None
        self._output_names: Optional[list[str]] = None
        # 推理期 CUDA 失败 → _fallback_to_cpu_session() 用它重建 CPU session。
        # session 创建成功后由 _create_session 设上。
        self._model_path: Optional[Path] = None

    # -------------------- 子类实现 --------------------

    def prepare(self) -> None:
        raise NotImplementedError

    def _preprocess(self, img: Image.Image) -> np.ndarray:
        raise NotImplementedError

    def _postprocess_one(
        self, logits: np.ndarray
    ) -> tuple[list[str], dict[str, float]]:
        raise NotImplementedError

    def _get_batch_size_cfg(self) -> int:
        raise NotImplementedError

    def _select_output_names(self, names: list[str]) -> list[str]:
        """从 session 全部输出里挑要 run 的那些；`_tag_loop` 取第 0 个当分数。

        默认全取（WD14 / CLTagger v1 只有一个输出）。多输出模型（如 PixAI
        导出带 embedding）覆写它按名字挑，CPU fallback 重建 session 时也会
        再走一遍，不会退回「全取」。
        """
        return names

    def _model_source(self, model_path: Path, gpu_ep: Optional[str]) -> str | bytes:
        """给 InferenceSession 的模型来源：默认文件路径。

        个别导出含某个 GPU EP 不接受的写法时，子类可覆写返回等价改写后的
        模型字节；CPU fallback 始终用原文件，不经过这里。
        """
        return str(model_path)

    # -------------------- session 创建（含 GPU EP fallback） --------------------

    def _create_session(self, model_path: Path) -> None:
        """创建 onnxruntime InferenceSession，GPU EP 失败自动降 CPU。

        GPU EP 选择优先级：CUDA > DirectML > CPU。装了 onnxruntime-gpu 用 CUDA，
        装了 onnxruntime-directml 用 DirectML（Windows + DX12 后端，跨厂商），
        CPU 包用 CPU。

        副作用：设 `_session` / `_input_name` / `_output_names` / `_model_path`，
        并 stash CUDA 错给 Settings UI（成功路径同时清掉旧错记录）。DirectML
        静默降级仅打日志，UI 不专项展示（DX12 兼容性问题极少）。
        """
        self._model_path = model_path
        try:
            import onnxruntime as ort
        except ImportError as exc:  # pragma: no cover - install hint
            raise RuntimeError(
                "未安装 onnxruntime；请安装 onnxruntime / onnxruntime-gpu / onnxruntime-directml"
            ) from exc

        avail = ort.get_available_providers()
        gpu_ep: Optional[str] = None
        if "CUDAExecutionProvider" in avail:
            gpu_ep = "CUDAExecutionProvider"
        elif "DmlExecutionProvider" in avail:
            gpu_ep = "DmlExecutionProvider"
        providers = [gpu_ep, "CPUExecutionProvider"] if gpu_ep else ["CPUExecutionProvider"]

        # PP9.5 — CUDA EP `get_available_providers()` 报可用 ≠ 真能 dlopen。
        # 缺系统 CUDA runtime 时挂在 InferenceSession 创建。fd-level stderr 静默
        # 吞掉 C 层污染日志，Python 异常已经能完整拿到原因；DirectML 错误诊断少，
        # 不静默；CPU fallback 不静默。
        silence_stderr = gpu_ep == "CUDAExecutionProvider"
        ctx = silenced_fd_stderr() if silence_stderr else contextlib.nullcontext()
        try:
            with ctx:
                self._session = ort.InferenceSession(
                    self._model_source(model_path, gpu_ep), providers=providers
                )
        except Exception as exc:  # noqa: BLE001
            if not gpu_ep:
                raise
            err = str(exc)
            logger.warning(
                "%s: creating the %s session failed; retrying on CPU: %s",
                self.name, gpu_ep, err,
            )
            if gpu_ep == "CUDAExecutionProvider":
                onnxruntime_setup.record_cuda_load_error(err)
            self._session = ort.InferenceSession(
                str(model_path), providers=["CPUExecutionProvider"]
            )
        else:
            # onnxruntime 在 GPU EP dlopen 失败时**不抛异常** —— 内部 silently
            # fallback 到下一个 EP（CPU）。光看 try/except 不够，必须比对实际
            # session.get_providers()；不一致 → 用户实际跑 CPU，但 UI 看不到。
            if gpu_ep:
                actual = list(self._session.get_providers())
                if gpu_ep not in actual:
                    msg = (
                        f"{gpu_ep} 静默降级到 CPU（InferenceSession 未抛异常，"
                        f"但 get_providers={actual}）。常见原因：驱动版本不够 / "
                        f"runtime so/DLL 缺失 / cuDNN ABI 错位 / DX12 不支持。"
                    )
                    # 固定句式留在模板里（否则整句都在变量里，按文本 grep 不到）
                    logger.warning(
                        "%s: %s silently fell back to CPU (InferenceSession did "
                        "not raise, get_providers=%s); common causes: driver too "
                        "old, missing runtime DLL, cuDNN ABI mismatch, no DX12 "
                        "support", self.name, gpu_ep, actual,
                    )
                    if gpu_ep == "CUDAExecutionProvider":
                        onnxruntime_setup.record_cuda_load_error(msg)
                elif gpu_ep == "CUDAExecutionProvider":
                    onnxruntime_setup.record_cuda_load_error(None)

        self._input_name = self._session.get_inputs()[0].name
        self._output_names = self._select_output_names(
            [o.name for o in self._session.get_outputs()]
        )

    def _fallback_to_cpu_session(self) -> bool:
        """CUDA 推理失败后降 CPU 重建 session；成功返回 True。

        与 `_create_session` 的差别：那里是 session 创建期挂（dlopen 失败），
        这里是创建后推理期挂（典型 cuBLAS / cuDNN ABI 错位 → CUBLAS_STATUS_*）。
        重建后 `_session.get_providers()` 只剩 CPU，`_effective_batch_size`
        会自动把 batch_n 降到 1，后续批次不再走 CUDA。
        """
        if self._model_path is None:
            return False
        try:
            import onnxruntime as ort  # noqa: PLC0415
        except ImportError:
            return False
        try:
            # 尝试行只记 DEBUG —— 这行跑在 try 的第一句，此刻还没降级成功
            logger.debug(
                "%s: CUDA inference failed; falling back to a CPU session",
                self.name,
            )
            self._session = ort.InferenceSession(
                str(self._model_path), providers=["CPUExecutionProvider"]
            )
            self._input_name = self._session.get_inputs()[0].name
            self._output_names = self._select_output_names(
                [o.name for o in self._session.get_outputs()]
            )
            onnxruntime_setup.record_cuda_load_error(
                "CUDA 推理时发生 cuBLAS / CUDA 错误，已自动降级 CPU 运行"
            )
            # 降级**成功之后**才是 WARNING，与下面的失败分支不再自相矛盾
            logger.warning(
                "%s: fell back to a CPU session; all later batches run on CPU "
                "(slower)", self.name,
            )
            return True
        except Exception:  # noqa: BLE001
            logger.exception(
                "%s: the CPU session fallback failed; tagging cannot run",
                self.name,
            )
            return False

    @staticmethod
    def _is_cuda_inference_error(exc: BaseException) -> bool:
        """判断推理异常是否是 CUDA 相关 → 触发 CPU fallback 重试一次。

        典型关键词：CUBLAS_STATUS_*、CUDNN_STATUS_*、CUDAExecutionProvider 报名。
        OOM 单独识别（"out of memory" / "OOM"），降 CPU 后多半也跑不动但至少给
        用户清晰错误而非黑盒崩。
        """
        msg = str(exc)
        keywords = ("CUBLAS", "CUDNN", "CUDAExecutionProvider", "out of memory", "OOM")
        return any(k in msg for k in keywords) or "CUDA" in msg

    # -------------------- batch + iteration --------------------

    def _effective_batch_size(self) -> int:
        n = max(1, int(self._get_batch_size_cfg() or 1))
        if self._session is not None:
            providers = list(self._session.get_providers())
            if "CUDAExecutionProvider" not in providers:
                return 1
            # 导出时 batch 维写死成整数（如 1×3×H×W）的模型，喂更大 batch 会
            # 直接 INVALID_ARGUMENT；动态维是字符串 / None，不受限。
            batch_dim = self._session.get_inputs()[0].shape[0]
            if isinstance(batch_dim, int) and batch_dim > 0:
                n = min(n, batch_dim)
        return n

    def _preprocess_one_safe(
        self, indexed: tuple[int, Path]
    ) -> tuple[int, Optional[np.ndarray], Optional[str]]:
        """`(j, path) → (j, arr_or_None, err_or_None)`，给 ThreadPool 用。

        PIL.Image.open / resize / paste 在 C 层释放 GIL —— 多线程能真正并行，
        在弱单核 + 强 GPU（云上 EPYC + RTX 5090）上把 preprocess 从瓶颈解开。
        """
        j, p = indexed
        try:
            with Image.open(p) as raw:
                return j, self._preprocess(raw), None
        except Exception as exc:  # noqa: BLE001
            return j, None, str(exc)

    def tag(
        self,
        image_paths: list[Path],
        on_progress: ProgressFn = lambda d, t: None,
    ) -> Iterator[TagResult]:
        if self._session is None:
            self.prepare()
        assert self._session is not None
        assert self._input_name is not None
        total = len(image_paths)
        batch_n = self._effective_batch_size()
        done = 0
        i = 0

        # batch > 1 才开池：CPU EP 路径 batch_n 已强制 1，pool=None 走单线程
        # 兼容路径，零回归。
        pool: Optional[ThreadPoolExecutor] = None
        if batch_n > 1:
            pool = ThreadPoolExecutor(
                max_workers=batch_n, thread_name_prefix=f"{self.name}-prep"
            )
        try:
            yield from self._tag_loop(
                image_paths, batch_n, pool, total, done, i, on_progress
            )
        finally:
            if pool is not None:
                pool.shutdown(wait=False)

    def _tag_loop(
        self,
        image_paths: list[Path],
        batch_n: int,
        pool: Optional[ThreadPoolExecutor],
        total: int,
        done: int,
        i: int,
        on_progress: ProgressFn,
    ) -> Iterator[TagResult]:
        assert self._session is not None
        while i < total:
            chunk = image_paths[i : i + batch_n]
            arrs: list[np.ndarray] = []
            ok_idx: list[int] = []
            errs: dict[int, str] = {}
            if pool is None:
                for j, p in enumerate(chunk):
                    j, arr, err = self._preprocess_one_safe((j, p))
                    if err is None and arr is not None:
                        arrs.append(arr)
                        ok_idx.append(j)
                    else:
                        errs[j] = err or "preprocess failed"
            else:
                for j, arr, err in pool.map(
                    self._preprocess_one_safe, list(enumerate(chunk))
                ):
                    if err is None and arr is not None:
                        arrs.append(arr)
                        ok_idx.append(j)
                    else:
                        errs[j] = err or "preprocess failed"
            logits_batch: Optional[np.ndarray] = None
            if arrs:
                batch = np.stack(arrs, axis=0).copy()
                try:
                    logits_batch = self._session.run(
                        self._output_names, {self._input_name: batch}
                    )[0]
                except Exception as exc:  # noqa: BLE001
                    # CUDA 推理失败（cuBLAS / cuDNN / OOM）→ 降 CPU session 重试一次
                    if self._is_cuda_inference_error(exc) and self._fallback_to_cpu_session():
                        try:
                            logits_batch = self._session.run(
                                self._output_names, {self._input_name: batch}
                            )[0]
                        except Exception as exc2:  # noqa: BLE001
                            for j in ok_idx:
                                errs[j] = f"inference failed: {exc2}"
                            logits_batch = None
                    else:
                        for j in ok_idx:
                            errs[j] = f"inference failed: {exc}"
                        logits_batch = None
            ok_pos = 0
            for j, p in enumerate(chunk):
                if j in errs:
                    yield {"image": p, "tags": [], "error": errs[j]}
                elif logits_batch is not None and ok_pos < logits_batch.shape[0]:
                    tags, raw_scores = self._postprocess_one(logits_batch[ok_pos])
                    ok_pos += 1
                    yield {"image": p, "tags": tags, "raw_scores": raw_scores}
                else:
                    yield {"image": p, "tags": [], "error": "no logits"}
                done += 1
                on_progress(done, total)
            i += batch_n
