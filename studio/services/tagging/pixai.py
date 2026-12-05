"""PixAI Tagger v1.0 ONNX 打标。

上游：pixai-labs/pixai-tagger-v1.0（Apache-2.0，SAM3 骨干 ViTDet，30,877 tag）。
官方只发 transformers 权重（`trust_remote_code`），这里吃社区 ONNX 导出，
预处理逐项对齐官方 `tagger_pipeline.RescalePadProcessor`：

    非 RGB → 白底 alpha 合成 → 等比缩放（长边 = 1008，bilinear）→ 居中
    **黑边** pad → mean/std 0.5 归一化 → NCHW

注意与 WD14 / CLTagger 的两处不同：pad 是黑色（归一化后 -1），且不先 pad
成正方形再缩放。

标签元数据来自模型目录里的 `config.json`（官方原样）：`tags` 是全部 tag 名
（下划线形式），`tags_split` 按顺序给出各类别的连续区间
（general / character / copyright / style / meta / rating）。
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from ... import secrets
from .. import models as model_downloader
from .onnx_base import OnnxTaggerBase

logger = logging.getLogger(__name__)

# 官方 v1.0 的输入边长；模型输入维是动态符号时用它兜底。
DEFAULT_INPUT_SIZE = 1008

# ONNX 里 Reshape 的 `allowzero=1` 属性（AttributeProto：name="allowzero", i=1）。
# 等长改写成 i=0，protobuf 的长度前缀不用动。
_ALLOWZERO_ON = b"\x0a\x09allowzero\x18\x01"
_ALLOWZERO_OFF = b"\x0a\x09allowzero\x18\x00"


def _blacklist_key(tag: str) -> str:
    """blacklist 比对归一键：下划线↔空格、大小写、首尾空格都不敏感。"""
    return tag.replace("_", " ").strip().lower()


@dataclass
class _LabelData:
    names: list[str]
    categories: list[str]  # 与 names 等长；值取自 tags_split 的类别名


def load_pixai_labels(config_path: Path) -> _LabelData:
    """读官方 config.json → 每个输出下标对应的 (tag, 类别)。

    `tags_split` 区间总长必须等于 `tags` 长度，否则说明拿到的不是 v1.0 同结构
    的 config（下标会整体错位），直接拒绝而不是带病打标。
    """
    raw = json.loads(config_path.read_text(encoding="utf-8"))
    tags = raw.get("tags")
    split = raw.get("tags_split")
    if not isinstance(tags, list) or not isinstance(split, list):
        raise ValueError(f"{config_path} 缺少 tags / tags_split，不是 PixAI Tagger 的 config.json")
    categories: list[str] = []
    for item in split:
        category, count = str(item[0]).strip().lower(), int(item[1])
        categories.extend([category] * count)
    if len(categories) != len(tags):
        raise ValueError(
            f"{config_path}: tags_split 合计 {len(categories)} 与 tags 数 {len(tags)} 不一致"
        )
    return _LabelData(names=[str(t) for t in tags], categories=categories)


class PixAITagger(OnnxTaggerBase):
    name = "pixai"

    def __init__(self, overrides: dict | None = None) -> None:
        """`overrides` 是本次打标的临时覆盖（仅内存生效，不写 secrets.json）。"""
        super().__init__()
        self._overrides = {k: v for k, v in (overrides or {}).items() if v is not None}
        self._labels: _LabelData | None = None
        self._input_size: int = DEFAULT_INPUT_SIZE
        self._apply_sigmoid = False

    # -------------------- config --------------------

    def _cfg(self) -> "secrets.PixAIConfig":
        """全局 secrets + 本次 overrides 合并出本次生效的配置。"""
        base = secrets.load().pixai.model_dump()
        for k, v in self._overrides.items():
            if k in base:
                base[k] = v
        return secrets.PixAIConfig(**base)

    def _get_batch_size_cfg(self) -> int:
        return int(self._cfg().batch_size or 1)

    # -------------------- model resolution --------------------

    def _model_dir(self) -> Path:
        return model_downloader.pixai_target_dir(
            model_downloader.models_root(), self._cfg().model_id
        )

    def _local_model_dir_status(self) -> tuple[Path, bool]:
        d = self._model_dir()
        ok = all((d / f).exists() for f in model_downloader.PIXAI_FILES)
        return d, ok

    def _resolve_model_dir(self) -> Path:
        d, ok = self._local_model_dir_status()
        if ok:
            return d
        model_id = self._cfg().model_id
        if secrets.is_abs_path(model_id):
            raise FileNotFoundError(
                f"本地 PixAI 目录 {d} 缺少 {' / '.join(model_downloader.PIXAI_FILES)}"
            )
        model_downloader.download_pixai(
            model_id, model_downloader.models_root(), on_log=logger.info
        )
        d, ok = self._local_model_dir_status()
        if not ok:
            missing = [str(d / f) for f in model_downloader.PIXAI_FILES if not (d / f).exists()]
            raise FileNotFoundError(
                f"PixAI Tagger 下载后仍缺少 {', '.join(missing)}（请到设置→模型管理查看下载日志）"
            )
        return d

    def _model_source(self, model_path: Path, gpu_ep: str | None) -> str | bytes:
        """DirectML 不接受 `Reshape(allowzero=1)`（torch 新导出器的默认写法），
        建 session 直接报 E_INVALIDARG 并退回 CPU，单张从不到 0.1s 变成十几秒。

        allowzero 只影响目标 shape 里的 0，而这个模型的 shape 都不含 0，改成 0
        结果不变。只改内存里的副本，磁盘上的模型文件保持原样。
        """
        if gpu_ep == "DmlExecutionProvider":
            raw = model_path.read_bytes()
            if _ALLOWZERO_ON in raw:
                return raw.replace(_ALLOWZERO_ON, _ALLOWZERO_OFF)
        return super()._model_source(model_path, gpu_ep)

    # -------------------- protocol --------------------

    def is_available(self) -> tuple[bool, str]:
        try:
            d, ok = self._local_model_dir_status()
        except Exception as exc:  # noqa: BLE001
            return False, str(exc)
        if ok:
            return True, f"模型: {d.name}"
        return False, f"需下载模型: {d.name}"

    def prepare(self) -> None:
        if self._session is not None:
            return
        model_dir = self._resolve_model_dir()
        self._labels = load_pixai_labels(model_dir / "config.json")
        self._create_session(model_dir / "model.onnx")
        assert self._session is not None
        shape = list(self._session.get_inputs()[0].shape)
        # NCHW：H / W 维给整数就用，动态符号回落官方 1008
        for dim in shape[2:4]:
            if isinstance(dim, int) and dim > 0:
                self._input_size = dim
                break
        assert self._output_names
        # 社区导出把 sigmoid 放进了图（输出名 probs）；若换成输出 logits 的
        # 导出则在后处理补 sigmoid，两种都能吃。
        self._apply_sigmoid = "logit" in self._output_names[0].lower()

    def _select_output_names(self, names: list[str]) -> list[str]:
        for wanted in ("probs", "prediction", "logits"):
            if wanted in names:
                return [wanted]
        return names[:1]

    # -------------------- inference --------------------

    def _preprocess(self, img: Image.Image) -> np.ndarray:
        """单图 → [3, S, S] float32，对齐官方 RescalePadProcessor。"""
        size = self._input_size
        img = ImageOps.exif_transpose(img) or img
        if img.mode != "RGB":
            rgba = img.convert("RGBA")
            canvas = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
            canvas.alpha_composite(rgba)
            img = canvas.convert("RGB")
        w, h = img.size
        r = min(size / h, size / w)
        # 官方 int() 截断（不是 round），这里保持一致；极端长条图至少留 1px
        new_w, new_h = max(1, int(w * r)), max(1, int(h * r))
        if (new_w, new_h) != (w, h):
            # 官方在 [0,1] float tensor 上做 antialias bilinear。逐通道转 PIL 'F'
            # （32 位浮点）再缩放可对齐到 1e-5；直接缩 uint8 会多出 ~0.008 的量化
            # 误差。缩放是线性的，先缩后除 255 等价，且大图不必先整张转 float。
            arr = np.stack(
                [
                    np.asarray(
                        band.convert("F").resize((new_w, new_h), Image.Resampling.BILINEAR)
                    )
                    for band in img.split()
                ],
                axis=-1,
            ) / 255.0
        else:
            arr = np.asarray(img, dtype=np.float32) / 255.0
        arr = (arr - 0.5) / 0.5
        # 黑边 pad：像素 0 归一化后是 -1
        out = np.full((size, size, 3), -1.0, dtype=np.float32)
        left = (size - new_w) // 2
        top = (size - new_h) // 2
        out[top : top + new_h, left : left + new_w] = arr
        return out.transpose(2, 0, 1)

    def _postprocess_one(
        self, scores: np.ndarray
    ) -> tuple[list[str], dict[str, float]]:
        cfg = self._cfg()
        assert self._labels is not None
        if self._apply_sigmoid:
            scores = 1.0 / (1.0 + np.exp(-np.clip(scores, -30, 30)))
        thresholds = {
            "general": cfg.threshold_general,
            "character": cfg.threshold_character,
            "copyright": cfg.threshold_copyright,
            "style": cfg.threshold_style,
            "meta": cfg.threshold_meta,
            "rating": cfg.threshold_rating,
        }
        gates = {
            "copyright": cfg.add_copyright_tag,
            "style": cfg.add_style_tag,
            "meta": cfg.add_meta_tag,
            "rating": cfg.add_rating_tag,
        }
        blacklist = {_blacklist_key(b) for b in cfg.blacklist_tags}
        names, categories = self._labels.names, self._labels.categories
        out: list[tuple[str, float]] = []
        # 先按最低阈值粗筛，3 万维里通常只剩几十个，再逐个查类别规则
        floor = min(thresholds.values())
        for i in np.flatnonzero(scores[: len(names)] > floor):
            cat = categories[i]
            if not gates.get(cat, True):
                continue
            # 官方用严格大于，且阈值先转成分数同精度（float32）再比，
            # 否则 0.17 这类阈值在边界上会和官方判定不一致
            thr = scores.dtype.type(thresholds.get(cat, cfg.threshold_general))
            if scores[i] <= thr:
                continue
            p = float(scores[i])
            tag = names[i]
            if _blacklist_key(tag) in blacklist:
                continue
            out.append((tag.replace("_", " "), p))
        out.sort(key=lambda x: -x[1])
        return [t for t, _ in out], dict(out)
