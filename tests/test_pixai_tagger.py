"""PixAI Tagger：config.json 解析、预处理对齐官方、六类阈值 / 开关 / 黑名单。"""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
from PIL import Image

from studio import secrets
from studio.services import models as model_downloader
from studio.services.tagging import pixai as pixai_tagger
from studio.services.tagging.base import VALID_TAGGER_NAMES, get_tagger

# 每类一个 tag，下标顺序 = tags_split 顺序（与官方 config.json 同构）
_TAGS = ["1girl", "hatsune_miku", "vocaloid", "some_artist", "highres", "rating:g"]
_SPLIT = [
    ["general", 1], ["character", 1], ["copyright", 1],
    ["style", 1], ["meta", 1], ["rating", 1],
]


@pytest.fixture
def isolated_secrets(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(secrets, "SECRETS_FILE", tmp_path / "secrets.json")
    # dev 机 REPO_ROOT/models 下可能真有模型，隔离掉免得 is_available 误判
    monkeypatch.setattr(model_downloader, "models_root", lambda: tmp_path / "models")
    return tmp_path


def _write_config(path: Path, tags=_TAGS, split=_SPLIT) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"tags": tags, "tags_split": split}), encoding="utf-8")
    return path


def _make_local_model(model_dir: Path) -> None:
    model_dir.mkdir(parents=True, exist_ok=True)
    (model_dir / "model.onnx").write_bytes(b"fake-onnx")
    _write_config(model_dir / "config.json")


def _tagger_with_labels() -> pixai_tagger.PixAITagger:
    t = pixai_tagger.PixAITagger()
    t._labels = pixai_tagger._LabelData(
        names=list(_TAGS),
        categories=[c for c, n in _SPLIT for _ in range(n)],
    )
    return t


# -------------------- 注册 / 配置 --------------------


def test_registered_in_factory(isolated_secrets: Path) -> None:
    assert "pixai" in VALID_TAGGER_NAMES
    assert isinstance(get_tagger("pixai", {"threshold_general": 0.5}), pixai_tagger.PixAITagger)


def test_defaults_match_official_category_thresholds() -> None:
    """默认阈值 = 官方 config.json 的 category_best_threshold。"""
    cfg = secrets.PixAIConfig()
    assert cfg.model_id == secrets.DEFAULT_PIXAI_MODEL
    assert (
        cfg.threshold_general, cfg.threshold_character, cfg.threshold_copyright,
        cfg.threshold_style, cfg.threshold_meta, cfg.threshold_rating,
    ) == (0.17, 0.27, 0.24, 0.15, 0.17, 0.41)
    assert cfg.add_copyright_tag is True
    assert (cfg.add_style_tag, cfg.add_meta_tag, cfg.add_rating_tag) == (False, False, False)


def test_overrides_merge_without_touching_secrets(isolated_secrets: Path) -> None:
    t = pixai_tagger.PixAITagger(overrides={"threshold_general": 0.5, "add_style_tag": None})
    assert t._cfg().threshold_general == 0.5
    assert t._cfg().add_style_tag is False
    assert secrets.load().pixai.threshold_general == 0.17


def test_custom_repo_selection_becomes_source_candidate(isolated_secrets: Path) -> None:
    secrets.update({"pixai": {"model_id": "someone/pixai-tagger-v1.0-onnx-fp32"}})
    cands = secrets.load().model_sources.get("pixai", [])
    assert [(c.kind, c.repo) for c in cands] == [("download", "someone/pixai-tagger-v1.0-onnx-fp32")]


# -------------------- 模型解析 --------------------


def test_is_available_reports_ready_when_both_files_exist(isolated_secrets: Path) -> None:
    _make_local_model(model_downloader.pixai_target_dir(
        model_downloader.models_root(), secrets.DEFAULT_PIXAI_MODEL,
    ))
    ok, msg = pixai_tagger.PixAITagger().is_available()
    assert ok is True
    assert "nocturna_pixai-tagger-v1.0-onnx" in msg


def test_is_available_does_not_download(
    isolated_secrets: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def _boom(*args, **kwargs):
        raise AssertionError("download should not run in is_available")

    monkeypatch.setattr(pixai_tagger.model_downloader, "download_pixai", _boom)
    ok, msg = pixai_tagger.PixAITagger().is_available()
    assert ok is False
    assert "需下载模型" in msg


def test_local_dir_override_is_used_as_is(isolated_secrets: Path, tmp_path: Path) -> None:
    local = tmp_path / "my_pixai"
    _make_local_model(local)
    ok, _ = pixai_tagger.PixAITagger(overrides={"model_id": str(local)}).is_available()
    assert ok is True


def test_missing_local_dir_raises_instead_of_downloading(
    isolated_secrets: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        pixai_tagger.model_downloader, "download_pixai",
        lambda *a, **k: pytest.fail("local 路径不该触发下载"),
    )
    t = pixai_tagger.PixAITagger(overrides={"model_id": str(tmp_path / "nowhere")})
    with pytest.raises(FileNotFoundError):
        t._resolve_model_dir()


# -------------------- config.json --------------------


def test_load_labels_expands_tags_split(tmp_path: Path) -> None:
    labels = pixai_tagger.load_pixai_labels(_write_config(tmp_path / "config.json"))
    assert labels.names == _TAGS
    assert labels.categories == ["general", "character", "copyright", "style", "meta", "rating"]


def test_load_labels_rejects_split_length_mismatch(tmp_path: Path) -> None:
    cfg = _write_config(tmp_path / "config.json", split=[["general", 2]])
    with pytest.raises(ValueError, match="tags_split"):
        pixai_tagger.load_pixai_labels(cfg)


def test_load_labels_rejects_non_pixai_config(tmp_path: Path) -> None:
    cfg = tmp_path / "config.json"
    cfg.write_text(json.dumps({"architectures": ["Foo"]}), encoding="utf-8")
    with pytest.raises(ValueError, match="tags"):
        pixai_tagger.load_pixai_labels(cfg)


# -------------------- prepare --------------------


def test_prepare_picks_probs_output_and_input_size(
    isolated_secrets: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _make_local_model(model_downloader.pixai_target_dir(
        model_downloader.models_root(), secrets.DEFAULT_PIXAI_MODEL,
    ))

    def _fake_create_session(self, model_path: Path) -> None:
        self._model_path = model_path
        self._session = SimpleNamespace(
            get_inputs=lambda: [SimpleNamespace(name="pixel_values", shape=[1, 3, 1008, 1008])],
            get_outputs=lambda: [SimpleNamespace(name="embedding"), SimpleNamespace(name="probs")],
        )
        self._input_name = "pixel_values"
        self._output_names = self._select_output_names(["embedding", "probs"])

    monkeypatch.setattr(pixai_tagger.PixAITagger, "_create_session", _fake_create_session)
    t = pixai_tagger.PixAITagger()
    t.prepare()
    assert t._output_names == ["probs"]
    assert t._input_size == 1008
    assert t._apply_sigmoid is False
    assert t._labels is not None and len(t._labels.names) == len(_TAGS)


def test_directml_gets_model_without_allowzero(tmp_path: Path) -> None:
    """DirectML 拒绝 Reshape(allowzero=1) → 整个 session 退回 CPU。
    只有 DML 拿改写后的字节；其他 EP 走原文件，磁盘文件不变。"""
    t = pixai_tagger.PixAITagger()
    model = tmp_path / "model.onnx"
    on, off = b"\x0a\x09allowzero\x18\x01", b"\x0a\x09allowzero\x18\x00"
    original = b"head" + on + b"mid" + on + b"tail"
    model.write_bytes(original)

    assert t._model_source(model, "DmlExecutionProvider") == (
        b"head" + off + b"mid" + off + b"tail"
    )
    assert t._model_source(model, "CUDAExecutionProvider") == str(model)
    assert t._model_source(model, None) == str(model)
    assert model.read_bytes() == original

    # 不含该属性的导出：DML 也直接用文件路径
    model.write_bytes(b"plain")
    assert t._model_source(model, "DmlExecutionProvider") == str(model)


def test_select_output_falls_back_to_logits_with_sigmoid() -> None:
    t = pixai_tagger.PixAITagger()
    assert t._select_output_names(["logits", "embedding"]) == ["logits"]
    assert t._select_output_names(["out0", "out1"]) == ["out0"]


# -------------------- 预处理 --------------------


def test_preprocess_letterboxes_with_black_padding() -> None:
    t = pixai_tagger.PixAITagger()
    t._input_size = 8
    # 4×2 纯白横图 → 缩到 8×4，上下各 2 行黑边
    arr = t._preprocess(Image.new("RGB", (4, 2), (255, 255, 255)))
    assert arr.shape == (3, 8, 8)
    assert arr.dtype == np.float32
    assert np.allclose(arr[:, 2:6, :], 1.0)
    assert np.allclose(arr[:, :2, :], -1.0)
    assert np.allclose(arr[:, 6:, :], -1.0)


def test_preprocess_composites_transparency_on_white() -> None:
    t = pixai_tagger.PixAITagger()
    t._input_size = 4
    arr = t._preprocess(Image.new("RGBA", (4, 4), (0, 0, 0, 0)))
    assert np.allclose(arr, 1.0)


def test_preprocess_matches_official_rescale_pad() -> None:
    """与官方 RescalePadProcessor（torchvision 实现）逐像素对齐。"""
    torch = pytest.importorskip("torch")
    vf = pytest.importorskip("torchvision.transforms.functional")

    size = 64
    rng = np.random.default_rng(0)
    img = Image.fromarray(rng.integers(0, 256, (9, 13, 3), dtype=np.uint8)).resize(
        (150, 90), Image.Resampling.BICUBIC
    )

    tensor = vf.to_tensor(img)
    h, w = tensor.shape[-2:]
    r = min(size / h, size / w)
    nh, nw = int(h * r), int(w * r)
    tensor = vf.resize(tensor, [nh, nw])
    left, top = (size - nw) // 2, (size - nh) // 2
    tensor = vf.pad(tensor, [left, top, size - nw - left, size - nh - top], 0)
    expected = vf.normalize(tensor, [0.5] * 3, [0.5] * 3).numpy()

    t = pixai_tagger.PixAITagger()
    t._input_size = size
    got = t._preprocess(img)
    assert got.shape == expected.shape
    assert np.abs(got - expected).max() < 1e-3
    del torch


# -------------------- 后处理 --------------------


def test_postprocess_category_thresholds_and_default_gates(isolated_secrets: Path) -> None:
    t = _tagger_with_labels()
    # general 0.2 > 0.17；character 0.26 < 0.27；copyright 0.3 > 0.24；
    # style / meta / rating 都高于阈值但默认关
    tags, scores = t._postprocess_one(np.array([0.2, 0.26, 0.3, 0.9, 0.9, 0.9], dtype=np.float32))
    assert tags == ["vocaloid", "1girl"]
    assert scores["1girl"] == pytest.approx(0.2)


def test_postprocess_threshold_is_strictly_greater(isolated_secrets: Path) -> None:
    t = _tagger_with_labels()
    tags, _ = t._postprocess_one(np.array([0.17, 0.27, 0.0, 0.0, 0.0, 0.0], dtype=np.float32))
    assert tags == []


def test_postprocess_gates_can_be_enabled(isolated_secrets: Path) -> None:
    secrets.update({"pixai": {
        "add_copyright_tag": False, "add_style_tag": True,
        "add_meta_tag": True, "add_rating_tag": True,
    }})
    t = _tagger_with_labels()
    tags, _ = t._postprocess_one(np.array([0.0, 0.9, 0.9, 0.8, 0.7, 0.6], dtype=np.float32))
    assert tags == ["hatsune miku", "some artist", "highres", "rating:g"]


def test_postprocess_blacklist_and_underscore_to_space(isolated_secrets: Path) -> None:
    secrets.update({"pixai": {"blacklist_tags": ["Hatsune Miku"]}})
    t = _tagger_with_labels()
    tags, _ = t._postprocess_one(np.array([0.9, 0.9, 0.0, 0.0, 0.0, 0.0], dtype=np.float32))
    assert tags == ["1girl"]


def test_postprocess_applies_sigmoid_for_logits_output(isolated_secrets: Path) -> None:
    t = _tagger_with_labels()
    t._apply_sigmoid = True
    # logit 0 → 0.5 过 general 阈值；-5 → 0.0067 不过
    tags, scores = t._postprocess_one(np.array([0.0, -5.0, -5.0, -5.0, -5.0, -5.0], dtype=np.float32))
    assert tags == ["1girl"]
    assert scores["1girl"] == pytest.approx(0.5)


# -------------------- batch --------------------


def test_static_batch_dim_caps_effective_batch(isolated_secrets: Path) -> None:
    secrets.update({"pixai": {"batch_size": 4}})
    t = _tagger_with_labels()
    t._session = MagicMock()
    t._session.get_providers.return_value = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    t._session.get_inputs.return_value = [SimpleNamespace(name="pixel_values", shape=[1, 3, 8, 8])]
    assert t._effective_batch_size() == 1
    t._session.get_inputs.return_value = [
        SimpleNamespace(name="pixel_values", shape=["batch", 3, 8, 8])
    ]
    assert t._effective_batch_size() == 4


def test_tag_iterator_end_to_end(isolated_secrets: Path, tmp_path: Path) -> None:
    secrets.update({"pixai": {"batch_size": 2}})
    t = _tagger_with_labels()
    t._session = MagicMock()
    t._session.get_providers.return_value = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    t._session.get_inputs.return_value = [SimpleNamespace(name="pixel_values", shape=["n", 3, 8, 8])]
    t._session.run.return_value = (
        np.array([[0.9, 0.0, 0.0, 0.0, 0.0, 0.0], [0.0, 0.9, 0.0, 0.0, 0.0, 0.0]], dtype=np.float32),
    )
    t._input_name = "pixel_values"
    t._output_names = ["probs"]
    t._input_size = 8

    paths = []
    for i in range(2):
        p = tmp_path / f"img{i}.png"
        Image.new("RGB", (16, 8)).save(p)
        paths.append(p)

    results = list(t.tag(paths))
    assert [r["tags"] for r in results] == [["1girl"], ["hatsune miku"]]
    fed = t._session.run.call_args[0][1]["pixel_values"]
    assert fed.shape == (2, 3, 8, 8)
    assert t._session.run.call_args[0][0] == ["probs"]
