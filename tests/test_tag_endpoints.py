"""PP4 — /api/tagger/check + /tag + /captions/* HTTP。"""
from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

from studio import db, secrets, server
from studio.services.projects import jobs as project_jobs, projects, versions
from studio.services.tagging import llm as llm_tagger
from studio.services.tagging import base as tagger_mod


@pytest.fixture
def env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    dbfile = tmp_path / "studio.db"
    db.init_db(dbfile)
    monkeypatch.setattr(projects, "PROJECTS_DIR", tmp_path / "projects")
    monkeypatch.setattr(project_jobs, "JOB_LOGS_DIR", tmp_path / "jobs")
    monkeypatch.setattr(db, "STUDIO_DB", dbfile)
    monkeypatch.setattr(server.db, "STUDIO_DB", dbfile)
    monkeypatch.setattr(secrets, "SECRETS_FILE", tmp_path / "secrets.json")
    return {"db": dbfile}


@pytest.fixture
def client(env) -> TestClient:
    server.app.state.supervisor = None
    return TestClient(server.app)


def _make(client: TestClient) -> tuple[int, int]:
    p = client.post("/api/projects", json={"title": "P"}).json()
    return p["id"], p["versions"][0]["id"]


def _seed_train(client: TestClient, pid: int, vid: int, folder: str, files: dict[str, str]) -> Path:
    with db.connection_for() as conn:
        proj = projects.get_project(conn, pid)
        v = versions.get_version(conn, vid)
    train = versions.version_dir(proj["id"], proj["slug"], v["label"]) / "train"
    d = train / folder
    d.mkdir(parents=True, exist_ok=True)
    for name, tags in files.items():
        (d / name).write_bytes(b"x")
        (d / name).with_suffix(".txt").write_text(tags, encoding="utf-8")
    return d


# ---------------------------------------------------------------------------
# /api/tagger/{name}/check
# ---------------------------------------------------------------------------


def test_check_unknown_tagger(client: TestClient) -> None:
    r = client.get("/api/tagger/bogus/check")
    assert r.status_code == 400


def test_check_wd14(client: TestClient, env, monkeypatch: pytest.MonkeyPatch) -> None:
    fake = MagicMock()
    fake.is_available.return_value = (True, "ready")
    fake.requires_service = False
    # server 内部 import 是 from .services.tagging.base import get_tagger，
    # 模块级 binding 在 server 命名空间，需要在那打补丁。
    # PR-6 commit 1：/api/tagger/{name}/check 搬到 api/routers/tagger.py
    from studio.api.routers import tagger as _tagger_router
    monkeypatch.setattr(_tagger_router, "get_tagger", lambda name, overrides=None: fake)
    r = client.get("/api/tagger/wd14/check").json()
    assert r == {"name": "wd14", "ok": True, "msg": "ready", "requires_service": False}


def test_check_passes_overrides(client: TestClient, env, monkeypatch: pytest.MonkeyPatch) -> None:
    """check 带 overrides → 解析成 dict 传给 get_tagger（issue #477：check 必须
    按本次打标实际生效的配置检查，否则页面选的模型版本 / 预设不被感知）。"""
    import json as _json
    fake = MagicMock()
    fake.is_available.return_value = (True, "ready")
    fake.requires_service = False
    seen: dict = {}
    from studio.api.routers import tagger as _tagger_router

    def _get_tagger(name, overrides=None):
        seen["name"], seen["overrides"] = name, overrides
        return fake

    monkeypatch.setattr(_tagger_router, "get_tagger", _get_tagger)
    ov = {"model_id": "cella110n/cl_tagger_v2", "model_path": "v2_01a/model.onnx"}
    r = client.get("/api/tagger/cltagger/check", params={"overrides": _json.dumps(ov)})
    assert r.json()["ok"] is True
    assert seen == {"name": "cltagger", "overrides": ov}


def test_check_overrides_invalid_400(client: TestClient) -> None:
    """overrides 不是合法 JSON dict → 400（不能静默吞掉按全局默认检查）。"""
    assert client.get("/api/tagger/wd14/check", params={"overrides": "not-json"}).status_code == 400
    assert client.get("/api/tagger/wd14/check", params={"overrides": "[1, 2]"}).status_code == 400


# ---------------------------------------------------------------------------
# /api/projects/{pid}/versions/{vid}/tag
# ---------------------------------------------------------------------------


def test_start_tag_creates_job(client: TestClient) -> None:
    pid, vid = _make(client)
    r = client.post(
        f"/api/projects/{pid}/versions/{vid}/tag",
        json={"tagger": "wd14"},
    )
    assert r.status_code == 200, r.text
    job = r.json()
    assert job["kind"] == "tag"
    assert job["status"] == "pending"
    # 不再有 folders 入参；params 只剩 tagger / version_id
    import json as _json
    p_dict = _json.loads(job["params"])
    assert "folders" not in p_dict
    # ADR-0007 PR-5: tag job 不再自动推 stage；phase cursor 由用户推进


def test_start_tag_unknown_tagger_400(client: TestClient) -> None:
    pid, vid = _make(client)
    r = client.post(
        f"/api/projects/{pid}/versions/{vid}/tag",
        json={"tagger": "x"},
    )
    assert r.status_code == 400


def test_start_tag_legacy_output_format_ignored(client: TestClient) -> None:
    """请求级 output_format 已删（格式跟着产物走）；老客户端传了任意值 → 忽略、
    不进 params、不报错。"""
    import json as _json
    pid, vid = _make(client)
    r = client.post(
        f"/api/projects/{pid}/versions/{vid}/tag",
        json={"tagger": "wd14", "output_format": "yaml"},
    )
    assert r.status_code == 200, r.text
    assert "output_format" not in _json.loads(r.json()["params"])


def test_start_tag_scope_validation_into_params(client: TestClient) -> None:
    pid, vid = _make(client)
    r = client.post(
        f"/api/projects/{pid}/versions/{vid}/tag",
        json={"tagger": "wd14", "scope": "validation"},
    )
    assert r.status_code == 200, r.text
    import json as _json
    assert _json.loads(r.json()["params"])["scope"] == "validation"


def test_start_tag_scope_all_default_not_in_params(client: TestClient) -> None:
    pid, vid = _make(client)
    r = client.post(
        f"/api/projects/{pid}/versions/{vid}/tag",
        json={"tagger": "wd14"},
    )
    assert r.status_code == 200, r.text
    import json as _json
    assert "scope" not in _json.loads(r.json()["params"])


def test_start_tag_scope_traversal_400(client: TestClient) -> None:
    """scope 取 train 文件夹名时会拼进路径，必须挡 path traversal。"""
    pid, vid = _make(client)
    r = client.post(
        f"/api/projects/{pid}/versions/{vid}/tag",
        json={"tagger": "wd14", "scope": "../../etc"},
    )
    assert r.status_code == 400


def test_start_tag_with_wd14_overrides(client: TestClient) -> None:
    """传 wd14_overrides 时，端点应把它落进 params['wd14_overrides']。"""
    import json as _json
    pid, vid = _make(client)
    r = client.post(
        f"/api/projects/{pid}/versions/{vid}/tag",
        json={
            "tagger": "wd14",
            "wd14_overrides": {
                "threshold_general": 0.2,
                "blacklist_tags": ["solo"],
            },
        },
    )
    assert r.status_code == 200, r.text
    params = _json.loads(r.json()["params"])
    assert params["wd14_overrides"] == {
        "threshold_general": 0.2,
        "blacklist_tags": ["solo"],
    }


def test_start_tag_with_cltagger_overrides(client: TestClient) -> None:
    """传 cltagger_overrides 时，端点应把它落进 params。"""
    import json as _json
    pid, vid = _make(client)
    r = client.post(
        f"/api/projects/{pid}/versions/{vid}/tag",
        json={
            "tagger": "cltagger",
            "cltagger_overrides": {
                "threshold_general": 0.25,
                "threshold_character": 0.55,
                "add_rating_tag": True,
                "blacklist_tags": ["signature"],
            },
        },
    )
    assert r.status_code == 200, r.text
    params = _json.loads(r.json()["params"])
    assert params["cltagger_overrides"] == {
        "threshold_general": 0.25,
        "threshold_character": 0.55,
        "add_rating_tag": True,
        "blacklist_tags": ["signature"],
    }


def test_start_tag_with_pixai_overrides(client: TestClient) -> None:
    """pixai_overrides 走通用 `<name>_overrides` 通道，只保留实际填写的字段。"""
    import json as _json
    pid, vid = _make(client)
    r = client.post(
        f"/api/projects/{pid}/versions/{vid}/tag",
        json={
            "tagger": "pixai",
            "pixai_overrides": {
                "threshold_copyright": 0.3,
                "add_style_tag": True,
                "model_id": None,
            },
        },
    )
    assert r.status_code == 200, r.text
    params = _json.loads(r.json()["params"])
    assert params["pixai_overrides"] == {"threshold_copyright": 0.3, "add_style_tag": True}


def test_start_tag_with_llm_overrides(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """LLM jobs retain overrides and freeze a non-secret preset recipe."""
    import json as _json
    from studio.infrastructure import storage_layout
    from studio.services import llm_presets

    frozen = {
        "kind": "anima-llm-preset-snapshot",
        "schema_version": 1,
        "preset_id": "joycaption",
        "preset_etag": "sha256:frozen",
        "credential_ref": "cred_test",
        "config": {"id": "joycaption", "model": "base-model"},
    }
    monkeypatch.setattr(storage_layout, "is_split_complete", lambda: True)
    monkeypatch.setattr(llm_presets, "snapshot", lambda preset_id: {**frozen, "preset_id": preset_id})
    pid, vid = _make(client)
    r = client.post(
        f"/api/projects/{pid}/versions/{vid}/tag",
        json={
            "tagger": "llm",
            "llm_overrides": {
                "current_preset": "joycaption",
                "endpoint": "responses",
                "model": "vision-model",
                "temperature": 0.1,
                "concurrency": 3,
                "requests_per_second": 1.5,
                "max_requests_per_minute": 30,
            },
        },
    )
    assert r.status_code == 200, r.text
    params = _json.loads(r.json()["params"])
    assert params["llm_overrides"] == {
        "current_preset": "joycaption",
        "endpoint": "responses",
        "model": "vision-model",
        "temperature": 0.1,
        "concurrency": 3,
        "requests_per_second": 1.5,
        "max_requests_per_minute": 30,
    }
    assert params["llm_preset_snapshot"] == frozen
    assert "api_key" not in _json.dumps(params["llm_preset_snapshot"])


def test_refresh_llm_models_saves_masked_config(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    captured: dict = {}

    def _fake_fetch(base_url: str, api_key: str, *, timeout: int, session=None):
        captured["base_url"] = base_url
        captured["api_key"] = api_key
        captured["timeout"] = timeout
        return ["vision-a", "vision-b"]

    monkeypatch.setattr(llm_tagger, "fetch_openai_compatible_models", _fake_fetch)
    r = client.post(
        "/api/llm-tagger/models/refresh",
        json={
            "preset_id": "style_json",
            "base_url": "http://x/v1",
            "api_key": "secret",
            "timeout": 12,
        },
    )
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["items"] == ["vision-a", "vision-b"]
    assert body["preset_id"] == "style_json"
    style_masked = next(
        p for p in body["secrets"]["llm_tagger"]["presets"] if p["id"] == "style_json"
    )
    assert style_masked["api_key"] == secrets.MASK
    assert style_masked["model"] == "vision-a"
    assert style_masked["model_ids"] == ["vision-a", "vision-b"]
    assert captured == {
        "base_url": "http://x/v1",
        "api_key": "secret",
        "timeout": 12,
    }
    style_loaded = next(p for p in secrets.load().llm_tagger.presets if p.id == "style_json")
    assert style_loaded.api_key == "secret"


def test_refresh_llm_models_preserves_all_custom_presets(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    secrets.update(
        {
            "llm_tagger": {
                "presets": [
                    {"id": "custom_one", "label": "Custom one", "model": "old-one"},
                    {"id": "custom_two", "label": "Custom two", "model": "old-two"},
                ]
            }
        }
    )
    monkeypatch.setattr(
        llm_tagger,
        "fetch_openai_compatible_models",
        lambda *args, **kwargs: ["vision-a", "vision-b"],
    )

    response = client.post(
        "/api/llm-tagger/models/refresh",
        json={"preset_id": "style_json", "base_url": "http://x/v1"},
    )

    assert response.status_code == 200, response.text
    by_id = {preset.id: preset for preset in secrets.load().llm_tagger.presets}
    assert by_id["custom_one"].model == "old-one"
    assert by_id["custom_two"].model == "old-two"


def test_refresh_llm_models_rejects_unknown_explicit_preset(
    client: TestClient,
) -> None:
    response = client.post(
        "/api/llm-tagger/models/refresh",
        json={"preset_id": "missing", "base_url": "http://x/v1"},
    )

    assert response.status_code == 404
    assert response.json()["error"]["code"] == "llm_tagger.preset_not_found"


def test_llm_connection_test_uses_masked_saved_key(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    secrets.update(
        {
            "llm_tagger": {
                "current_preset": "style_json",
                "presets": [
                    {
                        "id": "style_json",
                        "base_url": "http://saved/v1",
                        "api_key": "saved-secret",
                        "model": "saved-model",
                        "endpoint": "chat_completions",
                        "timeout": 22,
                    }
                ],
            }
        }
    )
    captured: dict = {}

    def _fake_test(base_url: str, api_key: str, model: str, **kwargs):
        captured.update(
            {
                "base_url": base_url,
                "api_key": api_key,
                "model": model,
                **kwargs,
            }
        )
        return {
            "ok": True,
            "endpoint": kwargs["endpoint"],
            "endpoint_url": "http://saved/v1/chat/completions",
            "model": model,
            "elapsed_ms": 12,
            "status_code": 200,
            "response_preview": "ok",
            "error": "",
            "request_shape": "chat_completions_text",
        }

    monkeypatch.setattr(llm_tagger, "test_openai_compatible_connection", _fake_test)
    r = client.post(
        "/api/llm-tagger/test",
        json={"api_key": secrets.MASK, "model": "draft-model", "timeout": 9},
    )

    assert r.status_code == 200, r.text
    assert r.json()["ok"] is True
    assert captured["base_url"] == "http://saved/v1"
    assert captured["api_key"] == "saved-secret"
    assert captured["model"] == "draft-model"
    assert captured["timeout"] == 9
    # 测试只是 dry-run，不应改 secrets 里的 model
    style_loaded = next(p for p in secrets.load().llm_tagger.presets if p.id == "style_json")
    assert style_loaded.model == "saved-model"


def test_start_tag_drops_empty_wd14_overrides(client: TestClient) -> None:
    """全部字段都是 None 时不要写空 dict 进 params。"""
    import json as _json
    pid, vid = _make(client)
    r = client.post(
        f"/api/projects/{pid}/versions/{vid}/tag",
        json={
            "tagger": "wd14",
            "wd14_overrides": {
                "threshold_general": None,
                "threshold_character": None,
            },
        },
    )
    params = _json.loads(r.json()["params"])
    assert "wd14_overrides" not in params


def test_start_tag_on_existing_skip(client: TestClient) -> None:
    """on_existing=skip 时端点把它落进 params。"""
    import json as _json
    pid, vid = _make(client)
    r = client.post(
        f"/api/projects/{pid}/versions/{vid}/tag",
        json={"tagger": "wd14", "on_existing": "skip"},
    )
    assert r.status_code == 200, r.text
    params = _json.loads(r.json()["params"])
    assert params["on_existing"] == "skip"


def test_start_tag_on_existing_append(client: TestClient) -> None:
    import json as _json
    pid, vid = _make(client)
    r = client.post(
        f"/api/projects/{pid}/versions/{vid}/tag",
        json={"tagger": "wd14", "on_existing": "append"},
    )
    assert r.status_code == 200, r.text
    params = _json.loads(r.json()["params"])
    assert params["on_existing"] == "append"


def test_start_tag_on_existing_overwrite_not_persisted(client: TestClient) -> None:
    """默认 overwrite 不写入 params（worker 端默认即 overwrite，减小 payload）。"""
    import json as _json
    pid, vid = _make(client)
    r = client.post(
        f"/api/projects/{pid}/versions/{vid}/tag",
        json={"tagger": "wd14", "on_existing": "overwrite"},
    )
    assert r.status_code == 200, r.text
    params = _json.loads(r.json()["params"])
    assert "on_existing" not in params


def test_start_tag_on_existing_bad_value_400(client: TestClient) -> None:
    pid, vid = _make(client)
    r = client.post(
        f"/api/projects/{pid}/versions/{vid}/tag",
        json={"tagger": "wd14", "on_existing": "bogus"},
    )
    assert r.status_code == 400


def test_start_tag_ignores_overrides_for_joycaption(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """tagger != wd14 时即便传了 overrides 也不应入 params。"""
    import json as _json
    fake = MagicMock()
    fake.is_available.return_value = (True, "ok")
    fake.requires_service = True
    # PR-6 commit 1：/api/tagger/{name}/check 搬到 api/routers/tagger.py
    from studio.api.routers import tagger as _tagger_router
    monkeypatch.setattr(_tagger_router, "get_tagger", lambda name: fake)
    pid, vid = _make(client)
    r = client.post(
        f"/api/projects/{pid}/versions/{vid}/tag",
        json={
            "tagger": "joycaption",
            "wd14_overrides": {"threshold_general": 0.1},
        },
    )
    params = _json.loads(r.json()["params"])
    assert "wd14_overrides" not in params


# ---------------------------------------------------------------------------
# /captions
# ---------------------------------------------------------------------------


def test_list_captions(client: TestClient) -> None:
    pid, vid = _make(client)
    _seed_train(client, pid, vid, "5_a", {"1.png": "a, b", "2.png": "x"})
    r = client.get(
        f"/api/projects/{pid}/versions/{vid}/captions?folder=5_a"
    ).json()
    names = sorted(i["name"] for i in r["items"])
    assert names == ["1.png", "2.png"]
    by_name = {i["name"]: i for i in r["items"]}
    assert by_name["1.png"]["tag_count"] == 2
    assert by_name["1.png"]["folder"] == "5_a"


def test_list_captions_all_folders(client: TestClient) -> None:
    pid, vid = _make(client)
    _seed_train(client, pid, vid, "1_data", {"a.png": "x"})
    _seed_train(client, pid, vid, "5_face", {"b.png": "y, z"})
    r = client.get(f"/api/projects/{pid}/versions/{vid}/captions").json()
    assert r["folder"] is None
    by_name = {i["name"]: i for i in r["items"]}
    assert by_name["a.png"]["folder"] == "1_data"
    assert by_name["b.png"]["folder"] == "5_face"
    assert by_name["b.png"]["tag_count"] == 2


def test_get_and_put_caption(client: TestClient) -> None:
    pid, vid = _make(client)
    _seed_train(client, pid, vid, "5_a", {"1.png": "a, b"})
    r = client.get(f"/api/projects/{pid}/versions/{vid}/captions/5_a/1.png").json()
    assert r["tags"] == ["a", "b"]
    r = client.put(
        f"/api/projects/{pid}/versions/{vid}/captions/5_a/1.png",
        json={"tags": ["x", "y"]},
    ).json()
    assert r["tags"] == ["x", "y"]


def test_get_caption_404(client: TestClient) -> None:
    pid, vid = _make(client)
    r = client.get(f"/api/projects/{pid}/versions/{vid}/captions/5_a/ghost.png")
    assert r.status_code == 404


def test_batch_add_remove_replace(client: TestClient) -> None:
    pid, vid = _make(client)
    _seed_train(client, pid, vid, "5_a", {"1.png": "a, b", "2.png": "a, c"})
    r = client.post(
        f"/api/projects/{pid}/versions/{vid}/captions/batch",
        json={
            "op": "add",
            "scope": {"kind": "folder", "name": "5_a"},
            "tags": ["new"],
        },
    ).json()
    assert r == {"op": "add", "affected": 2}

    r = client.post(
        f"/api/projects/{pid}/versions/{vid}/captions/batch",
        json={
            "op": "replace",
            "scope": {"kind": "all"},
            "old": "a",
            "new": "AA",
        },
    ).json()
    assert r["affected"] == 2

    r = client.post(
        f"/api/projects/{pid}/versions/{vid}/captions/batch",
        json={
            "op": "stats",
            "scope": {"kind": "folder", "name": "5_a"},
            "top": 5,
        },
    ).json()
    items = dict(r["items"])
    assert items.get("AA") == 2
    assert items.get("new") == 2


def test_batch_files_cross_folder(client: TestClient) -> None:
    pid, vid = _make(client)
    _seed_train(client, pid, vid, "1_data", {"a.png": "x"})
    _seed_train(client, pid, vid, "5_face", {"b.png": "y"})
    r = client.post(
        f"/api/projects/{pid}/versions/{vid}/captions/batch",
        json={
            "op": "add",
            "scope": {
                "kind": "files",
                "items": [
                    {"folder": "1_data", "name": "a.png"},
                    {"folder": "5_face", "name": "b.png"},
                ],
            },
            "tags": ["mark"],
        },
    ).json()
    assert r == {"op": "add", "affected": 2}


def test_list_captions_full_includes_tags(client: TestClient) -> None:
    pid, vid = _make(client)
    _seed_train(client, pid, vid, "1_data", {"a.png": "x, y"})
    r = client.get(
        f"/api/projects/{pid}/versions/{vid}/captions?full=1"
    ).json()
    by_name = {i["name"]: i for i in r["items"]}
    assert by_name["a.png"]["tags"] == ["x", "y"]
    assert by_name["a.png"]["format"] == "txt"


def test_commit_writes_and_snapshots(client: TestClient) -> None:
    pid, vid = _make(client)
    _seed_train(client, pid, vid, "1_data", {"a.png": "old"})
    r = client.post(
        f"/api/projects/{pid}/versions/{vid}/captions/commit",
        json={"items": [{"folder": "1_data", "name": "a.png", "tags": ["NEW", "TAG"]}]},
    ).json()
    assert r["written"] == 1
    assert "snapshot" in r and r["snapshot"]["id"]
    # caption 实际写入
    cap = client.get(
        f"/api/projects/{pid}/versions/{vid}/captions/1_data/a.png"
    ).json()
    assert cap["tags"] == ["NEW", "TAG"]
    # 快照能 restore 回 old
    sid = r["snapshot"]["id"]
    client.post(
        f"/api/projects/{pid}/versions/{vid}/captions/snapshots/{sid}/restore"
    )
    cap = client.get(
        f"/api/projects/{pid}/versions/{vid}/captions/1_data/a.png"
    ).json()
    assert cap["tags"] == ["old"]


def test_commit_empty_tags_keeps_caption_and_snapshot_restores_content(
    client: TestClient,
) -> None:
    pid, vid = _make(client)
    _seed_train(client, pid, vid, "1_data", {"a.png": "old"})

    result = client.post(
        f"/api/projects/{pid}/versions/{vid}/captions/commit",
        json={"items": [{"folder": "1_data", "name": "a.png", "tags": []}]},
    ).json()
    assert result["written"] == 1

    caption = client.get(
        f"/api/projects/{pid}/versions/{vid}/captions/1_data/a.png"
    ).json()
    assert caption == {"name": "a.png", "tags": [], "format": "txt"}
    assert result["items"] == [{
        "folder": "1_data", "name": "a.png", "format": "txt",
        "has_effective_caption": False,
    }]

    detail = client.get(f"/api/projects/{pid}/versions/{vid}").json()
    assert detail["stats"]["tagged_image_count"] == 0

    restored = client.post(
        f"/api/projects/{pid}/versions/{vid}/captions/snapshots/"
        f"{result['snapshot']['id']}/restore"
    ).json()
    assert restored["written"] == 1
    caption = client.get(
        f"/api/projects/{pid}/versions/{vid}/captions/1_data/a.png"
    ).json()
    assert caption["tags"] == ["old"]
    assert caption["format"] == "txt"


@pytest.mark.parametrize("content", [
    {"ai_output": {"tags": ["old"], "nl": "A quiet scene."}},
    {"tags": ["old"], "meta": {"trigger": "sks"}},
])
def test_commit_empty_tags_keeps_non_editor_json_and_returns_effective_state(
    client: TestClient, content: dict,
) -> None:
    import json

    pid, vid = _make(client)
    train = _seed_train(client, pid, vid, "1_data", {"a.png": "txt fallback"})
    sidecar = train / "a.json"
    sidecar.write_text(json.dumps(content), encoding="utf-8")
    result = client.post(
        f"/api/projects/{pid}/versions/{vid}/captions/commit",
        json={"items": [{"folder": "1_data", "name": "a.png", "tags": []}]},
    ).json()
    assert result["items"] == [{
        "folder": "1_data", "name": "a.png", "format": "json",
        "has_effective_caption": True,
    }]
    saved = json.loads(sidecar.read_text(encoding="utf-8"))
    assert saved["tags"] == []
    for key, value in content.items():
        if key != "tags":
            assert saved[key] == value
    assert (train / "a.txt").read_text(encoding="utf-8") == "txt fallback"


def test_commit_skips_path_traversal(client: TestClient) -> None:
    pid, vid = _make(client)
    _seed_train(client, pid, vid, "1_data", {"a.png": "x"})
    r = client.post(
        f"/api/projects/{pid}/versions/{vid}/captions/commit",
        json={
            "items": [
                {"folder": "../evil", "name": "a.png", "tags": ["x"]},
                {"folder": "1_data", "name": "../evil.png", "tags": ["x"]},
                {"folder": "1_data", "name": "a.png", "tags": ["ok"]},
            ]
        },
    ).json()
    assert r["written"] == 1
    assert len(r["skipped"]) == 2


def test_caption_snapshot_create_list_restore(client: TestClient) -> None:
    pid, vid = _make(client)
    _seed_train(client, pid, vid, "1_data", {"a.png": "old"})
    # 创建快照
    s = client.post(
        f"/api/projects/{pid}/versions/{vid}/captions/snapshot"
    ).json()
    sid = s["id"]
    assert s["file_count"] == 1
    # 改 caption 模拟编辑
    client.put(
        f"/api/projects/{pid}/versions/{vid}/captions/1_data/a.png",
        json={"tags": ["new"]},
    )
    # list
    r = client.get(
        f"/api/projects/{pid}/versions/{vid}/captions/snapshots"
    ).json()
    assert any(it["id"] == sid for it in r["items"])
    # restore
    r = client.post(
        f"/api/projects/{pid}/versions/{vid}/captions/snapshots/{sid}/restore"
    ).json()
    assert r["written"] == 1
    cap = client.get(
        f"/api/projects/{pid}/versions/{vid}/captions/1_data/a.png"
    ).json()
    assert cap["tags"] == ["old"]
    # delete
    client.delete(
        f"/api/projects/{pid}/versions/{vid}/captions/snapshots/{sid}"
    )
    r = client.get(
        f"/api/projects/{pid}/versions/{vid}/captions/snapshots"
    ).json()
    assert all(it["id"] != sid for it in r["items"])


def test_version_stats_includes_tagged_count(client: TestClient) -> None:
    pid, vid = _make(client)
    _seed_train(client, pid, vid, "1_data", {"a.png": "x"})
    # 加一张没 caption 的图
    with db.connection_for() as conn:
        proj = projects.get_project(conn, pid)
        v = versions.get_version(conn, vid)
    train = versions.version_dir(proj["id"], proj["slug"], v["label"]) / "train" / "1_data"
    (train / "b.png").write_bytes(b"x")
    detail = client.get(f"/api/projects/{pid}/versions/{vid}").json()
    stats = detail.get("stats")
    assert stats is not None
    assert stats["train_image_count"] == 2
    assert stats["tagged_image_count"] == 1


def test_batch_replace_requires_old_new(client: TestClient) -> None:
    pid, vid = _make(client)
    r = client.post(
        f"/api/projects/{pid}/versions/{vid}/captions/batch",
        json={"op": "replace", "scope": {"kind": "all"}},
    )
    assert r.status_code == 400
