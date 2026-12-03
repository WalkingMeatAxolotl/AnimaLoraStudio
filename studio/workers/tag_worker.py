"""打标 worker（PP4）。

`python -m studio.workers.tag_worker --job-id N`。读 `project_jobs.params`：
    {
      "tagger": "wd14" | "cltagger" | "pixai" | "joycaption",
      "version_id": int,
      "on_existing": "overwrite"|"skip"|"append",  # 默认 "overwrite"
      "<tagger>_overrides": {...}     # 可选；本次任务对全局 settings 的覆盖
    }

落盘格式跟着产物走：LLM json preset 产出结构化 caption_json → .json；其余
（本地打标 tag list / LLM text preset）→ .txt。已存在的 .json 仍按 .json 更新
（格式决策唯一入口是 LLM preset 的 output_format；请求级 output_format 已删，
老客户端传了会被忽略）。

打标永远覆盖 train/ 下全部 repeat 子目录（不再支持按 folder 划分）。

日志只走 logger：见 `download_worker.py` 顶部的说明。
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

# PR-1 C4: setup_logging 内已统一调 reconfigure_console_utf8，
# worker 顶层不再单独调（B-4.6: 之前只 2/4 worker 调）。

# 固定名：worker 经 `python -m studio.workers.tag_worker` 拉起时 __name__ 是 __main__，
# 行契约里的来源列会失真、也不在 OWN_LOGGER_NAMESPACES 里。
logger = logging.getLogger("studio.workers.tag_worker")

# PP9.5 — 必须在任何 `import onnxruntime` 之前 import 本模块，触发顶层 preload
# （Linux: RTLD_GLOBAL 加载 torch 自带 CUDA so；Windows: os.add_dll_directory）。
# cli.py / server.py 已覆盖各自进程；worker 是独立 subprocess，靠 get_tagger
# 懒加载链触发太晚（懒加载在 main() 里，某些路径下来不及）—— worker 顶层显式 import。
from studio.infrastructure.log_messages import msg
from studio.infrastructure.task_log import TaskLog
from studio.services.runtime import onnxruntime as onnxruntime_setup  # noqa: F401

from utils.log_throttle import ProgressThrottle, RepeatThrottle

from studio import db
from studio.services.projects import jobs as project_jobs, projects, versions
from studio.services.dataset.scan import IMAGE_EXTS
from studio.services.tagging.caption_format import (
    caption_json_to_text,
    standard_to_documented_full,
)
from studio.services.dataset import tagedit
from studio.services.tagging.base import get_tagger


def _collect_from_root(root: Path) -> list[Path]:
    """`root/<folder>/<image>` 结构里所有图（train/ 或 validation/）。"""
    if not root.exists():
        return []
    out: list[Path] = []
    for d in (sub for sub in root.iterdir() if sub.is_dir()):
        out.extend(
            sorted(
                f for f in d.iterdir()
                if f.is_file() and f.suffix.lower() in IMAGE_EXTS
            )
        )
    return out


def _collect_from_folder(folder: Path) -> list[Path]:
    """单个叶子文件夹（直接含图）里的所有图。"""
    if not folder.exists():
        return []
    return sorted(
        f for f in folder.iterdir()
        if f.is_file() and f.suffix.lower() in IMAGE_EXTS
    )


def _collect_for_scope(version_dir: Path, scope: str) -> list[Path]:
    """按打标范围收图：
    - "all"（默认）：train/ 全部 + validation/ 全部
    - "validation"：只 held-out validation/
    - 其它：当作 train 子文件夹名，只收 train/<scope>/

    手动加入的验证图原本没 caption（打标历来只扫 train/），靠 "all" / "validation"
    把验证集纳入打标，eval 才有 prompt 用。scope 的 traversal 安全在 endpoint 校验。
    """
    train = version_dir / "train"
    val = version_dir / "validation"
    if scope == "validation":
        return _collect_from_root(val)
    if scope and scope != "all":
        return _collect_from_folder(train / scope)
    return _collect_from_root(train) + _collect_from_root(val)


def _filter_existing_captions(images: list[Path]) -> tuple[list[Path], list[Path]]:
    """Split images into (needs_tagging, skipped_existing_caption)."""
    needs_tagging: list[Path] = []
    skipped: list[Path] = []
    for img in images:
        if tagedit.has_effective_caption(img):
            skipped.append(img)
        else:
            needs_tagging.append(img)
    return needs_tagging, skipped


def run(job_id: int) -> int:
    with db.connection_for() as conn:
        job = project_jobs.get_job(conn, job_id)
    if not job:
        logger.error("Tagging job %s not found in the database; nothing to run", job_id)
        return 1
    if job["kind"] != "tag":
        logger.error(
            "Internal error: job %s has kind=%s, not a tagging job; aborting",
            job_id, job["kind"],
        )
        return 1

    params: dict[str, Any] = job.get("params_decoded") or {}

    progress = TaskLog(logger)
    repeat = RepeatThrottle(progress)

    try:
        tagger_name = params.get("tagger", "wd14")
        version_id = int(params["version_id"])
        # 触发词：worker 端 prepend 到 caption 第一位。空串 / 缺省 = 不启用。
        trigger_word = str(params.get("trigger_word") or "").strip()
        on_existing = str(params.get("on_existing") or "overwrite")
        if on_existing not in ("skip", "overwrite", "append"):
            on_existing = "overwrite"
        # 打标范围：all（默认 train+validation）/ validation / 单个 train 文件夹名
        scope = str(params.get("scope") or "all")
        # 约定：每个支持本次覆盖的 tagger 都把 overrides 存在 `<name>_overrides` 键下
        overrides = params.get(f"{tagger_name}_overrides") or None

        with db.connection_for() as conn:
            v = versions.get_version(conn, version_id)
            if not v or v["project_id"] != job["project_id"]:
                progress.error(
                    "Version %s does not belong to project %s; tagging aborted",
                    version_id, job["project_id"],
                )
                return 1
            p = projects.get_project(conn, v["project_id"])
        assert p is not None
        version_dir = versions.version_dir(p["id"], p["slug"], v["label"])

        images = _collect_for_scope(version_dir, scope)
        if not images:
            progress.info(msg("worker.tag.no_images", scope=scope))
            return 0
        total_images = len(images)

        progress.info(msg(
            "worker.tag.start",
            tagger=tagger_name,
            version=v["label"],
            total=total_images,
            mode=on_existing,
        ))
        if trigger_word:
            progress.info(msg("worker.tag.trigger_word", word=trigger_word))
        skipped = 0
        if on_existing == "skip":
            images, skipped_images = _filter_existing_captions(images)
            skipped = len(skipped_images)
            for img in skipped_images:
                progress.debug("skip: %s already has a caption", img.name)
        if not images:
            _log_tag_done(progress, done=0, total=total_images, skipped=skipped, errors=0)
            return 0

        effective_overrides = dict(overrides or {})
        if tagger_name == "llm" and params.get("llm_preset_snapshot"):
            effective_overrides["__preset_snapshot"] = params["llm_preset_snapshot"]
        tagger = get_tagger(
            tagger_name,
            overrides=effective_overrides or None,
        )
        tagger.prepare()
        if overrides:
            progress.info(msg(
                "worker.tag.overrides",
                overrides=", ".join(f"{k}={v}" for k, v in overrides.items()),
            ))
        progress.info(msg("worker.tag.ready", tagger=tagger_name))

        # 逐图行降 DEBUG，可见进度由节流后的计数 INFO 承担（Q3 三件套）。
        throttle = ProgressThrottle(len(images))

        def _on_progress(done: int, total: int) -> None:
            if throttle.should_emit(done):
                progress.info(msg("worker.tag.progress", done=done, total=total))

        ok = 0
        tagged = 0
        errs = 0
        for r in tagger.tag(images, on_progress=_on_progress):
            if r.get("error"):
                repeat.hit(
                    "tag_failed",
                    "%d images could not be tagged (first: %s)",
                    "Tagging failed for %s: %s; image skipped",
                    r["image"].name, r["error"],
                    first=r["image"].name,
                )
                errs += 1
                continue
            action = _write_caption(
                r["image"],
                r.get("tags") or [],
                caption_text=r.get("caption"),
                caption_json=r.get("caption_json"),
                trigger_word=trigger_word,
                on_existing=on_existing,
            )
            if action == "skipped":
                skipped += 1
                progress.debug(
                    "skip: caption kept for %s (on_existing=skip)", r["image"].name
                )
            else:
                tagged += 1
                progress.debug("tagged: %s", r["image"].name)
            ok += 1
        _log_tag_done(
            progress, done=tagged, total=total_images, skipped=skipped, errors=errs,
        )
        return 0 if ok > 0 or errs == 0 else 1
    except Exception:  # noqa: BLE001
        # PR-1 C7: logger.exception 进 stderr（supervisor 收 → jobs/<id>.log），
        # 同时带 trace_id 进 studio.unhandled chain；异常摘要由 traceback 提供（C6）。
        logger.exception("Tag worker crashed: job=%s", job_id)
        return 1
    finally:
        repeat.drain()


def _log_tag_done(
    progress: TaskLog, *, done: int, total: int, skipped: int, errors: int
) -> None:
    """收尾汇总（R10）：有失败时整行升 WARNING，否则默认视图会全白。"""
    if errors:
        progress.warning(
            "Tagging finished with failures: tagged=%d/%d skipped=%d failed=%d",
            done, total, skipped, errors,
        )
    else:
        progress.info(msg(
            "worker.tag.done",
            done=done, total=total, skipped=skipped, errors=errors,
        ))


def _prepend_trigger_to_tags(tags: list[str], trigger_word: str) -> list[str]:
    """trigger 作为第一个 tag 注入；已存在（case-insensitive）则跳过。"""
    if not trigger_word:
        return list(tags)
    lower = trigger_word.lower()
    if any((t or "").strip().lower() == lower for t in tags):
        return list(tags)
    return [trigger_word, *tags]


def _prepend_trigger_to_text(text: str, trigger_word: str) -> str:
    """trigger prepend 到逗号分隔的 caption 字符串；已存在则跳过。"""
    if not trigger_word:
        return text
    lower = trigger_word.lower()
    tokens = [t.strip() for t in text.split(",")]
    if any(t.lower() == lower for t in tokens if t):
        return text
    return f"{trigger_word}, {text}" if text else trigger_word


def _write_caption(
    image: Path,
    tags: list[str],
    *,
    caption_text: str | None = None,
    caption_json: dict[str, Any] | None = None,
    trigger_word: str = "",
    on_existing: str = "overwrite",
) -> str:
    """落盘格式跟着产物走：caption_json（LLM json preset）→ .json；
    其余（本地打标 tag list / LLM text preset）→ .txt；已存在的 .json 仍走
    .json 更新（tagedit 路径）。请求级 output_format 已删。

    on_existing：已有有效 caption 内容时的策略
      - "overwrite"（默认）：覆盖（原行为）
      - "skip"：直接 return，不改任何文件
      - "append"：tag 级 merge + dedupe，写回原格式；现有保留在前

    返回 "wrote" | "skipped" | "appended"，供调用方计数。

    trigger_word 非空时（仅 overwrite 路径需特殊 prepend；append 走 merge 顺序自然处理）：
      - 标签列表：作为第 0 项 prepend（去重）
      - JSON：写入 ``meta.trigger`` 字段；caption_utils.build_caption_from_json
        会把它作为输出的第一个 token，不参与 shuffle / dropout。
    """
    existing_path = tagedit.caption_path(image)
    if existing_path is not None and tagedit.has_effective_caption(image):
        if on_existing == "skip":
            return "skipped"
        if on_existing == "append":
            _append_caption(
                image,
                existing_path,
                tags,
                caption_text=caption_text,
                caption_json=caption_json,
                trigger_word=trigger_word,
            )
            return "appended"
    if caption_json is not None:
        # LLM 结构化产物 → 落 .json（documented full 形状）
        doc = standard_to_documented_full(caption_json)
        if trigger_word:
            meta = doc.get("meta")
            if not isinstance(meta, dict):
                meta = {}
            meta["trigger"] = trigger_word
            doc["meta"] = meta
        image.with_suffix(".json").write_text(
            json.dumps(doc, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        image.with_suffix(".txt").unlink(missing_ok=True)
        return "wrote"
    # 非结构化产物（本地打标 tag list / LLM text preset）交给 tagedit 决定
    # （已有 .json 就写 .json，否则 .txt）。
    # 已有 .json 时 tagedit 保留其他字段（包括 meta.trigger 如有），只覆盖 tags 数组；
    # 这里我们把 trigger prepend 进 tags list，并保证 .json 走 tagedit 的同时也补 meta.trigger。
    new_tags = _prepend_trigger_to_tags(tags, trigger_word)
    written = tagedit.write_tags(image, new_tags)
    if trigger_word and written.suffix == ".json":
        try:
            existing = json.loads(written.read_text(encoding="utf-8"))
        except Exception:
            existing = {}
        if not isinstance(existing, dict):
            existing = {}
        meta = existing.get("meta")
        if not isinstance(meta, dict):
            meta = {}
        meta["trigger"] = trigger_word
        existing["meta"] = meta
        written.write_text(
            json.dumps(existing, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    return "wrote"


def _new_caption_to_tags(
    tags: list[str],
    *,
    caption_text: str | None,
    caption_json: dict[str, Any] | None,
) -> list[str]:
    """把 tagger 本次产出统一渲染为 tag list，供 append 模式 merge。

    LLM 产 `caption_text`（自然语言整句）也按逗号切；append 是用户显式选择
    "把新结果加到末尾"，重复的标签靠后续 merge 去重，自然语言句子会作为
    一整段 token 留在末尾——这是 append 模式可接受的代价。
    """
    if caption_json is not None:
        text = caption_text if caption_text is not None else caption_json_to_text(caption_json)
        return [t.strip() for t in text.split(",") if t.strip()]
    if caption_text is not None:
        return [t.strip() for t in caption_text.split(",") if t.strip()]
    return [t.strip() for t in tags if (t or "").strip()]


def _append_caption(
    image: Path,
    existing_path: Path,
    tags: list[str],
    *,
    caption_text: str | None,
    caption_json: dict[str, Any] | None,
    trigger_word: str,
) -> None:
    """append 模式：把新生成的 tags 合并到 existing caption 末尾（保持顺序、去重），
    写回原格式（.txt 或 .json）。trigger_word 仍 prepend 到新增段，merge dedupe
    自然保证已有的 trigger 不会被重复加。"""
    new_tags = _new_caption_to_tags(tags, caption_text=caption_text, caption_json=caption_json)
    new_tags = _prepend_trigger_to_tags(new_tags, trigger_word)
    cur_tags = tagedit.read_tags(image)
    merged: list[str] = []
    seen: set[str] = set()
    for t in (*cur_tags, *new_tags):
        if t in seen:
            continue
        seen.add(t)
        merged.append(t)
    if existing_path.suffix == ".json":
        try:
            data = json.loads(existing_path.read_text(encoding="utf-8"))
        except Exception:
            data = {}
        if not isinstance(data, dict):
            data = {}
        data["tags"] = merged
        if trigger_word:
            meta = data.get("meta")
            if not isinstance(meta, dict):
                meta = {}
            meta["trigger"] = trigger_word
            data["meta"] = meta
        existing_path.write_text(
            json.dumps(data, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return
    existing_path.write_text(", ".join(merged), encoding="utf-8")


if __name__ == "__main__":
    from ._base import worker_main
    worker_main(run)
