"""模型路径常量 + 本地路径解析（PR-3.8 从 model_downloader 1068 行拆出 4-way 第 1 个）。

只做"模型在本地哪儿"的回答：models_root / safe_dir_name + **工具模型**
（WD14 / CLTagger / 放大器 / eval / TAEFlux——它们不是模型族，永远不进
families/）。模型族资产（Anima 权重清单 / target / selected 解析）在
families/<fam>.py（多模型 PR-4）。不做下载、不读 endpoint / mirror
（那些在 sources.py）。

注意：`download_taeflux` 等 download_* 函数都搬到 downloader.py 了；这里只留
`taeflux_dir` / `taeflux_available` 这种"是否就绪"的查询。
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

from ... import secrets
from ...paths import REPO_ROOT

# ---------------------------------------------------------------------------
# 模型清单常量（新版本发布时改这里）
# ---------------------------------------------------------------------------

# TAEFlux：1.6MB 的 tiny autoencoder for Flux/Anima，daemon 预览中间步用。
# 用 diffusers.AutoencoderTiny.from_pretrained 加载 → 需要同时拿 config.json
# + safetensors 两个文件。
TAEFLUX_REPO = "madebyollin/taef1"
TAEFLUX_FILES = [
    "diffusion_pytorch_model.safetensors",
    "config.json",
]

CLTAGGER_REPO = "cella110n/cl_tagger"
CLTAGGER_V2_REPO = "cella110n/cl_tagger_v2"

# 自动头部遮罩检测器。权重不随 Studio 分发，由用户在下载中心按需获取。
# revision / size / digest 同时固定，避免上游同路径换权重导致检测结果漂移。
HEAD_DETECTOR_REPO = "deepghs/anime_head_detection"
HEAD_DETECTOR_REVISION = "06604feee81983792a57c21081e539c0ae229833"
HEAD_DETECTOR_REPO_PATH = "head_detect_v2.0_s/model.onnx"
HEAD_DETECTOR_SIZE = 44_585_386
HEAD_DETECTOR_SHA256 = (
    "6679f9b71192298bbf174d82e9e5581c3237b0c3dc67deace7cdbf686b070a00"
)
HEAD_DETECTOR_BUILTIN = "builtin"
HEAD_DETECTOR_EXTS = (".onnx",)

# CLTagger 预设。v1 在 cella110n/cl_tagger 的版本子目录下；v2 是独立 gated
# repo，但文件仍在版本子目录下。新版本出现时往这里加一行，UI 自动作为 radio 暴露。
#
# 每个 variant 显式声明 extra_files（除 model_path / tag_mapping_path 之外还需
# 一并下载 / 校验的文件），不再靠"v2 一定有同名 .data"的启发式：
#   - v2 的 onnx 权重在外部 sidecar model.onnx.data（2GB+），缺它 onnxruntime 加载
#     external data 时才黑盒炸 → 必须纳入；
#   - model_metadata.json 一并带下，作为"下载是否完整"的就绪信号。
# 将来若出现单文件（无 .data）的 v2 变体，把它的 extra_files 留空即可，不会误要 .data。
CLTAGGER_VERSIONS: dict[str, dict[str, Any]] = {
    "cl_tagger_1_02": {
        "model_id": CLTAGGER_REPO,
        "model_path": "cl_tagger_1_02/model.onnx",
        "tag_mapping_path": "cl_tagger_1_02/tag_mapping.json",
        "extra_files": [],
        "description": "CLTagger 1.02 ONNX",
    },
    "cl_tagger_v2_v2_01a": {
        "model_id": CLTAGGER_V2_REPO,
        "model_path": "v2_01a/model.onnx",
        "tag_mapping_path": "v2_01a/model_vocabulary.json",
        "extra_files": [
            "v2_01a/model.onnx.data",
            "v2_01a/model_metadata.json",
        ],
        "description": "CL Tagger v2 provisional SigLIP2 ONNX",
    },
}


def cltagger_preset_for_paths(
    model_path: str, tag_mapping_path: str
) -> Optional[dict[str, Any]]:
    """按 (model_path, tag_mapping_path) 反查匹配的预设；自定义路径返回 None。

    v1/v2 的 model_path + tag_mapping_path 两两唯一，足以定位预设（无需 model_id）。
    """
    norm_model = model_path.replace("\\", "/")
    norm_mapping = tag_mapping_path.replace("\\", "/")
    for preset in CLTAGGER_VERSIONS.values():
        if (
            preset["model_path"] == norm_model
            and preset["tag_mapping_path"] == norm_mapping
        ):
            return preset
    return None


def cltagger_canonical_file_paths(
    model_id: str,
    model_path: str,
    tag_mapping_path: str,
) -> tuple[str, str]:
    """把早期 v2 的"裸根路径"配置还原成带版本子目录的规范路径。

    早期 v2 支持曾把文件存成仓库根名（model.onnx / model_vocabulary.json）。
    这里按 model_id + 文件名在 CLTAGGER_VERSIONS 里反查回带版本子目录的路径，
    不写死版本号——以后加 v2_02 等变体时自动适配；已是版本化路径则原样返回。
    """
    normalized_model = model_path.replace("\\", "/")
    normalized_mapping = tag_mapping_path.replace("\\", "/")
    if model_id != CLTAGGER_V2_REPO:
        return model_path, tag_mapping_path
    for preset in CLTAGGER_VERSIONS.values():
        if (
            preset["model_id"] == model_id
            and Path(preset["model_path"]).name == normalized_model
            and Path(preset["tag_mapping_path"]).name == normalized_mapping
        ):
            return preset["model_path"], preset["tag_mapping_path"]
    return model_path, tag_mapping_path


def is_cltagger_v2_paths(model_path: str, tag_mapping_path: str) -> bool:
    joined = f"{model_path}/{tag_mapping_path}".replace("\\", "/").lower()
    return (
        "cl_tagger_v2" in joined
        or "cl-tagger-v2" in joined
        or Path(tag_mapping_path).name.lower() == "model_vocabulary.json"
    )


def cltagger_required_files(model_path: str, tag_mapping_path: str) -> tuple[str, ...]:
    """一个 variant 完整可用所需的全部文件（下载 + 就绪校验共用）。

    优先用预设里显式声明的 extra_files；非预设（用户自定义路径）回退到
    "v2 onnx 必带同名 .data 权重"的启发式，保证手填路径也能正确校验。
    """
    preset = cltagger_preset_for_paths(model_path, tag_mapping_path)
    if preset is not None:
        extra = list(preset.get("extra_files", []))
    elif is_cltagger_v2_paths(model_path, tag_mapping_path):
        extra = [f"{model_path}.data"]
    else:
        extra = []
    return (model_path, *extra, tag_mapping_path)

# WD14 模型常驻文件名（HF SmilingWolf/* 仓库顶层都是这两个）。
WD14_FILES = ("model.onnx", "selected_tags.csv")

# PixAI Tagger v1.0 ONNX。官方 pixai-labs/pixai-tagger-v1.0 只发 transformers
# 权重（trust_remote_code + timm/torchvision），默认用社区 ONNX 导出：FP16 权重、
# sigmoid 已在图内，config.json 原样拷自官方仓库（tags / tags_split /
# category_best_threshold）。用户可在设置里换成别的同结构 repo 或本地目录。
PIXAI_DEFAULT_REPO = secrets.DEFAULT_PIXAI_MODEL
PIXAI_FILES = ("model.onnx", "config.json")

# 预处理放大器预设清单。
#
# label → 元数据 dict：
#   filename      落地文件名（也是 `selected_upscaler` 持久化的 key 之一）
#   hf            (repo_id, repo_subpath) HuggingFace 源；None 表示该模型在 HF 上无稳定镜像
#   ms            (repo_id, repo_subpath) ModelScope 源；None 表示无镜像
#   size_mb       近似下载体积，前端展示用
#   description   一句话用途描述（前端展示）
#
# 路由：download_upscaler 先按 _get_download_source() 取偏好源，对应 None 时透明
# fallback 到另一个源。两个源都 None 视为非法预设。
#
# 选源参考：libfishopen/upscaler 在魔搭上聚合了一批 A1111 时代主流权重，文件名 +
# 字节大小与 HF 原仓库一致；HF 一侧则使用各上游作者的官方仓库（更权威）。
UPSCALER_VARIANTS: dict[str, dict[str, Any]] = {
    "4x-AnimeSharp": {
        "filename": "4x-AnimeSharp.pth",
        "hf": ("Kim2091/AnimeSharp", "4x-AnimeSharp.pth"),
        "ms": ("libfishopen/upscaler", "4x-AnimeSharp.pth"),
        "size_mb": 64,
        "description": "二次元线稿/扁色友好（Kim2091, ESRGAN-RRDB）",
    },
    "R-ESRGAN_4x+Anime6B": {
        "filename": "R-ESRGAN_4x+Anime6B.pth",
        "hf": None,  # 上游 RealESRGAN 仓库未直接发 .pth，先只走 MS
        "ms": ("libfishopen/upscaler", "R-ESRGAN_4x+Anime6B.pth"),
        "size_mb": 18,
        "description": "动漫专用小模型（Real-ESRGAN，A1111 默认）",
    },
    "4x_foolhardy_Remacri": {
        "filename": "4x_foolhardy_Remacri.pth",
        "hf": None,
        "ms": ("libfishopen/upscaler", "4x_foolhardy_Remacri.pth"),
        "size_mb": 64,
        "description": "写实风格（口碑模型）",
    },
    "ESRGAN_4x": {
        "filename": "ESRGAN_4x.pth",
        "hf": None,
        "ms": ("libfishopen/upscaler", "ESRGAN_4x.pth"),
        "size_mb": 64,
        "description": "通用 ESRGAN baseline",
    },
}
DEFAULT_UPSCALER = "4x-AnimeSharp"
# 允许的自定义/上传放大器扩展名（白名单防写错路径 / 误传可执行）。
UPSCALER_EXTS = (".pth", ".safetensors")
# ---------------------------------------------------------------------------
# paths
# ---------------------------------------------------------------------------


def safe_dir_name(model_id: str) -> str:
    """把 HF/MS repo id 转成本地目录名（替换路径分隔符为 _）。

    通用 path-sanitization 工具，曾在 tagging.onnx_base 内（PR-3.8 移到这里
    打破循环：models/paths.py ← tagging/onnx_base.py ← models/downloader.py）。
    """
    return model_id.replace("/", "_").replace("\\", "_")


def models_root() -> Path:
    """模型根目录（所有训练 / WD14 模型共用）。

    优先读 `secrets.models.root`（用户在设置页配置），未设 / 空字符串时回退
    到 `{REPO_ROOT}/models/`。解决云端机系统盘小需要把模型放数据盘的场景。

    注意目录命名：与 schema.py 里的 `transformer_path` 默认值（同 `models/`）
    + WD14 的 `models/wd14/` 对齐；HF repo 内部命名 `diffusion_models/`，本地
    扁平化时也用同名子目录。
    """
    try:
        cfg_root = secrets.load().models.root
    except Exception:
        cfg_root = None
    if cfg_root and str(cfg_root).strip():
        return Path(str(cfg_root).strip()).expanduser()
    return REPO_ROOT / "models"


def qwen_image_vae_target(root: Path) -> Path:
    """Qwen-Image VAE 的本地落点——**族无关共享资产**，不属于任何模型族。

    Anima 与 Krea 2 都用这同一个 VAE 文件（同 Wan2.1 latent 空间，D6/D7）；
    它历史上挂在 Anima 名下只因 Anima 先到。下载渠道（从哪个 repo 拿）仍是
    各族资产清单的知识，本函数只回答「文件放哪 / 训练配置指哪」。
    """
    return root / "vae" / "qwen_image_vae.safetensors"


def flux2_vae_target(root: Path) -> Path:
    """FLUX.2 VAE（BFL / ComfyUI 格式单文件）的本地落点——族无关共享资产。

    目前只有 MOSS-Image 用它；将来再有 FLUX.2 latent 空间的族直接复用同一文件
    （同 ``latent_spaces.FLUX2_F8C32_BN``）。下载渠道仍归各族资产清单。
    """
    return root / "vae" / "flux2-vae.safetensors"


def taeflux_dir(root: Optional[Path] = None) -> Path:
    """TAEFlux 本地目录。daemon 用 AutoencoderTiny.from_pretrained 加载。"""
    r = root or models_root()
    return r / "taeflux"


def taeflux_available(root: Optional[Path] = None) -> bool:
    """两个文件都到位才算就绪。"""
    d = taeflux_dir(root)
    return all((d / f).exists() for f in TAEFLUX_FILES)



def wd14_target_dir(root: Path, model_id: str) -> Path:
    """WD14 单个 model_id 的本地目录。同 wd14_tagger 的 _resolve_model_dir 路径布局。

    `model_id` 为绝对路径时（统一来源候选 local 型）直接指向该目录。
    """
    if secrets.is_abs_path(model_id):
        return Path(model_id)
    return root / "wd14" / safe_dir_name(model_id)


def eval_model_target_dir(root: Path, kind: str, model_id: str) -> Path:
    """CLIP / DINO eval 指标模型的本地目录（kind: ``clip`` | ``dino``）。

    多文件 transformers repo，整目录由 snapshot_download 落地，eval 时
    from_pretrained 指向这里，统一归项目 models/ 管理而非 ~/.cache/huggingface。
    `model_id` 为绝对路径时（local 候选）直接指向该目录。
    """
    if secrets.is_abs_path(model_id):
        return Path(model_id)
    return root / "eval" / kind / safe_dir_name(model_id)


def ccip_model_dir(root: Path, variant: str) -> Path:
    """CCIP（anime 角色身份）ONNX 变体本地目录。

    deepghs/ccip_onnx 每个变体子目录含 model_feat.onnx + model_metrics.onnx +
    metrics.json，只选这 3 个下到这里（repo 整库 3.5GB 含 torch ckpt + png，按
    文件名选择性下载）。`variant` 为绝对路径时（local 候选）直接指向该目录。
    """
    if secrets.is_abs_path(variant):
        return Path(variant)
    return root / "eval" / "ccip" / safe_dir_name(variant)


def pixai_target_dir(root: Path, model_id: str) -> Path:
    """PixAI Tagger 单个 model_id 的本地目录（布局同 WD14：repo 顶层两文件）。

    `model_id` 为绝对路径时（统一来源候选 local 型）直接指向该目录。
    """
    if secrets.is_abs_path(model_id):
        return Path(model_id)
    return root / "pixai" / safe_dir_name(model_id)


def cltagger_target_root(root: Path, model_id: str) -> Path:
    """CLTagger repo 的本地根目录。子目录布局来自 CLTAGGER_VERSIONS。"""
    return root / "cltagger" / safe_dir_name(model_id)


def upscaler_dir(root: Optional[Path] = None) -> Path:
    """放大器权重根目录 `{models_root}/upscalers/`。"""
    r = root or models_root()
    return r / "upscalers"


def head_detector_dir(root: Optional[Path] = None) -> Path:
    """自动头部遮罩 ONNX 模型目录。"""
    r = root or models_root()
    return r / "preprocess" / "head_detector"


def head_detector_target(root: Optional[Path] = None) -> Path:
    """固定版本的自动头部检测器落点。"""
    return head_detector_dir(root) / "model.onnx"


def head_detector_custom_target(
    filename: str, root: Optional[Path] = None,
) -> Path:
    """Resolve a managed custom detector without exposing the pinned target."""
    normalized = filename.replace("\\", "/")
    save_name = Path(filename).name
    if (
        not save_name
        or save_name != normalized.rsplit("/", 1)[-1]
        or ".." in save_name
        or not save_name.lower().endswith(HEAD_DETECTOR_EXTS)
    ):
        raise ValueError("invalid head detector filename")
    if save_name.casefold() == head_detector_target(root).name.casefold():
        raise ValueError("head detector filename is reserved for the built-in model")
    return head_detector_dir(root) / save_name


def resolve_head_detector(
    identity: str | None = None, root: Optional[Path] = None,
) -> tuple[str, Path, bool]:
    """Resolve a persisted catalog identity to a safe ONNX path.

    Returns ``(identity, path, is_builtin)``. Relative identities are plain
    managed filenames only; absolute paths must already be registered as local
    head-detector candidates. The built-in is separately integrity checked by
    the caller.
    """
    configured = identity
    if configured is None:
        try:
            configured = secrets.load().models.selected_head_detector
        except Exception:
            configured = HEAD_DETECTOR_BUILTIN
    value = str(configured or HEAD_DETECTOR_BUILTIN).strip()
    if value == HEAD_DETECTOR_BUILTIN:
        return value, head_detector_target(root), True
    candidates = secrets.load().model_sources.get("head_detector", [])
    if secrets.is_abs_path(value):
        if not any(c.kind == "local" and c.path == value for c in candidates):
            raise ValueError("head detector local path is not registered")
        target = Path(value).expanduser()
    else:
        if value.casefold() == head_detector_target(root).name.casefold():
            raise ValueError("head detector filename is reserved for the built-in model")
        if Path(value).name != value or "/" in value or "\\" in value or ".." in value:
            raise ValueError("invalid head detector identity")
        if not value.lower().endswith(HEAD_DETECTOR_EXTS):
            raise ValueError("head detector must be an .onnx file")
        registered = any(
            c.kind == "download" and Path(c.filename).name == value
            for c in candidates
        )
        target = head_detector_dir(root) / value
        if not registered and not target.is_file():
            raise ValueError("head detector download is not registered")
    if target.suffix.lower() not in HEAD_DETECTOR_EXTS or not target.is_file():
        raise ValueError("head detector file is missing")
    return value, target, False


def selected_head_detector(root: Optional[Path] = None) -> str:
    """Return the valid configured detector identity, otherwise built-in."""
    try:
        identity, _path, _builtin = resolve_head_detector(None, root)
        return identity
    except (OSError, ValueError):
        return HEAD_DETECTOR_BUILTIN


def upscaler_target(label: str, root: Optional[Path] = None) -> Path:
    """单个放大器权重的目标路径。

    label 可以是：
      - 预设 key（在 UPSCALER_VARIANTS 中）→ 用预设里的 filename
      - 直接的文件名（带 .pth/.safetensors 扩展名）→ 视为自定义/已上传模型
      - 绝对路径（统一来源候选 local 型，用户 PathPicker 登记的自有文件）→
        直接返回，不落 upscalers/ 目录

    路径穿越保护：绝对路径之外禁止 label 含 `/`、`\\` 或 `..`，避免相对
    片段落到 upscalers/ 之外。
    """
    if secrets.is_abs_path(label):
        if not label.lower().endswith(UPSCALER_EXTS):
            raise ValueError(f"unknown upscaler {label!r}")
        return Path(label)
    if "/" in label or "\\" in label or ".." in label:
        raise ValueError(f"invalid upscaler label {label!r}")
    if label in UPSCALER_VARIANTS:
        fname = UPSCALER_VARIANTS[label]["filename"]
    else:
        if not label.lower().endswith(UPSCALER_EXTS):
            raise ValueError(f"unknown upscaler {label!r}")
        fname = label
    return upscaler_dir(root) / fname


def find_upscaler(label: str, root: Optional[Path] = None) -> Optional[Path]:
    """已下载返回本地路径，没下载返回 None。"""
    target = upscaler_target(label, root)
    return target if target.exists() else None


def selected_upscaler() -> str:
    """读 `secrets.models.selected_upscaler`，回退 DEFAULT_UPSCALER。

    返回值可能是：
      - 预设 label（在 UPSCALER_VARIANTS 中）
      - 已存在的 custom filename（带扩展名）
    都未匹配时回退 DEFAULT_UPSCALER（预设 4x-AnimeSharp）。
    """
    try:
        v = secrets.load().models.selected_upscaler
    except Exception:
        v = None
    if not v:
        return DEFAULT_UPSCALER
    if v in UPSCALER_VARIANTS:
        return v
    # custom：扫盘看文件存不存在
    if v.lower().endswith(UPSCALER_EXTS) and (upscaler_dir() / v).exists():
        return v
    return DEFAULT_UPSCALER
