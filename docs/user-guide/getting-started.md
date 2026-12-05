# 上手教程（Getting Started）

从零跑通一条 LoRA 训练流水线。本文是 [README](../../README.md) 「快速开始」的完整版。

## 先决条件

下面这些**不是** Studio 自动装的，得先准备好：

- **NVIDIA GPU 驱动 + CUDA runtime**（Anima 建议16 GB+；更小显存与 Krea 2 需按模型和配置验证，见下方硬件说明；A 卡 / Apple Silicon 不支持）
- **Python 3.10+**（PATH 上能直接 `python` 调到）
- **Node.js 18+**（前端构建用，PATH 上能 `npm`）
- **Git**

硬件细节见 [README → 硬件要求](../../README.md#硬件要求)。

## 启动 Studio

```bash
git clone https://github.com/WalkingMeatAxolotl/AnimaLoraStudio
cd AnimaLoraStudio

# Windows
studio.bat

# Linux / macOS
./studio.sh
```

首次运行会自动：建 `venv/` → 按 GPU 驱动检测装对应 CUDA torch（cu118 至 cu130）→ 装 `requirements.txt` → 构建前端 → 起后端 → 自动开浏览器到 <http://127.0.0.1:8765/>。首次启动会弹引导 modal，按 checklist 一键安装底模 + ONNX Runtime + 训练加速包。

使用 `Ctrl/Cmd+K` 开关全局命令搜索。普通任务弹窗或设置抽屉打开时不会再开启搜索；关闭当前阻断界面后恢复使用。

> 如果驱动检测失败导致装了 CPU 版 torch，可在 Settings → 系统 → PyTorch 一键重装 CUDA 版；也可通过 `studio.bat --torch cu128`（或 `studio.sh --torch cu128`）显式指定。

### 其它启动方式

等价于上面，便于直接 `python` 调：

```bash
python -m studio              # 构建前端（如缺）+ 起后端
python -m studio dev          # 前后端 watch：vite 5173 + uvicorn 8765 --reload
python -m studio build        # 仅构建前端
python -m studio test         # pytest + vitest
```

## 从旧版本升级

先阅读 [v0.27 升级说明](upgrading-v0.27.md)：停止任务并备份数据，再更新依赖；首次启动会自动拆分旧设置与 LLM 预设存储。

## 下载模型

设置抽屉打开时，临时成功与错误提示仍显示在上层，并保持对辅助技术可见；提示不会移动键盘焦点，抽屉后的页面仍不可交互。

打开后先去 **设置 → 训练** 的模型下载中心。下载区按模型族分区（Anima / Krea 2），按需下载对应族的权重 + tokenizer（默认落到 `./models/`）；只训 Anima 的话不用下 Krea 2 的大文件：

| 项 | 来源 | 路径 | 大小 |
|---|---|---|---|
| Anima 主模型（latest = 1.0）| [circlestone-labs/Anima](https://huggingface.co/circlestone-labs/Anima) | `models/diffusion_models/` | ~4 GB |
| Anima-2.9B preview-v1（40 层，可选；LoRA 与 28 层底模不互通）| [Gazingstars123/Anima-2.9B](https://huggingface.co/Gazingstars123/Anima-2.9B) | `models/diffusion_models/` | ~5.8 GB |
| Qwen-Image VAE（Anima / Krea 2 共享） | 同上 | `models/vae/` | ~250 MB |
| Qwen3-0.6B-Base 文本编码器 | [Qwen/Qwen3-0.6B-Base](https://huggingface.co/Qwen/Qwen3-0.6B-Base) | `models/text_encoders/` | ~1.2 GB |
| T5 tokenizer（仅 3 文件，不下权重）| [google/t5-v1_1-xxl](https://huggingface.co/google/t5-v1_1-xxl) | `models/t5_tokenizer/` | <1 MB |
| Krea 2 Raw（LoRA 训练 / 训练中采样） | [krea/Krea-2-Raw](https://huggingface.co/krea/Krea-2-Raw) | `models/diffusion_models/krea2-raw-bf16.safetensors` | ~26.3 GB |
| Krea 2 Raw **官方 fp8**（24 GB 级卡训练 / 推理） | [Comfy-Org/Krea-2](https://huggingface.co/Comfy-Org/Krea-2) | `models/diffusion_models/krea2-raw-fp8-scaled.safetensors` | ~13.1 GB |
| Krea 2 Turbo（测试推理） | [krea/Krea-2-Turbo](https://huggingface.co/krea/Krea-2-Turbo) | `models/diffusion_models/krea2-turbo-bf16.safetensors` | ~26.3 GB |
| Krea 2 Turbo **官方 fp8**（测试推理） | [Comfy-Org/Krea-2](https://huggingface.co/Comfy-Org/Krea-2) | `models/diffusion_models/krea2-turbo-fp8-scaled.safetensors` | ~13.1 GB |
| Krea 2 文本编码器（bf16） | [Qwen/Qwen3-VL-4B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct) | `models/text_encoders/Qwen_Qwen3-VL-4B-Instruct/` | ~8.89 GB |
| Krea 2 文本编码器 **官方 fp8** | [Comfy-Org/Krea-2](https://huggingface.co/Comfy-Org/Krea-2) | `models/text_encoders/qwen3vl-4b-fp8/` | ~5.24 GB |

Krea 2 权重受 [Krea 2 Community License](https://huggingface.co/krea/Krea-2-Raw/blob/main/LICENSE.pdf) 约束。训练和训练中采样直接复用 Raw；Turbo 作为测试推理模型（Raw 上训练的 LoRA 可直接加载到 Turbo）。官方 fp8 版把权重显存约减半：fp8 Raw 可直接当训练底模（24 GB 级卡的选择，详见 [training-tips → Krea 2 训练](training-tips.md#krea-2-训练)），文本编码器 bf16 / fp8 用设置页的单选切换。Krea 2 与 Anima 共享现有 VAE，无需重复下载。选择 ModelScope 时，Krea 2 各文件从 [Comfy-Org/Krea-2](https://www.modelscope.cn/models/Comfy-Org/Krea-2) 下载。

WD14 打标模型不在这里——首次进 ④ 打标时自动从 HF 拉到 `models/wd14/`。

**国内加速**：直连 `huggingface.co` 慢，可去 Settings → 训练 → HuggingFace → endpoint 切到「自定义 URL」粘贴自建反代，或切到 Settings → 训练 → 下载源 → ModelScope（魔搭社区直连，需 `pip install modelscope`）。

也可走 CLI（与 UI 共用同一份代码，全部 flag 见 [tools/README.md](../../tools/README.md)）：

```bash
python tools/download_models.py                   # Anima（默认，HF 官方源）
python tools/download_models.py --family krea2    # Krea 2 Raw + 共享 VAE + Qwen3-VL
python tools/download_models.py --family krea2 --variant turbo
python tools/download_models.py --endpoint URL    # 走自建反代
python tools/download_models.py --modelscope      # 走魔搭社区
```

## 流水线：跟着 Stepper 走

打开 <http://127.0.0.1:8765/>，在项目页「+ 新建项目」。下面按八个操作阶段介绍流程（标 ✱ 的可跳过）；**项目侧栏包含数据集与六个版本步骤，最后的测试是全局入口，不是侧栏第八步**：

1. **数据集** — Booru 抓取与文件导入在桌面端左右并列。Booru（先在 Settings 填 Gelbooru / Danbooru 凭据）先估算匹配数量，再确认本批下载数；文件导入可从当前设备选择图片 / zip，或通过 App 文件选择器选择运行服务器已有文件，选择后统一确认导入。图片总数与大小显示在下方原始素材区。
2. **训练集筛选** — 左侧未分配素材、右侧当前训练分组；多选后直接加入目标分组，并可管理训练子文件夹。需要留出评估图片时，在顶部「加入目标」中切换到次级的验证集模式。
3. **预处理** ✱ — 总览（多选 + 一键撤销）+ 去重审核 + 放大（ESRGAN / Real-ESRGAN 多预设）+ 裁剪（手动框选 + 按宽高比预填）+ 涂抹（可选择覆盖原图或绘制训练遮罩，并可运行[自动头部遮罩](auto-head-mask.md)辅助编辑，结果需手动保存）。不需要可直接跳过。
4. **打标** — WD14 / CLTagger / PixAI Tagger / LLM（OpenAI 兼容，含 JoyCaption preset）四选一 + 阈值，GPU EP 自动 fallback。PixAI Tagger v1.0 词表约 3 万、数据截至 2026-05，能识别作品名（copyright 类默认附加，画师 / 元信息 / 分级默认关闭），输入 1008px，建议用 GPU；模型在设置 → 打标 → PixAI Tagger 下载（社区 ONNX 导出，约 1 GB）。顶部填 trigger_word 会注入实际生成的 caption。页面默认跳过所有已有有效内容的 caption（不限人工），缺失或空 Caption 仍会生成，也不会给跳过文件补触发词，请先在标签编辑检查；主动切换为覆盖时会在启动前确认影响范围。空闲时“本次打标计划”展示范围、策略与预计处理量；任务运行后，已提交快照显示为“当前任务”，表单与计划明确切换为可编辑的“下一轮设置”。“当前打标状态”单独展示训练集/验证集覆盖率和上次运行事实。单文件夹 + 跳过因无法预知该文件夹已有 caption 数量，会显示“启动后扫描”；0 张任务仍可启动并由 worker 作为成功的 no-op 结束。
5. **标签编辑** — 以当前文件夹作为批量选择与标签分布的统一作用域；支持批量加 / 删 / 替换、单图修正、可拖拽三栏与还原点。清空标签后统一保存为空，不删除 Caption 文件；没有有效内容时显示“未打标”，但图片仍以空文本参与训练。JSON 中未编辑的描述与 trigger 会保留，若仍有有效文本则保持已打标；打标覆盖率不阻止打标/编辑阶段推进。编辑期间收到外部 caption 更新时会保留本地修改，必须明确选择“保存并刷新”或“放弃并刷新”；后端未实际写入的图片继续显示为待保存。
6. **正则集** ✱ — 默认使用**AI 先验生成**（无 LoRA 直接用底模出图），也可切换到更快的 **Booru 反向搜**；本次生成计划只在右侧呈现一次，全量重建会在删除现有图片、caption、元数据和删除记录前再次确认。任务运行时，当前任务与可继续编辑的“下一轮设置”明确分开；生成后可按文件夹检查、批量删图或自动去重。mirror / flat 结构、WD14 / CLTagger 和分辨率聚类仍保持可选。
7. **训练** — 选 preset 复制进 version 私有 config，改参数（debounce 600ms 自动落盘，无需点保存）；离开页面、切换版本、入队或另存/套用/新建预设前会等待最新草稿保存，这些操作期间暂时禁用编辑。保存失败会留在当前页并保留草稿，请在局部错误提示中重试保存，再重新执行原操作；刷新或关闭浏览器仍会提示未保存修改。预设仅是模板，后续编辑不会修改预设池。配置工具栏集中提供预设、另存为预设与简单/高级切换。右侧预览可收起并记住状态：数据视图较窄，YAML 视图加宽。独立摘要仅显示底模、LoRA 类型、文件名前缀、epochs 和预计步数；「数据分布 / YAML 预览」Tab 分别用于查看数据组成与步数推导，或精确查看完整配置；步数估算不是运行时长预测。页面 header 保留保存状态、**定时训练**与**开始训练**。入队成功会冻结训练配置快照并打开任务详情，后续配置参数编辑不影响已提交配置；图片、caption、正则集不随快照冻结，任务排队或运行时不要改同版本素材。数据对照先复制版本；同版本仍有活动任务时可以编辑下一轮配置，但不能重复提交。**模型族**默认 Anima；下拉切到 Krea 2 会弹确认框逐项列出将重算的权重路径与族默认值，确认后整个版本按 Krea 2 训练（详见 [training-tips → Krea 2 训练](training-tips.md#krea-2-训练)）。
8. **全局测试** — 离开项目流程，进入侧栏全局「测试」做单图 / XY 矩阵 / 推理 daemon 评估。

训练完成后，核对有效更新步数与目标步数，并检查NaN/Inf、跳步和采样失败；done不等于模型质量通过。固定训练、采样、验证划分seed并保留配置快照有助于比较，但复现还需当时数据、模型与环境，不能保证跨硬件逐位一致。

「队列」页查看任务，进**任务详情**看日志 / 监控 / 输出（含一键全量 zip 下载）。若详情加载失败，可在错误提示中点**重新加载**，只重新读取当前任务，不会重新运行任务；刷新失败时已显示的详情会保留。数据任务列表加载失败时也可在错误提示中重新加载；刷新失败保留已有任务行，不会将失败显示为“暂无数据任务”。GPU 队列默认只看训练任务，可展开筛选切换类型；进行中/待办与历史分别报告读取错误，可只重新加载失败的部分。空态说明当前任务类型或筛选范围。任务的“结束”时间不代表成功，等待状态不显示推算排位；无有效步数时显示未知进度。时间按界面语言显示，列表省略文本可悬停查看，详情参数保留全文。任务行的详情入口支持键盘访问和在新标签页打开，行内操作按钮独立执行；删除记录和应用快照确认框支持 Tab / Shift+Tab、Esc 返回及焦点恢复，提交期间禁止关闭或重复提交。

设置页和打标页打开同一个 LLM 预设编辑器。打开后焦点进入编辑器，Tab / Shift+Tab 在其中循环；Escape 与“完成”或关闭按钮一样退出，并触发当前字段原有的失焦提交，不会撤销即时保存的修改。删除或恢复内置预设在同一弹窗内确认；取消或 Escape 返回编辑内容与原操作位置，不关闭后面的设置抽屉。确认请求执行期间不能重复提交；失败时可在当前确认视图重试或返回编辑。删除后若原“编辑”入口已消失，焦点回到仍打开的设置抽屉。

全屏图片预览打开后，焦点进入预览画面；可用方向键浏览，Tab / Shift+Tab 在预览画面与关闭、缩放、导航控件间循环，Escape 关闭后返回原入口。聚焦按钮时，Enter / Space 只执行该按钮的动作，不会同时加入或移除图片；筛选页的加入 / 移除快捷键仅在预览画面获得焦点时生效，长按不会重复提交。预览打开期间，Ctrl / Cmd+K 不会另开全局搜索。

预处理总览的「处理后数据集 / 已删除」视图支持方向键和 Home/End 切换，切换时清空当前选择。图片区域独立滚动，顶部选择与撤销操作保持可见；「全选」在处理后数据集视图只选已处理图片。若数据集加载失败，可点击「重试」；刷新失败时保留已显示图片，不会把错误显示为空数据集。

预处理「放大」页的分辨率筛选支持方向键和 Home/End，切换筛选会清空图片选择。目标分辨率选「自定义」后，可在独立的边长输入框中填写 256–4096 像素；选「关闭」则保留直接 4× 输出模式。选择带分辨率前缀的文件夹时，目标分辨率继续自动跟随该文件夹。

## 测试 LoRA + 用到 ComfyUI

训完后侧栏 **测试**：跑单图 / XY 矩阵 / 推理 daemon 评测 LoRA，prompt 可从训练集直接拉，不用切 ComfyUI 反复测。LoRA 分区的目录抽屉按项目 / 来源分层浏览项目 checkpoint、Studio 默认目录和自定义目录；项目 / 来源层支持按最近活跃、创建时间或名称排序以及来源筛选，进入目录后支持按最新修改或名称排序，项目版本过滤位于搜索与排序的右侧；额外目录在 **设置 → 测试** 管理。XY 矩阵的 X / Y 轴集中在右侧编辑抽屉，可选择 checkpoint 或 LoRA 强度轴并拖拽调整值顺序。提示词分区的 **从画廊选取** 还能按来源、多选分级、时间范围和 tag 浏览 Danbooru / Gelbooru；tag 搜索复用正向提示词的自动补全（选中后自动转成 Booru 下划线格式），分级选项在收起菜单后统一生效，时间范围则收纳在带红点状态提示的按钮中。筛选条件与浏览页会保存在当前浏览器，也可直接输入页码跳转。选中一张图后可用全局 WD14、CLTagger 或 LLM 设置打标，结果会直接替换“训练集提示词”；打开“自动打标”后，点击生成会先为当前所选图片打标并使用新提示词提交，手动打标本身不会触发生图。画廊抽屉会在提示词、LoRA、参数分页之间保持打开，直到手动收起或打开另一个抽屉。使用前请先在设置页配置对应 Booru 凭据与打标器；远程缩略图由 Studio 限流代理并按图片 ID 缓存，不会自动导入训练集。

开启 **设置 → 测试 → 保存测试图片** 后，新落盘的单图与 XY cell PNG 会携带
A1111 / Civitai 兼容 metadata，包括实际 prompt、采样参数、底模、VAE、LoRA
权重与资源 SHA256。XY 合成图包含多组参数，因此只保留 Studio 的结构化参数；
完整的外部兼容 metadata 写在每个 cell 原图中。

输出的 LoRA 权重已经是 `lora_unet_*` 格式，**直接拖进 ComfyUI 即可**，不需要任何转换。

## 进一步

- 训练参数 / 显存配置 / 算法选项 → [training-tips.md](training-tips.md)
- 标签格式与最佳实践 → [tagging-guide.md](tagging-guide.md)
- 各优化器起步参数 → [optimizers.md](optimizers.md)
