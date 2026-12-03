import type { TFunction } from 'i18next'
import { controlClassName } from '../../../components/FormControl'
import {
  DEFAULT_WD14_MODELS,
  type LLMPreset,
  type Secrets,
  type WandBPreset,
} from '../../../api/client'

export const MASK = '***'

/** WandB 预设默认值（与后端 WandBPresetConfig 默认一致），新建/导入预设的底板。 */
export const DEFAULT_WANDB_PRESET: WandBPreset = {
  id: 'default',
  label: 'Default',
  api_key: '',
  project: 'AnimaLoraStudio',
  entity: '',
  base_url: '',
  mode: 'online',
  log_samples: true,
  sample_max_side: 512,
  sample_every_n_steps: 0,
  upload_model: false,
  upload_model_policy: 'last',
  upload_state_manual: false,
  upload_state_manual_policy: 'last',
  upload_state_auto: false,
  upload_state_auto_policy: 'last',
}

export type Section =
  | 'gelbooru'
  | 'danbooru'
  | 'download'
  | 'reg'
  | 'huggingface'
  | 'wandb'
  | 'modelscope'
  | 'eval_metrics'
  | 'llm_tagger'
  | 'wd14'
  | 'cltagger'
  | 'pixai'
  | 'models'
  | 'queue'
  | 'generate'
  | 'proxy'


export type Tab = 'dataset' | 'tagging' | 'preprocess' | 'training' | 'monitor' | 'testing' | 'credentials' | 'appearance' | 'system'

// 外部页面 / 公告深链（app://settings/<id>）跳转到特定 section 时，用这个反向映射
// 决定要先切到哪个 tab。只列出能从外部链接到的 sections。
export const SECTION_TO_TAB: Record<string, Tab> = {
  'models': 'training',
  'krea2-models': 'training',
  'moss-models': 'training',
  'eval-metrics': 'monitor',
  'version': 'system',
  'service': 'system',
  // 打标页「修 GPU 加速」按钮深链;环境类 section 全在系统 tab
  'onnxruntime': 'system',
}

export const TAB_LIST: { id: Tab; labelKey: string }[] = [
  { id: 'credentials', labelKey: 'settings.tabCredentials' },
  { id: 'dataset', labelKey: 'settings.tabDataset' },
  { id: 'preprocess', labelKey: 'settings.tabPreprocess' },
  { id: 'tagging', labelKey: 'settings.tabTagging' },
  { id: 'training', labelKey: 'settings.tabTraining' },
  { id: 'monitor', labelKey: 'settings.tabMonitor' },
  { id: 'testing', labelKey: 'settings.tabGenerate' },
  { id: 'appearance', labelKey: 'settings.tabAppearance' },
  { id: 'system', labelKey: 'settings.tabSystem' },
]

// 每个 tab 的 section index — 用于右侧 sticky 导航。id 与各 section 的 DOM id
// 对应；label 在导航里直接显示。修改 section 顺序时记得同步这里。
export const TAB_SECTIONS: Record<Tab, { id: string; labelKey: string }[]> = {
  dataset: [
    { id: 'download-global', labelKey: 'settings.downloadGlobal' },
    { id: 'reg', labelKey: 'settings.reg.sectionTitle' },
    { id: 'proxy', labelKey: 'settings.proxy.sectionTitle' },
  ],
  preprocess: [
    { id: 'upscalers', labelKey: 'settings.upscalers' },
    { id: 'head-detector', labelKey: 'settings.headDetectorTitle' },
  ],
  tagging: [
    { id: 'llm-tagger', labelKey: 'settings.llmTagger' },
    { id: 'wd14', labelKey: 'settings.wd14' },
    { id: 'cltagger', labelKey: 'settings.clTagger' },
    { id: 'pixai', labelKey: 'settings.pixai.sectionTitle' },
    { id: 'tag-dictionary', labelKey: 'settings.tagDictionary.title' },
  ],
  training: [
    { id: 'queue', labelKey: 'settings.queueSchedule' },
    { id: 'training-params', labelKey: 'settings.trainingParams' },
    { id: 'models', labelKey: 'settings.animaModels' },
    { id: 'krea2-models', labelKey: 'settings.krea2Models' },
    { id: 'moss-models', labelKey: 'settings.mossModels' },
  ],
  monitor: [
    { id: 'eval-metrics', labelKey: 'settings.evalMetrics' },
    { id: 'wandb', labelKey: 'settings.wandb' },
  ],
  testing: [
    { id: 'idle-timeout', labelKey: 'settings.idleTimeout.title' },
    { id: 'preview', labelKey: 'settings.intermediatePreview' },
    { id: 'save-test-images', labelKey: 'settings.saveTestImages.title' },
    { id: 'lora-sources', labelKey: 'settings.loraSources.title' },
  ],
  credentials: [
    { id: 'cred-huggingface', labelKey: 'settings.credHuggingface' },
    { id: 'cred-modelscope', labelKey: 'settings.credModelscope' },
    { id: 'cred-gelbooru', labelKey: 'settings.gelbooru' },
    { id: 'cred-danbooru', labelKey: 'settings.danbooru' },
  ],
  appearance: [
    { id: 'display', labelKey: 'settings.display' },
  ],
  system: [
    { id: 'version', labelKey: 'settings.version' },
    { id: 'gpu', labelKey: 'settings.gpuSection' },
    { id: 'storage', labelKey: 'settings.storage.sectionTitle' },
    { id: 'logs', labelKey: 'settings.logs.sectionTitle' },
    { id: 'service', labelKey: 'settings.service' },
  ],
}

export const TAB_STORAGE_KEY = 'studio.settings.activeTab'

// fallback 预设：仅在 GET /api/secrets 失败时充当占位，真实 prompt 由后端 builtin
// json 文件提供。命中此 fallback 然后 PUT 回去不会破坏 builtin（后端 validator
// 会再补全 builtin defaults）。
export function _makeFallbackPreset(id: string, label: string, output_format: 'json' | 'text', extra: Partial<LLMPreset> = {}): LLMPreset {
  return {
    id,
    label,
    builtin: true,
    base_url: '',
    api_key: '',
    model: '',
    model_ids: [],
    endpoint: 'chat_completions',
    messages: [
      { type: 'text', role: 'system', content: '' },
      { type: 'image', role: 'user', content: '' },
    ],
    output_format,
    assist_tagger: '',
    temperature: 0.2,
    max_tokens: 700,
    max_side: 1280,
    jpeg_quality: 85,
    max_image_mb: 5,
    timeout: 60,
    max_retries: 3,
    concurrency: 1,
    requests_per_second: 0,
    max_requests_per_minute: 0,
    ...extra,
  }
}

export const DEFAULT_LLM_PRESETS: LLMPreset[] = [
  _makeFallbackPreset('style_json', '画风 LoRA JSON', 'json'),
  _makeFallbackPreset('general_json', '通用 LoRA JSON', 'json'),
  _makeFallbackPreset('txt_tags', 'TXT 标签列表', 'json'),
  _makeFallbackPreset('joycaption', 'JoyCaption（vLLM 本地）', 'text', {
    base_url: 'http://localhost:8000/v1',
    model: 'fancyfeast/llama-joycaption-beta-one-hf-llava',
    temperature: 0.6,
    max_tokens: 300,
  }),
]

export function getStoredTab(): Tab {
  try {
    const v = localStorage.getItem(TAB_STORAGE_KEY)
    if (
      v === 'dataset' || v === 'tagging' || v === 'preprocess' || v === 'training'
      || v === 'monitor' || v === 'testing' || v === 'credentials'
      || v === 'appearance' || v === 'system'
    ) return v
  } catch {
    /* ignore localStorage errors */
  }
  return 'dataset'
}

export const EMPTY: Secrets = {
  gelbooru: { user_id: '', api_key: '' },
  danbooru: { username: '', api_key: '', account_type: 'free' },
  download: {
    exclude_tags: [],
    parallel_workers: 4,
    api_rate_per_sec: 2,
    cdn_rate_per_sec: 5,
    save_tags: false,
    convert_to_png: true,
    remove_alpha_channel: true,
  },
  reg: { default_excluded_tags: [] },
  huggingface: { token: '', endpoint: '' },
  wandb: {
    enabled: false,
    current_preset: 'default',
    presets: [DEFAULT_WANDB_PRESET],
  },
  modelscope: { token: '' },
  eval_metrics: {
    clip_model_name: 'openai/clip-vit-base-patch32',
    dino_model_name: 'facebook/dinov2-small',
    ccip_model_name: 'ccip-caformer-24-randaug-pruned',
    enabled_metrics: ['clip_t', 'clip_i', 'dino_i'],
    eval_baseline_enabled: true,
  },
  download_source: 'huggingface',
  download_sources: {},
  llm_tagger: {
    current_preset: 'style_json',
    presets: [...DEFAULT_LLM_PRESETS],
  },
  wd14: {
    model_id: 'SmilingWolf/wd-eva02-large-tagger-v3',
    model_ids: [...DEFAULT_WD14_MODELS],
    threshold_general: 0.35,
    threshold_character: 0.85,
    blacklist_tags: [],
    batch_size: 8,
  },
  cltagger: {
    model_id: 'cella110n/cl_tagger',
    model_path: 'cl_tagger_1_02/model.onnx',
    tag_mapping_path: 'cl_tagger_1_02/tag_mapping.json',
    threshold_general: 0.35,
    threshold_character: 0.6,
    add_copyright_tag: true,
    add_artist_tag: false,
    add_meta_tag: false,
    add_model_tag: false,
    add_rating_tag: false,
    add_quality_tag: false,
    blacklist_tags: [],
    batch_size: 8,
  },
  pixai: {
    model_id: 'nocturna/pixai-tagger-v1.0-onnx',
    threshold_general: 0.17,
    threshold_character: 0.27,
    threshold_copyright: 0.24,
    threshold_style: 0.15,
    threshold_meta: 0.17,
    threshold_rating: 0.41,
    add_copyright_tag: true,
    add_style_tag: false,
    add_meta_tag: false,
    add_rating_tag: false,
    blacklist_tags: [],
    batch_size: 4,
  },
  models: { root: null, selected: { anima: '1.0', krea2: 'raw', moss: 'base_int8' }, selected_anima: '1.0', custom_anima_paths: [], selected_upscaler: '4x-AnimeSharp', selected_head_detector: 'builtin', auto_sync_paths: true },
  queue: { light_tasks_during_train: true },
  generate: { preview_every_n_steps: 3, attention_backend: 'auto', vae_precision: 'bf16', lora_merge_precision: 'fp32', idle_timeout_minutes: 10, save_test_images: false, vram_policy: 'auto', ram_guard: false, blocks_to_swap: 0, task_timeout_minutes: 0, lora_catalog_dirs: [] },
  training: { ram_guard: false },
  system: { update_channel: 'stable', show_dev_channel: false, gpu_index: null, log_debug_default: false },
  proxy: {
    enabled: false,
    http_proxy: '',
    https_proxy: '',
    no_proxy: '',
  },
  tag_dictionary: { show_translation: null, autocomplete: null },
}

/** 兼容设置页尚未逐项迁移的原生控件；视觉契约由 FormControl 统一提供。 */
export const textInputClass = controlClassName({ size: 'sm', surface: 'sunken' })

export const MODEL_DESCRIPTION_KEYS: Record<string, string> = {
  anima_main: 'settings.modelDescriptions.animaMain',
  anima_vae: 'settings.modelDescriptions.animaVae',
  qwen3: 'settings.modelDescriptions.qwen3',
  t5_tokenizer: 'settings.modelDescriptions.t5Tokenizer',
  krea2_main: 'settings.modelDescriptions.krea2Main',
  krea2_text_encoder: 'settings.modelDescriptions.krea2TextEncoder',
  krea2_text_encoder_fp8: 'settings.modelDescriptions.krea2TextEncoderFp8',
  moss_main: 'settings.modelDescriptions.mossMain',
  moss_text_encoder_int8: 'settings.modelDescriptions.mossTextEncoderInt8',
  moss_text_encoder_bf16: 'settings.modelDescriptions.mossTextEncoderBf16',
  moss_vae: 'settings.modelDescriptions.mossVae',
  wd14: 'settings.modelDescriptions.wd14',
  cltagger: 'settings.modelDescriptions.cltagger',
  pixai: 'settings.modelDescriptions.pixai',
}

/** PixAI 六类阈值（顺序 = 模型输出 tags_split 顺序）。设置页 / 打标页共用。 */
export const PIXAI_THRESHOLD_FIELDS = [
  { key: 'threshold_general', labelKey: 'settings.fieldThresholdGeneral' },
  { key: 'threshold_character', labelKey: 'settings.fieldThresholdCharacter' },
  { key: 'threshold_copyright', labelKey: 'settings.pixai.thresholdCopyright' },
  { key: 'threshold_style', labelKey: 'settings.pixai.thresholdStyle' },
  { key: 'threshold_meta', labelKey: 'settings.pixai.thresholdMeta' },
  { key: 'threshold_rating', labelKey: 'settings.pixai.thresholdRating' },
] as const

export type PixAIThresholdKey = (typeof PIXAI_THRESHOLD_FIELDS)[number]['key']

export const UPSCALER_DESCRIPTION_KEYS: Record<string, string> = {
  '4x-AnimeSharp': 'settings.upscalerDescriptions.animeSharp',
  'R-ESRGAN_4x+Anime6B': 'settings.upscalerDescriptions.realEsrganAnime6B',
  '4x_foolhardy_Remacri': 'settings.upscalerDescriptions.remacri',
  'ESRGAN_4x': 'settings.upscalerDescriptions.esrgan4x',
}

export function translatedCatalogText(keys: Record<string, string>, id: string, fallback: string | undefined, t: TFunction): string {
  const key = keys[id]
  return key ? t(key, { defaultValue: fallback ?? '' }) : (fallback ?? '')
}

// ── Models Section ─────────────────────────────────────────────────────────

export { fmtBytes } from '../../../lib/formatBytes'
