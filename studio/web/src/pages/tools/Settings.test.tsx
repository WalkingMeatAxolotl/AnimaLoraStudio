import { render, screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { MemoryRouter } from 'react-router-dom'
import { DialogProvider } from '../../components/Dialog'
import { ToastProvider } from '../../components/Toast'
import { AnnouncementsProvider } from '../../lib/Announcements'
import { SettingsDataProvider } from '../../lib/SettingsData'
import { SettingsDrawerProvider, useSettingsDrawer } from '../../lib/SettingsDrawer'
import SettingsPage from './Settings'

const initialServerState = {
  gelbooru: {
    user_id: 'alice',
    api_key: '***', // 已保存，掩码
  },
  danbooru: { username: '', api_key: '', account_type: 'free' },
  download: {
    exclude_tags: [],
    parallel_workers: 4,
    api_rate_per_sec: 2,
    cdn_rate_per_sec: 5,
    save_tags: false,
    convert_to_png: true,
    remove_alpha_channel: false,
  },
  reg: { default_excluded_tags: [] },
  huggingface: { token: '', endpoint: '' },
  wandb: {
    enabled: false,
    current_preset: 'default',
    presets: [
      {
        id: 'default',
        label: 'Default',
        api_key: '',
        project: 'AnimaLoraStudio',
        entity: '',
        base_url: '',
        mode: 'online',
        log_samples: true,
        sample_max_side: 1216,
        sample_every_n_steps: 0,
        upload_model: false,
        upload_model_policy: 'last',
        upload_state_manual: false,
        upload_state_manual_policy: 'last',
        upload_state_auto: false,
        upload_state_auto_policy: 'last',
      },
    ],
  },
  llm_tagger: {
    current_preset: 'style_json',
    presets: [
      {
        id: 'style_json',
        label: '画风 LoRA JSON',
        builtin: true,
        etag: 'sha256:style',
        origin: 'builtin',
        credential_ref: '',
        credential_configured: false,
        base_url: '',
        api_key: '',
        model: '',
        model_ids: [],
        endpoint: 'chat_completions',
        messages: [
          {
            type: 'text',
            role: 'system',
            content: 'Return JSON captions for anime style LoRA training.',
          },
          { type: 'image', role: 'user', content: '' },
        ],
        output_format: 'json',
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
      },
      {
        id: 'joycaption',
        label: 'JoyCaption（vLLM 本地）',
        builtin: true,
        etag: 'sha256:joy',
        origin: 'builtin',
        credential_ref: '',
        credential_configured: false,
        base_url: 'http://localhost:8000/v1',
        api_key: '',
        model: 'fancyfeast/llama-joycaption-beta-one-hf-llava',
        model_ids: [],
        endpoint: 'chat_completions',
        messages: [
          { type: 'text', role: 'system', content: 'Descriptive Caption' },
          { type: 'image', role: 'user', content: '' },
        ],
        output_format: 'text',
        assist_tagger: '',
        temperature: 0.6,
        max_tokens: 300,
        max_side: 1280,
        jpeg_quality: 85,
        max_image_mb: 5,
        timeout: 60,
        max_retries: 3,
        concurrency: 1,
        requests_per_second: 0,
        max_requests_per_minute: 0,
      },
    ],
  },
  wd14: {
    model_id: 'SmilingWolf/wd-eva02-large-tagger-v3',
    model_ids: [
      'SmilingWolf/wd-eva02-large-tagger-v3',
      'SmilingWolf/wd-vit-tagger-v3',
      'SmilingWolf/wd-vit-large-tagger-v3',
      'SmilingWolf/wd-v1-4-convnext-tagger-v2',
    ],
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
  models: { root: null, selected: { anima: '1.0', krea2: 'raw' }, selected_anima: '1.0', custom_anima_paths: [], selected_upscaler: '4x-AnimeSharp', selected_head_detector: 'builtin', auto_sync_paths: true },
  queue: { light_tasks_during_train: true },
  download_source: 'huggingface',
  modelscope: { token: '' },
  generate: {
    preview_every_n_steps: 0,
    attention_backend: 'sdpa',
    vae_precision: 'bf16',
    lora_merge_precision: 'fp32',
    lora_catalog_dirs: ['D:/ComfyUI/models/loras'],
  },
  system: { update_channel: 'stable', show_dev_channel: false, gpu_index: null },
  proxy: { enabled: false, http_proxy: '', https_proxy: '', no_proxy: '' },
  tag_dictionary: { show_translation: null, autocomplete: null },
}

/** VAE / TE / tokenizer 的候选行（后端 _asset_row 同形：单资产 value = 资产 id，TE value = variant）。 */
function assetRow(downloadId: string, value: string, label: string, opts: { exists?: boolean; isCurrent?: boolean; sizeEstimate?: number } = {}) {
  return {
    kind: 'preset' as const, candidate: null, value, label, description: '',
    download_id: downloadId, download_variant: value, status_key: downloadId,
    exists: opts.exists ?? false, size: 0, files: null, size_estimate: opts.sizeEstimate ?? 0,
    is_current: opts.isCurrent ?? true, removable: false, deletable: true, extra: {},
  }
}

const emptyModelsCatalog = {
  models_root: '/tmp/anima',
  anima_main: {
    id: 'anima_main',
    name: 'Anima 主模型',
    description: 'test',
    repo: 'circlestone-labs/Anima',
    variants: [],
    custom: [],
    selected: '1.0',
    latest: 'preview3-base',
  },
  anima_vae: {
    id: 'anima_vae',
    name: 'VAE',
    description: 'test',
    repo: 'circlestone-labs/Anima',
    target_path: '/tmp/anima/vae/x.safetensors',
    exists: false,
    size: 0,
    mtime: 0,
  },
  qwen3: {
    id: 'qwen3',
    name: 'Qwen3',
    description: 'test',
    repo: 'Qwen/Qwen3-0.6B-Base',
    target_dir: '/tmp/anima/text_encoders',
    files: [],
  },
  t5_tokenizer: {
    id: 't5_tokenizer',
    name: 'T5',
    description: 'test',
    repo: 'google/t5-v1_1-xxl',
    target_dir: '/tmp/anima/t5_tokenizer',
    files: [],
  },
  krea2_main: {
    id: 'krea2_main',
    name: 'Krea 2 主模型',
    description: 'test',
    repo: 'krea/Krea-2-{Raw,Turbo}',
    variants: [
      {
        variant: 'raw', is_latest: true, repo: 'krea/Krea-2-Raw',
        purpose: 'training', size_estimate: 26_300_000_000,
        target_path: '/tmp/anima/diffusion_models/krea2-raw-bf16.safetensors',
        exists: false, size: 0, mtime: 0,
      },
      {
        variant: 'turbo', is_latest: false, repo: 'krea/Krea-2-Turbo',
        purpose: 'inference', size_estimate: 26_300_000_000,
        target_path: '/tmp/anima/diffusion_models/krea2-turbo-bf16.safetensors',
        exists: false, size: 0, mtime: 0,
      },
    ],
    custom: [
      {
        path: '/tmp/models/my-krea2.safetensors', name: 'my-krea2.safetensors',
        exists: true, size: 1024, mtime: 1,
      },
    ],
    selected: 'raw',
    latest: 'raw',
    license: 'Krea 2 Community License',
    license_url: 'https://huggingface.co/krea/Krea-2-Raw/blob/main/LICENSE.pdf',
  },
  krea2_text_encoder: {
    id: 'krea2_text_encoder',
    name: 'Krea 2 · Qwen3-VL-4B-Instruct',
    description: 'test',
    repo: 'Qwen/Qwen3-VL-4B-Instruct',
    target_dir: '/tmp/anima/text_encoders/Qwen_Qwen3-VL-4B-Instruct',
    files: [],
  },
  krea2_text_encoder_fp8: {
    id: 'krea2_text_encoder_fp8',
    name: 'Krea 2 · Qwen3-VL fp8',
    description: 'test',
    repo: 'Comfy-Org/Krea-2',
    target_dir: '/tmp/anima/text_encoders/qwen3vl-4b-fp8',
    files: [],
  },
  wd14: {
    id: 'wd14',
    name: 'WD14',
    description: 'test',
    repo: 'SmilingWolf/*',
    current_model_id: 'SmilingWolf/wd-eva02-large-tagger-v3',
    variants: [],
  },
  cltagger: {
    id: 'cltagger',
    name: 'CLTagger',
    description: 'test',
    repo: 'cella110n/cl_tagger',
    target_dir: '/tmp/anima/cltagger',
    current_model_path: 'cl_tagger_1_02/model.onnx',
    current_tag_mapping_path: 'cl_tagger_1_02/tag_mapping.json',
    variants: [
      {
        label: 'cl_tagger_1_02',
        model_id: 'cella110n/cl_tagger',
        model_path: 'cl_tagger_1_02/model.onnx',
        tag_mapping_path: 'cl_tagger_1_02/tag_mapping.json',
        is_current: true,
        exists: false,
        size: 0,
        files: [],
      },
      {
        label: 'cl_tagger_v2_v2_01a',
        model_id: 'cella110n/cl_tagger_v2',
        model_path: 'v2_01a/model.onnx',
        tag_mapping_path: 'v2_01a/model_vocabulary.json',
        is_current: false,
        exists: false,
        size: 0,
        files: [],
      },
    ],
  },
  head_detector: {
    id: 'head_detector', name: 'Anime Head Detector', description: 'test',
    repo: 'deepghs/anime_head_detection', revision: '06604f',
    target_path: '/tmp/anima/preprocess/head_detector/model.onnx',
    target_dir: '/tmp/anima/preprocess/head_detector', default: 'builtin', current: 'builtin',
    expected_size: 1024, expected_sha256: 'sha', valid: true,
    exists: true, size: 1024, mtime: 1,
  },
  download_source_options: {
    training: { current: 'huggingface', available: ['huggingface', 'modelscope'] },
    wd14: { current: 'huggingface', available: ['huggingface', 'modelscope'] },
    upscaler: { current: 'huggingface', available: ['huggingface', 'modelscope'] },
    head_detector: { current: 'modelscope', available: ['huggingface', 'modelscope'] },
    cltagger: { current: 'huggingface', available: ['huggingface'] },
    pixai: { current: 'huggingface', available: ['huggingface'] },
    taeflux: { current: 'huggingface', available: ['huggingface'] },
  },
  // 统一来源候选行（ModelSourceCard 消费；缺键会渲染 loading 文案）
  model_sources: {
    wd14: [],
    pixai: [],
    cltagger: [
      {
        kind: 'preset', candidate: null,
        value: 'cella110n/cl_tagger|cl_tagger_1_02/model.onnx|cl_tagger_1_02/tag_mapping.json',
        label: 'cl_tagger_1_02', description: '',
        download_id: 'cltagger', download_variant: 'cl_tagger_1_02',
        status_key: 'cltagger:cl_tagger_1_02', exists: false, size: 0,
        files: [], size_estimate: 0, is_current: true,
        removable: false, deletable: true,
        extra: {
          model_id: 'cella110n/cl_tagger',
          model_path: 'cl_tagger_1_02/model.onnx',
          tag_mapping_path: 'cl_tagger_1_02/tag_mapping.json',
        },
      },
      {
        kind: 'preset', candidate: null,
        value: 'cella110n/cl_tagger_v2|v2_01a/model.onnx|v2_01a/model_vocabulary.json',
        label: 'cl_tagger_v2_v2_01a', description: '',
        download_id: 'cltagger', download_variant: 'cl_tagger_v2_v2_01a',
        status_key: 'cltagger:cl_tagger_v2_v2_01a', exists: false, size: 0,
        files: [], size_estimate: 0, is_current: false,
        removable: false, deletable: true,
        extra: {
          model_id: 'cella110n/cl_tagger_v2',
          model_path: 'v2_01a/model.onnx',
          tag_mapping_path: 'v2_01a/model_vocabulary.json',
        },
      },
    ],
    eval_clip: [],
    eval_dino: [],
    eval_ccip: [],
    upscaler: [],
    head_detector: [
      {
        kind: 'preset', candidate: null, value: 'builtin', label: 'Anime Head Detector',
        description: 'pinned', download_id: 'head_detector', download_variant: null,
        status_key: 'head_detector', exists: true, size: 1024, files: null,
        size_estimate: 1024, is_current: true, removable: false, deletable: true, extra: {},
      },
      {
        kind: 'local', candidate: { kind: 'local', path: '/tmp/custom.onnx' },
        value: '/tmp/custom.onnx', label: 'custom.onnx', description: '',
        download_id: null, download_variant: null, status_key: null, exists: true,
        size: 512, files: null, size_estimate: 0, is_current: false,
        removable: true, deletable: false, extra: {},
      },
    ],
    anima: [],
    anima_vae: [assetRow('anima_vae', 'anima_vae', 'qwen_image_vae')],
    qwen3: [assetRow('qwen3', 'qwen3', 'Qwen3-0.6B-Base')],
    t5_tokenizer: [assetRow('t5_tokenizer', 't5_tokenizer', 't5-v1_1-xxl')],
    krea2_te: [
      assetRow('krea2_text_encoder', 'bf16', 'bf16'),
      assetRow('krea2_text_encoder_fp8', 'fp8', 'fp8', { isCurrent: false }),
    ],
    krea2: [
      {
        kind: 'preset', candidate: null, value: 'raw', label: 'raw',
        description: '', download_id: 'krea2_main', download_variant: 'raw',
        status_key: 'krea2_main:raw', exists: true, size: 1024, files: null,
        size_estimate: 0, is_current: true, removable: false, deletable: true,
        extra: { purpose: 'training' },
      },
      {
        kind: 'preset', candidate: null, value: 'turbo', label: 'turbo',
        description: '', download_id: 'krea2_main', download_variant: 'turbo',
        status_key: 'krea2_main:turbo', exists: true, size: 1024, files: null,
        size_estimate: 0, is_current: false, removable: false, deletable: true,
        extra: { purpose: 'inference' },
      },
      {
        kind: 'local',
        candidate: { kind: 'local', path: '/tmp/models/my-krea2.safetensors' },
        value: '/tmp/models/my-krea2.safetensors', label: 'my-krea2.safetensors',
        description: '', download_id: null, download_variant: null,
        status_key: null, exists: true, size: 1024, files: null,
        size_estimate: 0, is_current: false, removable: true, deletable: false,
        extra: {},
      },
    ],
  },
  downloads: {},
}

const fetchMock = vi.fn()

beforeEach(() => {
  vi.stubGlobal('fetch', fetchMock)
  fetchMock.mockReset()
  fetchMock.mockImplementation((url: string, init?: RequestInit) => {
    if (init?.method === 'POST' && String(url).includes('/models/refresh')) {
      return Promise.resolve(new Response(JSON.stringify({
        items: ['model-a'], preset_id: 'joycaption', preset_etag: 'sha256:joy',
      }), { status: 200 }))
    }
    if (init?.method === 'PUT' && String(url).includes('/api/llm-tagger/presets/default')) {
      return Promise.resolve(
        new Response(JSON.stringify({ default_preset_id: JSON.parse(String(init.body)).id }), { status: 200 })
      )
    }
    if (init?.method === 'PATCH') {
      const body = JSON.parse(String(init.body)) as Record<
        string,
        Record<string, unknown>
      >
      const merged = JSON.parse(JSON.stringify(initialServerState))
      for (const k of Object.keys(body)) {
        Object.assign(merged[k], body[k])
      }
      return Promise.resolve(
        new Response(JSON.stringify(merged), { status: 200 })
      )
    }
    if (typeof url === 'string' && url.includes('/api/announcements')) {
      return Promise.resolve(new Response(JSON.stringify({ posts: [] }), { status: 200 }))
    }
    if (typeof url === 'string' && url.includes('/api/env/summary')) {
      return Promise.resolve(new Response(JSON.stringify({
        python_version: '3.13.2', platform: 'win_amd64',
        driver_version: '581.42', driver_cuda_version: '13.0',
        cuda_version: '12.8',
      }), { status: 200 }))
    }
    if (typeof url === 'string' && url.includes('/api/models/catalog')) {
      return Promise.resolve(
        new Response(JSON.stringify(emptyModelsCatalog), { status: 200 })
      )
    }
    if (typeof url === 'string' && url.includes('/api/torch/status')) {
      return Promise.resolve(new Response(JSON.stringify({
        installed: true,
        version: '2.7.0+cu128',
        cuda_build: 'cu128',
        cuda_available: true,
        device_name: 'Test GPU',
        cuda_detect: { available: true, driver_version: '555.0', gpu_name: 'Test GPU' },
        recommended_cu_tag: 'cu128',
        is_cpu_with_gpu: false,
        is_cuda_build_unavailable: false,
      }), { status: 200 }))
    }
    if (typeof url === 'string' && url.includes('/api/flash-attention/status')) {
      return Promise.resolve(new Response(JSON.stringify({
        installed: false,
        version: null,
        env: {
          python_tag: 'cp313', cuda_tag: 'cu128', cuda_ver: '12.8',
          driver_cuda_ver: '12.8', torch_tag: 'torch2.7', torch_ver: '2.7.0',
          torch_cuda_build: 'cu128', platform: 'win_amd64',
        },
        candidates: [],
        fetch_error: null,
      }), { status: 200 }))
    }
    if (typeof url === 'string' && url.includes('/api/xformers/status')) {
      return Promise.resolve(new Response(JSON.stringify({
        installed: false, version: null,
      }), { status: 200 }))
    }
    if (typeof url === 'string' && url.includes('/api/triton/status')) {
      return Promise.resolve(new Response(JSON.stringify({
        state: 'not_installed', installed: false, available: false,
        installed_packages: {}, package: 'triton-windows', version: null,
        expected_package: 'triton-windows', expected_version: '3.8.0.post28',
        compatible: false, reason: 'torch_unsupported', restart_required: false,
        environment: {
          platform: 'windows_x86_64', python_version: '3.13.0',
          torch_version: '2.7.0+cu128', torch_cuda_version: '12.8',
          torch_cuda_available: true, supported: false, reason: 'torch_unsupported',
          expected_package: 'triton-windows', expected_version: '3.8.0.post28',
        },
      }), { status: 200 }))
    }
    if (typeof url === 'string' && url.includes('/api/wd14/runtime')) {
      return Promise.resolve(
        new Response(
          JSON.stringify({
            installed: 'onnxruntime',
            version: '1.18.0',
            providers: ['CPUExecutionProvider'],
            cuda_available: false,
            cuda_detect: { available: false, driver_version: null, gpu_name: null },
          }),
          { status: 200 }
        )
      )
    }
    return Promise.resolve(
      new Response(JSON.stringify(initialServerState), { status: 200 })
    )
  })
})

afterEach(() => {
  vi.unstubAllGlobals()
})

function DrawerTestControls() {
  const drawer = useSettingsDrawer()
  return (
    <>
      <button type="button" onClick={() => drawer.open({ section: 'models' })}>Open model settings</button>
      <button type="button" onClick={() => drawer.setReady(true)}>Finish drawer motion</button>
    </>
  )
}

function renderPage({ withDrawerControls = false } = {}) {
  return render(
    <MemoryRouter>
      <ToastProvider>
        <DialogProvider>
          <AnnouncementsProvider>
            <SettingsDataProvider>
              <SettingsDrawerProvider>
                {withDrawerControls && <DrawerTestControls />}
                <SettingsPage />
              </SettingsDrawerProvider>
            </SettingsDataProvider>
          </AnnouncementsProvider>
        </DialogProvider>
      </ToastProvider>
    </MemoryRouter>
  )
}

describe('SettingsPage (PP0)', () => {
  it('gives head detectors the same source, candidate, selection, and add actions as upscalers', async () => {
    const user = userEvent.setup()
    renderPage()
    await user.click(await screen.findByRole('button', { name: '预处理' }))

    const heading = await screen.findByRole('heading', { name: '头部检测器（自动遮罩）' })
    const section = heading.closest('section')!
    expect(within(section).getByLabelText('下载源')).toHaveValue('modelscope')
    expect(within(section).getByText('Anime Head Detector')).toBeInTheDocument()
    expect(within(section).getByText('custom.onnx')).toBeInTheDocument()
    const addDownload = within(section).getByRole('button', { name: /添加下载/ })
    expect(addDownload).toBeInTheDocument()
    expect(within(section).getByRole('button', { name: /添加本地文件/ })).toBeInTheDocument()
    await user.click(addDownload)
    expect(within(section).getByPlaceholderText('anime-head-v2.onnx')).toBeInTheDocument()

    await user.click(within(section).getAllByRole('radio')[1])
    await waitFor(() => expect(fetchMock.mock.calls.some(([url, init]) =>
      String(url).includes('/api/head-detectors/select')
      && init?.method === 'POST'
      && JSON.parse(String(init.body)).identity === '/tmp/custom.onnx')).toBe(true))
  })

  it('waits for drawer readiness before positioning a deep-linked section', async () => {
    const user = userEvent.setup()
    renderPage({ withDrawerControls: true })
    const scrollContainer = screen.getByTestId('settings-scroll-container')
    const scrollTo = vi.fn()
    scrollContainer.scrollTo = scrollTo

    await user.click(screen.getByRole('button', { name: 'Open model settings' }))
    expect(scrollTo).not.toHaveBeenCalled()

    await user.click(screen.getByRole('button', { name: 'Finish drawer motion' }))
    await waitFor(() => expect(scrollTo).toHaveBeenCalledWith({ top: expect.any(Number), behavior: 'auto' }))
    expect(screen.getByRole('button', { name: '训练' })).toHaveClass('border-accent')

    await user.click(screen.getByRole('button', { name: '测试' }))
    expect(screen.getByRole('button', { name: '测试' })).toHaveClass('border-accent')
    expect(screen.getByRole('button', { name: '训练' })).not.toHaveClass('border-accent')
  })

  it('测试页底部管理非项目 LoRA 来源：默认目录无移除按钮，额外目录即时保存', async () => {
    const user = userEvent.setup()
    renderPage()
    await user.click(await screen.findByRole('button', { name: '测试' }))

    expect(await screen.findByRole('heading', { name: '非项目 LoRA 来源' })).toBeInTheDocument()
    const sectionHeadings = screen.getAllByRole('heading', { level: 2 })
    expect(sectionHeadings[sectionHeadings.length - 1]).toHaveTextContent('非项目 LoRA 来源')
    expect(screen.getByText('/tmp/anima/loras')).toBeInTheDocument()
    expect(screen.queryByRole('button', { name: /移除 \/tmp\/anima\/loras/ })).not.toBeInTheDocument()
    expect(screen.getByText('D:/ComfyUI/models/loras')).toBeInTheDocument()
    await user.click(screen.getByRole('button', { name: /移除 D:\/ComfyUI\/models\/loras/ }))

    await waitFor(() => {
      const putCall = fetchMock.mock.calls.find(([url, init]) => {
        if (init?.method !== 'PATCH' || !String(url).includes('/api/settings')) return false
        try {
          return JSON.stringify(JSON.parse(String(init.body)).generate?.lora_catalog_dirs) === '[]'
        } catch { return false }
      })
      expect(putCall).toBeDefined()
    })
  })

  it('hydrates from /api/settings and shows masked sensitive fields as placeholder', async () => {
    const user = userEvent.setup()
    renderPage()
    // gelbooru 凭证已挪到「密钥」tab
    await user.click(await screen.findByRole('button', { name: '密钥' }))
    await waitFor(() =>
      expect(screen.getByDisplayValue('alice')).toBeInTheDocument()
    )
    // api_key 是 password input，placeholder 提示「已保存」
    const placeholder = screen.getByPlaceholderText(/已保存/)
    expect(placeholder).toBeInTheDocument()
    expect((placeholder as HTMLInputElement).value).toBe('')
  })

  it('PATCH /api/settings only sends the changed leaves', async () => {
    const user = userEvent.setup()
    renderPage()
    await user.click(await screen.findByRole('button', { name: '密钥' }))
    const userInput = await screen.findByDisplayValue('alice')
    await user.clear(userInput)
    await user.type(userInput, 'bob')
    // instant-apply：文本框失焦即提交，无显式保存按钮
    await user.tab()

    await waitFor(() => {
      const putCall = fetchMock.mock.calls.find(
        ([, init]) => init?.method === 'PATCH'
      )
      expect(putCall).toBeDefined()
      const body = JSON.parse(String(putCall![1].body))
      // 只有 user_id 被改动；api_key 仍是 *** ⇒ 不应该出现在 body 里
      expect(body).toEqual({ gelbooru: { user_id: 'bob' } })
    })
  })

  it('multi-GPU: compute GPU picker preselects the active card and saves system.gpu_index', async () => {
    // #491：NVML 序 0=2080、1=3070，torch 实际在 3070（active）
    const base = fetchMock.getMockImplementation()!
    fetchMock.mockImplementation((url: string, init?: RequestInit) => {
      if (typeof url === 'string' && url.includes('/api/system/stats')) {
        return Promise.resolve(new Response(JSON.stringify({
          cpu_pct: 1, ram_used_gb: 1, ram_total_gb: 2,
          gpu: [
            { index: 0, name: 'RTX 2080', util_pct: 0, vram_used_gb: 1, vram_total_gb: 8, temp_c: 50, active: false },
            { index: 1, name: 'RTX 3070', util_pct: 0, vram_used_gb: 0.2, vram_total_gb: 16, temp_c: 40, active: true },
          ],
        }), { status: 200 }))
      }
      return base(url, init)
    })
    const user = userEvent.setup()
    renderPage()
    await user.click(await screen.findByRole('button', { name: '系统' }))

    const label = await screen.findByText('显卡', { selector: 'label' })
    // 显卡行是自定义 flex 行（不是 SettingsField 的 grid）：取 label 的直接父级，
    // 否则 closest('.grid') 会爬到整个系统 tab 的栅格，里面还有别的下拉（日志 section）
    const row = label.parentElement as HTMLElement
    const select = within(row).getByRole('combobox') as HTMLSelectElement
    // 未显式设置时预选 torch 实际在用的卡（active），不是盲选第一张
    expect(select.value).toBe('1')

    await user.selectOptions(select, '0')
    await waitFor(() => {
      const putCall = fetchMock.mock.calls.find(([u, i]) => {
        if (i?.method !== 'PATCH' || !String(u).includes('/api/settings')) return false
        try {
          return JSON.parse(String(i.body)).system?.gpu_index === 0
        } catch {
          return false
        }
      })
      expect(putCall).toBeDefined()
      expect(JSON.parse(String(putCall![1].body))).toEqual({ system: { gpu_index: 0 } })
    })
  })

  it('single GPU: still renders the dropdown with a single option', async () => {
    const base = fetchMock.getMockImplementation()!
    fetchMock.mockImplementation((url: string, init?: RequestInit) => {
      if (typeof url === 'string' && url.includes('/api/system/stats')) {
        return Promise.resolve(new Response(JSON.stringify({
          cpu_pct: 1, ram_used_gb: 1, ram_total_gb: 2,
          gpu: [
            { index: 0, name: 'RTX 5090', util_pct: 0, vram_used_gb: 1, vram_total_gb: 32, temp_c: 40, active: true },
          ],
        }), { status: 200 }))
      }
      return base(url, init)
    })
    const user = userEvent.setup()
    renderPage()
    await user.click(await screen.findByRole('button', { name: '系统' }))
    const label = await screen.findByText('显卡', { selector: 'label' })
    const row = label.parentElement as HTMLElement
    // 单卡也是下拉（一个选项），不退化成只读文本
    const select = await within(row).findByRole('combobox') as HTMLSelectElement
    expect(select.options.length).toBe(1)
    expect(select.value).toBe('0')
    expect(select.options[0].textContent).toBe('0: RTX 5090（32G）')
    // 环境概览行（只读机器事实）——scope 到环境 section 容器内;驱动 CUDA
    // 能力跟驱动版本合并成一句(「支持 CUDA ≤ N」),不再裸放数字
    const envSection = document.getElementById('gpu') as HTMLElement
    await within(envSection).findByText('581.42')
    expect(within(envSection).getByText(/支持 CUDA ≤ 13\.0/)).toBeInTheDocument()
    // CUDA 条目 = 真实在用的 torch runtime 版本,不是驱动能力 13.0
    expect(within(envSection).getByText('12.8')).toBeInTheDocument()
    expect(within(envSection).getByText('win_amd64')).toBeInTheDocument()
    expect(within(envSection).getByText('3.13.2')).toBeInTheDocument()
  })

  it('changes LoRA merge precision independently from VAE precision', async () => {
    const user = userEvent.setup()
    renderPage()
    await user.click(await screen.findByRole('button', { name: '测试' }))

    const mergeLabel = await screen.findByText('LoRA merge 精度')
    const mergeRow = mergeLabel.closest('.grid') as HTMLElement
    const mergeSelect = mergeRow.querySelector('select') as HTMLSelectElement
    expect(mergeSelect.value).toBe('fp32')
    await user.selectOptions(mergeSelect, 'bf16')

    await waitFor(() => {
      const putCall = fetchMock.mock.calls.find(([url, init]) => {
        if (init?.method !== 'PATCH' || !String(url).includes('/api/settings')) return false
        try {
          return JSON.parse(String(init.body)).generate?.lora_merge_precision === 'bf16'
        } catch {
          return false
        }
      })
      expect(putCall).toBeDefined()
      const body = JSON.parse(String(putCall![1].body))
      expect(body).toEqual({ generate: { lora_merge_precision: 'bf16' } })
    })
  })

  it('credentials tab gathers all service tokens; old sections no longer hold them', async () => {
    const user = userEvent.setup()
    renderPage()

    await user.click(await screen.findByRole('button', { name: '密钥' }))
    // 下载 / 抓取类凭证聚到密钥 tab（WandB token 留在监控页跟其配置一起）
    for (const name of ['HuggingFace', 'ModelScope', 'Gelbooru', 'Danbooru']) {
      expect(screen.getByRole('heading', { name })).toBeInTheDocument()
    }
    expect(screen.queryByRole('heading', { name: 'Weights & Biases' })).not.toBeInTheDocument()
    // gelbooru user_id 现在在密钥 tab 编辑
    expect(screen.getByDisplayValue('alice')).toBeInTheDocument()

    // 原数据集 tab 的 gelbooru 不再有 user_id（凭证已挪走，无指引文案）
    await user.click(await screen.findByRole('button', { name: '数据集' }))
    expect(screen.queryByDisplayValue('alice')).not.toBeInTheDocument()
  })

  it('per-item source dropdown writes download_sources immediately', async () => {
    const user = userEvent.setup()
    renderPage()
    await user.click(await screen.findByRole('button', { name: '打标' }))
    // WD14 卡的源 dropdown：本 tab 唯一带 ModelScope 选项的 select
    // （CLTagger 是固定 HF 单选，无 ModelScope 选项）。
    const msOption = await screen.findByRole('option', { name: /ModelScope/ })
    const select = msOption.closest('select') as HTMLSelectElement
    await user.selectOptions(select, 'modelscope')

    await waitFor(() => {
      const putCall = fetchMock.mock.calls.find(([url, init]) => {
        if (init?.method !== 'PATCH' || !String(url).includes('/api/settings')) return false
        try { return 'download_sources' in JSON.parse(String(init.body)) } catch { return false }
      })
      expect(putCall).toBeDefined()
      const body = JSON.parse(String(putCall![1].body))
      expect(body.download_sources).toEqual({ wd14: 'modelscope' })
    })
  })

  it('splits Anima and Krea2 into separate model sections', async () => {
    const user = userEvent.setup()
    renderPage()

    await user.click(await screen.findByRole('button', { name: '训练' }))
    expect(await screen.findByRole('heading', { name: 'Anima 模型' })).toBeInTheDocument()
    expect(screen.getByRole('heading', { name: 'Krea2 模型' })).toBeInTheDocument()
    expect(await screen.findByRole('heading', { name: 'Krea 2 主模型' })).toBeInTheDocument()
    // TE variant 合并卡（bf16/fp8 两行 radio，标题走 i18n）
    expect(screen.getByText('Krea 2 · Qwen3-VL 文本编码器')).toBeInTheDocument()
    expect(screen.getByText('bf16')).toBeInTheDocument()
    expect(screen.getByText('fp8')).toBeInTheDocument()
    expect(screen.getByText('raw')).toBeInTheDocument()
    expect(screen.getByText('turbo')).toBeInTheDocument()
    expect(screen.getByText('my-krea2.safetensors')).toBeInTheDocument()
    const customRow = screen.getByText('my-krea2.safetensors').closest('li')
    expect(customRow).not.toBeNull()
    // 统一候选卡（D2）：local 行带「本地」徽标 + 状态 badge + × 移除（不删文件），
    // 永远没有删除文件按钮
    expect(within(customRow!).getByText('本地')).toBeInTheDocument()
    expect(customRow!.querySelector('.badge-ok')).not.toBeNull()
    expect(within(customRow!).getByTitle('从列表移除（不删除文件）')).toBeInTheDocument()
    expect(within(customRow!).queryByRole('button', { name: '删除' })).not.toBeInTheDocument()
    // Krea2 区：主模型 3（raw/turbo/custom）+ VAE 1 + TE variant 2（bf16/fp8），
    // VAE / TE 与主模型同一候选卡，单选项也是 radio
    const krea2Section = document.getElementById('krea2-models') as HTMLElement
    expect(within(krea2Section).getAllByRole('radio')).toHaveLength(6)
    expect(within(krea2Section).getByText('Krea 2 VAE')).toBeInTheDocument()
    expect(within(krea2Section).getByRole('radio', { name: 'qwen_image_vae' })).toBeChecked()
    // Anima 区的文本编码器 / tokenizer 卡同样是一行 radio
    const animaSection = document.getElementById('models') as HTMLElement
    expect(within(animaSection).getByText('Anima 文本编码器')).toBeInTheDocument()
    expect(within(animaSection).getByRole('radio', { name: 'qwen_image_vae' })).toBeChecked()
    expect(within(animaSection).getByRole('radio', { name: 'Qwen3-0.6B-Base' })).toBeChecked()
    expect(within(animaSection).getByRole('radio', { name: 't5-v1_1-xxl' })).toBeInTheDocument()
    expect(screen.queryByText(/推荐工作流/)).not.toBeInTheDocument()
    // purpose 徽标（C10）：krea2 variant 行标注用途（raw=训练 / turbo=推理）
    const rawRow = screen.getByText('raw').closest('li')!
    const turboRow = screen.getByText('turbo').closest('li')!
    expect(within(rawRow).getByText('训练')).toBeInTheDocument()
    expect(within(turboRow).getByText('推理')).toBeInTheDocument()
  })

  it('MOSS-Image section: main card, int8/bf16 TE variant card and its own FLUX.2 VAE', async () => {
    const files = (names: string[]) => names.map((name) => ({ name, exists: true, size: 10, mtime: 1 }))
    const mossCatalog = {
      ...emptyModelsCatalog,
      moss_main: {
        id: 'moss_main', name: 'MOSS-Image 主模型', description: 'test', repo: 'Comfy-Org/MOSS-Image',
        variants: [{
          variant: 'base_int8', is_latest: true, repo: 'Comfy-Org/MOSS-Image', purpose: 'training',
          size_estimate: 5_413_698_958, target_path: '/tmp/anima/diffusion_models/moss-image-base-int8-convrot.safetensors',
          exists: true, size: 10, mtime: 1,
        }],
        custom: [], selected: 'base_int8', latest: 'base_int8',
        license: 'Apache-2.0', license_url: 'https://huggingface.co/OpenMOSS-Team/MOSS-Image-Base',
      },
      moss_text_encoder_int8: {
        id: 'moss_text_encoder_int8', name: 'MOSS-Image · Qwen3.5-9B int8', description: 'test',
        repo: 'Comfy-Org/MOSS-Image', target_dir: '/tmp/anima/text_encoders/moss-qwen3.5-9b-int8',
        selected: 'int8', files: files(['qwen3.5_9b_int8_convrot.safetensors', 'config.json']),
      },
      moss_text_encoder_bf16: {
        id: 'moss_text_encoder_bf16', name: 'MOSS-Image · Qwen3.5-9B bf16', description: 'test',
        repo: 'OpenMOSS-Team/MOSS-Image-Base', target_dir: '/tmp/anima/text_encoders/bf16',
        selected: 'int8', files: files(['model.safetensors.index.json', 'config.json']),
      },
      moss_vae: {
        id: 'moss_vae', name: 'FLUX.2 VAE', description: 'test', repo: 'Comfy-Org/MOSS-Image',
        size_estimate: 340_000_000,
        target_path: '/tmp/anima/vae/flux2-vae.safetensors', exists: false, size: 0, mtime: 0,
      },
      model_sources: {
        ...emptyModelsCatalog.model_sources,
        moss_vae: [assetRow('moss_vae', 'moss_vae', 'flux2-vae', { sizeEstimate: 340_000_000 })],
        moss_te: [
          assetRow('moss_text_encoder_int8', 'int8', 'int8', { exists: true }),
          assetRow('moss_text_encoder_bf16', 'bf16', 'bf16', { exists: true, isCurrent: false }),
        ],
        moss: [{
          kind: 'preset', candidate: null, value: 'base_int8', label: 'base_int8',
          description: '', download_id: 'moss_main', download_variant: 'base_int8',
          status_key: 'moss_main:base_int8', exists: true, size: 10, files: null,
          size_estimate: 0, is_current: true, removable: false, deletable: true,
          extra: { purpose: 'training' },
        }],
      },
    }
    const base = fetchMock.getMockImplementation()!
    fetchMock.mockImplementation((url: string, init?: RequestInit) => {
      if (typeof url === 'string' && url.includes('/api/models/catalog')) {
        return Promise.resolve(new Response(JSON.stringify(mossCatalog), { status: 200 }))
      }
      return base(url, init)
    })
    const user = userEvent.setup()
    renderPage()
    await user.click(await screen.findByRole('button', { name: '训练' }))
    expect(await screen.findByRole('heading', { name: 'MOSS-Image 模型' })).toBeInTheDocument()
    const section = document.getElementById('moss-models') as HTMLElement
    expect(await within(section).findByText('MOSS-Image 主模型')).toBeInTheDocument()
    expect(within(section).getByText('MOSS-Image · Qwen3.5-9B 文本编码器')).toBeInTheDocument()
    // 本族自己的 VAE（不是 Anima / Krea2 共用的 Qwen-Image VAE）：标题「族 + 类别」，
    // 行名取落盘文件名（去扩展名），与底模卡 preset 行同口径
    expect(within(section).getByText('MOSS-Image VAE')).toBeInTheDocument()
    expect(within(section).getByText('flux2-vae')).toBeInTheDocument()
    expect(within(section).queryByText('qwen_image_vae')).not.toBeInTheDocument()
    // 资产说明不再常驻成小字（进标题旁 ⓘ）；下载前的体积并进「未下载」徽标
    expect(within(section).queryByText(/test/)).not.toBeInTheDocument()
    expect(within(section).getByText('未下载 · ~324.2 MB')).toBeInTheDocument()

    const teRadios = [
      within(section).getByRole('radio', { name: 'int8' }),
      within(section).getByRole('radio', { name: 'bf16' }),
    ] as HTMLInputElement[]
    expect(teRadios).toHaveLength(2)
    expect(teRadios[0].checked).toBe(true) // int8 = catalog 回填的选中值
    await user.click(teRadios[1])
    await waitFor(() => {
      const call = fetchMock.mock.calls.find(([u, i]) => {
        if (i?.method !== 'PATCH' || !String(u).includes('/api/settings')) return false
        return JSON.parse(String(i.body)).models?.selected_te !== undefined
      })
      expect(call).toBeDefined()
      expect(JSON.parse(String(call![1].body))).toEqual({ models: { selected_te: { moss: 'bf16' } } })
    })
  })

  it('picking a variant writes new-style selected.{family}（多模型 P4-5）', async () => {
    const user = userEvent.setup()
    renderPage()
    await user.click(await screen.findByRole('button', { name: '训练' }))
    await screen.findByRole('heading', { name: 'Krea 2 主模型' })
    // fixture：官方 variants 都未下载（radio 禁用），只有 custom 可点
    const customRow = screen.getByText('my-krea2.safetensors').closest('li')!
    await user.click(within(customRow).getByRole('radio'))

    await waitFor(() => {
      const putCall = fetchMock.mock.calls.find(
        ([url, init]) => String(url).includes('/api/settings') && init?.method === 'PATCH'
      )
      expect(putCall).toBeDefined()
      const body = JSON.parse(String(putCall![1].body))
      // 统一写 selected.{family} 新结构——不再有 anima 写 legacy 键的分叉
      expect(body).toEqual({
        models: { selected: { krea2: '/tmp/models/my-krea2.safetensors' } },
      })
    })
  })

  it('opens LLM preset editor modal with rate limit controls from the preset list', async () => {
    const user = userEvent.setup()
    renderPage()

    await user.click(await screen.findByRole('button', { name: '打标' }))
    // 预设列表：全局默认行高亮 + 每行「编辑」action
    const defaultRow = screen.getByText('画风 LoRA JSON').closest('li')
    expect(defaultRow).not.toBeNull()
    expect(within(defaultRow as HTMLElement).getByRole('radio')).toBeChecked()
    await user.click(within(defaultRow as HTMLElement).getByRole('button', { name: /编辑/ }))

    // 编辑 modal：名称字段（补上的预设改名）+ 采样限速字段都在
    const modal = await screen.findByTestId('llm-preset-editor-modal')
    expect(within(modal).getByText('预设名称')).toBeInTheDocument()
    expect(within(modal).getByText('并发数')).toBeInTheDocument()
    expect(within(modal).getByText('每秒请求数（0 = 不限）')).toBeInTheDocument()
    expect(within(modal).getByText('每分钟最大请求数（0 = 不限）')).toBeInTheDocument()
  })

  it('refreshes models through the read-only per-preset endpoint', async () => {
    const user = userEvent.setup()
    renderPage()

    await user.click(await screen.findByRole('button', { name: '打标' }))
    const joyRow = screen.getByText('JoyCaption（vLLM 本地）').closest('li')!
    await user.click(within(joyRow).getByRole('button', { name: /编辑/ }))
    const modal = await screen.findByTestId('llm-preset-editor-modal')
    await user.click(within(modal).getByRole('button', { name: /从服务器拉取/ }))

    await waitFor(() => {
      const call = fetchMock.mock.calls.find(([url, init]) =>
        init?.method === 'POST'
        && String(url).includes('/api/llm-tagger/presets/joycaption/models/refresh'))
      expect(call).toBeDefined()
      expect(fetchMock.mock.calls.some(([url]) =>
        String(url).endsWith('/api/llm-tagger/models/refresh'))).toBe(false)
    })
  })

  it('selecting another LLM preset as global default uses the preset resource API', async () => {
    const user = userEvent.setup()
    renderPage()

    await user.click(await screen.findByRole('button', { name: '打标' }))
    const joyRow = screen.getByText('JoyCaption（vLLM 本地）').closest('li')
    await user.click(within(joyRow as HTMLElement).getByRole('radio'))

    await waitFor(() => {
      const putCall = fetchMock.mock.calls.find(([url, init]) => {
        if (init?.method !== 'PUT' || !String(url).includes('/api/llm-tagger/presets/default')) return false
        try { return JSON.parse(String(init.body)).id === 'joycaption' } catch { return false }
      })
      expect(putCall).toBeDefined()
    })
  })


  it('selecting CLTagger v2 updates model id and versioned file paths', async () => {
    const user = userEvent.setup()
    renderPage()

    await user.click(await screen.findByRole('button', { name: '打标' }))
    const v2Row = screen.getByText('cl_tagger_v2_v2_01a').closest('li')
    expect(v2Row).not.toBeNull()
    await user.click(within(v2Row as HTMLElement).getByRole('radio'))
    // instant-apply：选 variant 即时提交，无显式保存按钮

    await waitFor(() => {
      const putCall = fetchMock.mock.calls.find(
        ([, init]) => init?.method === 'PATCH'
      )
      expect(putCall).toBeDefined()
      const body = JSON.parse(String(putCall![1].body))
      expect(body.cltagger).toMatchObject({
        model_id: 'cella110n/cl_tagger_v2',
        model_path: 'v2_01a/model.onnx',
        tag_mapping_path: 'v2_01a/model_vocabulary.json',
      })
    })
  })

})
