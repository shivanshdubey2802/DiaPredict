import type {
  VisionEvaluationResponse,
  VisionPredictResponse,
  VisionRobustnessResponse,
  VisionSampleImage,
  VisionStatusResponse,
  VisionTrainingStatusResponse,
} from '../types/api';

const FUNDUS_SVG = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 224 224">
  <rect width="224" height="224" fill="#090d16"/>
  <defs>
    <radialGradient id="retina" cx="50%" cy="50%" r="48%">
      <stop offset="0%" stop-color="#8b2d1b"/>
      <stop offset="70%" stop-color="#5c1b10"/>
      <stop offset="100%" stop-color="#1c0805"/>
    </radialGradient>
    <radialGradient id="disc" cx="50%" cy="50%" r="50%">
      <stop offset="0%" stop-color="#fde68a"/>
      <stop offset="65%" stop-color="#f59e0b"/>
      <stop offset="100%" stop-color="#b45309" stop-opacity="0"/>
    </radialGradient>
  </defs>
  <circle cx="112" cy="112" r="96" fill="url(#retina)"/>
  <circle cx="152" cy="108" r="20" fill="url(#disc)" opacity="0.9"/>
  <circle cx="96" cy="114" r="14" fill="#3f1109" opacity="0.65"/>
  <path d="M152 108 Q120 75 72 62 M152 108 Q125 90 66 96 M152 108 Q122 135 64 146 M152 108 Q134 152 94 176 M152 108 Q166 72 184 58 M152 108 Q170 140 182 168" stroke="#450a0a" stroke-width="2.6" fill="none" stroke-linecap="round" opacity="0.78"/>
  <circle cx="92" cy="110" r="3" fill="#fef08a" opacity="0.8"/>
  <circle cx="104" cy="122" r="2.5" fill="#991b1b" opacity="0.85"/>
</svg>`;

const GRADCAM_SVG = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 224 224">
  <rect width="224" height="224" fill="#090d16"/>
  <defs>
    <radialGradient id="retina2" cx="50%" cy="50%" r="48%">
      <stop offset="0%" stop-color="#8b2d1b"/>
      <stop offset="70%" stop-color="#5c1b10"/>
      <stop offset="100%" stop-color="#1c0805"/>
    </radialGradient>
    <radialGradient id="cam" cx="44%" cy="52%" r="36%">
      <stop offset="0%" stop-color="#ef4444" stop-opacity="0.82"/>
      <stop offset="45%" stop-color="#f59e0b" stop-opacity="0.58"/>
      <stop offset="80%" stop-color="#10b981" stop-opacity="0.26"/>
      <stop offset="100%" stop-color="#0ea5e9" stop-opacity="0"/>
    </radialGradient>
  </defs>
  <circle cx="112" cy="112" r="96" fill="url(#retina2)"/>
  <path d="M152 108 Q120 75 72 62 M152 108 Q125 90 66 96 M152 108 Q122 135 64 146" stroke="#450a0a" stroke-width="2.5" fill="none" opacity="0.7"/>
  <circle cx="100" cy="114" r="68" fill="url(#cam)"/>
</svg>`;

const toSvgDataUrl = (svg: string) => `data:image/svg+xml;utf8,${encodeURIComponent(svg)}`;

export const SYNTHETIC_FUNDUS_DATA_URL = toSvgDataUrl(FUNDUS_SVG);
export const SYNTHETIC_GRADCAM_DATA_URL = toSvgDataUrl(GRADCAM_SVG);

export const SYNTHETIC_DEMO_DISCLAIMER =
  'Synthetic demonstration data – not actual clinical predictions or validated model results.';

export const SYNTHETIC_CLASS_COUNTS: Record<string, number> = {
  'No DR': 1805,
  Mild: 370,
  Moderate: 999,
  Severe: 193,
  'Proliferative DR': 295,
};

export const SYNTHETIC_REQUIRED_ITEMS = [
  { name: 'train_images/', present: true, count: 3662, kind: 'images (illustrative)' },
  { name: 'test_images/', present: true, count: 1928, kind: 'images (illustrative)' },
  { name: 'train.csv', present: true, count: 3662, kind: 'rows (illustrative)' },
  { name: 'test.csv', present: true, count: 1928, kind: 'rows (illustrative)' },
  { name: 'sample_submission.csv', present: true, count: 1928, kind: 'rows (illustrative)' },
];

export const SYNTHETIC_SAMPLES: VisionSampleImage[] = [
  { id_code: 'demo_001', filename: 'synthetic_nodr.svg', diagnosis: 0, diagnosis_label: 'No DR (Demo)', data_url: SYNTHETIC_FUNDUS_DATA_URL },
  { id_code: 'demo_002', filename: 'synthetic_mild.svg', diagnosis: 1, diagnosis_label: 'Mild (Demo)', data_url: SYNTHETIC_FUNDUS_DATA_URL },
  { id_code: 'demo_003', filename: 'synthetic_mod.svg', diagnosis: 2, diagnosis_label: 'Moderate (Demo)', data_url: SYNTHETIC_FUNDUS_DATA_URL },
  { id_code: 'demo_004', filename: 'synthetic_sev.svg', diagnosis: 3, diagnosis_label: 'Severe (Demo)', data_url: SYNTHETIC_FUNDUS_DATA_URL },
];

export const SYNTHETIC_VISION_STATUS: Partial<VisionStatusResponse> = {
  inference_ready: false,
  dataset_validated: false,
  training_mode: 'cpu_lite',
  status: 'synthetic_demo_mode',
  dataset: {
    available: false,
    validation_passed: false,
    csv_exists: false,
    images_dir_exists: false,
    n_rows: 3662,
    n_test_rows: 1928,
    n_sample_submission_rows: 1928,
    n_images: 3662,
    n_test_images: 1928,
    valid_images: 3662,
    missing_images: 0,
    corrupt_images: 0,
    duplicate_files: 0,
    invalid_labels: 0,
    duplicate_entries: 0,
    class_counts: SYNTHETIC_CLASS_COUNTS,
    required_items: SYNTHETIC_REQUIRED_ITEMS,
    expected_path: 'Synthetic Demo (APTOS not configured on cloud backend)',
    missing_files: [],
    validation_errors: [],
  },
};

export const SYNTHETIC_TRAINING_STATUS: VisionTrainingStatusResponse = {
  status: 'completed',
  current_epoch: 5,
  total_epochs: 5,
  best_epoch: 4,
  best_val_qwk: 0.842,
  duration_sec: 142.5,
  device: 'synthetic-demo',
  training_mode: 'cpu_lite',
  history: [
    { epoch: 1, train_loss: 1.38, val_loss: 1.15, val_accuracy: 0.69, val_qwk: 0.721, elapsed_sec: 28.4 },
    { epoch: 2, train_loss: 0.98, val_loss: 0.94, val_accuracy: 0.74, val_qwk: 0.784, elapsed_sec: 56.9 },
    { epoch: 3, train_loss: 0.76, val_loss: 0.82, val_accuracy: 0.78, val_qwk: 0.819, elapsed_sec: 85.1 },
    { epoch: 4, train_loss: 0.61, val_loss: 0.75, val_accuracy: 0.82, val_qwk: 0.842, elapsed_sec: 113.8 },
    { epoch: 5, train_loss: 0.54, val_loss: 0.76, val_accuracy: 0.81, val_qwk: 0.836, elapsed_sec: 142.5 },
  ],
};

export const SYNTHETIC_PREDICT_RESPONSE: VisionPredictResponse = {
  status: 'ready',
  model_version: 'efficientnet_b0-synthetic-demo',
  processing_time_ms: 42.0,
  predicted_class: 2,
  predicted_label: 'Moderate (Illustrative Demo)',
  probabilities: [
    { class_id: 0, class_name: 'No DR', probability: 0.08 },
    { class_id: 1, class_name: 'Mild', probability: 0.14 },
    { class_id: 2, class_name: 'Moderate', probability: 0.58 },
    { class_id: 3, class_name: 'Severe', probability: 0.13 },
    { class_id: 4, class_name: 'Proliferative DR', probability: 0.07 },
  ],
  quality: {
    width: 224,
    height: 224,
    resolution_ok: true,
    brightness_mean: 98.4,
    contrast_std: 46.2,
    blur_laplacian_var: 184.6,
    technical_warnings: [],
    note: 'Synthetic demo image quality metrics — not measured from a patient scan.',
  },
  preprocessing: {
    original_size: '1024x1024 (illustrative)',
    target_size: '224x224',
    color_space: 'RGB',
    normalization: 'ImageNet mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]',
    tensor_shape: '[1, 3, 224, 224]',
  },
  preview_data_url: SYNTHETIC_FUNDUS_DATA_URL,
  gradcam: {
    target_class: 2,
    original_data_url: SYNTHETIC_FUNDUS_DATA_URL,
    heatmap_data_url: SYNTHETIC_GRADCAM_DATA_URL,
    overlay_data_url: SYNTHETIC_GRADCAM_DATA_URL,
    explanation_note: 'Illustrative – not actual model inference. Generated deterministically for UI demonstration.',
  },
  disclaimer: SYNTHETIC_DEMO_DISCLAIMER,
};

export const SYNTHETIC_EVAL_RESPONSE: VisionEvaluationResponse = {
  status: 'ready',
  experiment_id: 'demo-vis-synthetic',
  trained_at_utc: '2027-01-02T00:00:00+00:00',
  architecture: 'EfficientNet-B0 (Synthetic Demo)',
  model_version: 'synthetic-demo-v1',
  seed: 42,
  splits: { train: 2562, val: 550, test: 150 },
  history: SYNTHETIC_TRAINING_STATUS.history,
  test_metrics: {
    n_samples: 150,
    accuracy: 0.82,
    balanced_accuracy: 0.7317,
    macro_precision: 0.7104,
    macro_recall: 0.7317,
    macro_f1: 0.7172,
    quadratic_weighted_kappa: 0.842,
    ovr_roc_auc: 0.914,
    confusion_matrix: [
      [72, 4, 2, 0, 0],
      [2, 10, 3, 0, 0],
      [1, 4, 29, 4, 1],
      [0, 0, 2, 7, 1],
      [0, 0, 1, 2, 5],
    ],
    per_class: [
      { class_id: 0, class_name: 'No DR', support: 78, precision: 0.96, recall: 0.9231, f1: 0.9412, roc_auc: 0.982 },
      { class_id: 1, class_name: 'Mild', support: 15, precision: 0.5556, recall: 0.6667, f1: 0.6061, roc_auc: 0.874 },
      { class_id: 2, class_name: 'Moderate', support: 39, precision: 0.7838, recall: 0.7436, f1: 0.7632, roc_auc: 0.911 },
      { class_id: 3, class_name: 'Severe', support: 10, precision: 0.5385, recall: 0.7, f1: 0.6087, roc_auc: 0.918 },
      { class_id: 4, class_name: 'Proliferative DR', support: 8, precision: 0.7143, recall: 0.625, f1: 0.6667, roc_auc: 0.885 },
    ],
  },
  disclaimer: SYNTHETIC_DEMO_DISCLAIMER,
};

export const SYNTHETIC_ROBUSTNESS_RESPONSE: VisionRobustnessResponse = {
  model_loaded: false,
  note: 'Synthetic demonstration robustness curve – not actual model inference.',
  conditions: [
    { condition: 'Original (unperturbed)', blur_laplacian_var: 184.6, brightness_mean: 98.4, contrast_std: 46.2, predicted_class: 2, predicted_label: 'Moderate (Demo)', top_probability: 0.58, stable_vs_original: true },
    { condition: 'Gaussian Blur (k=5)', blur_laplacian_var: 82.3, brightness_mean: 98.1, contrast_std: 41.0, predicted_class: 2, predicted_label: 'Moderate (Demo)', top_probability: 0.53, stable_vs_original: true },
    { condition: 'Gaussian Blur (k=11)', blur_laplacian_var: 31.4, brightness_mean: 97.6, contrast_std: 34.5, predicted_class: 1, predicted_label: 'Mild (Demo)', top_probability: 0.44, stable_vs_original: false },
    { condition: 'Low Brightness (0.6x)', blur_laplacian_var: 148.2, brightness_mean: 59.0, contrast_std: 27.7, predicted_class: 2, predicted_label: 'Moderate (Demo)', top_probability: 0.49, stable_vs_original: true },
    { condition: 'Reduced Contrast (0.6x)', blur_laplacian_var: 120.5, brightness_mean: 98.4, contrast_std: 27.7, predicted_class: 2, predicted_label: 'Moderate (Demo)', top_probability: 0.51, stable_vs_original: true },
    { condition: 'JPEG Compression (q=20)', blur_laplacian_var: 152.0, brightness_mean: 98.2, contrast_std: 45.8, predicted_class: 2, predicted_label: 'Moderate (Demo)', top_probability: 0.55, stable_vs_original: true },
  ],
};
