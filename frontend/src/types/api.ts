export interface AuthUser {
  id: number;
  email: string;
  full_name: string;
  created_at_utc: string;
}

export interface AuthResponse {
  user: AuthUser;
  access_token: string;
  token_type: string;
}

export interface FeatureSpec {
  label: string;
  unit: string;
  hard_min: number;
  hard_max: number;
  step: number;
  integer: boolean;
  optional: boolean;
  default: number;
  help: string;
}

export interface FeatureRange {
  min: number;
  median: number;
  max: number;
}

export interface ModelMetrics {
  model: string;
  accuracy: number;
  precision: number;
  recall: number;
  f1: number;
  roc_auc: number;
  pr_auc?: number;
  specificity: number;
  tn: number;
  fp: number;
  fn: number;
  tp: number;
  threshold: number;
  best_params?: Record<string, string | number | null>;
  cv_mean?: Record<string, number>;
  cv_std?: Record<string, number>;
}

export interface DatasetStatusResponse {
  status: 'no_dataset' | 'training_required' | 'trained';
  dataset_id: string | null;
  dataset_name: string | null;
  dataset_sha256: string | null;
  source_file: string | null;
  is_sample: boolean;
  n_rows: number;
  n_features: number;
  features: string[];
  target: string | null;
  models_match_dataset: boolean;
  trained_at_utc: string | null;
  uploaded_at_utc: string | null;
  activated_at_utc?: string | null;
}

export interface OverviewResponse {
  status: 'no_dataset' | 'training_required' | 'trained';
  disclaimer: string;
  provenance?: {
    dataset_id?: string | null;
    dataset_name: string;
    source_type?: 'Built-in' | 'Uploaded';
    uploaded_at_utc?: string | null;
    activated_at_utc?: string | null;
    citation: string;
    source_file: string;
    records: number;
    features: number;
    feature_names?: string[];
    target: string;
    sha256: string;
    population: string;
    is_sample?: boolean;
  } | null;
  dataset?: {
    dataset_id?: string | null;
    dataset_name?: string;
    source_type?: 'Built-in' | 'Uploaded';
    uploaded_at_utc?: string | null;
    activated_at_utc?: string | null;
    total: number;
    positive: number;
    negative: number;
    positive_pct: number;
    negative_pct?: number;
    class_distribution?: Array<{
      class_value: number;
      label: string;
      count: number;
      pct: number;
    }>;
    n_features: number;
    features?: string[];
    target?: string;
    n_train: number | null;
    n_test: number | null;
    random_state: number | null;
    cv_folds: number | null;
  } | null;
  quality?: {
    explicit_nans: number;
    duplicate_rows: number;
    invalid_zero_total: number;
    invalid_zero_counts: Record<string, number>;
    warnings: string[];
  };
  preprocessing?: {
    version: string;
    zero_invalid: string[];
    zero_valid: string[];
    summary: string;
  };
  split?: {
    strategy: string;
    random_state: number;
    n_train: number | null;
    n_test: number | null;
    cv_folds: number;
  };
  best_model: string | null;
  best_metrics: ModelMetrics | null;
  models: ModelMetrics[];
  trained_at_utc: string | null;
  experiment_id?: string | null;
}

export interface HistogramBin {
  bin_label: string;
  bin_start: number;
  bin_end: number;
  negative: number;
  positive: number;
}

export interface DatasetExplorerResponse {
  status?: 'no_dataset' | 'ready';
  dataset_meta?: DatasetStatusResponse;
  features?: string[];
  target?: string;
  quality?: {
    n_rows: number;
    n_cols: number;
    dtypes: Record<string, string>;
    missing_values: Record<string, number>;
    invalid_zero_counts: Record<string, number>;
    valid_zero_counts: Record<string, number>;
    duplicate_rows: number;
    class_counts: Record<string, number>;
    class_pct: Record<string, number>;
  };
  feature_specs?: Record<string, Partial<FeatureSpec> & { label: string; unit: string; help: string }>;
  feature_ranges?: Record<string, FeatureRange>;
  descriptive_stats?: Array<{
    feature: string;
    count: number;
    mean: number;
    std: number;
    min: number;
    q25: number;
    median: number;
    q75: number;
    max: number;
  }>;
  invalid_zeros?: Array<{
    feature: string;
    zero_count: number;
    zero_pct: number;
  }>;
  selected_feature?: string;
  histogram?: HistogramBin[];
  correlation_matrix?: Array<Record<string, string | number>>;
  observations?: {
    positive_pct: number;
    top_zero_feature: { feature: string; zero_count: number; zero_pct: number } | null;
    mean_glucose_pos: number | null;
    mean_glucose_neg: number | null;
    age_min: number | null;
    age_max: number | null;
    age_median: number | null;
  };
  preview?: {
    total_filtered: number;
    limit: number;
    offset: number;
    rows: Array<Record<string, number | null>>;
  };
}

export interface HealthAnalyticsResponse {
  schema_mode?: 'pima' | 'dynamic';
  dataset_name?: string;
  target?: string;
  display_features?: string[];
  bmi_histogram_label?: string;
  summary: {
    total: number;
    positive: number;
    negative: number;
    positive_pct: number;
    avg_glucose: number | null;
    avg_bmi: number | null;
    avg_age: number | null;
  };
  by_outcome: Array<Record<string, string | number>>;
  age_groups: Array<{
    'Age group': string;
    records: number;
    positives: number;
    avg_glucose: number | null;
    avg_bmi: number | null;
    positive_rate_pct: number;
  }>;
  glucose_histogram: HistogramBin[];
  bmi_histogram: HistogramBin[];
  glucose_bmi_scatter: Array<{
    glucose: number;
    bmi: number;
    outcome: number;
    label: string;
  }>;
  correlation_matrix: Array<Record<string, string | number>>;
  correlation_with_outcome: Array<{ feature: string; correlation: number }>;
}

export interface ModelEvaluateResponse {
  threshold: number;
  n_train: number;
  n_test: number;
  cv_folds: number;
  random_state: number;
  models: ModelMetrics[];
  roc_curves: Record<string, { auc: number; points: Array<{ fpr: number; tpr: number }> }>;
  calibration: {
    n_bins: number;
    n_test: number;
    models: Record<string, { brier_score: number; bins: Array<{ mean_predicted: number; fraction_positive: number }> }>;
    note: string;
  };
  fairness: {
    threshold: number;
    subgroups: Array<{
      age_group: string;
      n_samples: number;
      n_positive: number;
      n_negative: number;
      small_sample_flag: boolean;
      models: Record<string, {
        accuracy: number;
        recall: number;
        precision: number;
        false_positive_rate: number;
        tp: number;
        fp: number;
        tn: number;
        fn: number;
      }>;
    }>;
    caveat: string;
  };
  robustness: {
    threshold: number;
    models: Array<{
      model: string;
      train: ModelMetrics;
      test: ModelMetrics;
      gap: Record<string, number>;
    }>;
  };
  disclaimer: string;
}

export interface PatientPayload {
  Pregnancies: number;
  Glucose: number | null;
  BloodPressure: number | null;
  SkinThickness: number | null;
  Insulin: number | null;
  BMI: number | null;
  DiabetesPedigreeFunction: number;
  Age: number;
}

export interface ShapleyContribution {
  feature: string;
  value: number | null;
  reference: number;
  shapley_value: number;
}

export interface PredictResponse {
  model_name: string;
  prediction: number;
  label: string;
  probability: number;
  threshold: number;
  warnings: string[];
  inputs: Record<string, number | null>;
  all_models: Array<{
    model: string;
    probability: number;
    prediction: number;
    label: string;
  }>;
  dataset_comparison: Array<{
    feature: string;
    label: string;
    unit: string;
    patient_value: number | null;
    median_negative: number;
    median_positive: number;
    dataset_min: number;
    dataset_max: number;
  }>;
  local_explanation: {
    method: string;
    base_value: number;
    prediction: number;
    contributions: ShapleyContribution[];
  };
  disclaimer: string;
}

export interface GlobalExplainResponse {
  model_name: string;
  n_repeats: number;
  cached?: boolean;
  eval_n_samples?: number;
  n_total_test?: number;
  sampled?: boolean;
  selected_importance: Array<{
    feature: string;
    importance_mean: number;
    importance_std: number;
  }>;
  cross_model_comparison: Array<Record<string, string | number>>;
  lr_coefficients: Array<{
    feature: string;
    coefficient: number;
    odds_ratio_per_SD: number;
  }>;
  note: string;
}

export interface TestRecordItem {
  test_index: number;
  actual_outcome: number;
  actual_label: string;
  features: Record<string, number>;
}

export interface TestRecordsResponse {
  dataset_id?: string | null;
  dataset_name?: string | null;
  features_schema?: string[];
  models?: string[];
  ranges?: Record<string, { min: number; max: number; median: number }>;
  n_total_test: number;
  records: TestRecordItem[];
}

export interface LocalExplainResponse {
  model_name: string;
  threshold: number;
  model_agreement: Array<{
    model: string;
    probability: number;
    prediction: number;
    label: string;
    agrees_with_majority: boolean;
  }>;
  unanimous: boolean;
  local_effects: Array<{
    feature: string;
    value: number | null;
    reference: number;
    delta_probability: number;
  }>;
  probability: number;
  shapley: {
    method: string;
    is_exact?: boolean;
    base_value: number;
    prediction: number;
    contributions: ShapleyContribution[];
  };
  what_if: {
    feature: string;
    unit: string;
    current_value: number | null;
    points: Array<{ x: number; probability: number }>;
    note: string;
  };
  disclaimer: string;
}

export interface FeatureDescriptionItem {
  name: string;
  label: string;
  unit: string;
  optional_in_form: boolean;
  bounds: [number, number];
  zero_handling: string;
  description: string;
}

export interface ModelCardVersionHistoryItem {
  experiment_id: string | null;
  model_version: string;
  timestamp_utc: string;
  dataset_sha256: string;
  random_state: number | null;
  preprocessing_version: string;
  is_active: boolean;
  models: Record<string, {
    cv_roc_auc: number | null;
    test_roc_auc: number | null;
    test_recall: number | null;
    test_f1: number | null;
    test_accuracy: number | null;
  }>;
}

export interface ModelCardResponse {
  status?: 'no_dataset' | 'training_required' | 'trained';
  title: string;
  version: string;
  model_version?: string;
  experiment_id?: string | null;
  experiment_registered?: boolean;
  trained_at_utc?: string | null;
  model_purpose: string;
  intended_use: string;
  out_of_scope_use: string;
  training_dataset: {
    name: string;
    records: number;
    features: number;
    population: string;
    train_split: number | null;
    test_split: number | null;
    sha256: string;
  };
  feature_descriptions?: FeatureDescriptionItem[];
  preprocessing_details?: {
    preprocessing_version: string;
    zero_invalid_columns: string[];
    zero_valid_columns: string[];
    imputation: string;
    scaling: string;
  };
  cv_methodology?: {
    status?: 'training_required' | 'trained';
    split_strategy?: string | null;
    stratified?: boolean | null;
    random_state?: number | null;
    cv_method?: string | null;
    cv_folds?: number | null;
    cv_scoring?: string | null;
    class_weight?: string | null;
    held_out_status?: string | null;
    tuning_scope?: string;
  };
  evaluation_methodology: string;
  evaluation_threshold?: number;
  performance_metrics?: Record<string, ModelMetrics & {
    cv_roc_auc_mean?: number | null;
    cv_roc_auc_std?: number | null;
    best_params?: Record<string, string | number | null>;
  }>;
  version_history?: ModelCardVersionHistoryItem[];
  known_limitations: string[];
  ethical_considerations: string;
  disclaimer: string;
}

export interface ResearchProfileResponse {
  status?: 'no_dataset' | 'training_required' | 'trained';
  disclaimer: string;
  experiment_id: string | null;
  dataset_name?: string | null;
  dataset_id?: string | null;
  preprocessing_version: string;
  trained_at_utc: string | null;
  dataset_sha256: string | null;
  random_state: number | null;
  test_size: number | null;
  cv_folds: number | null;
  n_train: number;
  n_test: number;
  n_records?: number;
  data_quality?: Record<string, unknown>;
  environment: Record<string, string>;
  models: Record<string, {
    file?: string;
    best_params: Record<string, string | number | null>;
    test_metrics: ModelMetrics;
    cv_mean: number | Record<string, number>;
    cv_std: number | Record<string, number>;
  }>;
  analyses: {
    calibration: {
      evidence_type: string;
      models: Record<string, { brier_score: number; n_bins: number }>;
    };
    robustness: {
      evidence_type: string;
      protocol: string;
      models: Record<string, {
        baseline_roc_auc: number | null;
        noise_0_2_roc_auc: number | null;
        noise_0_2_stability: number | null;
      }>;
    };
    efficiency: {
      evidence_type: string;
      models: Record<string, {
        pipeline_size_kb: number;
        single_latency_median_ms: number;
        throughput_samples_per_sec: number;
      }>;
    };
    drift_baseline: {
      evidence_type: string;
      summary: {
        overall_status: string;
        n_significant_psi: number;
        n_moderate_psi: number;
        n_ks_shifted: number;
        max_psi: number;
      };
    };
    vision_lab: {
      evidence_type: string;
      dataset_present: boolean;
      checkpoint_present: boolean;
      eval_report_present: boolean;
      note: string;
    };
  };
}

export interface PerturbationModelResult extends ModelMetrics {
  prediction_stability: number;
  mean_abs_prob_shift: number;
  std?: Record<string, number>;
}

export interface RobustnessResponse {
  metadata?: {
    generated_at_utc: string;
    model_version: string;
    dataset_sha256: string;
    n_train: number;
    n_test: number;
    threshold: number;
    seeds: number[];
    noise_levels: number[];
    missing_rates: number[];
  };
  baseline?: Record<string, ModelMetrics>;
  noise: {
    experiment_type: string;
    seed: number;
    seeds?: number[];
    threshold: number;
    n_test?: number;
    protocol: string;
    levels: Array<{
      noise_level: number;
      n_seeds?: number;
      models: Record<string, PerturbationModelResult>;
    }>;
  };
  missingness: {
    experiment_type: string;
    seed: number;
    threshold: number;
    protocol: string;
    levels: Array<{
      missing_rate: number;
      models: Record<string, PerturbationModelResult>;
    }>;
  };
  disclaimer: string;
}

export interface EfficiencyModelBenchmark {
  model: string;
  serialized_size_kb: number;
  preprocessor_size_kb?: number;
  estimator_only_size_kb?: number;
  single_latency_median_ms: number;
  single_latency_mean_ms?: number;
  single_latency_std_ms: number;
  single_latency_p95_ms?: number;
  single_preprocess_median_ms?: number;
  single_estimator_median_ms?: number;
  batch_latency_median_ms: number;
  batch_latency_mean_ms?: number;
  batch_latency_std_ms: number;
  batch_latency_p95_ms?: number;
  batch_preprocess_median_ms?: number;
  batch_estimator_median_ms?: number;
  throughput_samples_per_sec: number;
  throughput_mean_samples_per_sec?: number;
  peak_traced_memory_kb: number;
  process_rss_mb?: number;
  process_rss_delta_kb?: number;
  test_accuracy: number;
  test_roc_auc: number;
}

export interface EfficiencyResponse {
  benchmark_timestamp_utc?: string;
  warmup_runs?: number;
  single_runs: number;
  batch_runs: number;
  batch_size: number;
  energy_consumption?: string;
  environment: {
    os: string;
    processor: string;
    cpu_count: number | null;
    python: string;
    scikit_learn: string;
    numpy?: string;
    pandas?: string;
    psutil?: string;
    omp_num_threads?: string;
    openblas_num_threads?: string;
  };
  measurement_note: string;
  models: EfficiencyModelBenchmark[];
}

export interface UncertaintyResponse {
  calibration: ModelEvaluateResponse['calibration'];
  uncertainty: {
    uncertainty_band: number;
    band_range: [number, number];
    cross_model_disagreement_count: number;
    cross_model_disagreement_pct: number;
    probability_histogram: Array<Record<string, string | number>>;
    models: Record<string, {
      n_test: number;
      uncertain_count: number;
      uncertain_pct: number;
      mean_entropy_bits: number;
      mean_probability: number;
      std_probability: number;
    }>;
    note: string;
  };
  disclaimer: string;
}

export interface ExperimentRecord {
  experiment_id: string;
  timestamp_utc: string;
  random_state: number;
  dataset_sha256: string;
  preprocessing_version?: string;
  split: {
    n_train: number;
    n_test: number;
    test_size: number;
    cv_folds: number;
    stratified?: boolean;
  };
  cv_config?: {
    cv_folds: number;
    stratified: boolean;
    refit_metric: string;
    class_weight: string;
  };
  artifact_references?: Record<string, string>;
  fast_mode: boolean;
  environment: Record<string, string>;
  models: Record<string, {
    file?: string;
    best_params: Record<string, string | number | null>;
    cv_mean: Record<string, number>;
    cv_std: Record<string, number>;
    test_metrics: ModelMetrics;
  }>;
}

export interface ExperimentComparisonResponse {
  exp_a_id: string;
  exp_b_id: string;
  same_dataset_hash: boolean;
  same_seed: boolean;
  note: string;
  models: Array<{
    model: string;
    exp_a: Record<string, number>;
    exp_b: Record<string, number>;
    delta_b_minus_a: Record<string, number>;
  }>;
}

export interface ReproducibilityVerifyResponse {
  experiment_id?: string;
  verified_at_utc: string;
  random_state: number;
  dataset_sha256: string;
  dataset_hash_match?: boolean;
  env_match?: boolean;
  env_mismatches?: string[];
  all_reproducible: boolean;
  checks: Array<{
    model: string;
    best_params: Record<string, string | number | null>;
    max_abs_prob_diff: number;
    metric_diffs?: Record<string, number>;
    reproduced: boolean;
  }>;
}

export interface DriftFeatureResult {
  feature: string;
  ref_n: number;
  cur_n: number;
  ref_excluded?: number;
  cur_excluded?: number;
  ref_mean: number | null;
  cur_mean: number | null;
  ref_std: number | null;
  cur_std: number | null;
  psi: number | null;
  psi_status: string;
  ks_statistic: number | null;
  ks_pvalue: number | null;
  ks_significant: boolean;
}

export interface DriftResponse {
  analyzed_at_utc?: string;
  reference_name: string;
  comparison_name: string;
  reference_sha256?: string;
  comparison_sha256?: string;
  reference_rows: number;
  comparison_rows: number;
  thresholds?: {
    psi_moderate: number;
    psi_significant: number;
    ks_alpha: number;
  };
  summary: {
    total_features: number;
    moderate_psi_features: number;
    significant_psi_features: number;
    insufficient_or_constant_features?: number;
    ks_significant_features: number;
  };
  features: DriftFeatureResult[];
  distributions: Record<string, Array<{ bin: string; reference_pct: number; comparison_pct: number }>>;
  caveat: string;
}

export interface VisionQualityMetrics {
  width: number;
  height: number;
  resolution_ok: boolean;
  blur_laplacian_var: number;
  brightness_mean: number;
  contrast_std: number;
  technical_warnings: string[];
  note: string;
}

export interface VisionStatusResponse {
  inference_ready: boolean;
  render_memory_limited?: boolean;
  inference_unavailable_reason?: string | null;
  dataset_validated?: boolean;
  training_mode?: 'smoke_test' | 'cpu_lite' | 'full' | null;
  status: string;
  dataset: {
    available: boolean;
    validation_passed?: boolean;
    csv_exists: boolean;
    images_dir_exists: boolean;
    test_csv_exists?: boolean;
    test_images_dir_exists?: boolean;
    sample_submission_exists?: boolean;
    n_rows: number;
    n_test_rows?: number;
    n_sample_submission_rows?: number;
    n_images: number;
    n_test_images?: number;
    valid_images?: number;
    missing_images?: number;
    corrupt_images?: number;
    duplicate_files?: number;
    invalid_labels?: number;
    duplicate_entries?: number;
    class_counts: Record<string, number>;
    required_items?: Array<{ name: string; present: boolean; count: number; kind: string }>;
    expected_path: string;
    missing_files?: string[];
    validation_errors?: string[];
  };
  checkpoint_exists: boolean;
  checkpoint_path: string;
  environment: {
    torch: string;
    torchvision_installed: boolean;
    cuda_available: boolean;
  };
  classes: Record<string, string>;
  governance: {
    dataset_name: string;
    source: string;
    url: string;
    terms_and_restrictions: string;
    population_limitations: string;
  };
  disclaimer: string;
}

export interface VisionPredictResponse {
  status: 'ready' | 'pending_model';
  message?: string;
  model_version?: string;
  processing_time_ms?: number;
  predicted_class?: number;
  predicted_label?: string;
  probabilities?: Array<{ class_id: number; class_name: string; probability: number }>;
  quality: VisionQualityMetrics;
  preprocessing?: {
    original_size: string;
    target_size: string;
    color_space: string;
    normalization: string;
    tensor_shape: string;
  };
  preview_data_url?: string;
  gradcam?: {
    target_class: number;
    original_data_url: string;
    heatmap_data_url: string;
    overlay_data_url: string;
    explanation_note: string;
  };
  disclaimer: string;
}

export interface VisionRobustnessResponse {
  model_loaded: boolean;
  conditions: Array<{
    condition: string;
    blur_laplacian_var: number;
    brightness_mean: number;
    contrast_std: number;
    predicted_class: number | null;
    predicted_label: string | null;
    top_probability: number | null;
    stable_vs_original: boolean | null;
  }>;
  note: string;
}

export interface VisionSplitMetrics {
  n_samples: number;
  accuracy: number;
  balanced_accuracy?: number;
  macro_precision: number;
  macro_recall: number;
  macro_f1: number;
  quadratic_weighted_kappa: number;
  ovr_roc_auc: number | null;
  confusion_matrix: number[][];
  per_class: Array<{
    class_id: number;
    class_name: string;
    support: number;
    precision: number;
    recall: number;
    f1: number;
    roc_auc?: number | null;
  }>;
}

export interface VisionEvaluationResponse {
  experiment_id?: string;
  status: string;
  message?: string;
  model_version?: string;
  architecture?: string;
  backbone_weights?: string;
  dataset_sha256?: string;
  image_size?: number;
  optimizer?: string;
  checkpoint_path?: string;
  seed?: number;
  best_epoch?: number;
  best_val_qwk?: number;
  trained_at_utc?: string;
  splits?: { train: number; val: number; test: number };
  history?: Array<{
    epoch: number;
    train_loss: number;
    val_loss: number;
    val_accuracy: number;
    val_qwk: number;
    elapsed_sec: number;
  }>;
  val_metrics?: VisionSplitMetrics;
  test_metrics?: VisionSplitMetrics;
  disclaimer?: string;
}

export interface VisionExperimentCompareResponse {
  exp_a: VisionEvaluationResponse;
  exp_b: VisionEvaluationResponse;
  test_metric_deltas_b_minus_a: Record<string, number | null>;
}

export interface VisionSampleImage {
  id_code: string;
  filename: string;
  diagnosis: number | null;
  diagnosis_label: string;
  data_url: string;
}

export interface VisionIntegrityReportResponse {
  status: string;
  dataset: VisionStatusResponse['dataset'] & { train_test_filename_overlap?: number };
  split_preview: { train: number; val: number; test: number; seed: number } | null;
  preprocessing_check: {
    samples_checked: number;
    samples_finite_ok: number;
    tensor_shape: number[] | null;
    target_size: string;
    color_space: string;
    normalization: string;
  } | null;
}

export interface VisionTrainingStatusResponse {
  status: 'idle' | 'running' | 'completed' | 'failed';
  current_epoch: number;
  total_epochs: number;
  best_epoch?: number;
  best_val_qwk?: number;
  duration_sec?: number;
  device?: string;
  error?: string;
  dataset_available?: boolean;
  dataset_validated?: boolean;
  training_mode?: 'smoke_test' | 'cpu_lite' | 'full' | null;
  stale_without_dataset?: boolean;
  history: Array<{
    epoch: number;
    train_loss: number;
    val_loss: number;
    val_accuracy: number;
    val_qwk: number;
    elapsed_sec: number;
  }>;
}

export interface AgentInfoItem {
  agent: string;
  tools: string[];
  description: string;
}

export interface AgentToolTraceItem {
  agent: string;
  tool: string;
  permission?: string;
  status: string;
  duration_ms: number;
  error?: string;
}

export interface AgentAuditEntry {
  audit_id: string;
  timestamp_utc: string;
  query: string;
  selected_agents?: string[];
  authorization_status?: string;
  status: string;
  executed?: boolean;
  concise_result?: string;
  tool_trace: AgentToolTraceItem[];
  llm_mode: string;
}

export interface AgentTimelineStep {
  step: number;
  agent: string;
  tools: string[];
  status: string;
  duration_ms: number;
}

export interface AgentRagSource {
  doc_id: string;
  source_type: string;
  title: string;
  experiment_id: string | null;
  relevance_score: number;
  snippet: string;
}

export interface AgentReportPreview {
  title: string;
  dataset_id: string;
  experiment_id: string;
  best_model: string;
  markdown: string;
  export_links: Record<string, string>;
}

export interface BackendReadinessResponse {
  state: 'starting' | 'ready' | 'training_required' | 'unavailable';
  startup_phase: string;
  backend_reachable: boolean;
  dataset_loaded: boolean;
  dataset_id: string | null;
  dataset_name: string | null;
  models_trained: boolean;
  models: string[];
  trained_at_utc: string | null;
}

export interface AgentQueryResponse extends AgentAuditEntry {
  confirmation_required: boolean;
  training_required?: boolean;
  dataset_loaded?: boolean;
  dataset_id?: string | null;
  dataset_name?: string | null;
  execution_timeline?: AgentTimelineStep[];
  rag_sources?: AgentRagSource[];
  report_preview?: AgentReportPreview | null;
  follow_up_questions?: string[];
  retrieved_measurements: Record<string, unknown>;
  synthesized_explanation: string;
  disclaimer: string;
}
