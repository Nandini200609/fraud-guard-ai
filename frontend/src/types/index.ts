export type Status = 'Fraud' | 'Genuine' | 'Pending'
export type RiskCategory = 'Low' | 'Medium' | 'High'
export interface Tx { id: string; amount: number; timestamp: string; riskScore: number; status: Status; category?: string; merchant?: string }
export interface Indicator { label: string; impact: 'high' | 'medium' | 'low'; detail?: string }
export interface AnalysisResult { probability: number; riskScore: number; prediction: 'Fraudulent' | 'Genuine'; category: RiskCategory; indicators: Indicator[] }
export interface ThresholdSweepPoint {
  threshold: number
  precision: number
  recall: number
  f1_score: number
  true_negatives: number
  false_positives: number
  false_negatives: number
  true_positives: number
}

export interface FeatureGainItem {
  feature: string
  feature_type: string
  gain_importance: number
  gain_percentage: number
  gain_rank: number
  split_rank: number
}

export interface ConfusionMatrixData {
  true_negatives: number
  false_positives: number
  false_negatives: number
  true_positives: number
}

export interface ModelDashboardStats {
  status: string
  evaluation_type: string
  validation_sample_size: number
  training_sample_size: number
  model_info: {
    model_type: string
    lightgbm_version: string
    tree_count: number
    feature_count: number
    numerical_features_count: number
    categorical_features_count: number
    scale_pos_weight: number
    training_duration_seconds: number
    dataset_used: string
    validation_used: string
    production_status: string
  }
  candidate_threshold: {
    threshold: number
    is_production_approved: boolean
    note: string
    precision: number
    recall: number
    f1_score: number
    confusion_matrix: ConfusionMatrixData
  }
  validation_metrics: {
    roc_auc: number
    pr_auc: number
    default_threshold_0_50: {
      threshold: number
      precision: number
      recall: number
      f1_score: number
      true_negatives: number
      false_positives: number
      false_negatives: number
      true_positives: number
    }
    candidate_threshold_0_80: {
      threshold: number
      precision: number
      recall: number
      f1_score: number
      true_negatives: number
      false_positives: number
      false_negatives: number
      true_positives: number
    }
  }
  threshold_sweep: ThresholdSweepPoint[]
  top_features_by_gain: FeatureGainItem[]
}

export interface LegacyDashboardStats {
  total: number
  fraud: number
  genuine: number
  rate: number
  avgRisk: number
  trend: { d: string; genuine: number; fraud: number }[]
  recent: Tx[]
}

export type DashboardStats = ModelDashboardStats | LegacyDashboardStats
export interface TransactionExplanation {
  transactionId?: string
  rowNumber: number
  probability: number
  isFraud: boolean
  riskLevel: string
  topFraudFactors: string[]
  topGenuineFactors: string[]
  baseValue?: number
}
export interface BulkRowItem {
  row: number
  riskScore: number
  status: Status
}

export interface BulkResult {
  total: number
  fraud: number
  genuine: number
  blob?: Blob
  filename?: string
  rows?: BulkRowItem[]
  previewRows?: TransactionExplanation[]
  hasExplanations?: boolean
}
export interface HistoryQuery { search?: string; status?: Status | 'All'; from?: string; to?: string; minAmount?: number; maxAmount?: number }
export interface ModelMetrics { precision: number | null; recall: number | null; f1: number | null; prAuc: number | null; confusion: number[][] | null; rocCurve: { fpr: number; tpr: number }[] | null; prCurve: { recall: number; precision: number }[] | null; comparison: { model: string; precision: number; recall: number; f1: number; prAuc: number }[] | null }
// Every service response is tagged so the UI can always tell demo from live.
export interface Envelope<T> { source: 'demo' | 'api'; data: T }
