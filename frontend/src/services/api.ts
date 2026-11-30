import type { BulkResult, BulkRowItem, DashboardStats, Envelope, HistoryQuery, ModelDashboardStats, ModelMetrics, TransactionExplanation, Tx } from '../types'
import { demoBulk, demoStats, demoTransactions } from '../data/demo'

const BASE = (import.meta.env.VITE_API_BASE_URL as string | undefined)?.replace(/\/$/, '') || ''
export const isDemoMode = import.meta.env.VITE_DEMO_MODE === 'true'
const wait = (ms = 700) => new Promise(r => setTimeout(r, ms))
async function http<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${BASE}${path}`, init)
  if (!res.ok) throw new Error(`Request failed (${res.status}). Check that the backend is running${BASE ? ` at ${BASE}` : ''}.`)
  return res.json()
}
const demo = <T,>(data: T): Envelope<T> => ({ source: 'demo', data })
const live = <T,>(data: T): Envelope<T> => ({ source: 'api', data })


function parseCSVLine(line: string): string[] {
  const result: string[] = []
  let cur = ''
  let inQuotes = false
  for (let i = 0; i < line.length; i++) {
    const char = line[i]
    if (char === '"') {
      if (inQuotes && line[i + 1] === '"') {
        cur += '"'
        i++
      } else {
        inQuotes = !inQuotes
      }
    } else if (char === ',' && !inQuotes) {
      result.push(cur.trim())
      cur = ''
    } else {
      cur += char
    }
  }
  result.push(cur.trim())
  return result
}

export async function uploadTransactionsCSV(
  file: File,
  rowCount: number,
  options?: {
    threshold?: number
    chunkSize?: number
    includeExplanations?: boolean
    topNFeatures?: number
  }
): Promise<Envelope<BulkResult>> {
  if (isDemoMode) {
    await wait(1000)
    const demoData = demoBulk(rowCount)
    const csv = 'row,risk_score,status\n' + (demoData.rows ?? []).map((x: BulkRowItem) => `${x.row},${x.riskScore},${x.status}`).join('\n')
    return demo({
      ...demoData,
      blob: new Blob([csv], { type: 'text/csv' }),
      filename: 'fraudguard-results-DEMO.csv',
      previewRows: [],
      hasExplanations: false,
    })
  }
  const body = new FormData()
  body.append('file', file)

  const params = new URLSearchParams()
  if (options?.threshold !== undefined) {
    params.append('threshold', String(options.threshold))
  }
  if (options?.chunkSize !== undefined) {
    params.append('chunk_size', String(options.chunkSize))
  }
  if (options?.includeExplanations !== undefined) {
    params.append('include_explanations', options.includeExplanations ? 'true' : 'false')
    if (options.includeExplanations) {
      params.append('top_n_features', String(options.topNFeatures ?? 3))
    }
  }
  const query = params.toString() ? `?${params.toString()}` : ''

  let res: Response
  try {
    res = await fetch(`${BASE}/predict${query}`, {
      method: 'POST',
      body,
    })
  } catch (err) {
    throw new Error(`Failed to connect to backend at ${BASE}. Ensure the FastAPI server is running. (${(err as Error).message})`)
  }

  if (!res.ok) {
    let message = `Request failed (${res.status})`
    try {
      const errJson = await res.json()
      if (errJson?.detail) {
        if (typeof errJson.detail === 'string') {
          message = errJson.detail
        } else if (Array.isArray(errJson.detail)) {
          message = errJson.detail.map((d: any) => d.msg || JSON.stringify(d)).join('; ')
        }
      }
    } catch {
      try {
        const errText = await res.text()
        if (errText) message = errText
      } catch {
        // Fallback to status message
      }
    }
    throw new Error(message)
  }

  let filename = 'fraud_predictions.csv'
  const disposition = res.headers.get('content-disposition')
  if (disposition) {
    const match = disposition.match(/filename\*?=['"]?(?:UTF-\d['"]*)?([^;\r\n"']*)['"]?/i)
    if (match && match[1]) {
      filename = match[1].trim()
    }
  }

  const blob = await res.blob()
  const text = await blob.text()

  const lines = text.split(/\r?\n/).filter(line => line.trim().length > 0)
  if (lines.length < 2) {
    throw new Error('Prediction completed, but returned CSV contains no prediction data rows.')
  }

  const headers = parseCSVLine(lines[0])
  const txIdIdx = headers.indexOf('TransactionID')
  const probIdx = headers.indexOf('fraud_probability')
  const fraudColIdx = headers.indexOf('is_fraud_predicted')
  const riskIdx = headers.indexOf('risk_level')
  const fraudFactorsIdx = headers.indexOf('top_fraud_factors')
  const genuineFactorsIdx = headers.indexOf('top_genuine_factors')
  const baseValIdx = headers.indexOf('base_value')

  let total = 0
  let fraud = 0
  let genuine = 0
  const previewRows: TransactionExplanation[] = []
  const maxPreview = 15

  for (let i = 1; i < lines.length; i++) {
    const cols = parseCSVLine(lines[i])
    total++
    const isFraudVal = fraudColIdx !== -1 ? cols[fraudColIdx] : undefined
    const isFraud = isFraudVal === '1'
    if (isFraudVal === '1') {
      fraud++
    } else if (isFraudVal === '0') {
      genuine++
    }

    if (previewRows.length < maxPreview) {
      const topFraud = fraudFactorsIdx !== -1 && cols[fraudFactorsIdx]
        ? cols[fraudFactorsIdx].split(';').map(s => s.trim()).filter(Boolean)
        : []
      const topGenuine = genuineFactorsIdx !== -1 && cols[genuineFactorsIdx]
        ? cols[genuineFactorsIdx].split(';').map(s => s.trim()).filter(Boolean)
        : []
      const baseVal = baseValIdx !== -1 && cols[baseValIdx] ? parseFloat(cols[baseValIdx]) : undefined
      const prob = probIdx !== -1 && cols[probIdx] ? parseFloat(cols[probIdx]) : 0
      const risk = riskIdx !== -1 && cols[riskIdx] ? cols[riskIdx] : (isFraud ? 'HIGH' : 'LOW')
      const txId = txIdIdx !== -1 && cols[txIdIdx] ? cols[txIdIdx] : undefined

      previewRows.push({
        transactionId: txId,
        rowNumber: i,
        probability: prob,
        isFraud,
        riskLevel: risk,
        topFraudFactors: topFraud,
        topGenuineFactors: topGenuine,
        baseValue: baseVal,
      })
    }
  }

  return live({
    total,
    fraud,
    genuine,
    blob,
    filename,
    previewRows,
    hasExplanations: Boolean(options?.includeExplanations && fraudFactorsIdx !== -1),
  })
}
const fallbackBenchmarkStats: ModelDashboardStats = {
  status: 'success',
  evaluation_type: 'Offline Held-Out Validation Benchmark',
  validation_sample_size: 30000,
  training_sample_size: 120000,
  model_info: {
    model_type: 'LightGBM Binary Classifier (Baseline Prototype)',
    lightgbm_version: '4.7.0',
    tree_count: 327,
    feature_count: 432,
    numerical_features_count: 401,
    categorical_features_count: 31,
    scale_pos_weight: 27.578,
    training_duration_seconds: 51.54,
    dataset_used: 'train_sample_120k.parquet (120,000 rows)',
    validation_used: 'val_sample_30k.parquet (30,000 rows)',
    production_status: 'PROTOTYPE ONLY - NOT PRODUCTION READY',
  },
  candidate_threshold: {
    threshold: 0.8,
    is_production_approved: false,
    note: 'Candidate threshold 0.80 derived on held-out validation sample to balance precision and recall. Prototype only; not approved for production banking.',
    precision: 0.6954,
    recall: 0.5524,
    f1_score: 0.6157,
    confusion_matrix: {
      true_negatives: 28696,
      false_positives: 254,
      false_negatives: 470,
      true_positives: 580,
    },
  },
  validation_metrics: {
    roc_auc: 0.92734,
    pr_auc: 0.64332,
    default_threshold_0_50: {
      threshold: 0.5,
      precision: 0.2977,
      recall: 0.761,
      f1_score: 0.428,
      true_negatives: 27065,
      false_positives: 1885,
      false_negatives: 251,
      true_positives: 799,
    },
    candidate_threshold_0_80: {
      threshold: 0.8,
      precision: 0.6954,
      recall: 0.5524,
      f1_score: 0.6157,
      true_negatives: 28696,
      false_positives: 254,
      false_negatives: 470,
      true_positives: 580,
    },
  },
  threshold_sweep: [
    { threshold: 0.1, precision: 0.07, recall: 0.9552, f1_score: 0.1304, true_negatives: 15619, false_positives: 13331, false_negatives: 47, true_positives: 1003 },
    { threshold: 0.15, precision: 0.0898, recall: 0.9276, f1_score: 0.1637, true_negatives: 19075, false_positives: 9875, false_negatives: 76, true_positives: 974 },
    { threshold: 0.2, precision: 0.1114, recall: 0.9076, f1_score: 0.1984, true_negatives: 21347, false_positives: 7603, false_negatives: 97, true_positives: 953 },
    { threshold: 0.25, precision: 0.1366, recall: 0.8905, f1_score: 0.2368, true_negatives: 23038, false_positives: 5912, false_negatives: 115, true_positives: 935 },
    { threshold: 0.3, precision: 0.1632, recall: 0.8724, f1_score: 0.2749, true_negatives: 24252, false_positives: 4698, false_negatives: 134, true_positives: 916 },
    { threshold: 0.35, precision: 0.1926, recall: 0.8457, f1_score: 0.3138, true_negatives: 25228, false_positives: 3722, false_negatives: 162, true_positives: 888 },
    { threshold: 0.4, precision: 0.2204, recall: 0.82, f1_score: 0.3475, true_negatives: 25905, false_positives: 3045, false_negatives: 189, true_positives: 861 },
    { threshold: 0.45, precision: 0.2589, recall: 0.7924, f1_score: 0.3902, true_negatives: 26568, false_positives: 2382, false_negatives: 218, true_positives: 832 },
    { threshold: 0.5, precision: 0.2977, recall: 0.761, f1_score: 0.428, true_negatives: 27065, false_positives: 1885, false_negatives: 251, true_positives: 799 },
    { threshold: 0.55, precision: 0.3452, recall: 0.7305, f1_score: 0.4688, true_negatives: 27495, false_positives: 1455, false_negatives: 283, true_positives: 767 },
    { threshold: 0.6, precision: 0.3998, recall: 0.701, f1_score: 0.5092, true_negatives: 27845, false_positives: 1105, false_negatives: 314, true_positives: 736 },
    { threshold: 0.65, precision: 0.4633, recall: 0.6619, f1_score: 0.5451, true_negatives: 28145, false_positives: 805, false_negatives: 355, true_positives: 695 },
    { threshold: 0.7, precision: 0.5348, recall: 0.6286, f1_score: 0.5779, true_negatives: 28376, false_positives: 574, false_negatives: 390, true_positives: 660 },
    { threshold: 0.75, precision: 0.6142, recall: 0.5943, f1_score: 0.6041, true_negatives: 28558, false_positives: 392, false_negatives: 426, true_positives: 624 },
    { threshold: 0.8, precision: 0.6954, recall: 0.5524, f1_score: 0.6157, true_negatives: 28696, false_positives: 254, false_negatives: 470, true_positives: 580 },
    { threshold: 0.85, precision: 0.767, recall: 0.4952, f1_score: 0.6019, true_negatives: 28792, false_positives: 158, false_negatives: 530, true_positives: 520 },
    { threshold: 0.9, precision: 0.8505, recall: 0.4333, f1_score: 0.5741, true_negatives: 28870, false_positives: 80, false_negatives: 595, true_positives: 455 },
  ],
  top_features_by_gain: [
    { feature: 'V258', feature_type: 'numerical', gain_importance: 195975.24, gain_percentage: 9.79, gain_rank: 1, split_rank: 60 },
    { feature: 'V91', feature_type: 'numerical', gain_importance: 105709.32, gain_percentage: 5.28, gain_rank: 2, split_rank: 98 },
    { feature: 'P_emaildomain', feature_type: 'categorical', gain_importance: 76654.53, gain_percentage: 3.83, gain_rank: 3, split_rank: 1 },
    { feature: 'id_31', feature_type: 'categorical', gain_importance: 67398.89, gain_percentage: 3.37, gain_rank: 4, split_rank: 4 },
    { feature: 'C13', feature_type: 'numerical', gain_importance: 64947.53, gain_percentage: 3.24, gain_rank: 5, split_rank: 2 },
    { feature: 'C1', feature_type: 'numerical', gain_importance: 56997.12, gain_percentage: 2.85, gain_rank: 6, split_rank: 3 },
    { feature: 'card1', feature_type: 'numerical', gain_importance: 46272.77, gain_percentage: 2.31, gain_rank: 7, split_rank: 6 },
    { feature: 'TransactionAmt', feature_type: 'numerical', gain_importance: 44299.75, gain_percentage: 2.21, gain_rank: 8, split_rank: 5 },
    { feature: 'C14', feature_type: 'numerical', gain_importance: 43232.18, gain_percentage: 2.16, gain_rank: 9, split_rank: 9 },
    { feature: 'C11', feature_type: 'numerical', gain_importance: 38222.05, gain_percentage: 1.91, gain_rank: 10, split_rank: 7 },
  ],
}

export async function getDashboardStats(): Promise<Envelope<ModelDashboardStats>> {
  if (isDemoMode) {
    await wait(500)
    return demo(fallbackBenchmarkStats)
  }
  return live(await http<ModelDashboardStats>('/stats'))
}
export async function getTransactionHistory(q: HistoryQuery): Promise<Envelope<Tx[]>> {
  if (isDemoMode) { await wait(300); return demo(demoTransactions) } // filtering is client-side in demo mode
  const p = new URLSearchParams(Object.entries(q).filter(([, v]) => v !== undefined && v !== '').map(([k, v]) => [k, String(v)]))
  return live(await http<Tx[]>(`/transactions?${p}`))
}
export async function getModelMetrics(): Promise<Envelope<ModelMetrics>> {
  // Demo mode returns empty placeholders on purpose: no invented evaluation numbers.
  if (isDemoMode) { await wait(300); return demo({ precision: null, recall: null, f1: null, prAuc: null, confusion: null, rocCurve: null, prCurve: null, comparison: null }) }
  return live(await http<ModelMetrics>('/metrics'))
}
