export interface Anomaly {
  row_index: number;
  anomaly_score: number;
  suspected_primary_feature: string;
  feature_z_score: number;
  data: Record<string, unknown>;
}

export interface AnomalyReport {
  algorithm: string;
  anomalies: Anomaly[];
  error?: string;
}

export interface RuleResult {
  id: string;
  description: string;
  passed: boolean;
  violations_count: number;
  error_message: string | null;
}

const UNREACHABLE = "Can't reach the DataSentry backend. Check that it is running on port 8000.";

function errorDetail(text: string): string | null {
  try {
    const { detail } = JSON.parse(text);
    return Array.isArray(detail) ? detail[0].msg : detail ?? null;
  } catch {
    return null;
  }
}

export async function postForm<T>(path: string, fields: Record<string, string | File>): Promise<T> {
  const body = new FormData();
  Object.entries(fields).forEach(([name, value]) => body.append(name, value));

  let res: Response;
  try {
    res = await fetch(path, { method: 'POST', body });
  } catch {
    throw new Error(UNREACHABLE);
  }
  if (res.ok) return res.json();

  const text = await res.text();
  // Vite's dev proxy answers with an empty 500 when nothing is listening on port 8000.
  if (res.status > 500 || (res.status === 500 && !text)) throw new Error(UNREACHABLE);
  throw new Error(errorDetail(text) ?? `The server returned an error (${res.status}).`);
}
