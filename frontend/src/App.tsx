import React, { useRef, useState } from 'react';
import {
  ShieldCheck,
  Upload,
  AlertTriangle,
  BarChart3,
  Cpu,
  CheckCircle2,
  XCircle,
  FileText,
  Sparkles,
  Database,
  ArrowUpRight,
  Search,
  Download,
  Loader2,
  Play
} from 'lucide-react';
import { postForm, type Anomaly, type AnomalyReport, type RuleResult } from './api';

interface QualityScore {
  score: number;
  grade: string;
  pillars: {
    completeness: number;
    uniqueness: number;
    validity: number;
  };
}

interface ColumnMeta {
  name: string;
  pandas_dtype: string;
  semantic_type: string;
  null_count: number;
  null_percentage: number;
  distinct_count: number;
  min?: number;
  max?: number;
  mean?: number;
}

const ALGORITHMS = {
  isolation_forest: 'Isolation Forest',
  lof: 'Local Outlier Factor',
};

const SAMPLE_RULES = JSON.stringify(
  [
    { id: 'R1', type: 'required_columns', columns: ['id', 'name', 'email'], description: 'Required columns check (id, name, email)' },
    { id: 'R2', type: 'regex', column: 'email', pattern: '^[\\w.-]+@[\\w.-]+\\.\\w+$', description: 'Email valid syntax regex check' },
    { id: 'R3', type: 'range', column: 'age', min: 0, max: 120, description: 'Age must be >= 0 and <= 120' },
  ],
  null,
  2
);

const inputClass =
  'px-2.5 py-1.5 rounded-lg bg-slate-900/80 border border-slate-700/70 text-xs text-slate-200 focus:outline-none focus:border-sky-500 disabled:opacity-50';

function RunButton({ label, running, disabled, onClick }: {
  label: string;
  running: boolean;
  disabled: boolean;
  onClick: () => void;
}) {
  return (
    <button
      type="button"
      onClick={onClick}
      disabled={disabled || running}
      className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-sky-600 hover:bg-sky-500 text-white text-xs font-semibold transition disabled:opacity-50 disabled:cursor-not-allowed"
    >
      {running ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Play className="h-3.5 w-3.5" />}
      <span>{running ? 'Running...' : label}</span>
    </button>
  );
}

function ErrorMessage({ message }: { message: string }) {
  return (
    <div role="alert" className="px-4 py-3 rounded-lg bg-rose-500/10 border border-rose-500/30 text-rose-300 text-xs flex items-start gap-2">
      <AlertTriangle className="h-4 w-4 shrink-0" />
      <span>{message}</span>
    </div>
  );
}

export default function App() {
  const [activeTab, setActiveTab] = useState<'profiler' | 'ml' | 'rules' | 'preview'>('profiler');
  const [isUploading, setIsUploading] = useState(false);
  const [searchQuery, setSearchQuery] = useState('');
  const [semanticFilter, setSemanticFilter] = useState('all');

  // null while the built-in sample data is on screen
  const [file, setFile] = useState<File | null>(null);
  const currentFile = useRef<File | null>(null);
  const [uploadError, setUploadError] = useState('');

  const [algorithm, setAlgorithm] = useState<keyof typeof ALGORITHMS>('isolation_forest');
  const [contamination, setContamination] = useState('0.05');
  const [isDetecting, setIsDetecting] = useState(false);
  const [anomalyError, setAnomalyError] = useState('');

  const [rulesJson, setRulesJson] = useState(SAMPLE_RULES);
  const [isValidating, setIsValidating] = useState(false);
  const [rulesError, setRulesError] = useState('');

  // Demo profile data (populated by backend or default)
  const [profileData, setProfileData] = useState({
    fileName: 'sample.csv',
    summary: {
      row_count: 20,
      column_count: 7,
      duplicate_rows: 1,
      total_missing_cells: 2,
      memory_usage_kb: 3.4,
    },
    quality_score: {
      score: 87.5,
      grade: 'B',
      pillars: { completeness: 95.0, uniqueness: 95.0, validity: 70.0 },
    } as QualityScore,
    columns: {
      id: { name: 'id', pandas_dtype: 'int64', semantic_type: 'numeric', null_count: 0, null_percentage: 0, distinct_count: 20, min: 1, max: 20, mean: 10.5 },
      name: { name: 'name', pandas_dtype: 'object', semantic_type: 'text', null_count: 0, null_percentage: 0, distinct_count: 19 },
      email: { name: 'email', pandas_dtype: 'object', semantic_type: 'email', null_count: 1, null_percentage: 5.0, distinct_count: 19 },
      age: { name: 'age', pandas_dtype: 'int64', semantic_type: 'numeric', null_count: 0, null_percentage: 0, distinct_count: 18, min: -5, max: 65, mean: 34.2 },
      salary: { name: 'salary', pandas_dtype: 'float64', semantic_type: 'numeric', null_count: 1, null_percentage: 5.0, distinct_count: 18, min: 28000, max: 1200000, mean: 184526 },
      country: { name: 'country', pandas_dtype: 'object', semantic_type: 'categorical', null_count: 0, null_percentage: 0, distinct_count: 4 },
      signup_date: { name: 'signup_date', pandas_dtype: 'object', semantic_type: 'date_string', null_count: 0, null_percentage: 0, distinct_count: 19 },
    } as Record<string, ColumnMeta>,
    cleaning_suggestions: [
      { type: 'deduplication', severity: 'medium', message: 'Found 1 duplicate row. Michael Scott appears twice with identical values.' },
      { type: 'validity', severity: 'high', message: "Column 'age' contains negative values (e.g., -5). Apply lower boundary filter." },
      { type: 'imputation', severity: 'low', message: "Column 'salary' has 1 missing value. Recommend median imputation ($75,000)." },
    ],
    anomaly_algorithm: 'IsolationForest',
    // null means "not run yet" for an uploaded file
    anomalies: [
      { row_index: 19, anomaly_score: 0.982, suspected_primary_feature: 'salary', feature_z_score: 4.8, data: { name: 'Suspicious Bot', age: 18, salary: 1200000, country: 'Nowhere' } },
      { row_index: 6, anomaly_score: 0.894, suspected_primary_feature: 'salary', feature_z_score: 3.9, data: { name: 'George Clark', age: 19, salary: 950000, country: 'UK' } },
      { row_index: 7, anomaly_score: 0.741, suspected_primary_feature: 'age', feature_z_score: -3.2, data: { name: 'Hannah Abbott', age: -5, salary: 54000, country: 'UK' } },
    ] as Anomaly[] | null,
    rules: [
      { id: 'R1', description: "Required columns check (id, name, email)", passed: true, violations_count: 0, error_message: null },
      { id: 'R2', description: "Email valid syntax regex check", passed: false, violations_count: 2, error_message: null },
      { id: 'R3', description: "Age must be >= 0 and <= 120", passed: false, violations_count: 1, error_message: null },
      { id: 'R4', description: "Country must be in [USA, UK, Canada]", passed: false, violations_count: 1, error_message: null },
      { id: 'R5', description: "Primary Key 'id' not null constraint", passed: true, violations_count: 0, error_message: null },
    ] as RuleResult[] | null,
  });

  const handleFileUpload = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const selected = e.target.files?.[0];
    // Lets the same file be picked again after it has been edited
    e.target.value = '';
    if (!selected) return;

    setIsUploading(true);
    setUploadError('');
    try {
      const data = await postForm<any>('/api/profile', { file: selected });
      currentFile.current = selected;
      setFile(selected);
      setAnomalyError('');
      setRulesError('');
      setProfileData({
        fileName: selected.name,
        summary: data.summary,
        quality_score: data.quality_score,
        columns: data.columns,
        cleaning_suggestions: data.cleaning_suggestions || [],
        anomaly_algorithm: '',
        anomalies: null,
        rules: null,
      });
    } catch (err) {
      setUploadError((err as Error).message);
    } finally {
      setIsUploading(false);
    }
  };

  const runAnomalyDetection = async () => {
    if (!file) return;
    setIsDetecting(true);
    setAnomalyError('');
    try {
      const report = await postForm<AnomalyReport>('/api/anomalies', { file, algorithm, contamination });
      // Another file may have been uploaded while this was running
      if (currentFile.current !== file) return;
      if (report.error) throw new Error(report.error);
      setProfileData(prev => ({ ...prev, anomalies: report.anomalies, anomaly_algorithm: report.algorithm }));
    } catch (err) {
      if (currentFile.current === file) setAnomalyError((err as Error).message);
    } finally {
      setIsDetecting(false);
    }
  };

  const runValidation = async () => {
    if (!file) return;
    setIsValidating(true);
    setRulesError('');
    try {
      const report = await postForm<{ results: RuleResult[] }>('/api/validate', { file, rules_json: rulesJson });
      if (currentFile.current !== file) return;
      setProfileData(prev => ({ ...prev, rules: report.results }));
    } catch (err) {
      if (currentFile.current === file) setRulesError((err as Error).message);
    } finally {
      setIsValidating(false);
    }
  };

  const contaminationValue = Number(contamination);
  const contaminationIsValid = contaminationValue > 0 && contaminationValue <= 0.5;

  const getScoreColor = (score: number) => {
    if (score >= 90) return 'text-emerald-400 border-emerald-500/30 bg-emerald-500/10';
    if (score >= 80) return 'text-sky-400 border-sky-500/30 bg-sky-500/10';
    if (score >= 70) return 'text-amber-400 border-amber-500/30 bg-amber-500/10';
    return 'text-rose-400 border-rose-500/30 bg-rose-500/10';
  };
  const semanticTypes = Array.from(
    new Set(Object.values(profileData.columns).map((col) => col.semantic_type))
  ).sort();

  const filteredColumns = Object.entries(profileData.columns).filter(([colName, meta]) => {
    const matchesSearch =
      meta.name.toLowerCase().includes(searchQuery.trim().toLowerCase()) ||
      colName.toLowerCase().includes(searchQuery.trim().toLowerCase());
    const matchesType =
      semanticFilter === 'all' || meta.semantic_type === semanticFilter;
    return matchesSearch && matchesType;
  });

  const handleExportJson = () => {
    const blob = new Blob([JSON.stringify(profileData, null, 2)], {
      type: 'application/json',
    });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    const baseName = profileData.fileName.replace(/\.[^/.]+$/, '');
    a.href = url;
    a.download = `${baseName}-profile.json`;
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
  };

  return (
    <div className="min-h-screen bg-[#080d1a] text-slate-100 flex flex-col font-sans">
      {/* Top Navigation */}
      <header className="border-b border-slate-800/80 bg-[#0d1424]/80 backdrop-blur sticky top-0 z-50 px-6 py-3.5 flex items-center justify-between">
        <div className="flex items-center gap-3">
          <div className="h-10 w-10 rounded-xl bg-gradient-to-tr from-sky-600 to-indigo-500 flex items-center justify-center shadow-lg shadow-sky-500/20">
            <ShieldCheck className="h-6 w-6 text-white" />
          </div>
          <div>
            <div className="flex items-center gap-2">
              <span className="font-bold text-lg tracking-tight bg-gradient-to-r from-white via-slate-200 to-slate-400 bg-clip-text text-transparent">
                DataSentry
              </span>
              <span className="text-xs px-2 py-0.5 rounded-full bg-sky-500/10 text-sky-400 border border-sky-500/20 font-medium">
                SWOC 2025 Edition
              </span>
            </div>
            <p className="text-xs text-slate-400">All-in-One Data Quality & ML Observability Platform</p>
          </div>
        </div>

        {/* Action Controls */}
        <div className="flex items-center gap-4">
          <label className="flex items-center gap-2 px-3 py-1.5 rounded-lg bg-sky-600 hover:bg-sky-500 text-white text-xs font-semibold cursor-pointer transition shadow-md shadow-sky-600/20">
            <Upload className="h-4 w-4" />
            <span>{isUploading ? 'Analyzing...' : 'Upload CSV'}</span>
            <input type="file" accept=".csv" onChange={handleFileUpload} className="hidden" />
          </label>
          <a
            href="https://github.com"
            target="_blank"
            rel="noreferrer"
            className="text-xs px-3 py-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 text-slate-300 font-medium transition flex items-center gap-1 border border-slate-700/60"
          >
            <span>GitHub</span>
            <ArrowUpRight className="h-3 w-3" />
          </a>
        </div>
      </header>

      {/* Main Workspace */}
      <main className="flex-1 max-w-7xl w-full mx-auto p-6 space-y-6">

        {uploadError && (
          <ErrorMessage message={`Upload failed. ${uploadError} Still showing ${file ? profileData.fileName : 'the sample data'}.`} />
        )}

        {/* Dataset Header Card */}
        <div className="bg-[#0f172a]/70 border border-slate-800/80 rounded-2xl p-6 backdrop-blur flex flex-col md:flex-row md:items-center justify-between gap-6 shadow-xl">
          <div className="space-y-1">
            <div className="flex items-center gap-2">
              <Database className="h-4 w-4 text-sky-400" />
              <span className="text-sm font-semibold text-slate-300">Active Dataset:</span>
              <span className="text-sm font-mono text-sky-300 bg-sky-950/60 px-2 py-0.5 rounded border border-sky-800/50">
                {profileData.fileName}
              </span>
              {!file && (
                <span className="text-[11px] px-2 py-0.5 rounded bg-amber-500/10 text-amber-300 border border-amber-500/30">
                  Sample data
                </span>
              )}
            </div>
            <h2 className="text-2xl font-bold tracking-tight text-white">Quality Inspection Overview</h2>
            <p className="text-xs text-slate-400">
              Evaluated with DataSentry Core Engine • Scikit-Learn Isolation Forest • Deterministic Validator
            </p>
          </div>

          {/* Quality Score Radial Badge */}
          <div className="flex items-center gap-6">
            <div className={`px-5 py-3 rounded-xl border flex items-center gap-4 ${getScoreColor(profileData.quality_score.score)}`}>
              <div>
                <div className="text-3xl font-black">{profileData.quality_score.score}%</div>
                <div className="text-[11px] font-semibold uppercase tracking-wider opacity-80">
                  Grade {profileData.quality_score.grade} Quality
                </div>
              </div>
            </div>
          </div>
        </div>

        {/* KPI Summary Cards */}
        <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
          <div className="bg-[#0f172a]/60 border border-slate-800/60 rounded-xl p-4">
            <span className="text-xs text-slate-400 font-medium uppercase tracking-wider">Total Records</span>
            <p className="text-2xl font-bold text-white mt-1">{profileData.summary.row_count}</p>
            <span className="text-[11px] text-slate-500">Across {profileData.summary.column_count} columns</span>
          </div>
          <div className="bg-[#0f172a]/60 border border-slate-800/60 rounded-xl p-4">
            <span className="text-xs text-slate-400 font-medium uppercase tracking-wider">Duplicate Rows</span>
            <p className={`text-2xl font-bold mt-1 ${profileData.summary.duplicate_rows > 0 ? 'text-amber-400' : 'text-emerald-400'}`}>
              {profileData.summary.duplicate_rows}
            </p>
            <span className="text-[11px] text-slate-500">Exact hash collisions</span>
          </div>
          <div className="bg-[#0f172a]/60 border border-slate-800/60 rounded-xl p-4">
            <span className="text-xs text-slate-400 font-medium uppercase tracking-wider">Missing Cells</span>
            <p className={`text-2xl font-bold mt-1 ${profileData.summary.total_missing_cells > 0 ? 'text-rose-400' : 'text-emerald-400'}`}>
              {profileData.summary.total_missing_cells}
            </p>
            <span className="text-[11px] text-slate-500">Requires imputation</span>
          </div>
          <div className="bg-[#0f172a]/60 border border-slate-800/60 rounded-xl p-4">
            <span className="text-xs text-slate-400 font-medium uppercase tracking-wider">ML Anomalies</span>
            <p className="text-2xl font-bold text-indigo-400 mt-1">{profileData.anomalies?.length ?? '-'}</p>
            <span className="text-[11px] text-slate-500">
              {profileData.anomalies ? `${profileData.anomaly_algorithm} flags` : 'Not run yet'}
            </span>
          </div>
        </div>

        {/* Tab Navigation */}
        <div className="flex border-b border-slate-800/80 gap-2">
          <button
            onClick={() => setActiveTab('profiler')}
            className={`flex items-center gap-2 px-4 py-2.5 text-xs font-semibold rounded-t-lg transition ${
              activeTab === 'profiler'
                ? 'bg-slate-800/80 text-sky-400 border-b-2 border-sky-400'
                : 'text-slate-400 hover:text-slate-200'
            }`}
          >
            <BarChart3 className="h-4 w-4" />
            <span>Column Profiling & Types</span>
          </button>
          <button
            onClick={() => setActiveTab('ml')}
            className={`flex items-center gap-2 px-4 py-2.5 text-xs font-semibold rounded-t-lg transition ${
              activeTab === 'ml'
                ? 'bg-slate-800/80 text-indigo-400 border-b-2 border-indigo-400'
                : 'text-slate-400 hover:text-slate-200'
            }`}
          >
            <Cpu className="h-4 w-4" />
            <span>ML Anomaly Detector</span>
          </button>
          <button
            onClick={() => setActiveTab('rules')}
            className={`flex items-center gap-2 px-4 py-2.5 text-xs font-semibold rounded-t-lg transition ${
              activeTab === 'rules'
                ? 'bg-slate-800/80 text-emerald-400 border-b-2 border-emerald-400'
                : 'text-slate-400 hover:text-slate-200'
            }`}
          >
            <CheckCircle2 className="h-4 w-4" />
            <span>Validation Rules</span>
          </button>
        </div>

        {/* Tab 1: Column Profiler */}
        {activeTab === 'profiler' && (
          <div className="space-y-6">
            <div className="bg-[#0f172a]/70 border border-slate-800/80 rounded-xl overflow-hidden shadow-lg">
                            <div className="px-6 py-4 border-b border-slate-800/60 flex flex-col md:flex-row md:items-center justify-between gap-3">
                <div>
                  <h3 className="font-semibold text-sm text-slate-200">Schema & Column Metrics</h3>
                  <span className="text-xs text-slate-500">
                    Showing {filteredColumns.length} of {Object.keys(profileData.columns).length} columns
                  </span>
                </div>

                <div className="flex flex-wrap items-center gap-2">
                  {/* Search input */}
                  <div className="relative">
                    <Search className="h-3.5 w-3.5 text-slate-500 absolute left-2.5 top-1/2 -translate-y-1/2" />
                    <input
                      type="text"
                      value={searchQuery}
                      onChange={(e) => setSearchQuery(e.target.value)}
                      placeholder="Search columns..."
                      className="pl-8 pr-3 py-1.5 rounded-lg bg-slate-900/80 border border-slate-700/70 text-xs text-slate-200 placeholder-slate-500 focus:outline-none focus:border-sky-500"
                    />
                  </div>

                  {/* Semantic type filter */}
                  <select
                    value={semanticFilter}
                    onChange={(e) => setSemanticFilter(e.target.value)}
                    aria-label="Filter by semantic type"
                    className="px-2.5 py-1.5 rounded-lg bg-slate-900/80 border border-slate-700/70 text-xs text-slate-200 focus:outline-none focus:border-sky-500"
                  >
                    <option value="all">All types</option>
                    {semanticTypes.map((type) => (
                      <option key={type} value={type}>
                        {type}
                      </option>
                    ))}
                  </select>

                  {/* Export JSON */}
                  <button
                    type="button"
                    onClick={handleExportJson}
                    className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 border border-slate-700/70 text-xs font-medium text-slate-200 transition"
                  >
                    <Download className="h-3.5 w-3.5" />
                    <span>Export JSON</span>
                  </button>
                </div>
              </div>

              <div className="overflow-x-auto">
                <table className="w-full text-left text-xs">
                  <thead className="bg-slate-900/60 text-slate-400 font-medium border-b border-slate-800">
                    <tr>
                      <th className="px-6 py-3">Column</th>
                      <th className="px-6 py-3">Semantic Type</th>
                      <th className="px-6 py-3">Pandas Type</th>
                      <th className="px-6 py-3">Missingness</th>
                      <th className="px-6 py-3">Distinct Values</th>
                      <th className="px-6 py-3">Summary Stats</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-800/40 text-slate-300">
                                        {filteredColumns.length > 0 ? (
                      filteredColumns.map(([colName, meta]) => (
                        <tr key={colName} className="hover:bg-slate-800/30 transition">
                          <td className="px-6 py-3.5 font-medium text-white">{meta.name}</td>
                          <td className="px-6 py-3.5">
                            <span className="px-2 py-0.5 rounded bg-sky-950/70 text-sky-300 border border-sky-800/40 text-[11px] font-mono">
                              {meta.semantic_type}
                            </span>
                          </td>
                          <td className="px-6 py-3.5 font-mono text-slate-400">{meta.pandas_dtype}</td>
                          <td className="px-6 py-3.5">
                            <span className={meta.null_count > 0 ? 'text-rose-400 font-semibold' : 'text-slate-400'}>
                              {meta.null_count} ({meta.null_percentage}%)
                            </span>
                          </td>
                          <td className="px-6 py-3.5">{meta.distinct_count}</td>
                          <td className="px-6 py-3.5 text-slate-400">
                            {meta.min !== undefined ? `[${meta.min} .. ${meta.max}], mean: ${meta.mean}` : 'Categorical text'}
                          </td>
                        </tr>
                      ))
                    ) : (
                      <tr>
                        <td colSpan={6} className="px-6 py-8 text-center text-slate-500">
                          No columns match your search or semantic type filter.
                        </td>
                      </tr>
                    )}

                  </tbody>
                </table>
              </div>
            </div>

            {/* Smart Cleaning Suggestions */}
            <div className="bg-[#0f172a]/70 border border-slate-800/80 rounded-xl p-6 space-y-4">
              <div className="flex items-center gap-2">
                <Sparkles className="h-5 w-5 text-amber-400" />
                <h3 className="font-semibold text-sm text-slate-200">AI & Heuristic Cleaning Recommendations</h3>
              </div>
              <div className="grid gap-3">
                {profileData.cleaning_suggestions.map((s, idx) => (
                  <div key={idx} className="p-3.5 rounded-lg bg-slate-900/60 border-l-4 border-amber-500 text-xs flex items-start gap-3">
                    <AlertTriangle className="h-4 w-4 text-amber-400 shrink-0 mt-0.5" />
                    <div>
                      <span className="font-bold text-amber-300 uppercase tracking-wider text-[10px] mr-2">
                        [{s.type} - {s.severity}]
                      </span>
                      <span className="text-slate-300">{s.message}</span>
                    </div>
                  </div>
                ))}
              </div>
            </div>
          </div>
        )}

        {/* Tab 2: ML Anomaly Detector */}
        {activeTab === 'ml' && (
          <div className="space-y-6">
            <div className="bg-[#0f172a]/70 border border-slate-800/80 rounded-xl p-6">
              <div className="flex flex-col md:flex-row md:items-center justify-between gap-4 mb-4">
                <div>
                  <h3 className="font-semibold text-sm text-slate-200 flex items-center gap-2">
                    <Cpu className="h-4 w-4 text-indigo-400" />
                    Unsupervised Anomaly Detection
                  </h3>
                  <p className="text-xs text-slate-400 mt-1">
                    Detects multivariate tabular outliers and anomalous patterns without requiring pre-labeled training data.
                  </p>
                </div>
                <div className="flex flex-wrap items-center gap-2">
                  <select
                    value={algorithm}
                    onChange={(e) => setAlgorithm(e.target.value as keyof typeof ALGORITHMS)}
                    disabled={!file}
                    aria-label="Algorithm"
                    className={inputClass}
                  >
                    {Object.entries(ALGORITHMS).map(([value, label]) => (
                      <option key={value} value={value}>{label}</option>
                    ))}
                  </select>
                  <label className="flex items-center gap-1.5 text-xs text-slate-400">
                    Contamination
                    <input
                      type="number"
                      min="0.01"
                      max="0.5"
                      step="0.01"
                      value={contamination}
                      onChange={(e) => setContamination(e.target.value)}
                      disabled={!file}
                      className={`${inputClass} w-20`}
                    />
                  </label>
                  <RunButton
                    label="Detect anomalies"
                    running={isDetecting}
                    disabled={!file || !contaminationIsValid}
                    onClick={runAnomalyDetection}
                  />
                </div>
              </div>

              {!file && (
                <p className="text-xs text-slate-500 mb-4">These are sample results. Upload a CSV to run detection on your own data.</p>
              )}
              {!contaminationIsValid && (
                <p className="text-xs text-amber-300 mb-4">Contamination must be above 0 and at most 0.5.</p>
              )}
              {anomalyError && <div className="mb-4"><ErrorMessage message={anomalyError} /></div>}

              <div className="overflow-x-auto">
                <table className="w-full text-left text-xs">
                  <thead className="bg-slate-900/60 text-slate-400 font-medium border-b border-slate-800">
                    <tr>
                      <th className="px-6 py-3">Row Index</th>
                      <th className="px-6 py-3">Anomaly Score</th>
                      <th className="px-6 py-3">Suspicious Primary Feature</th>
                      <th className="px-6 py-3">Record Snapshot</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-800/40 text-slate-300">
                    {!profileData.anomalies?.length && (
                      <tr>
                        <td colSpan={4} className="px-6 py-8 text-center text-slate-500">
                          {profileData.anomalies ? 'No anomalies found.' : 'Detection has not been run on this file yet.'}
                        </td>
                      </tr>
                    )}
                    {profileData.anomalies?.map((anom) => (
                      <tr key={anom.row_index} className="hover:bg-slate-800/30 transition">
                        <td className="px-6 py-3.5 font-mono text-slate-400">Row #{anom.row_index}</td>
                        <td className="px-6 py-3.5">
                          <span className="px-2 py-0.5 rounded bg-rose-500/20 text-rose-300 border border-rose-500/40 font-mono font-bold">
                            {(anom.anomaly_score * 100).toFixed(1)}%
                          </span>
                        </td>
                        <td className="px-6 py-3.5">
                          <span className="font-semibold text-indigo-300">{anom.suspected_primary_feature}</span>
                          <span className="text-slate-500 text-[11px] ml-1.5">(z={anom.feature_z_score})</span>
                        </td>
                        <td className="px-6 py-3.5 font-mono text-slate-400">
                          {JSON.stringify(anom.data)}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          </div>
        )}

        {/* Tab 3: Rules Validation */}
        {activeTab === 'rules' && (
          <div className="bg-[#0f172a]/70 border border-slate-800/80 rounded-xl overflow-hidden shadow-lg">
            <div className="px-6 py-4 border-b border-slate-800/60 flex items-center justify-between">
              <h3 className="font-semibold text-sm text-slate-200">Configured Quality Rules</h3>
              <RunButton
                label="Run validation"
                running={isValidating}
                disabled={!file || !rulesJson.trim()}
                onClick={runValidation}
              />
            </div>
            <div className="px-6 py-4 border-b border-slate-800/60 space-y-3">
              <label htmlFor="rules-json" className="block text-xs text-slate-400">
                {file
                  ? `Rules as a JSON array. Columns in this file: ${Object.keys(profileData.columns).join(', ')}`
                  : 'These are sample results. Upload a CSV to run your own rules.'}
              </label>
              <textarea
                id="rules-json"
                value={rulesJson}
                onChange={(e) => setRulesJson(e.target.value)}
                disabled={!file}
                rows={10}
                spellCheck={false}
                className={`${inputClass} w-full font-mono`}
              />
              {rulesError && <ErrorMessage message={rulesError} />}
            </div>
            <div className="divide-y divide-slate-800/40 text-xs">
              {!profileData.rules?.length && (
                <p className="px-6 py-8 text-center text-slate-500">
                  {profileData.rules ? 'There were no rules to check.' : 'Validation has not been run on this file yet.'}
                </p>
              )}
              {profileData.rules?.map((rule, idx) => (
                <div key={idx} className="px-6 py-4 flex items-center justify-between hover:bg-slate-800/30 transition">
                  <div className="flex items-center gap-3">
                    {rule.passed ? (
                      <CheckCircle2 className="h-5 w-5 text-emerald-400 shrink-0" />
                    ) : (
                      <XCircle className="h-5 w-5 text-rose-400 shrink-0" />
                    )}
                    <div>
                      <span className="font-semibold text-slate-200">{rule.description}</span>
                      <p className="text-[11px] text-slate-500 font-mono mt-0.5">Rule ID: {rule.id}</p>
                      {rule.error_message && <p className="text-[11px] text-rose-300 mt-0.5">{rule.error_message}</p>}
                    </div>
                  </div>
                  <div>
                    {rule.passed ? (
                      <span className="px-2.5 py-1 rounded bg-emerald-500/10 text-emerald-400 font-semibold border border-emerald-500/20">
                        PASSED
                      </span>
                    ) : (
                      <span className="px-2.5 py-1 rounded bg-rose-500/10 text-rose-400 font-semibold border border-rose-500/20">
                        {/* A missing column or bad pattern fails without counting violations */}
                        {rule.violations_count > 0
                          ? `${rule.violations_count} VIOLATION${rule.violations_count > 1 ? 'S' : ''}`
                          : 'FAILED'}
                      </span>
                    )}
                  </div>
                </div>
              ))}
            </div>
          </div>
        )}
      </main>

      {/* Footer */}
      <footer className="border-t border-slate-800/80 py-4 px-6 text-center text-xs text-slate-500">
        DataSentry — Open-Source All-in-One Data Quality Platform • Ready for Social Winter of Code (SWOC)
      </footer>
    </div>
  );
}
