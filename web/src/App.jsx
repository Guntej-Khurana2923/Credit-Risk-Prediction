import { useEffect, useMemo, useRef, useState } from 'react'
import { scoreApplicant } from './model.js'
import {
  Bar, BarChart, CartesianGrid, Cell, Legend, Line, LineChart, ResponsiveContainer,
  Tooltip, XAxis, YAxis, ReferenceLine,
} from 'recharts'

// ---------------------------------------------------------------------------
// Configuration
// ---------------------------------------------------------------------------
const REPO_URL = import.meta.env.VITE_REPO_URL || 'https://github.com/Guntej-Khurana2923/Credit-Risk-Prediction'
const LINKEDIN_URL = 'https://www.linkedin.com/in/guntej-singh-khurana'

const COLORS = {
  blue: '#4A90E2', pink: '#FF69B4', green: '#22C55E', orange: '#F59E0B', red: '#EF4444', grid: '#4B5563', axis: '#9CA3AF',
}
const MODEL_COLORS = { logistic_regression: '#A78BFA', random_forest: '#34D399', xgboost: '#4A90E2' }
const TIER_COLORS = ['#22C55E', '#84CC16', '#F59E0B', '#F97316', '#EF4444']
const tooltipStyle = { backgroundColor: '#1F2937', borderColor: '#374151', color: '#E5E7EB' }

const pct = (x, d = 1) => (x == null ? '–' : `${Number(x).toFixed(d)}%`)

// ---------------------------------------------------------------------------
// Shared components
// ---------------------------------------------------------------------------
const Card = ({ children, className = '', delay = '0s' }) => (
  <div
    className={`bg-gradient-to-br from-gray-800 to-gray-700 rounded-2xl p-6 shadow-card border border-gray-700 animate-slide-up ${className}`}
    style={{ animationDelay: delay }}
  >
    {children}
  </div>
)

const MetricCard = ({ title, value, description, delay }) => (
  <Card className="text-center flex flex-col items-center justify-center !p-4" delay={delay}>
    <h4 className="text-sm font-semibold text-gray-300 mb-1">{title}</h4>
    <p className="text-3xl font-bold text-blue-400 mb-1">{value}</p>
    <p className="text-gray-400 text-xs">{description}</p>
  </Card>
)

const SectionTitle = ({ children, sub }) => (
  <>
    <h3 className="text-xl font-semibold text-gray-50 mb-1">{children}</h3>
    {sub && <p className="text-gray-400 text-sm mb-4">{sub}</p>}
  </>
)

const DroneLoader = () => (
  <div className="relative w-36 h-36 flex items-center justify-center animate-drone-hover">
    <svg width="100%" height="100%" viewBox="0 0 150 150" fill="none">
      <defs>
        <linearGradient id="bodyGradient" x1="50" y1="25" x2="100" y2="125" gradientUnits="userSpaceOnUse">
          <stop stopColor="#4B5563" /><stop offset="1" stopColor="#1F2937" />
        </linearGradient>
      </defs>
      {[[30, 15], [120, 15], [30, 135], [120, 135]].map(([x, y]) => (
        <g key={`${x}-${y}`}>
          <line x1="75" y1={y < 75 ? 30 : 120} x2={x} y2={y} stroke="#6B7280" strokeWidth="4" strokeLinecap="round" />
          <circle cx={x} cy={y} r="8" fill="#2C5282" />
          <ellipse className="propeller" cx={x} cy={y} rx="25" ry="5" fill="#A7F3D0" opacity="0.7" />
        </g>
      ))}
      <path d="M75 25 L100 40 L100 110 L75 125 L50 110 L50 40 Z" fill="url(#bodyGradient)" stroke="#1F2937" strokeWidth="3" />
      <circle cx="75" cy="45" r="7" fill="#F59E0B" />
      <circle cx="75" cy="45" r="3" fill="#FFD700" />
    </svg>
  </div>
)

const RiskMeter = ({ value, tierIndex, label }) => {
  const c = 2 * Math.PI * 45
  const offset = c - (Math.min(100, value) / 100) * c
  const color = TIER_COLORS[tierIndex] ?? COLORS.axis
  return (
    <div className="relative w-36 h-36 mx-auto">
      <svg className="w-full h-full" viewBox="0 0 100 100">
        <circle stroke="#374151" strokeWidth="10" fill="transparent" r="45" cx="50" cy="50" />
        <circle
          stroke={color} strokeWidth="10" strokeLinecap="round" fill="transparent" r="45" cx="50" cy="50"
          strokeDasharray={c} strokeDashoffset={offset} transform="rotate(-90 50 50)"
          style={{ transition: 'stroke-dashoffset 1s ease-out' }}
        />
      </svg>
      <div className="absolute inset-0 flex flex-col items-center justify-center">
        <span className="text-2xl font-bold" style={{ color }}>{value.toFixed(1)}%</span>
        <span className="text-xs text-gray-300">{label}</span>
      </div>
    </div>
  )
}

const Field = ({ label, children, hint }) => (
  <div>
    <label className="block text-sm font-medium text-gray-300 mb-1">{label}</label>
    {children}
    {hint && <p className="text-xs text-gray-500 mt-1">{hint}</p>}
  </div>
)
const inputCls =
  'block w-full px-4 py-2 bg-gray-700 border border-gray-600 rounded-lg text-gray-50 focus:outline-none focus:ring-2 focus:ring-blue-400'

const NumberInput = ({ value, onChange, ...rest }) => (
  <input type="number" className={inputCls} value={value} onChange={(e) => onChange(e.target.value === '' ? '' : Number(e.target.value))} {...rest} />
)
const Select = ({ value, onChange, options, format = (o) => o }) => (
  <select className={inputCls} value={value} onChange={(e) => onChange(e.target.value)}>
    {options.map((o) => <option key={o} value={o}>{format(o)}</option>)}
  </select>
)
const titleCase = (s) => s.replace(/_/g, ' ').replace(/\b\w/g, (c) => c.toUpperCase())

// ---------------------------------------------------------------------------
// Risk assessment page
// ---------------------------------------------------------------------------
const MAIN_FIELDS = ['fico_range_low', 'annual_inc', 'loan_amnt', 'term', 'dti', 'emp_length_yrs', 'home_ownership', 'purpose', 'inq_last_6mths', 'revol_util']
const ADVANCED_FIELDS = ['delinq_2yrs', 'pub_rec', 'open_acc', 'total_acc', 'revol_bal', 'verification_status', 'addr_state', 'application_type']

function initialForm(metrics) {
  const d = metrics.form.defaults
  const f = {}
  for (const [k, v] of Object.entries(d)) {
    if (typeof v !== 'number') f[k] = v
    else f[k] = Math.abs(v) >= 1000 ? Math.round(v / 100) * 100 : Math.round(v * 10) / 10
  }
  return f
}

function explain(result) {
  // Lower-case the first letter unless the word is an acronym (keeps "FICO score").
  const lc = (s) => s.replace(/^([A-Z])(?=[a-z])/, (c) => c.toLowerCase())
  const cap = (s) => s.charAt(0).toUpperCase() + s.slice(1)
  const list = (xs) => (xs.length > 1 ? `${xs.slice(0, -1).join(', ')} and ${xs[xs.length - 1]}` : xs[0])
  const up = result.drivers.filter((d) => d.shap > 0).slice(0, 3).map((d) => lc(d.feature))
  const down = result.drivers.filter((d) => d.shap < 0).slice(0, 2).map((d) => lc(d.feature))
  const parts = []
  if (up.length) parts.push(`${cap(list(up))} ${up.length > 1 ? 'push' : 'pushes'} this applicant's risk up the most.`)
  if (down.length) parts.push(`${cap(list(down))} ${down.length > 1 ? 'pull' : 'pulls'} it down.`)
  return parts.join(' ')
}

function RiskAssessmentPage({ metrics }) {
  const [form, setForm] = useState(() => initialForm(metrics))
  const [showAdvanced, setShowAdvanced] = useState(false)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')
  const [result, setResult] = useState(null)
  const modelCache = useRef(null)
  const opts = metrics.form.options
  const set = (k) => (v) => setForm((f) => ({ ...f, [k]: v }))
  const cutoff = metrics.cutoff_example

  const submit = async (e) => {
    e.preventDefault()
    setLoading(true); setError(''); setResult(null)
    try {
      // The model runs in the browser: the trees and preprocessing are loaded once from model.json.
      if (!modelCache.current) {
        const res = await fetch('./data/model.json')
        if (!res.ok) throw new Error(`model.json: HTTP ${res.status}`)
        modelCache.current = await res.json()
      }
      const r = scoreApplicant(modelCache.current, form)
      setResult({
        probability_of_default: r.probability,
        risk_tier: r.tier,
        tier_index: r.tierIndex,
        tier_observed_default_rate: metrics.risk_tiers[r.tierIndex].observed_default_rate,
        drivers: r.drivers,
      })
    } catch (err) {
      setError(`Could not load the model. ${err.message}`)
    } finally {
      setLoading(false)
    }
  }

  const renderField = (k) => {
    const label = metrics.form.readable[k] || k
    if (opts[k]) {
      const fmt = k === 'term' ? (o) => o : titleCase
      return <Field key={k} label={label}><Select value={form[k]} onChange={set(k)} options={opts[k]} format={fmt} /></Field>
    }
    if (k === 'emp_length_yrs') {
      return (
        <Field key={k} label={label}>
          <Select value={String(form[k])} onChange={(v) => set(k)(Number(v))} options={Array.from({ length: 11 }, (_, i) => String(i))}
            format={(o) => (o === '0' ? '< 1 year' : o === '10' ? '10+ years' : `${o} year${o === '1' ? '' : 's'}`)} />
        </Field>
      )
    }
    const hints = { dti: 'Percent, e.g. 18 = 18%', revol_util: 'Percent of revolving credit used', fico_range_low: '300–850' }
    return <Field key={k} label={label} hint={hints[k]}><NumberInput value={form[k]} onChange={set(k)} /></Field>
  }

  return (
    <div className="flex flex-col lg:flex-row gap-8 w-full max-w-6xl">
      <Card className="flex-1 !p-8">
        <h2 className="text-2xl font-bold text-gray-50 mb-2">Assess Loan Risk</h2>
        <p className="text-gray-300 mb-6 text-sm">
          Enter a hypothetical applicant. The borrower-only XGBoost model runs right here in your browser and
          returns a probability of default, a risk tier and the SHAP drivers behind the score. Fields start at the
          training-set median.
        </p>
        <form onSubmit={submit} className="space-y-4">
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">{MAIN_FIELDS.filter((k) => k in form).map(renderField)}</div>
          <button type="button" onClick={() => setShowAdvanced((s) => !s)} className="text-sm text-blue-300 hover:text-blue-200">
            {showAdvanced ? '▾ Hide' : '▸ Show'} credit-file details
          </button>
          {showAdvanced && <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">{ADVANCED_FIELDS.filter((k) => k in form).map(renderField)}</div>}
          <div className="flex gap-4 pt-2">
            <button type="submit" disabled={loading}
              className="flex-1 py-3 rounded-xl font-semibold text-white bg-gradient-to-r from-blue-600 to-purple-700 hover:from-blue-700 hover:to-purple-800 disabled:opacity-50">
              {loading ? 'Assessing…' : 'Assess Risk'}
            </button>
            <button type="button" onClick={() => { setForm(initialForm(metrics)); setResult(null); setError('') }}
              className="flex-1 py-3 rounded-xl font-semibold text-gray-300 bg-gray-800 border border-gray-600 hover:bg-gray-700">
              Reset Form
            </button>
          </div>
          {error && <p className="text-red-400 text-sm">{error}</p>}
        </form>
      </Card>

      <Card className="flex-1 !p-8 relative min-h-[500px]" delay="0.1s">
        {loading && (
          <div className="absolute inset-0 bg-gray-800/80 backdrop-blur-md flex flex-col items-center justify-center rounded-2xl z-10">
            <DroneLoader />
            <p className="mt-4 text-gray-200 text-lg font-medium">Calculating risk…</p>
          </div>
        )}
        {!result && !loading && (
          <div className="flex flex-col items-center justify-center h-full text-center text-gray-400">
            <p className="text-2xl font-semibold text-gray-300 mb-2">Risk analysis appears here</p>
            <p>Fill out the form and click “Assess Risk”.</p>
          </div>
        )}
        {result && !loading && (
          <div className="space-y-6 animate-fade-in">
            <div className="text-center">
              <h3 className="text-lg font-semibold text-gray-50 mb-3">Probability of default</h3>
              <RiskMeter value={result.probability_of_default * 100} tierIndex={result.tier_index} label={`${result.risk_tier} risk`} />
              <p className="text-gray-300 text-sm mt-3">
                Test-set loans in the <b>{result.risk_tier}</b> tier defaulted at <b>{pct(result.tier_observed_default_rate)}</b>{' '}
                (portfolio average {pct(cutoff.default_rate_all)}).
              </p>
              <p className="text-gray-500 text-xs mt-1">
                Scores are relative rankings: class weighting during training inflates raw probabilities, so compare tiers, not the raw %.
              </p>
            </div>

            <div>
              <SectionTitle sub="SHAP contribution to this applicant's score (log-odds). Red raises risk, green lowers it.">
                What drives this score
              </SectionTitle>
              <div className="space-y-2">
                {result.drivers.map((d) => {
                  const max = Math.max(...result.drivers.map((x) => Math.abs(x.shap)))
                  return (
                    <div key={d.key} className="flex items-center text-sm">
                      <span className="w-40 text-gray-300 truncate">{d.feature}</span>
                      <div className="flex-1 bg-gray-600 rounded-full h-2.5 overflow-hidden">
                        <div className="h-full rounded-full" style={{ width: `${(Math.abs(d.shap) / max) * 100}%`, background: d.shap > 0 ? COLORS.red : COLORS.green }} />
                      </div>
                      <span className={`ml-3 w-14 text-right font-semibold ${d.shap > 0 ? 'text-red-400' : 'text-green-400'}`}>
                        {d.shap > 0 ? '+' : ''}{d.shap.toFixed(2)}
                      </span>
                    </div>
                  )
                })}
              </div>
              <p className="text-gray-300 text-sm mt-3">{explain(result)}</p>
            </div>

            <div className="bg-gray-800/60 rounded-xl p-4 border border-gray-700">
              <h4 className="font-semibold text-gray-100 mb-1">How a lender could use the tiers</h4>
              <p className="text-gray-300 text-sm">
                Back-tested on held-out loans, declining only the “Very high” tier would approve {pct(cutoff.approval_rate)} of
                applicants and lower the default rate from {pct(cutoff.default_rate_all)} to {pct(cutoff.default_rate_approved)},
                avoiding {pct(cutoff.defaults_avoided_share)} of all defaults. Illustrative only: it ignores interest income and loss severity.
              </p>
            </div>
          </div>
        )}
      </Card>
    </div>
  )
}

// ---------------------------------------------------------------------------
// Data insights page
// ---------------------------------------------------------------------------
const RateBar = ({ data, height = 300, horizontal = false, color = COLORS.pink }) => (
  <ResponsiveContainer width="100%" height={height}>
    {horizontal ? (
      <BarChart data={data} layout="vertical" margin={{ left: 40, right: 20 }}>
        <CartesianGrid strokeDasharray="3 3" stroke={COLORS.grid} horizontal={false} />
        <XAxis type="number" stroke={COLORS.axis} unit="%" />
        <YAxis type="category" dataKey="name" stroke={COLORS.axis} width={130} tickFormatter={titleCase} tick={{ fontSize: 12 }} />
        <Tooltip contentStyle={tooltipStyle} formatter={(v, n, p) => [`${v}% (${p.payload.loans.toLocaleString()} loans)`, 'Default rate']} />
        <Bar isAnimationActive={false} dataKey="default_rate" fill={color} />
      </BarChart>
    ) : (
      <BarChart data={data}>
        <CartesianGrid strokeDasharray="3 3" stroke={COLORS.grid} />
        <XAxis dataKey="name" stroke={COLORS.axis} tick={{ fontSize: 12 }} />
        <YAxis stroke={COLORS.axis} unit="%" />
        <Tooltip contentStyle={tooltipStyle} formatter={(v, n, p) => [`${v}% (${p.payload.loans.toLocaleString()} loans)`, 'Default rate']} />
        <Bar isAnimationActive={false} dataKey="default_rate" fill={color} />
      </BarChart>
    )}
  </ResponsiveContainer>
)

const DIST_TITLES = {
  fico_range_low: 'FICO score', int_rate: 'Interest rate', dti: 'Debt-to-income (%)', revol_util: 'Revolving utilization', inq_last_6mths: 'Credit inquiries (6 mo)',
}

function DataInsightsPage({ insights }) {
  const k = insights.kpis
  return (
    <div className="w-full max-w-6xl space-y-8">
      <Card className="text-center">
        <h2 className="text-3xl font-bold text-gray-50 mb-3">Data Insights: LendingClub Loans</h2>
        <p className="text-gray-300">
          Exploratory analysis of {k.loans.toLocaleString()} resolved loans (fully paid or defaulted). Loans still running were excluded.
        </p>
      </Card>
      <div className={`grid grid-cols-2 ${k.avg_fico != null ? 'lg:grid-cols-4' : 'lg:grid-cols-3'} gap-6`}>
        <MetricCard title="Resolved loans" value={k.loans.toLocaleString()} description="Fully paid or defaulted" delay="0.05s" />
        <MetricCard title="Default rate" value={pct(k.default_rate, 2)} description="Charged off, defaulted or 31–120 days late" delay="0.1s" />
        <MetricCard title="Average loan" value={`$${k.avg_loan_amount.toLocaleString()}`} description="Mean amount requested" delay="0.15s" />
        {k.avg_fico != null && <MetricCard title="Average FICO" value={k.avg_fico} description="Lower bound of FICO range" delay="0.2s" />}
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <Card><SectionTitle sub="LendingClub's own grade separates risk cleanly, A to G.">Default rate by grade</SectionTitle><RateBar data={insights.by_grade} /></Card>
        <Card><SectionTitle sub="Longer loans leave more time for something to go wrong.">Default rate by term</SectionTitle><RateBar data={insights.by_term} color={COLORS.blue} /></Card>
        <Card><SectionTitle sub="Purposes with at least 100 loans.">Default rate by loan purpose</SectionTitle><RateBar data={insights.by_purpose} horizontal height={380} /></Card>
        <Card>
          <SectionTitle sub="Home ownership and employment length">Default rate by borrower profile</SectionTitle>
          <RateBar data={insights.by_home_ownership} height={160} color={COLORS.blue} />
          <RateBar data={insights.by_emp_length} height={200} color={COLORS.blue} />
        </Card>
      </div>

      <Card>
        <SectionTitle sub="Loan counts by outcome in each band; hover to see the default rate.">Key features: paid vs defaulted</SectionTitle>
        <div className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-3 gap-6">
          {Object.entries(insights.distributions).map(([key, data]) => (
            <div key={key} className="h-72">
              <h4 className="text-base font-semibold text-gray-100 mb-2">{DIST_TITLES[key]}</h4>
              <ResponsiveContainer width="100%" height="90%">
                <BarChart data={data}>
                  <CartesianGrid strokeDasharray="3 3" stroke={COLORS.grid} />
                  <XAxis dataKey="name" stroke={COLORS.axis} tick={{ fontSize: 11 }} />
                  <YAxis stroke={COLORS.axis} tick={{ fontSize: 11 }} />
                  <Tooltip contentStyle={tooltipStyle}
                    labelFormatter={(l, p) => `${l} · default rate ${p?.[0]?.payload?.default_rate ?? '–'}%`} />
                  <Legend />
                  <Bar isAnimationActive={false} dataKey="paid" name="Paid" stackId="a" fill={COLORS.blue} />
                  <Bar isAnimationActive={false} dataKey="defaulted" name="Defaulted" stackId="a" fill={COLORS.pink} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          ))}
        </div>
      </Card>

      <Card>
        <SectionTitle sub="Pearson correlation of each numeric feature with the default flag.">Correlation with default</SectionTitle>
        <ResponsiveContainer width="100%" height={420}>
          <BarChart data={insights.correlation_with_default} layout="vertical" margin={{ left: 60, right: 20 }}>
            <CartesianGrid strokeDasharray="3 3" stroke={COLORS.grid} horizontal={false} />
            <XAxis type="number" stroke={COLORS.axis} domain={[-0.4, 0.4]} />
            <YAxis type="category" dataKey="feature" stroke={COLORS.axis} width={150} tick={{ fontSize: 12 }} />
            <Tooltip contentStyle={tooltipStyle} />
            <ReferenceLine x={0} stroke={COLORS.axis} />
            <Bar isAnimationActive={false} dataKey="corr" name="Correlation">
              {insights.correlation_with_default.map((d) => <Cell key={d.feature} fill={d.corr >= 0 ? COLORS.pink : COLORS.blue} />)}
            </Bar>
          </BarChart>
        </ResponsiveContainer>
      </Card>
    </div>
  )
}

// ---------------------------------------------------------------------------
// Model performance page
// ---------------------------------------------------------------------------
function ModelPerformancePage({ metrics }) {
  const [fsKey, setFsKey] = useState('full')
  const fs = metrics.feature_sets[fsKey]
  const models = Object.entries(fs.models)
  const best = models.reduce((a, b) => (b[1].roc_auc > a[1].roc_auc ? b : a))
  const shapData = metrics.shap_importance[fsKey].slice(0, 10)
  const split = metrics.split

  const rows = [
    ['ROC-AUC', 'roc_auc', (v) => v.toFixed(3)],
    ['PR-AUC', 'pr_auc', (v) => v.toFixed(3)],
    ['KS statistic', 'ks', (v) => v.toFixed(3)],
    ['Recall (defaults)', 'recall_default', (v) => pct(v * 100)],
    ['Precision (defaults)', 'precision_default', (v) => pct(v * 100)],
    ['Accuracy', 'accuracy', (v) => pct(v * 100)],
    ['Brier score', 'brier', (v) => v.toFixed(3)],
  ]

  return (
    <div className="w-full max-w-6xl space-y-8">
      <Card className="text-center">
        <h2 className="text-3xl font-bold text-gray-50 mb-3">Model Performance</h2>
        <p className="text-gray-300">
          Three classifiers on the same stratified 80/20 split ({split.train_rows.toLocaleString()} train /{' '}
          {split.test_rows.toLocaleString()} test loans, {pct(split.test_default_rate)} defaults). All numbers are
          measured on the held-out test set.
        </p>
        <div className="inline-flex mt-5 rounded-xl bg-gray-900/60 p-1 border border-gray-600">
          {Object.entries(metrics.feature_sets).map(([k, v]) => (
            <button key={k} onClick={() => setFsKey(k)}
              className={`px-4 py-2 rounded-lg text-sm font-medium ${fsKey === k ? 'bg-blue-600 text-white' : 'text-gray-300 hover:text-white'}`}>
              {v.label}
            </button>
          ))}
        </div>
      </Card>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <Card>
          <SectionTitle sub={`Best ROC-AUC: ${best[1].label} (${best[1].roc_auc.toFixed(3)}). Threshold 0.5 for recall, precision and accuracy.`}>
            Model comparison
          </SectionTitle>
          <table className="w-full text-sm">
            <thead>
              <tr className="text-gray-400 border-b border-gray-600">
                <th className="text-left py-2">Metric</th>
                {models.map(([k, m]) => <th key={k} className="text-right py-2" style={{ color: MODEL_COLORS[k] }}>{m.label}</th>)}
              </tr>
            </thead>
            <tbody>
              {rows.map(([label, key, fmt]) => (
                <tr key={key} className="border-b border-gray-700/60 text-gray-200">
                  <td className="py-2 text-gray-300">{label}</td>
                  {models.map(([k, m]) => <td key={k} className="text-right py-2 font-mono">{fmt(m[key])}</td>)}
                </tr>
              ))}
            </tbody>
          </table>
          <p className="text-gray-400 text-xs mt-3">
            Accuracy sits below the {pct(100 - split.test_default_rate, 0)} you would get by predicting “no default” for everyone.
            That is deliberate: class weighting (scale_pos_weight {split.scale_pos_weight}) trades accuracy for catching defaults,
            so ROC-AUC and recall are the metrics that matter.
          </p>
        </Card>

        <Card>
          <SectionTitle sub="True positive rate vs false positive rate across all thresholds, on the test set.">ROC curves</SectionTitle>
          <ResponsiveContainer width="100%" height={340}>
            <LineChart margin={{ top: 10, right: 20, bottom: 20 }}>
              <CartesianGrid strokeDasharray="3 3" stroke={COLORS.grid} />
              <XAxis type="number" dataKey="fpr" domain={[0, 1]} stroke={COLORS.axis} label={{ value: 'False positive rate', position: 'insideBottom', offset: -10, fill: COLORS.axis }} />
              <YAxis type="number" domain={[0, 1]} stroke={COLORS.axis} label={{ value: 'True positive rate', angle: -90, position: 'insideLeft', fill: COLORS.axis }} />
              <Tooltip contentStyle={tooltipStyle} />
              <Legend verticalAlign="top" />
              <Line data={[{ fpr: 0, tpr: 0 }, { fpr: 1, tpr: 1 }]} dataKey="tpr" name="Random" stroke={COLORS.axis} strokeDasharray="4 4" dot={false} />
              {models.map(([k, m]) => (
                <Line key={k} data={m.roc_curve} dataKey="tpr" name={`${m.label} (${m.roc_auc.toFixed(3)})`} stroke={MODEL_COLORS[k]} strokeWidth={2} dot={false} />
              ))}
            </LineChart>
          </ResponsiveContainer>
        </Card>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <Card>
          <SectionTitle sub="Mean |SHAP value| for the XGBoost model, summed across one-hot columns of each feature.">
            What the model relies on
          </SectionTitle>
          <ResponsiveContainer width="100%" height={360}>
            <BarChart data={shapData} layout="vertical" margin={{ left: 40, right: 20 }}>
              <CartesianGrid strokeDasharray="3 3" stroke={COLORS.grid} horizontal={false} />
              <XAxis type="number" stroke={COLORS.axis} />
              <YAxis type="category" dataKey="feature" stroke={COLORS.axis} width={150} tick={{ fontSize: 12 }} />
              <Tooltip contentStyle={tooltipStyle} />
              <Bar isAnimationActive={false} dataKey="mean_abs_shap" name="Mean |SHAP|" fill={COLORS.blue} />
            </BarChart>
          </ResponsiveContainer>
        </Card>

        <Card>
          <SectionTitle sub="Served model (borrower-only XGBoost). Quintile cut-offs set on training scores, applied to test loans.">
            Risk tiers on held-out loans
          </SectionTitle>
          <ResponsiveContainer width="100%" height={260}>
            <BarChart data={metrics.risk_tiers}>
              <CartesianGrid strokeDasharray="3 3" stroke={COLORS.grid} />
              <XAxis dataKey="tier" stroke={COLORS.axis} />
              <YAxis stroke={COLORS.axis} unit="%" />
              <Tooltip contentStyle={tooltipStyle} formatter={(v, n, p) => [`${v}% (${p.payload.share_of_loans}% of loans)`, 'Observed default rate']} />
              <ReferenceLine y={metrics.cutoff_example.default_rate_all} stroke={COLORS.axis} strokeDasharray="4 4" />
              <Bar isAnimationActive={false} dataKey="observed_default_rate" name="Observed default rate">
                {metrics.risk_tiers.map((t, i) => <Cell key={t.tier} fill={TIER_COLORS[i]} />)}
              </Bar>
            </BarChart>
          </ResponsiveContainer>
          <p className="text-gray-300 text-sm mt-3">
            Declining only the “Very high” tier approves {pct(metrics.cutoff_example.approval_rate)} of applicants and cuts the
            default rate from {pct(metrics.cutoff_example.default_rate_all)} to {pct(metrics.cutoff_example.default_rate_approved)}.
            The dashed line is the portfolio average.
          </p>
        </Card>
      </div>
    </div>
  )
}

// ---------------------------------------------------------------------------
// About page
// ---------------------------------------------------------------------------
function AboutPage({ metrics }) {
  const d = metrics.data
  const full = metrics.feature_sets.full.models.xgboost.roc_auc
  const borrower = metrics.feature_sets.borrower.models.xgboost.roc_auc
  return (
    <div className="w-full max-w-4xl space-y-8">
      <Card className="!p-8">
        <h2 className="text-3xl font-bold text-gray-50 mb-4">About this project</h2>
        <p className="text-gray-300 mb-4">
          An end-to-end credit risk project built by Guntej Singh Khurana (BITS Pilani, Goa): data cleaning and leakage
          removal in Python, a comparison of three classifiers, SHAP explanations, score-based risk tiers, a FastAPI
          scoring service and this React dashboard.
        </p>
        <ul className="list-disc list-inside text-gray-300 space-y-2 text-sm">
          <li><b>Data:</b> LendingClub accepted loans issued {d.issue_date_range?.[0]?.slice(0, 4)}–{d.issue_date_range?.[1]?.slice(0, 4)} ({d.raw_rows.toLocaleString()} loans). Of the {d.resolved_rows_available.toLocaleString()} that had finished (paid off or defaulted), a random {d.resolved_rows.toLocaleString()} were used.</li>
          <li><b>Target:</b> charged off, defaulted or 31–120 days late = 1; fully paid = 0.</li>
          <li><b>Leakage:</b> only fields known at origination are used; payments, recoveries, settlements and later FICO pulls are excluded.</li>
          <li><b>Models:</b> Logistic Regression, Random Forest and XGBoost, all class-weighted, on a stratified 80/20 split.</li>
          <li><b>LendingClub pricing:</b> with interest rate and grade, XGBoost reaches ROC-AUC {full.toFixed(3)}; on borrower data alone, {borrower.toFixed(3)}. The dashboard scores with the borrower-only model, since a lender's own rate is an output of its risk view, not an input.</li>
        </ul>
      </Card>
      <Card className="!p-8">
        <h3 className="text-xl font-semibold text-gray-50 mb-3">Limitations</h3>
        <ul className="list-disc list-inside text-gray-300 space-y-2 text-sm">
          <li>The train/test split is random, not out-of-time; a production model would be validated on later loan vintages.</li>
          <li>Loans issued in 2016–2018 are under-represented among finished loans, because many were still running when the data was published.</li>
          <li>Class weighting inflates raw probabilities; tiers rank risk but the % is not a calibrated PD.</li>
          <li>The cut-off example ignores interest income and loss given default.</li>
        </ul>
      </Card>
      <div className="flex flex-wrap justify-center gap-4">
        <a href={REPO_URL} target="_blank" rel="noreferrer" className="px-6 py-3 rounded-xl font-semibold text-white bg-gradient-to-r from-blue-600 to-purple-700">GitHub repository</a>
        <a href={LINKEDIN_URL} target="_blank" rel="noreferrer" className="px-6 py-3 rounded-xl font-semibold text-white bg-gradient-to-r from-blue-600 to-purple-700">LinkedIn</a>
      </div>
    </div>
  )
}

// ---------------------------------------------------------------------------
// App shell
// ---------------------------------------------------------------------------
const PAGES = [
  ['risk', 'Risk Assessment'],
  ['insights', 'Data Insights'],
  ['performance', 'Model Performance'],
  ['about', 'About'],
]

export default function App() {
  const [page, setPage] = useState('risk')
  const [metrics, setMetrics] = useState(null)
  const [insights, setInsights] = useState(null)
  const [loadError, setLoadError] = useState('')

  useEffect(() => {
    Promise.all([fetch('./data/metrics.json'), fetch('./data/insights.json')])
      .then(async ([m, i]) => {
        if (!m.ok || !i.ok) throw new Error('Run the training pipeline to create web/public/data/*.json')
        setMetrics(await m.json()); setInsights(await i.json())
      })
      .catch((e) => setLoadError(e.message))
  }, [])

  const body = useMemo(() => {
    if (loadError) return <p className="text-red-400">{loadError}</p>
    if (!metrics || !insights) return <DroneLoader />
    if (page === 'risk') return <RiskAssessmentPage metrics={metrics} />
    if (page === 'insights') return <DataInsightsPage insights={insights} />
    if (page === 'performance') return <ModelPerformancePage metrics={metrics} />
    return <AboutPage metrics={metrics} />
  }, [page, metrics, insights, loadError])

  return (
    <div className="min-h-screen bg-gradient-to-br from-gray-950 to-gray-800 flex flex-col text-gray-50">
      <header className="sticky top-0 z-50 bg-gray-900/60 backdrop-blur-md border-b border-gray-700 py-4 px-6 flex flex-wrap gap-4 justify-between items-center">
        <h1 className="text-xl font-extrabold tracking-tight">CreditGuard</h1>
        <nav className="flex gap-6">
          {PAGES.map(([key, label]) => (
            <button key={key} onClick={() => setPage(key)}
              className={`text-sm font-medium pb-1 border-b-2 ${page === key ? 'text-blue-300 border-blue-400' : 'text-gray-400 border-transparent hover:text-blue-300'}`}>
              {label}
            </button>
          ))}
        </nav>
      </header>
      <main className="flex-grow flex justify-center p-4 lg:p-8">{body}</main>
      <footer className="text-center text-gray-500 text-xs pb-6">
        Built on public LendingClub data for educational purposes; not a lending tool.
      </footer>
    </div>
  )
}
