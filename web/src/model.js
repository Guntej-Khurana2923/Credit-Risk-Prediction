// In-browser scoring for the exported XGBoost model (see pipeline/export_browser_model.py).
// Reproduces the scikit-learn preprocessing, sums the trees for the log-odds, and computes
// exact TreeSHAP values (Lundberg et al., 2018, Algorithm 2) so the dashboard needs no server.

const f32 = Math.fround

/** Build the model's input vector exactly as scikit-learn's ColumnTransformer would. */
export function buildFeatures(model, input) {
  const x = new Array(model.feature_names.length).fill(0)
  model.numeric.forEach((spec, i) => {
    const v = input[spec.name]
    x[i] = v === '' || v == null || Number.isNaN(Number(v)) ? spec.median : Number(v)
  })
  for (const spec of model.categorical) {
    const raw = input[spec.name]
    const value = raw === '' || raw == null ? spec.mode : String(raw)
    const col = spec.columns[value]
    if (col !== undefined) x[col] = 1 // unseen categories stay all-zero (handle_unknown="ignore")
  }
  return x
}

function nextNode(tree, node, x) {
  const v = x[tree.f[node]]
  if (Number.isNaN(v)) return tree.miss[node]
  // XGBoost compares in float32: go "yes" when value < threshold.
  return f32(v) < f32(tree.t[node]) ? tree.yes[node] : tree.no[node]
}

function treeValue(tree, x) {
  let node = 0
  while (tree.f[node] !== -1) node = nextNode(tree, node, x)
  return tree.v[node]
}

// ---------------------------------------------------------------- TreeSHAP ---
function extend(path, pz, po, pi) {
  const m = path.map((e) => ({ ...e }))
  const l = m.length
  m.push({ d: pi, z: pz, o: po, w: l === 0 ? 1 : 0 })
  for (let i = l - 1; i >= 0; i--) {
    m[i + 1].w += (po * m[i].w * (i + 1)) / (l + 1)
    m[i].w = (pz * m[i].w * (l - i)) / (l + 1)
  }
  return m
}

function unwind(path, i) {
  const m = path.map((e) => ({ ...e }))
  const l = m.length - 1
  const { o, z } = m[i]
  let n = m[l].w
  for (let j = l - 1; j >= 0; j--) {
    if (o !== 0) {
      const t = m[j].w
      m[j].w = (n * (l + 1)) / ((j + 1) * o)
      n = t - (m[j].w * z * (l - j)) / (l + 1)
    } else {
      m[j].w = (m[j].w * (l + 1)) / (z * (l - j))
    }
  }
  for (let j = i; j < l; j++) {
    m[j].d = m[j + 1].d
    m[j].z = m[j + 1].z
    m[j].o = m[j + 1].o
  }
  m.pop()
  return m
}

function treeShap(tree, x, phi) {
  const recurse = (node, path, pz, po, pi) => {
    const m = extend(path, pz, po, pi)
    if (tree.f[node] === -1) {
      for (let i = 1; i < m.length; i++) {
        const w = unwind(m, i).reduce((s, e) => s + e.w, 0)
        phi[m[i].d] += w * (m[i].o - m[i].z) * tree.v[node]
      }
      return
    }
    const d = tree.f[node]
    const hot = nextNode(tree, node, x)
    const cold = hot === tree.yes[node] ? tree.no[node] : tree.yes[node]
    let iz = 1
    let io = 1
    let mm = m
    const k = m.findIndex((e, idx) => idx > 0 && e.d === d)
    if (k > 0) {
      iz = m[k].z
      io = m[k].o
      mm = unwind(m, k)
    }
    const c = tree.c[node]
    recurse(hot, mm, (iz * tree.c[hot]) / c, io, d)
    recurse(cold, mm, (iz * tree.c[cold]) / c, 0, d)
  }
  recurse(0, [], 1, 1, -1)
}

const sigmoid = (z) => 1 / (1 + Math.exp(-z))

/** Score one applicant: probability of default, risk tier and SHAP drivers per original feature. */
export function scoreApplicant(model, input, { topK = 6 } = {}) {
  const x = buildFeatures(model, input)
  let margin = model.base_margin
  const phi = new Array(x.length).fill(0)
  for (const tree of model.trees) {
    margin += treeValue(tree, x)
    treeShap(tree, x, phi)
  }
  const probability = sigmoid(margin)

  // Sum one-hot columns back to their original feature.
  const contrib = {}
  model.numeric.forEach((spec, i) => { contrib[spec.name] = phi[i] })
  for (const spec of model.categorical) {
    const cols = new Set(Object.values(spec.columns))
    contrib[spec.name] = [...cols].reduce((s, c) => s + phi[c], 0)
  }
  let tierIndex = 0
  while (tierIndex < model.tier_edges.length && probability >= model.tier_edges[tierIndex]) tierIndex++

  const drivers = Object.entries(contrib)
    .sort((a, b) => Math.abs(b[1]) - Math.abs(a[1]))
    .slice(0, topK)
    .map(([key, shap]) => ({ key, feature: model.readable[key] || key, shap, value: input[key] }))

  return { probability, margin, tierIndex, tier: model.tier_names[tierIndex], drivers, phi }
}
