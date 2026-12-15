// Checks that the in-browser model (src/model.js) gives the same results as Python/XGBoost
// on the reference applicants stored in model.json. Run: node scripts/check-model.mjs
import { readFileSync } from 'node:fs'
import { scoreApplicant } from '../src/model.js'
const model = JSON.parse(readFileSync(new URL('../public/data/model.json', import.meta.url)))
let maxP = 0, maxC = 0, tierOK = 0
for (const tc of model.test_cases) {
  const r = scoreApplicant(model, tc.input)
  maxP = Math.max(maxP, Math.abs(r.probability - tc.probability))
  tc.contribs.forEach((c, i) => { maxC = Math.max(maxC, Math.abs(r.phi[i] - c)) })
  const pyTier = model.tier_edges.filter((e) => tc.probability >= e).length
  if (pyTier === r.tierIndex) tierOK++
}
console.log(`cases=${model.test_cases.length} max|prob diff|=${maxP.toExponential(2)} max|SHAP diff|=${maxC.toExponential(2)} tiers match ${tierOK}/${model.test_cases.length}`)
const t = performance.now(); for (let i = 0; i < 20; i++) scoreApplicant(model, model.test_cases[i].input); console.log('ms per score', ((performance.now() - t) / 20).toFixed(1))
