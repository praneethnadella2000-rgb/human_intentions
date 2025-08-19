import express from 'express'
import cors from 'cors'
import morgan from 'morgan'
import axios from 'axios'
import { v4 as uuidv4 } from 'uuid'

const app = express()
app.use(cors())
app.use(express.json())
app.use(morgan('dev'))

const PY_INFER_URL = process.env.PY_INFER_URL || 'http://localhost:8000/infer'

// In-memory metrics store (demo)
const metrics = {
  totalRequests: 0,
  intentCounts: {},
  avgLatencyMs: 0,
}

app.get('/health', (req, res) => {
  res.json({ status: 'ok' })
})

app.post('/route', async (req, res) => {
  const { text } = req.body || {}
  if (!text) return res.status(400).json({ error: 'text required' })
  const started = Date.now()
  try {
    const { data } = await axios.post(PY_INFER_URL, { text, max_new_tokens: 32 })
    const latency = Date.now() - started
    metrics.totalRequests += 1
    metrics.avgLatencyMs = metrics.avgLatencyMs === 0 ? latency : (metrics.avgLatencyMs * 0.9 + latency * 0.1)
    metrics.intentCounts[data.intent] = (metrics.intentCounts[data.intent] || 0) + 1
    const routeId = uuidv4()
    const agent = routeAgent(data.intent)
    res.json({ routeId, intent: data.intent, intent_scores: data.intent_scores, agent, response: data.response, latencyMs: latency })
  } catch (e) {
    console.error(e.message)
    res.status(500).json({ error: 'routing failed' })
  }
})

app.get('/metrics', (req, res) => {
  res.json(metrics)
})

function routeAgent(intent) {
  // Simple mapping demo
  const map = {
    greet: 'greeter-agent',
    goodbye: 'farewell-agent',
    order_status: 'order-agent',
    cancel_order: 'order-agent',
    refund: 'billing-agent',
    change_address: 'profile-agent',
    password_reset: 'auth-agent',
    appointment_schedule: 'calendar-agent',
    faq_shipping: 'faq-agent',
    faq_return: 'faq-agent',
    payment_issue: 'billing-agent',
    escalate: 'human-agent',
  }
  return map[intent] || 'general-agent'
}

const port = process.env.PORT || 3001
app.listen(port, () => console.log(`server listening on :${port}`))

