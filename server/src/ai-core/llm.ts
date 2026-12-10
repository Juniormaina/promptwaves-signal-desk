import { GoogleGenAI } from '@google/genai';
import { z } from 'zod';

export const usage = { calls: 0, inputTokens: 0, outputTokens: 0, byProvider: {} as Record<string, number> };

interface Completion { text: string; inTok: number; outTok: number }
type Provider = { name: string; call: (o: CallOpts) => Promise<Completion> };
interface CallOpts { system: string; user: string; temperature: number; tier: 'fast' | 'judge' }

// Start with gemini-3.8-flash or gemini-4-hydrogen for your main test logic, and switch to
// gemini-3.5-flash-lite when running tight retry/test loops so you conserve quota.
// You can also inspect Usage and Logs in AI Studio as you test.
// ---- Models (override with env) ----
const GEMINI_FAST = process.env.GEMINI_MODEL_FAST ?? 'gemini-2.5-flash';
const GEMINI_JUDGE = process.env.GEMINI_MODEL_JUDGE ?? 'gemini-2.5-flash';
const COHERE_FAST = process.env.COHERE_MODEL_FAST ?? 'command-r7b-12-2024';
const COHERE_JUDGE = process.env.COHERE_MODEL_JUDGE ?? 'command-a-03-2025';

// ---- Gemini ----
let gemini: GoogleGenAI | null = null;
const geminiProvider: Provider = {
  name: 'gemini',
  async call({ system, user, temperature, tier }) {
    const apiKey = process.env.GEMINI_API_KEY;
    if (!apiKey) throw new Error('GEMINI_API_KEY not set');
    gemini ??= new GoogleGenAI({ apiKey });
    const res = await gemini.models.generateContent({
      model: tier === 'judge' ? GEMINI_JUDGE : GEMINI_FAST,
      contents: user,
      config: { systemInstruction: system, responseMimeType: 'application/json', temperature },
    });
    return { text: res.text ?? '', inTok: res.usageMetadata?.promptTokenCount ?? 0, outTok: res.usageMetadata?.candidatesTokenCount ?? 0 };
  },
};

// ---- Cohere (plain REST, v2 chat) ----
const cohereProvider: Provider = {
  name: 'cohere',
  async call({ system, user, temperature, tier }) {
    const key = process.env.COHERE_API_KEY;
    if (!key) throw new Error('COHERE_API_KEY not set');
    const r = await fetch('https://api.cohere.com/v2/chat', {
      method: 'POST',
      headers: { Authorization: `Bearer ${key}`, 'Content-Type': 'application/json' },
      body: JSON.stringify({
        model: tier === 'judge' ? COHERE_JUDGE : COHERE_FAST,
        messages: [{ role: 'system', content: system }, { role: 'user', content: user }],
        response_format: { type: 'json_object' },
        temperature,
      }),
    });
    if (!r.ok) throw new HttpError(r.status, `cohere ${r.status}: ${(await r.text()).slice(0, 200)}`);
    const j: any = await r.json();
    return {
      text: j.message?.content?.find((c: any) => c.type === 'text')?.text ?? j.message?.content?.[0]?.text ?? '',
      inTok: j.usage?.tokens?.input_tokens ?? 0,
      outTok: j.usage?.tokens?.output_tokens ?? 0,
    };
  },
};

class HttpError extends Error { constructor(public status: number, m: string) { super(m); } }

const ALL: Record<string, Provider> = { gemini: geminiProvider, cohere: cohereProvider };
/** LLM_PROVIDERS="gemini,cohere" = try Gemini first, fall back to Cohere. */
export function activeProviders(): Provider[] {
  const order = (process.env.LLM_PROVIDERS ?? 'gemini,cohere').split(',').map((s) => s.trim());
  const keyed = { gemini: !!process.env.GEMINI_API_KEY, cohere: !!process.env.COHERE_API_KEY } as Record<string, boolean>;
  return order.filter((n) => ALL[n] && keyed[n]).map((n) => ALL[n]);
}

// ---- Concurrency limit + 429 backoff (free tiers are rate limited) ----
const MAX_CONCURRENT = Number(process.env.LLM_CONCURRENCY ?? 3);
let running = 0;
const waiters: (() => void)[] = [];
async function slot<T>(fn: () => Promise<T>): Promise<T> {
  if (running >= MAX_CONCURRENT) await new Promise<void>((r) => waiters.push(r));
  running++;
  try { return await fn(); } finally { running--; waiters.shift()?.(); }
}
const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms));
const isRateLimit = (e: any) => e?.status === 429 || /429|RESOURCE_EXHAUSTED|rate limit|quota/i.test(String(e?.message));

async function completeWithFallback(o: CallOpts): Promise<Completion & { provider: string }> {
  const providers = activeProviders();
  if (!providers.length) throw new Error('No LLM provider configured: set GEMINI_API_KEY and/or COHERE_API_KEY');
  let lastErr: unknown;
  for (const p of providers) {
    for (let i = 0; i < 3; i++) {
      try {
        const c = await slot(() => p.call(o));
        return { ...c, provider: p.name };
      } catch (e) {
        lastErr = e;
        if (isRateLimit(e) && i < 2) { await sleep(2000 * (i + 1) + Math.random() * 500); continue; }
        break; // other errors or retries exhausted: try next provider
      }
    }
  }
  throw lastErr instanceof Error ? lastErr : new Error(String(lastErr));
}

/** JSON in, validated JSON out. Retries with the validation error fed back; falls back across providers. */
export async function generateJson<T>(opts: {
  schema: z.ZodType<T>;
  system: string;
  user: string;
  tier?: 'fast' | 'judge';
  temperature?: number;
  retries?: number;
}): Promise<T> {
  const { schema, system, user, tier = 'fast', temperature = 0.2, retries = 2 } = opts;
  let lastErr = '';
  for (let attempt = 0; attempt <= retries; attempt++) {
    const prompt = attempt === 0 ? user : `${user}\n\nYour previous reply was invalid: ${lastErr}\nReturn ONLY valid JSON matching the requested shape.`;
    const c = await completeWithFallback({ system, user: prompt, temperature, tier });
    usage.calls++;
    usage.inputTokens += c.inTok;
    usage.outputTokens += c.outTok;
    usage.byProvider[c.provider] = (usage.byProvider[c.provider] ?? 0) + 1;
    try {
      const raw = c.text.replace(/^\s*```(?:json)?\s*|\s*```\s*$/g, '').trim();
      return schema.parse(JSON.parse(raw));
    } catch (e) {
      lastErr = e instanceof Error ? e.message.slice(0, 500) : String(e);
    }
  }
  throw new Error(`LLM output failed validation after retries: ${lastErr}`);
}
