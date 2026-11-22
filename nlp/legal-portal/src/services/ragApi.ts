import type { RagAskRequest, RagAskResponse, RagHistoryResponse } from '../types'

const apiPrefix = (import.meta.env.VITE_API_PREFIX as string | undefined)?.replace(/\/$/, '') || '/api'

export class RagApiError extends Error {
  constructor(message: string, public readonly status?: number) {
    super(message)
    this.name = 'RagApiError'
  }
}

async function requestJson<T>(path: string, init?: RequestInit): Promise<T> {
  let response: Response
  try {
    response = await fetch(`${apiPrefix}${path}`, {
      cache: 'no-store',
      ...init,
      headers: { Accept: 'application/json', ...init?.headers },
    })
  } catch {
    throw new RagApiError('无法连接本地模型服务，请确认 rag_round.py 或 rag_backend.py 已在 6008 端口运行。')
  }

  let payload: unknown
  try {
    payload = await response.json()
  } catch {
    throw new RagApiError('后端返回了无法解析的内容，请查看 Python 服务日志。', response.status)
  }

  if (!response.ok) {
    const message = typeof payload === 'object' && payload !== null && 'error' in payload
      ? String(payload.error)
      : `请求失败（HTTP ${response.status}）`
    throw new RagApiError(message, response.status)
  }
  return payload as T
}

export function askLegalQuestion(body: RagAskRequest, signal?: AbortSignal): Promise<RagAskResponse> {
  return requestJson<RagAskResponse>('/ask', {
    method: 'POST',
    signal,
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  })
}

export function loadConversationHistory(sessionId: string, signal?: AbortSignal): Promise<RagHistoryResponse> {
  return requestJson<RagHistoryResponse>(`/history?session_id=${encodeURIComponent(sessionId)}`, { signal })
}
