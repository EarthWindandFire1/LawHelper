export type BackendStatus = 'idle' | 'checking' | 'online' | 'offline'

export type QuestionClassification = '法律类' | '闲聊类' | '违规类' | string
export type RoundStatus = 'answer' | 'clarify' | 'message' | string

export interface RagAskRequest {
  question: string
  session_id?: string | null
}

export interface RagAskResponse {
  question: string
  result: number
  classification?: QuestionClassification
  session_id?: string
  status?: RoundStatus
  complete?: boolean
  questions?: string[]
  rewritten?: string
  keywords?: string
  LLM_answer?: string
  message?: string
  contexts?: string[]
  rag_used?: boolean
  memory_reused?: boolean
}

export interface RagHistoryTurn {
  user: string
  assistant: string
  status?: RoundStatus
  rag_used?: boolean
}

export interface RagHistoryResponse {
  session_id: string
  turns: RagHistoryTurn[]
  contexts: string[]
}

export interface ConversationTurn extends RagHistoryTurn {
  id: string
}
