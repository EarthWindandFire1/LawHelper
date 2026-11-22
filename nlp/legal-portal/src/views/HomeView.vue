<script setup lang="ts">
import { computed, nextTick, onBeforeUnmount, onMounted, ref } from 'vue'
import {
  Bot, CheckCircle2, CircleAlert, Copy,
  Database, FileSearch, LoaderCircle, MessageSquareText, Plus, RotateCcw,
  SearchCheck, Send, UserRound,
} from '@lucide/vue'
import { askLegalQuestion, loadConversationHistory, RagApiError } from '../services/ragApi'
import type { BackendStatus, ConversationTurn, RagAskResponse } from '../types'

const SESSION_KEY = 'large-law-helper:round-session'
const examples = ['公司连续三个月少发工资，我可以怎样维权？', '房东拒绝退还押金，需要准备哪些证据？', '借款只有转账记录，没有借条还能起诉吗？']

const question = ref('')
const pending = ref(false)
const restoring = ref(false)
const backendStatus = ref<BackendStatus>('idle')
const errorMessage = ref('')
const sessionId = ref<string | null>(null)
const turns = ref<ConversationTurn[]>([])
const latestResult = ref<RagAskResponse | null>(null)
const currentContexts = ref<string[]>([])
const elapsedMs = ref<number | null>(null)
const conversationRef = ref<HTMLElement | null>(null)
let requestController: AbortController | null = null

const characterCount = computed(() => question.value.length)
const canSubmit = computed(() => question.value.trim().length > 0 && question.value.length <= 4000 && !pending.value)
const keywords = computed(() => latestResult.value?.keywords?.split(/[,，、\s]+/).filter(Boolean) ?? [])
const latestAnswerStatus = computed(() => {
  if (!latestResult.value) return '等待提问'
  if (latestResult.value.status === 'clarify') return '等待补充线索'
  if (latestResult.value.status === 'answer') return '已生成回答'
  return latestResult.value.classification || '处理完成'
})

function makeId(): string {
  return `${Date.now()}-${Math.random().toString(16).slice(2)}`
}

function selectExample(value: string): void {
  question.value = value
  document.querySelector<HTMLTextAreaElement>('#legal-question')?.focus()
}

async function scrollConversation(): Promise<void> {
  await nextTick()
  conversationRef.value?.scrollTo({ top: conversationRef.value.scrollHeight, behavior: 'smooth' })
}

async function submitQuestion(): Promise<void> {
  const submitted = question.value.trim()
  if (!submitted || !canSubmit.value) return

  pending.value = true
  backendStatus.value = 'checking'
  errorMessage.value = ''
  elapsedMs.value = null
  requestController?.abort()
  requestController = new AbortController()
  const startedAt = performance.now()

  try {
    const data = await askLegalQuestion({ question: submitted, session_id: sessionId.value }, requestController.signal)
    const assistant = data.LLM_answer || data.message || '后端已处理请求，但没有返回可展示的文本。'
    turns.value.push({ id: makeId(), user: submitted, assistant, status: data.status, rag_used: data.rag_used })
    latestResult.value = data
    currentContexts.value = data.contexts ?? []
    elapsedMs.value = Math.round(performance.now() - startedAt)
    backendStatus.value = 'online'
    question.value = ''

    if (data.session_id) {
      sessionId.value = data.session_id
      try { window.sessionStorage.setItem(SESSION_KEY, data.session_id) } catch { /* 会话仍可在当前页面继续 */ }
    }
    await scrollConversation()
  } catch (error) {
    if (error instanceof DOMException && error.name === 'AbortError') return
    backendStatus.value = 'offline'
    errorMessage.value = error instanceof Error ? error.message : '请求失败，请检查本地模型服务。'
  } finally {
    pending.value = false
  }
}

async function restoreHistory(): Promise<void> {
  let saved: string | null = null
  try { saved = window.sessionStorage.getItem(SESSION_KEY) } catch { return }
  if (!saved) return

  restoring.value = true
  backendStatus.value = 'checking'
  requestController = new AbortController()
  try {
    const history = await loadConversationHistory(saved, requestController.signal)
    sessionId.value = history.session_id
    turns.value = history.turns.map((turn) => ({ ...turn, id: makeId() }))
    currentContexts.value = history.contexts ?? []
    backendStatus.value = 'online'
    await scrollConversation()
  } catch (error) {
    if (error instanceof RagApiError && error.status === 404) {
      backendStatus.value = 'online'
      try { window.sessionStorage.removeItem(SESSION_KEY) } catch { /* 忽略存储限制 */ }
    } else {
      backendStatus.value = 'offline'
    }
  } finally {
    restoring.value = false
  }
}

function startNewConversation(): void {
  requestController?.abort()
  sessionId.value = null
  turns.value = []
  latestResult.value = null
  currentContexts.value = []
  errorMessage.value = ''
  elapsedMs.value = null
  try { window.sessionStorage.removeItem(SESSION_KEY) } catch { /* 不影响新对话 */ }
  document.querySelector<HTMLTextAreaElement>('#legal-question')?.focus()
}

async function copyAnswer(text: string): Promise<void> {
  try { await navigator.clipboard.writeText(text) } catch { errorMessage.value = '无法自动复制，请手动选择回答文字。' }
}

onMounted(restoreHistory)
onBeforeUnmount(() => requestController?.abort())
</script>

<template>
  <div class="workspace-page">
    <header class="workspace-heading">
      <div>
        <span class="section-kicker">LEGAL RAG WORKSPACE</span>
        <h1>A Labor Rights Chinese Assistant</h1>
      </div>
    </header>

    <div class="workspace-grid">
      <section class="conversation-panel" aria-labelledby="conversation-title">
        <header class="panel-heading">
          <div><MessageSquareText :size="20" aria-hidden="true" /><h2 id="conversation-title">案情对话</h2></div>
          <button class="quiet-button" type="button" :disabled="pending" @click="startNewConversation"><Plus :size="16" />新建对话</button>
        </header>

        <form class="question-composer" @submit.prevent="submitQuestion">
          <div v-if="errorMessage" class="request-error" role="alert"><CircleAlert :size="18" /><span>{{ errorMessage }}</span></div>
          <label for="legal-question">输入法律问题或补充案情</label>
          <textarea
            id="legal-question"
            v-model="question"
            maxlength="4000"
            rows="4"
            placeholder="请描述事实经过、关键时间、金额、已有证据以及希望解决的问题…"
            :disabled="pending"
            @keydown.ctrl.enter.prevent="submitQuestion"
            @keydown.meta.enter.prevent="submitQuestion"
          ></textarea>
          <div class="composer-footer">
            <div><span>{{ characterCount }} / 4000</span><small>Ctrl / ⌘ + Enter 提交 · 请勿输入无关身份信息</small></div>
            <button class="submit-button" type="submit" :disabled="!canSubmit">
              <LoaderCircle v-if="pending" class="spin" :size="18" /><Send v-else :size="18" />{{ pending ? '模型处理中' : '提交问题' }}
            </button>
          </div>
        </form>

        <div ref="conversationRef" class="conversation-stream" :class="{ 'is-empty': !restoring && !turns.length }" aria-live="polite">
          <div v-if="restoring" class="stream-state"><LoaderCircle class="spin" :size="24" /><p>正在恢复本地会话…</p></div>
          <div v-else-if="!turns.length" class="conversation-empty">
            <div class="empty-intro">
              <h2>从一个具体的法律问题开始</h2>
              <p>系统会先判断问题类型；需要补充事实时会继续追问，信息充分后再检索资料并生成回答。</p>
            </div>
            <div class="example-list" aria-label="示例问题">
              <button v-for="item in examples" :key="item" type="button" @click="selectExample(item)">{{ item }}</button>
            </div>
          </div>

          <article v-for="(turn, index) in turns" :key="turn.id" class="dialogue-turn">
            <div class="message message-user">
              <div class="message-author"><UserRound :size="17" /><span>你的问题</span><small>第 {{ index + 1 }} 轮</small></div>
              <p>{{ turn.user }}</p>
            </div>
            <div class="message message-assistant">
              <div class="message-author">
                <Bot :size="17" /><span>本地模型</span>
                <small v-if="turn.status === 'clarify'">等待补充</small><small v-else-if="turn.rag_used">已检索资料</small><small v-else>上下文处理</small>
              </div>
              <div class="answer-text">{{ turn.assistant }}</div>
              <button class="copy-button" type="button" aria-label="复制本轮回答" @click="copyAnswer(turn.assistant)"><Copy :size="15" />复制</button>
            </div>
          </article>

          <div v-if="pending" class="message message-assistant processing-message">
            <div class="message-author"><Bot :size="17" /><span>本地模型</span><small>处理中</small></div>
            <div class="processing-steps"><span class="active">识别意图</span><span>规划检索</span><span>生成回答</span></div>
          </div>
        </div>
      </section>

      <aside class="analysis-rail" aria-label="模型处理结果">
        <section class="analysis-card overview-card">
          <header><span>本轮状态</span><strong>{{ latestAnswerStatus }}</strong></header>
          <dl>
            <div><dt>意图分类</dt><dd>{{ latestResult?.classification || '—' }}</dd></div>
            <div><dt>检索状态</dt><dd>{{ latestResult?.rag_used ? '本轮已检索' : latestResult?.memory_reused ? '复用既有资料' : '尚未检索' }}</dd></div>
            <div><dt>参考资料</dt><dd>{{ currentContexts.length }} 条</dd></div>
            <div><dt>响应耗时</dt><dd>{{ elapsedMs === null ? '—' : `${(elapsedMs / 1000).toFixed(1)} 秒` }}</dd></div>
          </dl>
          <div v-if="sessionId" class="session-code"><span>SESSION</span><code>{{ sessionId.slice(0, 12) }}…</code></div>
        </section>

        <section class="analysis-card">
          <div class="analysis-card-title"><SearchCheck :size="19" /><h2>问题改写</h2></div>
          <p v-if="latestResult?.rewritten" class="rewritten-query">{{ latestResult.rewritten }}</p>
          <p v-else class="empty-copy">模型处理法律类问题后，将在这里显示用于检索的规范化问题。</p>
          <div v-if="keywords.length" class="keyword-list"><span v-for="item in keywords" :key="item">{{ item }}</span></div>
        </section>

        <section class="analysis-card sources-card">
          <div class="analysis-card-title"><Database :size="19" /><h2>检索参考资料</h2><span>{{ currentContexts.length }}</span></div>
          <div v-if="currentContexts.length" class="source-list">
            <details v-for="(context, index) in currentContexts" :key="`${index}-${context.slice(0, 24)}`" :open="index === 0">
              <summary><span>资料 {{ String(index + 1).padStart(2, '0') }}</span><FileSearch :size="16" /></summary>
              <p>{{ context }}</p>
            </details>
          </div>
          <p v-else class="empty-copy">FAISS 与 BM25 检索命中的文本会在答案生成后显示于此。</p>
        </section>

      </aside>
    </div>
  </div>
</template>

<style scoped>
.workspace-page{max-width:1600px;margin:0 auto;padding:2rem clamp(1.25rem,3vw,3rem) 3rem}.workspace-heading{display:flex;align-items:flex-end;justify-content:space-between;gap:2rem;margin-bottom:1.5rem;padding-bottom:1.2rem;border-bottom:1px solid var(--line)}.workspace-heading h1{margin:.35rem 0 0;color:var(--navy);font:600 clamp(1.9rem,3vw,2.7rem)/1.35 "Noto Serif SC","Songti SC",serif}.workspace-heading p{margin:.65rem 0 0;color:var(--muted)}.runtime-state{display:flex;align-items:center;gap:.7rem;min-width:190px;padding:.65rem .85rem;background:#fff;border:1px solid var(--line);border-radius:5px}.runtime-state>span{width:9px;height:9px;border-radius:50%;background:#7e898c}.runtime-state.is-online>span{background:#2f7755}.runtime-state.is-checking>span{background:#a9762d}.runtime-state.is-offline>span{background:#a4493d}.runtime-state strong,.runtime-state small{display:block}.runtime-state strong{font-size:.85rem}.runtime-state small{margin-top:.15rem;color:var(--muted);font-size:.75rem}.workspace-grid{display:grid;grid-template-columns:minmax(0,1fr) 370px;gap:1.2rem;align-items:start}.conversation-panel,.analysis-card{background:#fffefa;border:1px solid var(--line);border-radius:6px}.conversation-panel{min-width:0}.panel-heading{display:flex;align-items:center;justify-content:space-between;min-height:62px;padding:.75rem 1.1rem;border-bottom:1px solid var(--line);background:#f6f3ec}.panel-heading>div,.analysis-card-title{display:flex;align-items:center;gap:.55rem}.panel-heading h2,.analysis-card-title h2{margin:0;color:var(--navy);font:600 1.05rem "Noto Serif SC",serif}.quiet-button{display:inline-flex;align-items:center;gap:.4rem;padding:.45rem .7rem;color:var(--navy);background:transparent;border:1px solid #9ba5a8;border-radius:4px}.conversation-stream{height:min(55vh,610px);min-height:420px;overflow-y:auto;padding:1.25rem;background-color:#fbfaf6;background-image:linear-gradient(#17344b07 1px,transparent 1px);background-size:100% 28px}.conversation-empty,.stream-state{height:100%;display:grid;align-content:center;justify-items:center;text-align:center}.empty-emblem{width:64px;height:64px;display:grid;place-items:center;color:var(--moss);border:1px solid #b9c7c0;border-radius:50%;background:#eef3ef}.conversation-empty h2{margin:1rem 0 0;color:var(--navy);font:600 1.3rem "Noto Serif SC",serif}.conversation-empty>p{max-width:610px;margin:.7rem 0 0;color:var(--muted);line-height:1.8}.example-list{display:flex;flex-wrap:wrap;justify-content:center;gap:.55rem;margin-top:1.4rem}.example-list button{max-width:260px;min-height:0;padding:.55rem .75rem;color:#425b51;background:#f4f7f3;border:1px solid #c6d2ca;border-radius:4px;text-align:left}.example-list button:hover{border-color:var(--moss)}.dialogue-turn{display:grid;gap:.75rem;margin-bottom:1.35rem}.message{position:relative;padding:1rem 1.1rem;border-radius:6px}.message-user{margin-left:14%;background:#e9eef0;border:1px solid #d0d9dc}.message-assistant{margin-right:7%;background:#fff;border:1px solid #d8d7d0;border-left:4px solid var(--moss)}.message-author{display:flex;align-items:center;gap:.45rem;margin-bottom:.65rem;color:#44575e;font-size:.82rem;font-weight:700}.message-author small{margin-left:auto;color:#7b8587;font-weight:500}.message p,.answer-text{margin:0;white-space:pre-wrap;overflow-wrap:anywhere;line-height:1.9}.copy-button{display:inline-flex;align-items:center;gap:.35rem;min-height:0;margin-top:.75rem;padding:.35rem .5rem;color:#647176;background:transparent;border:0}.processing-message{color:#59666b}.processing-steps{display:flex;gap:.4rem}.processing-steps span{padding:.25rem .5rem;color:#81898b;background:#f1f1ed;border-radius:3px;font-size:.75rem}.processing-steps .active{color:#fff;background:var(--moss)}.question-composer{padding:1rem 1.1rem 1.1rem;border-top:1px solid var(--line);background:#fff}.question-composer>label{display:block;margin-bottom:.5rem;color:#35464e;font-size:.875rem;font-weight:700}.question-composer textarea{width:100%;min-height:112px;padding:.8rem .9rem;resize:vertical;color:var(--ink);background:#fbfcfa;border:1px solid #9fa9aa;border-radius:4px;line-height:1.8}.question-composer textarea:focus{border-color:var(--navy);outline:2px solid #17344b18}.composer-footer{display:flex;align-items:center;justify-content:space-between;gap:1rem;margin-top:.7rem}.composer-footer>div span,.composer-footer>div small{display:block;color:var(--muted);font-size:.78rem}.composer-footer>div small{margin-top:.25rem}.submit-button{display:inline-flex;align-items:center;gap:.5rem;padding:.7rem 1rem;color:#fff;background:var(--navy);border:1px solid var(--navy);border-radius:4px;font-weight:700}.request-error{display:flex;align-items:flex-start;gap:.5rem;margin-bottom:.7rem;padding:.7rem .8rem;color:#7e3c32;background:#fbefec;border:1px solid #dfc1bb;border-left:4px solid #a4493d;border-radius:3px;line-height:1.6}.analysis-rail{display:grid;gap:1rem;position:sticky;top:96px}.analysis-card{padding:1rem}.overview-card{padding:0}.overview-card header{display:flex;align-items:center;justify-content:space-between;padding:.9rem 1rem;color:#fff;background:var(--navy)}.overview-card header span{font-size:.78rem;letter-spacing:.08em}.overview-card header strong{font-size:.85rem}.overview-card dl{margin:0;padding:.3rem 1rem}.overview-card dl div{display:flex;justify-content:space-between;gap:1rem;padding:.65rem 0;border-bottom:1px solid #e4e2db}.overview-card dl div:last-child{border:0}.overview-card dt{color:var(--muted);font-size:.8rem}.overview-card dd{margin:0;text-align:right;font-size:.82rem;font-weight:700}.session-code{display:flex;align-items:center;justify-content:space-between;padding:.7rem 1rem;background:#f5f2ea;border-top:1px solid var(--line)}.session-code span{color:#777165;font-size:.7rem;letter-spacing:.12em}.session-code code{font-size:.75rem}.analysis-card-title{padding-bottom:.75rem;border-bottom:1px solid var(--line)}.analysis-card-title>span{margin-left:auto;min-width:26px;padding:.1rem .35rem;color:#fff;background:var(--moss);border-radius:10px;text-align:center;font-size:.72rem}.rewritten-query{margin:.8rem 0 0;color:#39494f;line-height:1.75}.empty-copy{margin:.8rem 0 0;color:#7a8383;font-size:.83rem;line-height:1.75}.keyword-list{display:flex;flex-wrap:wrap;gap:.35rem;margin-top:.8rem}.keyword-list span{padding:.25rem .45rem;color:#365247;background:#e8efea;border:1px solid #cbd8cf;border-radius:3px;font-size:.75rem}.source-list details{border-bottom:1px solid #e1dfd8}.source-list details:last-child{border:0}.source-list summary{display:flex;align-items:center;justify-content:space-between;padding:.75rem 0;color:#43545a;cursor:pointer;font-size:.82rem;font-weight:700}.source-list details p{max-height:230px;overflow:auto;margin:0 0 .8rem;padding:.75rem;color:#536064;background:#f5f4ef;border-left:3px solid #a79a79;white-space:pre-wrap;font-size:.8rem;line-height:1.75}.boundary-card{display:flex;gap:.65rem;color:#5d696c;background:#f2f4f1}.boundary-card p{margin:0;font-size:.78rem;line-height:1.65}.spin{animation:spin 1s linear infinite}@keyframes spin{to{transform:rotate(360deg)}}
.question-composer{border-top:0;border-bottom:1px solid var(--line)}
.conversation-stream.is-empty{height:auto;min-height:0;padding:.85rem 1rem}
.conversation-stream.is-empty .conversation-empty{height:auto;display:flex;align-items:center;justify-content:space-between;gap:1rem;text-align:left}
.empty-intro{min-width:250px}
.conversation-stream.is-empty .conversation-empty h2{margin:0;font-size:1.05rem}
.conversation-stream.is-empty .conversation-empty p{max-width:540px;margin:.3rem 0 0;color:var(--muted);font-size:.82rem;line-height:1.6}
.conversation-stream.is-empty .example-list{justify-content:flex-end;margin-top:0;gap:.4rem}
.conversation-stream.is-empty .example-list button{max-width:215px;padding:.4rem .6rem;font-size:.77rem}
@media(max-width:1180px){.workspace-grid{grid-template-columns:1fr}.analysis-rail{position:static;grid-template-columns:repeat(2,minmax(0,1fr))}.overview-card,.sources-card{grid-column:span 2}}
@media(max-width:700px){.workspace-page{padding:1.25rem .8rem 2rem}.workspace-heading{display:block}.runtime-state{margin-top:1rem}.conversation-stream{height:auto;min-height:390px;max-height:620px}.message-user{margin-left:4%}.message-assistant{margin-right:0}.composer-footer{align-items:flex-end}.analysis-rail{grid-template-columns:1fr}.overview-card,.sources-card{grid-column:auto}}
@media(max-width:700px){.conversation-stream.is-empty{min-height:0}.conversation-stream.is-empty .conversation-empty{display:grid}.conversation-stream.is-empty .example-list{justify-content:flex-start;margin-top:.7rem}}
</style>
