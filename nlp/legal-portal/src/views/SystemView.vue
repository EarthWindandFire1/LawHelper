<script setup lang="ts">
import { BrainCircuit, Database, GitBranch, Layers3, MessageSquareMore, Search, Sparkles } from '@lucide/vue'

const stages = [
  { icon: MessageSquareMore, title: '意图识别', model: 'Qwen3-0.6B', text: '将输入识别为法律类、闲聊类或违规类；多轮模式会结合历史用户消息与必要的追问上下文。' },
  { icon: GitBranch, title: '对话规划', model: 'rag_round.py', text: '判断事实是否充分、是否属于新话题、是否需要重新检索，以及能否复用上轮参考资料。' },
  { icon: Search, title: '问题改写', model: 'Qwen3-0.6B', text: '对法律问题进行规范化改写并提取关键词，用改写结果增强后续召回。' },
  { icon: Database, title: '混合检索', model: 'FAISS + BM25', text: '同时进行向量语义检索和关键词检索，合并候选法律文本。' },
  { icon: Layers3, title: '语义重排', model: 'BGE Reranker', text: '对候选文本与当前问题进行相关性重排，筛选更适合生成回答的上下文。' },
  { icon: Sparkles, title: '答案生成', model: 'Qwen3-8B + LoRA', text: '将问题、对话事实与检索上下文组合后生成回答；当前项目支持 SFT 与 DPO 适配器。' },
]
</script>

<template>
  <div class="page-shell system-page">
    <header class="page-heading">
      <div><span class="section-kicker">SYSTEM PIPELINE</span><h1>真实模型处理流程</h1></div>
      <div class="source-badge"><BrainCircuit :size="22" /><span>LOCAL INFERENCE</span></div>
    </header>

    <section class="pipeline-map" aria-label="RAG 处理流程">
      <article v-for="(stage, index) in stages" :key="stage.title" class="stage-card">
        <div class="stage-index">{{ String(index + 1).padStart(2, '0') }}</div>
        <component :is="stage.icon" :size="24" aria-hidden="true" />
        <div><span>{{ stage.model }}</span><h2>{{ stage.title }}</h2><p>{{ stage.text }}</p></div>
      </article>
    </section>

  </div>
</template>

<style scoped>
.system-page{max-width:1420px}.source-badge{display:flex;align-items:center;gap:.6rem;padding:.7rem .9rem;color:#fff;background:var(--moss);border-left:4px solid var(--brass);font-size:.75rem;letter-spacing:.1em}.pipeline-map{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));border-top:1px solid var(--line);border-left:1px solid var(--line)}.stage-card{display:grid;grid-template-columns:auto auto 1fr;gap:1rem;min-height:220px;padding:1.4rem;background:#fff;border-right:1px solid var(--line);border-bottom:1px solid var(--line)}.stage-index{color:#9a7c4f;font:700 .75rem "Noto Serif SC",serif}.stage-card>svg{color:var(--moss)}.stage-card span{color:#79817d;font-size:.75rem;letter-spacing:.06em}.stage-card h2{margin:.35rem 0 0;color:var(--navy);font:600 1.2rem "Noto Serif SC",serif}.stage-card p{margin:.7rem 0 0;color:var(--muted);font-size:.88rem;line-height:1.8}@media(max-width:1000px){.pipeline-map{grid-template-columns:repeat(2,1fr)}}@media(max-width:650px){.pipeline-map{grid-template-columns:1fr}}
</style>
