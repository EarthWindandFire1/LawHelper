<script setup lang="ts">
import { ref } from 'vue'
import { useRoute } from 'vue-router'
import {
  BookOpenText, Database, Menu, Network,
  Scale, X,
} from '@lucide/vue'

const route = useRoute()
const mobileOpen = ref(false)
const appTitle = document.title

const navItems = [
  { to: '/', label: '法律问答', icon: BookOpenText },
  { to: '/system', label: '系统流程', icon: Network },
]
</script>

<template>
  <a class="skip-link" href="#main-content">跳至主要内容</a>
  <div class="app-frame">
    <header class="top-header">
      <button class="icon-control navigation-toggle" type="button" aria-label="打开主导航" @click="mobileOpen = true">
        <Menu :size="22" aria-hidden="true" />
      </button>
      <router-link to="/" class="brand-lockup" @click="mobileOpen = false">
        <span class="law-seal" aria-hidden="true"><Scale :size="25" /></span>
        <span><strong>{{ appTitle }}</strong><small>LOCAL LEGAL RAG</small></span>
      </router-link>
    </header>

    <div v-if="mobileOpen" class="navigation-scrim" aria-hidden="true" @click="mobileOpen = false"></div>
    <aside class="side-navigation" :class="{ 'is-open': mobileOpen }" aria-label="主导航">
      <div class="side-heading">
        <span>法律 RAG 系统</span>
        <button type="button" class="icon-control navigation-close" aria-label="关闭主导航" @click="mobileOpen = false"><X :size="20" /></button>
      </div>
      <nav class="side-links">
        <router-link v-for="item in navItems" :key="item.to" :to="item.to" :aria-current="route.path === item.to ? 'page' : undefined" @click="mobileOpen = false">
          <component :is="item.icon" :size="19" aria-hidden="true" /><span>{{ item.label }}</span><em aria-hidden="true"></em>
        </router-link>
      </nav>

      <div class="docket-rule" aria-hidden="true"><span>LOCAL PIPELINE</span></div>
      <section class="pipeline-summary" aria-labelledby="pipeline-summary-title">
        <h2 id="pipeline-summary-title"><Database :size="18" />模型链路</h2>
        <ol>
          <li><span>意图识别</span><small>Qwen3-0.6B</small></li>
          <li><span>混合检索</span><small>FAISS + BM25</small></li>
          <li><span>语义重排</span><small>BGE Reranker</small></li>
          <li><span>答案生成</span><small>Qwen3-8B</small></li>
        </ol>
      </section>
    </aside>

    <main id="main-content" class="main-content" tabindex="-1"><router-view /></main>
  </div>
</template>
