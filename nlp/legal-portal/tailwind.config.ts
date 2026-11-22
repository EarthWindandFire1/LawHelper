import type { Config } from 'tailwindcss'

export default {
  content: ['./index.html', './src/**/*.{vue,ts}'],
  theme: {
    extend: {
      colors: {
        navy: { 950: '#0f2638', 900: '#17344b', 800: '#24465f' },
        ink: '#263239',
        paper: '#f5f2ea',
        ivory: '#fbfaf6',
        moss: { 800: '#294b41', 700: '#386257', 100: '#e6ece7' },
        brass: '#9a7c4f',
        warning: '#9a4f3e',
      },
      fontFamily: {
        serif: ['Noto Serif SC', 'Source Han Serif SC', 'Songti SC', 'SimSun', 'serif'],
        sans: ['Inter', 'Noto Sans SC', 'Microsoft YaHei', 'sans-serif'],
      },
      borderRadius: { legal: '6px' },
    },
  },
  plugins: [],
} satisfies Config
