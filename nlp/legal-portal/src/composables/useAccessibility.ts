import { readonly, ref, watch } from 'vue'

export type FontSizePreference = 'standard' | 'large' | 'extra-large'

interface AccessibilityPreferences {
  highContrast: boolean
  colorWeakMode: boolean
  fontSize: FontSizePreference
}

const STORAGE_KEY = 'legal-portal:accessibility'
const highContrast = ref(false)
const colorWeakMode = ref(false)
const fontSize = ref<FontSizePreference>('standard')
let initialized = false

const fontScale: Record<FontSizePreference, string> = {
  standard: '',
  large: '112.5%',
  'extra-large': '125%',
}

function isFontSize(value: unknown): value is FontSizePreference {
  return value === 'standard' || value === 'large' || value === 'extra-large'
}

function applyPreferences(): void {
  if (typeof document === 'undefined') return

  const root = document.documentElement
  root.dataset.contrast = highContrast.value ? 'high' : 'standard'
  root.dataset.colorVision = colorWeakMode.value ? 'color-weak' : 'standard'
  root.dataset.fontSize = fontSize.value
  root.classList.toggle('a11y-high-contrast', highContrast.value)
  root.classList.toggle('a11y-color-weak', colorWeakMode.value)

  // 以浏览器默认字号为基准放大 rem，避免破坏用户在系统中设置的基础字号。
  if (fontScale[fontSize.value]) {
    root.style.fontSize = fontScale[fontSize.value]
  } else {
    root.style.removeProperty('font-size')
  }
}

function persistPreferences(): void {
  if (typeof window === 'undefined') return
  const value: AccessibilityPreferences = {
    highContrast: highContrast.value,
    colorWeakMode: colorWeakMode.value,
    fontSize: fontSize.value,
  }

  try {
    // 只保存界面偏好，不写入任何案情或身份信息。
    window.localStorage.setItem(STORAGE_KEY, JSON.stringify(value))
  } catch {
    // 无痕模式或存储被禁用时，当前会话内仍可正常使用无障碍设置。
  }
}

function initialize(): void {
  if (initialized || typeof window === 'undefined') return
  initialized = true

  try {
    const saved = JSON.parse(window.localStorage.getItem(STORAGE_KEY) ?? '{}') as Partial<AccessibilityPreferences>
    highContrast.value = saved.highContrast === true
    colorWeakMode.value = saved.colorWeakMode === true
    if (isFontSize(saved.fontSize)) fontSize.value = saved.fontSize
  } catch {
    // 损坏的偏好数据直接忽略，使用可访问的默认设置。
  }

  applyPreferences()
  watch([highContrast, colorWeakMode, fontSize], () => {
    applyPreferences()
    persistPreferences()
  })
}

export function useAccessibility() {
  initialize()

  function setHighContrast(enabled: boolean): void {
    highContrast.value = enabled
  }

  function setColorWeakMode(enabled: boolean): void {
    colorWeakMode.value = enabled
  }

  function setFontSize(value: FontSizePreference): void {
    fontSize.value = value
  }

  function resetAccessibility(): void {
    highContrast.value = false
    colorWeakMode.value = false
    fontSize.value = 'standard'
  }

  return {
    highContrast: readonly(highContrast),
    colorWeakMode: readonly(colorWeakMode),
    fontSize: readonly(fontSize),
    setHighContrast,
    setColorWeakMode,
    setFontSize,
    resetAccessibility,
  }
}
