import { pipeline, env } from 'https://cdn.jsdelivr.net/npm/@xenova/transformers@2.17.2';

env.allowLocalModels = false;
env.useBrowserCache = true;

const chatBox = document.getElementById('chatBox');
const chatForm = document.getElementById('chatForm');
const questionInput = document.getElementById('questionInput');
const langSelect = document.getElementById('langSelect');
const netStatus = document.getElementById('netStatus');
const engineStatus = document.getElementById('engineStatus');
const latencyInfo = document.getElementById('latencyInfo');
const voiceBtn = document.getElementById('voiceBtn');
const sendBtn = document.getElementById('sendBtn');
const welcomeMsg = document.getElementById('welcomeMsg');

const CONFIDENCE_THRESHOLD = 0.25;
let knowledgeBase = [];
let docEmbeddings = [];
let embedder = null;
let engineReady = false;

const UI_TEXT = {
  all: {
    dir: 'auto',
    placeholder: 'اكتب سؤالك (حسانية / العربية / Français / English)...',
    send: 'Envoyer',
    welcome: 'Bonjour ! مرحبا ! آهلا وسهلا ! أنا مساعدك الذكي المقتصد — اسألني بالحسانية أو العربية أو الفرنسية حتى بلا كونيكسيون.',
    uncertain: 'ما عندي معلومة مؤكدة كافية في القاعدة المحلية لهذا السؤال. جرّب صياغته بكلمات أوضح.',
    sourceNone: 'ما فم مصدر مطابق',
    confidenceLabel: 'الثقة'
  },
  hassaniya: {
    dir: 'rtl',
    placeholder: 'اسألني بالحسانية (مثلاً: كيفاش نشرب الما في الحر؟)...',
    send: 'أرسل',
    welcome: 'آهلا وسهلا بيك! أنا مساعدك الذكي المقتصد بالحسانية، نخدم معاك حتى بلا كونيكسيون.',
    uncertain: 'عذراً، ما لقيت جواب موثوق في القاعدة المحلية لهالسؤال. عاود صيغو بكلمات واضحة.',
    sourceNone: 'ما فم مصدر مطابق (حسانية)',
    confidenceLabel: 'نسبة الثقة'
  },
  ar: {
    dir: 'rtl',
    placeholder: 'اكتب سؤالك باللغة العربية...',
    send: 'إرسال',
    welcome: 'مرحباً بك! أنا مساعدك الذكي المقتصد، أعمل محلياً وبسرعة حتى بدون اتصال بالإنترنت.',
    uncertain: 'لا تتوفر لدي معلومة موثوقة كافية في القاعدة المحلية للإجابة بدقة عن هذا السؤال. حاول إعادة صياغته.',
    sourceNone: 'لا يوجد مصدر مطابق',
    confidenceLabel: 'الثقة'
  },
  fr: {
    dir: 'ltr',
    placeholder: 'Posez votre question (FR / AR / Hassaniya / English)...',
    send: 'Envoyer',
    welcome: 'Bonjour ! Je suis votre assistant frugal local. Posez-moi une question, même sans connexion Internet.',
    uncertain: "Je ne dispose pas d'une information suffisamment fiable dans ma base locale pour répondre avec certitude à cette question. Essayez de reformuler avec des mots-clés plus précis.",
    sourceNone: 'Aucune source correspondante',
    confidenceLabel: 'Confiance'
  },
  en: {
    dir: 'ltr',
    placeholder: 'Ask your question (FR / AR / Hassaniya / English)...',
    send: 'Send',
    welcome: 'Hello! I am your local frugal assistant. Ask me a question—even without an Internet connection.',
    uncertain: "I do not have sufficiently reliable information in my local database to answer this question with certainty. Try rephrasing using more precise keywords.",
    sourceNone: 'No matching source',
    confidenceLabel: 'Trust'
  }
};

function applyLanguageUI() {
  const lang = langSelect.value || 'all';
  const cfg = UI_TEXT[lang] || UI_TEXT.all;
  questionInput.placeholder = cfg.placeholder;
  sendBtn.textContent = cfg.send;
  chatBox.dir = cfg.dir;
  questionInput.dir = cfg.dir;
  if (welcomeMsg && chatBox.children.length === 1) {
    welcomeMsg.textContent = cfg.welcome;
  }
}

langSelect.addEventListener('change', applyLanguageUI);
applyLanguageUI();

function updateNetworkUI() {
  if (navigator.onLine) {
    netStatus.textContent = '🟢';
    netStatus.className = 'badge online';
  } else {
    netStatus.textContent = '🔴';
    netStatus.className = 'badge offline';
  }
}

window.addEventListener('online', updateNetworkUI);
window.addEventListener('offline', updateNetworkUI);
updateNetworkUI();

if ('serviceWorker' in navigator) {
  window.addEventListener('load', () => {
    navigator.serviceWorker.register('./sw.js').catch((err) => {
      console.error('Erreur Service Worker :', err);
    });
  });
}

function appendMessage(text, sender = 'bot', metaText = '') {
  const wrapper = document.createElement('div');
  wrapper.className = `message ${sender}`;
  wrapper.dir = 'auto';

  const body = document.createElement('div');
  body.textContent = text;
  wrapper.appendChild(body);

  if (metaText) {
    const meta = document.createElement('div');
    meta.className = 'meta';
    meta.textContent = metaText;
    wrapper.appendChild(meta);
  }

  chatBox.appendChild(wrapper);
  chatBox.scrollTop = chatBox.scrollHeight;
}

function cosineSimilarity(a, b) {
  let dot = 0;
  let normA = 0;
  let normB = 0;
  for (let i = 0; i < a.length; i++) {
    dot += a[i] * b[i];
    normA += a[i] * a[i];
    normB += b[i] * b[i];
  }
  if (normA === 0 || normB === 0) return 0;
  return dot / (Math.sqrt(normA) * Math.sqrt(normB));
}

function normalizeText(str) {
  return (str || '')
    .toLowerCase()
    .replace(/[إأآا]/g, 'ا')
    .replace(/ى/g, 'ي')
    .replace(/ة/g, 'ه')
    .replace(/[^\p{L}\p{N}\s]/gu, ' ')
    .trim();
}

function lexicalScore(query, doc) {
  const qNorm = normalizeText(query);
  const hayNorm = normalizeText(`${doc.title} ${doc.content} ${(doc.keywords || []).join(' ')}`);
  const tokens = qNorm.split(/\s+/).filter((t) => t.length >= 2);
  if (tokens.length === 0) return 0;

  let matches = 0;
  for (const tok of tokens) {
    if (hayNorm.includes(tok)) matches += 1;
  }
  return matches / tokens.length;
}

async function initEngine() {
  try {
    const res = await fetch('./knowledge.json');
    if (!res.ok) throw new Error(`HTTP ${res.status} on knowledge.json`);
    knowledgeBase = await res.json();

    engineStatus.textContent = 'Chargement du modèle local MiniLM-L6-v2...';
    embedder = await pipeline('feature-extraction', 'Xenova/all-MiniLM-L6-v2', {
      quantized: true
    });

    docEmbeddings = [];
    for (const item of knowledgeBase) {
      const textToEmbed = `${item.title}. ${item.content}. ${(item.keywords || []).join(' ')}`;
      const output = await embedder(textToEmbed, { pooling: 'mean', normalize: true });
      docEmbeddings.push(Array.from(output.data));
    }

    engineReady = true;
    engineStatus.textContent = 'Prêt • Moteur Sémantique Local Actif (FR / AR / حسانية • 100% Offline)';
  } catch (err) {
    console.warn('Fallback moteur local activé:', err);
    engineReady = false;
    if (knowledgeBase.length > 0) {
      engineStatus.textContent = 'Prêt • Moteur Local Frugal Actif (FR / AR / حسانية • Mode Offline)';
    } else {
      engineStatus.textContent = 'Erreur de chargement de knowledge.json';
    }
  }
}

async function searchKnowledge(query) {
  const start = performance.now();
  const selectedLang = langSelect.value;
  const cfg = UI_TEXT[selectedLang] || UI_TEXT.all;

  const filtered = knowledgeBase
    .map((doc, idx) => ({ doc, embedding: docEmbeddings[idx] }))
    .filter(({ doc }) => selectedLang === 'all' || doc.lang === selectedLang);

  const pool = filtered.length > 0
    ? filtered
    : knowledgeBase.map((doc, idx) => ({ doc, embedding: docEmbeddings[idx] }));

  let qVec = null;
  if (engineReady && embedder) {
    try {
      const qOut = await embedder(query, { pooling: 'mean', normalize: true });
      qVec = Array.from(qOut.data);
    } catch (_) {
      qVec = null;
    }
  }

  let bestMatch = null;
  let bestScore = -1;

  for (const item of pool) {
    const sim = (qVec && item.embedding) ? cosineSimilarity(qVec, item.embedding) : 0;
    const lex = lexicalScore(query, item.doc);
    const totalScore = qVec
      ? Math.min(0.99, sim * 0.78 + lex * 0.35)
      : Math.min(0.99, lex * 0.85);

    if (totalScore > bestScore) {
      bestScore = totalScore;
      bestMatch = item.doc;
    }
  }

  const elapsed = (performance.now() - start).toFixed(1);
  latencyInfo.textContent = `Latence : ${elapsed} ms (${engineReady ? 'neural+lexical' : 'frugal-local'})`;

  if (!bestMatch || bestScore < CONFIDENCE_THRESHOLD) {
    const confidencePct = Math.max(0, Math.round(bestScore * 100));
    return {
      answer: cfg.uncertain,
      meta: `${cfg.sourceNone} • ${cfg.confidenceLabel} : ${confidencePct}%`
    };
  }

  const confidencePct = Math.round(bestScore * 100);
  return {
    answer: bestMatch.content,
    meta: `${bestMatch.title} (${bestMatch.source}) • ${cfg.confidenceLabel} : ${confidencePct}%`
  };
}

chatForm.addEventListener('submit', async (e) => {
  e.preventDefault();
  const query = questionInput.value.trim();
  if (!query) return;

  appendMessage(query, 'user');
  questionInput.value = '';

  const result = await searchKnowledge(query);
  appendMessage(result.answer, 'bot', result.meta);
});

const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;
if (SpeechRecognition && voiceBtn) {
  const recognition = new SpeechRecognition();
  recognition.interimResults = false;

  voiceBtn.addEventListener('click', () => {
    const lang = langSelect.value;
    recognition.lang = (lang === 'ar' || lang === 'hassaniya' || lang === 'all') ? 'ar-TN' : 'fr-FR';
    recognition.start();
  });

  recognition.addEventListener('result', (event) => {
    const transcript = event.results[0][0].transcript;
    questionInput.value = transcript;
    chatForm.requestSubmit();
  });
} else if (voiceBtn) {
  voiceBtn.addEventListener('click', () => {
    appendMessage('La dictée vocale n’est pas prise en charge sur ce navigateur.', 'bot');
  });
}

initEngine();
