import * as THREE from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';

// --- 全域變數宣告 ---
let aiPollingTimer = null;
let scene, camera, renderer, mixer;
let allActions = {};
let activeBodyAction = null;
let avatarMeshesWithMorphs = []; // ⭐ 儲存所有帶有表情/口型（Morph Targets）的網格物件
let faceExpressionLookup = new Map();
let actionSynonymLookup = new Map();
// 空陣列代表模型的原始中性狀態。不要把 Fcl_ALL_Neutral 當成表情套用，
// 否則部分模型會把它當成一個仍有權重的 Morph Target，造成表情殘留。
let activeExpressionTargets = [];

// Excel 轉出的表情對照表放在 public，瀏覽器啟動時載入一次。
fetch('/face_expression.json', { cache: 'no-store' })
    .then(response => response.ok ? response.json() : {})
    .then(data => {
        faceExpressionLookup = new Map(
            Object.entries(data || {}).map(([word, targets]) => [
                normalizeFaceExpressionKey(word),
                Array.isArray(targets) ? targets : []
            ])
        );
    })
    .catch(error => console.warn('表情對照表載入失敗，改用內建表情對應：', error));

// Excel 的 A 欄保留了每個動作的完整同義詞群，例如「做、辦、工作、上班_A」。
// 動作 Clip 只要命名其中一個詞，輸入其它同列詞彙也能找到同一個動作。
const actionSynonymReady = fetch('/action_synonyms.json', { cache: 'no-store' })
    .then(response => response.ok ? response.json() : {})
    .then(data => {
        actionSynonymLookup = new Map(
            Object.entries(data || {}).map(([word, synonyms]) => [
                normalizeActionWord(word),
                Array.isArray(synonyms) ? synonyms : []
            ])
        );
    })
    .catch(error => {
        console.warn('Excel 動作詞彙索引載入失敗，改用動畫名稱比對：', error);
        return {};
    });

function normalizeFaceExpressionKey(value) {
    return String(value || '').trim().replace(/\s+/g, '').toLowerCase();
}

function getFaceExpressionTargets(word) {
    const normalized = normalizeFaceExpressionKey(word);
    if (!normalized) return null;
    // 先精確比對變體（例如「詞_A」），再退回不含變體尾碼的基礎詞。
    const exact = faceExpressionLookup.get(normalized);
    if (exact && exact.length > 0) return exact;
    const base = normalized.replace(/_(?:a|b|n|s)$/i, '');
    const fallback = faceExpressionLookup.get(base);
    return fallback && fallback.length > 0 ? fallback : null;
}

// 動作佇列中的每個動作各自保存表情，確保整句播放時每個詞都會套用 Excel 設定。
let gestureExpressionQueue = [];

// ⭐ 動作播放佇列狀態
let gestureQueue = [];
let isPlayingQueue = false;

// ⭐ 指定句子對應之「單字依序播放」與表情對應映射表（可自行擴充）
const SENTENCE_MAPPINGS = {
    '是的': { words: ['是'], emotion: 'smile' },
    '往右邊直走100公尺就到了': { words: ['右', '直', '走、走路、行走', '一', '零', '零', '到'], emotion: 'neutral' },
    '我聽不到。我想去捷運站，你知道在哪裡嗎？': { words: ['我','聾、聾人','台北捷運、北捷','我','想','去','你','知道','什麼','地方、處'], emotion: 'question' },
    '要過十字路口嗎？': { words: ['十字路口','走、走路、行走'], emotion: 'question' },
    '謝謝': { words: ['謝謝'], emotion: 'smile' },
};

// ⭐ 狀態分離：鏡頭狀態與 AI 辨識狀態
let camOn = false;         // 鏡頭串流狀態 (預設關閉)
let isRecognizing = false; // AI 手語辨識狀態 (預設關閉)

let sendOnEnter = true;
let isRecording = false;
let currentMainStage = 'ai'; // 'ai' 或 'me'
let isSplitMode = true;      // 預設左右並排；仍可切換成浮動子母畫面
let doubleClickSwapEnabled = localStorage.getItem('prefDoubleClickSwap') === '1';
const guestMode = new URLSearchParams(window.location.search).get('guest') === '1';
let llmBusy = false;
let textConversionBusy = false;

// 閒置監控使用：辨識、錄音或等待翻譯結果時不計入閒置時間。
window.appIdleIsBusy = () => (
    isRecognizing
    || isRecording
    || llmBusy
    || textConversionBusy
    || Boolean(pendingMsgElement)
);

const PYTHON_BASE_URL = 'http://localhost:5000';
const PYTHON_STREAM_URL = `${PYTHON_BASE_URL}/video_feed`;

// --- DOM 節點 ---
const cameraStreamWrapper = document.getElementById('cameraStreamWrapper');
const selfVideo = document.getElementById('selfVideo');
const selfAvatar = document.getElementById('selfAvatar');
const camBtn = document.getElementById('camBtn');
const camBtnIcon = document.getElementById('camBtnIcon');
const camBtnLabel = document.getElementById('camBtnLabel');
const quickCamEnableBtn = document.getElementById('quickCamEnableBtn');

// ⭐ 新增：手語辨識按鈕相關節點
const recogBtn = document.getElementById('recogBtn');
const recogBtnIcon = document.getElementById('recogBtnIcon');
const recogBtnLabel = document.getElementById('recogBtnLabel');

// 大頭貼上傳相關節點
const splitAvatarDisplay = document.getElementById('splitAvatarDisplay');
const avatarCircleBtn = document.getElementById('avatarCircleBtn');
const splitAvatarImg = document.getElementById('splitAvatarImg');
const splitAvatarDefaultIcon = document.getElementById('splitAvatarDefaultIcon');
const splitAvatarUserLabel = document.getElementById('splitAvatarUserLabel');
const avatarUploadInput = document.getElementById('avatarUploadInput');

// PiP 頂部把手之眼睛開關按鈕
const pipCamToggleBtn = document.getElementById('pipCamToggleBtn');
const pipCamIcon = document.getElementById('pipCamIcon');

const chatInput = document.getElementById('chatInput');
const chatArea = document.getElementById('chatArea'); 
const sendBtn = document.getElementById('sendBtn');
const chatEmptyState = document.getElementById('chatEmptyState');

const recordBtn = document.getElementById('recordBtn'); 
const recordBtnIcon = document.getElementById('recordBtnIcon');

const exitBtn = document.getElementById('exitBtn'); 
const exitModal = document.getElementById('exitModal');
const cancelExitBtn = document.getElementById('cancelExitBtn');
const confirmExitBtn = document.getElementById('confirmExitBtn');

const settingsBtn = document.getElementById('settingsBtn');
const quickSettingsMenu = document.getElementById('quickSettingsMenu');
const closeQuickSettingsBtn = document.getElementById('closeQuickSettingsBtn');
const enterSetting = document.getElementById('enterToSendSetting');
const enterSettingHint = document.getElementById('enterSettingHint');
const timeDisplay = document.getElementById('currentDateTime');

// 主舞台、標頭與 PiP 節點
const mainStage = document.getElementById('mainStage');
const stageWrapper = document.getElementById('stageWrapper');
const stageBadgeText = document.getElementById('stageBadgeText');
const stageBadgeIcon = document.getElementById('stageBadgeIcon');
const stageHintText = document.getElementById('stageHintText');
const splitRightHeader = document.getElementById('splitRightHeader');
const splitRightBadge = document.getElementById('splitRightBadge');
const headerSplitToggleBtn = document.getElementById('headerSplitToggleBtn');
const headerSwapBtn = document.getElementById('headerSwapBtn');

const pipWindow = document.getElementById('pipWindow');
const pipContent = document.getElementById('pipContent');
const pipDragBar = document.getElementById('pipDragBar');
const pipBadgeText = document.getElementById('pipBadgeText');
const pipSwapBtn = document.getElementById('pipSwapBtn');
const pipSplitBtn = document.getElementById('pipSplitBtn');

const chatPanel = document.getElementById('chatPanel');
const expandChat = document.getElementById('expandChat');
const toggleChat = document.getElementById('toggleChat');

// --- 🕒 時間與圖示 ---
function updateDateTime() {
    const now = new Date();
    const dateStr = now.toLocaleDateString('zh-TW', { year: 'numeric', month: '2-digit', day: '2-digit' });
    const timeStr = now.toLocaleTimeString('zh-TW', { hour12: false });
    if (timeDisplay) timeDisplay.textContent = `${dateStr} ${timeStr}`;
}
setInterval(updateDateTime, 1000);
updateDateTime();

async function syncAvatarFromDB() {
    if (guestMode) return;
    const email = localStorage.getItem('currentUserEmail');
    if (!email) return;
    try {
        const res = await fetch(`/api/auth/profile?email=${encodeURIComponent(email)}`);
        const data = await res.json();
        if (data.success && data.user) {
            localStorage.setItem('currentUserIsAdmin', data.user.is_admin === true ? '1' : '0');
            doubleClickSwapEnabled = data.user.prefDoubleClickSwap === true;
            localStorage.setItem('prefDoubleClickSwap', doubleClickSwapEnabled ? '1' : '0');
            if (data.user.avatar) {
                localStorage.setItem('currentUserAvatar', data.user.avatar);
            } else {
                localStorage.removeItem('currentUserAvatar');
            }
        }
    } catch (e) {
        console.warn('同步頭像失敗，使用本地暫存', e);
    }
}

document.addEventListener('DOMContentLoaded', async () => {
    if (window.lucide) lucide.createIcons();
    loadUserAvatar();          // 先用本地快取顯示，避免畫面空白
    setLayoutMode(true);
    await syncAvatarFromDB();  // 再用資料庫的資料更新
    loadUserAvatar();
    initCamera();
    initRecognition();
});

// =========================================================================
// ⭐ 大頭貼載入與點擊上傳更換邏輯
// =========================================================================
function loadUserAvatar() {
    const storedUser = guestMode ? '訪客體驗' : (localStorage.getItem('currentUser') || '測試使用者');
    const storedAvatar = guestMode ? null : localStorage.getItem('currentUserAvatar');

    if (splitAvatarUserLabel) splitAvatarUserLabel.textContent = storedUser;

    if (storedAvatar && splitAvatarImg) {
        splitAvatarImg.src = storedAvatar;
        splitAvatarImg.classList.remove('hidden');
        splitAvatarDefaultIcon?.classList.add('hidden');
    } else {
        splitAvatarImg?.classList.add('hidden');
        splitAvatarDefaultIcon?.classList.remove('hidden');
    }
}

avatarCircleBtn?.addEventListener('click', (e) => {
    e.stopPropagation();
    avatarUploadInput?.click();
});

avatarUploadInput?.addEventListener('change', function(e) {
    const file = e.target.files[0];
    if (!file) return;

    if (file.size > 2 * 1024 * 1024) {
        alert("頭像檔案大小請勿超過 2MB！");
        return;
    }

    const reader = new FileReader();
    reader.onload = async function(evt) {
        const base64Data = evt.target.result;
        if (!guestMode) localStorage.setItem('currentUserAvatar', base64Data);
        loadUserAvatar();

        const email = guestMode ? '' : localStorage.getItem('currentUserEmail');
        if (!email) return;
        try {
            await fetch('/api/auth/profile', {
                method: 'PUT',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ email, avatar: base64Data })
            });
        } catch (e) {
            console.warn('頭像未能同步到資料庫', e);
        }
    };
});

// =========================================================================
// 視圖狀態控管：當鏡頭關閉且處於並排或主畫面時顯示大頭貼
// =========================================================================
function updateCameraViews() {
    if (camOn) {
        selfVideo?.classList.remove('hidden');
        selfAvatar?.classList.add('hidden');
        splitAvatarDisplay?.classList.add('hidden');
    } else {
        selfVideo?.classList.add('hidden');

        if (isSplitMode || currentMainStage === 'me') {
            selfAvatar?.classList.add('hidden');
            splitAvatarDisplay?.classList.remove('hidden');
        } else {
            selfAvatar?.classList.remove('hidden');
            splitAvatarDisplay?.classList.add('hidden');
        }
    }
}

// --- ⚙️ 快捷偏好選單與鍵盤發送設定 ---
settingsBtn?.addEventListener('click', (e) => {
    e.stopPropagation();
    quickSettingsMenu?.classList.toggle('active');
});

closeQuickSettingsBtn?.addEventListener('click', () => {
    quickSettingsMenu?.classList.remove('active');
});

document.addEventListener('click', (e) => {
    if (!quickSettingsMenu?.contains(e.target) && e.target !== settingsBtn) {
        quickSettingsMenu?.classList.remove('active');
    }
});

const fontBtns = document.querySelectorAll('.font-btn');
fontBtns.forEach(btn => {
    btn.addEventListener('click', () => {
        fontBtns.forEach(b => b.classList.remove('active'));
        btn.classList.add('active');
        const size = btn.getAttribute('data-size');
        document.body.classList.remove('font-sm', 'font-md', 'font-lg');
        document.body.classList.add(`font-${size}`);
    });
});

// 套用「Enter 送出」設定到畫面
function applyEnterSetting(on) {
    sendOnEnter = on;
    if (enterSetting) enterSetting.checked = on;
    if (enterSettingHint) {
        enterSettingHint.textContent = on
            ? "開啟：Enter 送出 / Shift+Enter 換行"
            : "關閉：Shift+Enter 送出 / Enter 換行";
    }
    if (chatInput) {
        chatInput.placeholder = on
            ? "請輸入文字 (Enter 送出)..."
            : "請輸入文字 (Shift+Enter 送出)...";
    }
}

// 變更時寫回資料庫
async function savePrefToDB(pref) {
        const email = guestMode ? '' : localStorage.getItem('currentUserEmail');
    if (!email) return;
    try {
        await fetch('/api/auth/profile', {
            method: 'PUT',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ email, ...pref })
        });
    } catch (e) {
        console.warn('偏好設定未能同步到資料庫', e);
    }
}

enterSetting?.addEventListener('change', () => {
    applyEnterSetting(enterSetting.checked);
    savePrefToDB({ prefEnterToSend: enterSetting.checked });
});

// =========================================================================
// 核心切換：PiP 浮動子母畫面 ⟷ 左右 1:1 並行模式
// =========================================================================
function setLayoutMode(split) {
    isSplitMode = Boolean(split);
    if (isSplitMode) {
        mainStage?.classList.add('split-mode');
        splitRightHeader?.classList.remove('hidden');

        if (stageHintText) {
            stageHintText.textContent = "目前為左右 1:1 完全並行模式；點擊右側按鈕可縮小為浮動子母畫面。";
        }
    } else {
        mainStage?.classList.remove('split-mode');
        splitRightHeader?.classList.add('hidden');

        pipWindow.style.left = '';
        pipWindow.style.top = '';
        pipWindow.style.right = '24px';
        pipWindow.style.bottom = '24px';
        pipWindow.style.width = '260px';
        pipWindow.style.height = '180px';

        if (stageHintText) {
            stageHintText.textContent = doubleClickSwapEnabled
                ? "目前為浮動子母畫面；可依設定雙擊子畫面交換主副視圖。"
                : "目前為浮動子母畫面；可使用按鈕交換主副視圖。";
        }
    }

    updateCameraViews();
    if (window.lucide) lucide.createIcons();
    applyAvatarFraming();
    setTimeout(updateCameraAspect, 80);
}

function toggleLayoutMode() {
    setLayoutMode(!isSplitMode);
}

pipSplitBtn?.addEventListener('click', (e) => {
    e.stopPropagation();
    toggleLayoutMode();
});
headerSplitToggleBtn?.addEventListener('click', toggleLayoutMode);

// 1. 主副畫面切換 (Swap)
function swapMainAndPip() {
    const threeCanvas = document.getElementById('three-canvas');
    if (!stageWrapper || !pipContent || !threeCanvas || !cameraStreamWrapper) return;

    if (currentMainStage === 'ai') {
        stageWrapper.appendChild(cameraStreamWrapper);
        pipContent.appendChild(threeCanvas);

        currentMainStage = 'me';
        mainStage?.classList.add('camera-is-main');

        if (stageBadgeText) stageBadgeText.textContent = "你的鏡頭畫面 (主畫面)";
        if (stageBadgeIcon) stageBadgeIcon.setAttribute('data-lucide', 'camera');

        if (pipBadgeText) {
            pipBadgeText.innerHTML = '<i data-lucide="move" class="drag-icon"></i> <span class="truncate-text">🤖 手語虛擬人</span>';
        }
        if (splitRightBadge) {
            splitRightBadge.innerHTML = '<i data-lucide="bot"></i> <span class="truncate-text">手語虛擬人</span>';
            splitRightBadge.className = "panel-badge badge-stage";
        }
        if (pipCamToggleBtn) pipCamToggleBtn.style.display = 'none';
    } else {
        stageWrapper.appendChild(threeCanvas);
        pipContent.appendChild(cameraStreamWrapper);

        currentMainStage = 'ai';
        mainStage?.classList.remove('camera-is-main');

        if (stageBadgeText) stageBadgeText.textContent = "臺灣手語虛擬人 (主畫面)";
        if (stageBadgeIcon) stageBadgeIcon.setAttribute('data-lucide', 'bot');

        if (pipBadgeText) {
            pipBadgeText.innerHTML = '<i data-lucide="move" class="drag-icon"></i> <span class="truncate-text">📷 鏡頭預覽</span>';
        }
        if (splitRightBadge) {
            splitRightBadge.innerHTML = '<i data-lucide="camera"></i> <span class="truncate-text">鏡頭畫面</span>';
            splitRightBadge.className = "panel-badge badge-cam";
        }
        if (pipCamToggleBtn) pipCamToggleBtn.style.display = 'flex';
    }

    updateCameraViews();
    if (window.lucide) lucide.createIcons();
    applyAvatarFraming();
    setTimeout(updateCameraAspect, 50);
}

pipSwapBtn?.addEventListener('click', (e) => {
    e.stopPropagation();
    swapMainAndPip();
});
headerSwapBtn?.addEventListener('click', swapMainAndPip);

pipWindow?.addEventListener('dblclick', (e) => {
    if (!doubleClickSwapEnabled) return;
    if (e.target.closest('button') || e.target.classList.contains('pip-resizer') || e.target.closest('#avatarCircleBtn')) return;
    swapMainAndPip();
});

// 2. 拖曳視窗 (PointerEvent)
let dragData = null;

pipDragBar?.addEventListener('pointerdown', (e) => {
    if (isSplitMode || e.target.closest('button')) return;

    const rect = pipWindow.getBoundingClientRect();
    const parentRect = mainStage.getBoundingClientRect();

    dragData = {
        startX: e.clientX,
        startY: e.clientY,
        initLeft: rect.left - parentRect.left,
        initTop: rect.top - parentRect.top,
        parentWidth: parentRect.width,
        parentHeight: parentRect.height,
        winWidth: rect.width,
        winHeight: rect.height
    };

    pipWindow.style.right = 'auto';
    pipWindow.style.bottom = 'auto';
    pipWindow.style.left = `${dragData.initLeft}px`;
    pipWindow.style.top = `${dragData.initTop}px`;

    pipDragBar.setPointerCapture(e.pointerId);
    e.preventDefault();
});

pipDragBar?.addEventListener('pointermove', (e) => {
    if (!dragData || isSplitMode) return;

    const dx = e.clientX - dragData.startX;
    const dy = e.clientY - dragData.startY;

    let newLeft = dragData.initLeft + dx;
    let newTop = dragData.initTop + dy;

    newLeft = Math.max(0, Math.min(newLeft, dragData.parentWidth - dragData.winWidth));
    newTop = Math.max(0, Math.min(newTop, dragData.parentHeight - dragData.winHeight));

    pipWindow.style.left = `${newLeft}px`;
    pipWindow.style.top = `${newTop}px`;
});

const stopDrag = (e) => {
    if (!dragData) return;
    try { pipDragBar.releasePointerCapture(e.pointerId); } catch (_) {}
    dragData = null;
};
pipDragBar?.addEventListener('pointerup', stopDrag);
pipDragBar?.addEventListener('pointercancel', stopDrag);

// 3. 邊緣與四角拉伸縮放 (Resize Handles)
let resizeData = null;
const resizers = document.querySelectorAll('.pip-resizer');

resizers.forEach(resizer => {
    resizer.addEventListener('pointerdown', (e) => {
        if (isSplitMode) return;
        e.stopPropagation();

        const rect = pipWindow.getBoundingClientRect();
        const parentRect = mainStage.getBoundingClientRect();

        resizeData = {
            dir: resizer.getAttribute('data-direction'),
            startX: e.clientX,
            startY: e.clientY,
            initWidth: rect.width,
            initHeight: rect.height,
            initLeft: rect.left - parentRect.left,
            initTop: rect.top - parentRect.top,
            parentWidth: parentRect.width,
            parentHeight: parentRect.height
        };

        pipWindow.style.right = 'auto';
        pipWindow.style.bottom = 'auto';
        pipWindow.style.left = `${resizeData.initLeft}px`;
        pipWindow.style.top = `${resizeData.initTop}px`;

        resizer.setPointerCapture(e.pointerId);
        e.preventDefault();
    });

    resizer.addEventListener('pointermove', (e) => {
        if (!resizeData || isSplitMode) return;

        const dx = e.clientX - resizeData.startX;
        const dy = e.clientY - resizeData.startY;
        const dir = resizeData.dir;

        let newW = resizeData.initWidth;
        let newH = resizeData.initHeight;
        let newL = resizeData.initLeft;
        let newT = resizeData.initTop;

        const minW = 180;
        const minH = 120;
        const maxW = resizeData.parentWidth * 0.85;
        const maxH = resizeData.parentHeight * 0.85;

        if (dir.includes('right')) {
            newW = Math.max(minW, Math.min(resizeData.initWidth + dx, maxW));
        }
        if (dir.includes('bottom')) {
            newH = Math.max(minH, Math.min(resizeData.initHeight + dy, maxH));
        }
        if (dir.includes('left')) {
            const possibleW = resizeData.initWidth - dx;
            if (possibleW >= minW && possibleW <= maxW) {
                newW = possibleW;
                newL = resizeData.initLeft + dx;
            }
        }
        if (dir.includes('top')) {
            const possibleH = resizeData.initHeight - dy;
            if (possibleH >= minH && possibleH <= maxH) {
                newH = possibleH;
                newT = resizeData.initTop + dy;
            }
        }

        pipWindow.style.width = `${newW}px`;
        pipWindow.style.height = `${newH}px`;
        pipWindow.style.left = `${newL}px`;
        pipWindow.style.top = `${newT}px`;

        updateCameraAspect();
    });

    const stopResize = (e) => {
        if (!resizeData) return;
        try { resizer.releasePointerCapture(e.pointerId); } catch (_) {}
        resizeData = null;
        updateCameraAspect();
    };
    resizer.addEventListener('pointerup', stopResize);
    resizer.addEventListener('pointercancel', stopResize);
});

// =========================================================================
// ⭐ 獨立功能 1：鏡頭串流控制 (Camera Stream)
// =========================================================================
function appendSystemStatus(message) {
    if (!chatArea || !message) return;

    chatEmptyState?.classList.add('hidden');

    const msgContainer = document.createElement('div');
    msgContainer.className = 'msg-container system-status new-group';

    const bubble = document.createElement('div');
    bubble.className = 'bubble status-bubble just-arrived';
    bubble.textContent = message;
    msgContainer.appendChild(bubble);

    chatArea.appendChild(msgContainer);
    chatArea.scrollTo({
        top: chatArea.scrollHeight,
        behavior: 'smooth'
    });
}

async function toggleCameraState(targetState = null) {
    camOn = targetState !== null ? targetState : !camOn;

    try {
        await fetch(`${PYTHON_BASE_URL}/api/toggle-camera`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ active: camOn })
        });
    } catch (err) {
        console.error("無法同步鏡頭狀態至後端:", err);
    }

    if (camOn) {
        if (selfVideo) {
            selfVideo.src = PYTHON_STREAM_URL;
            selfVideo.classList.remove('hidden');
        }
        if (camBtnIcon) camBtnIcon.textContent = "📹";
        if (camBtnLabel) camBtnLabel.textContent = "關閉鏡頭";
        if (camBtn) camBtn.classList.remove('cam-off');

        if (pipCamIcon) pipCamIcon.setAttribute('data-lucide', 'eye');
        if (pipCamToggleBtn) {
            pipCamToggleBtn.title = "點擊關閉鏡頭";
            pipCamToggleBtn.classList.remove('cam-off-state');
        }
    } else {
        if (selfVideo) {
            selfVideo.src = "";
            selfVideo.classList.add('hidden');
        }
        if (camBtnIcon) camBtnIcon.textContent = "🚫";
        if (camBtnLabel) camBtnLabel.textContent = "開啟鏡頭";
        if (camBtn) camBtn.classList.add('cam-off');

        if (pipCamIcon) pipCamIcon.setAttribute('data-lucide', 'eye-off');
        if (pipCamToggleBtn) {
            pipCamToggleBtn.title = "點擊開啟鏡頭";
            pipCamToggleBtn.classList.add('cam-off-state');
        }
    }

    updateCameraViews();
    if (window.lucide) lucide.createIcons();
    appendSystemStatus(camOn ? '📹 鏡頭已開啟' : '⏹️ 鏡頭已關閉');
}

function initCamera() {
    camOn = false;
    if (selfVideo) {
        selfVideo.src = "";
        selfVideo.classList.add('hidden');
    }
    if (camBtnIcon) camBtnIcon.textContent = "🚫";
    if (camBtnLabel) camBtnLabel.textContent = "開啟鏡頭";
    if (camBtn) camBtn.classList.add('cam-off');

    if (pipCamIcon) pipCamIcon.setAttribute('data-lucide', 'eye-off');
    if (pipCamToggleBtn) {
        pipCamToggleBtn.title = "點擊開啟鏡頭";
        pipCamToggleBtn.classList.add('cam-off-state');
    }

    updateCameraViews();
    if (window.lucide) lucide.createIcons();
}

camBtn?.addEventListener('click', () => toggleCameraState());
quickCamEnableBtn?.addEventListener('click', () => toggleCameraState(true));
pipCamToggleBtn?.addEventListener('click', (e) => {
    e.stopPropagation();
    toggleCameraState();
});

// =========================================================================
// ⭐ 獨立功能 2：AI 手語辨識控制 (AI Recognition & Polling)
// =========================================================================
async function toggleRecognitionState(targetState = null) {
    isRecognizing = targetState !== null ? targetState : !isRecognizing;

    try {
        await fetch(`${PYTHON_BASE_URL}/api/toggle-recognition`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ active: isRecognizing })
        });
    } catch (err) {
        console.warn("無法同步辨識狀態至後端 (可能未實作此API，維持前端輪詢開關):", err);
    }

    // ⭐ 更新辨識按鈕的 UI 狀態與樣式
    if (isRecognizing) {
        startPollingAI();
        appendSystemStatus('⏳ 正在辨識中...');
        if (recogBtnIcon) recogBtnIcon.textContent = "🟢";
        if (recogBtnLabel) recogBtnLabel.textContent = "停止辨識";
        if (recogBtn) {
            recogBtn.style.background = "#00ffcc";
            recogBtn.style.color = "#000";
        }
        console.log("🟢 [AI辨識] 已開始辨識。");
    } else {
        // 停止的是相機辨識，不停止結果輪詢；避免已送出的 LLM 請求完成後
        // 因為前端停止 polling 而看不到最終句子。
        startPollingAI();
        appendSystemStatus('⏸️ 已停止擷取新畫面，背景翻譯仍會完成');
        if (recogBtnIcon) recogBtnIcon.textContent = "⏹️";
        if (recogBtnLabel) recogBtnLabel.textContent = "開始辨識";
        if (recogBtn) {
            recogBtn.style.background = "#222";
            recogBtn.style.color = "#fff";
        }
        console.log("⏸️ [AI辨識] 已停止擷取新畫面；已送出的 LLM 翻譯仍會繼續。");
    }
}

function initRecognition() {
    isRecognizing = false;
    // 新頁面先清除本地候選畫面與輪詢，避免第一個 GET 在後端重置前
    // 讀到上一個辨識工作階段的兩個句子。
    if (pendingMsgElement?.parentNode) {
        pendingMsgElement.parentNode.removeChild(pendingMsgElement);
    }
    pendingMsgElement = null;
    removeCandidateChooser();
    pendingCandidateSentences = [];
    if (chatEmptyState && chatArea && !chatArea.querySelector('.msg-container')) {
        chatEmptyState.classList.remove('hidden');
    }
    stopPollingAI();
    stopPollingLiveWords();

    // 後端程序會跨頁面持續執行，因此要明確建立新的辨識工作階段。
    // reset_session 完成後才開始輪詢，確保不會短暫顯示上一頁的候選句。
    fetch(`${PYTHON_BASE_URL}/api/toggle-recognition`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ active: false, reset_session: true })
    }).catch(() => {
        // 後端尚未啟動時，保留前端的未開始狀態，待使用者按下開始辨識再同步。
    }).finally(() => {
        startPollingAI();
        startPollingLiveWords();
    });
    if (recogBtnIcon) recogBtnIcon.textContent = "⏹️";
    if (recogBtnLabel) recogBtnLabel.textContent = "開始辨識";
    if (recogBtn) {
        recogBtn.style.background = "#222";
        recogBtn.style.color = "#fff";
    }
}

// 綁定辨識按鈕點擊事件
recogBtn?.addEventListener('click', () => toggleRecognitionState());

// 支援透過全域函式呼叫辨識切換
window.toggleRecognitionState = toggleRecognitionState;

// --- DOM 節點擴充 ---
const camBgLayer = document.getElementById('camBgLayer');
const camBgUploadInput = document.getElementById('camBgUploadInput');
const resetCamBgBtn = document.getElementById('resetCamBgBtn');

// =========================================================================
// ⭐ 鏡頭自訂背景圖片邏輯 (支援上傳、預覽與 LocalStorage 保存)
// =========================================================================
function loadCustomCamBackground() {
    const savedBg = localStorage.getItem('customCamBg');
    if (savedBg && camBgLayer) {
        camBgLayer.style.backgroundImage = `url("${savedBg}")`;
    }
}

camBgUploadInput?.addEventListener('change', function(e) {
    const file = e.target.files[0];
    if (!file) return;

    if (file.size > 4 * 1024 * 1024) {
        alert('背景圖片大小請勿超過 4MB！');
        return;
    }

    const reader = new FileReader();
    reader.onload = function(evt) {
        const base64Img = evt.target.result;
        if (camBgLayer) {
            camBgLayer.style.backgroundImage = `url("${base64Img}")`;
        }
        localStorage.setItem('customCamBg', base64Img);
    };
    reader.readAsDataURL(file);
});

resetCamBgBtn?.addEventListener('click', () => {
    localStorage.removeItem('customCamBg');
    if (camBgLayer) {
        camBgLayer.style.backgroundImage = '';
    }
    alert('已恢復預設鏡頭背景！');
});

document.addEventListener('DOMContentLoaded', () => {
    loadCustomCamBackground();
});

// --- 🚪 退出彈窗 ---
if (exitBtn) exitBtn.onclick = () => exitModal?.classList.add('active');
if (cancelExitBtn) cancelExitBtn.onclick = () => exitModal?.classList.remove('active');
if (confirmExitBtn) confirmExitBtn.onclick = async () => {
    if (confirmExitBtn.disabled) return;
    confirmExitBtn.disabled = true;
    try {
        await finalizeUnselectedCandidatesBeforeExit();
        await stopRecognitionAndCameraBeforeExit();
    } finally {
        window.location.href = guestMode ? 'index.html' : 'home.html';
    }
};
exitModal?.addEventListener('click', (e) => {
    if (e.target === exitModal) exitModal.classList.remove('active');
});

// --- 💬 對話與訊息發送 ---
window.sendMessage = function(customText = null, senderType = 'ai', displayName = 'AI 手語翻譯', fromVoice = false, replayData = null) {
    const chatArea = document.getElementById('chatArea');
    if (!chatArea) return;

    let rawText = customText !== null ? customText : (chatInput ? chatInput.value : "");
    if (!rawText) return;
    
    const text = String(rawText).trim();
    if (!text) return;

    if (chatEmptyState) {
        chatEmptyState.classList.add('hidden');
    }

    const currentSender = customText !== null ? senderType : 'me'; 
    const currentDisplayName = customText !== null ? displayName : '我';

    const msgContainer = document.createElement('div');
    msgContainer.className = `msg-container ${currentSender}`;

    if (window.lastSender !== currentSender) {
        const nameDiv = document.createElement('div');
        nameDiv.className = 'msg-username';
        nameDiv.textContent = currentDisplayName;
        msgContainer.appendChild(nameDiv);
        msgContainer.classList.add('new-group');
    } else {
        msgContainer.classList.add('consecutive');
    }

    const messageRow = document.createElement('div');
    messageRow.className = 'message-row';

    const bubbleDiv = document.createElement('div');
    bubbleDiv.className = 'bubble just-arrived';
    bubbleDiv.textContent = text;
    messageRow.appendChild(bubbleDiv);

    // 完整翻譯訊息提供動作重播；播放時優先使用後端驗證過的 Gloss 詞序。
    const replaySequence = Array.isArray(replayData?.glossSequence)
        ? replayData.glossSequence.filter(word => word && !/^(Q_|ASPECT_|NEG_)/.test(String(word)))
        : [];
    if (currentSender === 'ai' && replayData
        && (replaySequence.length > 0 || replayData.allowTextFallback)) {
        const replayBtn = document.createElement('button');
        replayBtn.type = 'button';
        replayBtn.className = 'replay-gesture-btn';
        replayBtn.title = '重播這則訊息的手語動作';
        replayBtn.setAttribute('aria-label', '重播這則訊息的手語動作');
        replayBtn.innerHTML = '<span aria-hidden="true">↻</span><span>重播動作</span>';
        replayBtn.addEventListener('click', () => {
            if (replaySequence.length > 0 && typeof window.playGlossSequence === 'function') {
                window.playGlossSequence(replaySequence);
            } else if (replayData.allowTextFallback && typeof window.playGesture === 'function') {
                window.playGesture(replayData.text || text);
            }
        });
        messageRow.appendChild(replayBtn);
    }

    msgContainer.appendChild(messageRow);

    chatArea.appendChild(msgContainer);
    window.lastSender = currentSender;

    // 歷史紀錄由後端資料庫保存；未載入 recorder 時仍可正常使用翻譯功能
    let historyWrite = Promise.resolve();
    if (typeof window.recordChatMessage === 'function') {
        historyWrite = window.recordChatMessage({
            sender: currentSender,
            name: currentDisplayName,
            text,
            fromVoice
        });
    }

    // 使用者送出的訊息（打字或語音）→ 轉成手語語序並交給 3D 模型播放
    if (currentSender === 'me') {
        window.submitTextToSign(text);
    }

    if (customText === null && chatInput) {
        chatInput.value = "";
        chatInput.style.height = 'auto';
    }

    chatArea.scrollTo({
        top: chatArea.scrollHeight,
        behavior: 'smooth'
    });
    return historyWrite;
};

function autoResizeTextarea() {
    if (chatInput) {
        chatInput.style.height = 'auto';
        chatInput.style.height = (chatInput.scrollHeight) + 'px';
    }
}

if (chatInput) {
    chatInput.addEventListener('keydown', (e) => {
        if (e.key === 'Enter') {
            if (sendOnEnter) {
                if (!e.shiftKey) {
                    e.preventDefault();
                    window.sendMessage();
                }
            } else {
                if (e.shiftKey) {
                    e.preventDefault();
                    window.sendMessage();
                }
            }
        }
    });
    chatInput.addEventListener('input', autoResizeTextarea);
}

if (sendBtn) sendBtn.onclick = () => window.sendMessage(); 

// --- 🎤 錄音與語音轉文字 ---
let mediaRecorder;
let audioChunks = [];

if (recordBtn) {
    recordBtn.onclick = async () => {
        if (!mediaRecorder) {
            try {
                const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
                mediaRecorder = new MediaRecorder(stream);
                
                mediaRecorder.ondataavailable = e => {
                    if (e.data.size > 0) audioChunks.push(e.data);
                };
                
                mediaRecorder.onstop = async () => {
                    const audioBlob = new Blob(audioChunks, { type: 'audio/webm' });
                    audioChunks = [];
                    
                    const formData = new FormData();
                    formData.append('audio', audioBlob, 'recording.webm');
                    
                    try {
                        const response = await fetch(`${PYTHON_BASE_URL}/api/transcribe`, {
                            method: 'POST',
                            body: formData
                        });
                        const result = await response.json();
                        if (result.text && result.text.trim() !== '') {
                    window.sendMessage(result.text, 'me', '我', true);
                        }
                    } catch (err) {
                        console.error("Whisper 辨識失敗:", err);
                    }
                };
            } catch (err) {
                alert("無法開啟麥克風，請確認瀏覽器授權。");
                return;
            }
        }

        if (mediaRecorder.state === "inactive") {
            audioChunks = [];
            mediaRecorder.start();
            isRecording = true;

            recordBtn.classList.add('recording');
            recordBtn.title = "點擊停止語音輸入";
            if (recordBtnIcon) recordBtnIcon.setAttribute('data-lucide', 'square');
            if (window.lucide) lucide.createIcons();
        } else {
            mediaRecorder.stop();
            isRecording = false;

            recordBtn.classList.remove('recording');
            recordBtn.title = "開始語音輸入";
            if (recordBtnIcon) recordBtnIcon.setAttribute('data-lucide', 'mic');
            if (window.lucide) lucide.createIcons();
        }
    };
}

// --- ◀ 聊天室推擠收合 ---
if (toggleChat) {
    toggleChat.onclick = () => {
        chatPanel?.classList.add('collapsed');
        expandChat?.classList.remove('hidden');
        mainStage?.classList.add('chat-collapsed-mode');
        setTimeout(updateCameraAspect, 260);
    };
}

if (expandChat) {
    expandChat.onclick = () => {
        chatPanel?.classList.remove('collapsed');
        expandChat?.classList.add('hidden');
        mainStage?.classList.remove('chat-collapsed-mode');
        setTimeout(updateCameraAspect, 260);
    };
}

// =========================================================================
// ⭐ 表情控制函式 (支援自訂單字與形態鍵對應)
// =========================================================================
function applyFacialExpressionWeights() {
    if (avatarMeshesWithMorphs.length === 0) return;

    avatarMeshesWithMorphs.forEach(mesh => {
        const dict = mesh.morphTargetDictionary;
        const influences = mesh.morphTargetInfluences;
        if (!dict || !influences) return;

        // 1. 權重歸零
        Object.keys(dict).forEach(key => {
            influences[dict[key]] = 0.0;
        });

        // 2. 啟動 Excel 對應列中所有值為 1 的形態鍵。
        activeExpressionTargets.forEach(targetKey => {
            if (dict[targetKey] !== undefined) influences[dict[targetKey]] = 1.0;
        });
    });
}

window.playFacialExpression = function(emotionKey = 'neutral') {
    const emotionMapping = {
        '快樂': 'Fcl_ALL_Joy',
        '難過': 'Fcl_ALL_Sorrow',
        "痛、疼": 'Fcl_ALL_Sorrow',
        'fun': 'Fcl_ALL_Fun',
        '生氣': 'Fcl_ALL_Angry',
        'surprised': 'Fcl_ALL_Surprised'
    };

    const mappedTargets = Array.isArray(emotionKey)
        ? emotionKey
        : (getFaceExpressionTargets(emotionKey) || [emotionMapping[emotionKey]])
            .filter(Boolean);
    // 動作結束時使用真正的零權重中性狀態，確保上一個表情不會留在模型上。
    // 未知詞彙也清除表情，不使用模型的 Fcl_ALL_Neutral 形態鍵。
    activeExpressionTargets = emotionKey === 'neutral'
        ? []
        : mappedTargets.slice();

    // 立即套用一次，之後由 render loop 持續維持到動作 finished 事件。
    applyFacialExpressionWeights();

    console.log(`😊 [表情切換] 目標單字情境: ${Array.isArray(emotionKey) ? 'Excel 對照' : emotionKey} -> 形態鍵: ${activeExpressionTargets.join(', ')}`);
};

// --- 🎨 3D AI 虛擬人 ---
function init3D() {
    const canvas = document.getElementById('three-canvas');
    if (!canvas) return;
    const container = canvas.parentElement;

    scene = new THREE.Scene();
    scene.background = null; 

    camera = new THREE.PerspectiveCamera(45, container.clientWidth / container.clientHeight, 0.1, 100);
    camera.position.set(0, 1.25, 1.4);
    camera.lookAt(0, 1.25, 0);

    renderer = new THREE.WebGLRenderer({ canvas: canvas, antialias: true, alpha: true });
    renderer.setSize(container.clientWidth, container.clientHeight, false);
    renderer.setPixelRatio(window.devicePixelRatio);
    renderer.outputColorSpace = THREE.SRGBColorSpace; 
    renderer.toneMapping = THREE.ACESFilmicToneMapping; 
    
    const ambientLight = new THREE.AmbientLight(0xffffff, 1.2); 
    scene.add(ambientLight);

    const mainLight = new THREE.DirectionalLight(0xffffff, 1.8);
    mainLight.position.set(2, 4, 3); 
    scene.add(mainLight);

    const fillLight = new THREE.DirectionalLight(0xffffff, 0.8);
    fillLight.position.set(-2, 2, 2); 
    scene.add(fillLight);

    const loader = new GLTFLoader();
    loader.load('/models/model.glb', (gltf) => {
        const model = gltf.scene;
        scene.add(model);
        
        model.position.set(0, 0, 0);
        model.scale.set(1, 1, 1); 

        avatarMeshesWithMorphs = []; 

        model.traverse((child) => {
            if (child.isMesh) {
                if (child.material) {
                    if (child.material.metalness !== undefined) child.material.metalness = 0.1; 
                    if (child.material.roughness !== undefined) child.material.roughness = 0.6; 
                }
                if (child.morphTargetDictionary && child.morphTargetInfluences) {
                    avatarMeshesWithMorphs.push(child);
                }
            }
        });

        // ⭐⭐⭐ 在 Console 最前面印出詳細抓到的表情與形態鍵清單 ⭐⭐⭐
        console.group(`🤖 [3D 模型表情/形態鍵載入報告] 成功抓取 ${avatarMeshesWithMorphs.length} 個包含表情的網格`);
        avatarMeshesWithMorphs.forEach((mesh, index) => {
            console.log(`網格 #${index + 1} 名稱: "${mesh.name}"`);
            const morphEntries = Object.entries(mesh.morphTargetDictionary).map(([morphName, morphIndex]) => ({
                '形態鍵名稱 (Morph Target)': morphName,
                '陣列索引編號 (Index)': morphIndex
            }));
            console.table(morphEntries);
        });
        console.groupEnd();

        mixer = new THREE.AnimationMixer(model);
        mixer.timeScale = 0.5;
        allActions = {}; 

        if (gltf.animations && gltf.animations.length > 0) {
            console.groupCollapsed(`📦 [模型動畫清單] 成功載入 ${gltf.animations.length} 個動畫剪輯`);
            const loadedClips = gltf.animations.map((clip, idx) => {
                const action = mixer.clipAction(clip);
                action.setLoop(THREE.LoopOnce);
                action.clampWhenFinished = true;
                allActions[clip.name] = action;

                let simpleName = clip.name.includes('|') ? clip.name.split('|').pop() : clip.name;
                simpleName = simpleName.split('_')[0].trim();

                return {
                    '序號': idx + 1,
                    '原始 Clip 名稱': clip.name,
                    '解析對應單字': simpleName,
                    '長度(秒)': clip.duration.toFixed(2)
                };
            });
            console.table(loadedClips);
            console.groupEnd();

            const defaultActionKey = Object.keys(allActions)[0];
            if (defaultActionKey) {
                allActions[defaultActionKey].play();
                activeBodyAction = allActions[defaultActionKey];
            }
        }

        // ⭐ 動作播放完畢時，自動恢復預設表情 (Neutral)
        mixer.addEventListener('finished', (e) => {
            // 只處理「目前這個」動作的結束；被新請求打斷的舊動作結束時要忽略
            if (e.action !== activeBodyAction) return;
            if (gestureQueue.length > 0) {
                const nextActionKey = gestureQueue.shift();
                const nextExpression = gestureExpressionQueue.shift() || null;
                console.log(`▶️ [佇列播放] 播放下一動作: [${nextActionKey}]，剩餘排隊動作數: ${gestureQueue.length}`);
                executeSingleAction(nextActionKey, nextExpression);
            } else {
                isPlayingQueue = false;
                gestureExpressionQueue = [];
                window.playFacialExpression('neutral'); 
                console.log("🏁 [佇列播放完畢] 手勢序列動作已全數演示完畢。");
            }
        });

    }, undefined, (error) => {
        console.error("3D 模型載入失敗：", error);
    });

    const clock = new THREE.Clock();
    function animate() {
        requestAnimationFrame(animate);
        const delta = clock.getDelta();
        if (mixer) mixer.update(delta);
        // 某些模型或動作更新時會重設 Morph Target 權重；持續套用可讓表情
        // 跟隨目前動作直到 mixer 的 finished 事件，而不會提早恢復中性表情。
        applyFacialExpressionWeights();
        renderer.render(scene, camera);
    }
    animate();
}

function updateCameraAspect() {
    const canvas = document.getElementById('three-canvas');
    if (!canvas || !camera || !renderer) return;
    const container = canvas.parentElement;
    if (!container) return;

    const width = container.clientWidth;
    const height = container.clientHeight;
    if (width === 0 || height === 0) return;

    applyAvatarFraming();
    camera.aspect = width / height;
    camera.updateProjectionMatrix();
    renderer.setSize(width, height, false);
}

// AI 虛擬人作為主畫面時使用近景構圖，讓畫面下緣落在髖胯附近；
// 左右並排或鏡頭作為主畫面時維持原本的全景比例。
function applyAvatarFraming() {
    if (!camera) return;

    const isAiCloseUp = !isSplitMode && currentMainStage === 'ai';
    camera.zoom = isAiCloseUp ? 1.35 : 1.0;
    camera.position.set(0, isAiCloseUp ? 1.32 : 1.25, 1.4);
    // 將視線中心略往下，讓虛擬人在畫面中上移；放大後下緣約停在髖胯處。
    camera.lookAt(0, isAiCloseUp ? 1.30 : 1.25, 0);
    camera.updateProjectionMatrix();
}

if (window.ResizeObserver) {
    const resizeObserver = new ResizeObserver(() => {
        window.requestAnimationFrame(updateCameraAspect);
    });
    if (stageWrapper) resizeObserver.observe(stageWrapper);
    if (pipContent) resizeObserver.observe(pipContent);
}

document.addEventListener('DOMContentLoaded', async () => {
    // 確保 Excel 同義詞索引完成後才載入動畫，避免使用者快速操作時仍只比對原始 Clip 名稱。
    await actionSynonymReady;
    init3D();
});

// --- 輔助函式：根據文字尋找模型 clip key ---
const ACTION_SYNONYM_SEPARATOR = /[、,，\/／;；]+/;

function normalizeActionWord(value) {
    // Excel/LLM labels sometimes contain full-width punctuation (for
    // example 「大＿A」).  NFKC makes those labels comparable to the GLB clip
    // name while leaving Chinese characters unchanged.
    return String(value || '').normalize('NFKC').replace(/\s+/g, '').trim().toLowerCase();
}

/**
 * 動畫名稱可能是「做、辦、工作、上班_A」。
 * 尾端的 _A/_B/_N/_S 是動作變體，不是詞的一部分；前面的分隔詞則都是
 * 同一個 Clip 可接受的同義詞。回傳變體與拆開後的詞，供 findActionKey 比對。
 */
function parseActionAliases(value) {
    let raw = String(value || '').trim();
    // Fusion may preserve an ambiguous candidate as [A/B].  The playback
    // layer can still choose a matching animation from that candidate list.
    if (raw.startsWith('[') && raw.endsWith(']')) {
        raw = raw.slice(1, -1).trim();
    }
    const variantMatch = raw.match(/_([ABNS])$/i);
    const variant = variantMatch ? variantMatch[1].toUpperCase() : null;
    if (variantMatch) raw = raw.slice(0, -variantMatch[0].length);

    const aliases = raw
        .split(ACTION_SYNONYM_SEPARATOR)
        .map(normalizeActionWord)
        .filter(Boolean);

    return { variant, aliases };
}

function expandExcelActionAliases(aliases) {
    const expanded = [...aliases];
    for (const alias of aliases) {
        const synonyms = actionSynonymLookup.get(alias) || [];
        for (const synonym of synonyms) {
            const normalized = normalizeActionWord(synonym);
            if (normalized && !expanded.includes(normalized)) expanded.push(normalized);
            const base = normalized.replace(/_(?:a|b|n|s)$/i, '');
            if (base && !expanded.includes(base)) expanded.push(base);
        }
    }
    return expanded;
}

function findActionKey(word) {
    if (!word) return null;
    const availableKeys = Object.keys(allActions);
    if (availableKeys.length === 0) return null;

    const target = parseActionAliases(word);
    target.aliases = expandExcelActionAliases(target.aliases);
    if (target.aliases.length === 0) return null;

    // Prefer a direct normalized clip-name match.  This keeps a standalone
    // Gloss such as 「大」 tied to the exact animation even when an alias
    // index or a variant suffix is present in the incoming token.
    const normalizedTarget = normalizeActionWord(word).replace(/_(?:a|b|n|s)$/i, '');
    const direct = availableKeys.find(key => {
        const clipName = key.includes('|') ? key.split('|').pop() : key;
        return normalizeActionWord(clipName).replace(/_(?:a|b|n|s)$/i, '') === normalizedTarget;
    });
    if (direct) return direct;

    // 先找完整名稱相同的 Clip，避免「上班_A」被另一個同義詞 Clip 搶走。
    const exact = availableKeys.find(key => {
        const clipName = key.includes('|') ? key.split('|').pop() : key;
        const clip = parseActionAliases(clipName);
        clip.aliases = expandExcelActionAliases(clip.aliases);
        const sameVariant = !target.variant || !clip.variant || target.variant === clip.variant;
        return sameVariant
            && clip.aliases.length === target.aliases.length
            && clip.aliases.every((alias, index) => alias === target.aliases[index]);
    });
    if (exact) return exact;

    // 再用任一同義詞比對，讓「做／辦／工作／上班」都能找到同一個 Clip。
    return availableKeys.find(key => {
        const clipName = key.includes('|') ? key.split('|').pop() : key;
        const clip = parseActionAliases(clipName);
        clip.aliases = expandExcelActionAliases(clip.aliases);
        const sameVariant = !target.variant || !clip.variant || target.variant === clip.variant;
        return sameVariant && target.aliases.some(alias => clip.aliases.includes(alias));
    });
}

// --- 執行單一動作播放切換 ---
function executeSingleAction(actionKey, expressionTargets = null) {
    if (!allActions[actionKey]) return;
    const nextAction = allActions[actionKey];

    // 每個動作開始時套用該詞在 Excel 中的全部表情設定。
    if (expressionTargets && expressionTargets.length > 0) {
        window.playFacialExpression(expressionTargets);
    }

    if (activeBodyAction && activeBodyAction !== nextAction) {
        activeBodyAction.fadeOut(0.18);
    }
    nextAction.reset();
    nextAction.fadeIn(0.18);
    nextAction.play();
    activeBodyAction = nextAction;
}

// =========================================================================
// ⭐ 核心手語動作與表情連動播放 (單字精確對應表情)
// =========================================================================
window.playGesture = function(input) {
    if (!input || !mixer) return;
    const cleanInput = String(input).trim();
    if (!cleanInput) return;

    const targetSentence = cleanInput.replace(/\s+/g, '').toLowerCase();

    console.group(`🎯 [手勢辨識請求] 輸入文字: "${cleanInput}"`);

    // 1. 檢查是否為「指定句子」映射
    let matchedSentenceKey = Object.keys(SENTENCE_MAPPINGS).find(
        key => key.replace(/\s+/g, '').toLowerCase() === targetSentence
    );

    if (matchedSentenceKey) {
        const mappingObj = SENTENCE_MAPPINGS[matchedSentenceKey];
        const words = mappingObj.words;
        const emotion = mappingObj.emotion || 'neutral';

        window.playFacialExpression(emotion);

        console.log(`📖 匹配到指定句子: "${matchedSentenceKey}"，表情: ${emotion}`);
        console.log(`🧩 對應單字拆解序列 (${words.length} 個):`, words);

        const validActionKeys = [];
        const validExpressions = [];
        const mappingResults = words.map((w, index) => {
            const key = findActionKey(w);
            if (key) {
                validActionKeys.push(key);
                validExpressions.push(getFaceExpressionTargets(w) || ['Fcl_ALL_Neutral']);
            }
            return {
                '順序': index + 1,
                '目標單字': w,
                '匹配結果': key ? '✅ 找到' : '❌ 未找到',
                '模型動畫 Clip': key || '無'
            };
        });

        console.table(mappingResults);

        if (validActionKeys.length > 0) {
            gestureQueue = validActionKeys;
            gestureExpressionQueue = validExpressions;
            isPlayingQueue = true;
            const firstKey = gestureQueue.shift();
            const firstExpression = gestureExpressionQueue.shift() || null;
            console.log(`🚀 開始播放第 1 個單字動作: [${firstKey}]`);
            console.groupEnd();
            executeSingleAction(firstKey, firstExpression || (emotion === 'neutral' ? null : getFaceExpressionTargets(emotion)));
            return;
        } else {
            console.warn("⚠️ 該句子拆解出的單字均無對應動作模型！");
        }
    }

    // 2. 若非映射句子，嘗試當作單字比對
    const singleActionKey = findActionKey(cleanInput);

    if (singleActionKey) {
        // ⭐ 讓表情直接對應輸入的單字名稱
        const expressionTargets = getFaceExpressionTargets(cleanInput);
        window.playFacialExpression(expressionTargets || cleanInput);

        console.log(`✅ 單字精確匹配成功！`);
        console.table([{
            '輸入單字': cleanInput,
            '對應模型動作': singleActionKey,
            '比對狀態': '成功'
        }]);
        console.groupEnd();

        gestureQueue = [];
        gestureExpressionQueue = [];
        isPlayingQueue = false;
        executeSingleAction(singleActionKey, expressionTargets);
    } else {
        window.playFacialExpression('neutral');
        console.warn(`❌ 模型中未找到與 "${cleanInput}" 對應的手語動作！`);
        console.groupEnd();

        window.sendMessage("此詞尚未收錄於資料庫中", 'ai', 'AI 手語翻譯');
    }
};

// =========================================================================
// ⭐ 一般中文 → 手語單字 + 手語語序 → 3D 模型播放
// =========================================================================
// 系統標記（疑問 / 體貌 / 否定），不是動作
const isGlossMarker = (g) => /^(Q_|ASPECT_|NEG_)/.test(String(g));

// 播放「已經是手語語序」的單字陣列
window.playGlossSequence = function(glossSequence) {
    if (!mixer || !Array.isArray(glossSequence)) return { played: [], missing: [] };

    const isQuestion = glossSequence.some(g => /^Q_/.test(String(g)));
    const words = glossSequence.filter(g => g && !isGlossMarker(g));

    const keys = [];
    const expressions = [];
    const played = [];
    const missing = [];
    words.forEach(w => {
        const key = findActionKey(w);
        if (key) {
            keys.push(key);
            expressions.push(getFaceExpressionTargets(w) || ['Fcl_ALL_Neutral']);
            played.push(w);
        }
        else { missing.push(w); }
    });

    console.group(`🧩 [手語序播放] ${words.join(' → ')}`);
    console.table(words.map((w, i) => ({
        '順序': i + 1, '單字': w, '模型動畫': findActionKey(w) || '❌ 無'
    })));
    console.groupEnd();

    if (keys.length === 0) return { played, missing };

    window.playFacialExpression(isQuestion ? 'question' : 'neutral');
    gestureQueue = keys;
    gestureExpressionQueue = expressions;
    isPlayingQueue = true;
    const firstKey = gestureQueue.shift();
    const firstExpression = gestureExpressionQueue.shift() || null;
    executeSingleAction(firstKey, firstExpression);
    return { played, missing };
};

// 文字 / 語音共用入口：呼叫後端轉手語序，再播放
window.submitTextToSign = async function(text) {
    const sentence = String(text || '').trim();
    if (!sentence) return;

    // 預先指定的示範句子維持原本的快速路徑（不呼叫 LLM）
    const norm = sentence.replace(/\s+/g, '').toLowerCase();
    if (Object.keys(SENTENCE_MAPPINGS).some(k => k.replace(/\s+/g, '').toLowerCase() === norm)) {
        window.playGesture(sentence);
        return;
    }

    const pending = createPendingBubble('⏳ 正在轉換成手語語序...');
    textConversionBusy = true;
    try {
        const res = await fetch(`${PYTHON_BASE_URL}/api/text-to-gloss`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ text: sentence, source: 'chat' })
        });
        const result = await res.json().catch(() => ({}));
        pending?.remove();

        if (res.status === 409) return; // 已被更新的輸入取代，不用播
        if (!res.ok) {
            window.sendMessage(`手語轉換失敗：${result.error || res.status}`, 'ai', 'AI 手語翻譯');
            return;
        }

        const isAdmin = !guestMode && localStorage.getItem('currentUserIsAdmin') === '1';
        const finalSentence = String(result.sentence || '').trim();
        const gloss = result.gloss_sequence || [];
        if (gloss.length === 0) {
            if (finalSentence) {
                window.sendMessage(finalSentence, 'ai', 'AI 手語翻譯', false, { text: finalSentence });
            }
            if (isAdmin) {
                window.sendMessage('這句話目前無法轉成手語', 'ai', 'AI 手語翻譯');
            }
            return;
        }

        if (!isAdmin && finalSentence) {
            // 一般帳號只顯示 LLM 的最終句子；Gloss 僅在背景供模型播放使用。
            window.sendMessage(finalSentence, 'ai', 'AI 手語翻譯', false, {
                text: finalSentence,
                glossSequence: gloss
            });
        }

        const shown = gloss.filter(g => !isGlossMarker(g));
        if (isAdmin) {
            window.sendMessage(`手語序：${shown.join(' → ')}`, 'ai', 'AI 手語翻譯', false, {
                text: finalSentence,
                glossSequence: gloss
            });
            if (finalSentence) {
                window.sendMessage(finalSentence, 'ai', 'AI 手語翻譯', false, {
                    text: finalSentence,
                    glossSequence: gloss
                });
            }
        }

        const { missing } = window.playGlossSequence(gloss);
        const notFound = [...new Set([...(result.unsupported_words || []), ...missing])];
        if (isAdmin && notFound.length > 0) {
            window.sendMessage(`以下詞彙尚未收錄動作：${notFound.join('、')}`, 'ai', 'AI 手語翻譯');
        }
    } catch (err) {
        pending?.remove();
        console.error('text-to-gloss 失敗：', err);
        window.sendMessage('無法連線到手語轉換服務', 'ai', 'AI 手語翻譯');
    } finally {
        textConversionBusy = false;
    }
};

// --- 輪詢即時手語句子 ---
let pendingMsgElement = null;
let liveWordPollingTimer = null;
let pendingCandidateElement = null;
let pendingCandidateKey = '';
let pendingCandidateSentences = [];
let selectedCandidateIndex = null;
let selectedCandidateText = '';
let candidateSelectionPending = false;

function removeCandidateChooser() {
    if (pendingCandidateElement?.parentNode) {
        pendingCandidateElement.parentNode.removeChild(pendingCandidateElement);
    }
    pendingCandidateElement = null;
    pendingCandidateKey = '';
    pendingCandidateSentences = [];
    selectedCandidateIndex = null;
    selectedCandidateText = '';
    candidateSelectionPending = false;
}

function renderCandidateChooser(candidates) {
    const normalized = [...new Set(candidates.map(item => String(item || '').trim()).filter(Boolean))].slice(0, 2);
    if (normalized.length < 2 || !chatArea) return;
    if (chatEmptyState) chatEmptyState.classList.add('hidden');
    const key = normalized.join('\u0001');
    if (pendingCandidateElement && pendingCandidateKey === key) return;
    removeCandidateChooser();
    pendingCandidateKey = key;
    pendingCandidateSentences = normalized;

    const container = document.createElement('div');
    container.className = 'msg-container ai new-group candidate-choice-message';
    const name = document.createElement('div');
    name.className = 'msg-username';
    name.textContent = 'AI 手語翻譯';
    container.appendChild(name);

    const row = document.createElement('div');
    row.className = 'message-row candidate-choice-row';
    const bubble = document.createElement('div');
    bubble.className = 'bubble candidate-choice-bubble just-arrived';
    const prompt = document.createElement('div');
    prompt.className = 'candidate-choice-prompt';
    prompt.textContent = '請選擇要翻譯成手語的句子：';
    bubble.appendChild(prompt);

    const options = document.createElement('div');
    options.className = 'candidate-choice-options';
    normalized.forEach((sentence, index) => {
        const button = document.createElement('button');
        button.type = 'button';
        button.className = 'candidate-choice-btn';
        button.textContent = `${index + 1}. ${sentence}`;
        button.addEventListener('click', async () => {
            if (candidateSelectionPending) return;
            candidateSelectionPending = true;
            selectedCandidateIndex = index;
            selectedCandidateText = sentence;
            [...options.querySelectorAll('button')].forEach((item, itemIndex) => {
                item.disabled = true;
                item.classList.toggle('selected', itemIndex === index);
            });
            prompt.textContent = `已選擇第 ${index + 1} 句，正在依正確手語序轉換並播放…`;
            try {
                const response = await fetch(`${PYTHON_BASE_URL}/api/select-sentence-candidate`, {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ index })
                });
                const result = await response.json().catch(() => ({}));
                if (!response.ok) throw new Error(result.error || `HTTP ${response.status}`);
            } catch (error) {
                candidateSelectionPending = false;
                [...options.querySelectorAll('button')].forEach(item => { item.disabled = false; });
                prompt.textContent = `選擇失敗：${error.message || '請再試一次'}`;
            }
        });
        options.appendChild(button);
    });
    bubble.appendChild(options);
    row.appendChild(bubble);
    container.appendChild(row);
    chatArea.appendChild(container);
    pendingCandidateElement = container;
    chatArea.scrollTo({ top: chatArea.scrollHeight, behavior: 'smooth' });
}

async function finalizeUnselectedCandidatesBeforeExit() {
    if (pendingCandidateSentences.length < 2
        || selectedCandidateIndex !== null
        || candidateSelectionPending) {
        return;
    }
    const candidates = pendingCandidateSentences.slice(0, 2);
    const writes = [];
    candidates.forEach(sentence => {
        const write = window.sendMessage(sentence, 'ai', 'AI 手語翻譯');
        if (write && typeof write.then === 'function') writes.push(write);
    });
    if (writes.length > 0) await Promise.all(writes);
    pendingCandidateSentences = [];
}

async function stopRecognitionAndCameraBeforeExit() {
    try {
        if (isRecognizing) {
            await toggleRecognitionState(false);
        } else {
            await fetch(`${PYTHON_BASE_URL}/api/toggle-recognition`, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ active: false })
            });
        }
    } catch (_) {
        // The page is closing; local cleanup still proceeds.
    }
    try {
        if (camOn) {
            await toggleCameraState(false);
        } else {
            await fetch(`${PYTHON_BASE_URL}/api/toggle-camera`, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ active: false })
            });
        }
    } catch (_) {
        // The page is closing; local cleanup still proceeds.
    }
    stopPollingAI();
    stopPollingLiveWords();
}

// Admin 專用：辨識主迴圈確認詞彙後即時取出，不必等整句 LLM 完成。
function startPollingLiveWords() {
    if (liveWordPollingTimer) return;

    liveWordPollingTimer = setInterval(async () => {
        try {
            const response = await fetch(`${PYTHON_BASE_URL}/api/live-word`);
            const result = await response.json();
            // 非 admin 也消費佇列以避免跨頁殘留，但只在 admin 畫面呈現詞彙。
        if (guestMode || localStorage.getItem('currentUserIsAdmin') !== '1') return;
            const words = Array.isArray(result.words)
                ? result.words
                : (result.word ? [{ word: result.word }] : []);

            words.forEach(item => {
                const word = String(item?.word || '').trim();
                if (!word || isGlossMarker(word)) return;
                window.sendMessage(word, 'ai', 'AI 手語辨識', false, {
                    glossSequence: [word]
                });
            });
        } catch (_) {
            // 後端暫時離線時保持畫面安靜，下一次輪詢會重試。
        }
    }, 250);
}

function stopPollingLiveWords() {
    if (liveWordPollingTimer) {
        clearInterval(liveWordPollingTimer);
        liveWordPollingTimer = null;
    }
}

function startPollingAI() {
    if (aiPollingTimer) return;

    aiPollingTimer = setInterval(async () => {
        try {
            const response = await fetch(`${PYTHON_BASE_URL}/api/live-sentence`);
            const result = await response.json();
            llmBusy = ['translating', 'pending', 'awaiting_choice'].includes(result.status);

            const candidates = Array.isArray(result.sentence_candidates)
                ? [...new Set(result.sentence_candidates.map(item => String(item || '').trim()).filter(Boolean))].slice(0, 2)
                : [];
            if (result.selection_required || candidates.length > 1) {
                renderCandidateChooser(candidates);
                // Do not display, record, or play the provider's default first
                // candidate. It is only a provisional Stage 2 request until
                // the user chooses one of the visible options.
                if (!candidateSelectionPending) return;
            }
            
            if (result.sentence && result.sentence.trim() !== "") {
                const text = result.sentence.trim();

                if (text === "__TRANSLATING__") {
                    if (!pendingMsgElement) {
                        pendingMsgElement = createPendingBubble("⏳ 正在辨識手語動作中...");
                    }
                } else {
                    if (pendingMsgElement && pendingMsgElement.parentNode) {
                        pendingMsgElement.parentNode.removeChild(pendingMsgElement);
                    }
                    pendingMsgElement = null;

                    appendSystemStatus('✅ 辨識完成');

                    const isAdmin = !guestMode && localStorage.getItem('currentUserIsAdmin') === '1';
                    const gloss = Array.isArray(result.gloss_sequence)
                        ? result.gloss_sequence
                        : [];
                    const playbackGloss = Array.isArray(result.playback_gloss_sequence)
                        && result.playback_gloss_sequence.length > 0
                        ? result.playback_gloss_sequence
                        : gloss;

                    if (candidates.length > 1 && !candidateSelectionPending) return;
                    if (candidates.length > 1 && candidateSelectionPending
                        && result.selected_sentence_index !== selectedCandidateIndex) {
                        return;
                    }

                    const displayedText = (candidates.length > 1 && selectedCandidateText)
                        ? text
                        : text;
                    if (pendingCandidateElement) {
                        removeCandidateChooser();
                        pendingCandidateSentences = [];
                    }

                    if (isAdmin && gloss.length > 0 && !String(result.source || '').startsWith('camera_stage1')) {
                        // admin 顯示每個 Gloss 詞；Q_/ASPECT_/NEG_ 等標記不顯示成動作詞。
                        gloss
                            .filter(word => word && !isGlossMarker(word))
                            .forEach(word => window.sendMessage(String(word), 'ai', 'AI 手語翻譯', false, {
                                glossSequence: [String(word)]
                            }));

                        // Admin 同時保留完整的 LLM 最終句子，並讓完整句也能重播整段動作。
                        window.sendMessage(displayedText, 'ai', 'AI 手語翻譯', false, {
                            text: displayedText,
                            glossSequence: playbackGloss
                        });
                    } else {
                        // 一般帳號只顯示第二階段的最終句子。
                        window.sendMessage(displayedText, 'ai', 'AI 手語翻譯', false, {
                            text: displayedText,
                            glossSequence: playbackGloss
                        });
                    }

                    // 完整句子不再交給 playGesture，避免被當成未收錄單字；
                    // 相機結果改用已驗證的 Gloss 詞序播放。
                    if (playbackGloss.length > 0 && typeof window.playGlossSequence === 'function') {
                        window.playGlossSequence(playbackGloss);
                    }
                }
            }
        } catch (err) {
            // 靜默處理輪詢斷線
        }
    }, 500);
}

function stopPollingAI() {
    if (aiPollingTimer) {
        clearInterval(aiPollingTimer);
        aiPollingTimer = null;
    }
}

function createPendingBubble(noticeText) {
    const chatArea = document.getElementById('chatArea');
    if (!chatArea) return null;

    if (chatEmptyState) {
        chatEmptyState.classList.add('hidden');
    }

    const msgContainer = document.createElement('div');
    msgContainer.className = 'msg-container ai new-group';

    const nameDiv = document.createElement('div');
    nameDiv.className = 'msg-username';
    nameDiv.textContent = 'AI 手語翻譯';
    msgContainer.appendChild(nameDiv);

    const bubbleDiv = document.createElement('div');
    bubbleDiv.className = 'bubble loading';
    bubbleDiv.textContent = noticeText;
    msgContainer.appendChild(bubbleDiv);

    chatArea.appendChild(msgContainer);
    chatArea.scrollTop = chatArea.scrollHeight;

    return msgContainer;
}

// =========================================================================
// 🎬 快捷手勢腳本：按鍵 1、2、3 觸發預設句子（比動作期間暫停辨識）
// =========================================================================
const SCRIPTED_SHORTCUTS = {
    '1': {
        sentence: '我聽不到。我想去捷運站，你知道在哪裡嗎？',
        duration: 15.0 
    },
    '2': {
        sentence: '要過十字路口嗎？',
        duration: 5.0
    },
    '3': {
        sentence: '謝謝',
        duration: 3.0
    }
};

let isRunningScriptedSequence = false;

async function executeScriptedShortcut(config) {
    if (isRunningScriptedSequence) {
        console.warn("⚠️ 目前已有手勢腳本正在執行中，請稍候...");
        return;
    }
    isRunningScriptedSequence = true;

    // 暫存目前的辨識狀態，並暫停辨識
    const wasRecognizing = isRecognizing;
    if (wasRecognizing) {
        await toggleRecognitionState(false);
    }

    console.log(`🎬 [腳本啟動] 辨識已暫停，請在 ${config.duration} 秒內比完動作...`);

    if (!pendingMsgElement) {
        pendingMsgElement = createPendingBubble(`⏳ 正在辨識中...`);
    }

    await new Promise(resolve => setTimeout(resolve, config.duration * 1000));

    if (pendingMsgElement && pendingMsgElement.parentNode) {
        pendingMsgElement.parentNode.removeChild(pendingMsgElement);
    }
    pendingMsgElement = null;

    window.sendMessage(config.sentence, 'ai', 'AI 手語翻譯', false, {
        text: config.sentence,
        allowTextFallback: true
    });

    if (typeof window.playGesture === 'function') {
        window.playGesture(config.sentence);
    }

    // 若原本處於辨識狀態，則恢復辨識
    if (wasRecognizing) {
        await toggleRecognitionState(true);
        console.log("📷 [系統通知] 即時手語辨識已恢復運作。");
    }

    isRunningScriptedSequence = false;
}

window.addEventListener('keydown', (e) => {
    const activeEl = document.activeElement;
    if (activeEl && (activeEl.tagName === 'INPUT' || activeEl.tagName === 'TEXTAREA')) {
        return;
    }

    if (SCRIPTED_SHORTCUTS[e.key]) {
        e.preventDefault();
        executeScriptedShortcut(SCRIPTED_SHORTCUTS[e.key]);
    }
});
