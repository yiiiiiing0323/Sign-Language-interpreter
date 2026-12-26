// 將翻譯頁的每則對話訊息依序寫入資料庫。
(function () {
    const IDLE_RESET_MS = 30 * 60 * 1000;
    const guestMode = new URLSearchParams(window.location.search).get('guest') === '1';
    const SKIP_PATTERNS = [
        /^手語轉換失敗/,
        /^這句話目前無法轉成手語/,
        /^無法連線到手語轉換服務/,
        /^此詞尚未收錄/,
        /^以下詞彙尚未收錄/
    ];

    let conversationId = null;
    let lastSavedAt = 0;
    let queue = Promise.resolve();

    function classifySource(sender, text, fromVoice) {
        if (sender === 'me') return fromVoice ? '語音輸入' : '文字輸入';
        if (text.startsWith('手語序：')) return '手語語序轉換';
        return '手語辨識轉文字';
    }

    async function save(email, message) {
        if (conversationId && Date.now() - lastSavedAt > IDLE_RESET_MS) conversationId = null;
        try {
            let response = await fetch('/api/records/messages', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ email, conversationId, ...message })
            });
            let data = null;
            try { data = await response.json(); } catch (_) { /* 後端可能尚未重新啟動 */ }

            if (response.status === 404 && conversationId) {
                conversationId = null;
                response = await fetch('/api/records/messages', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ email, conversationId: null, ...message })
                });
                try { data = await response.json(); } catch (_) { data = null; }
            }

            if (data && data.success) {
                conversationId = data.conversationId;
                lastSavedAt = Date.now();
            } else {
                console.warn('歷史紀錄寫入失敗:', response.status, data && data.message);
            }
        } catch (error) {
            console.warn('歷史紀錄寫入失敗 (無法連線至伺服器):', error);
        }
    }

    window.recordChatMessage = function ({ sender, name, text, fromVoice = false }) {
        if (guestMode) return Promise.resolve(false);
        const email = localStorage.getItem('currentUserEmail');
        const content = String(text || '').trim();
        if (!email || !content || SKIP_PATTERNS.some(pattern => pattern.test(content))) return Promise.resolve(false);

        queue = queue.then(() => save(email, {
            sender,
            name,
            source: classifySource(sender, content, fromVoice),
            content
        }));
        return queue;
    };
})();
