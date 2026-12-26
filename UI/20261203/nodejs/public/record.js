// =========================================================================
// 歷史紀錄：所有資料都來自資料庫 (/api/records)，釘選、刪除、搜尋也會同步到資料庫
// =========================================================================
document.addEventListener('DOMContentLoaded', () => {
    if (window.lucide) {
        lucide.createIcons();
    }

    const searchInput = document.getElementById('searchInput');
    const recordList = document.getElementById('recordList');
    const emptyView = document.getElementById('emptyView');
    const chatDetailPanel = document.getElementById('chatDetailPanel');
    const detailTitle = document.getElementById('detailTitle');
    const detailTime = document.getElementById('detailTime');
    const detailChatArea = document.getElementById('detailChatArea');
    const exportCurrentBtn = document.getElementById('exportCurrentBtn');

    const email = localStorage.getItem('currentUserEmail') || '';

    // ---- 狀態 ----
    let records = [];                 // 左側清單 (摘要)
    let activeId = null;              // 目前選取的紀錄
    let currentKeyword = '';          // 目前搜尋關鍵字
    let loadState = 'loading';        // 'loading' | 'ok' | 'error'
    let loadErrorMsg = '';
    const detailCache = new Map();    // id → 含完整對話的詳細資料
    let listRequestSeq = 0;           // 用來丟棄過期的清單回應 (連續搜尋時)

    // ---- 小工具 ----
    function escapeHtml(str) {
        return String(str ?? '').replace(/[&<>"']/g, ch => ({
            '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'
        }[ch]));
    }

    // 統一請求：區分連不上伺服器、回應不是 JSON、與後端回報的錯誤
    async function api(url, options) {
        let res;
        try {
            res = await fetch(url, options);
        } catch (e) {
            return { ok: false, error: '無法連線至伺服器，請確認後端 (node server.js) 正在執行。' };
        }
        let data;
        try {
            data = await res.json();
        } catch (e) {
            return { ok: false, error: `伺服器回應異常 (HTTP ${res.status})，請確認後端已更新並重新啟動。` };
        }
        if (!res.ok || !data.success) {
            return { ok: false, error: data.message || `請求失敗 (HTTP ${res.status})` };
        }
        return { ok: true, data };
    }

    function sortRecords(list) {
        // 釘選置頂，其餘依建立順序 (id 越大越新)
        return [...list].sort((a, b) =>
            (b.pinned ? 1 : 0) - (a.pinned ? 1 : 0) || b.id - a.id
        );
    }

    function showEmptyDetail() {
        activeId = null;
        chatDetailPanel?.classList.add('hidden');
        emptyView?.classList.remove('hidden');
    }

    // =====================================================================
    // 1. 從資料庫載入清單
    // =====================================================================
    async function loadRecords({ silent = false } = {}) {
        if (!email) {
            loadState = 'error';
            loadErrorMsg = '找不到登入資訊，請重新登入後再查看歷史紀錄。';
            renderList();
            return;
        }

        const seq = ++listRequestSeq;
        if (!silent) {
            loadState = 'loading';
            renderList();
        }

        const url = `/api/records?email=${encodeURIComponent(email)}` +
                    (currentKeyword ? `&q=${encodeURIComponent(currentKeyword)}` : '');
        const result = await api(url);

        if (seq !== listRequestSeq) return; // 已有更新的請求，丟棄這次結果

        if (!result.ok) {
            if (!silent) {
                loadState = 'error';
                loadErrorMsg = result.error;
                renderList();
            }
            return;
        }

        records = result.data.records;
        loadState = 'ok';

        // 目前開啟的紀錄若已不在清單中且沒有搜尋條件 (例如在別處被刪除)，關閉右側檢視
        if (activeId !== null && !currentKeyword && !records.some(r => r.id === activeId)) {
            showEmptyDetail();
        }
        renderList();
    }

    // =====================================================================
    // 2. 渲染左側清單
    // =====================================================================
    function renderMessageBlock(iconName, text, withRetry = false) {
        recordList.innerHTML = `
            <div style="text-align:center; color:#666; padding:30px 10px; font-weight:800;">
                <i data-lucide="${iconName}" style="width:36px;height:36px;stroke-width:2;margin-bottom:8px;"></i>
                <div>${escapeHtml(text)}</div>
                ${withRetry ? '<button type="button" id="retryLoadBtn" class="action-btn-pill" style="margin-top:14px;">重新載入</button>' : ''}
            </div>`;
        document.getElementById('retryLoadBtn')?.addEventListener('click', () => loadRecords());
        if (window.lucide) lucide.createIcons();
    }

    function renderList() {
        if (!recordList) return;

        if (loadState === 'loading') {
            renderMessageBlock('loader', '載入歷史紀錄中...');
            return;
        }
        if (loadState === 'error') {
            renderMessageBlock('wifi-off', loadErrorMsg, true);
            return;
        }

        const sorted = sortRecords(records);

        if (sorted.length === 0) {
            renderMessageBlock(
                currentKeyword ? 'file-question' : 'inbox',
                currentKeyword
                    ? '查無符合關鍵字之手語紀錄'
                    : '還沒有任何紀錄，到「AI 智能助理」開始一段對話吧！'
            );
            return;
        }

        recordList.innerHTML = '';

        sorted.forEach(data => {
            const itemDiv = document.createElement('div');
            itemDiv.className = `record-item ${activeId === data.id ? 'active' : ''} ${data.pinned ? 'pinned' : ''}`;

            const thumbHtml = data.hasSign ? `
                <div class="sign-thumb" title="含手語視訊紀錄">
                    <div class="sign-thumb-fallback">
                        <i data-lucide="video"></i>
                        <span>手語流</span>
                    </div>
                    <span class="sign-badge">TSL</span>
                </div>
            ` : '';

            itemDiv.innerHTML = `
                <div class="item-header">
                    <div class="item-badge-group">
                        <span class="badge-tag">${data.pinned ? '📌 已釘選' : 'TSL 手語對話'}</span>
                        <span class="item-time">${escapeHtml(data.time.split(' ')[0])}</span>
                    </div>
                    <div class="item-actions">
                        <button class="action-btn pin-btn ${data.pinned ? 'active' : ''}" title="${data.pinned ? '取消釘選' : '釘選至頂部'}">
                            <i data-lucide="pin"></i>
                        </button>
                        <button class="action-btn rename-btn" title="重新命名對話">
                            <i data-lucide="pencil"></i>
                        </button>
                        <button class="action-btn export-btn" title="匯出純文字稿">
                            <i data-lucide="share"></i>
                        </button>
                        <button class="action-btn delete-btn" title="刪除本筆紀錄">
                            <i data-lucide="trash-2"></i>
                        </button>
                    </div>
                </div>
                <div class="item-body">
                    ${thumbHtml}
                    <div class="item-text-group">
                        <h4 class="item-title">${escapeHtml(data.title)}</h4>
                        <p class="item-preview">${escapeHtml(data.preview)}</p>
                    </div>
                </div>
            `;

            // 點選卡片開啟詳細內容
            itemDiv.addEventListener('click', () => openRecord(data.id));

            // 釘選：先更新畫面，再同步資料庫；失敗就還原
            itemDiv.querySelector('.pin-btn')?.addEventListener('click', async (e) => {
                e.stopPropagation();
                const next = !data.pinned;
                data.pinned = next;
                renderList();

                const result = await api(`/api/records/${data.id}`, {
                    method: 'PATCH',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ email, pinned: next })
                });
                if (!result.ok) {
                    data.pinned = !next;
                    renderList();
                    alert('釘選失敗：' + result.error);
                }
            });

            // 重新命名：更新資料庫成功後才更新畫面
            itemDiv.querySelector('.rename-btn')?.addEventListener('click', async (e) => {
                e.stopPropagation();
                const nextTitle = prompt('請輸入新的對話名稱：', data.title);
                if (nextTitle === null) return;

                const title = nextTitle.trim();
                if (!title) {
                    alert('對話名稱不可為空白。');
                    return;
                }
                if (title === data.title) return;

                const result = await api(`/api/records/${data.id}`, {
                    method: 'PATCH',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ email, title })
                });
                if (!result.ok) {
                    alert('重新命名失敗：' + result.error);
                    return;
                }

                data.title = title;
                const cached = detailCache.get(data.id);
                if (cached) cached.title = title;
                if (activeId === data.id && detailTitle) detailTitle.textContent = title;
                renderList();
            });

            // 匯出
            itemDiv.querySelector('.export-btn')?.addEventListener('click', (e) => {
                e.stopPropagation();
                exportRecord(data.id);
            });

            // 刪除：確認後呼叫資料庫刪除，成功才從畫面移除
            itemDiv.querySelector('.delete-btn')?.addEventListener('click', async (e) => {
                e.stopPropagation();
                const shouldDelete = typeof window.showAppConfirm === 'function'
                    ? await window.showAppConfirm(
                        `確定要刪除「${data.title}」這筆紀錄嗎？\n刪除後無法復原。`,
                        '刪除紀錄',
                        '確認刪除',
                        '取消'
                    )
                    : window.confirm(`確定要刪除「${data.title}」這筆紀錄嗎？\n刪除後無法復原。`);
                if (!shouldDelete) return;

                const result = await api(`/api/records/${data.id}?email=${encodeURIComponent(email)}`, {
                    method: 'DELETE'
                });
                if (!result.ok) {
                    alert('刪除失敗：' + result.error);
                    return;
                }

                records = records.filter(r => r.id !== data.id);
                detailCache.delete(data.id);
                if (activeId === data.id) showEmptyDetail();
                renderList();
            });

            recordList.appendChild(itemDiv);
        });

        if (window.lucide) lucide.createIcons();
    }

    // =====================================================================
    // 3. 開啟單筆紀錄 (向資料庫取得完整對話)
    // =====================================================================
    async function fetchDetail(id, { force = false } = {}) {
        if (!force && detailCache.has(id)) return { ok: true, record: detailCache.get(id) };

        const result = await api(`/api/records/${id}?email=${encodeURIComponent(email)}`);
        if (!result.ok) return result;

        detailCache.set(id, result.data.record);
        return { ok: true, record: result.data.record };
    }

    async function openRecord(id, { force = false } = {}) {
        activeId = id;
        renderList();

        emptyView?.classList.add('hidden');
        chatDetailPanel?.classList.remove('hidden');

        const summary = records.find(r => r.id === id);
        if (detailTitle) detailTitle.textContent = summary ? summary.title : '載入中...';
        if (detailTime) detailTime.textContent = summary ? summary.time : '';
        if (detailChatArea && !force && !detailCache.has(id)) {
            detailChatArea.innerHTML = '<div class="chat-end-marker"><span>載入對話中...</span></div>';
        }

        const result = await fetchDetail(id, { force });
        if (activeId !== id) return; // 使用者已切到別筆

        if (!result.ok) {
            if (detailChatArea) {
                detailChatArea.innerHTML = '';
                const err = document.createElement('div');
                err.className = 'chat-end-marker';
                const span = document.createElement('span');
                span.textContent = '載入失敗：' + result.error;
                err.appendChild(span);
                detailChatArea.appendChild(err);
            }
            return;
        }

        renderDetail(result.record);
    }

    function renderDetail(record) {
        if (detailTitle) detailTitle.textContent = record.title;
        if (detailTime) detailTime.textContent = record.time;
        if (!detailChatArea) return;

        detailChatArea.innerHTML = '';

        record.dialogue.forEach(msg => {
            const msgContainer = document.createElement('div');
            msgContainer.className = `msg-container ${msg.sender === 'me' ? 'me' : 'ai'}`;
            msgContainer.innerHTML = `
                <div class="msg-header-line">
                    <span class="msg-username">${escapeHtml(msg.name)}</span>
                    <span class="msg-source-tag">${escapeHtml(msg.source)}</span>
                </div>
                <div class="bubble">${escapeHtml(msg.text)}</div>
            `;
            detailChatArea.appendChild(msgContainer);
        });

        const endMarker = document.createElement('div');
        endMarker.className = 'chat-end-marker';
        endMarker.innerHTML = `<span>── 對話紀錄結束（共 ${record.dialogue.length} 則訊息） ──</span>`;
        detailChatArea.appendChild(endMarker);

        detailChatArea.scrollTop = detailChatArea.scrollHeight;

        if (exportCurrentBtn) {
            exportCurrentBtn.onclick = () => exportRecord(record.id);
        }
    }

    // =====================================================================
    // 4. 匯出文字稿
    // =====================================================================
    async function exportRecord(id) {
        const result = await fetchDetail(id);
        if (!result.ok) {
            alert('匯出失敗：' + result.error);
            return;
        }
        const record = result.record;

        let textContent = `【語手同行 - 臺灣手語雙向對話紀錄】\n`;
        textContent += `主題：${record.title}\n`;
        textContent += `時間：${record.time}\n`;
        textContent += `-------------------------------------------\n\n`;
        record.dialogue.forEach(d => {
            textContent += `[${d.name} (${d.source})]\n${d.text}\n\n`;
        });

        const blob = new Blob([textContent], { type: 'text/plain;charset=utf-8;' });
        const url = URL.createObjectURL(blob);
        const link = document.createElement('a');
        link.href = url;
        // 檔名不能含有系統保留字元
        const safeTitle = record.title.replace(/[\\/:*?"<>|]/g, '_');
        link.setAttribute('download', `${safeTitle}_${record.time.split(' ')[0].replace(/\//g, '-')}.txt`);
        document.body.appendChild(link);
        link.click();
        document.body.removeChild(link);
        URL.revokeObjectURL(url);
    }

    // =====================================================================
    // 5. 搜尋 (交給資料庫比對標題與訊息內容；輸入停頓 300ms 後才送出)
    // =====================================================================
    let searchTimer;
    searchInput?.addEventListener('input', function () {
        clearTimeout(searchTimer);
        searchTimer = setTimeout(() => {
            currentKeyword = this.value.trim();
            loadRecords({ silent: true });
        }, 300);
    });

    // =====================================================================
    // 6. 回到此分頁時自動重新同步 (例如剛在翻譯頁產生了新對話)
    // =====================================================================
    document.addEventListener('visibilitychange', () => {
        if (document.visibilityState !== 'visible') return;
        loadRecords({ silent: true });
        if (activeId !== null) {
            // 重新取得目前開啟的對話，顯示最新內容
            detailCache.delete(activeId);
            openRecord(activeId, { force: true });
        }
    });

    // 初始載入
    loadRecords();

    // =====================================================================
    // 7. 頂部選單與個人資訊抽屜
    // =====================================================================
    const menuToggle = document.getElementById('menuToggle');
    const closeSidebar = document.getElementById('closeSidebar');
    const sidebarMenu = document.getElementById('sidebarMenu');
    const sidebarOverlay = document.getElementById('sidebarOverlay');

    menuToggle?.addEventListener('click', () => {
        sidebarMenu?.classList.add('active');
        sidebarOverlay?.classList.add('active');
    });

    const closeMenu = () => {
        sidebarMenu?.classList.remove('active');
        sidebarOverlay?.classList.remove('active');
    };
    closeSidebar?.addEventListener('click', closeMenu);
    sidebarOverlay?.addEventListener('click', closeMenu);

    const userIcon = document.getElementById('userIcon');
    const userDropdown = document.getElementById('userDropdown');
    userIcon?.addEventListener('click', (e) => {
        e.stopPropagation();
        userDropdown?.classList.toggle('active');
    });
    document.addEventListener('click', () => {
        userDropdown?.classList.remove('active');
    });
});

// 全域登出
async function openLogoutModal() {
    const userDropdown = document.getElementById('userDropdown');
    if (userDropdown) userDropdown.classList.remove('active');
    const shouldLogout = typeof window.showAppConfirm === 'function'
        ? await window.showAppConfirm('登出後將返回首頁，確定要登出系統嗎？', '登出確認', '確認登出', '取消')
        : window.confirm('確定要登出系統嗎？');
    if (shouldLogout) {
        localStorage.removeItem('currentUser');
        localStorage.removeItem('currentUserEmail');
        localStorage.removeItem('currentUserAvatar');
        localStorage.removeItem('currentUserIsAdmin');
        window.location.href = 'index.html';
    }
}
