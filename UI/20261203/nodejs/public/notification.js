// 統一全站提示框與確認框，讓原生 alert/confirm 也使用工作站的彈窗配色。
(function () {
    const IDLE_WARNING_MS = 15 * 60 * 1000;
    const IDLE_TIMEOUT_MS = 30 * 60 * 1000;
    let idleLastActivityAt = Date.now();
    let idleWarningShown = false;
    let idleWarningDialog = null;
    let idleCheckTimer = null;
    let idleLastLoggedMinute = -1;

    function buildDialog(message, title, confirmText, cancelText) {
        const overlay = document.createElement('div');
        overlay.className = 'app-notice-overlay';

        const box = document.createElement('section');
        box.className = 'app-notice-box';
        box.setAttribute('role', 'dialog');
        box.setAttribute('aria-modal', 'true');

        const header = document.createElement('div');
        header.className = 'app-notice-header';
        header.innerHTML = '<i data-lucide="alert-triangle"></i>';
        const titleNode = document.createElement('span');
        titleNode.textContent = title || '通知';
        header.appendChild(titleNode);

        const body = document.createElement('div');
        body.className = 'app-notice-body';
        body.textContent = String(message || '');

        const footer = document.createElement('div');
        footer.className = 'app-notice-footer';

        const cancel = document.createElement('button');
        cancel.type = 'button';
        cancel.className = 'app-notice-btn cancel';
        cancel.textContent = cancelText || '關閉';

        const confirm = document.createElement('button');
        confirm.type = 'button';
        confirm.className = 'app-notice-btn confirm';
        confirm.textContent = confirmText || '確定';

        footer.appendChild(cancel);
        if (confirmText !== null) footer.appendChild(confirm);
        box.append(header, body, footer);
        overlay.appendChild(box);
        return { overlay, box, cancel, confirm };
    }

    window.showAppNotice = function (message, title = '通知') {
        return new Promise((resolve) => {
            const dialog = buildDialog(message, title, null, '關閉');
            document.body.appendChild(dialog.overlay);
            dialog.cancel.addEventListener('click', () => {
                dialog.overlay.remove();
                resolve(true);
            });
            dialog.overlay.addEventListener('click', (event) => {
                if (event.target === dialog.overlay) dialog.cancel.click();
            });
            if (window.lucide) lucide.createIcons();
            dialog.cancel.focus();
        });
    };

    window.showAppConfirm = function (
        message,
        title = '確認操作',
        confirmText = '確認',
        cancelText = '取消'
    ) {
        return new Promise((resolve) => {
            const dialog = buildDialog(message, title, confirmText, cancelText);
            document.body.appendChild(dialog.overlay);
            const close = (result) => {
                dialog.overlay.remove();
                resolve(result);
            };
            dialog.cancel.addEventListener('click', () => close(false));
            dialog.confirm.addEventListener('click', () => close(true));
            dialog.overlay.addEventListener('click', (event) => {
                if (event.target === dialog.overlay) close(false);
            });
            if (window.lucide) lucide.createIcons();
            dialog.cancel.focus();
        });
    };

    function isGuestPage() {
        return new URLSearchParams(window.location.search).get('guest') === '1';
    }

    function hasAppSession() {
        return isGuestPage() || Boolean(localStorage.getItem('currentUserEmail'));
    }

    function resetIdleTimer() {
        idleLastActivityAt = Date.now();
        idleWarningShown = false;
        idleLastLoggedMinute = -1;
        if (idleWarningDialog) {
            idleWarningDialog.remove();
            idleWarningDialog = null;
        }
    }

    function returnFromIdle() {
        if (idleWarningDialog) {
            idleWarningDialog.remove();
            idleWarningDialog = null;
        }
        if (!isGuestPage()) {
            localStorage.removeItem('currentUser');
            localStorage.removeItem('currentUserEmail');
            localStorage.removeItem('currentUserAvatar');
            localStorage.removeItem('currentUserIsAdmin');
        }
        window.location.href = 'index.html';
    }

    function showIdleWarning() {
        if (idleWarningShown || idleWarningDialog || !hasAppSession()) return;
        idleWarningShown = true;

        const dialog = buildDialog(
            '頁面已閒置 15 分鐘。若繼續沒有操作，30 分鐘後將自動返回首頁。',
            '閒置提醒',
            '繼續使用',
            '返回首頁'
        );
        idleWarningDialog = dialog.overlay;
        document.body.appendChild(dialog.overlay);

        const close = (continueUsing) => {
            if (idleWarningDialog === dialog.overlay) idleWarningDialog = null;
            dialog.overlay.remove();
            if (continueUsing) resetIdleTimer();
            else returnFromIdle();
        };

        dialog.confirm.addEventListener('click', () => close(true));
        dialog.cancel.addEventListener('click', () => close(false));
        dialog.overlay.addEventListener('click', (event) => {
            if (event.target === dialog.overlay) close(true);
        });
        if (window.lucide) lucide.createIcons();
        dialog.confirm.focus();
    }

    function logIdleRemaining(idleFor) {
        const idleMinute = Math.floor(idleFor / 60000);
        if (idleMinute <= 0 || idleMinute === idleLastLoggedMinute) return;

        idleLastLoggedMinute = idleMinute;
        const remainingMinutes = Math.max(
            0,
            Math.ceil((IDLE_TIMEOUT_MS - idleFor) / 60000)
        );
        const payload = { idleMinute, remainingMinutes };
        // 閒置狀態屬於前端，因此交給 Node.js 終端機記錄；
        // 不寫入資料庫，也不把帳號資訊送到後端。
        void fetch('/api/idle-status', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(payload),
            keepalive: true
        }).catch(() => {
            // Node.js 尚未啟動時不打斷前端的閒置提醒流程。
        });
    }

    function startIdleMonitor() {
        if (idleCheckTimer || !hasAppSession()) return;

        const activityEvents = ['pointerdown', 'keydown', 'touchstart', 'wheel'];
        activityEvents.forEach((eventName) => {
            document.addEventListener(eventName, (event) => {
                // 彈窗內的點擊交由彈窗按鈕處理，避免先被活動事件關閉。
                if (idleWarningDialog?.contains(event.target)) return;
                if (typeof window.appIdleIsBusy === 'function' && window.appIdleIsBusy()) return;
                resetIdleTimer();
            }, { passive: true });
        });

        idleCheckTimer = window.setInterval(() => {
            if (!hasAppSession()) return;
            if (typeof window.appIdleIsBusy === 'function' && window.appIdleIsBusy()) {
                resetIdleTimer();
                return;
            }

            const idleFor = Date.now() - idleLastActivityAt;
            logIdleRemaining(idleFor);
            if (idleFor >= IDLE_TIMEOUT_MS) {
                returnFromIdle();
            } else if (idleFor >= IDLE_WARNING_MS) {
                showIdleWarning();
            }
        }, 1000);
    }

    document.addEventListener('DOMContentLoaded', startIdleMonitor, { once: true });

    // 保留原本呼叫端介面，讓既有 alert 也會顯示統一樣式。
    window.alert = (message) => { void window.showAppNotice(message); };
})();
