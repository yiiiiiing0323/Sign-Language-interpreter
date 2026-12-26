(function () {
    const AVATAR_KEY = 'currentUserAvatar';

    // 頁面上會出現頭像的三個位置
    const AVATAR_SELECTORS = ['#userIcon', '.dropdown-user-avatar', '.sidebar-user-avatar'];

    function applyAvatar(src) {
        AVATAR_SELECTORS.forEach(sel => {
            document.querySelectorAll(sel).forEach(box => {
                let img = box.querySelector(':scope > img.user-avatar-img');

                if (!src) {
                    img?.remove();
                    box.classList.remove('has-photo');
                    return;
                }

                if (!img) {
                    img = document.createElement('img');
                    img.className = 'user-avatar-img';
                    img.alt = '';
                    box.appendChild(img);
                }
                if (img.src !== src) img.src = src;
                box.classList.add('has-photo');
            });
        });
    }

    function applyName(name) {
        document.querySelectorAll('.sidebar-user-name, #dropdownUserName')
            .forEach(el => { el.textContent = name; });
    }

    // 從資料庫取得最新的名稱與頭像
    async function syncFromServer() {
        const email = localStorage.getItem('currentUserEmail');
        if (!email) return;

        try {
            const res = await fetch(`/api/auth/profile?email=${encodeURIComponent(email)}`);
            const data = await res.json();
            if (!data.success || !data.user) return;

            const name = data.user.username || email.split('@')[0];
            localStorage.setItem('currentUser', name);
            applyName(name);

            if (data.user.avatar) {
                localStorage.setItem(AVATAR_KEY, data.user.avatar);
            } else {
                localStorage.removeItem(AVATAR_KEY);   // 這個帳號沒有頭像，清掉殘留
            }
            applyAvatar(data.user.avatar || null);
        } catch (e) {
            console.warn('同步個人資料失敗，使用本地暫存', e);
        }
    }

    document.addEventListener('DOMContentLoaded', () => {
        // 先用本地快取立刻顯示，避免畫面閃一下預設圖示
        applyName(localStorage.getItem('currentUser') || '測試使用者');
        applyAvatar(localStorage.getItem(AVATAR_KEY));
        // 再用資料庫的資料更新
        syncFromServer();
    });
})();