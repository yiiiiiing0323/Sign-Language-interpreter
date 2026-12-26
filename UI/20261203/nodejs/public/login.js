document.addEventListener('DOMContentLoaded', () => {
    if (window.lucide) {
        lucide.createIcons();
    }

    const loginForm = document.getElementById('loginForm');
    const emailInput = document.getElementById('email');
    const passwordInput = document.getElementById('password');
    const emailGroup = document.getElementById('loginEmailGroup');
    const passwordGroup = document.getElementById('loginPasswordGroup');
    const togglePasswordBtn = document.getElementById('togglePassword');

    togglePasswordBtn?.addEventListener('click', () => {
        const show = passwordInput.type === 'password';
        passwordInput.type = show ? 'text' : 'password';
        togglePasswordBtn.classList.toggle('is-visible', show);
        togglePasswordBtn.setAttribute('aria-pressed', show);
        togglePasswordBtn.setAttribute('aria-label', show ? '隱藏密碼' : '顯示密碼');
    });


    loginForm?.addEventListener('submit', async function(e) {
        e.preventDefault();

        const email = emailInput.value.trim();
        const password = passwordInput.value.trim();

        let hasError = false;

        // 欄位即時校驗
        if (!email || !email.includes('@')) {
            emailGroup?.classList.add('has-error');
            hasError = true;
        } else {
            emailGroup?.classList.remove('has-error');
        }

        if (!password) {
            passwordGroup?.classList.add('has-error');
            hasError = true;
        } else {
            passwordGroup?.classList.remove('has-error');
        }

        if (hasError) return;

        try {
            const response = await fetch('/api/auth/login', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ username: email, password: password })
            });

            const result = await response.json();

            if (result.success) {
                localStorage.setItem('currentUser', result.user?.name || email.split('@')[0]);
                localStorage.setItem('currentUserEmail', email);
                localStorage.setItem('currentUserIsAdmin', result.user?.is_admin === true ? '1' : '0');
                localStorage.setItem(
                    'prefSkipWelcomeGuide',
                    result.user?.prefSkipWelcomeGuide === true ? '1' : '0'
                );
                sessionStorage.setItem('showWelcomeOnce', '1');   // ← 新增
                if (typeof window.showAppNotice === 'function') {
                    await window.showAppNotice('登入成功，正在進入工作站。', '登入成功');
                }
                window.location.href = 'home.html';
            } else {
                alert('登入失敗: ' + (result.message || '帳號或密碼錯誤'));
            }
        } catch (error) {
            console.warn('後端連線異常，啟用開發展示模式登入');
            localStorage.setItem('currentUser', email.split('@')[0]);
            localStorage.setItem('currentUserEmail', email);
            localStorage.setItem('currentUserIsAdmin', '0');
            localStorage.setItem('prefSkipWelcomeGuide', '0');
            sessionStorage.setItem('showWelcomeOnce', '1');
            window.location.href = 'home.html';
        }
    });

    emailInput?.addEventListener('input', () => emailGroup?.classList.remove('has-error'));
    passwordInput?.addEventListener('input', () => passwordGroup?.classList.remove('has-error'));
});
