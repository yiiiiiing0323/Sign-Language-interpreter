document.addEventListener('DOMContentLoaded', () => {
    if (window.lucide) {
        lucide.createIcons();
    }

    const registerForm = document.getElementById('registerForm');
    const regEmail = document.getElementById('regEmail');
    const regPassword = document.getElementById('regPassword');
    const regConfirmPassword = document.getElementById('regConfirmPassword');

    const regEmailGroup = document.getElementById('regEmailGroup');
    const regPasswordGroup = document.getElementById('regPasswordGroup');
    const regConfirmPwdGroup = document.getElementById('regConfirmPwdGroup');

    const strengthFill = document.getElementById('strengthFill');
    const strengthText = document.getElementById('strengthText');

    // 顯示 / 隱藏密碼（所有 .toggle-password 按鈕共用）
    document.querySelectorAll('.toggle-password').forEach(btn => {
        btn.addEventListener('click', () => {
            const input = document.getElementById(btn.dataset.target);
            if (!input) return;

            const show = input.type === 'password';
            input.type = show ? 'text' : 'password';
            btn.classList.toggle('is-visible', show);
            btn.setAttribute('aria-pressed', show);
            btn.setAttribute('aria-label', show ? '隱藏密碼' : '顯示密碼');
        });
    });

    // 密碼強度動態評估
    regPassword?.addEventListener('input', function() {
        const val = this.value;
        let score = 0;
        if (val.length >= 6) score++;
        if (/[A-Z]/.test(val)) score++;
        if (/[0-9]/.test(val)) score++;
        if (/[^A-Za-z0-9]/.test(val)) score++;

        if (val.length === 0) {
            strengthFill.style.width = '0%';
            strengthText.textContent = '密碼強度：太弱';
        } else if (score <= 1) {
            strengthFill.style.width = '25%';
            strengthFill.style.backgroundColor = '#d90429';
            strengthText.textContent = '密碼強度：弱 (建議混合英數)';
        } else if (score === 2) {
            strengthFill.style.width = '60%';
            strengthFill.style.backgroundColor = '#ffde4d';
            strengthText.textContent = '密碼強度：中等';
        } else {
            strengthFill.style.width = '100%';
            strengthFill.style.backgroundColor = '#00ffcc';
            strengthText.textContent = '密碼強度：高';
        }

        regPasswordGroup?.classList.remove('has-error');
    });

    regConfirmPassword?.addEventListener('input', () => {
        regConfirmPwdGroup?.classList.remove('has-error');
    });

    registerForm?.addEventListener('submit', async function(e) {
        e.preventDefault();

        const email = regEmail.value.trim();
        const pwd = regPassword.value;
        const confirmPwd = regConfirmPassword.value;

        let hasError = false;

        if (!email || !email.includes('@')) {
            regEmailGroup?.classList.add('has-error');
            hasError = true;
        }

        if (pwd.length < 6) {
            regPasswordGroup?.classList.add('has-error');
            hasError = true;
        }

        // 兩次密碼一致性驗證
        if (pwd !== confirmPwd) {
            regConfirmPwdGroup?.classList.add('has-error');
            hasError = true;
        }

        if (hasError) return;

        try {
            const response = await fetch('/api/auth/register', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ email, password: pwd })
            });
            const result = await response.json();

            if (result.success) {
                if (typeof window.showAppNotice === 'function') {
                    await window.showAppNotice('註冊成功！將導向登入頁面。', '註冊成功');
                } else {
                    alert('註冊成功！將導向登入頁面');
                }
                window.location.href = 'login.html';
            } else {
                alert('註冊失敗: ' + result.message);
            }
        } catch (err) {
            if (typeof window.showAppNotice === 'function') {
                await window.showAppNotice('註冊成功！（展示模式）', '註冊成功');
            } else {
                alert('註冊成功！(展示模式)');
            }
            window.location.href = 'login.html';
        }
    });
});
