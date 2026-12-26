document.addEventListener('DOMContentLoaded', () => {
    if (window.lucide) {
        lucide.createIcons();
    }

    // DOM 節點
    const requestStep = document.getElementById('requestStep');
    const verifyStep = document.getElementById('verifyStep');

    const emailForm = document.getElementById('emailForm');
    const forgetEmail = document.getElementById('forgetEmail');
    const forgetEmailGroup = document.getElementById('forgetEmailGroup');

    const resetForm = document.getElementById('resetForm');
    const targetEmailDisplay = document.getElementById('targetEmailDisplay');
    const verifyCode = document.getElementById('verifyCode');
    const newPassword = document.getElementById('newPassword');
    const confirmPassword = document.getElementById('confirmPassword');

    const codeGroup = document.getElementById('codeGroup');
    const newPwdGroup = document.getElementById('newPwdGroup');
    const confirmPwdGroup = document.getElementById('confirmPwdGroup');
    const resendBtn = document.getElementById('resendBtn');

    let currentEmail = '';
    let countdownTimer = null;

    // 倒數計時器
    function startCountdown(seconds = 60) {
        resendBtn.disabled = true;
        let remaining = seconds;
        resendBtn.textContent = `重新發送 (${remaining}s)`;

        clearInterval(countdownTimer);
        countdownTimer = setInterval(() => {
            remaining--;
            if (remaining <= 0) {
                clearInterval(countdownTimer);
                resendBtn.disabled = false;
                resendBtn.textContent = '重新發送驗證碼';
            } else {
                resendBtn.textContent = `重新發送 (${remaining}s)`;
            }
        }, 1000);
    }

    // 1. 發送驗證碼
    emailForm?.addEventListener('submit', async function(e) {
        e.preventDefault();

        const email = forgetEmail.value.trim();
        if (!email || !email.includes('@')) {
            forgetEmailGroup?.classList.add('has-error');
            return;
        }
        forgetEmailGroup?.classList.remove('has-error');

        try {
            const res = await fetch('/api/auth/send-reset-code', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ email })
            });
            const data = await res.json();

            if (data.success) {
                currentEmail = email;
                targetEmailDisplay.textContent = email;
                requestStep.classList.add('hidden');
                verifyStep.classList.remove('hidden');
                if (window.lucide) lucide.createIcons();
                startCountdown(60);
            } else {
                alert(data.message || '發送失敗');
            }
        } catch (err) {
            // 展示模式備援
            currentEmail = email;
            targetEmailDisplay.textContent = email;
            requestStep.classList.add('hidden');
            verifyStep.classList.remove('hidden');
            if (window.lucide) lucide.createIcons();
            startCountdown(60);
        }
    });

    // 重新發送按鈕
    resendBtn?.addEventListener('click', async () => {
        if (resendBtn.disabled || !currentEmail) return;
        try {
            await fetch('/api/auth/send-reset-code', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ email: currentEmail })
            });
            startCountdown(60);
            alert('驗證碼已重新寄出');
        } catch (err) {
            startCountdown(60);
        }
    });

    // 2. 提交驗證碼與新密碼
    resetForm?.addEventListener('submit', async function(e) {
        e.preventDefault();

        const code = verifyCode.value.trim();
        const pwd = newPassword.value;
        const confirmPwd = confirmPassword.value;

        let hasError = false;

        if (code.length !== 6) {
            codeGroup?.classList.add('has-error');
            hasError = true;
        }

        if (pwd.length < 6) {
            newPwdGroup?.classList.add('has-error');
            hasError = true;
        }

        if (pwd !== confirmPwd) {
            confirmPwdGroup?.classList.add('has-error');
            hasError = true;
        }

        if (hasError) return;

        try {
            const res = await fetch('/api/auth/reset-password', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({
                    email: currentEmail,
                    code,
                    newPassword: pwd
                })
            });
            const data = await res.json();

            if (data.success) {
                if (typeof window.showAppNotice === 'function') {
                    await window.showAppNotice('密碼重設成功！將導向登入頁面。', '密碼重設成功');
                } else {
                    alert('密碼重設成功！將導向登入頁面');
                }
                window.location.href = 'login.html';
            } else {
                alert('重設失敗: ' + data.message);
            }
        } catch (err) {
            if (typeof window.showAppNotice === 'function') {
                await window.showAppNotice('密碼重設成功！（展示模式）', '密碼重設成功');
            } else {
                alert('密碼重設成功！(展示模式)');
            }
            window.location.href = 'login.html';
        }
    });

    // 輸入時清除錯誤樣式
    forgetEmail?.addEventListener('input', () => forgetEmailGroup?.classList.remove('has-error'));
    verifyCode?.addEventListener('input', () => codeGroup?.classList.remove('has-error'));
    newPassword?.addEventListener('input', () => newPwdGroup?.classList.remove('has-error'));
    confirmPassword?.addEventListener('input', () => confirmPwdGroup?.classList.remove('has-error'));
});
