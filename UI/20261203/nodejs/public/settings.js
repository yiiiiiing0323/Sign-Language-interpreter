document.addEventListener('DOMContentLoaded', async () => {
    // =====================================================================
    // 0. 初始化與元素
    // =====================================================================
    if (window.lucide) {
        lucide.createIcons();
    }

    const $ = (id) => document.getElementById(id);

    const userNameInput = $('userNameInput');
    const userNameGroup = $('userNameFormGroup');
    const userEmailInput = $('userEmailInput');
    const dropdownUserName = $('dropdownUserName');

    const avatarPreview = $('avatarPreview');
    const avatarFallback = $('avatarFallback');
    const topNavAvatarImg = $('topNavAvatarImg');
    const topNavAvatarIcon = $('topNavAvatarIcon');
    const avatarFileInput = $('avatarFileInput');
    const avatarCardWrapper = $('avatarCardWrapper');
    const avatarErrorTip = $('avatarErrorTip');

    const prefEnter = $('prefEnterToSend');
    const prefSound = $('prefNotificationSound');
    const prefDoubleClickSwap = $('prefDoubleClickSwap');
    const prefSkipWelcomeGuide = $('prefSkipWelcomeGuide');

    const oldPwdInput = $('oldPwdInput');
    const newPwdInput = $('newPwdInput');
    const oldPwdGroup = $('oldPwdGroup');
    const newPwdGroup = $('newPwdGroup');
    const oldPwdError = $('oldPwdError');
    const newPwdError = $('newPwdError');

    const saveBtn = $('saveSettingsBtn');
    const unsavedIndicator = $('unsavedIndicator');
    const toast = $('toastNotification');
    const toastMsg = $('toastMsg');

    const currentEmail = localStorage.getItem('currentUserEmail') || '';
    const storedUser = localStorage.getItem('currentUser') || '測試使用者';
    const MIN_PWD_LEN = 6; // 與註冊、忘記密碼規則一致

    // 資料庫尚未回應時先使用本機快取，成功載入 profile 後會以資料庫值覆蓋。
    if (prefSkipWelcomeGuide) {
        prefSkipWelcomeGuide.checked = localStorage.getItem('prefSkipWelcomeGuide') === '1';
    }

    // 上次儲存（或從資料庫載入）時的狀態，用來偵測哪些欄位有變更
    let initial = {
        name: userNameInput ? userNameInput.value : '',
        enterToSend: prefEnter ? prefEnter.checked : true,
        sound: prefSound ? prefSound.checked : true,
        doubleClickSwap: prefDoubleClickSwap ? prefDoubleClickSwap.checked : false,
        skipWelcomeGuide: prefSkipWelcomeGuide ? prefSkipWelcomeGuide.checked : false,
        avatarChanged: false,
        avatarBase64: null
    };

    function captureInitial() {
        initial = {
            name: userNameInput ? userNameInput.value.trim() : '',
            enterToSend: prefEnter ? prefEnter.checked : true,
            sound: prefSound ? prefSound.checked : true,
            doubleClickSwap: prefDoubleClickSwap ? prefDoubleClickSwap.checked : false,
            skipWelcomeGuide: prefSkipWelcomeGuide ? prefSkipWelcomeGuide.checked : false,
            avatarChanged: false,
            avatarBase64: null
        };
    }

    // =====================================================================
    // 1. 小工具：Toast、頭像顯示、頭像壓縮
    // =====================================================================
    let toastTimer;
    function showToast(msg) {
        if (toastMsg) toastMsg.textContent = msg;
        toast?.classList.add('show');
        clearTimeout(toastTimer);
        toastTimer = setTimeout(() => toast?.classList.remove('show'), 2500);
    }

    function renderAvatar(src) {
        if (!src) return;
        if (avatarPreview) {
            avatarPreview.src = src;
            avatarPreview.classList.remove('hidden');
        }
        avatarFallback?.classList.add('hidden');

        if (topNavAvatarImg) {
            topNavAvatarImg.src = src;
            topNavAvatarImg.classList.remove('hidden');
        }
        topNavAvatarIcon?.classList.add('hidden');
    }

    // 把圖片置中裁切成正方形並縮成 256x256 的 JPEG base64（約 20~40KB）
    function compressAvatar(file, size = 256) {
        return new Promise((resolve, reject) => {
            const img = new Image();
            const url = URL.createObjectURL(file);
            img.onload = () => {
                const canvas = document.createElement('canvas');
                canvas.width = canvas.height = size;
                const ctx = canvas.getContext('2d');
                const side = Math.min(img.width, img.height);
                const sx = (img.width - side) / 2;
                const sy = (img.height - side) / 2;
                ctx.drawImage(img, sx, sy, side, side, 0, 0, size, size);
                URL.revokeObjectURL(url);
                resolve(canvas.toDataURL('image/jpeg', 0.85));
            };
            img.onerror = () => {
                URL.revokeObjectURL(url);
                reject(new Error('圖片讀取失敗'));
            };
            img.src = url;
        });
    }

    // 先顯示本地快取的頭像，避免畫面空白
    renderAvatar(localStorage.getItem('currentUserAvatar'));

    // =====================================================================
    // 2. 返回按鈕
    // =====================================================================
    $('navBackBtn')?.addEventListener('click', async () => {
        if (hasUnsavedChanges()) {
            const shouldLeave = typeof window.showAppConfirm === 'function'
                ? await window.showAppConfirm(
                    '目前尚未儲存變更，確定要返回主頁嗎？',
                    '尚未儲存變更',
                    '返回主頁',
                    '繼續編輯'
                )
                : window.confirm('目前尚未儲存變更，確定要返回主頁嗎？');
            if (!shouldLeave) return;
        }
        if (document.referrer && document.referrer.includes(window.location.host)) {
            window.history.back();
        } else {
            window.location.href = 'translate.html';
        }
    });

    // =====================================================================
    // 3. 顯示 / 隱藏密碼（所有 .toggle-password 按鈕共用）
    // =====================================================================
    document.querySelectorAll('.toggle-password').forEach(btn => {
        btn.addEventListener('click', () => {
            const input = $(btn.dataset.target);
            if (!input) return;

            const show = input.type === 'password';
            input.type = show ? 'text' : 'password';
            btn.classList.toggle('is-visible', show);
            btn.setAttribute('aria-pressed', show);
            btn.setAttribute('aria-label', show ? '隱藏密碼' : '顯示密碼');
        });
    });

    function resetPasswordFields() {
        [oldPwdInput, newPwdInput].forEach(input => {
            if (input) {
                input.value = '';
                input.type = 'password';
            }
        });
        document.querySelectorAll('.toggle-password').forEach(btn => {
            btn.classList.remove('is-visible');
            btn.setAttribute('aria-pressed', 'false');
            btn.setAttribute('aria-label', '顯示密碼');
        });
        oldPwdGroup?.classList.remove('has-error');
        newPwdGroup?.classList.remove('has-error');
    }

    // =====================================================================
    // 4. 從資料庫載入個人資料與偏好設定
    // =====================================================================
    async function loadUserProfile() {
        if (!currentEmail) {
            if (userNameInput) userNameInput.value = storedUser;
            if (dropdownUserName) dropdownUserName.textContent = storedUser;
            captureInitial();
            return;
        }

        try {
            const res = await fetch(`/api/auth/profile?email=${encodeURIComponent(currentEmail)}`);
            const data = await res.json();

            if (data.success && data.user) {
                const u = data.user;
                const name = u.username || u.email.split('@')[0];

                if (userEmailInput) userEmailInput.value = u.email;
                if (userNameInput) userNameInput.value = name;
                if (dropdownUserName) dropdownUserName.textContent = name;
                localStorage.setItem('currentUser', name);

                // 偏好設定
                if (prefEnter && typeof u.prefEnterToSend === 'boolean') {
                    prefEnter.checked = u.prefEnterToSend;
                }
                if (prefSound && typeof u.prefNotificationSound === 'boolean') {
                    prefSound.checked = u.prefNotificationSound;
                }
                if (prefDoubleClickSwap && typeof u.prefDoubleClickSwap === 'boolean') {
                    prefDoubleClickSwap.checked = u.prefDoubleClickSwap;
                }
                if (prefSkipWelcomeGuide && typeof u.prefSkipWelcomeGuide === 'boolean') {
                    prefSkipWelcomeGuide.checked = u.prefSkipWelcomeGuide;
                    localStorage.setItem('prefSkipWelcomeGuide', u.prefSkipWelcomeGuide ? '1' : '0');
                }

                // 頭像：以資料庫為準
                if (u.avatar) {
                    localStorage.setItem('currentUserAvatar', u.avatar);
                    renderAvatar(u.avatar);
                } else {
                    localStorage.removeItem('currentUserAvatar');
                }
            }
        } catch (err) {
            console.warn('載入資料庫個人資料失敗，使用本地暫存:', err);
            if (userNameInput) userNameInput.value = storedUser;
            if (dropdownUserName) dropdownUserName.textContent = storedUser;
        }

        captureInitial();
        checkChanges();
    }

    // =====================================================================
    // 5. Tabs 分頁切換
    // =====================================================================
    const tabBtns = document.querySelectorAll('.tab-btn');
    const tabPanels = document.querySelectorAll('.tab-panel');

    tabBtns.forEach(btn => {
        btn.addEventListener('click', function () {
            tabBtns.forEach(b => b.classList.remove('active'));
            tabPanels.forEach(p => p.classList.remove('active'));

            this.classList.add('active');
            const targetPanel = $(`panel-${this.getAttribute('data-tab')}`);
            targetPanel?.classList.add('active');
        });
    });

    // =====================================================================
    // 6. 變更偵測（名稱、頭像、偏好、密碼任一變動就啟用儲存）
    // =====================================================================
    function hasUnsavedChanges() {
        const name = userNameInput ? userNameInput.value.trim() : '';
        return name !== initial.name ||
            (prefEnter && prefEnter.checked !== initial.enterToSend) ||
            (prefSound && prefSound.checked !== initial.sound) ||
            (prefDoubleClickSwap && prefDoubleClickSwap.checked !== initial.doubleClickSwap) ||
            (prefSkipWelcomeGuide && prefSkipWelcomeGuide.checked !== initial.skipWelcomeGuide) ||
            initial.avatarChanged ||
            (oldPwdInput && oldPwdInput.value !== '') ||
            (newPwdInput && newPwdInput.value !== '');
    }

    function checkChanges() {
        const name = userNameInput ? userNameInput.value.trim() : '';
        const nameValid = name.length >= 2 && name.length <= 20;

        userNameGroup?.classList.toggle('has-error', !nameValid && name.length > 0);

        const profileChanged = hasUnsavedChanges();
        const pwdTouched =
            (oldPwdInput && oldPwdInput.value !== '') ||
            (newPwdInput && newPwdInput.value !== '');

        const canSave = nameValid && (profileChanged || pwdTouched);

        if (saveBtn) saveBtn.disabled = !canSave;
        unsavedIndicator?.classList.toggle('active', canSave);
    }

    userNameInput?.addEventListener('input', checkChanges);
    prefEnter?.addEventListener('change', checkChanges);
    prefSound?.addEventListener('change', checkChanges);
    prefDoubleClickSwap?.addEventListener('change', checkChanges);
    prefSkipWelcomeGuide?.addEventListener('change', checkChanges);

    oldPwdInput?.addEventListener('input', () => {
        oldPwdGroup?.classList.remove('has-error');
        checkChanges();
    });
    newPwdInput?.addEventListener('input', () => {
        newPwdGroup?.classList.remove('has-error');
        checkChanges();
    });

    // =====================================================================
    // 7. 更換頭像（驗證 → 壓縮 → 預覽，按儲存才寫入資料庫）
    // =====================================================================
    avatarFileInput?.addEventListener('change', async (e) => {
        const file = e.target.files[0];
        if (!file) return;

        const validTypes = ['image/png', 'image/jpeg', 'image/webp'];
        const isSizeValid = file.size <= 2 * 1024 * 1024;
        const isTypeValid = validTypes.includes(file.type);

        if (!isSizeValid || !isTypeValid) {
            avatarCardWrapper?.classList.add('upload-error');
            avatarErrorTip?.classList.remove('hidden');
            if (window.lucide) lucide.createIcons();
            avatarFileInput.value = '';
            return;
        }

        try {
            const base64 = await compressAvatar(file);
            avatarCardWrapper?.classList.remove('upload-error');
            avatarErrorTip?.classList.add('hidden');

            renderAvatar(base64);
            initial.avatarChanged = true;
            initial.avatarBase64 = base64;
            checkChanges();
        } catch (err) {
            avatarCardWrapper?.classList.add('upload-error');
            avatarErrorTip?.classList.remove('hidden');
        } finally {
            avatarFileInput.value = '';
        }
    });

    // =====================================================================
    // 8. 儲存：密碼 → 個人資料（名稱、頭像、偏好）
    // =====================================================================
    function showPwdError(group, errorEl, message) {
        if (errorEl) errorEl.textContent = message;
        group?.classList.add('has-error');
    }

    saveBtn?.addEventListener('click', async () => {
        if (!currentEmail) {
            alert('找不到登入者的 Email，請重新登入！');
            return;
        }

        const newName = userNameInput.value.trim();
        const oldPwd = oldPwdInput ? oldPwdInput.value.trim() : '';
        const newPwd = newPwdInput ? newPwdInput.value.trim() : '';
        const wantsPwdChange = oldPwd !== '' || newPwd !== '';

        // ---- 1. 先驗證密碼欄位 ----
        if (wantsPwdChange) {
            let invalid = false;

            if (!oldPwd) {
                showPwdError(oldPwdGroup, oldPwdError, '請輸入目前密碼');
                invalid = true;
            }
            if (newPwd.length < MIN_PWD_LEN) {
                showPwdError(newPwdGroup, newPwdError, `新密碼長度須至少為 ${MIN_PWD_LEN} 碼`);
                invalid = true;
            } else if (newPwd === oldPwd) {
                showPwdError(newPwdGroup, newPwdError, '新密碼不可與目前密碼相同');
                invalid = true;
            }

            if (invalid) {
                // 切到「安全與隱私」分頁讓使用者看到錯誤
                document.querySelector('.tab-btn[data-tab="security"]')?.click();
                return;
            }
        }

        saveBtn.disabled = true;

        try {
            // ---- 2. 修改密碼（最容易失敗，所以先做）----
            if (wantsPwdChange) {
                const res = await fetch('/api/auth/change-password', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({
                        email: currentEmail,
                        oldPassword: oldPwd,
                        newPassword: newPwd
                    })
                });
                const result = await res.json();

                if (!result.success) {
                    document.querySelector('.tab-btn[data-tab="security"]')?.click();
                    if (res.status === 401) {
                        showPwdError(oldPwdGroup, oldPwdError, result.message || '目前密碼不正確');
                    } else {
                        alert('密碼更新失敗: ' + (result.message || '未知錯誤'));
                    }
                    return; // 密碼失敗就不繼續，避免只儲存一半
                }

                resetPasswordFields();
            }

            // ---- 3. 更新個人資料（只送有變動的欄位）----
            const payload = { email: currentEmail };

            if (newName !== initial.name) payload.username = newName;
            if (initial.avatarChanged && initial.avatarBase64) payload.avatar = initial.avatarBase64;
            if (prefEnter && prefEnter.checked !== initial.enterToSend) payload.prefEnterToSend = prefEnter.checked;
            if (prefSound && prefSound.checked !== initial.sound) payload.prefNotificationSound = prefSound.checked;
            if (prefDoubleClickSwap && prefDoubleClickSwap.checked !== initial.doubleClickSwap) {
                payload.prefDoubleClickSwap = prefDoubleClickSwap.checked;
            }
            if (prefSkipWelcomeGuide && prefSkipWelcomeGuide.checked !== initial.skipWelcomeGuide) {
                payload.prefSkipWelcomeGuide = prefSkipWelcomeGuide.checked;
            }

            if (Object.keys(payload).length > 1) {
                const res = await fetch('/api/auth/profile', {
                    method: 'PUT',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify(payload)
                });
                const result = await res.json();

                if (!result.success) {
                    alert('更新失敗: ' + (result.message || '未知錯誤'));
                    return;
                }

                // ---- 4. 更新本地狀態 ----
                if (payload.username !== undefined) {
                    localStorage.setItem('currentUser', newName);
                    if (dropdownUserName) dropdownUserName.textContent = newName;
                    initial.name = newName;
                }
                if (payload.avatar !== undefined) {
                    localStorage.setItem('currentUserAvatar', payload.avatar);
                    initial.avatarChanged = false;
                    initial.avatarBase64 = null;
                }
                if (payload.prefEnterToSend !== undefined) initial.enterToSend = payload.prefEnterToSend;
                if (payload.prefNotificationSound !== undefined) initial.sound = payload.prefNotificationSound;
                if (payload.prefDoubleClickSwap !== undefined) {
                    initial.doubleClickSwap = payload.prefDoubleClickSwap;
                    localStorage.setItem('prefDoubleClickSwap', payload.prefDoubleClickSwap ? '1' : '0');
                }
                if (payload.prefSkipWelcomeGuide !== undefined) {
                    initial.skipWelcomeGuide = payload.prefSkipWelcomeGuide;
                    localStorage.setItem('prefSkipWelcomeGuide', payload.prefSkipWelcomeGuide ? '1' : '0');
                }
            }

            showToast(wantsPwdChange ? '設定與密碼已成功儲存！' : '設定已成功儲存！');
        } catch (err) {
            console.error('❌ 儲存失敗:', err);
            alert('無法連線至伺服器，設定未儲存');
        } finally {
            checkChanges();
        }
    });

    // =====================================================================
    // 9. 登出確認彈窗與使用者選單
    // =====================================================================
    const userIcon = $('userIcon');
    const userDropdown = $('userDropdown');
    const logoutMenuBtn = $('logoutMenuBtn');
    const logoutConfirmModal = $('logoutConfirmModal');

    userIcon?.addEventListener('click', (e) => {
        e.stopPropagation();
        userDropdown?.classList.toggle('active');
    });

    document.addEventListener('click', (e) => {
        if (!userDropdown?.contains(e.target) && e.target !== userIcon) {
            userDropdown?.classList.remove('active');
        }
    });

    logoutMenuBtn?.addEventListener('click', (e) => {
        e.preventDefault();
        userDropdown?.classList.remove('active');
        logoutConfirmModal?.classList.add('active');
    });

    $('cancelLogoutBtn')?.addEventListener('click', () => {
        logoutConfirmModal?.classList.remove('active');
    });

    $('confirmLogoutBtn')?.addEventListener('click', () => {
        localStorage.removeItem('currentUser');
        localStorage.removeItem('currentUserEmail');
        localStorage.removeItem('currentUserAvatar');
        localStorage.removeItem('currentUserIsAdmin');
        window.location.href = 'index.html';
    });

    logoutConfirmModal?.addEventListener('click', (e) => {
        if (e.target === logoutConfirmModal) {
            logoutConfirmModal.classList.remove('active');
        }
    });

    // =====================================================================
    // 10. 啟動：事件都綁好之後再向資料庫載入資料
    // =====================================================================
    await loadUserProfile();
});
