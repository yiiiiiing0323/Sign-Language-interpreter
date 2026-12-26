document.addEventListener('DOMContentLoaded', () => {
    // 1. 初始化 Lucide 向量圖示
    if (window.lucide) {
        lucide.createIcons();
    }

    // 2. 動態載入登入者帳號名稱
    const storedUser = localStorage.getItem('currentUser') || '測試使用者';
    const sidebarUserName = document.querySelector('.sidebar-user-name');
    const dropdownUserName = document.getElementById('dropdownUserName');
    if (sidebarUserName) sidebarUserName.textContent = storedUser;
    if (dropdownUserName) dropdownUserName.textContent = storedUser;

    // 3. 頭像下拉選單切換
    const userIcon = document.getElementById('userIcon');
    const userDropdown = document.getElementById('userDropdown');

    userIcon?.addEventListener('click', (e) => {
        e.stopPropagation();
        userDropdown?.classList.toggle('active');
    });

    document.addEventListener('click', (e) => {
        if (!userDropdown?.contains(e.target) && e.target !== userIcon) {
            userDropdown?.classList.remove('active');
        }
    });

    // 4. ⭐ 登出二次確認彈窗邏輯
    const logoutMenuBtn = document.getElementById('logoutMenuBtn');
    const logoutConfirmModal = document.getElementById('logoutConfirmModal');
    const cancelLogoutBtn = document.getElementById('cancelLogoutBtn');
    const confirmLogoutBtn = document.getElementById('confirmLogoutBtn');

    logoutMenuBtn?.addEventListener('click', (e) => {
        e.preventDefault();
        userDropdown?.classList.remove('active');
        logoutConfirmModal?.classList.add('active');
    });

    cancelLogoutBtn?.addEventListener('click', () => {
        logoutConfirmModal?.classList.remove('active');
    });

    confirmLogoutBtn?.addEventListener('click', () => {
        localStorage.removeItem('currentUser');
        localStorage.removeItem('currentUserEmail');
        localStorage.removeItem('currentUserIsAdmin');
        window.location.href = 'index.html';
    });

    logoutConfirmModal?.addEventListener('click', (e) => {
        if (e.target === logoutConfirmModal) {
            logoutConfirmModal.classList.remove('active');
        }
    });

    // 5. 側邊欄抽屜展開與收合
    const menuToggle = document.getElementById('menuToggle');
    const closeSidebar = document.getElementById('closeSidebar');
    const sidebarMenu = document.getElementById('sidebarMenu');
    const sidebarOverlay = document.getElementById('sidebarOverlay');

    function openSidebar() {
        sidebarMenu?.classList.add('active');
        sidebarOverlay?.classList.add('active');
    }

    function closeSidebarMenu() {
        sidebarMenu?.classList.remove('active');
        sidebarOverlay?.classList.remove('active');
    }

    menuToggle?.addEventListener('click', openSidebar);
    closeSidebar?.addEventListener('click', closeSidebarMenu);
    sidebarOverlay?.addEventListener('click', closeSidebarMenu);

    // 6. 歡迎提示彈窗控制
    const welcomeModal = document.getElementById('welcomeModal');
    const readConfirmCheck = document.getElementById('readConfirmCheck');
    const dontShowAgainCheck = document.getElementById('dontShowAgainCheck');
    const enterSystemBtn = document.getElementById('enterSystemBtn');

    // 只有「剛登入」且帳號設定未要求略過時才彈出
    const justLoggedIn = sessionStorage.getItem('showWelcomeOnce') === '1';
    sessionStorage.removeItem('showWelcomeOnce');   // 用過就清掉，重新整理不會再彈

    // 每個帳號各自記錄設定，統一轉小寫避免大小寫造成兩筆
    const userEmail = (localStorage.getItem('currentUserEmail') || '').toLowerCase();
    const welcomeKey = `hasSeenWelcomeGuide:${userEmail}`;

    async function loadSkipWelcomeGuide() {
        let skipWelcomeGuide = localStorage.getItem('prefSkipWelcomeGuide') === '1';
        // 相容舊版本只存在瀏覽器的設定；成功讀到資料庫後會以資料庫值覆蓋。
        if (!localStorage.getItem('prefSkipWelcomeGuide')) {
            skipWelcomeGuide = localStorage.getItem(welcomeKey) === 'true';
        }

        if (!userEmail) return skipWelcomeGuide;

        try {
            const response = await fetch(`/api/auth/profile?email=${encodeURIComponent(userEmail)}`);
            const data = await response.json();
            if (data.success && data.user && typeof data.user.prefSkipWelcomeGuide === 'boolean') {
                skipWelcomeGuide = data.user.prefSkipWelcomeGuide;
                localStorage.setItem('prefSkipWelcomeGuide', skipWelcomeGuide ? '1' : '0');
            }
        } catch (error) {
            console.warn('無法讀取導覽偏好，使用本機暫存設定:', error);
        }
        return skipWelcomeGuide;
    }

    async function showWelcomeIfNeeded() {
        const skipWelcomeGuide = await loadSkipWelcomeGuide();
        if (justLoggedIn && !skipWelcomeGuide) {
            welcomeModal?.classList.add('active');
        } else {
            welcomeModal?.classList.remove('active');
        }
    }

    showWelcomeIfNeeded();

    readConfirmCheck?.addEventListener('change', function () {
        if (enterSystemBtn) {
            enterSystemBtn.disabled = !this.checked;
        }
    });

    enterSystemBtn?.addEventListener('click', async () => {
        welcomeModal?.classList.remove('active');
        if (dontShowAgainCheck && dontShowAgainCheck.checked) {
            localStorage.setItem(welcomeKey, 'true');
            localStorage.setItem('prefSkipWelcomeGuide', '1');
            if (userEmail) {
                try {
                    await fetch('/api/auth/profile', {
                        method: 'PUT',
                        headers: { 'Content-Type': 'application/json' },
                        body: JSON.stringify({
                            email: userEmail,
                            prefSkipWelcomeGuide: true
                        })
                    });
                } catch (error) {
                    console.warn('導覽偏好尚未同步到資料庫，已保留本機設定:', error);
                }
            }
        }
    });

    // 7. 圖片燈箱放大
    const previewImages = document.querySelectorAll('.preview-img');
    const imageModal = document.getElementById('imageModal');
    const fullImg = document.getElementById('fullImg');
    const closeModalBtn = document.getElementById('closeModalBtn');

    if (previewImages.length > 0 && imageModal && fullImg) {
        previewImages.forEach((img) => {
            img.addEventListener('click', (e) => {
                e.stopPropagation();
                fullImg.src = img.currentSrc || img.src;
                imageModal.classList.add('active');
            });
        });

        closeModalBtn?.addEventListener('click', () => {
            imageModal.classList.remove('active');
        });

        imageModal.addEventListener('click', (e) => {
            if (e.target === imageModal) {
                imageModal.classList.remove('active');
            }
        });

        document.addEventListener('keydown', (e) => {
            if (e.key === 'Escape' && imageModal.classList.contains('active')) {
                imageModal.classList.remove('active');
            }
        });
    }

    // 8. 浮動章節導覽與 ScrollSpy
    const anchorDots = document.querySelectorAll('.anchor-dot');
    const sections = document.querySelectorAll('section.intro-card');

    window.addEventListener('scroll', () => {
        let currentSectionId = "intro";
        const scrollPosition = window.scrollY + 220;

        sections.forEach((sec) => {
            if (scrollPosition >= sec.offsetTop) {
                currentSectionId = sec.getAttribute('id');
            }
        });

        anchorDots.forEach((dot) => {
            const isMatch = dot.getAttribute('href') === `#${currentSectionId}`;
            dot.classList.toggle('active', isMatch);
        });
    });

    anchorDots.forEach((dot) => {
        dot.addEventListener('click', function (e) {
            e.preventDefault();
            const targetId = this.getAttribute('href');
            const targetSection = document.querySelector(targetId);
            if (targetSection) {
                targetSection.scrollIntoView({ behavior: 'smooth', block: 'start' });
            }
        });
    });

    confirmLogoutBtn?.addEventListener('click', () => {
        localStorage.removeItem('currentUser');
        localStorage.removeItem('currentUserEmail');
        localStorage.removeItem('currentUserAvatar');   // ← 新增
        localStorage.removeItem('currentUserIsAdmin');
        window.location.href = 'index.html';
    });
});
