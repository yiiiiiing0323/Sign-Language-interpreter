document.addEventListener('DOMContentLoaded', () => {
    // 1. 初始化 Lucide 向量圖示
    if (window.lucide) {
        lucide.createIcons();
    }

    // 2. 側邊欄切換
    const menuToggle = document.getElementById('menuToggle');
    const closeSidebar = document.getElementById('closeSidebar');
    const sidebarMenu = document.getElementById('sidebarMenu');
    const sidebarOverlay = document.getElementById('sidebarOverlay');

    const closeMenu = () => {
        sidebarMenu?.classList.remove('active');
        sidebarOverlay?.classList.remove('active');
    };

    menuToggle?.addEventListener('click', (e) => {
        e.stopPropagation();
        const isOpen = sidebarMenu?.classList.toggle('active') ?? false;
        sidebarOverlay?.classList.toggle('active', isOpen);
    });

    closeSidebar?.addEventListener('click', closeMenu);
    sidebarOverlay?.addEventListener('click', closeMenu);
    sidebarMenu?.querySelectorAll('a').forEach(link => {
        link.addEventListener('click', closeMenu);
    });

    // 3. 使用者下拉選單
    const userIcon = document.getElementById('userIcon');
    const userDropdown = document.getElementById('userDropdown');
    userIcon?.addEventListener('click', (e) => {
        e.stopPropagation();
        userDropdown?.classList.toggle('active');
    });
    document.addEventListener('click', () => {
        userDropdown?.classList.remove('active');
    });

    // 4. 步驟進度條計算與 ScrollSpy 連動
    const mainContent = document.querySelector('.operation-main-content');
    const tocItems = document.querySelectorAll('.toc-item');
    const sections = Array.from(document.querySelectorAll('.content-section'));
    const progressFill = document.getElementById('progressFill');
    const progressPercent = document.getElementById('progressPercent');

    // 每個步驟對應的目標進度
    const stepProgressMap = {
        'step1': 25,
        'step2': 50,
        'step3': 75,
        'faq': 100
    };

    function updateProgress(stepId) {
        const targetPercent = stepProgressMap[stepId] || 25;
        if (progressFill && progressPercent) {
            progressFill.style.width = `${targetPercent}%`;
            progressPercent.textContent = `${targetPercent}%`;
        }
    }

    // 初始進入先給予第一步的 25% 進度
    updateProgress('step1');

    if (mainContent) {
        mainContent.addEventListener('scroll', () => {
            let activeId = "step1";

            // 檢查當前滾動位置對應的章節
            sections.forEach(section => {
                const sectionTop = section.offsetTop;
                if (mainContent.scrollTop >= sectionTop - 120) {
                    activeId = section.getAttribute('id');
                }
            });

            // 更新大綱 active 狀態
            tocItems.forEach(item => {
                const isMatch = item.getAttribute('href') === `#${activeId}`;
                item.classList.toggle('active', isMatch);
            });

            // 更新步驟進度條
            updateProgress(activeId);
        });
    }

    // 點擊大綱按鈕立即響應
    tocItems.forEach(item => {
        item.addEventListener('click', function () {
            tocItems.forEach(i => i.classList.remove('active'));
            this.classList.add('active');

            const targetId = this.getAttribute('href').replace('#', '');
            updateProgress(targetId);
        });
    });

    // 操作說明圖片燈箱：與首頁相同，點擊圖片可放大，點背景或 Esc 關閉。
    const previewImages = document.querySelectorAll('.preview-img');
    const imageModal = document.getElementById('imageModal');
    const fullImg = document.getElementById('fullImg');
    const closeModalBtn = document.getElementById('closeModalBtn');

    const closeImageModal = () => {
        imageModal?.classList.remove('active');
        imageModal?.setAttribute('aria-hidden', 'true');
    };

    previewImages.forEach((img) => {
        img.addEventListener('click', (event) => {
            if (!imageModal || !fullImg || img.naturalWidth === 0) return;
            event.stopPropagation();
            fullImg.src = img.currentSrc || img.src;
            imageModal.classList.add('active');
            imageModal.setAttribute('aria-hidden', 'false');
        });
    });
    closeModalBtn?.addEventListener('click', closeImageModal);
    closeModalBtn?.addEventListener('keydown', (event) => {
        if (event.key === 'Enter' || event.key === ' ') closeImageModal();
    });
    imageModal?.addEventListener('click', (event) => {
        if (event.target === imageModal) closeImageModal();
    });
    document.addEventListener('keydown', (event) => {
        if (event.key === 'Escape' && imageModal?.classList.contains('active')) {
            closeImageModal();
        }
    });
});

// 全域登出函式
async function openLogoutModal() {
    const userDropdown = document.getElementById('userDropdown');
    userDropdown?.classList.remove('active');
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
