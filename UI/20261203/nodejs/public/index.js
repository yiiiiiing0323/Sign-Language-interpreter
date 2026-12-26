document.addEventListener('DOMContentLoaded', () => {
    const previewImages = document.querySelectorAll('.feature-preview-img');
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
