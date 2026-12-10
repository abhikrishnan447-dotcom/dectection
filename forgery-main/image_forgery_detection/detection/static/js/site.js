(() => {
    const body = document.body;
    const hideLoader = () => body.classList.remove("is-loading");
    window.addEventListener("load", hideLoader, { once: true });
    window.addEventListener("pageshow", hideLoader);
    if (document.readyState === "complete") hideLoader();

    document.addEventListener("click", (event) => {
        const link = event.target.closest("a[href]");
        if (!link || event.defaultPrevented || event.button !== 0 || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
        if (link.target || link.hasAttribute("download")) return;
        const target = new URL(link.href, window.location.href);
        if (target.origin !== window.location.origin || (target.pathname === window.location.pathname && target.search === window.location.search)) return;
        body.classList.add("is-loading");
    });

    document.querySelectorAll("form").forEach((form) => {
        form.addEventListener("submit", (event) => {
            if (form.checkValidity()) body.classList.add("is-loading");
            else event.preventDefault();
        });
    });

    const menuToggle = document.querySelector("[data-menu-toggle]");
    const publicMenu = document.querySelector("[data-menu]");
    if (menuToggle && publicMenu) {
        menuToggle.addEventListener("click", () => {
            const open = publicMenu.classList.toggle("is-open");
            menuToggle.setAttribute("aria-expanded", String(open));
            menuToggle.setAttribute("aria-label", open ? "Close navigation" : "Open navigation");
            body.classList.toggle("no-scroll", open && window.matchMedia("(max-width: 760px)").matches);
        });
        publicMenu.querySelectorAll("a").forEach((link) => link.addEventListener("click", () => {
            publicMenu.classList.remove("is-open");
            menuToggle.setAttribute("aria-expanded", "false");
            body.classList.remove("no-scroll");
        }));
    }

    const sidebarToggle = document.querySelector("[data-sidebar-toggle]");
    const sidebar = document.querySelector(".sidebar");
    const scrim = document.querySelector("[data-sidebar-close]");
    const closeSidebar = () => {
        sidebar?.classList.remove("is-open");
        scrim?.classList.remove("is-open");
        sidebarToggle?.setAttribute("aria-expanded", "false");
        body.classList.remove("no-scroll");
    };
    if (sidebarToggle && sidebar && scrim) {
        sidebarToggle.addEventListener("click", () => {
            const open = sidebar.classList.toggle("is-open");
            scrim.classList.toggle("is-open", open);
            sidebarToggle.setAttribute("aria-expanded", String(open));
            body.classList.toggle("no-scroll", open);
        });
        scrim.addEventListener("click", closeSidebar);
        sidebar.querySelectorAll("a").forEach((link) => link.addEventListener("click", closeSidebar));
    }

    document.querySelectorAll("[data-password-toggle]").forEach((button) => {
        button.addEventListener("click", () => {
            const input = button.parentElement.querySelector("input");
            if (!input) return;
            const show = input.type === "password";
            input.type = show ? "text" : "password";
            button.textContent = show ? "Hide" : "Show";
            button.setAttribute("aria-label", show ? "Hide password" : "Show password");
        });
    });

    const revealItems = [...document.querySelectorAll("[data-reveal]")];
    if (revealItems.length && "IntersectionObserver" in window && !window.matchMedia("(prefers-reduced-motion: reduce)").matches) {
        body.classList.add("reveal-ready");
        const observer = new IntersectionObserver((entries) => {
            entries.forEach((entry) => {
                if (!entry.isIntersecting) return;
                entry.target.classList.add("is-visible");
                observer.unobserve(entry.target);
            });
        }, { threshold: 0.12 });
        revealItems.forEach((item) => observer.observe(item));
    } else {
        revealItems.forEach((item) => item.classList.add("is-visible"));
    }

    const input = document.querySelector("[data-image-input]");
    const dropZone = document.querySelector("[data-drop-zone]");
    const preview = document.querySelector("[data-image-preview]");
    const previewImage = document.querySelector("[data-preview-image]");
    const fileName = document.querySelector("[data-file-name]");
    const fileSize = document.querySelector("[data-file-size]");
    const removeButton = document.querySelector("[data-remove-image]");
    const analyzeButton = document.querySelector("[data-analyze-button]");
    const uploadError = document.querySelector("[data-client-upload-error]");
    let previewUrl = null;

    const formatBytes = (bytes) => bytes < 1024 * 1024
        ? `${Math.max(1, Math.round(bytes / 1024))} KB`
        : `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
    const clearPreview = () => {
        if (previewUrl) URL.revokeObjectURL(previewUrl);
        previewUrl = null;
        if (input) input.value = "";
        if (preview) preview.hidden = true;
        if (analyzeButton) analyzeButton.disabled = true;
        if (uploadError) {
            uploadError.hidden = true;
            uploadError.textContent = "";
        }
    };
    const showFile = (file) => {
        if (!file || !input || !preview || !previewImage || !fileName || !fileSize || !analyzeButton) return;
        const maxBytes = Number(dropZone?.dataset.maxBytes || 0);
        const extensionOk = /\.(jpe?g|png)$/i.test(file.name);
        const typeOk = ["image/jpeg", "image/png"].includes(file.type);
        if (!extensionOk || !typeOk || (maxBytes && file.size > maxBytes)) {
            clearPreview();
            if (uploadError) {
                uploadError.textContent = !extensionOk || !typeOk
                    ? "Choose a JPG, JPEG, or PNG image."
                    : `The image must be no larger than ${Math.round(maxBytes / (1024 * 1024))} MB.`;
                uploadError.hidden = false;
            }
            return;
        }
        if (previewUrl) URL.revokeObjectURL(previewUrl);
        previewUrl = URL.createObjectURL(file);
        previewImage.src = previewUrl;
        fileName.textContent = file.name;
        fileSize.textContent = formatBytes(file.size);
        preview.hidden = false;
        analyzeButton.disabled = false;
        if (uploadError) uploadError.hidden = true;
    };

    if (input && dropZone) {
        input.addEventListener("change", () => showFile(input.files?.[0]));
        ["dragenter", "dragover"].forEach((name) => dropZone.addEventListener(name, (event) => {
            event.preventDefault();
            dropZone.classList.add("is-dragging");
        }));
        ["dragleave", "drop"].forEach((name) => dropZone.addEventListener(name, (event) => {
            event.preventDefault();
            dropZone.classList.remove("is-dragging");
        }));
        dropZone.addEventListener("drop", (event) => {
            const file = event.dataTransfer?.files?.[0];
            if (!file) return;
            try {
                const transfer = new DataTransfer();
                transfer.items.add(file);
                input.files = transfer.files;
            } catch (_) {
                // Browsers that do not allow assigning a dropped File still get the preview.
            }
            showFile(file);
        });
    }
    removeButton?.addEventListener("click", (event) => {
        event.preventDefault();
        event.stopPropagation();
        clearPreview();
    });
})();
