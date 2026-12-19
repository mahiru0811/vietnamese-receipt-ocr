(() => {
  "use strict";

  // State
  const state = {
    result: null,          // Payload trả về từ /api/ocr
    activeItemId: null,    // ID vùng chữ đang chọn (1..N)
    hoveredItemId: null,   // ID vùng chữ đang rê chuột
    activeTab: "rows",     // "rows" | "items" | "kie"
    confFilter: "all",     // "all" | "lt90" | "lt75"
    boxesVisible: true,
    manualTextEdited: false,
    activeSampleId: null,
    // Viewer transform
    scale: 1,
    panX: 0,
    panY: 0,
    isDragging: false,
    dragMoved: false,
    dragStartX: 0,
    dragStartY: 0,
    panStartX: 0,
    panStartY: 0,
    timerId: null,
    kieTimerId: null,
  };

  // DOM Elements
  const el = {
    engineStatus: document.getElementById("engine-status"),
    engineStatusText: document.getElementById("engine-status-text"),
    dropzone: document.getElementById("dropzone"),
    fileInput: document.getElementById("file-input"),
    chooseFileBtn: document.getElementById("choose-file-btn"),
    samplesList: document.getElementById("samples-list"),
    errorBanner: document.getElementById("error-banner"),
    errorMessage: document.getElementById("error-message"),
    errorCloseBtn: document.getElementById("error-close-btn"),
    statsBar: document.getElementById("stats-bar"),
    statBoxes: document.getElementById("stat-boxes"),
    statConf: document.getElementById("stat-conf"),
    statTime: document.getElementById("stat-time"),
    statFilename: document.getElementById("stat-filename"),
    zoomOutBtn: document.getElementById("zoom-out-btn"),
    zoomFitBtn: document.getElementById("zoom-fit-btn"),
    zoomInBtn: document.getElementById("zoom-in-btn"),
    toggleBoxesBtn: document.getElementById("toggle-boxes-btn"),
    viewport: document.getElementById("viewer-viewport"),
    viewerEmpty: document.getElementById("viewer-empty"),
    viewerStage: document.getElementById("viewer-stage"),
    receiptImg: document.getElementById("receipt-img"),
    overlaySvg: document.getElementById("overlay-svg"),
    loadingOverlay: document.getElementById("loading-overlay"),
    loadingTimer: document.getElementById("loading-timer"),
    tabBtnRows: document.getElementById("tab-btn-rows"),
    tabBtnItems: document.getElementById("tab-btn-items"),
    tabBtnKie: document.getElementById("tab-btn-kie"),
    itemsCountBadge: document.getElementById("items-count-badge"),
    kieWarnBadge: document.getElementById("kie-warn-badge"),
    activeItemBar: document.getElementById("active-item-bar"),
    activeBarId: document.getElementById("active-bar-id"),
    activeBarCrop: document.getElementById("active-bar-crop"),
    activeBarText: document.getElementById("active-bar-text"),
    activeBarConf: document.getElementById("active-bar-conf"),
    resultsEmpty: document.getElementById("results-empty"),
    tabPaneRows: document.getElementById("tab-pane-rows"),
    tabPaneItems: document.getElementById("tab-pane-items"),
    tabPaneKie: document.getElementById("tab-pane-kie"),
    itemsFilterBar: document.getElementById("items-filter-bar"),
    filterCountAll: document.getElementById("filter-count-all"),
    filterCountLt90: document.getElementById("filter-count-lt90"),
    filterCountLt75: document.getElementById("filter-count-lt75"),
    filterSummary: document.getElementById("filter-summary"),
    itemsFilterEmpty: document.getElementById("items-filter-empty"),
    fullTextEditor: document.getElementById("full-text-editor"),
    resetTextBtn: document.getElementById("reset-text-btn"),
    copyTextBtn: document.getElementById("copy-text-btn"),
    itemsList: document.getElementById("items-list"),
    kieView: document.getElementById("kie-view"),
    exportTxtBtn: document.getElementById("export-txt-btn"),
    exportCsvBtn: document.getElementById("export-csv-btn"),
    exportJsonBtn: document.getElementById("export-json-btn"),
    toast: document.getElementById("toast"),
  };

  let toastTimeout = null;
  function showToast(msg) {
    el.toast.textContent = msg;
    el.toast.classList.remove("hidden");
    if (toastTimeout) clearTimeout(toastTimeout);
    toastTimeout = setTimeout(() => el.toast.classList.add("hidden"), 2200);
  }

  function showError(msg) {
    el.errorMessage.textContent = msg;
    el.errorBanner.classList.remove("hidden");
  }

  function hideError() {
    el.errorBanner.classList.add("hidden");
  }

  function confClass(conf) {
    const pct = Number((Number(conf || 0) * 100).toFixed(1));
    if (pct >= 90.0) return "conf-high";
    if (pct >= 75.0) return "conf-mid";
    return "conf-low";
  }

  function padId(n) {
    return String(n).padStart(2, "0");
  }

  // ---------------------------------------------------------------------------
  // 1. KHỞI TẠO HEALTH & DANH SÁCH 5 ẢNH MẪU
  // ---------------------------------------------------------------------------
  async function checkHealth() {
    try {
      const res = await fetch("/api/health");
      if (!res.ok) throw new Error("Health check failed");
      await res.json();
      el.engineStatus.classList.add("ready");
      el.engineStatusText.textContent = "Sẵn sàng";
    } catch (_err) {
      el.engineStatusText.textContent = "Chưa kết nối được";
    }
  }

  async function loadSamples() {
    try {
      const res = await fetch("/api/samples");
      if (!res.ok) return;
      const data = await res.json();
      const samples = data.samples || [];
      const emptySamplesCount = document.getElementById("empty-samples-count");
      if (emptySamplesCount && samples.length > 0) {
        emptySamplesCount.textContent = `1 trong ${samples.length} hóa đơn mẫu`;
      }
      el.samplesList.innerHTML = "";
      samples.forEach((s) => {
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "sample-card";
        btn.dataset.sampleId = s.id;
        const img = document.createElement("img");
        img.src = s.url;
        img.alt = s.label;
        img.loading = "lazy";
        const span = document.createElement("span");
        span.textContent = s.label;
        btn.append(img, span);
        btn.addEventListener("click", () => runSampleOcr(s.id));
        el.samplesList.appendChild(btn);
      });
    } catch (_err) {
      // Bỏ qua nếu không có mẫu
    }
  }

  function highlightActiveSample(sampleId) {
    state.activeSampleId = sampleId;
    el.samplesList.querySelectorAll(".sample-card").forEach((b) => {
      b.classList.toggle("active", b.dataset.sampleId === sampleId);
    });
  }

  // ---------------------------------------------------------------------------
  // 2. GỌI API SUY LUẬN OCR
  // ---------------------------------------------------------------------------
  function setLoading(loading) {
    if (loading) {
      hideError();
      const tStart = performance.now();
      el.loadingTimer.textContent = "0.0s";
      el.loadingOverlay.classList.remove("hidden");
      if (state.timerId) clearInterval(state.timerId);
      state.timerId = setInterval(() => {
        const sec = ((performance.now() - tStart) / 1000).toFixed(1);
        el.loadingTimer.textContent = `${sec}s`;
      }, 100);
    } else {
      el.loadingOverlay.classList.add("hidden");
      if (state.timerId) {
        clearInterval(state.timerId);
        state.timerId = null;
      }
    }
  }

  async function runUploadOcr(file) {
    if (!file) return;
    highlightActiveSample(null);
    setLoading(true);
    try {
      const formData = new FormData();
      formData.append("file", file, file.name || "clipboard.png");
      const res = await fetch("/api/ocr", { method: "POST", body: formData });
      const payload = await res.json();
      if (!res.ok) {
        throw new Error(payload.detail || "Không thể nhận dạng ảnh này.");
      }
      applyOcrResult(payload);
    } catch (err) {
      showError(err.message || "Lỗi kết nối máy chủ OCR.");
    } finally {
      setLoading(false);
    }
  }

  async function runSampleOcr(sampleId) {
    highlightActiveSample(sampleId);
    setLoading(true);
    try {
      const res = await fetch(`/api/ocr/sample/${encodeURIComponent(sampleId)}`, {
        method: "POST",
      });
      const payload = await res.json();
      if (!res.ok) {
        throw new Error(payload.detail || "Không thể xử lý hóa đơn mẫu.");
      }
      applyOcrResult(payload);
    } catch (err) {
      showError(err.message || "Lỗi xử lý hóa đơn mẫu.");
    } finally {
      setLoading(false);
    }
  }

  // ---------------------------------------------------------------------------
  // 3. HIỂN THỊ KẾT QUẢ, VẼ SVG POLYGON & DANH SÁCH VÙNG CHỮ
  // ---------------------------------------------------------------------------
  function rebuildTextFromItems() {
    if (!state.result) return "";
    const itemMap = new Map(state.result.items.map((it) => [it.id, it]));
    const lines = [];
    for (const row of state.result.rows) {
      const rowTexts = row.item_ids
        .map((id) => (itemMap.get(id)?.text || "").trim())
        .filter(Boolean);
      row.text = rowTexts.join("   |   ");
      if (row.text) lines.push(row.text);
    }
    state.result.full_text = lines.join("\n");
    return state.result.full_text;
  }

  function applyOcrResult(payload) {
    state.result = payload;
    state.activeItemId = null;
    state.hoveredItemId = null;
    state.manualTextEdited = false;
    el.resetTextBtn.classList.add("hidden");
    el.activeItemBar.classList.add("hidden");

    // 1) Stats bar (chỉ 3 thông số gọn)
    el.statsBar.classList.remove("hidden");
    el.statBoxes.textContent = String(payload.stats.num_boxes);
    el.statConf.textContent = `${(payload.stats.avg_conf * 100).toFixed(1)}%`;
    el.statTime.textContent = `${Number(payload.stats.elapsed_sec).toFixed(2)}s`;
    el.statFilename.textContent = payload.filename || "";

    // 2) Bật các nút điều khiển
    [
      el.zoomOutBtn,
      el.zoomFitBtn,
      el.zoomInBtn,
      el.toggleBoxesBtn,
      el.exportTxtBtn,
      el.exportCsvBtn,
      el.exportJsonBtn,
    ].forEach((b) => (b.disabled = false));

    // 3) Render ảnh & SVG overlay
    el.viewerEmpty.classList.add("hidden");
    el.viewerStage.classList.remove("hidden");
    el.viewport.classList.add("has-image");

    const imgW = payload.image_width;
    const imgH = payload.image_height;
    el.viewerStage.style.width = `${imgW}px`;
    el.viewerStage.style.height = `${imgH}px`;
    el.overlaySvg.setAttribute("viewBox", `0 0 ${imgW} ${imgH}`);

    let imgReadyDone = false;
    const onImgReady = () => {
      if (imgReadyDone) return;
      imgReadyDone = true;
      renderSvgPolygons(payload.items, imgW, imgH);
      fitImageToViewport();
    };
    el.receiptImg.onload = onImgReady;
    el.receiptImg.src = payload.image_b64;
    if (el.receiptImg.complete && el.receiptImg.naturalWidth > 0) {
      onImgReady();
    }

    // 4) Render Tab 1, Tab 2 & Tab 3 (KIE)
    el.resultsEmpty.classList.add("hidden");
    el.itemsCountBadge.textContent = String(payload.items.length);
    el.fullTextEditor.value = payload.full_text || "";
    setConfFilter("all");
    renderItemsList(payload.items);
    updateFilterCounts(payload.items);
    applyItemsFilter();
    renderKieView(payload.kie || null);
    if (!payload.kie && payload.items && payload.items.length) {
      scheduleKieRecompute();
    }
    switchTab(state.activeTab);
  }

  function renderSvgPolygons(items, imgW, imgH) {
    const ns = "http://www.w3.org/2000/svg";
    el.overlaySvg.innerHTML = "";

    const heights = items
      .map((it) => {
        const ys = (it.polygon || []).map((pt) => pt[1]);
        return ys.length ? Math.max(...ys) - Math.min(...ys) : 0;
      })
      .filter((h) => h > 0)
      .sort((a, b) => a - b);
    const medBoxH = heights.length
      ? heights[Math.floor(heights.length / 2)]
      : Math.max(imgW, imgH) / 45;
    const fontSize = Math.max(6, Math.min(26, Math.round(medBoxH * 0.42)));
    const padX = Math.max(2, Math.round(fontSize * 0.32));
    const badgeH = Math.max(8, Math.round(fontSize * 1.22));
    const badgeRx = Math.max(1.5, Math.round(fontSize * 0.22));

    items.forEach((item) => {
      const g = document.createElementNS(ns, "g");
      g.setAttribute("class", `ocr-box-group ${confClass(item.confidence)}`);
      g.dataset.id = String(item.id);
      g.dataset.mode = item.mode || "normal";

      const poly = document.createElementNS(ns, "polygon");
      poly.setAttribute("class", "ocr-poly");
      const ptsStr = item.polygon.map((pt) => `${pt[0]},${pt[1]}`).join(" ");
      poly.setAttribute("points", ptsStr);

      const tl = item.polygon[0];
      const labelStr = String(item.id);
      const badgeW = Math.round(labelStr.length * fontSize * 0.64 + padX * 2);
      const bx = Math.max(0, tl[0]);
      const by = Math.max(0, tl[1] - badgeH - 1);

      const rectBg = document.createElementNS(ns, "rect");
      rectBg.setAttribute("class", "ocr-box-label-bg");
      rectBg.setAttribute("x", String(bx));
      rectBg.setAttribute("y", String(by));
      rectBg.setAttribute("width", String(badgeW));
      rectBg.setAttribute("height", String(badgeH));
      rectBg.setAttribute("rx", String(badgeRx));

      const txt = document.createElementNS(ns, "text");
      txt.setAttribute("class", "ocr-box-label-txt");
      txt.setAttribute("x", String(bx + padX));
      txt.setAttribute("y", String(by + Math.round(badgeH * 0.78)));
      txt.setAttribute("font-size", `${fontSize}px`);
      txt.textContent = labelStr;

      g.append(poly, rectBg, txt);

      g.addEventListener("pointerenter", () => setHoveredItem(item.id));
      g.addEventListener("pointerleave", () => {
        if (state.hoveredItemId === item.id) setHoveredItem(null);
      });
      g.addEventListener("click", (ev) => {
        if (state.dragMoved) return;
        ev.stopPropagation();
        selectItem(item.id, { scrollList: true, panImage: false });
      });

      el.overlaySvg.appendChild(g);
    });
  }

  function renderItemsList(items) {
    el.itemsList.innerHTML = "";
    if (!items.length) {
      const empty = document.createElement("div");
      empty.className = "empty-state";
      empty.innerHTML = "<p>Không phát hiện vùng chữ nào vượt ngưỡng độ tự tin.</p>";
      el.itemsList.appendChild(empty);
      return;
    }

    items.forEach((item) => {
      const card = document.createElement("div");
      card.className = "item-card";
      card.dataset.id = String(item.id);
      card.dataset.conf = String(item.confidence ?? 0);

      const idxBadge = document.createElement("span");
      idxBadge.className = "item-idx-badge";
      idxBadge.textContent = `#${padId(item.id)}`;

      const cropWrap = document.createElement("div");
      cropWrap.className = "item-crop-wrap";
      if (item.crop_b64) {
        const cropImg = document.createElement("img");
        cropImg.src = item.crop_b64;
        cropImg.alt = `Vùng ${item.id}`;
        cropImg.loading = "lazy";
        cropWrap.appendChild(cropImg);
      }

      const input = document.createElement("input");
      input.type = "text";
      input.className = "item-input";
      input.value = item.text;
      input.setAttribute("aria-label", `Văn bản vùng ${item.id}`);
      input.addEventListener("focus", () => {
        selectItem(item.id, { scrollList: false, panImage: true });
      });
      input.addEventListener("input", () => {
        item.text = input.value;
        if (state.activeItemId === item.id) {
          el.activeBarText.textContent = item.text;
        }
        if (!state.manualTextEdited) {
          el.fullTextEditor.value = rebuildTextFromItems();
        } else {
          el.resetTextBtn.classList.remove("hidden");
        }
        scheduleKieRecompute();
      });

      const meta = document.createElement("div");
      meta.className = "item-meta";

      const confBadge = document.createElement("span");
      confBadge.className = `conf-badge ${confClass(item.confidence)}`;
      confBadge.textContent = `${(item.confidence * 100).toFixed(1)}%`;

      meta.append(confBadge);
      card.append(idxBadge, cropWrap, input, meta);

      card.addEventListener("pointerenter", () => setHoveredItem(item.id));
      card.addEventListener("pointerleave", () => {
        if (state.hoveredItemId === item.id) setHoveredItem(null);
      });
      card.addEventListener("click", (ev) => {
        if (ev.target === input) return;
        selectItem(item.id, { scrollList: false, panImage: true });
      });

      el.itemsList.appendChild(card);
    });
  }

  // ---------------------------------------------------------------------------
  // 4. ĐỒNG BỘ 2 CHIỀU ẢNH <-> VĂN BẢN
  // ---------------------------------------------------------------------------
  function updateActiveMiniBar(item) {
    if (!item || state.activeTab !== "rows") {
      el.activeItemBar.classList.add("hidden");
      return;
    }
    el.activeItemBar.classList.remove("hidden");
    el.activeBarId.textContent = `#${padId(item.id)}`;
    if (item.crop_b64) {
      el.activeBarCrop.src = item.crop_b64;
      el.activeBarCrop.classList.remove("hidden");
    } else {
      el.activeBarCrop.classList.add("hidden");
    }
    el.activeBarText.textContent = item.text;
    el.activeBarConf.className = `conf-badge ${confClass(item.confidence)}`;
    el.activeBarConf.textContent = `${(item.confidence * 100).toFixed(1)}%`;
  }

  function bringSvgBoxToFront(id) {
    if (!id) return;
    const g = el.overlaySvg.querySelector(`.ocr-box-group[data-id="${id}"]`);
    if (g && g.parentNode === el.overlaySvg && el.overlaySvg.lastElementChild !== g) {
      el.overlaySvg.appendChild(g);
    }
  }

  function setHoveredItem(id) {
    state.hoveredItemId = id;
    el.overlaySvg.querySelectorAll(".ocr-box-group").forEach((g) => {
      g.classList.toggle("is-hovered", Number(g.dataset.id) === id);
    });
    if (id) bringSvgBoxToFront(id);
    el.itemsList.querySelectorAll(".item-card").forEach((c) => {
      c.classList.toggle("is-hovered", Number(c.dataset.id) === id);
    });
    if (id && state.result) {
      const hovered = state.result.items.find((it) => it.id === id);
      if (hovered) updateActiveMiniBar(hovered);
    } else if (state.activeItemId && state.result) {
      const active = state.result.items.find((it) => it.id === state.activeItemId);
      updateActiveMiniBar(active || null);
    } else {
      updateActiveMiniBar(null);
    }
  }

  function selectItem(id, { scrollList = false, panImage = false } = {}) {
    state.activeItemId = id;
    el.overlaySvg.querySelectorAll(".ocr-box-group").forEach((g) => {
      g.classList.toggle("is-active", Number(g.dataset.id) === id);
    });
    if (id) bringSvgBoxToFront(id);

    if (scrollList && state.activeTab === "items") {
      const targetCard = el.itemsList.querySelector(`.item-card[data-id="${id}"]`);
      if (targetCard && targetCard.classList.contains("hidden")) {
        setConfFilter("all");
        applyItemsFilter();
      }
    }

    el.itemsList.querySelectorAll(".item-card").forEach((c) => {
      const isMatch = Number(c.dataset.id) === id;
      c.classList.toggle("is-active", isMatch);
      if (isMatch && scrollList && state.activeTab === "items") {
        c.scrollIntoView({ behavior: "smooth", block: "nearest" });
      }
    });

    if (!state.result) return;
    const item = state.result.items.find((it) => it.id === id);
    updateActiveMiniBar(item || null);

    if (item && panImage) {
      ensurePolygonVisible(item.polygon);
    }
  }

  // Click thanh mini bar bên phải sẽ mở Tab 2 và cuộn tới đúng dòng đó
  el.activeItemBar.addEventListener("click", () => {
    if (!state.activeItemId) return;
    switchTab("items");
    const card = el.itemsList.querySelector(`.item-card[data-id="${state.activeItemId}"]`);
    if (card) {
      if (card.classList.contains("hidden")) {
        setConfFilter("all");
        applyItemsFilter();
      }
      card.scrollIntoView({ behavior: "smooth", block: "center" });
    }
  });

  // ---------------------------------------------------------------------------
  // 4B. LỌC ĐỘ TỰ TIN (TAB 2) & TRÍCH XUẤT THÔNG TIN KẾ TOÁN (TAB 3)
  // ---------------------------------------------------------------------------
  function updateFilterCounts(items) {
    const list = items || [];
    let lt90 = 0;
    let lt75 = 0;
    list.forEach((it) => {
      const pct = Number((Number(it.confidence || 0) * 100).toFixed(1));
      if (pct < 90.0) lt90 += 1;
      if (pct < 75.0) lt75 += 1;
    });
    el.filterCountAll.textContent = String(list.length);
    el.filterCountLt90.textContent = String(lt90);
    el.filterCountLt75.textContent = String(lt75);
    el.filterCountAll.classList.toggle("is-zero", list.length === 0);
    el.filterCountLt90.classList.toggle("is-zero", lt90 === 0);
    el.filterCountLt75.classList.toggle("is-zero", lt75 === 0);
  }

  function setConfFilter(filterKey) {
    state.confFilter = filterKey;
    el.itemsFilterBar.querySelectorAll(".filter-pill").forEach((btn) => {
      const isActive = btn.dataset.filter === filterKey;
      btn.classList.toggle("active", isActive);
      btn.setAttribute("aria-pressed", String(isActive));
    });
  }

  function applyItemsFilter() {
    const cards = el.itemsList.querySelectorAll(".item-card");
    if (!cards.length) {
      el.itemsFilterEmpty.classList.add("hidden");
      if (el.filterSummary) el.filterSummary.textContent = "";
      return;
    }
    let visibleCount = 0;
    cards.forEach((card) => {
      const pct = Number((Number(card.dataset.conf || 0) * 100).toFixed(1));
      let show = true;
      if (state.confFilter === "lt90") show = pct < 90.0;
      else if (state.confFilter === "lt75") show = pct < 75.0;
      card.classList.toggle("hidden", !show);
      if (show) visibleCount += 1;
    });
    el.itemsFilterEmpty.classList.toggle("hidden", visibleCount > 0);
    if (el.filterSummary) {
      el.filterSummary.textContent = `Hiển thị ${visibleCount} / ${cards.length} vùng`;
    }
  }

  el.itemsFilterBar.addEventListener("click", (ev) => {
    const btn = ev.target.closest(".filter-pill");
    if (!btn) return;
    setConfFilter(btn.dataset.filter || "all");
    applyItemsFilter();
  });

  function formatVnd(val) {
    if (val === null || val === undefined || Number.isNaN(Number(val))) return "—";
    const num = Math.round(Number(val));
    const sign = num < 0 ? "-" : "";
    return `${sign}${Math.abs(num).toLocaleString("vi-VN")}`;
  }

  function formatQty(val) {
    if (val === null || val === undefined || Number.isNaN(Number(val))) return "—";
    const num = Number(val);
    if (Math.abs(num - Math.round(num)) < 1e-6) return String(Math.round(num));
    return num.toFixed(3).replace(/0+$/, "").replace(/\.$/, "");
  }

  function renderKieView(kie) {
    el.kieView.innerHTML = "";
    if (!kie) {
      el.kieWarnBadge.classList.add("hidden");
      const emptyBox = document.createElement("div");
      emptyBox.className = "kie-empty-box";
      emptyBox.textContent =
        "Chưa có dữ liệu trích xuất thông tin hóa đơn. Nếu bạn vừa cập nhật mã nguồn, hãy khởi động lại server và thử lại.";
      el.kieView.appendChild(emptyBox);
      return;
    }
    el.kieWarnBadge.classList.toggle("hidden", kie.summary_status !== "warn");

    // 1) Kiểm tra logic kế toán
    const checksSec = document.createElement("section");
    checksSec.className = "kie-section";
    const checksTitle = document.createElement("h3");
    checksTitle.className = "kie-section-title";
    checksTitle.textContent = "Kiểm tra số liệu kế toán";
    checksSec.appendChild(checksTitle);

    const checksCard = document.createElement("div");
    checksCard.className = `kie-checks-card is-${kie.summary_status || "na"}`;
    const checks = kie.checks || [];
    if (!checks.length) {
      const emptyChk = document.createElement("div");
      emptyChk.className = "kie-check-empty";
      emptyChk.textContent = "Chưa đủ dữ liệu số (SL / Đơn giá / Tổng cộng) để đối chiếu tự động.";
      checksCard.appendChild(emptyChk);
    } else {
      checks.forEach((chk) => {
        const row = document.createElement("div");
        row.className = `kie-check-row is-${chk.status || "na"}`;
        const icon = document.createElement("span");
        icon.className = "kie-check-icon";
        icon.textContent = chk.status === "ok" ? "✓" : chk.status === "warn" ? "!" : "–";
        const body = document.createElement("div");
        body.className = "kie-check-body";
        const lbl = document.createElement("div");
        lbl.className = "kie-check-label";
        lbl.textContent = chk.label;
        const msg = document.createElement("div");
        msg.className = "kie-check-msg";
        msg.textContent = chk.message;
        body.append(lbl, msg);
        row.append(icon, body);
        checksCard.appendChild(row);
      });
    }
    checksSec.appendChild(checksCard);
    el.kieView.appendChild(checksSec);

    // 2) Thông tin chung
    const metaSec = document.createElement("section");
    metaSec.className = "kie-section";
    const metaTitle = document.createElement("h3");
    metaTitle.className = "kie-section-title";
    metaTitle.textContent = "Thông tin cửa hàng & thời gian";
    metaSec.appendChild(metaTitle);

    const metaGrid = document.createElement("div");
    metaGrid.className = "kie-meta-grid";
    const metaPairs = [
      ["Cửa hàng", kie.store_name || "—"],
      ["Ngày giờ", kie.datetime || "—"],
      ["Điện thoại", kie.phone || "—"],
      ["Địa chỉ", kie.address || "—"],
    ];
    metaPairs.forEach(([k, v]) => {
      const box = document.createElement("div");
      box.className = "kie-meta-item";
      const lbl = document.createElement("span");
      lbl.className = "kie-meta-label";
      lbl.textContent = k;
      const val = document.createElement("div");
      val.className = "kie-meta-value";
      val.textContent = v;
      box.append(lbl, val);
      metaGrid.appendChild(box);
    });
    metaSec.appendChild(metaGrid);
    el.kieView.appendChild(metaSec);

    // 3) Danh sách mặt hàng
    const itemsSec = document.createElement("section");
    itemsSec.className = "kie-section";
    const itemsTitle = document.createElement("h3");
    itemsTitle.className = "kie-section-title";
    const lineItems = kie.line_items || [];
    itemsTitle.textContent = `Danh sách mặt hàng (${lineItems.length})`;
    itemsSec.appendChild(itemsTitle);

    if (!lineItems.length) {
      const emptyBox = document.createElement("div");
      emptyBox.className = "kie-empty-box";
      emptyBox.textContent = "Không trích xuất được dòng hàng dạng bảng trên ảnh này.";
      itemsSec.appendChild(emptyBox);
    } else {
      const tableWrap = document.createElement("div");
      tableWrap.className = "kie-table-wrap";
      const table = document.createElement("table");
      table.className = "kie-table";

      const thead = document.createElement("thead");
      const headRow = document.createElement("tr");
      ["Mặt hàng", "SL", "Đơn giá", "Thành tiền", ""].forEach((h, idx) => {
        const th = document.createElement("th");
        if (idx >= 1 && idx <= 3) th.className = "num";
        th.textContent = h;
        headRow.appendChild(th);
      });
      thead.appendChild(headRow);
      table.appendChild(thead);

      const tbody = document.createElement("tbody");
      lineItems.forEach((li) => {
        const tr = document.createElement("tr");
        const st = li.check?.status || "na";
        if (st === "warn") tr.className = "kie-row-warn";
        if (li.item_ids && li.item_ids.length) {
          tr.classList.add("kie-row-clickable");
          tr.title = "Bấm để xem dòng này trên ảnh hóa đơn";
          tr.addEventListener("click", () => {
            table.querySelectorAll("tbody tr.is-active").forEach((r) => r.classList.remove("is-active"));
            tr.classList.add("is-active");
            selectItem(li.item_ids[0], { scrollList: false, panImage: true });
          });
        }

        const tdName = document.createElement("td");
        tdName.className = "kie-cell-name";
        tdName.textContent = li.name || "—";
        if (li.extra_discount) {
          const kmNote = document.createElement("div");
          kmNote.className = "kie-sub-discount";
          kmNote.textContent = `Khuyến mãi: -${formatVnd(li.extra_discount)}`;
          tdName.appendChild(kmNote);
        }

        const tdQty = document.createElement("td");
        tdQty.className = "num";
        tdQty.textContent = formatQty(li.qty);

        const tdPrice = document.createElement("td");
        tdPrice.className = "num";
        tdPrice.textContent = formatVnd(li.unit_price);

        const tdAmt = document.createElement("td");
        tdAmt.className = "num kie-cell-amt";
        tdAmt.textContent = li.amount !== null && li.amount !== undefined
          ? formatVnd(li.amount)
          : (li.amount_raw || "—");

        const tdChk = document.createElement("td");
        tdChk.className = "kie-cell-chk";
        if (st === "ok" || st === "warn") {
          const badge = document.createElement("span");
          badge.className = `kie-mini-chk is-${st}`;
          badge.textContent = st === "ok" ? "✓" : "!";
          if (st === "warn" && li.check?.expected !== null && li.check?.expected !== undefined) {
            badge.title = `Tính đúng: ${formatVnd(li.check.expected)}`;
          }
          tdChk.appendChild(badge);
        }

        tr.append(tdName, tdQty, tdPrice, tdAmt, tdChk);
        tbody.appendChild(tr);
      });
      table.appendChild(tbody);
      tableWrap.appendChild(table);
      itemsSec.appendChild(tableWrap);
    }
    el.kieView.appendChild(itemsSec);

    // 4) Tổng hợp thanh toán
    const totSec = document.createElement("section");
    totSec.className = "kie-section";
    const totTitle = document.createElement("h3");
    totTitle.className = "kie-section-title";
    totTitle.textContent = "Tổng kết thanh toán";
    totSec.appendChild(totTitle);

    const t = kie.totals || {};
    const totBox = document.createElement("div");
    totBox.className = "kie-totals";
    const rowsDef = [
      ["Tổng số lượng", t.total_qty !== null && t.total_qty !== undefined ? formatQty(t.total_qty) : null, false],
      ["Tổng tiền hàng", t.subtotal !== null && t.subtotal !== undefined ? formatVnd(t.subtotal) : null, false],
      ["Chiết khấu / Giảm giá", t.discount !== null && t.discount !== undefined ? `-${formatVnd(t.discount)}` : null, false],
      ["Phí giao hàng", t.shipping !== null && t.shipping !== undefined ? formatVnd(t.shipping) : null, false],
      ["VAT / Thuế GTGT", t.vat !== null && t.vat !== undefined ? formatVnd(t.vat) : null, false],
      [
        "Tổng thanh toán",
        t.grand_total !== null && t.grand_total !== undefined
          ? formatVnd(t.grand_total)
          : (t.grand_total_raw ? `${t.grand_total_raw} (không rõ)` : "—"),
        true,
      ],
    ];
    rowsDef.forEach(([lblTxt, valTxt, isGrand]) => {
      if (valTxt === null) return;
      const row = document.createElement("div");
      row.className = isGrand ? "kie-total-row kie-total-grand" : "kie-total-row";
      if (isGrand && t.grand_total_item_id) {
        row.classList.add("kie-row-clickable");
        row.title = "Bấm để xem tổng thanh toán trên ảnh hóa đơn";
        row.addEventListener("click", () => {
          selectItem(t.grand_total_item_id, { scrollList: false, panImage: true });
        });
      }
      const lbl = document.createElement("span");
      lbl.textContent = lblTxt;
      const val = document.createElement("strong");
      val.textContent = valTxt;
      row.append(lbl, val);
      totBox.appendChild(row);
    });
    totSec.appendChild(totBox);
    el.kieView.appendChild(totSec);
  }

  function scheduleKieRecompute() {
    if (!state.result) return;
    if (state.kieTimerId) clearTimeout(state.kieTimerId);
    state.kieTimerId = setTimeout(async () => {
      if (!state.result) return;
      try {
        const res = await fetch("/api/kie", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            rows: state.result.rows,
            items: state.result.items.map(({ crop_b64, ...rest }) => rest),
          }),
        });
        if (!res.ok) return;
        const data = await res.json();
        if (data && data.kie) {
          state.result.kie = data.kie;
          renderKieView(data.kie);
        }
      } catch (_err) {
        // Bỏ qua lỗi mạng thoáng qua khi đang gõ sửa text
      }
    }, 350);
  }

  // ---------------------------------------------------------------------------
  // 5. ZOOM / PAN KHUNG ẢNH HÓA ĐƠN
  // ---------------------------------------------------------------------------
  function applyStageTransform() {
    el.viewerStage.style.transform = `translate(${state.panX}px, ${state.panY}px) scale(${state.scale})`;
    el.zoomFitBtn.textContent = `${Math.round(state.scale * 100)}%`;
  }

  function fitImageToViewport() {
    if (!state.result) return;
    const vpRect = el.viewport.getBoundingClientRect();
    const imgW = state.result.image_width;
    const imgH = state.result.image_height;
    if (!vpRect.width || !vpRect.height || !imgW || !imgH) return;

    const pad = 28;
    const fitScale = Math.min(
      (vpRect.width - pad) / imgW,
      (vpRect.height - pad) / imgH,
      2.5
    );
    state.scale = Math.max(0.08, fitScale);
    state.panX = Math.round((vpRect.width - imgW * state.scale) / 2);
    state.panY = Math.round((vpRect.height - imgH * state.scale) / 2);
    applyStageTransform();
  }

  function zoomAtPoint(factor, clientX, clientY) {
    if (!state.result) return;
    const rect = el.viewport.getBoundingClientRect();
    const cx = clientX !== undefined ? clientX - rect.left : rect.width / 2;
    const cy = clientY !== undefined ? clientY - rect.top : rect.height / 2;

    const prevScale = state.scale;
    const nextScale = Math.min(5.0, Math.max(0.1, prevScale * factor));
    const ratio = nextScale / prevScale;

    state.panX = cx - (cx - state.panX) * ratio;
    state.panY = cy - (cy - state.panY) * ratio;
    state.scale = nextScale;
    applyStageTransform();
  }

  function ensurePolygonVisible(polygon) {
    if (!polygon || !polygon.length) return;
    const vpRect = el.viewport.getBoundingClientRect();
    const cxImg = polygon.reduce((s, p) => s + p[0], 0) / polygon.length;
    const cyImg = polygon.reduce((s, p) => s + p[1], 0) / polygon.length;

    const screenX = state.panX + cxImg * state.scale;
    const screenY = state.panY + cyImg * state.scale;
    const margin = 60;

    if (
      screenX < margin ||
      screenX > vpRect.width - margin ||
      screenY < margin ||
      screenY > vpRect.height - margin
    ) {
      state.panX = Math.round(vpRect.width / 2 - cxImg * state.scale);
      state.panY = Math.round(vpRect.height / 2 - cyImg * state.scale);
      applyStageTransform();
    }
  }

  el.viewport.addEventListener(
    "wheel",
    (ev) => {
      if (!state.result) return;
      ev.preventDefault();
      const factor = ev.deltaY < 0 ? 1.14 : 1 / 1.14;
      zoomAtPoint(factor, ev.clientX, ev.clientY);
    },
    { passive: false }
  );

  el.viewport.addEventListener("pointerdown", (ev) => {
    if (!state.result || ev.button !== 0) return;
    state.isDragging = true;
    state.dragMoved = false;
    state.dragStartX = ev.clientX;
    state.dragStartY = ev.clientY;
    state.panStartX = state.panX;
    state.panStartY = state.panY;
    el.viewport.classList.add("dragging");
  });

  window.addEventListener("pointermove", (ev) => {
    if (!state.isDragging) return;
    const dx = ev.clientX - state.dragStartX;
    const dy = ev.clientY - state.dragStartY;
    if (Math.hypot(dx, dy) > 4) state.dragMoved = true;
    state.panX = state.panStartX + dx;
    state.panY = state.panStartY + dy;
    applyStageTransform();
  });

  window.addEventListener("pointerup", () => {
    if (!state.isDragging) return;
    state.isDragging = false;
    el.viewport.classList.remove("dragging");
  });

  el.zoomInBtn.addEventListener("click", () => zoomAtPoint(1.22));
  el.zoomOutBtn.addEventListener("click", () => zoomAtPoint(1 / 1.22));
  el.zoomFitBtn.addEventListener("click", fitImageToViewport);

  el.toggleBoxesBtn.addEventListener("click", () => {
    state.boxesVisible = !state.boxesVisible;
    el.overlaySvg.classList.toggle("boxes-hidden", !state.boxesVisible);
    el.toggleBoxesBtn.classList.toggle("active", state.boxesVisible);
    el.toggleBoxesBtn.textContent = state.boxesVisible ? "Ẩn khung chữ" : "Hiện khung chữ";
  });

  window.addEventListener("resize", () => {
    if (state.result) fitImageToViewport();
  });

  // ---------------------------------------------------------------------------
  // 6. TABS, CHỈNH SỬA VĂN BẢN & XUẤT FILE (.TXT, .CSV, .JSON)
  // ---------------------------------------------------------------------------
  function switchTab(tab) {
    state.activeTab = tab;
    const isRows = tab === "rows";
    const isItems = tab === "items";
    const isKie = tab === "kie";
    el.tabBtnRows.classList.toggle("active", isRows);
    el.tabBtnRows.setAttribute("aria-selected", String(isRows));
    el.tabBtnItems.classList.toggle("active", isItems);
    el.tabBtnItems.setAttribute("aria-selected", String(isItems));
    el.tabBtnKie.classList.toggle("active", isKie);
    el.tabBtnKie.setAttribute("aria-selected", String(isKie));

    if (!state.result) return;
    el.tabPaneRows.classList.toggle("hidden", !isRows);
    el.tabPaneItems.classList.toggle("hidden", !isItems);
    el.tabPaneKie.classList.toggle("hidden", !isKie);

    if (isRows && state.activeItemId) {
      const active = state.result.items.find((it) => it.id === state.activeItemId);
      updateActiveMiniBar(active || null);
    } else {
      el.activeItemBar.classList.add("hidden");
    }

    if (isItems && state.activeItemId) {
      const card = el.itemsList.querySelector(`.item-card[data-id="${state.activeItemId}"]`);
      if (card && !card.classList.contains("hidden")) {
        card.scrollIntoView({ behavior: "smooth", block: "nearest" });
      }
    }
  }

  el.tabBtnRows.addEventListener("click", () => switchTab("rows"));
  el.tabBtnItems.addEventListener("click", () => switchTab("items"));
  el.tabBtnKie.addEventListener("click", () => switchTab("kie"));

  el.fullTextEditor.addEventListener("input", () => {
    state.manualTextEdited = true;
    el.resetTextBtn.classList.remove("hidden");
  });

  el.resetTextBtn.addEventListener("click", () => {
    state.manualTextEdited = false;
    el.fullTextEditor.value = rebuildTextFromItems();
    el.resetTextBtn.classList.add("hidden");
    showToast("Đã đồng bộ lại văn bản từ danh sách vùng chữ");
  });

  el.copyTextBtn.addEventListener("click", async () => {
    const text = el.fullTextEditor.value || "";
    try {
      await navigator.clipboard.writeText(text);
      showToast("Đã sao chép văn bản vào clipboard!");
    } catch (_err) {
      el.fullTextEditor.select();
      document.execCommand("copy");
      showToast("Đã sao chép văn bản!");
    }
  });

  function downloadBlob(content, filename, mimeType) {
    const blob = new Blob([content], { type: mimeType });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }

  function baseStem() {
    const raw = state.result?.filename || "receipt";
    return raw.replace(/\.[^/.]+$/, "") || "receipt";
  }

  el.exportTxtBtn.addEventListener("click", () => {
    if (!state.result) return;
    const s = state.result.stats;
    const header = `FILE: ${state.result.filename} (${s.num_boxes} vùng chữ | độ tự tin TB=${(
      s.avg_conf * 100
    ).toFixed(1)}% | ${s.elapsed_sec}s)`;
    const sep = "=".repeat(80);
    const detailLines = state.result.items.map(
      (it) => `[${padId(it.id)}] (${(it.confidence * 100).toFixed(1)}%)  ${it.text}`
    );
    const content = [
      header,
      sep,
      el.fullTextEditor.value,
      "",
      "-".repeat(80),
      "CHI TIẾT TỪNG VÙNG CHỮ:",
      "-".repeat(80),
      ...detailLines,
      "",
    ].join("\n");
    downloadBlob(content, `${baseStem()}_ocr.txt`, "text/plain;charset=utf-8");
    showToast("Đã tải file .TXT");
  });

  function escapeCsvCell(val) {
    const str = String(val ?? "");
    if (/[",\n\r]/.test(str)) {
      return `"${str.replace(/"/g, '""')}"`;
    }
    return str;
  }

  el.exportCsvBtn.addEventListener("click", () => {
    if (!state.result) return;
    const rows = [
      ["STT", "Hang", "Van ban nhan dang", "Do tu tin (%)"],
      ...state.result.items.map((it) => [
        it.id,
        it.row_index + 1,
        it.text,
        (it.confidence * 100).toFixed(2),
      ]),
    ];
    // Thêm BOM \uFEFF để Microsoft Excel hiển thị chuẩn tiếng Việt
    const csvContent = "\uFEFF" + rows.map((r) => r.map(escapeCsvCell).join(",")).join("\r\n");
    downloadBlob(csvContent, `${baseStem()}_ocr.csv`, "text/csv;charset=utf-8");
    showToast("Đã tải file Excel .CSV");
  });

  el.exportJsonBtn.addEventListener("click", () => {
    if (!state.result) return;
    if (!state.manualTextEdited) rebuildTextFromItems();
    const cleanPayload = {
      filename: state.result.filename,
      image_width: state.result.image_width,
      image_height: state.result.image_height,
      stats: state.result.stats,
      full_text: el.fullTextEditor.value,
      rows: state.result.rows,
      kie: state.result.kie || null,
      items: state.result.items.map(({ crop_b64, ...rest }) => rest),
    };
    downloadBlob(
      JSON.stringify(cleanPayload, null, 2),
      `${baseStem()}_ocr.json`,
      "application/json;charset=utf-8"
    );
    showToast("Đã tải file .JSON");
  });

  // ---------------------------------------------------------------------------
  // 7. SỰ KIỆN UPLOAD, KÉO-THẢ & DÁN CTRL+V
  // ---------------------------------------------------------------------------
  el.chooseFileBtn.addEventListener("click", (ev) => {
    ev.stopPropagation();
    el.fileInput.click();
  });

  el.dropzone.addEventListener("click", () => el.fileInput.click());
  el.dropzone.addEventListener("keydown", (ev) => {
    if (ev.key === "Enter" || ev.key === " ") {
      ev.preventDefault();
      el.fileInput.click();
    }
  });

  el.fileInput.addEventListener("change", () => {
    const file = el.fileInput.files?.[0];
    if (file) runUploadOcr(file);
    el.fileInput.value = "";
  });

  ["dragenter", "dragover"].forEach((evtName) => {
    el.dropzone.addEventListener(evtName, (ev) => {
      ev.preventDefault();
      el.dropzone.classList.add("dragover");
    });
  });

  ["dragleave", "drop"].forEach((evtName) => {
    el.dropzone.addEventListener(evtName, (ev) => {
      ev.preventDefault();
      el.dropzone.classList.remove("dragover");
    });
  });

  el.dropzone.addEventListener("drop", (ev) => {
    const file = ev.dataTransfer?.files?.[0];
    if (file) runUploadOcr(file);
  });

  window.addEventListener("paste", (ev) => {
    const items = ev.clipboardData?.items;
    if (!items) return;
    for (const item of items) {
      if (item.type && item.type.startsWith("image/")) {
        const blob = item.getAsFile();
        if (blob) {
          ev.preventDefault();
          runUploadOcr(blob);
          showToast("Đang nhận dạng ảnh dán từ clipboard...");
          break;
        }
      }
    }
  });

  el.errorCloseBtn.addEventListener("click", hideError);

  // Boot
  checkHealth();
  loadSamples();
})();
