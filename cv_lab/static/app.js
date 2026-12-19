(() => {
  if (window.__CV_LAB_APP_INIT__) return;
  window.__CV_LAB_APP_INIT__ = true;
  const el = (id) => document.getElementById(id);
  const MENU_TITLES = {
    'menu-1': 'Menu 1 — Dashboard Utama Laboratorium',
    'menu-2': 'Menu 2 — Registrasi Peserta Pengujian',
    'menu-3': 'Menu 3 — Live Camera & Engine Control',
    'menu-4': 'Menu 4 — AI Model Testing',
    'menu-5': 'Menu 5 — Simulasi Presensi KBM & Human-in-the-Loop',
    'menu-6': 'Menu 6 — Dual-Mode Processing & Jadwal KBM',
    'menu-7': 'Menu 7 — Riwayat Pengujian & Evaluasi CPU/GPU',
  };

  const POSE_DEFS = [
    { key: 'front', title: '1. Menghadap Depan', guide: 'Hadapkan wajah lurus menghadap lensa kamera di tengah bingkai.' },
    { key: 'right', title: '2. Menghadap Kanan', guide: 'Putar kepala perlahan ~25–35° ke kanan, wajah tetap terlihat jelas.' },
    { key: 'left', title: '3. Menghadap Kiri', guide: 'Putar kepala perlahan ~25–35° ke kiri, wajah tetap terlihat jelas.' },
    { key: 'up', title: '4. Menghadap Atas', guide: 'Dongakkan kepala sedikit ke atas (~15–20°) dengan pencahayaan cukup.' },
    { key: 'down', title: '5. Menghadap Bawah', guide: 'Tundukkan kepala sedikit ke bawah (~15–20°), wajah tidak tertutup.' },
  ];

  let token = '';
  let busy = false;
  let cameraRunning = false;
  let streamAbort = null;
  let streamActive = false;
  let connectionError = false;
  let modeTouched = false;
  let backendTouched = false;
  let renderTimestamps = [];
  let browserPreviewFps = null;
  let dashboardCache = null;
  let participantsCache = [];
  let selectedParticipantId = null;
  let editingParticipantId = null;
  let pendingDeleteId = null;
  let kbmSessionsCache = [];
  let selectedKbmSessionId = null;
  let selectedKbmDetail = null;
  let kbmConfirmAction = null;
  let camFilter = 'ALL';
  let activeMenu = 'menu-1';

  const fmt = (n, d = 1) => (typeof n === 'number' && Number.isFinite(n) ? n.toFixed(d) : '—');

  function showToast(msg) {
    const box = el('toast');
    if (!box) return;
    box.textContent = msg;
    box.classList.add('show');
    clearTimeout(box._timer);
    box._timer = setTimeout(() => box.classList.remove('show'), 3200);
  }

  function setMenu(menuId) {
    if (!MENU_TITLES[menuId]) menuId = 'menu-1';
    activeMenu = menuId;
    document.querySelectorAll('.nav-item').forEach((btn) => {
      const isAct = btn.dataset.menu === menuId;
      btn.classList.toggle('active', isAct);
      btn.setAttribute('aria-current', isAct ? 'page' : 'false');
    });
    document.querySelectorAll('.menu-panel').forEach((sec) => {
      sec.classList.toggle('active', sec.id === 'panel-' + menuId);
    });
    if (el('activeMenuTitle')) el('activeMenuTitle').textContent = MENU_TITLES[menuId];
    if (el('sidebar')) el('sidebar').classList.remove('open');
    if (window.location.hash !== '#' + menuId) {
      history.replaceState(null, '', '#' + menuId);
    }
    if (menuId === 'menu-1' || menuId === 'menu-3') {
      loadTelemetryCharts();
    } else if (menuId === 'menu-2') {
      loadParticipants();
    } else if (menuId === 'menu-4') {
      loadModelsOverview();
    } else if (menuId === 'menu-5') {
      loadKbmWorkspace();
    } else if (menuId === 'menu-6') {
      loadDualModeStatus();
    } else if (menuId === 'menu-7') {
      loadTestHistory();
    }
  }

  document.querySelectorAll('.nav-item').forEach((btn) => {
    btn.addEventListener('click', () => setMenu(btn.dataset.menu));
  });
  if (el('menuToggle')) {
    el('menuToggle').addEventListener('click', () => {
      el('sidebar').classList.toggle('open');
    });
  }

  function getActivePreviewCanvas() {
    return activeMenu === 'menu-2' ? el('regPreviewCanvas') || el('preview') : el('preview');
  }

  function resetBrowserFps() {
    renderTimestamps = [];
    browserPreviewFps = null;
  }

  function clearPreview() {
    if (streamAbort) {
      streamAbort.abort();
      streamAbort = null;
    }
    streamActive = false;
    resetBrowserFps();
    for (const c of [el('preview'), el('regPreviewCanvas')]) {
      if (c) {
        const g = c.getContext('2d');
        if (g) g.clearRect(0, 0, c.width, c.height);
      }
    }
  }

  function recordBrowserFrame() {
    const now = performance.now();
    renderTimestamps.push(now);
    const cutoff = now - 1000;
    while (renderTimestamps.length && renderTimestamps[0] < cutoff) renderTimestamps.shift();
    if (renderTimestamps.length >= 2) {
      const span = (renderTimestamps[renderTimestamps.length - 1] - renderTimestamps[0]) / 1000;
      browserPreviewFps = span > 0 ? (renderTimestamps.length - 1) / span : null;
    } else {
      browserPreviewFps = renderTimestamps.length;
    }
  }

  function findHeaderEnd(buf) {
    for (let i = 0; i <= buf.length - 4; i++) {
      if (buf[i] === 13 && buf[i + 1] === 10 && buf[i + 2] === 13 && buf[i + 3] === 10) return i;
    }
    return -1;
  }

  function concatBytes(a, b) {
    if (!a.length) return b;
    const out = new Uint8Array(a.length + b.length);
    out.set(a, 0);
    out.set(b, a.length);
    return out;
  }

  async function startStream() {
    if (streamActive || !cameraRunning || document.hidden) return;
    streamActive = true;
    const abort = new AbortController();
    streamAbort = abort;
    const decoder = new TextDecoder('ascii');
    try {
      const response = await fetch('/api/preview.mjpg', { cache: 'no-store', signal: abort.signal });
      if (!response.ok || !response.body) throw Error('Stream unavailable');
      const reader = response.body.getReader();
      let buf = new Uint8Array(0);
      while (cameraRunning && !document.hidden && !abort.signal.aborted) {
        const { value, done } = await reader.read();
        if (done) break;
        if (value) buf = concatBytes(buf, value);
        let latestJpeg = null;
        while (true) {
          const headerEnd = findHeaderEnd(buf);
          if (headerEnd < 0) break;
          const headerText = decoder.decode(buf.subarray(0, headerEnd));
          const match = headerText.match(/Content-Length:\s*(\d+)/i);
          if (!match) {
            buf = buf.subarray(headerEnd + 4);
            continue;
          }
          const len = Number(match[1]);
          const bodyStart = headerEnd + 4;
          if (buf.length < bodyStart + len) break;
          latestJpeg = buf.slice(bodyStart, bodyStart + len);
          buf = buf.subarray(bodyStart + len);
          if (buf.length >= 2 && buf[0] === 13 && buf[1] === 10) buf = buf.subarray(2);
        }
        const targetCanvas = getActivePreviewCanvas();
        const tCtx = targetCanvas ? targetCanvas.getContext('2d') : null;
        if (latestJpeg && cameraRunning && !document.hidden && !abort.signal.aborted && targetCanvas && tCtx) {
          const blob = new Blob([latestJpeg], { type: 'image/jpeg' });
          const bitmap = await createImageBitmap(blob);
          try {
            if (targetCanvas.width !== bitmap.width || targetCanvas.height !== bitmap.height) {
              targetCanvas.width = bitmap.width;
              targetCanvas.height = bitmap.height;
            }
            tCtx.drawImage(bitmap, 0, 0);
            recordBrowserFrame();
          } finally {
            bitmap.close();
          }
        }
      }
    } catch (_e) {
      // Stream closed cleanly
    } finally {
      if (streamAbort === abort) streamAbort = null;
      streamActive = false;
      if (cameraRunning && !document.hidden) {
        setTimeout(startStream, 300);
      }
    }
  }

  document.addEventListener('visibilitychange', () => {
    if (document.hidden) clearPreview();
    else if (cameraRunning) startStream();
  });

  async function ensureToken() {
    if (!token) {
      const r = await fetch('/api/session', { cache: 'no-store' });
      if (!r.ok) throw Error('Gagal memuat session token');
      token = (await r.json()).token;
    }
    return token;
  }

  async function apiMutate(path, method, bodyObj) {
    const tok = await ensureToken();
    const opts = {
      method,
      headers: { 'X-Lab-Token': tok },
    };
    if (bodyObj !== undefined) {
      opts.headers['Content-Type'] = 'application/json';
      opts.body = JSON.stringify(bodyObj);
    }
    const r = await fetch(path, opts);
    const data = await r.json().catch(() => ({}));
    if (!r.ok) {
      throw Error(typeof data.detail === 'string' ? data.detail : JSON.stringify(data.detail || data));
    }
    return data;
  }

  async function command(path, body = {}) {
    if (busy) return;
    busy = true;
    try {
      await apiMutate(path, 'POST', body);
      setGlobalError('');
      showToast('Perintah berhasil: ' + path.replace('/api/', ''));
      await pollOnce();
    } catch (e) {
      setGlobalError(e.message);
      showToast('Gagal: ' + e.message);
    } finally {
      busy = false;
    }
  }

  function setGlobalError(msg) {
    const e1 = el('error');
    const eGlobal = el('globalError');
    if (e1) e1.textContent = msg || '';
    if (eGlobal) {
      eGlobal.style.display = msg ? 'block' : 'none';
      eGlobal.textContent = msg ? 'Kesalahan Runtime / API: ' + msg : '';
    }
  }

  if (el('start')) {
    el('start').onclick = () => {
      const resVal = (el('resolution')?.value || '1920x1080').split('x').map(Number);
      command('/api/camera/start', {
        index: Number(el('index')?.value || 0),
        width: resVal[0] || 1920,
        height: resVal[1] || 1080,
      });
    };
  }
  if (el('stop')) el('stop').onclick = () => command('/api/camera/stop');
  if (el('apply')) el('apply').onclick = () => command('/api/mode', { mode: el('mode').value });
  if (el('applyBackend')) el('applyBackend').onclick = () => command('/api/backend', { backend: el('backend').value });
  if (el('mode')) el('mode').onchange = () => { modeTouched = true; };
  if (el('backend')) el('backend').onchange = () => { backendTouched = true; };
  if (el('m3DevicePreset')) {
    el('m3DevicePreset').onchange = () => {
      if (el('index')) el('index').value = el('m3DevicePreset').value;
    };
  }
  if (el('m3QuickLab')) el('m3QuickLab').onclick = () => command('/api/mode', { mode: 'lab_active' });
  if (el('m3QuickMon')) el('m3QuickMon').onclick = () => command('/api/mode', { mode: 'monitoring' });
  if (el('m3RefreshCharts')) el('m3RefreshCharts').onclick = () => loadTelemetryCharts();
  if (el('m6LabActive')) el('m6LabActive').onclick = () => command('/api/mode', { mode: 'lab_active' });
  if (el('m6Monitoring')) el('m6Monitoring').onclick = () => command('/api/mode', { mode: 'monitoring' });
  if (el('m6Stop')) el('m6Stop').onclick = () => command('/api/camera/stop');

  // Menu 2 synced camera buttons
  if (el('regIndex')) {
    el('regIndex').onchange = () => {
      if (el('index')) el('index').value = el('regIndex').value;
    };
  }
  if (el('regStartCam')) {
    el('regStartCam').onclick = () => {
      const idx = Number(el('regIndex')?.value || 0);
      if (el('index')) el('index').value = String(idx);
      command('/api/camera/start', { index: idx, width: 1920, height: 1080 });
    };
  }
  if (el('regSwitchLabMode')) el('regSwitchLabMode').onclick = () => command('/api/mode', { mode: 'lab_active' });
  if (el('regStopCam')) el('regStopCam').onclick = () => command('/api/camera/stop');

  async function runIsolatedArcface() {
    const btn = el('runArcTest');
    const out = el('arcfaceOut');
    if (!btn || !out) return;
    btn.disabled = true;
    out.textContent = 'Menjalankan inferensi terisolasi pada subproses (tensor sintetis [1,3,112,112] FP32)...';
    try {
      const data = await apiMutate('/api/arcface/isolated-test', 'POST', { backend: el('arcBackend').value });
      out.textContent = JSON.stringify(data, null, 2);
      renderMetaGrid('m4ArcMeta', [
        ['Nama Model', data.model_name],
        ['Status Uji', data.status],
        ['Input Tensor', data.input_contract],
        ['Output Shape', JSON.stringify(data.output_shape)],
        ['Validitas Numerik', data.output_finite ? 'Finite · L2=' + data.output_l2_norm : 'Invalid'],
        ['Latency Mean / P95', fmt(data.latency_mean_ms, 2) + ' / ' + fmt(data.latency_p95_ms, 2) + ' ms'],
        ['Backend Aktual', data.actual_backend + ' (' + data.execution_device + ')'],
        ['Integrasi Pipeline', 'TIDAK (Terisolasi Subproses)'],
      ]);
      showToast('Uji ArcFace terisolasi selesai: ' + data.status);
    } catch (e) {
      out.textContent = 'Gagal / Tidak tersedia: ' + e.message;
      showToast('Uji ArcFace gagal');
    } finally {
      btn.disabled = false;
    }
  }
  if (el('runArcTest')) el('runArcTest').onclick = runIsolatedArcface;

  function renderMetaGrid(containerId, pairs) {
    const box = el(containerId);
    if (!box) return;
    box.replaceChildren();
    for (const [k, v] of pairs) {
      const item = document.createElement('div');
      item.className = 'modal-meta-item';
      const lbl = document.createElement('div');
      lbl.className = 'lbl';
      lbl.textContent = k;
      const val = document.createElement('div');
      val.className = 'val';
      val.textContent = v == null || v === '' ? 'N/A' : String(v);
      item.append(lbl, val);
      box.append(item);
    }
  }

  async function loadModelsOverview() {
    try {
      const r = await fetch('/api/lab/models-overview', { signal: AbortSignal.timeout(5000) });
      if (!r.ok) return;
      const d = await r.json();
      const y = d.yolov8 || {};
      const ds = d.deep_sort || {};
      const af = d.arcface || {};
      const lm = d.landmark || {};

      renderMetaGrid('m4YoloMeta', [
        ['Nama & Lokasi', y.model_name + ' (' + y.model_path + ')'],
        ['Ketersediaan / Loaded', (y.available_on_disk ? 'Tersedia' : 'Tidak ada') + ' · ' + (y.loaded ? 'Dimuat' : 'Belum')],
        ['Resolusi Input & Threshold', y.input_size + '×' + y.input_size + ' · Conf ' + y.confidence_threshold + ' · NMS ' + y.nms_iou_threshold],
        ['Backend & Latency', (y.actual_backend || '—') + ' (' + (y.execution_device || '—') + ') · ' + fmt(y.detection_latency_ms) + ' ms'],
        ['Objek Terdeteksi Terakhir', y.detected_face_count !== null && y.detected_face_count !== undefined ? y.detected_face_count : 'Belum ada observasi aktif'],
        ['Bukti DET-001 (IoU 0,50)', 'F1=' + fmt(((y.validation_metrics || {}).metrics || {}).det001_f1_iou50 * 100, 2) + '%'],
      ]);

      const dpar = ds.parameters || {};
      renderMetaGrid('m4DeepSortMeta', [
        ['Status Tracker', ds.loaded ? 'Siap (spatial_temporal)' : 'Belum dimuat'],
        ['Parameter Existing', 'max_age=' + dpar.max_age + ', n_init=' + dpar.n_init + ', nn=' + dpar.nn_budget + ', iou=' + dpar.max_iou_distance],
        ['Track ID & Active Tracks', (ds.active_track_ids?.length ? ds.active_track_ids.join(', ') : '0 aktif') + ' (' + (ds.active_track_count ?? 0) + ')'],
        ['Tracking Latency', ds.tracking_latency_ms != null ? fmt(ds.tracking_latency_ms, 2) + ' ms' : 'N/A (idle)'],
        ['Hasil Uji CAM-008..010', 'Stabil 167/167 (CAM-008), Oklusi #1 terjaga, Re-entry 6/6 PASS'],
        ['Kaitan Identitas Peserta', 'TIDAK ADA (Track ID Anonim Saja)'],
      ]);

      renderMetaGrid('m4ArcMeta', [
        ['Nama Model', 'w600k_mbf.onnx (MobileFaceNet)'],
        ['Status Integrasi', 'Uji Terisolasi Saja (Non-Pipeline)'],
        ['Input Tensor', 'float32 [1, 3, 112, 112]'],
        ['Output Tensor', 'float32 [1, 512]'],
        ['Stage 5B.2 CPU / GPU', fmt(((af.metrics || {}).standalone_cpu_mean_ms), 2) + ' ms / ' + fmt(((af.metrics || {}).standalone_gpu_mean_ms), 2) + ' ms'],
        ['Validasi Numerik', 'Klik tombol uji di atas untuk uji subproses langsung'],
      ]);

      renderMetaGrid('m4LandmarkMeta', [
        ['Nama Model', lm.model_name || 'landmarks-regression-retail-0009.xml'],
        ['Status Ketersediaan', lm.status || 'NOT READY'],
        ['Input / Output Shape', JSON.stringify(lm.input_shape) + ' → ' + JSON.stringify(lm.output_shape)],
        ['Stage 5C CPU Mean', lm.stage5c_cpu_mean_ms != null ? fmt(lm.stage5c_cpu_mean_ms, 4) + ' ms' : 'N/A'],
        ['SHA-256 (.xml / .bin)', (lm.sha256_xml_matches ? 'Cocok' : 'Tidak') + ' / ' + (lm.sha256_bin_matches ? 'Cocok' : 'Tidak')],
        ['Catatan', lm.note || '—'],
      ]);
    } catch (_e) {}
  }

  async function runYoloComponentTest() {
    const btn = el('runYoloTest');
    const out = el('yoloTestOut');
    if (!btn || !out) return;
    btn.disabled = true;
    out.textContent = 'Menguji detektor YOLOv8 melalui mekanisme engine existing...';
    try {
      const d = await apiMutate('/api/lab/test/yolov8', 'POST', {});
      out.textContent = JSON.stringify(d, null, 2);
      showToast('Uji YOLOv8: ' + d.status);
      loadModelsOverview();
    } catch (e) {
      out.textContent = 'Gagal: ' + e.message;
    } finally {
      btn.disabled = false;
    }
  }
  if (el('runYoloTest')) el('runYoloTest').onclick = runYoloComponentTest;

  async function runDeepSortComponentTest() {
    const btn = el('runDeepSortTest');
    const out = el('deepsortTestOut');
    if (!btn || !out) return;
    btn.disabled = true;
    out.textContent = 'Menguji kontinuitas, oklusi (< max_age), dan expiry/re-entry tracker Deep SORT...';
    try {
      const d = await apiMutate('/api/lab/test/deepsort', 'POST', {});
      out.textContent = JSON.stringify(d, null, 2);
      showToast('Uji Deep SORT: ' + d.status);
    } catch (e) {
      out.textContent = 'Gagal: ' + e.message;
    } finally {
      btn.disabled = false;
    }
  }
  if (el('runDeepSortTest')) el('runDeepSortTest').onclick = runDeepSortComponentTest;

  async function runLandmarkComponentTest() {
    const btn = el('runLandmarkTest');
    const out = el('landmarkTestOut');
    if (!btn || !out) return;
    btn.disabled = true;
    out.textContent = 'Menjalankan inferensi facial landmark terisolasi (tensor sintetis [1,3,48,48])...';
    try {
      const d = await apiMutate('/api/lab/test/landmark', 'POST', {});
      out.textContent = JSON.stringify(d, null, 2);
      renderMetaGrid('m4LandmarkMeta', [
        ['Nama Model', d.model_name],
        ['Status Uji', d.status],
        ['Input / Output Shape', JSON.stringify(d.input_shape) + ' → ' + JSON.stringify(d.output_shape)],
        ['Validitas Numerik', d.numeric_valid ? 'Valid (Finite & [0..1])' : 'Belum / Tidak Valid'],
        ['Latency Mean / P95', d.latency_mean_ms != null ? fmt(d.latency_mean_ms, 4) + ' / ' + fmt(d.latency_p95_ms, 4) + ' ms' : 'N/A'],
        ['Backend', d.backend || d.reason || '—'],
      ]);
      showToast('Uji Facial Landmark: ' + d.status);
    } catch (e) {
      out.textContent = 'Gagal / Tidak siap: ' + e.message;
    } finally {
      btn.disabled = false;
    }
  }
  if (el('runLandmarkTest')) el('runLandmarkTest').onclick = runLandmarkComponentTest;

  function makePill(text, cls) {
    const s = document.createElement('span');
    s.className = 'pill ' + cls;
    s.textContent = text;
    return s;
  }

  async function loadValidationSummary() {
    try {
      const r = await fetch('/api/validation-summary', { signal: AbortSignal.timeout(5000) });
      if (!r.ok) return;
      const vs = await r.json();
      const grid = el('validationCards');
      if (!grid) return;
      grid.replaceChildren();
      for (const key of ['yolov8', 'deep_sort', 'arcface']) {
        const c = vs.components[key];
        if (!c) continue;
        const card = document.createElement('div');
        card.className = 'val-card';
        const h = document.createElement('h3');
        h.style.margin = '0 0 6px';
        h.textContent = c.label;
        card.append(h);
        const b = document.createElement('div');
        b.className = 'badges';
        b.append(
          makePill('MODEL VERIFIED: ' + (c.statuses.MODEL_VERIFIED ? 'YA' : 'BELUM'), c.statuses.MODEL_VERIFIED ? 'yes' : 'no'),
          makePill('LIVE TESTED: ' + (c.statuses.LIVE_TESTED ? 'YA' : 'BELUM'), c.statuses.LIVE_TESTED ? 'yes' : 'no'),
          makePill('INTEGRATED: ' + (c.statuses.INTEGRATED ? 'YA' : 'BELUM'), c.statuses.INTEGRATED ? 'yes' : 'no')
        );
        card.append(b);
        const meta = document.createElement('pre');
        meta.textContent = JSON.stringify({ backends: c.backends, metrics: c.metrics }, null, 2);
        card.append(meta);
        const ul = document.createElement('ul');
        for (const lim of c.limitations || []) {
          const li = document.createElement('li');
          li.textContent = lim;
          ul.append(li);
        }
        card.append(ul);
        grid.append(card);
      }
      if (el('hybridCandidate')) {
        el('hybridCandidate').textContent = JSON.stringify(vs.recommended_compute_candidate, null, 2);
      }
    } catch (_e) {}
  }

  function statusClass(statusText) {
    if (statusText === 'PASS') return 'yes';
    if (statusText.includes('PARTIAL')) return 'partial';
    if (statusText.includes('FAIL')) return 'no';
    return 'info';
  }

  function renderCamTable(tbodyId, items) {
    const tbody = el(tbodyId);
    if (!tbody) return;
    tbody.replaceChildren();
    if (!items || !items.length) {
      const tr = document.createElement('tr');
      const td = document.createElement('td');
      td.colSpan = 6;
      td.className = 'muted';
      td.textContent = 'Tidak ada baris pengujian untuk filter ini.';
      tr.append(td);
      tbody.append(tr);
      return;
    }
    for (const row of items) {
      const tr = document.createElement('tr');
      const tdId = document.createElement('td');
      tdId.innerHTML = '<strong>' + row.id + '</strong><br><small class="muted">' + row.date + '</small>';
      const tdTitle = document.createElement('td');
      tdTitle.innerHTML = row.title + '<br><small class="muted">' + row.config + '</small>';
      const tdStatus = document.createElement('td');
      tdStatus.append(makePill(row.status, statusClass(row.status)));
      const tdMetrics = document.createElement('td');
      tdMetrics.textContent = row.metrics;
      const tdLim = document.createElement('td');
      tdLim.textContent = row.limitation;
      const tdArt = document.createElement('td');
      tdArt.append(makePill(row.artifact_exists ? 'CSV Utuh' : 'Tidak Ada', row.artifact_exists ? 'yes' : 'no'));
      const smallName = document.createElement('div');
      smallName.className = 'muted';
      smallName.style.fontSize = '11px';
      smallName.style.marginTop = '4px';
      smallName.textContent = row.artifact;
      tdArt.append(smallName);
      tr.append(tdId, tdTitle, tdStatus, tdMetrics, tdLim, tdArt);
      tbody.append(tr);
    }
  }

  function filterCamItems(items) {
    if (camFilter === 'PASS') return items.filter((i) => i.status === 'PASS');
    if (camFilter === 'PARTIAL') return items.filter((i) => i.status.includes('PARTIAL'));
    return items;
  }

  document.querySelectorAll('[data-cam-filter]').forEach((btn) => {
    btn.addEventListener('click', () => {
      camFilter = btn.dataset.camFilter;
      if (dashboardCache) renderCamTable('dashCamBody', filterCamItems(dashboardCache.cam_history));
    });
  });

  async function loadDashboardSummary() {
    const loadBanner = el('dashLoading');
    if (loadBanner) loadBanner.style.display = 'block';
    try {
      const r = await fetch('/api/lab/dashboard-summary', { signal: AbortSignal.timeout(5000) });
      if (!r.ok) throw Error('HTTP ' + r.status);
      const d = await r.json();
      dashboardCache = d;

      const ls = d.local_store || {};
      const rd = d.readiness || {};
      if (el('kpiParticipants')) el('kpiParticipants').textContent = String(ls.participant_count ?? 0);
      if (el('kpiParticipantsSub')) {
        el('kpiParticipantsSub').textContent =
          (ls.active_participant_count ?? 0) + ' aktif · ' +
          (ls.participants_all_5_poses_passed ?? 0) + ' lolos 5 arah · SQLite lokal';
      }
      if (el('kpiSessions')) el('kpiSessions').textContent = (rd.cam_executed_count || 12) + ' / ' + (ls.kbm_session_count ?? 0);
      if (el('kpiSessionsSub')) {
        el('kpiSessionsSub').textContent = '12 sesi CAM fisik aktual · ' + (ls.kbm_session_count ?? 0) + ' sesi simulasi KBM';
      }
      if (el('kpiReadiness')) el('kpiReadiness').textContent = fmt(rd.weighted_percent, 2) + '%';
      if (el('kpiReadinessSub')) {
        el('kpiReadinessSub').textContent = rd.pass_count + ' PASS · ' + rd.partial_count + ' PARTIAL · ' + rd.not_implemented_count + ' Belum Ada';
      }
      if (el('camSummaryPill')) el('camSummaryPill').textContent = rd.cam_summary_note || '12/12 CAM Terlaksana';
      if (el('m5StoreStats')) {
        el('m5StoreStats').textContent = (ls.participant_count ?? 0) + ' Peserta · ' + (ls.kbm_session_count ?? 0) + ' Sesi';
      }

      renderCamTable('dashCamBody', filterCamItems(d.cam_history || []));
      renderCamTable('m7CamBody', d.cam_history || []);
    } catch (e) {
      showToast('Gagal memuat ringkasan dashboard: ' + e.message);
    } finally {
      if (loadBanner) loadBanner.style.display = 'none';
    }
  }

  // --- MENU 2: Participant Registration & 5-Pose Quality Check ---

  function setRegError(msg) {
    const box = el('regError');
    if (!box) return;
    box.style.display = msg ? 'block' : 'none';
    box.textContent = msg || '';
  }

  function resetRegForm() {
    editingParticipantId = null;
    if (el('regFormTitle')) el('regFormTitle').textContent = 'Tambah Peserta Pengujian Baru';
    if (el('regId')) {
      el('regId').value = '';
      el('regId').disabled = false;
    }
    if (el('regName')) el('regName').value = '';
    if (el('regClass')) el('regClass').value = 'Uji-Lab';
    if (el('regActive')) el('regActive').value = 'true';
    if (el('regCreatedAt')) el('regCreatedAt').value = 'Otomatis terisi saat simpan';
    if (el('regSaveBtn')) el('regSaveBtn').textContent = 'Simpan';
    setRegError('');
  }

  function startEditParticipant(p) {
    editingParticipantId = p.participant_id;
    selectedParticipantId = p.participant_id;
    if (el('regFormTitle')) el('regFormTitle').textContent = 'Edit Peserta: ' + p.participant_id;
    if (el('regId')) {
      el('regId').value = p.participant_id;
      el('regId').disabled = true;
    }
    if (el('regName')) el('regName').value = p.full_name;
    if (el('regClass')) el('regClass').value = p.test_class;
    if (el('regActive')) el('regActive').value = p.is_active ? 'true' : 'false';
    if (el('regCreatedAt')) el('regCreatedAt').value = p.created_at;
    if (el('regSaveBtn')) el('regSaveBtn').textContent = 'Simpan Perubahan';
    setRegError('');
    renderParticipantSelection();
  }

  function formatDt(isoStr) {
    if (!isoStr) return '—';
    try {
      const d = new Date(isoStr);
      if (Number.isNaN(d.getTime())) return isoStr;
      return d.toLocaleString('id-ID', {
        year: 'numeric',
        month: 'short',
        day: '2-digit',
        hour: '2-digit',
        minute: '2-digit',
        second: '2-digit',
      });
    } catch (_e) {
      return isoStr;
    }
  }

  let modalParticipantId = null;

  function closeDetailModal() {
    modalParticipantId = null;
    if (el('partDetailModal')) el('partDetailModal').classList.remove('open');
  }

  function openDetailModal(p) {
    if (!p) return;
    modalParticipantId = p.participant_id;
    const modal = el('partDetailModal');
    const metaGrid = el('modalMetaGrid');
    const poseBody = el('modalPoseBody');
    if (!modal || !metaGrid || !poseBody) return;

    if (el('modalParticipantTitle')) {
      el('modalParticipantTitle').textContent = 'Detail Peserta: ' + p.participant_id;
    }
    if (el('modalParticipantSub')) {
      el('modalParticipantSub').textContent = p.full_name + ' · Kelas ' + p.test_class;
    }

    metaGrid.replaceChildren();
    const fields = [
      ['ID Peserta Unik', p.participant_id],
      ['Nama Peserta', p.full_name],
      ['Kelas', p.test_class],
      ['Status Peserta', p.is_active ? 'Aktif' : 'Nonaktif'],
      ['Tanggal & Waktu Registrasi', formatDt(p.created_at)],
      ['Pembaruan Terakhir', formatDt(p.updated_at)],
      ['Progres Pemeriksaan Kualitas', p.poses_passed_count + '/5 Posisi Lulus'],
      ['Privasi & Sumber Data', 'SQLite Lokal (Tanpa Foto / Embedding / Track ID)'],
    ];
    for (const [k, v] of fields) {
      const item = document.createElement('div');
      item.className = 'modal-meta-item';
      const lbl = document.createElement('div');
      lbl.className = 'lbl';
      lbl.textContent = k;
      const val = document.createElement('div');
      val.className = 'val';
      if (k === 'Status Peserta') {
        val.append(makePill(v, p.is_active ? 'yes' : 'no'));
      } else {
        val.textContent = v;
      }
      item.append(lbl, val);
      metaGrid.append(item);
    }

    poseBody.replaceChildren();
    for (const def of POSE_DEFS) {
      const info = (p.quality_summary && p.quality_summary[def.key]) || {};
      const st = info.status || 'pending';
      const cls = st === 'passed' ? 'yes' : st === 'failed' ? 'no' : 'partial';
      const stTxt = st === 'passed' ? 'Lulus' : st === 'failed' ? 'Perlu Ulang' : 'Belum Diperiksa';
      const tr = document.createElement('tr');
      const tdPos = document.createElement('td');
      tdPos.textContent = def.title;
      const tdSt = document.createElement('td');
      tdSt.append(makePill(stTxt, cls));
      const tdMode = document.createElement('td');
      tdMode.textContent = info.checked_at ? 'Kualitas Otomatis + Posisi Manual' : 'Menunggu Pemeriksaan';
      const tdMet = document.createElement('td');
      tdMet.textContent = info.checked_at
        ? 'Wajah=' + (info.face_count ?? '—') + ', Conf=' + fmt(info.detection_confidence, 3) + ', Tajam=' + fmt(info.laplacian_variance, 1) + ', Cahaya=' + fmt(info.brightness_mean, 1)
        : 'Belum ada metrik';
      tr.append(tdPos, tdSt, tdMode, tdMet);
      poseBody.append(tr);
    }

    modal.classList.add('open');
  }

  if (el('modalCloseBtn')) el('modalCloseBtn').onclick = closeDetailModal;
  if (el('modalCloseTopBtn')) el('modalCloseTopBtn').onclick = closeDetailModal;
  if (el('partDetailModal')) {
    el('partDetailModal').addEventListener('click', (ev) => {
      if (ev.target === el('partDetailModal')) closeDetailModal();
    });
  }
  document.addEventListener('keydown', (ev) => {
    if (ev.key === 'Escape' && modalParticipantId) closeDetailModal();
  });
  if (el('modalEditBtn')) {
    el('modalEditBtn').onclick = () => {
      const p = participantsCache.find((x) => x.participant_id === modalParticipantId);
      closeDetailModal();
      if (p) startEditParticipant(p);
    };
  }
  if (el('modalCheckBtn')) {
    el('modalCheckBtn').onclick = () => {
      const p = participantsCache.find((x) => x.participant_id === modalParticipantId);
      closeDetailModal();
      if (p) selectParticipantForQuality(p, true);
    };
  }

  function highlightParticipantRows() {
    const tbody = el('partTableBody');
    if (!tbody) return;
    tbody.querySelectorAll('tr').forEach((tr) => {
      tr.classList.toggle('row-selected', tr.dataset.pid === selectedParticipantId);
    });
  }

  function selectParticipantForQuality(p, shouldScroll = false) {
    if (!p) return;
    selectedParticipantId = p.participant_id;
    renderParticipantSelection();
    highlightParticipantRows();
    showToast('Peserta dipilih untuk Cek Kualitas: ' + p.participant_id + ' (' + p.full_name + ')');
    if (shouldScroll && el('regQualityPanel')) {
      el('regQualityPanel').scrollIntoView({ behavior: 'auto', block: 'nearest' });
    }
  }

  function renderParticipantSelection() {
    const p = participantsCache.find((x) => x.participant_id === selectedParticipantId) || null;
    if (el('m2SelectedIdBadge')) {
      el('m2SelectedIdBadge').textContent = p ? p.participant_id : 'Belum dipilih';
    }
    if (el('m2SelectedSub')) {
      el('m2SelectedSub').textContent = p ? p.full_name + ' · ' + p.poses_passed_count + '/5 posisi lulus' : 'Pilih peserta di tabel bawah';
    }
    if (el('partSelectedText')) {
      el('partSelectedText').textContent = p
        ? 'Terpilih: ' + p.participant_id + ' — ' + p.full_name + ' (Kelas ' + p.test_class + ' · ' + p.poses_passed_count + '/5 lulus)'
        : 'Belum ada peserta dipilih untuk pemeriksaan kualitas.';
    }
    if (el('stripDetailBtn')) {
      el('stripDetailBtn').disabled = !p;
      el('stripDetailBtn').onclick = () => p && openDetailModal(p);
    }
    if (el('stripCheckBtn')) {
      el('stripCheckBtn').disabled = !p;
      el('stripCheckBtn').onclick = () => p && selectParticipantForQuality(p, true);
    }
    if (el('regTargetTitle')) {
      el('regTargetTitle').textContent = p
        ? 'Peserta Aktif: ' + p.participant_id + ' — ' + p.full_name
        : 'Belum ada peserta aktif dipilih';
    }
    if (el('regTargetSub')) {
      el('regTargetSub').textContent = p
        ? 'Kelas: ' + p.test_class + ' · Status: ' + (p.is_active ? 'Aktif' : 'Nonaktif') + ' · Progres 5 Posisi: ' + p.poses_passed_count + '/5 lulus (kamera tetap manual)'
        : 'Klik tombol Cek Kualitas pada baris peserta di tabel untuk memilih subjek pemeriksaan.';
    }
    if (el('poseChecklistWarn')) {
      el('poseChecklistWarn').style.display = p ? 'none' : 'block';
    }
    highlightParticipantRows();
    renderPoseCards(p);
    refreshSelectedEmbeddingStatus(p ? p.participant_id : null);
  }

  async function refreshSelectedEmbeddingStatus(pid) {
    const badge = el('regEmbBadge');
    const btn = el('enrollFaceBtn');
    if (btn) btn.disabled = !pid;
    if (!badge) return;
    if (!pid) {
      badge.textContent = 'Embedding: Belum dipilih';
      badge.className = 'pill partial';
      return;
    }
    try {
      const r = await fetch('/api/lab/participants/' + encodeURIComponent(pid) + '/embedding-status', {
        signal: AbortSignal.timeout(4000),
      });
      if (!r.ok) return;
      const d = await r.json();
      if (d.enrolled) {
        badge.textContent = 'Embedding: Terdaftar (' + d.sample_count + ' sampel)';
        badge.className = 'pill yes';
      } else {
        badge.textContent = 'Embedding: Belum terdaftar';
        badge.className = 'pill partial';
      }
    } catch (_e) {}
  }

  if (el('enrollFaceBtn')) {
    el('enrollFaceBtn').onclick = async () => {
      if (!selectedParticipantId) return;
      const btn = el('enrollFaceBtn');
      btn.disabled = true;
      try {
        const res = await apiMutate(
          '/api/lab/participants/' + encodeURIComponent(selectedParticipantId) + '/enroll-face',
          'POST',
          {}
        );
        showToast(
          'Wajah ' + res.participant_id + ' didaftarkan (' + res.sample_count + ' sampel · norma ' + res.norm + ')'
        );
        await refreshSelectedEmbeddingStatus(selectedParticipantId);
        await pollOnce();
      } catch (e) {
        setGlobalError(e.message);
        showToast('Gagal daftar embedding: ' + e.message);
      } finally {
        btn.disabled = !selectedParticipantId;
      }
    };
  }

  function renderPoseCards(participant) {
    const grid = el('poseCardsGrid');
    if (!grid) return;
    grid.replaceChildren();
    if (!participant) return;

    for (const def of POSE_DEFS) {
      const info = (participant.quality_summary && participant.quality_summary[def.key]) || {};
      const st = info.status || 'pending';
      const pillCls = st === 'passed' ? 'yes' : st === 'failed' ? 'no' : 'partial';
      const pillLabel = st === 'passed' ? 'Lulus' : st === 'failed' ? 'Gagal / Ulangi' : 'Belum Diperiksa';

      const card = document.createElement('div');
      card.className = 'pose-card';
      card.dataset.pose = def.key;

      const head = document.createElement('div');
      head.className = 'pose-head';
      const title = document.createElement('strong');
      title.textContent = def.title;
      head.append(title, makePill(pillLabel, pillCls));

      const guide = document.createElement('div');
      guide.className = 'muted';
      guide.style.fontSize = '12px';
      guide.textContent = def.guide + ' · Otomatis: kualitas YOLOv8 | Manual: konfirmasi posisi kepala.';

      const metrics = document.createElement('div');
      metrics.className = 'pose-metrics';
      if (info.checked_at) {
        const modeTxt = info.verification_mode === 'auto_quality_plus_manual_pose' ? 'Otomatis+Manual' : (info.verification_mode || '—');
        metrics.textContent =
          'Wajah: ' + (info.face_count ?? '—') +
          ' · Conf: ' + fmt(info.detection_confidence, 3) +
          ' · Ketajaman: ' + fmt(info.laplacian_variance, 1) +
          ' · Cahaya: ' + fmt(info.brightness_mean, 1) +
          ' · Verifikasi: ' + modeTxt +
          ' · Catatan: ' + (info.reason || '—');
      } else {
        metrics.textContent = 'Belum ada hasil pemeriksaan tersimpan untuk posisi ini.';
      }

      const inlineWarn = document.createElement('div');
      inlineWarn.className = 'pose-inline-warn';
      inlineWarn.textContent = 'Centang "Posisi sesuai (konfirmasi manual)" terlebih dahulu sebelum menyimpan hasil pemeriksaan posisi ini.';

      const actions = document.createElement('div');
      actions.className = 'controls';
      actions.style.margin = '8px 0 0';

      const chkLabel = document.createElement('label');
      chkLabel.className = 'inline';
      const chk = document.createElement('input');
      chk.type = 'checkbox';
      chk.checked = false;
      chk.style.width = 'auto';
      chk.onchange = () => {
        if (chk.checked) inlineWarn.style.display = 'none';
      };
      chkLabel.append(chk, document.createTextNode('Posisi sesuai (konfirmasi manual)'));

      const btnCheck = document.createElement('button');
      btnCheck.type = 'button';
      btnCheck.className = 'primary btn-sm';
      btnCheck.textContent = st === 'pending' ? 'Periksa & Simpan' : 'Periksa Ulang';
      btnCheck.onclick = () => {
        if (!chk.checked) {
          inlineWarn.style.display = 'block';
          showToast('Centang konfirmasi manual posisi "' + def.title + '" terlebih dahulu');
          return;
        }
        inlineWarn.style.display = 'none';
        runPoseQualityCheck(participant.participant_id, def.key, true, false);
      };

      const btnReset = document.createElement('button');
      btnReset.type = 'button';
      btnReset.className = 'btn-sm';
      btnReset.textContent = 'Ulangi / Reset';
      btnReset.disabled = st === 'pending';
      btnReset.onclick = () => runPoseQualityCheck(participant.participant_id, def.key, false, true);

      actions.append(chkLabel, btnCheck, btnReset);
      card.append(head, guide, metrics, inlineWarn, actions);
      grid.append(card);
    }
  }

  async function runPoseQualityCheck(participantId, poseKey, manualConfirmed, reset) {
    try {
      const data = await apiMutate('/api/lab/participants/' + encodeURIComponent(participantId) + '/quality-check', 'POST', {
        pose: poseKey,
        manual_pose_confirmed: manualConfirmed,
        reset,
      });
      showToast(reset ? 'Pemeriksaan posisi direset' : 'Posisi ' + poseKey + ': ' + (data.check.passed ? 'LULUS' : 'PERLU ULANG'));
      await loadParticipants();
      await loadDashboardSummary();
    } catch (e) {
      showToast('Gagal memeriksa kualitas: ' + e.message);
    }
  }

  async function loadParticipants() {
    try {
      const params = new URLSearchParams({
        q: el('partSearch')?.value || '',
        test_class: el('partClassFilter')?.value || 'ALL',
        status: el('partStatusFilter')?.value || 'all',
      });
      const r = await fetch('/api/lab/participants?' + params.toString(), { signal: AbortSignal.timeout(5000) });
      if (!r.ok) throw Error('HTTP ' + r.status);
      const data = await r.json();
      participantsCache = data.items || [];
      const cnt = data.counts || {};

      if (el('m2TotalCount')) el('m2TotalCount').textContent = String(cnt.total ?? 0);
      if (el('m2ActiveCount')) el('m2ActiveCount').textContent = String(cnt.active ?? 0);
      const fiveCount = participantsCache.filter((x) => x.all_poses_passed).length;
      if (el('m2FivePoseCount')) el('m2FivePoseCount').textContent = String(fiveCount);

      // Update class filter dropdown while keeping current choice
      const clsSel = el('partClassFilter');
      if (clsSel) {
        const prev = clsSel.value || 'ALL';
        clsSel.replaceChildren();
        const optAll = document.createElement('option');
        optAll.value = 'ALL';
        optAll.textContent = 'Semua Kelas';
        clsSel.append(optAll);
        for (const c of data.classes || []) {
          const opt = document.createElement('option');
          opt.value = c;
          opt.textContent = c;
          clsSel.append(opt);
        }
        clsSel.value = Array.from(clsSel.options).some((o) => o.value === prev) ? prev : 'ALL';
      }

      const tbody = el('partTableBody');
      const emptyBox = el('partEmpty');
      if (tbody) tbody.replaceChildren();
      if (!participantsCache.length) {
        if (emptyBox) emptyBox.style.display = 'block';
      } else {
        if (emptyBox) emptyBox.style.display = 'none';
        if (!selectedParticipantId || !participantsCache.some((x) => x.participant_id === selectedParticipantId)) {
          selectedParticipantId = participantsCache[0].participant_id;
        }
        for (const p of participantsCache) {
          const tr = document.createElement('tr');
          tr.dataset.pid = p.participant_id;
          if (p.participant_id === selectedParticipantId) tr.classList.add('row-selected');
          const tdId = document.createElement('td');
          tdId.innerHTML = '<strong>' + p.participant_id + '</strong><br><small class="muted">' + p.test_class + '</small>';
          const tdName = document.createElement('td');
          tdName.textContent = p.full_name;
          const tdStat = document.createElement('td');
          tdStat.append(makePill(p.is_active ? 'Aktif' : 'Nonaktif', p.is_active ? 'yes' : 'no'));
          const tdPose = document.createElement('td');
          tdPose.append(makePill(p.poses_passed_count + '/5', p.all_poses_passed ? 'yes' : 'partial'));

          const tdAct = document.createElement('td');
          const actWrap = document.createElement('div');
          actWrap.style.display = 'flex';
          actWrap.style.flexWrap = 'wrap';
          actWrap.style.gap = '4px';

          const bDetail = document.createElement('button');
          bDetail.type = 'button';
          bDetail.className = 'btn-sm';
          bDetail.textContent = 'Detail';
          bDetail.onclick = () => openDetailModal(p);

          const bCheck = document.createElement('button');
          bCheck.type = 'button';
          bCheck.className = 'btn-sm primary';
          bCheck.textContent = 'Cek Kualitas';
          bCheck.onclick = () => selectParticipantForQuality(p, true);

          const bEdit = document.createElement('button');
          bEdit.type = 'button';
          bEdit.className = 'btn-sm';
          bEdit.textContent = 'Edit';
          bEdit.onclick = () => startEditParticipant(p);

          const bToggle = document.createElement('button');
          bToggle.type = 'button';
          bToggle.className = 'btn-sm';
          bToggle.textContent = p.is_active ? 'Nonaktifkan' : 'Aktifkan';
          bToggle.onclick = async () => {
            try {
              await apiMutate('/api/lab/participants/' + encodeURIComponent(p.participant_id) + '/status', 'PATCH', {
                is_active: !p.is_active,
              });
              showToast('Status ' + p.participant_id + ' diperbarui');
              await loadParticipants();
              await loadDashboardSummary();
            } catch (e) {
              showToast('Gagal ubah status: ' + e.message);
            }
          };

          const bDel = document.createElement('button');
          bDel.type = 'button';
          bDel.className = 'danger btn-sm';
          bDel.textContent = 'Hapus';
          bDel.onclick = () => {
            pendingDeleteId = p.participant_id;
            if (el('partDeleteText')) {
              el('partDeleteText').textContent = 'Konfirmasi hapus peserta "' + p.participant_id + ' — ' + p.full_name + '" dari SQLite lokal?';
            }
            if (el('partDeleteConfirm')) el('partDeleteConfirm').style.display = 'flex';
          };

          actWrap.append(bDetail, bCheck, bEdit, bToggle, bDel);
          tdAct.append(actWrap);
          tr.append(tdId, tdName, tdStat, tdPose, tdAct);
          tbody.append(tr);
        }
      }
      renderParticipantSelection();
    } catch (e) {
      setRegError('Gagal memuat daftar peserta: ' + e.message);
    }
  }

  if (el('regForm')) {
    el('regForm').onsubmit = async (ev) => {
      ev.preventDefault();
      setRegError('');
      const pid = (el('regId')?.value || '').trim();
      const name = (el('regName')?.value || '').trim();
      const cls = (el('regClass')?.value || '').trim();
      const active = (el('regActive')?.value || 'true') === 'true';
      if (!pid || !name || !cls) {
        setRegError('ID peserta, Nama peserta, dan Kelas wajib diisi.');
        return;
      }
      try {
        if (editingParticipantId) {
          await apiMutate('/api/lab/participants/' + encodeURIComponent(editingParticipantId), 'PUT', {
            full_name: name,
            test_class: cls,
            is_active: active,
          });
          showToast('Peserta ' + editingParticipantId + ' diperbarui');
          selectedParticipantId = editingParticipantId;
        } else {
          const res = await apiMutate('/api/lab/participants', 'POST', {
            participant_id: pid,
            full_name: name,
            test_class: cls,
            is_active: active,
          });
          selectedParticipantId = res.participant.participant_id;
          showToast('Peserta ' + selectedParticipantId + ' tersimpan di SQLite lokal');
        }
        resetRegForm();
        await loadParticipants();
        await loadDashboardSummary();
      } catch (e) {
        setRegError(e.message);
      }
    };
  }
  if (el('regCancelBtn')) el('regCancelBtn').onclick = resetRegForm;
  if (el('regNewBtn')) el('regNewBtn').onclick = resetRegForm;
  if (el('partSearch')) el('partSearch').oninput = loadParticipants;
  if (el('partClassFilter')) el('partClassFilter').onchange = loadParticipants;
  if (el('partStatusFilter')) el('partStatusFilter').onchange = loadParticipants;
  if (el('partCancelDeleteBtn')) {
    el('partCancelDeleteBtn').onclick = () => {
      pendingDeleteId = null;
      if (el('partDeleteConfirm')) el('partDeleteConfirm').style.display = 'none';
    };
  }
  if (el('partConfirmDeleteBtn')) {
    el('partConfirmDeleteBtn').onclick = async () => {
      if (!pendingDeleteId) return;
      const targetId = pendingDeleteId;
      try {
        await apiMutate('/api/lab/participants/' + encodeURIComponent(targetId), 'DELETE');
        if (editingParticipantId === targetId) resetRegForm();
        if (selectedParticipantId === targetId) selectedParticipantId = null;
        pendingDeleteId = null;
        if (el('partDeleteConfirm')) el('partDeleteConfirm').style.display = 'none';
        showToast('Peserta ' + targetId + ' dihapus');
        await loadParticipants();
        await loadDashboardSummary();
      } catch (e) {
        showToast('Gagal menghapus: ' + e.message);
      }
    };
  }

  function drawLineChart(canvasId, seriesList, unitLabel) {
    const c = el(canvasId);
    if (!c) return;
    const g = c.getContext('2d');
    const w = c.clientWidth || 420;
    const h = 190;
    if (c.width !== w || c.height !== h) {
      c.width = w;
      c.height = h;
    }
    g.clearRect(0, 0, w, h);

    const validValues = [];
    for (const s of seriesList) {
      for (const v of s.values) {
        if (typeof v === 'number' && Number.isFinite(v)) validValues.push(v);
      }
    }
    if (!validValues.length) {
      g.fillStyle = '#93a6bf';
      g.font = '12px system-ui';
      g.fillText('Belum ada data seri untuk grafik ini.', 16, h / 2);
      return;
    }

    const padL = 44;
    const padR = 14;
    const padT = 26;
    const padB = 22;
    const minV = Math.min(0, ...validValues);
    const maxV = Math.max(1, ...validValues) * 1.1;
    const plotW = w - padL - padR;
    const plotH = h - padT - padB;

    g.strokeStyle = '#1f314b';
    g.lineWidth = 1;
    g.fillStyle = '#93a6bf';
    g.font = '11px system-ui';
    for (let k = 0; k <= 4; k++) {
      const y = padT + (plotH * k) / 4;
      const val = maxV - ((maxV - minV) * k) / 4;
      g.beginPath();
      g.moveTo(padL, y);
      g.lineTo(w - padR, y);
      g.stroke();
      g.fillText(val.toFixed(1), 4, y + 3);
    }

    let lx = padL;
    for (const s of seriesList) {
      g.fillStyle = s.color;
      g.fillRect(lx, 8, 10, 10);
      g.fillStyle = '#e6edf7';
      g.fillText(s.label, lx + 14, 17);
      lx += 14 + g.measureText(s.label).width + 14;
    }

    for (const s of seriesList) {
      g.strokeStyle = s.color;
      g.lineWidth = 2;
      g.beginPath();
      let started = false;
      const n = s.values.length;
      for (let i = 0; i < n; i++) {
        const v = s.values[i];
        if (typeof v !== 'number' || !Number.isFinite(v)) {
          started = false;
          continue;
        }
        const x = padL + (n > 1 ? (i / (n - 1)) * plotW : plotW / 2);
        const y = padT + ((maxV - v) / (maxV - minV || 1)) * plotH;
        if (!started) {
          g.moveTo(x, y);
          started = true;
        } else {
          g.lineTo(x, y);
        }
      }
      g.stroke();
    }

    g.fillStyle = '#93a6bf';
    g.fillText(unitLabel + ' (' + seriesList[0].values.length + ' sampel)', padL, h - 6);
  }

  async function loadTelemetryCharts() {
    try {
      const r = await fetch('/api/lab/telemetry-series?limit=60', { signal: AbortSignal.timeout(5000) });
      if (!r.ok) return;
      const data = await r.json();
      const emptyBox = el('chartsEmpty');
      const gridBox = el('chartsGrid');
      const m3Empty = el('m3ChartsEmpty');
      const m3Grid = el('m3ChartsGrid');
      if (!data.count || data.empty) {
        if (emptyBox) emptyBox.style.display = 'block';
        if (gridBox) gridBox.style.display = 'none';
        if (m3Empty) m3Empty.style.display = 'block';
        if (m3Grid) m3Grid.style.display = 'none';
        return;
      }
      if (emptyBox) emptyBox.style.display = 'none';
      if (gridBox) gridBox.style.display = 'grid';
      if (m3Empty) m3Empty.style.display = 'none';
      if (m3Grid) m3Grid.style.display = 'grid';

      const pts = data.points || [];
      if (activeMenu === 'menu-1') {
        drawLineChart('chartFps', [{ label: 'Preview FPS Sesaat', color: '#47d7ac', values: pts.map((p) => p.preview_fps) }], 'FPS');
        drawLineChart(
          'chartLatency',
          [
            { label: 'Deteksi (ms)', color: '#5aa9ff', values: pts.map((p) => p.detection_ms) },
            { label: 'Tracking (ms)', color: '#f4b860', values: pts.map((p) => p.tracking_ms) },
          ],
          'Latensi (ms)'
        );
        drawLineChart(
          'chartResource',
          [
            { label: 'CPU Proses (%)', color: '#f47174', values: pts.map((p) => p.process_cpu_percent) },
            { label: 'RAM (MiB)', color: '#47d7ac', values: pts.map((p) => p.rss_mb) },
          ],
          'Resource'
        );
      }
      if (activeMenu === 'menu-3') {
        drawLineChart('m3ChartPrevFps', [{ label: 'Preview FPS', color: '#47d7ac', values: pts.map((p) => p.preview_fps) }], 'FPS');
        drawLineChart('m3ChartAiFps', [{ label: 'AI FPS', color: '#5aa9ff', values: pts.map((p) => p.ai_fps) }], 'AI FPS');
        drawLineChart('m3ChartDetLat', [{ label: 'Detection (ms)', color: '#5aa9ff', values: pts.map((p) => p.detection_ms) }], 'ms');
        drawLineChart('m3ChartTrkLat', [{ label: 'Tracking (ms)', color: '#f4b860', values: pts.map((p) => p.tracking_ms) }], 'ms');
        drawLineChart('m3ChartCpu', [{ label: 'CPU (%)', color: '#f47174', values: pts.map((p) => p.process_cpu_percent) }], '%');
        drawLineChart('m3ChartRam', [{ label: 'RAM (MiB)', color: '#47d7ac', values: pts.map((p) => p.rss_mb) }], 'MiB');
      }
    } catch (_e) {}
  }

  if (el('refreshCharts')) el('refreshCharts').onclick = loadTelemetryCharts;
  if (el('refreshDashboard')) {
    el('refreshDashboard').onclick = () => {
      loadDashboardSummary();
      loadTelemetryCharts();
      if (activeMenu === 'menu-2') loadParticipants();
      showToast('Data dashboard diperbarui');
    };
  }

  function updateHeaderChip(id, text, cls) {
    const c = el(id);
    if (!c) return;
    c.className = 'chip ' + cls;
    c.innerHTML = '<span class="dot"></span>' + text;
  }

  function renderObservationRows(obs) {
    const tbody = el('liveDetectionsBody');
    if (!tbody) return;
    tbody.replaceChildren();
    if (!obs || (!obs.faces?.length && !obs.tracks?.length)) {
      const tr = document.createElement('tr');
      const td = document.createElement('td');
      td.colSpan = 4;
      td.className = 'muted';
      td.textContent = 'Tidak ada deteksi wajah/track aktif saat ini.';
      tr.append(td);
      tbody.append(tr);
      return;
    }
    const maxLen = Math.max(obs.faces?.length || 0, obs.tracks?.length || 0);
    for (let i = 0; i < maxLen; i++) {
      const f = obs.faces?.[i];
      const t = obs.tracks?.[i];
      const tr = document.createElement('tr');
      const idLbl = t && t.identity_label ? t.identity_label : null;
      const simVal = t && typeof t.similarity === 'number' ? t.similarity.toFixed(2) : null;
      const trkText = t
        ? (idLbl ? '#' + t.track_id + ' · ' + idLbl + (simVal ? ' (' + simVal + ')' : '') : '#' + t.track_id)
        : '—';
      const confNum = f ? (typeof f.detection_confidence === 'number' ? f.detection_confidence : f.confidence) : null;
      const boxArr = (f && (f.box || f.bbox)) || (t && (t.box || t.bbox)) || null;

      const tdTrk = document.createElement('td');
      tdTrk.textContent = trkText;
      const tdConf = document.createElement('td');
      tdConf.textContent = typeof confNum === 'number' ? confNum.toFixed(4) : '—';
      const tdBox = document.createElement('td');
      tdBox.textContent = boxArr ? boxArr.map((x) => Math.round(x)).join(', ') : '—';
      const tdMode = document.createElement('td');
      tdMode.textContent = obs.mode || 'lab_active';
      tr.append(tdTrk, tdConf, tdBox, tdMode);
      tbody.append(tr);
    }
  }

  function updateMenu2LiveQuality(s) {
    const badge = el('regCamBadge');
    if (badge) {
      badge.textContent = s.state + ' · ' + s.mode;
      badge.className = 'pill ' + (s.state === 'running' && s.mode === 'lab_active' ? 'yes' : 'partial');
    }
    const obs = s.observation;
    const faces = obs?.faces || [];
    const qf = obs?.quality?.faces?.[0];
    if (el('qLiveFace')) {
      el('qLiveFace').textContent = s.state === 'running' && s.mode === 'lab_active' ? (faces.length === 1 ? '1 Wajah (Valid)' : faces.length + ' Wajah') : '—';
    }
    if (el('qLiveConf')) el('qLiveConf').textContent = qf ? fmt(qf.detection_confidence, 3) : '—';
    if (el('qLiveSharp')) el('qLiveSharp').textContent = qf ? fmt(qf.laplacian_variance, 1) : '—';
    if (el('qLiveBright')) el('qLiveBright').textContent = qf ? fmt(qf.brightness_mean, 1) : '—';
  }

  async function pollOnce() {
    try {
      const r = await fetch('/api/status', { signal: AbortSignal.timeout(5000) });
      if (!r.ok) throw Error('Status HTTP ' + r.status);
      const s = await r.json();
      const m = s.latest || {};
      const d = s.detector_details || {};
      const mods = s.models || {};
      if (renderTimestamps.length && performance.now() - renderTimestamps[renderTimestamps.length - 1] > 2000) {
        resetBrowserFps();
      }

      // Consistent Model Status derived directly from /api/status s.models + state + mode
      const yoloOk = String(mods.yolov8 || '').startsWith('READY');
      const dsOk = String(mods.deep_sort || '').startsWith('READY');
      const pipelineActive = s.state === 'running' && s.mode === 'lab_active';
      const pipelineMon = s.state === 'running' && s.mode === 'monitoring';
      const modelHeadline = !(yoloOk && dsOk)
        ? 'Periksa Status Model'
        : pipelineActive
          ? 'YOLOv8 + Deep SORT Aktif (Pipeline)'
          : pipelineMon
            ? 'Monitoring (AI Off · Model Siap)'
            : 'Model Siap (Idle · Kamera Stopped)';

      updateHeaderChip('hdrServer', 'Server 8765: Online', 'ok');
      const camCls = s.state === 'running' ? 'ok' : s.state === 'stopped' ? 'warn' : 'info';
      updateHeaderChip('hdrCamera', 'Kamera: ' + s.state, camCls);
      updateHeaderChip('hdrMode', 'Mode: ' + (s.mode === 'lab_active' ? 'Lab Aktif' : 'Monitoring'), s.mode === 'lab_active' ? 'info' : 'warn');
      updateHeaderChip(
        'hdrBackend',
        'Backend: ' + (d.actual_backend || 'onnxruntime_cpu') + (d.fallback_active ? ' (FALLBACK)' : ''),
        d.fallback_active ? 'danger' : 'ok'
      );
      updateHeaderChip(
        'hdrModels',
        'YOLOv8/Deep SORT: ' + (pipelineActive ? 'Aktif' : yoloOk && dsOk ? 'Siap' : 'Error') + ' · ArcFace: Terisolasi (Non-Pipeline)',
        yoloOk && dsOk ? 'ok' : 'danger'
      );

      const resText = m.frame_width
        ? m.frame_width + ' × ' + m.frame_height
        : s.camera?.reported_width
          ? Math.round(s.camera.reported_width) + ' × ' + Math.round(s.camera.reported_height)
          : '1920 × 1080';
      if (el('kpiServer')) el('kpiServer').textContent = 'ONLINE';
      if (el('kpiServerSub')) el('kpiServerSub').textContent = '127.0.0.1:8765 · Tunggal';
      if (el('kpiCamera')) el('kpiCamera').textContent = String(s.state || '—').toUpperCase();
      if (el('kpiCameraSub')) el('kpiCameraSub').textContent = 'Resolusi: ' + resText + ' · Mode: ' + s.mode;
      if (el('kpiPreviewFps')) el('kpiPreviewFps').textContent = fmt(s.session_throughput_fps) + ' FPS';
      if (el('kpiPreviewFpsSub')) el('kpiPreviewFpsSub').textContent = 'Browser: ' + fmt(browserPreviewFps) + ' FPS · P95: ' + fmt(s.processing_p95_ms) + ' ms';
      if (el('kpiAiFps')) el('kpiAiFps').textContent = fmt(s.ai_throughput_fps) + ' FPS';
      if (el('kpiAiFpsSub')) {
        el('kpiAiFpsSub').textContent =
          'Total AI: ' + (s.ai_processed_frames ?? 0) + ' · Wajah: ' + (s.observation ? s.observation.faces.length : 0) + ' · Track: ' + (s.observation ? s.observation.tracks.length : 0);
      }
      if (el('kpiLatency')) {
        el('kpiLatency').textContent = fmt(m.detection_ms) + ' / ' + (typeof m.tracking_ms === 'number' && s.mode === 'lab_active' ? fmt(m.tracking_ms, 2) : '—') + ' ms';
      }
      if (el('kpiLatencySub')) el('kpiLatencySub').textContent = 'Deteksi / Tracking terakhir';
      if (el('kpiResource')) el('kpiResource').textContent = fmt(m.process_cpu_percent) + '% / ' + fmt(m.rss_mb) + ' MiB';
      if (el('kpiResourceSub')) el('kpiResourceSub').textContent = 'CPU Proses / RAM RSS · Backend: ' + (d.actual_backend || 'onnxruntime_cpu');
      if (el('kpiModels')) el('kpiModels').textContent = modelHeadline;
      if (el('kpiModelsSub')) el('kpiModelsSub').textContent = 'ArcFace Pipeline: ' + (mods.arcface || 'Terisolasi Subproses');

      // Menu 3 status, preview strip, and 12 real-time performance cards
      const fbText = d.fallback_active ? 'FALLBACK (' + (d.fallback_reason || 'aktif') + ')' : 'Tidak';
      const errCount = (s.error ? 1 : 0) + (Array.isArray(s.events) ? s.events.filter((ev) => /error|failed|gagal/i.test(String(ev.message || ''))).length : 0);
      const faceLen = s.observation ? s.observation.faces.length : 0;
      const trackLen = s.observation ? s.observation.tracks.length : 0;

      if (el('m3CamStatusPill')) {
        el('m3CamStatusPill').textContent = 'Kamera: ' + s.state;
        el('m3CamStatusPill').className = 'pill ' + (s.state === 'running' ? 'yes' : 'partial');
      }
      if (el('m3ModelsStatusPill')) {
        el('m3ModelsStatusPill').textContent = 'Model AI: ' + modelHeadline;
        el('m3ModelsStatusPill').className = 'pill ' + (yoloOk && dsOk ? 'yes' : 'no');
      }
      if (el('m3FaceCount')) el('m3FaceCount').textContent = s.state === 'running' && s.mode === 'lab_active' ? String(faceLen) : '0';
      if (el('m3TrackCount')) el('m3TrackCount').textContent = s.state === 'running' && s.mode === 'lab_active' ? String(trackLen) : '0';
      if (el('m3TrackingStatus')) {
        const matched = (s.observation?.tracks || [])
          .filter((t) => t.identity_label)
          .map((t) => t.identity_label + (typeof t.similarity === 'number' ? ' (' + t.similarity.toFixed(2) + ')' : ''));
        if (pipelineActive && matched.length) {
          el('m3TrackingStatus').textContent = matched.join(', ');
        } else {
          el('m3TrackingStatus').textContent = pipelineActive ? 'Aktif (spatial_temporal)' : pipelineMon ? 'Monitoring (AI Off)' : 'Idle';
        }
      }
      if (el('m3ResActual')) el('m3ResActual').textContent = resText;
      if (el('m3ModeActive')) el('m3ModeActive').textContent = s.mode;

      if (el('m3KpiPrevFps')) el('m3KpiPrevFps').textContent = s.session_throughput_fps != null ? fmt(s.session_throughput_fps) + ' / ' + fmt(browserPreviewFps) : 'N/A';
      if (el('m3KpiAiFps')) el('m3KpiAiFps').textContent = s.ai_throughput_fps != null ? fmt(s.ai_throughput_fps) : 'N/A';
      if (el('m3KpiDetLat')) el('m3KpiDetLat').textContent = m.detection_ms ? fmt(m.detection_ms) + ' ms' : 'N/A';
      if (el('m3KpiTrkLat')) el('m3KpiTrkLat').textContent = typeof m.tracking_ms === 'number' && s.mode === 'lab_active' ? fmt(m.tracking_ms, 2) + ' ms' : 'N/A';
      if (el('m3KpiProcLat')) el('m3KpiProcLat').textContent = typeof m.processing_ms === 'number' ? fmt(m.processing_ms, 2) + ' ms' : 'N/A';
      if (el('m3KpiCpu')) el('m3KpiCpu').textContent = typeof m.process_cpu_percent === 'number' ? fmt(m.process_cpu_percent) + '%' : 'N/A';
      if (el('m3KpiRam')) el('m3KpiRam').textContent = typeof m.rss_mb === 'number' ? fmt(m.rss_mb) + ' MiB' : 'N/A';
      if (el('m3KpiGpu')) el('m3KpiGpu').textContent = 'N/A';
      if (el('m3KpiProcTotal')) el('m3KpiProcTotal').textContent = typeof s.processed_frames === 'number' ? String(s.processed_frames) : '0';
      if (el('m3KpiAiTotal')) el('m3KpiAiTotal').textContent = typeof s.ai_processed_frames === 'number' ? String(s.ai_processed_frames) : '0';
      if (el('m3KpiErrors')) el('m3KpiErrors').textContent = String(errCount);
      if (el('m3KpiFallback')) el('m3KpiFallback').textContent = fbText;
      const items = {
        'State': s.state,
        'Mode': s.mode,
        'Backend aktual': d.actual_backend || '—',
        'Perangkat / Presisi': d.execution_device ? d.execution_device + ' / ' + (d.actual_precision || '—') : '—',
        'Status fallback': d.actual_backend ? fbText : '—',
        'Preview backend (FPS)': fmt(s.session_throughput_fps),
        'Preview browser (FPS)': fmt(browserPreviewFps),
        'Inferensi AI (FPS)': fmt(s.ai_throughput_fps),
        'Inferensi AI (total)': typeof s.ai_processed_frames === 'number' ? String(s.ai_processed_frames) : '—',
        'Proses preview p95 (ms)': fmt(s.processing_p95_ms),
        'Deteksi terakhir (ms)': m.detection_ms ? fmt(m.detection_ms) : '—',
        'Tracking terakhir (ms)': typeof m.tracking_ms === 'number' && s.mode === 'lab_active' ? fmt(m.tracking_ms, 2) : '—',
        'CPU proses (%)': fmt(m.process_cpu_percent),
        'RAM proses (MiB)': fmt(m.rss_mb),
        'Frame aktual': m.frame_width ? m.frame_width + ' × ' + m.frame_height : '—',
        'Wajah terdeteksi': s.observation ? s.observation.faces.length : '—',
        'Track aktif': s.observation ? s.observation.tracks.length : '—',
        'Sesi observasi': s.observation ? s.observation.session : '—',
      };
      if (el('stats')) {
        el('stats').replaceChildren();
        for (const [k, v] of Object.entries(items)) {
          const dt = document.createElement('dt');
          const dd = document.createElement('dd');
          dt.textContent = k;
          dd.textContent = v;
          el('stats').append(dt, dd);
        }
      }
      if (el('models')) el('models').textContent = JSON.stringify(s.models, null, 2);
      if (el('detector')) el('detector').textContent = JSON.stringify(s.detector_details || { status: 'Belum dimuat' }, null, 2);
      if (el('tracker')) el('tracker').textContent = JSON.stringify(s.tracker_details || { status: 'Belum dimuat' }, null, 2);
      if (!modeTouched && el('mode')) el('mode').value = s.mode;
      if (!backendTouched && el('backend') && d.actual_backend) el('backend').value = d.actual_backend;
      if (el('applyBackend')) el('applyBackend').disabled = s.state !== 'stopped';
      if (el('observations')) el('observations').textContent = JSON.stringify(s.observation || { status: 'Tidak ada observasi deteksi aktif' }, null, 2);
      if (el('events')) el('events').textContent = JSON.stringify(s.events, null, 2);
      if (el('m6StatusBox')) {
        el('m6StatusBox').textContent = 'Mode saat ini: ' + s.mode + ' · State kamera: ' + s.state + ' · AI FPS: ' + fmt(s.ai_throughput_fps) + ' · CPU: ' + fmt(m.process_cpu_percent) + '% · RAM: ' + fmt(m.rss_mb) + ' MiB';
      }
      if (el('m5CamObsState')) {
        el('m5CamObsState').textContent = s.state + ' · ' + (s.mode === 'lab_active' ? 'Lab Aktif' : 'Monitoring');
      }
      if (el('m5CamObsCounts')) {
        el('m5CamObsCounts').textContent = 'Wajah: ' + faceLen + ' · Track: ' + trackLen;
      }
      renderObservationRows(s.observation);
      updateMenu2LiveQuality(s);

      if (connectionError) {
        setGlobalError('');
        connectionError = false;
        token = '';
      }
      if (s.error) setGlobalError(s.error);
      cameraRunning = s.state === 'running';
      if (cameraRunning && !document.hidden) startStream();
      else clearPreview();
    } catch (e) {
      connectionError = true;
      cameraRunning = false;
      clearPreview();
      updateHeaderChip('hdrServer', 'Server 8765: Terputus', 'danger');
      setGlobalError('API tidak tersedia: ' + e.message);
    }
  }

  async function pollLoop() {
    await pollOnce();
    if ((activeMenu === 'menu-1' || activeMenu === 'menu-3') && cameraRunning) {
      await loadTelemetryCharts();
    }
    setTimeout(pollLoop, 1000);
  }

  // --- MENU 5: Simulasi Presensi KBM & Human-in-the-Loop (D066) ---

  function showInlineBox(nodeId, msg, isOk = false) {
    const box = el(nodeId);
    if (!box) return;
    if (!msg) {
      box.style.display = 'none';
      box.textContent = '';
      return;
    }
    box.style.display = 'block';
    box.className = 'pose-inline-warn' + (isOk ? ' ok-box' : '');
    box.textContent = msg;
  }

  function kbmStatusPillClass(status) {
    if (status === 'ACTIVE' || status === 'FINALIZED' || status === 'Hadir' || status === 'TERVERIFIKASI') return 'yes';
    if (status === 'CANCELLED' || status === 'Alpa') return 'no';
    if (status === 'REVIEW' || status === 'Izin' || status === 'Sakit' || status === 'BELUM_TERVERIFIKASI') return 'partial';
    return 'info';
  }

  function openKbmConfirmModal(title, sub, paragraphs, onProceed) {
    kbmConfirmAction = onProceed;
    if (el('kbmConfirmTitle')) el('kbmConfirmTitle').textContent = title;
    if (el('kbmConfirmSub')) el('kbmConfirmSub').textContent = sub;
    if (el('kbmConfirmBody')) {
      el('kbmConfirmBody').replaceChildren();
      for (const text of paragraphs) {
        const p = document.createElement('p');
        p.style.margin = '0 0 8px';
        p.textContent = text;
        el('kbmConfirmBody').append(p);
      }
    }
    if (el('kbmConfirmModal')) el('kbmConfirmModal').classList.add('open');
  }

  function closeKbmConfirmModal() {
    kbmConfirmAction = null;
    if (el('kbmConfirmModal')) el('kbmConfirmModal').classList.remove('open');
  }

  function openKbmSessionModal() {
    if (!el('kbmSessionModal')) return;
    const today = new Date().toISOString().slice(0, 10);
    if (el('kbmFormId') && !el('kbmFormId').value) {
      const stamp = new Date().toISOString().replace(/\D/g, '').slice(0, 12);
      el('kbmFormId').value = 'KBM-' + stamp;
    }
    if (el('kbmFormDate') && !el('kbmFormDate').value) el('kbmFormDate').value = today;
    const sel = el('kbmFormClassSelect');
    if (sel) {
      sel.replaceChildren();
      const classes = Array.from(new Set(participantsCache.filter((p) => p.is_active).map((p) => p.test_class)));
      if (!classes.length) classes.push('SIMULASI-KBM-A', 'A');
      for (const cls of classes) {
        const opt = document.createElement('option');
        opt.value = cls;
        opt.textContent = 'Kelas ' + cls;
        sel.append(opt);
      }
    }
    showInlineBox('kbmFormError', '');
    el('kbmSessionModal').classList.add('open');
  }

  function closeKbmSessionModal() {
    if (el('kbmSessionModal')) el('kbmSessionModal').classList.remove('open');
  }

  function applySchedulePreset() {
    const preset = el('kbmFormSchedulePreset')?.value || 'research_sesi_1';
    if (preset === 'research_sesi_1') {
      if (el('kbmFormStart')) el('kbmFormStart').value = '08:00';
      if (el('kbmFormEnd')) el('kbmFormEnd').value = '09:30';
      if (el('kbmFormScheduleHint')) el('kbmFormScheduleHint').textContent = 'Jadwal Penelitian Resmi · Sesi 1 (08.00–09.30). Istirahat 09.30–10.00.';
    } else if (preset === 'research_sesi_2') {
      if (el('kbmFormStart')) el('kbmFormStart').value = '10:00';
      if (el('kbmFormEnd')) el('kbmFormEnd').value = '11:30';
      if (el('kbmFormScheduleHint')) el('kbmFormScheduleHint').textContent = 'Jadwal Penelitian Resmi · Sesi 2 (10.00–11.30).';
    } else {
      if (el('kbmFormStart')) el('kbmFormStart').value = '08:00';
      if (el('kbmFormEnd')) el('kbmFormEnd').value = '08:05';
      if (el('kbmFormScheduleHint')) el('kbmFormScheduleHint').textContent = 'Mode Demonstrasi UAS (5 Menit · SIMULASI) terpisah dari jadwal penelitian.';
    }
  }

  function renderKbmSessionsTable() {
    const tbody = el('m5SessionsBody');
    const emptyBox = el('m5SessionsEmpty');
    const wrap = el('m5SessionsTableWrap');
    if (!tbody || !emptyBox || !wrap) return;

    tbody.replaceChildren();
    if (!kbmSessionsCache.length) {
      emptyBox.style.display = 'block';
      wrap.style.display = 'none';
      if (el('m5ActiveSessionBadge')) el('m5ActiveSessionBadge').textContent = 'Belum ada sesi dipilih';
      return;
    }

    emptyBox.style.display = 'none';
    wrap.style.display = 'block';

    for (const s of kbmSessionsCache) {
      const tr = document.createElement('tr');
      if (s.session_id === selectedKbmSessionId) tr.classList.add('row-selected');

      const tdId = document.createElement('td');
      const strongId = document.createElement('strong');
      strongId.textContent = s.session_id;
      const lbl = document.createElement('div');
      lbl.style.marginTop = '4px';
      lbl.append(makePill(s.record_label || 'SIMULASI', 'info'));
      tdId.append(strongId, lbl);

      const tdSubj = document.createElement('td');
      const subj = document.createElement('div');
      subj.textContent = s.subject_name;
      const teach = document.createElement('div');
      teach.className = 'muted';
      teach.style.fontSize = '12px';
      teach.textContent = 'Guru: ' + s.teacher_name;
      tdSubj.append(subj, teach);

      const tdSched = document.createElement('td');
      tdSched.textContent = 'Kelas ' + s.test_class + ' · ' + s.session_date + ' (' + s.start_time + '–' + s.end_time + ')';
      const schedTag = document.createElement('div');
      schedTag.className = 'muted';
      schedTag.style.fontSize = '11px';
      schedTag.textContent = s.schedule_type === 'demo' ? 'Mode Demo UAS (SIMULASI)' : 'Jadwal Penelitian';
      tdSched.append(schedTag);

      const tdStatus = document.createElement('td');
      tdStatus.append(makePill(s.status, kbmStatusPillClass(s.status)));

      const st = s.stats || {};
      const tdStats = document.createElement('td');
      tdStats.textContent =
        'Terdaftar: ' + (st.enrolled_count ?? 0) +
        ' · Terverif: ' + (st.verified_count ?? 0) +
        ' · Hadir: ' + (st.hadir_count ?? 0) +
        ' · Alpa: ' + (st.alpa_count ?? 0);

      const tdAct = document.createElement('td');
      const wrapAct = document.createElement('div');
      wrapAct.className = 'row-actions';

      const openBtn = document.createElement('button');
      openBtn.type = 'button';
      openBtn.className = s.session_id === selectedKbmSessionId ? 'btn-sm primary' : 'btn-sm';
      openBtn.textContent = s.session_id === selectedKbmSessionId ? 'Sesi Aktif Dipilih' : 'Pilih Sesi';
      openBtn.onclick = () => selectKbmSession(s.session_id);
      wrapAct.append(openBtn);

      if (s.status === 'SCHEDULED') {
        const startBtn = document.createElement('button');
        startBtn.type = 'button';
        startBtn.className = 'btn-sm primary';
        startBtn.textContent = 'Mulai Sesi';
        startBtn.onclick = () => changeKbmStatus(s.session_id, 'ACTIVE', 'Mulai sesi presensi KBM');
        wrapAct.append(startBtn);
      } else if (s.status === 'ACTIVE') {
        const revBtn = document.createElement('button');
        revBtn.type = 'button';
        revBtn.className = 'btn-sm';
        revBtn.textContent = 'Pemeriksaan Guru';
        revBtn.onclick = () => changeKbmStatus(s.session_id, 'REVIEW', 'Buka tahap pemeriksaan guru');
        wrapAct.append(revBtn);
      }
      if (s.status !== 'FINALIZED' && s.status !== 'CANCELLED') {
        const cancelBtn = document.createElement('button');
        cancelBtn.type = 'button';
        cancelBtn.className = 'btn-sm danger';
        cancelBtn.textContent = 'Batalkan';
        cancelBtn.onclick = () => changeKbmStatus(s.session_id, 'CANCELLED', 'Sesi dibatalkan oleh operator simulasi');
        wrapAct.append(cancelBtn);
      }

      tdAct.append(wrapAct);
      tr.append(tdId, tdSubj, tdSched, tdStatus, tdStats, tdAct);
      tbody.append(tr);
    }
  }

  function renderSelectedKbmDetail() {
    const emptySel = el('m5NoSessionSelected');
    const ws = el('m5SessionWorkspace');
    if (!emptySel || !ws) return;
    if (!selectedKbmDetail || !selectedKbmDetail.session) {
      emptySel.style.display = 'block';
      ws.style.display = 'none';
      return;
    }
    emptySel.style.display = 'none';
    ws.style.display = 'block';

    const s = selectedKbmDetail.session;
    const st = s.stats || {};
    const participants = selectedKbmDetail.participants || [];
    const logs = selectedKbmDetail.audit_logs || [];
    const locked = Boolean(s.is_locked);

    if (el('m5ActiveSessionBadge')) el('m5ActiveSessionBadge').textContent = s.session_id + ' · ' + s.status;
    if (el('m5SelSessionTitle')) el('m5SelSessionTitle').textContent = s.session_id + ' — ' + s.subject_name + ' (' + s.record_label + ')';
    if (el('m5SelSessionMeta')) {
      el('m5SelSessionMeta').textContent =
        'Guru: ' + s.teacher_name +
        ' · Kelas: ' + s.test_class +
        ' · Tanggal: ' + s.session_date +
        ' · Jam: ' + s.start_time + '–' + s.end_time +
        ' · ' + s.schedule_label;
    }
    if (el('m5SelStatusPill')) {
      el('m5SelStatusPill').textContent = s.status;
      el('m5SelStatusPill').className = 'pill ' + kbmStatusPillClass(s.status);
    }

    if (el('m5StatEnrolled')) el('m5StatEnrolled').textContent = String(st.enrolled_count ?? 0);
    if (el('m5StatVerified')) el('m5StatVerified').textContent = String(st.verified_count ?? 0);
    if (el('m5StatUnverified')) el('m5StatUnverified').textContent = String(st.unverified_count ?? 0);
    if (el('m5StatHadir')) el('m5StatHadir').textContent = String(st.hadir_count ?? 0);
    if (el('m5StatIzin')) el('m5StatIzin').textContent = String(st.izin_count ?? 0);
    if (el('m5StatSakit')) el('m5StatSakit').textContent = String(st.sakit_count ?? 0);
    if (el('m5StatAlpa')) el('m5StatAlpa').textContent = String(st.alpa_count ?? 0);
    if (el('m5StatCorrections')) el('m5StatCorrections').textContent = String(st.manual_correction_count ?? 0);
    if (el('m5StatSessionStatus')) el('m5StatSessionStatus').textContent = s.status;
    if (el('m5StatProgress')) el('m5StatProgress').textContent = fmt(st.finalization_progress_percent, 1) + '%';

    // Panel E: Unverified notification
    const notif = s.unverified_notification || {};
    const unvCount = Number(notif.unverified_count || 0);
    if (el('m5UnverifiedBadge')) {
      el('m5UnverifiedBadge').textContent = unvCount + ' Belum Tercatat';
      el('m5UnverifiedBadge').className = 'pill ' + (unvCount > 0 ? 'partial' : 'yes');
    }
    if (el('m5UnverifiedAlert')) {
      el('m5UnverifiedAlert').className = 'kbm-alert-box ' + (unvCount > 0 ? 'warn' : 'ok');
      el('m5UnverifiedAlert').textContent = notif.message || 'Seluruh peserta sudah terverifikasi.';
    }
    const unvList = el('m5UnverifiedList');
    if (unvList) {
      unvList.replaceChildren();
      for (const up of (notif.participants || [])) {
        const chip = document.createElement('div');
        chip.className = 'kbm-unverified-chip';
        const txt = document.createElement('span');
        txt.textContent = up.participant_id + ' · ' + up.full_name + ' (' + up.current_status + ')';
        chip.append(txt);
        if (!locked && s.status !== 'SCHEDULED') {
          const btn = document.createElement('button');
          btn.type = 'button';
          btn.className = 'btn-sm';
          btn.textContent = 'Periksa / Koreksi';
          btn.onclick = () => prefillCorrectionParticipant(up.participant_id);
          chip.append(btn);
        }
        unvList.append(chip);
      }
    }

    // Panel C: Quick select & disable controls cleanly
    const qSel = el('m5VerifyQuickSelect');
    if (qSel) {
      const prevVal = qSel.value;
      qSel.replaceChildren();
      const def = document.createElement('option');
      def.value = '';
      def.textContent = '-- Pilih peserta sesi --';
      qSel.append(def);
      for (const p of participants) {
        const opt = document.createElement('option');
        opt.value = p.participant_id;
        opt.textContent = p.participant_id + ' — ' + p.full_name + ' (' + p.verification_status + ')';
        qSel.append(opt);
      }
      if (prevVal) qSel.value = prevVal;
    }
    if (el('m5VerifyBtn')) el('m5VerifyBtn').disabled = s.status !== 'ACTIVE';

    // Panel F: Correction dropdown & status switch buttons
    const cSel = el('m5CorrParticipant');
    if (cSel) {
      const prevCorr = cSel.value;
      cSel.replaceChildren();
      for (const p of participants) {
        const opt = document.createElement('option');
        opt.value = p.participant_id;
        opt.textContent = p.participant_id + ' — ' + p.full_name + ' [' + p.attendance_status + ']';
        cSel.append(opt);
      }
      if (prevCorr && participants.some((x) => x.participant_id === prevCorr)) cSel.value = prevCorr;
    }
    if (el('m5MoveToReviewBtn')) {
      el('m5MoveToReviewBtn').disabled = s.status !== 'ACTIVE';
    }
    if (el('m5BackToActiveBtn')) {
      el('m5BackToActiveBtn').disabled = s.status !== 'REVIEW';
    }
    if (el('m5CorrectSubmitBtn')) {
      el('m5CorrectSubmitBtn').disabled = locked || s.status === 'SCHEDULED';
    }

    // Panel B & D: Draft Attendance Table
    const dBody = el('m5DraftBody');
    if (dBody) {
      dBody.replaceChildren();
      for (const p of participants) {
        const tr = document.createElement('tr');
        const tdNo = document.createElement('td'); tdNo.textContent = String(p.no);
        const tdId = document.createElement('td'); tdId.textContent = p.participant_id;
        const tdName = document.createElement('td'); tdName.textContent = p.full_name;
        const tdCls = document.createElement('td'); tdCls.textContent = p.test_class;
        const tdVer = document.createElement('td');
        tdVer.append(makePill(p.verification_status, kbmStatusPillClass(p.verification_status)));
        const tdAtt = document.createElement('td');
        tdAtt.append(makePill(p.attendance_status, kbmStatusPillClass(p.attendance_status)));
        const tdTime = document.createElement('td');
        tdTime.textContent = p.verified_at ? new Date(p.verified_at).toLocaleTimeString('id-ID') : '—';
        const tdSrc = document.createElement('td');
        tdSrc.textContent = p.verification_source;
        const tdNote = document.createElement('td');
        tdNote.textContent = p.teacher_note || '—';
        const tdAct = document.createElement('td');
        const cBtn = document.createElement('button');
        cBtn.type = 'button';
        cBtn.className = 'btn-sm';
        cBtn.textContent = locked ? 'Terkunci' : 'Koreksi';
        cBtn.disabled = locked || s.status === 'SCHEDULED';
        cBtn.onclick = () => prefillCorrectionParticipant(p.participant_id);
        tdAct.append(cBtn);
        tr.append(tdNo, tdId, tdName, tdCls, tdVer, tdAtt, tdTime, tdSrc, tdNote, tdAct);
        dBody.append(tr);
      }
    }

    // Panel G: Finalize Summary
    renderMetaGrid('m5FinalizeSummary', [
      ['Status Sesi', s.status],
      ['Label Data', s.record_label || 'SIMULASI'],
      ['Total Terdaftar / Diperiksa', (st.enrolled_count ?? 0) + ' / ' + ((st.enrolled_count ?? 0) - (st.unreviewed_count ?? 0))],
      ['Belum Diperiksa (Syarat = 0)', String(st.unreviewed_count ?? 0)],
      ['Ringkasan Hadir / Izin / Sakit / Alpa', `${st.hadir_count ?? 0} / ${st.izin_count ?? 0} / ${st.sakit_count ?? 0} / ${st.alpa_count ?? 0}`],
      ['Jumlah Koreksi Manual', String(st.manual_correction_count ?? 0)],
      ['Waktu Finalisasi', s.finalized_at ? new Date(s.finalized_at).toLocaleString('id-ID') : 'Belum difinalisasi'],
      ['Penguncian Backend', locked ? 'TERKUNCI (FINALIZED/CANCELLED)' : 'Terbuka (Dapat diedit sampai FINALIZED)'],
    ]);
    if (el('m5FinalizeBtn')) {
      el('m5FinalizeBtn').disabled = locked;
      el('m5FinalizeBtn').textContent = s.status === 'FINALIZED' ? 'Sudah FINALIZED (Terkunci)' : 'Finalisasi Presensi';
    }

    // Panel H: Audit Trail Table
    const aBody = el('m5AuditBody');
    if (aBody) {
      aBody.replaceChildren();
      for (const lg of logs) {
        const tr = document.createElement('tr');
        const tdTime = document.createElement('td');
        tdTime.textContent = new Date(lg.created_at).toLocaleString('id-ID');
        const tdPid = document.createElement('td'); tdPid.textContent = lg.participant_id;
        const tdAct = document.createElement('td');
        const actCls = lg.action_type === 'MANUAL_CORRECTION' ? 'partial' : lg.action_type === 'AUTO_VERIFICATION' ? 'yes' : 'info';
        tdAct.append(makePill(lg.action_type, actCls));
        const tdSt = document.createElement('td'); tdSt.textContent = (lg.previous_status || '—') + ' → ' + lg.new_status;
        const tdReason = document.createElement('td'); tdReason.textContent = lg.reason;
        const tdActor = document.createElement('td'); tdActor.textContent = lg.actor_label;
        const tdLbl = document.createElement('td'); tdLbl.append(makePill(lg.record_label || 'SIMULASI', 'info'));
        tr.append(tdTime, tdPid, tdAct, tdSt, tdReason, tdActor, tdLbl);
        aBody.append(tr);
      }
    }
  }

  function prefillCorrectionParticipant(participantId) {
    if (el('m5CorrParticipant')) el('m5CorrParticipant').value = participantId;
    if (el('m5PanelF')) el('m5PanelF').scrollIntoView({ behavior: 'auto', block: 'nearest' });
    showToast('Peserta ' + participantId + ' dipilih pada Panel Koreksi Guru.');
  }

  async function loadKbmWorkspace(keepSelection = true) {
    try {
      const r = await fetch('/api/lab/kbm/sessions', { signal: AbortSignal.timeout(5000) });
      if (!r.ok) throw Error('HTTP ' + r.status);
      const data = await r.json();
      kbmSessionsCache = data.sessions || [];
      if (!keepSelection || !selectedKbmSessionId || !kbmSessionsCache.some((s) => s.session_id === selectedKbmSessionId)) {
        selectedKbmSessionId = kbmSessionsCache.length ? kbmSessionsCache[0].session_id : null;
      }
      renderKbmSessionsTable();
      if (selectedKbmSessionId) {
        await selectKbmSession(selectedKbmSessionId, false);
      } else {
        selectedKbmDetail = null;
        renderSelectedKbmDetail();
      }
    } catch (e) {
      showToast('Gagal memuat sesi KBM: ' + e.message);
    }
  }

  async function selectKbmSession(sessionId, scrollTable = false) {
    selectedKbmSessionId = sessionId;
    try {
      const r = await fetch('/api/lab/kbm/sessions/' + encodeURIComponent(sessionId), { signal: AbortSignal.timeout(5000) });
      if (!r.ok) throw Error('HTTP ' + r.status);
      selectedKbmDetail = await r.json();
      renderKbmSessionsTable();
      renderSelectedKbmDetail();
      if (scrollTable && el('m5SessionWorkspace')) {
        el('m5SessionWorkspace').scrollIntoView({ behavior: 'auto', block: 'nearest' });
      }
    } catch (e) {
      showToast('Gagal membuka detail sesi: ' + e.message);
    }
  }

  async function changeKbmStatus(sessionId, targetStatus, reason) {
    try {
      const data = await apiMutate('/api/lab/kbm/sessions/' + encodeURIComponent(sessionId) + '/status', 'PATCH', {
        status: targetStatus,
        reason: reason || ('Perubahan status ke ' + targetStatus),
        actor_label: el('m5CorrActor')?.value || 'Operator Lab (Simulasi)',
      });
      selectedKbmSessionId = sessionId;
      selectedKbmDetail = data;
      showToast('Status sesi ' + sessionId + ' diubah ke ' + targetStatus + '.');
      await loadKbmWorkspace(true);
      await loadDashboardSummary();
    } catch (e) {
      showToast('Gagal mengubah status sesi: ' + e.message);
      setGlobalError(e.message);
    }
  }

  if (el('m5OpenCreateSessionBtn')) el('m5OpenCreateSessionBtn').onclick = () => openKbmSessionModal();
  if (el('kbmSessionModalCloseTop')) el('kbmSessionModalCloseTop').onclick = closeKbmSessionModal;
  if (el('kbmSessionModalCancel')) el('kbmSessionModalCancel').onclick = closeKbmSessionModal;
  if (el('kbmSessionModal')) {
    el('kbmSessionModal').onclick = (ev) => {
      if (ev.target === el('kbmSessionModal')) closeKbmSessionModal();
    };
  }
  if (el('kbmFormSchedulePreset')) el('kbmFormSchedulePreset').onchange = applySchedulePreset;
  if (el('kbmConfirmCloseTop')) el('kbmConfirmCloseTop').onclick = closeKbmConfirmModal;
  if (el('kbmConfirmCancelBtn')) el('kbmConfirmCancelBtn').onclick = closeKbmConfirmModal;
  if (el('kbmConfirmProceedBtn')) {
    el('kbmConfirmProceedBtn').onclick = async () => {
      const fn = kbmConfirmAction;
      closeKbmConfirmModal();
      if (typeof fn === 'function') await fn();
    };
  }
  if (el('m5RefreshBtn')) el('m5RefreshBtn').onclick = () => loadKbmWorkspace(true);

  if (el('kbmSessionForm')) {
    el('kbmSessionForm').onsubmit = async (ev) => {
      ev.preventDefault();
      const preset = el('kbmFormSchedulePreset')?.value || 'research_sesi_1';
      const scheduleType = preset === 'demo_uas_short' ? 'demo' : 'research';
      const schedLabel = el('kbmFormSchedulePreset')?.selectedOptions?.[0]?.textContent || '';
      showInlineBox('kbmFormError', '');
      try {
        const res = await apiMutate('/api/lab/kbm/sessions', 'POST', {
          session_id: el('kbmFormId').value,
          subject_name: el('kbmFormSubject').value,
          teacher_name: el('kbmFormTeacher').value,
          test_class: el('kbmFormClassSelect').value,
          session_date: el('kbmFormDate').value,
          start_time: el('kbmFormStart').value,
          end_time: el('kbmFormEnd').value,
          schedule_type: scheduleType,
          schedule_label: schedLabel,
        });
        selectedKbmSessionId = res.session.session_id;
        selectedKbmDetail = res;
        closeKbmSessionModal();
        showToast('Sesi KBM ' + res.session.session_id + ' berhasil dibuat (SCHEDULED).');
        await loadKbmWorkspace(true);
        await loadDashboardSummary();
      } catch (e) {
        showInlineBox('kbmFormError', e.message);
      }
    };
  }

  if (el('m5DemoDatasetBtn')) {
    el('m5DemoDatasetBtn').onclick = () => {
      openKbmConfirmModal(
        'Buat Dataset Simulasi 15 Peserta',
        'Konfirmasi pembuatan data dummy SIMULASI lokal',
        [
          'Tindakan ini akan menambahkan peserta dummy SIM-001 s.d. SIM-015 (kelas SIMULASI-KBM-A, berlabel SIMULASI) secara idempoten tanpa duplikasi bila ditekan ulang.',
          'Sekaligus menyiapkan 1 sesi simulasi skenario 15 terdaftar · 13 terverifikasi · 2 belum terverifikasi.',
          'UJI-001 beserta progres 5 arah tetap dipertahankan utuh.',
        ],
        async () => {
          try {
            const res = await apiMutate('/api/lab/kbm/demo-dataset', 'POST', {
              confirm: true,
              create_scenario_session: true,
              actor_label: 'Operator Lab (Simulasi)',
            });
            if (res.scenario_session?.session?.session_id) {
              selectedKbmSessionId = res.scenario_session.session.session_id;
              selectedKbmDetail = res.scenario_session;
            }
            showToast('Dataset Simulasi 15 Peserta & Skenario 13/15 siap!');
            await loadParticipants();
            await loadKbmWorkspace(true);
            await loadDashboardSummary();
          } catch (e) {
            setGlobalError(e.message);
            showToast('Gagal membuat dataset simulasi: ' + e.message);
          }
        }
      );
    };
  }

  if (el('m5VerifyQuickSelect')) {
    el('m5VerifyQuickSelect').onchange = () => {
      if (el('m5VerifyQuickSelect').value && el('m5VerifyInput')) {
        el('m5VerifyInput').value = el('m5VerifyQuickSelect').value;
      }
    };
  }

  if (el('m5VerifyBtn')) {
    el('m5VerifyBtn').onclick = async () => {
      if (!selectedKbmSessionId) return;
      showInlineBox('m5VerifyFeedback', '');
      try {
        const res = await apiMutate('/api/lab/kbm/sessions/' + encodeURIComponent(selectedKbmSessionId) + '/verify', 'POST', {
          identifier: el('m5VerifyInput').value,
          source: el('m5VerifySource').value,
        });
        selectedKbmDetail = res;
        renderKbmSessionsTable();
        renderSelectedKbmDetail();
        const vp = res.verified_participant || {};
        showInlineBox('m5VerifyFeedback', 'Berhasil verifikasi ' + vp.participant_id + ' (' + vp.full_name + ') via ' + vp.verification_source + '.', true);
        if (el('m5VerifyInput')) el('m5VerifyInput').value = '';
        await loadKbmWorkspace(true);
      } catch (e) {
        showInlineBox('m5VerifyFeedback', 'Verifikasi ditolak: ' + e.message, false);
        showToast('Verifikasi ditolak: ' + e.message);
      }
    };
  }

  if (el('m5MoveToReviewBtn')) {
    el('m5MoveToReviewBtn').onclick = () => {
      if (selectedKbmSessionId) changeKbmStatus(selectedKbmSessionId, 'REVIEW', 'Guru membuka draft untuk pemeriksaan & koreksi');
    };
  }
  if (el('m5BackToActiveBtn')) {
    el('m5BackToActiveBtn').onclick = () => {
      if (selectedKbmSessionId) changeKbmStatus(selectedKbmSessionId, 'ACTIVE', 'Dibuka kembali ke tahap verifikasi ID/QR');
    };
  }

  if (el('m5CorrectSubmitBtn')) {
    el('m5CorrectSubmitBtn').onclick = async () => {
      if (!selectedKbmSessionId) return;
      showInlineBox('m5CorrFeedback', '');
      try {
        const data = await apiMutate('/api/lab/kbm/sessions/' + encodeURIComponent(selectedKbmSessionId) + '/correct', 'POST', {
          participant_id: el('m5CorrParticipant').value,
          new_status: el('m5CorrStatus').value,
          reason: el('m5CorrReason').value,
          actor_label: el('m5CorrActor').value,
        });
        selectedKbmDetail = data;
        showInlineBox('m5CorrFeedback', 'Koreksi manual disimpan & dicatat di Audit Trail.', true);
        if (el('m5CorrReason')) el('m5CorrReason').value = '';
        await loadKbmWorkspace(true);
      } catch (e) {
        showInlineBox('m5CorrFeedback', 'Koreksi gagal: ' + e.message, false);
      }
    };
  }

  if (el('m5FinalizeBtn')) {
    el('m5FinalizeBtn').onclick = () => {
      if (!selectedKbmDetail?.session) return;
      const s = selectedKbmDetail.session;
      const st = s.stats || {};
      openKbmConfirmModal(
        'Konfirmasi Finalisasi Presensi (SIMULASI)',
        'Sesi ' + s.session_id + ' · Setelah difinalisasi data terkunci permanen di backend',
        [
          'Ringkasan akhir sesi ' + s.session_id + ':',
          '• Peserta terdaftar: ' + (st.enrolled_count ?? 0),
          '• Hadir: ' + (st.hadir_count ?? 0) + ' · Izin: ' + (st.izin_count ?? 0) + ' · Sakit: ' + (st.sakit_count ?? 0) + ' · Alpa: ' + (st.alpa_count ?? 0),
          '• Belum diperiksa: ' + (st.unreviewed_count ?? 0) + ' · Koreksi manual: ' + (st.manual_correction_count ?? 0),
        ],
        async () => {
          try {
            const res = await apiMutate('/api/lab/kbm/sessions/' + encodeURIComponent(s.session_id) + '/finalize', 'POST', {
              actor_label: el('m5CorrActor')?.value || 'Guru Pengampu (Simulasi)',
              reason: 'Finalisasi presensi melalui panel G setelah pemeriksaan Human-in-the-Loop',
            });
            selectedKbmDetail = res;
            showToast('Sesi ' + s.session_id + ' berhasil FINALIZED & terkunci!');
            await loadKbmWorkspace(true);
            await loadDashboardSummary();
          } catch (e) {
            setGlobalError(e.message);
            showToast('Finalisasi ditolak: ' + e.message);
          }
        }
      );
    };
  }

  let m5AutoFaceBusy = false;

  async function runAutoFaceVerify(silentNoMatch = false) {
    if (!selectedKbmSessionId || m5AutoFaceBusy) return;
    m5AutoFaceBusy = true;
    try {
      const res = await apiMutate(
        '/api/lab/kbm/sessions/' + encodeURIComponent(selectedKbmSessionId) + '/auto-verify-face',
        'POST',
        {}
      );
      if (res.session) {
        selectedKbmDetail = {
          session: res.session,
          participants: res.participants,
          audit_logs: res.audit_logs,
        };
        renderKbmSessionsTable();
        renderSelectedKbmDetail();
      }
      if (res.status === 'verified') {
        showInlineBox('m5VerifyFeedback', res.message, true);
        showToast(res.message);
        await loadDashboardSummary();
      } else if (res.status === 'already_verified') {
        if (!silentNoMatch) {
          showInlineBox('m5VerifyFeedback', res.message, true);
          showToast(res.message);
        }
      } else if (!silentNoMatch) {
        showInlineBox('m5VerifyFeedback', res.message, false);
      }
    } catch (e) {
      if (!silentNoMatch) {
        showInlineBox('m5VerifyFeedback', 'Verifikasi wajah otomatis: ' + e.message, false);
        showToast('Verifikasi wajah gagal: ' + e.message);
      }
    } finally {
      m5AutoFaceBusy = false;
    }
  }

  if (el('m5AutoFaceVerifyBtn')) {
    el('m5AutoFaceVerifyBtn').onclick = () => runAutoFaceVerify(false);
  }

  setInterval(() => {
    const chk = el('m5AutoFacePollChk');
    if (
      activeMenu === 'menu-5' &&
      chk &&
      chk.checked &&
      cameraRunning &&
      selectedKbmSessionId &&
      selectedKbmDetail?.session?.status === 'ACTIVE'
    ) {
      runAutoFaceVerify(true);
    }
  }, 2000);

  // --- D067: MENU 6 DUAL-MODE SCHEDULE AUTOMATION ---

  function renderDualModeStatus(d) {
    if (!d) return;
    const ev = d.schedule_evaluation || {};
    const evalBox = el('m6EvalResult');
    if (evalBox) {
      evalBox.className = 'kbm-alert-box ' + (ev.recommended_mode === 'lab_active' ? 'ok' : 'warn');
      evalBox.textContent =
        'Jam ' + (ev.evaluated_time || '—') + ' (' + (ev.slot_label || '—') + ') → Rekomendasi: ' +
        (ev.recommended_mode || '—') + ' · Mode saat ini: ' + (d.current_mode || '—') +
        ' · ' + (ev.reason || '');
    }
    const body = el('m6EventsBody');
    if (body) {
      body.replaceChildren();
      const events = d.events || [];
      if (!events.length) {
        const tr = document.createElement('tr');
        const td = document.createElement('td');
        td.colSpan = 4;
        td.className = 'muted';
        td.textContent = 'Belum ada riwayat transisi mode tercatat di lab_mode_events.';
        tr.append(td);
        body.append(tr);
        return;
      }
      for (const row of events) {
        const tr = document.createElement('tr');
        const tdTime = document.createElement('td');
        tdTime.textContent = new Date(row.created_at).toLocaleString('id-ID');
        const tdMode = document.createElement('td');
        tdMode.textContent = row.from_mode + ' → ' + row.to_mode;
        const tdSrc = document.createElement('td');
        tdSrc.append(makePill(row.source || 'ui', 'info'));
        const tdNote = document.createElement('td');
        tdNote.textContent = row.note || '—';
        tr.append(tdTime, tdMode, tdSrc, tdNote);
        body.append(tr);
      }
    }
  }

  async function loadDualModeStatus() {
    try {
      const r = await fetch('/api/lab/dual-mode/status', { signal: AbortSignal.timeout(5000) });
      if (!r.ok) return;
      renderDualModeStatus(await r.json());
    } catch (_e) {}
  }

  async function evaluateDualMode(timeOverride) {
    try {
      const simTime = timeOverride !== undefined ? timeOverride : (el('m6SimTime')?.value || '');
      const applyMode = el('m6ApplyEvalChk') ? Boolean(el('m6ApplyEvalChk').checked) : true;
      const res = await apiMutate('/api/lab/dual-mode/evaluate', 'POST', {
        time_hhmm: simTime || null,
        apply_mode: applyMode,
        source: simTime ? 'schedule_sim' : 'schedule_clock',
      });
      renderDualModeStatus({
        current_mode: res.current_mode,
        schedule_evaluation: res.evaluation,
        events: res.events,
      });
      showToast('Evaluasi jadwal ' + (res.evaluation?.evaluated_time || '') + ': ' + (res.evaluation?.recommended_mode || ''));
      await pollOnce();
    } catch (e) {
      setGlobalError(e.message);
      showToast('Evaluasi Dual-Mode gagal: ' + e.message);
    }
  }

  if (el('m6RefreshBtn')) el('m6RefreshBtn').onclick = loadDualModeStatus;
  if (el('m6EvaluateBtn')) el('m6EvaluateBtn').onclick = () => evaluateDualMode(undefined);
  if (el('m6PresetSesi1Btn')) {
    el('m6PresetSesi1Btn').onclick = () => {
      if (el('m6SimTime')) el('m6SimTime').value = '08:15';
      evaluateDualMode('08:15');
    };
  }
  if (el('m6PresetBreakBtn')) {
    el('m6PresetBreakBtn').onclick = () => {
      if (el('m6SimTime')) el('m6SimTime').value = '09:45';
      evaluateDualMode('09:45');
    };
  }
  if (el('m6PresetNowBtn')) {
    el('m6PresetNowBtn').onclick = () => {
      if (el('m6SimTime')) el('m6SimTime').value = '';
      evaluateDualMode('');
    };
  }

  // --- D068: MENU 7 RIWAYAT PENGUJIAN & EVALUASI CPU vs GPU ---

  async function loadTestHistory() {
    try {
      const r = await fetch('/api/lab/test-history', { signal: AbortSignal.timeout(5000) });
      if (!r.ok) return;
      const d = await r.json();
      if (d.cam_tests) renderCamTable('m7CamBody', d.cam_tests);

      const cgBody = el('m7CpuGpuBody');
      if (cgBody) {
        cgBody.replaceChildren();
        for (const row of (d.cpu_vs_gpu_comparisons || [])) {
          const tr = document.createElement('tr');
          const tdStage = document.createElement('td');
          const strong = document.createElement('strong');
          strong.textContent = row.stage;
          const desc = document.createElement('div');
          desc.className = 'muted';
          desc.style.fontSize = '12px';
          desc.textContent = row.scenario;
          tdStage.append(strong, desc);

          const tdType = document.createElement('td');
          tdType.append(makePill(row.benchmark_type, row.benchmark_type === 'LIVE_WEBCAM' ? 'yes' : 'info'));

          const tdFps = document.createElement('td');
          tdFps.textContent =
            'CPU: ' + (row.cpu_fps ?? '—') + ' FPS · GPU: ' + (row.gpu_fps ?? '—') + ' FPS' +
            (row.speedup_gpu_vs_cpu ? ' (' + row.speedup_gpu_vs_cpu + '×)' : '');

          const tdLat = document.createElement('td');
          tdLat.textContent =
            'CPU: ' + fmt(row.cpu_lat_mean_ms, 2) + '/' + fmt(row.cpu_lat_p95_ms, 2) + ' ms · ' +
            'GPU: ' + fmt(row.gpu_lat_mean_ms, 2) + '/' + fmt(row.gpu_lat_p95_ms, 2) + ' ms';

          const tdRam = document.createElement('td');
          tdRam.textContent =
            'CPU: ' + fmt(row.cpu_ram_mb, 1) + ' MiB · GPU: ' + fmt(row.gpu_ram_mb, 1) + ' MiB';

          const tdStatus = document.createElement('td');
          tdStatus.append(makePill('CPU: ' + row.status_cpu, String(row.status_cpu).startsWith('PASS') ? 'yes' : 'partial'));
          const gpuBadgeWrap = document.createElement('div');
          gpuBadgeWrap.style.marginTop = '4px';
          gpuBadgeWrap.append(makePill('GPU: ' + row.status_gpu, String(row.status_gpu).startsWith('PASS') ? 'yes' : 'partial'));
          const artTxt = document.createElement('div');
          artTxt.className = 'muted';
          artTxt.style.fontSize = '11px';
          artTxt.style.marginTop = '4px';
          artTxt.textContent = row.artifact;
          tdStatus.append(gpuBadgeWrap, artTxt);

          tr.append(tdStage, tdType, tdFps, tdLat, tdRam, tdStatus);
          cgBody.append(tr);
        }
      }

      const limUl = el('m7LimitationsList');
      if (limUl) {
        limUl.replaceChildren();
        for (const msg of (d.known_limitations || [])) {
          const li = document.createElement('li');
          li.textContent = msg;
          limUl.append(li);
        }
      }
    } catch (_e) {}
  }

  if (el('m7RefreshBtn')) el('m7RefreshBtn').onclick = loadTestHistory;

  const initHash = (window.location.hash || '').replace('#', '');
  setMenu(MENU_TITLES[initHash] ? initHash : 'menu-1');
  loadValidationSummary();
  loadDashboardSummary();
  loadParticipants();
  loadModelsOverview();
  loadKbmWorkspace();
  loadDualModeStatus();
  loadTestHistory();
  loadTelemetryCharts();
  pollLoop();
})();
