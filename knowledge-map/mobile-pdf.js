/* Shared touch-device PDF reader. PDF.js renders original PDFs locally in the browser. */
(() => {
  'use strict';
  const scriptURL = document.currentScript.src;
  const base = new URL('./vendor/pdfjs/', scriptURL);
  const touch = matchMedia('(pointer:coarse)').matches || /Android|iPhone|iPad|iPod/.test(navigator.userAgent);
  let library, generation = 0, loadingTask, currentURL, currentPage = 1, documentPDF;
  let observer, pages = [], running = 0;
  const english = document.documentElement.lang === 'en';
  const message = (zh, en) => english ? en : zh;
  const frame = document.getElementById('pdf-frame');
  const area = frame?.parentElement;
  if (!area) return;
  const container = document.createElement('div');
  container.id = 'mobile-pdf'; container.className = 'mobile-pdf'; container.hidden = true;
  container.tabIndex = 0;
  container.setAttribute('aria-label', message('PDF 页面，可上下滚动', 'PDF pages; scroll vertically'));
  const status = document.createElement('p');
  status.className = 'mobile-pdf-status'; status.setAttribute('role', 'status');
  const retry = document.createElement('button');
  retry.type = 'button'; retry.textContent = message('重新加载', 'Retry'); retry.hidden = true;
  area.append(container);

  function clearCanvas(record) {
    const canvas = record.surface.querySelector('canvas');
    if (canvas) { canvas.width = 0; canvas.height = 0; canvas.remove(); }
    record.ready = false;
  }

  function pump(token) {
    if (token !== generation) return;
    while (running < 2) {
      const record = pages.find(p => p.wanted && !p.ready && !p.busy && !p.failed);
      if (!record) break;
      record.busy = true; running++;
      (async () => {
        const page = await documentPDF.getPage(record.number);
        if (token !== generation) return;
        const original = page.getViewport({ scale: 1 });
        const width = record.surface.clientWidth;
        const viewport = page.getViewport({ scale: width / original.width });
        const ratio = Math.min(devicePixelRatio || 1, 2);
        const canvas = document.createElement('canvas');
        canvas.width = Math.ceil(viewport.width * ratio);
        canvas.height = Math.ceil(viewport.height * ratio);
        canvas.setAttribute('aria-label', message(`PDF 第 ${record.number} 页`, `PDF page ${record.number}`));
        record.surface.style.aspectRatio = `${original.width} / ${original.height}`;
        record.surface.replaceChildren(canvas);
        await page.render({ canvasContext: canvas.getContext('2d'), viewport,
          transform: ratio === 1 ? undefined : [ratio, 0, 0, ratio, 0, 0] }).promise;
        if (token === generation) {
          record.ready = true;
          if (!record.wanted) clearCanvas(record);
        }
      })().catch(() => {
        if (token !== generation) return;
        record.failed = true;
        record.surface.textContent = message('此页加载失败，请重新加载或直接打开 PDF。', 'This page could not load. Retry or open the PDF directly.');
        retry.hidden = false;
      }).finally(() => {
        if (token !== generation) return;
        record.busy = false; running--; pump(token);
      });
    }
  }

  function navigate(page) {
    const number = Math.max(1, Math.min(page, pages.length));
    const record = pages[number - 1];
    if (!record) return;
    // Keep the surrounding document in place; only scroll the PDF container.
    container.scrollTop += record.element.getBoundingClientRect().top - container.getBoundingClientRect().top;
    record.wanted = true; pump(generation);
    const input = document.getElementById('page-number');
    input.max = String(pages.length);
    if (number !== page) {
      input.value = String(number);
      status.textContent = message(`PDF 共 ${pages.length} 页，已定位到第 ${number} 页。`,
        `This PDF has ${pages.length} pages; showing page ${number}.`);
    }
  }

  async function open(url, page = 1, force = false) {
    if (!touch || location.protocol === 'file:') {
      frame.hidden = false; container.hidden = true;
      if (frame.getAttribute('src') !== url) frame.src = url;
      return;
    }
    frame.hidden = true; frame.removeAttribute('src'); container.hidden = false;
    const pdfURL = new URL(url, location.href); pdfURL.hash = '';
    currentPage = page;
    if (!force && currentURL === pdfURL.href && documentPDF) { navigate(page); return; }
    const token = ++generation;
    currentURL = pdfURL.href; documentPDF = null;
    document.getElementById('page-number').removeAttribute('max');
    observer?.disconnect(); pages = []; running = 0;
    loadingTask?.destroy().catch(() => {});
    status.textContent = message('正在加载 PDF，加载后可上下滚动阅读全部页面…',
      'Loading PDF. Scroll vertically to read all pages…');
    retry.hidden = true; container.replaceChildren(status, retry);
    try {
      library ||= import(new URL('pdf.mjs', base).href);
      const pdfjs = await library;
      if (token !== generation) return;
      pdfjs.GlobalWorkerOptions.workerSrc = new URL('pdf.worker.mjs', base).href;
      loadingTask = pdfjs.getDocument({ url: pdfURL.href,
        cMapUrl: new URL('cmaps/', base).href, cMapPacked: true,
        standardFontDataUrl: new URL('standard_fonts/', base).href });
      const pdf = await loadingTask.promise;
      if (token !== generation) return;
      documentPDF = pdf;
      const first = await pdf.getPage(1);
      if (token !== generation) return;
      const viewport = first.getViewport({ scale: 1 });
      status.textContent = message(`共 ${pdf.numPages} 页 · 在此区域上下滚动阅读`,
        `${pdf.numPages} pages · Scroll vertically in this area`);
      for (let number = 1; number <= pdf.numPages; number++) {
        const element = document.createElement('article'); element.className = 'mobile-pdf-page';
        element.dataset.page = String(number);
        const label = document.createElement('p');
        label.textContent = message(`第 ${number} 页 / 共 ${pdf.numPages} 页`, `Page ${number} / ${pdf.numPages}`);
        const surface = document.createElement('div'); surface.className = 'mobile-pdf-surface';
        surface.style.aspectRatio = `${viewport.width} / ${viewport.height}`;
        element.append(label, surface); container.append(element);
        pages.push({ number, element, surface, wanted: false, ready: false, busy: false, failed: false });
      }
      observer = new IntersectionObserver(entries => {
        if (token !== generation) return;
        for (const entry of entries) {
          const record = pages[Number(entry.target.dataset.page) - 1];
          record.wanted = entry.isIntersecting;
          if (!record.wanted && !record.busy) clearCanvas(record);
        }
        pump(token);
      }, { root: container, rootMargin: '100% 0px' });
      pages.forEach(record => observer.observe(record.element));
      navigate(currentPage);
    } catch (error) {
      if (token !== generation) return;
      // A failed import can be retried; the direct PDF link remains available.
      library = null;
      status.textContent = message('PDF 加载失败，请重试或使用下方链接直接打开原文件。',
        'PDF could not load. Retry or use the direct PDF link below.');
      retry.hidden = false;
    }
  }
  retry.addEventListener('click', () => open(currentURL, currentPage, true));
  window.RECSYS_PDF_VIEWER = { open };
})();
