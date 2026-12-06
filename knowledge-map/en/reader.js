/* English reader with explicit Chinese fallback and independent edition pagination. */
(() => {
  'use strict';
  const rows = window.ENGLISH_EDITIONS || [];
  const documents = window.LANGUAGE_ROUTES || {};
  const $ = id => document.getElementById(id);
  if (!rows.length) { $('reader-status').textContent = 'No released chapters are available.'; return; }
  const link = (path, page) => '../../' + path.split('/').map(encodeURIComponent).join('/') + `#page=${page}&view=FitH`;
  const selection = () => {
    const match = /^#ch(\d+)(?:&page=(\d+))?$/.exec(location.hash);
    const page = Number(match?.[2]) || 1;
    return {row: rows.find(row => row.number === Number(match?.[1])) || rows[0], page: Number.isSafeInteger(page) && page > 0 ? page : 1};
  };
  for (const row of rows) {
    const a = document.createElement('a'); a.href = `#ch${row.number}&page=1`;
    a.dataset.chapter = String(row.number); a.textContent = `Chapter ${row.number}: ${row.title}${row.pdf ? '' : ' — Chinese PDF'}`;
    const item = document.createElement('li'); item.append(a); $('chapter-list').append(item);
  }
  $('chapter-count').textContent = `${rows.length} chapters · In published chapter order`;
  const adjacent = (id, row) => {
    const anchor = $(id);
    if (row) { anchor.href = `#ch${row.number}&page=1`; anchor.removeAttribute('aria-disabled'); }
    else { anchor.removeAttribute('href'); anchor.setAttribute('aria-disabled', 'true'); }
  };
  const render = () => {
    const {row, page} = selection();
    $('chapter-title').textContent = `Chapter ${row.number}: ${row.title}`;
    $('reader-status').textContent = row.pdf
      ? `${row.status === 'reviewed' ? 'Reviewed English translation' : 'English translation preview awaiting author review'} · PDF page ${page}`
      : `English translation not yet available. Displaying the original Chinese PDF · page ${page}.`;
    const href = link(row.pdf || row.source_pdf, page);
    if (window.RECSYS_PDF_VIEWER) window.RECSYS_PDF_VIEWER.open(href, page);
    else if ($('pdf-frame').getAttribute('src') !== href) $('pdf-frame').src = href;
    $('pdf-frame').title = `${row.pdf ? 'English' : 'Chinese'} PDF: ${row.title}`;
    $('direct-pdf').href = href; $('direct-pdf').textContent = `Open ${row.pdf ? 'English' : 'Chinese'} PDF`;
    $('page-number').value = String(page);
    const index = rows.indexOf(row);
    adjacent('previous', rows[index - 1]); adjacent('next', rows[index + 1]);
    const source = `knowledge/chapters/ch${String(row.number).padStart(2, '0')}.md`;
    const guide = documents[source];
    const guidePath = guide ? '../../' + guide.en : './map.html';
    $('chapter-map').href = location.protocol === 'file:' ? guidePath : guidePath.replace(/\.md(?=#|$)/, '.html');
    $('chapter-map').textContent = guide?.translated ? 'English chapter reading map ↗' : 'Chapter reading map availability ↗';
    $('chapter-list').querySelectorAll('a').forEach(a => {
      if (Number(a.dataset.chapter) === row.number) a.setAttribute('aria-current', 'page');
      else a.removeAttribute('aria-current');
    });
    document.title = `${row.title} | English Edition PDF Reader`;
  };
  $('page-form').addEventListener('submit', event => {
    event.preventDefault(); const page = Number($('page-number').value);
    if (!Number.isSafeInteger(page) || page < 1) return;
    const target = `#ch${selection().row.number}&page=${page}`;
    if (location.hash === target) render();
    else location.hash = target;
  });
  window.addEventListener('hashchange', render); render();
})();
