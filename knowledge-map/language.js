/* Explicit language switches; untranslated content is never labeled as translated. */
(() => {
  'use strict';
  const root = new URL('../', document.currentScript.src);
  const registry = window.LANGUAGE_ROUTES || {};
  const local = location.protocol === 'file:';
  const siteURL = path => {
    const target = new URL(path, root);
    if (!local && target.pathname.endsWith('.md')) {
      target.pathname = path !== 'README.md' && target.pathname.endsWith('/README.md')
        ? target.pathname.replace(/README\.md$/, '') : target.pathname.replace(/\.md$/, '.html');
    }
    return target;
  };
  const requested = new URLSearchParams(location.search).get('source');
  if (document.getElementById('original-source')) {
    const row = Object.hasOwn(registry, requested) ? registry[requested] : null;
    if (row) {
      document.getElementById('original-source').href = siteURL(row.zh).href;
      document.getElementById('translation-source').textContent = `The English translation of ${requested} is not yet available. Open the original Chinese page below.`;
    }
    return;
  }
  if (!location.href.startsWith(root.href)) return;
  const current = decodeURIComponent(location.pathname.slice(root.pathname.length));
  const matches = path => {
    const url = siteURL(path);
    if (url.hash && location.hash !== url.hash) return false;
    const source = decodeURIComponent(url.pathname.slice(root.pathname.length));
    return current === source || current === source.replace(/index\.html$/, '') ||
      (current === source.replace(/README\.md$/, '') && source.endsWith('/README.md'));
  };
  let key = Object.keys(registry).find(key => matches(registry[key].zh));
  const english = document.documentElement.lang.toLowerCase().startsWith('en');
  if (english) key = Object.keys(registry).find(key => !registry[key].en.includes('?') && matches(registry[key].en));
  if (english && current === 'knowledge-map/en/courses.html') {
    key = location.hash === '#graduate' ? 'learning-paths/graduate.md' : 'learning-paths/new-engineer.md';
  }
  if (!key) return;
  const row = registry[key];
  const anchor = document.createElement('a');
  anchor.className = 'language-switch'; anchor.dataset.languageSwitch = 'true';
  anchor.lang = english ? 'zh-CN' : 'en'; anchor.textContent = english ? '简体中文' : 'English';
  const target = siteURL(english ? row.zh : row.en);
  // English PDFs have independent pagination; keep chapter identity and reset the page.
  if (key === 'knowledge-map/reader.html') {
    const chapter = /^#ch(\d+)/.exec(location.hash)?.[1];
    if (chapter) target.hash = `ch${chapter}&page=1`;
  } else if (!target.search && !target.hash && current !== 'knowledge-map/en/courses.html' && key !== 'knowledge-map/index.html' && key !== 'knowledge-map/catalog.html') {
    target.hash = location.hash;
  }
  anchor.href = target.href;
  const nav = document.querySelector('.site-header nav') || document.querySelector('.site-header');
  if (nav) {
    const existing = nav.querySelector(`a[lang="${anchor.lang}"]`);
    const control = existing || anchor;
    if (existing) { existing.href = anchor.href; existing.dataset.languageSwitch = 'true'; }
    else nav.append(anchor);
    if (key === 'knowledge-map/reader.html') window.addEventListener('hashchange', () => {
      const chapter = /^#ch(\d+)/.exec(location.hash)?.[1];
      const destination = siteURL(english ? row.zh : row.en);
      if (chapter) destination.hash = `ch${chapter}&page=1`;
      control.href = destination.href;
    });
  }
})();
