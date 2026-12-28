/* Generated English UI; edit locales/en/map-ui.json. */
/* Separate editorial taxonomy from the prerequisite dependency graph. Markmap handles layout and pan/zoom. */
(() => {
  'use strict';
  const data = window.KNOWLEDGE_MAP;
  const select = document.getElementById('paper-chapter');
  const svg = document.getElementById('paper-map-view');
  const detail = document.getElementById('paper-detail');
  if (!data || !select || !svg || !detail) return;
  const chapters = new Map(data.chapters.map(row => [row.number, row]));
  const concepts = new Map(data.concepts.map(row => [row.id, row]));
  const papers = data.papers || [];
  const hierarchy = data.paperHierarchy || {};
  const chapterNumbers = [...new Set(papers.map(row => row.chapter))].sort((a, b) => a - b);
  const escapeHTML = text => String(text).replace(/[&<>"']/g, char => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[char]));
  const siteHref = href => location.protocol === 'file:' ? href : href.replace(/\.md(?=#|$)/, '.html');
  const addLink = (label, href) => { const a = document.createElement('a'); a.textContent = label; a.href = siteHref(href); detail.append(a); };
  chapterNumbers.forEach(number => {
    const option = document.createElement('option');
    option.value = String(number); option.textContent = `Chapter ${number} · ${chapters.get(number).title}`;
    select.append(option);
  });
  if (!chapterNumbers.length) {
    document.getElementById('paper-count').textContent = 'No curated representative paper methods yet.';
    return;
  }
  if (!window.markmap || !window.markmap.Markmap) {
    document.getElementById('paper-count').textContent = 'The map component did not load. Chapter PDFs remain available in the catalog.';
    return;
  }
  let mm;
  let selected = new Map();
  let selectedGroups = new Map();
  const node = (content, children = [], payload = {}) => ({content: escapeHTML(content), children, payload});
  function showPaper(paper) {
    detail.replaceChildren();
    const label = document.createElement('span'); label.className = 'overline'; label.textContent = 'Representative paper method / Book evidence'; detail.append(label);
    const title = document.createElement('h3'); title.textContent = paper.method; detail.append(title);
    const full = document.createElement('p'); full.textContent = paper.title; detail.append(full);
    const citation = document.createElement('p'); citation.className = 'citation'; citation.textContent = `English preview, Chapter ${paper.chapter}: PDF pages ${paper.pages[0]}–${paper.pages[1]}.`; detail.append(citation);
    addLink('Read cited English PDF pages ↗', `./reader.html#ch${paper.chapter}&page=${paper.pages[0]}`);
    const related = document.createElement('p'); related.textContent = 'Related concepts: ' + paper.concepts.map(id => concepts.get(id).title).join('、'); detail.append(related);
    paper.concepts.forEach(id => addLink(`Open concept guide · ${concepts.get(id).title} ↗`, concepts.get(id).url));
    const practice = document.createElement('p'); practice.textContent = 'For design and reproduction, fix objectives, samples, and serving budgets before checking concept guides and chapter code. Paper links provide extended reading.'; detail.append(practice);
    if (paper.url) addLink('Original paper (extended guidance) ↗', paper.url);
  }
  function showConcept(concept, group) {
    detail.replaceChildren();
    const label = document.createElement('span'); label.className = 'overline';
    label.textContent = 'Overview concept / method grouping'; detail.append(label);
    const title = document.createElement('h3'); title.textContent = concept.title; detail.append(title);
    const definition = document.createElement('p'); definition.textContent = concept.definition; detail.append(definition);
    const summary = document.createElement('p'); summary.textContent = concept.summary; detail.append(summary);
    addLink('Open concept guide ↗', concept.url);
    const count = document.createElement('p'); count.className = 'citation';
    count.textContent = `This branch contains ${group.papers.length} paper methods; click a circle to fold or expand.`;
    detail.append(count);
  }
  async function render() {
    const number = Number(select.value);
    const rows = papers.filter(paper => paper.chapter === number);
    selected = new Map(rows.map(paper => [paper.id, paper]));
    // Expanded trees need enough vertical room for readable method labels.
    svg.style.height = `${Math.max(620, Math.min(1600, 200 + rows.length * 35))}px`;
    const groups = hierarchy[number] || [];
    selectedGroups = new Map(groups.map(group => [group.concept, group]));
    document.getElementById('paper-count').textContent = `${groups.length} overview concepts · ${rows.length} paper methods`;
    const branches = groups.map(group => {
      const items = group.papers.map(id => node(selected.get(id).method, [], {paperId: id}));
      // Only representative papers belong at the leaf level. Supporting concept
      // cards remain in the concept graph and paper details, never as paper leaves.
      return node(concepts.get(group.concept).title, items, {conceptId: group.concept});
    });
    const tree = node(`Chapter ${number} · ${chapters.get(number).title}`, branches);
    try {
      if (mm) { await mm.setData(tree); await mm.fit(); }
      else {
      mm = window.markmap.Markmap.create(svg, {
        color: node => ['#9b3924', '#546d73', '#6b675e'][Math.min((node.state?.depth || 1) - 1, 2)], colorFreezeLevel: 2,
        initialExpandLevel: -1, maxWidth: 240, spacingHorizontal: 100, spacingVertical: 14,
        duration: 240, maxInitialScale: 1.4
      });
      await mm.setData(tree); await mm.fit();
      }
    } catch (error) { document.getElementById('paper-count').textContent = `Map rendering failed: ${error.message}`; console.error(error); }
    detail.replaceChildren();
    const label = document.createElement('span'); label.className = 'overline'; label.textContent = 'Chapter method overview'; detail.append(label);
    const title = document.createElement('h3'); title.textContent = `${groups.length} overview concepts`; detail.append(title);
    const list = document.createElement('ul'); list.className = 'paper-branch-list';
    for (const group of groups) {
      const item = document.createElement('li');
      item.textContent = `${concepts.get(group.concept).title} · ${group.papers.length} papers`;
      list.append(item);
    }
    detail.append(list);
    const hint = document.createElement('p'); hint.textContent = 'Methods start expanded. Select a name for PDF pages and method-specific concept cards. Edges show grouping only.'; detail.append(hint);
  }
  svg.addEventListener('click', event => {
    const group = event.target.closest('g.markmap-node');
    const payload = group && window.d3.select(group).datum()?.payload;
    if (payload?.paperId) showPaper(selected.get(payload.paperId));
    else if (payload?.conceptId) showConcept(concepts.get(payload.conceptId), selectedGroups.get(payload.conceptId) || {papers: []});
  });
  select.addEventListener('change', render);
  select.value = String(chapterNumbers.includes(20) ? 20 : chapterNumbers[0]);
  render();
})();
