# 可引用的公开入口与搜索收录

本仓库发布《推荐系统：工业架构与核心算法》的中文已发布 PDF 与英文翻译预览。英文 PDF 尚待作者与技术审阅，两种语言页码独立。PDF 是正文权威；概念卡、精选问题页、代码页和 Agent 工具用于导航、练习和工程参考。

## 外部文章可引用的稳定链接

- 项目总览（中文）：https://jhljx.github.io/RecSys-Industrial-Book/knowledge-map/
- 项目说明（中文）：https://jhljx.github.io/RecSys-Industrial-Book/README.html
- 项目说明（英文）：https://jhljx.github.io/RecSys-Industrial-Book/README.en.html
- 不依赖 JavaScript 的章节／概念目录：https://jhljx.github.io/RecSys-Industrial-Book/knowledge-map/catalog.html
- PDF 阅读器：https://jhljx.github.io/RecSys-Industrial-Book/knowledge-map/reader.html
- 章节代码目录：https://jhljx.github.io/RecSys-Industrial-Book/knowledge-map/code.html
- 例：双塔召回概念卡：https://jhljx.github.io/RecSys-Industrial-Book/knowledge/concepts/two-tower.html；对应书中出处和代码候选见卡片与静态索引。引用具体书籍论断时还需核对第 10 章 PDF 原页，不能只引代码。

站外技术文章、课程主页或个人主页应按实际内容链接到相关概念卡或章节，而不是批量贴首页；保持准确、披露中文语言与 `[MOCK]` 限制，不购买链接、不制造虚假背书。这里提供可复用入口，**不自动在外部平台发布**。

## 高质量外部引用的补充方式

标题与描述可以在本站修复；高质量外链需要其他网站的真实引用。GitHub 仓库 About 的 Website 应链接到上面的项目总览。站内互链和 IndexNow 通知都不能代替站外引用。

优先在自己维护的技术博客、个人学术主页或已公开的课程材料中，围绕实际讲授或讨论的主题补充相关章节与概念卡链接；有合作关系的课程或社区维护者可以在审阅材料后自行决定是否引用。每个入口应与文章主题相关，具体书中论断仍需附章节 PDF 和页码。发布及联系他人由维护者执行，本仓库不自动发送推广消息。

可按实际使用情况改写以下引用文字：

> 推荐系统全链路的进一步阅读可参考《推荐系统：工业架构与核心算法》的[公开章节与概念目录](https://jhljx.github.io/RecSys-Industrial-Book/knowledge-map/catalog.html)。中文为翻译核对参考版本，英文为翻译预览；概念卡提供对应语言的已发布 PDF 页码，教学代码帮助理解实现与适用条件。

> 关于双塔召回的阅读入口，可查看[双塔召回概念卡](https://jhljx.github.io/RecSys-Industrial-Book/knowledge/concepts/two-tower.html)，再沿卡片所引的第 10 章 PDF 页码核对原书论断；代码示例作为实践参考。

补充引用后记录引用页面 URL、对应本站页面、引用主题与发布时间，再从站长工具的外链报告检查是否被发现。搜索服务重新抓取和评估后才可能更新建议，不将新增一条链接视为已满足高质量外链要求。

## 元数据检查与报告核对

运行 `python3 tools/build_search_pages.py` 和 `python3 tools/build_code_pages.py` 后，用 `python3 tools/check_seo.py` 检查公开文档、导航页与代码页是否具备独立标题和描述。当前检查采用标题至少 50 个字符，短标题补充阅读用途后以 50–60 个字符为目标、描述 150–160 个字符的维护阈值，用于捕捉过短或重复的元数据；这些阈值不是搜索引擎的排名承诺，也不能替代按页面内容审阅。中文标题的显示宽度与英文不同，不为满足英文字符数建议堆砌关键词。描述取自独立编写的公开导航内容；英文概念卡使用定义、核心判断和工程检查，章节地图使用主线与学习产出，短描述补充公开阅读与核查指引，优先保留完整句子并避免截断英文单词；超过上限的段落以省略号标示节选。

源码通过不代表最终 HTML 正确。validate 工作流使用 GitHub Pages 的 Jekyll 构建，再运行 `python3 tools/check_seo.py --site-dir .recsys-site --report /tmp/seo-build.json`，检查每个生成文档及静态页面的实际标签和源数据是否一致。目录 README 对应目录下的 `index.html`；带语言元数据的英文 README 显式声明目录 `permalink`，避免 sitemap 与双语导航指向 404。不要全局开启 `readme_index.with_frontmatter`：插件会再次处理自动生成的 README 页，导致原有目录路由上移。`CONTRIBUTING.md` 显式声明 layout，避免被可选 front matter 插件排除。同一文档的 `source_path` 别名不重复计为独立内容，其他页面的重复描述仍会报错。构建报告作为 `seo-build-audit` 工件保存。 Docker 版 Jekyll action 会在 destination 前添加容器工作区路径，因此 CI 使用工作区相对目录 `.recsys-site`，并用同一路径校验；该隐藏目录已加入 Git 忽略规则。审计器显式排除构建目录，路径不存在时立即报错，避免重复扫描产物或把路径错误逐页展开。

部署成功后，独立的 `deployed-seo` 任务按实际发布提交核对 sitemap 中的 HTML 页面，并额外检查报告示例中的 AGENTS 页；保存 `seo-live-audit` 工件。工作流每天 UTC 01:20（北京时间 09:20）巡检，也支持手动触发；这两种入口先选择最近成功发布的提交，避免拿未部署修改与线上比较。IndexNow 通知必须等待线上审计成功，定时巡检只读取页面，不发送通知。可手动运行 `python3 tools/check_seo.py --live --report /tmp/seo-live.json`。该命令只读取 HTML，不请求重新收录；网络失败、页面缺失、标签异常以及与源数据不一致都会报告，不能把抓取失败算作通过。修改尚未部署时，线上与本地摘要不一致是待发布差异。

validate 在重新生成页面之前检查已提交元数据，生成后再次检查，并核对最终 Jekyll HTML。任一阶段发现标题少于 50 字符、描述不在 150–160 字符范围或独立页面描述重复，检查任务都会失败；大小写或空白变化不能绕过重复描述检查。要禁止失败检查的 PR 合并，仓库管理员还需将 validate 设置为分支保护的必需检查；这些 CI 检查本身不改变 GitHub Pages 的发布设置。

若要核对站长工具给出的受影响页面，将完整 URL 每行一条保存到本地文件，再运行 `python3 tools/check_seo.py --live --urls /tmp/affected-urls.txt --report /tmp/affected-seo.json`。工具只接受本项目的规范页面 URL，按页保留实际标题、描述和错误；下载的报告和站长工具清单无需提交到公开仓库。截图中的 37 个短描述、21 个重复描述、19 个短标题是 77 次页面告警，可能涉及重叠页面；加上站点级外链建议共 78 项，不能推断为 78 个独立页面。

站长工具的汇总 CSV 只给出类型与数量时，不能把汇总数量映射为确定的页面清单。应在工具中查看具体受影响 URL，并与正式部署后的 HTML 源码逐一核对。已经更新的页面仍可能显示上一次抓取的结果；部署后通过 URL Inspection 请求重新抓取，再观察下一轮报告。

## 收录与监测步骤

1. 仓库当前在 GitHub Pages 的项目路径 `/RecSys-Industrial-Book/` 下。生成器 `python3 tools/build_search_pages.py` 更新静态目录与 `sitemap.xml`；GitHub Pages 正式部署后访问 https://jhljx.github.io/RecSys-Industrial-Book/sitemap.xml ，核对 XML 和示例 URL 状态。
2. 在 Google Search Console 验证 `https://jhljx.github.io/RecSys-Industrial-Book/` URL 前缀资源并提交上述完整 sitemap 地址；在 Bing Webmaster Tools 验证站点并提交同一 sitemap。`google24bd46984e7fcbf2.html` 是仓库中已有的验证文件，但不代表当前账号已完成验证；不主动操作账号。
3. 因 GitHub Pages 是 `jhljx.github.io` 共享域名，**项目内 `robots.txt` 不能充当域名根路径 `/robots.txt`**；没有该域名根站点的控制权时不要写无效的项目级规则。sitemap 仍可直接提交及外部引用。
4. 定期检查索引覆盖、英文/中文搜索词、点击和展示量；抽样用中英文问题核查 AI 回答是否找到**具体的原始页面与 PDF 页码**。这些是可观察指标，不保证排序或 AI 引用。
5. 新发布 PDF/章节/概念或代码后重新生成站点数据、代码页和静态目录与 sitemap，跑测试与公开边界检查，再手动审阅提交；本地生成不等于线上已更新。

## Bing / Copilot 与 IndexNow

- Bing Webmaster Tools 中验证本项目站点后提交完整地址 `https://jhljx.github.io/RecSys-Industrial-Book/sitemap.xml`，用 URL Inspection 抽查知识地图、静态目录和代表性概念页；AI Performance（若账户可用）用于观察引用趋势，而非保证 Copilot 引用。可用中英文问题分别核查 AI 引用是否指向概念卡、章节地图和准确 PDF 页码。
- Copilot 引用优化先看 **AI Performance → Pages / Grounding Queries**：记录被引用的具体页面及查询主题。若暂时无数据，先用 URL Inspection 判断是否可索引；引用数据有处理延迟且与搜索点击不同，不把短期变化归因于单次改动。按真实问题抽样，例如“双塔召回如何控制采样偏差”“ANN 索引如何权衡延迟与召回”“特征更新快但线上仍滞后怎么办”“推荐链路超时如何降级”。检查回答是否引用准确概念卡和 PDF 页、是否误将教学代码当原书论断。只针对表现薄弱且有已发布书稿依据的页面深化内容，不批量扩写概念卡。参见 [Bing AI Performance 官方说明](https://www.bing.com/webmasters/help/ai-performance-9f8e7d6c)。
- IndexNow 的公开密钥文件位于项目根目录 `9d4390e1830e48f0b4d52fb03d1a4b2c.txt`；因本站在 GitHub Pages 项目子路径下，通知必须携带 `keyLocation=https://jhljx.github.io/RecSys-Industrial-Book/9d4390e1830e48f0b4d52fb03d1a4b2c.txt`，只用于本项目路径内的 URL。密钥用于公开所有权验证，不是保密 API 凭据；不要借它通知同域名下别的项目。
- `.github/workflows/indexnow.yml` 在成功的 legacy Pages 构建事件后读取相邻的成功构建提交，`tools/notify_indexnow.py` 只通知 sitemap 中新增、更新或删除的公开 URL；先核对线上密钥和完整 sitemap 与构建提交一致，再向 Bing 的 IndexNow 接口发送。不会在本地生成、PR 或仅推送未部署的文件时通知。异常与非 200/202 状态要查看 Actions 日志；202 表示密钥验证待完成，200/202 都不是收录承诺。
- 手工预览本次相邻构建差异：`python3 tools/notify_indexnow.py --before <上一成功构建SHA> --after <当前成功构建SHA>`。初次启用没有前一次成功构建记录时不会批量推送旧 URL；继续依赖 sitemap 与内链。手动重跑 workflow 只用于构建已成功、自动事件漏报的情况，不要对未更新内容反复发送。

## GEO 构建与内容维护

- `python3 tools/build_geo.py` 从公开概念卡、`editions/manifest.json` 与精选问题元数据生成 `_data/geo_zh.json`、`_data/geo_en.json` 和共享双语链接表 `_data/geo_pairs.json`、中英文问题页及静态 HTML 的 JSON-LD / hreflang；不读取 PDF 提取文本，不生成整章摘要。`build_search_pages.py` 与 `build_english_pages.py` 已接入此步骤。更新后运行完整仓库测试、公开边界及 SEO 检查。
- 六个精选主题覆盖召回、索引、特征、服务、链路一致性和时长建模。问题入口：[中文问题页](../knowledge-map/questions.html)、[English questions](../knowledge-map/en/questions.html)。`knowledge/geo-questions.json` 使用稳定问题 ID、关联概念 ID 和中英文独立撰写内容；保留问题标题、直接结论、本书依据、可选对比表与工程检查。对比表和检查明确标为扩展说明。新增问题须核对 PDF 原页，不能直接复制模型给出的技术断言或任意量化延迟。
- 个别术语卡生成 `DefinedTerm` 与 `TechArticle`；静态目录生成 `DefinedTermSet`。书籍入口标记 `Book`、已发布 `Chapter` 与 `ItemList`，英文 Book 关联 `translationOfWork`。不虚构 ISBN、出版社、发布日期或审阅状态；当前没有统一可追溯修改日期，因此不使用生成当天作为 `dateModified`。
- 真实翻译对应页面在 HTML 源码和 sitemap 中互设 `zh-Hans`、`en` 与 `x-default`；无译文、课程跳转和页码片段不冒充对应译页。静态标记供抓取使用，现有语言切换仍负责本地浏览。`llms.txt` 区分语言入口；`llms.txt` 提供精选英文概念的规范 HTML 与英文分章 PDF 页链接；`llms-full.txt` 提供对应的中英文引用锚点，不批量拼接概念正文。
- `FAQPage` 的问题与回答必须可见且与页面一致。JSON-LD 描述内容语义，不意味着会获得富结果或优先引用；Google 的 FAQ 富结果资格受限，参见 [FAQPage 文档](https://developers.google.com/search/docs/appearance/structured-data/faqpage) 和 [AI 搜索功能说明](https://developers.google.com/search/docs/appearance/ai-features)。不要把结构化标记数量当作引用效果。
- 域名根路径 `/robots.txt` 才能控制爬虫。`OAI-SearchBot` 与训练用途爬虫不是同一种权限；`Google-Extended` 也不是 Google Search 抓取开关。若要调整，先查看根站点的实际规则和各平台文档：[OpenAI crawlers](https://platform.openai.com/docs/bots)、[Google crawlers](https://developers.google.com/search/docs/crawling-indexing/overview-google-crawlers)。本项目不创建无效的项目级 robots，也不替维护者扩大训练抓取授权。
- 上线后记录中英文测试问题、查询日期、引擎、实际引用 URL、PDF 页码与回答准确性。对比多次观测及站长工具数据；本地检查通过、IndexNow 接收、搜索收录与 AI 引用是不同结果。

GEO 数据使用原生 JSON-LD 对象，Liquid 通过 `jsonify` 并转义 HTML 脚本边界字符输出。语言拆分便于维护，共享链接与仅保留真实源文件路由减少重复；Jekyll 仍加载所有 `_data`，不以拆分本身声称构建加速。术语目录引用各概念页的 `#term` 实体，不再重复内嵌全部定义。课程页使用 `Course`，英文课程的 `LearningResource` 链接只指向页面可见的单元。

`llms-full.txt` 的导航头与精选段落均由 `tools/build_geo.py` 生成。完整章节和概念索引使用公网绝对 URL，逐章入口由已发布章节元数据生成；它不重复展开全部概念正文。本地 Agent 命令单独说明需克隆仓库后运行。`python3 tools/check_geo_discovery.py` 校验两个 llms 文件的本地对应资产、章节锚点和真实 PDF 页码范围；此检查已接入 validate，保证生成后的链接可追溯，但不能代替上线后的抓取与引用观察。

概念引用表的 `canonical` 是对应语言的概念 HTML；`citation.pdf`、`citation.page` 和 `citation.url` 使用分章 PDF 的实际坐标，并与阅读器元数据一致。合订本与分章、中文与英文页码不得互换。概念卡的作者采用 `CITATION.cff` 已声明的 RecSys-Industrial-Book contributors；书籍作者保留原书署名，不推断出版社。没有统一可靠的内容更新时间，不填生成时间、文件 mtime 或未经审阅的 `dateModified`。

## 页面入口与孤立页检查

页面不必全部出现在首页，但读者应能从网站入口沿导航链接到达。静态章节与概念索引也提供案例、评测、代码依赖、本地预览、搜索发现指南和更新记录的入口；英文课程页链接到各路径的说明页。

运行 `python3 tools/check_site_reachability.py` 检查公开阅读页面的完整可达性，包括没有入链的页面和相互链接但与网站入口断开的页面组。检查覆盖 Pages 与本地文件路由，识别代码目录和语言切换脚本生成的导航链接；canonical、hreflang、sitemap 和 llms 清单不算读者导航入口。机器指令、Skills、构建模板与测试文件不属于阅读页面范围。此项检查已加入 validate，不依赖字体、屏幕宽度或网络请求；它验证本地导航结构，线上结果仍须等部署后核对。
