# 可引用的公开入口与搜索收录

本仓库发布的是中文书稿《推荐系统：工业架构与核心算法》。PDF 是正文权威；概念卡、代码页和 Agent 工具用于导航、练习和工程参考，不是英文版正文或生产级实现。

## 外部文章可引用的稳定链接

- 项目总览（中文）：https://jhljx.github.io/RecSys-Industrial-Book/knowledge-map/
- 项目总览（英文，书稿仍为中文）：https://jhljx.github.io/RecSys-Industrial-Book/README.en.html
- 不依赖 JavaScript 的章节／概念目录：https://jhljx.github.io/RecSys-Industrial-Book/knowledge-map/catalog.html
- PDF 阅读器：https://jhljx.github.io/RecSys-Industrial-Book/knowledge-map/reader.html
- 章节代码目录：https://jhljx.github.io/RecSys-Industrial-Book/knowledge-map/code.html
- 例：双塔召回概念卡：https://jhljx.github.io/RecSys-Industrial-Book/knowledge/concepts/two-tower.html；对应书中出处和代码候选见卡片与静态索引。引用具体书籍论断时还需核对第 10 章 PDF 原页，不能只引代码。

站外技术文章、课程主页或个人主页应按实际内容链接到相关概念卡或章节，而不是批量贴首页；保持准确、披露中文语言与 `[MOCK]` 限制，不购买链接、不制造虚假背书。这里提供可复用入口，**不自动在外部平台发布**。

## 高质量外部引用的补充方式

标题与描述可以在本站修复；高质量外链需要其他网站的真实引用。GitHub 仓库 About 的 Website 应链接到上面的项目总览。站内互链和 IndexNow 通知都不能代替站外引用。

优先在自己维护的技术博客、个人学术主页或已公开的课程材料中，围绕实际讲授或讨论的主题补充相关章节与概念卡链接；有合作关系的课程或社区维护者可以在审阅材料后自行决定是否引用。每个入口应与文章主题相关，具体书中论断仍需附章节 PDF 和页码。发布及联系他人由维护者执行，本仓库不自动发送推广消息。

可按实际使用情况改写以下引用文字：

> 推荐系统全链路的进一步阅读可参考《推荐系统：工业架构与核心算法》的[公开章节与概念目录](https://jhljx.github.io/RecSys-Industrial-Book/knowledge-map/catalog.html)。书稿为中文；概念卡提供已发布 PDF 页码，教学代码帮助理解实现与适用条件。

> 关于双塔召回的阅读入口，可查看[双塔召回概念卡](https://jhljx.github.io/RecSys-Industrial-Book/knowledge/concepts/two-tower.html)，再沿卡片所引的第 10 章 PDF 页码核对原书论断；代码示例作为实践参考。

补充引用后记录引用页面 URL、对应本站页面、引用主题与发布时间，再从站长工具的外链报告检查是否被发现。搜索服务重新抓取和评估后才可能更新建议，不将新增一条链接视为已满足高质量外链要求。

## 元数据检查与报告核对

运行 `python3 tools/build_search_pages.py` 和 `python3 tools/build_code_pages.py` 后，用 `python3 tools/check_seo.py` 检查公开文档、导航页与代码页是否具备独立标题和描述。当前检查采用标题至少 30 个字符、描述 80–155 个字符的维护阈值，用于捕捉过短或重复的元数据；这些阈值不是搜索引擎的排名承诺，也不能替代按页面内容审阅。

站长工具的汇总 CSV 只给出类型与数量时，不能把汇总数量映射为确定的页面清单。应在工具中查看具体受影响 URL，并与正式部署后的 HTML 源码逐一核对。已经更新的页面仍可能显示上一次抓取的结果；部署后通过 URL Inspection 请求重新抓取，再观察下一轮报告。

## 收录与监测步骤

1. 仓库当前在 GitHub Pages 的项目路径 `/RecSys-Industrial-Book/` 下。生成器 `python3 tools/build_search_pages.py` 更新静态目录与 `sitemap.xml`；GitHub Pages 正式部署后访问 https://jhljx.github.io/RecSys-Industrial-Book/sitemap.xml ，核对 XML 和示例 URL 状态。
2. 在 Google Search Console 验证 `https://jhljx.github.io/RecSys-Industrial-Book/` URL 前缀资源并提交上述完整 sitemap 地址；在 Bing Webmaster Tools 验证站点并提交同一 sitemap。`google24bd46984e7fcbf2.html` 是仓库中已有的验证文件，但不代表当前账号已完成验证；不主动操作账号。
3. 因 GitHub Pages 是 `jhljx.github.io` 共享域名，**项目内 `robots.txt` 不能充当域名根路径 `/robots.txt`**；没有该域名根站点的控制权时不要写无效的项目级规则。sitemap 仍可直接提交及外部引用。
4. 定期检查索引覆盖、英文/中文搜索词、点击和展示量；抽样用中英文问题核查 AI 回答是否找到**具体的原始页面与 PDF 页码**。这些是可观察指标，不保证排序或 AI 引用。
5. 新发布 PDF/章节/概念或代码后重新生成站点数据、代码页和静态目录与 sitemap，跑测试与公开边界检查，再手动审阅提交；本地生成不等于线上已更新。

## Bing / Copilot 与 IndexNow

- Bing Webmaster Tools 中验证本项目站点后提交完整地址 `https://jhljx.github.io/RecSys-Industrial-Book/sitemap.xml`，用 URL Inspection 抽查知识地图、静态目录和代表性概念页；AI Performance（若账户可用）用于观察引用趋势，而非保证 Copilot 引用。可用中英文问题分别核查 AI 引用是否指向概念卡、章节地图和准确 PDF 页码。
- Copilot 引用优化先看 **AI Performance → Pages / Grounding Queries**：记录被引用的具体页面及查询主题。若暂时无数据，先用 URL Inspection 判断是否可索引；引用数据有处理延迟且与搜索点击不同，不把短期变化归因于单次改动。按真实问题抽样，例如“双塔召回如何控制采样偏差”“ANN 索引如何权衡延迟与召回”“特征更新快但线上仍滞后怎么办”“推荐链路超时如何降级”。检查回答是否引用准确概念卡和 PDF 页、是否误将教学代码当原书论断。只针对表现薄弱且有已发布书稿依据的页面深化内容，不批量扩写 97 张卡。参见 [Bing AI Performance 官方说明](https://www.bing.com/webmasters/help/ai-performance-9f8e7d6c)。
- IndexNow 的公开密钥文件位于项目根目录 `9d4390e1830e48f0b4d52fb03d1a4b2c.txt`；因本站在 GitHub Pages 项目子路径下，通知必须携带 `keyLocation=https://jhljx.github.io/RecSys-Industrial-Book/9d4390e1830e48f0b4d52fb03d1a4b2c.txt`，只用于本项目路径内的 URL。密钥用于公开所有权验证，不是保密 API 凭据；不要借它通知同域名下别的项目。
- `.github/workflows/indexnow.yml` 在成功的 legacy Pages 构建事件后读取相邻的成功构建提交，`tools/notify_indexnow.py` 只通知 sitemap 中新增、更新或删除的公开 URL；先核对线上密钥和完整 sitemap 与构建提交一致，再向 Bing 的 IndexNow 接口发送。不会在本地生成、PR 或仅推送未部署的文件时通知。异常与非 200/202 状态要查看 Actions 日志；202 表示密钥验证待完成，200/202 都不是收录承诺。
- 手工预览本次相邻构建差异：`python3 tools/notify_indexnow.py --before <上一成功构建SHA> --after <当前成功构建SHA>`。初次启用没有前一次成功构建记录时不会批量推送旧 URL；继续依赖 sitemap 与内链。手动重跑 workflow 只用于构建已成功、自动事件漏报的情况，不要对未更新内容反复发送。
