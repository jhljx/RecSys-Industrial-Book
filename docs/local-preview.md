# 本地站点预览

直接打开 `knowledge-map/index.html` 可离线使用知识地图、章节阅读器与代码目录；页面中的文档链接会指向原始 Markdown。若想检查和 GitHub Pages 相近的文档排版与目录 URL，可以在已安装 Ruby/Jekyll 的本机，从仓库根目录启动 Jekyll：

```bash
preview_dir=$(mktemp -d /tmp/recsys-site.XXXXXX)
jekyll serve --baseurl /RecSys-Industrial-Book --destination "$preview_dir"
```

在浏览器打开 `http://127.0.0.1:4000/RecSys-Industrial-Book/knowledge-map/`，检查概念页、`/templates/`、子项目目录和章节 PDF。预览输出写在临时目录，不进入仓库。使用 `python3 tools/check_seo.py --site-dir "$preview_dir" --report /tmp/seo-preview.json` 核对最终 HTML 的标题与描述。本地构建需包含 GitHub Pages 使用的 README 目录索引及无 front matter 的 Markdown 支持，避免把依赖差异误判为页面缺失。

Jekyll 是可选的本地预览依赖；持续集成会构建 GitHub Pages HTML 并检查元数据，Pages 构建成功后再核对线上 sitemap 页面。若没有 Jekyll，继续用 `file://` 查看静态知识地图，文档显示 Markdown 原文；源码 SEO 检查仍可运行，但不能代替构建产物或线上检查。
