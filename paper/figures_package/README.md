# CoVoI Paper Figures Package (`paper/figures_package/`)

本目录汇总论文（正文 Fig 1–4 + 补充材料 Fig S1–S2，共 6 张图、13 个子图）所需的全部独立图表资产，分为三部分：

## 1. `1_figures/` — 图本身（可直接插稿与预览）
- `en/`: 英文 IJCAI 2027 投稿版（每张图含矢量 `.pdf` + 300dpi 高清 `.png`）
- `zh/`: 中文审阅版（每张图含矢量 `.pdf` + 300dpi 高清 `.png`）

## 2. `2_editable/` — 可编辑文件（支持二次排版与重绘）
- `svg_en/` 与 `svg_zh/`: 保留可编辑文字节点（`svg.fonttype = 'none'`）的矢量 `.svg` 文件，可直接拖入 **Adobe Illustrator / Inkscape / Figma / PowerPoint** 修改字体、位置、配色或标注。
- `scripts/`: 原始绘图脚本 `generate_paper_assets_en.py`、`generate_paper_assets_zh.py` 及配色/字号规范库 `nature_style.py`。
- `data_csv/`: 全部 12 份按子图拆分的精确原始数据 `.csv`（UTF-8 BOM，Excel / Origin / GraphPad Prism / Python 可直接打开重绘）。

## 3. `3_figure_data_descriptions/` — 描述图中数据的文本
- `ALL_FIGURES_DATA_SUMMARY.md`: 全部 6 张图的数据总览（中英文图注、坐标轴含义、逐点精确数值表与核心结论）。
- `fig1_description.md` ~ `figS2_description.md`: 按单图拆分的独立数据说明文本。
