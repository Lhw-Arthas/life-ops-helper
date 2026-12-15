# CLAUDE.md - 寿险保全运维助手开发与云端打包规范

## 1. 环境与核心红线
- **开发与验证模式**：当前本地机器没有安装 Python 环境。Claude Code **严禁在本地执行任何 `python`、`pip` 或 `build.bat` 命令**；仅编写和检查源代码、配置文件与 GitHub Actions 工作流，安装、测试和打包均交由 GitHub Actions 云端执行。
- **应用绝对离线**：桌面应用运行时不得发起任何外部网络请求，不得调用 LLM API。规则匹配、实体提取、TF-IDF 与语义向量推理均在本地完成。仅允许 GitHub Actions 构建作业从 HuggingFace 下载本项目指定的静态模型文件；不得在应用运行时下载或更新模型。
- **依赖与体积控制**：允许 Python 标准库及 `pyyaml`、`jinja2`、`openpyxl`、`pyinstaller`、`onnxruntime`、`numpy`、`tokenizers`。**严禁引入 `torch`、`transformers`、`pandas`、`scikit-learn`** 等依赖，发布 ZIP 体积目标控制在 100MB 以内；云端构建后检查并报告实际压缩包大小。
- **外置目录与热更新**：通过 `getattr(sys, 'frozen', False)` 判断运行环境，基于 `os.path.dirname(sys.executable)`（打包后）或脚本目录动态定位同级的 `config/`、`data/` 和 `models/`。模型文件放在 `models/bge-small-zh-int8/`，语义索引放在 `data/semantic_index.npz`；配置和模型不得硬编码进程序二进制。
- **数据防泄露安全**：`.gitignore` 必须排除本地真实台账、TF-IDF/语义索引及本地下载的模型文件。

## 2. 业务数据结构与清洗规范
- **标准 11 列表头**：
  `运维号,所属机构,回复时间,处理人,所属系统,请求类型,是否涉及客户敏感信息提取,日志意见,标题,详述,状态`
- **Excel (`.xlsx`) 脏数据防御**：
  1. 读取 `.xlsx` 时自动扫描前 10 行，找到同时包含 `运维号` 和 `日志意见` 的行作为表头，并清除表头首尾空白字符。
  2. 数字单元格转字符串并剔除末尾多余 `.0`；日期时间统一格式化为 `YYYY-MM-DD HH:MM:SS` 或 `HH:MM:SS`。
  3. 使用 `openpyxl` 读写 `.xlsx`，兼容 `.csv`（`UTF-8-SIG` / `GB18030`）。
  4. 若 `data/history_tickets.xlsx` 不存在，启动时自动创建带标准 11 列表头的空工作簿。
- **多记录按单聚合**：同一 `运维号` 的流转记录应聚合展示完整时间线；以 `回复时间` 最新记录作为主记录和历史匹配标准答案。
- **敏感信息合规熔断**：敏感标识为 `1`、`是` 或 `TRUE`（忽略大小写和空格）时显示红色警告条“⚠️ 涉及客户敏感信息，严禁明文导出！”，生成的排查 SQL 头部附加脱敏提示注释。

## 3. 代码模块与 GUI 规范 (`tkinter`)
- 模块：`main.py`（GUI）、`core/excel_io.py`（Excel/CSV）、`core/engine.py`（规则、TF-IDF 与混合检索）、`core/semantic.py`（ONNX Runtime CPU 语义推理和语义索引）。
- 使用三标签页：日常工作台、可视化规则配置、历史台账与本地训练中心。保留现有导入、聚合、实体模板、敏感信息警告、规则编辑、历史导入与建议等功能。
- 语义模型使用 `models/bge-small-zh-int8/model_quantized.onnx` 与 `tokenizer.json`。ONNX Runtime 显式设置 `intra_op_num_threads = 2`，限制 CPU 占用；最大序列长度 256，执行 Mean Pooling 和 L2 归一化。
- 若语义模型或运行库缺失/加载失败，应用必须无致命错误启动，并退化到 TF-IDF 检索。语义向量索引保存在 `data/semantic_index.npz`，与运维号对应；索引读写须使用安全、不依赖 pickle 的格式。
- 切换工单时先暂停实体变量监听、清空旧实体并填充新工单实体；模板上下文需为所有提取器和额外变量提供默认空值。索引需缓存于内存，不得每次选工单重复读盘。
- 本地训练中心同时构建 TF-IDF 与语义索引；耗时操作不得阻塞 GUI。混合排序使用 `0.35 * tfidf_score + 0.65 * semantic_score`，语义不可用时仅使用 TF-IDF。

## 4. 云端 CI/CD 打包规范 (`.github/workflows/build.yml`)
- 使用 `windows-latest`、Python 3.11，支持 `main`、`v*` 标签和 `workflow_dispatch`。
- 云端安装允许的依赖，执行模块语法与导入 Smoke Test，初始化空历史模板。
- 构建阶段仅从 `Xenova/bge-small-zh-v1.5` 下载 `onnx/model_quantized.onnx` 和 `tokenizer.json` 到发布目录的 `models/bge-small-zh-int8/`；应用运行时不联网。
- 使用 PyInstaller `--onedir`，包含 ONNX Runtime 二进制；将程序、`config/rules.yaml`、`data/history_tickets.xlsx` 和外置模型组装为同级目录，压缩成 ZIP 上传 Artifact，并在 `v*` 标签时发布 Release。
