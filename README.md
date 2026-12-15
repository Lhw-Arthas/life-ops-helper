# 寿险保全运维助手

面向寿险保全运维场景的离线桌面助手：支持台账导入与工单聚合、规则模板匹配、敏感数据提示，以及本地 TF-IDF 历史工单检索。应用不调用 LLM 或外部服务；规则与台账均从程序目录下的 `config/`、`data/` 加载。

## 下载 GitHub Actions 构建包

1. 将代码推送到 `main` 分支（或在仓库 **Actions → Build Windows application → Run workflow** 手动触发）。
2. 打开仓库的 **Actions**，进入成功完成的 **Build Windows application** 工作流运行记录。
3. 在页面底部 **Artifacts** 区域下载 `life-ops-helper-windows` 并解压。
4. 保持目录结构不变，运行 `寿险保全运维助手.exe`。`config/rules.yaml` 与 `data/` 必须位于 exe 同级目录；首次启动会自动建立空的 `data/history_tickets.xlsx`。
5. 推送 `v*` 标签会在构建完成后自动创建 GitHub Release，包内含 exe、规则文件和空台账模板。

## 日常使用

1. 在“日常运维工作台”点击“导入待处理台账”，选择 `.xlsx` 或 `.csv`；也可将含表头的制表符/逗号分隔内容复制后点击“粘贴剪贴板”。XLSX 支持前 10 行自动识别表头，至少需有“运维号”和“日志意见”列。
2. 左侧按运维号聚合展示工单，可用状态、所属系统筛选。选择工单后查看自动提取的实体、匹配规则生成的 SQL/日志意见及历史相似工单；实体可手动修订，双击相似工单可引用历史意见。
3. 涉及客户敏感信息的工单会显示红色告警。请勿将敏感信息明文导出；生成的 SQL 同时附带脱敏提示。通过“导出处理结果 XLSX”导出当前导入工单。
4. 在“历史台账与本地训练”批量导入历史文件。系统按运维号去重，只保留最新有效日志意见（排除“转派”“已阅”），并写入本机 `data/history_tickets.xlsx`。点击“执行本地模型训练”生成本地相似度索引和未覆盖高频词建议。
5. “规则配置”页可编辑规则、排序、测试模板；保存后立即写回 exe 同级的 `config/rules.yaml`。

## 运行要求与数据保护

应用通过 `openpyxl` 读写 Excel，支持 UTF-8-SIG / GB18030 CSV。台账与 TF-IDF 索引保存在本机 `data/` 下，并由 `.gitignore` 排除；请自行对本机数据进行备份和访问控制。PyInstaller 由 GitHub Actions 云端构建，本地无需安装 Python。
