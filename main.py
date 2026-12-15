"""Tkinter desktop application for offline life-insurance operations support."""
from __future__ import annotations

import os
import re
import sys
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import yaml

from core import engine, excel_io
from core.semantic import SemanticEngine

APP_TITLE = "寿险保全运维助手"


def runtime_root() -> str:
    if getattr(sys, "frozen", False):
        return os.path.dirname(sys.executable)
    return os.path.dirname(os.path.abspath(__file__))


class OperationsApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title(APP_TITLE)
        self.root.geometry("1320x850")
        self.root.minsize(1050, 680)
        self.base_dir = runtime_root()
        self.config_path = os.path.join(self.base_dir, "config", "rules.yaml")
        self.data_dir = os.path.join(self.base_dir, "data")
        self.history_path = os.path.join(self.data_dir, "history_tickets.xlsx")
        self.index_path = os.path.join(self.data_dir, "tfidf_index.json")
        self.semantic_index_path = os.path.join(self.data_dir, "semantic_index.npz")
        self.model_dir = os.path.join(self.base_dir, "models", "bge-small-zh-int8")
        self._tfidf_index = None
        self.semantic_engine = SemanticEngine(self.model_dir)
        self._semantic_index = self.semantic_engine.load_index(self.semantic_index_path)
        self._suspend_entity_trace = False
        self._training_thread = None
        os.makedirs(self.data_dir, exist_ok=True)
        excel_io.ensure_history_template(self.history_path)
        self.config = self._load_config()
        self.rules = self.config.get("rules", [])
        self.records = []
        self.tickets = []
        self.current_ticket = None
        self.entity_vars = {}
        self.filtered_tickets = []
        self._build_ui()
        self._reload_history()
        self._refresh_rule_list()

    def _load_config(self):
        try:
            return engine.load_config(self.config_path)
        except Exception as exc:
            messagebox.showerror("配置读取失败", "无法读取规则文件：\n{}".format(exc))
            return {"extractors": {}, "rules": []}

    def _build_ui(self):
        self.warning = tk.Label(self.root, text="⚠️ 涉及客户敏感信息，严禁明文导出！", bg="#b42318", fg="white",
                                font=("Segoe UI", 11, "bold"), pady=7)
        self.warning.pack(fill="x")
        self.warning.pack_forget()
        self.notebook = ttk.Notebook(self.root)
        self.notebook.pack(fill="both", expand=True, padx=8, pady=8)
        self.work_tab = ttk.Frame(self.notebook)
        self.rules_tab = ttk.Frame(self.notebook)
        self.history_tab = ttk.Frame(self.notebook)
        self.notebook.add(self.work_tab, text="日常运维工作台")
        self.notebook.add(self.rules_tab, text="规则配置")
        self.notebook.add(self.history_tab, text="历史台账与本地训练")
        self._build_work_tab()
        self._build_rules_tab()
        self._build_history_tab()

    def _build_work_tab(self):
        toolbar = ttk.Frame(self.work_tab)
        toolbar.pack(fill="x", padx=8, pady=6)
        ttk.Button(toolbar, text="导入待处理台账", command=self.import_work).pack(side="left", padx=3)
        ttk.Button(toolbar, text="粘贴剪贴板", command=self.paste_work).pack(side="left", padx=3)
        ttk.Button(toolbar, text="导出处理结果 XLSX", command=self.export_work).pack(side="left", padx=3)
        ttk.Label(toolbar, text="状态").pack(side="left", padx=(18, 3))
        self.status_filter = tk.StringVar(value="全部")
        self.status_combo = ttk.Combobox(toolbar, textvariable=self.status_filter, width=14, state="readonly", values=["全部"])
        self.status_combo.pack(side="left")
        self.status_combo.bind("<<ComboboxSelected>>", lambda _e: self._refresh_ticket_list())
        ttk.Label(toolbar, text="所属系统").pack(side="left", padx=(12, 3))
        self.system_filter = tk.StringVar(value="全部")
        self.system_combo = ttk.Combobox(toolbar, textvariable=self.system_filter, width=16, state="readonly", values=["全部"])
        self.system_combo.pack(side="left")
        self.system_combo.bind("<<ComboboxSelected>>", lambda _e: self._refresh_ticket_list())

        split = ttk.Panedwindow(self.work_tab, orient="horizontal")
        split.pack(fill="both", expand=True, padx=8, pady=(0, 8))
        left = ttk.Frame(split, width=320)
        right = ttk.Frame(split)
        split.add(left, weight=1)
        split.add(right, weight=4)
        ttk.Label(left, text="工单（按运维号聚合）", font=("Segoe UI", 10, "bold")).pack(anchor="w", pady=4)
        self.ticket_tree = self._scrolled_tree(left, columns=("ticket", "status", "system"), show="headings", height=20)
        for col, title, width in (("ticket", "运维号", 130), ("status", "状态", 70), ("system", "所属系统", 100)):
            self.ticket_tree.heading(col, text=title)
            self.ticket_tree.column(col, width=width, stretch=True)
        self.ticket_tree.bind("<<TreeviewSelect>>", self._select_ticket)
        ttk.Button(left, text="单条沉淀入历史库", command=self.save_current_ticket).pack(fill="x", pady=5)
        ttk.Label(right, text="实体提取（可修改，模板实时刷新）", font=("Segoe UI", 10, "bold")).pack(anchor="w", pady=(4, 2))
        entity_frame = ttk.Frame(right)
        entity_frame.pack(fill="x")
        for name, label in (("srm_id", "运维号"), ("policy_no", "保单号"), ("endorsement_no", "批单号"),
                            ("db_table_col", "数据库表字段"), ("menu_path", "操作路径")):
            row = ttk.Frame(entity_frame)
            row.pack(fill="x", pady=1)
            ttk.Label(row, text=label, width=12).pack(side="left")
            var = tk.StringVar()
            self.entity_vars[name] = var
            entry = ttk.Entry(row, textvariable=var)
            entry.pack(side="left", fill="x", expand=True)
            var.trace_add("write", self._on_entity_change)

        output = ttk.Panedwindow(right, orient="horizontal")
        output.pack(fill="both", expand=True, pady=5)
        sql_box = ttk.Labelframe(output, text="排查 / 订正 SQL")
        opinion_box = ttk.Labelframe(output, text="标准日志意见")
        output.add(sql_box, weight=3)
        output.add(opinion_box, weight=2)
        self.sql_text = self._text_with_copy(sql_box)
        self.opinion_text = self._text_with_copy(opinion_box)
        bottom = ttk.Labelframe(right, text="Top 3 历史相似工单（双击引用历史意见）")
        bottom.pack(fill="x", pady=4)
        self.similar_tree = self._scrolled_tree(bottom, columns=("ticket", "score", "title", "opinion"), show="headings", height=4)
        for col, title, width in (("ticket", "运维号", 125), ("score", "相似度", 70), ("title", "标题", 240), ("opinion", "历史意见", 500)):
            self.similar_tree.heading(col, text=title)
            self.similar_tree.column(col, width=width, stretch=True)
        self.similar_tree.bind("<Double-1>", self._use_similar_opinion)

    @staticmethod
    def _scrolled_tree(parent, **tree_options):
        frame = ttk.Frame(parent)
        frame.pack(fill="both", expand=True, padx=8, pady=4)
        tree = ttk.Treeview(frame, **tree_options)
        vertical = ttk.Scrollbar(frame, orient="vertical", command=tree.yview)
        horizontal = ttk.Scrollbar(frame, orient="horizontal", command=tree.xview)
        tree.configure(yscrollcommand=vertical.set, xscrollcommand=horizontal.set)
        tree.grid(row=0, column=0, sticky="nsew")
        vertical.grid(row=0, column=1, sticky="ns")
        horizontal.grid(row=1, column=0, sticky="ew")
        frame.rowconfigure(0, weight=1)
        frame.columnconfigure(0, weight=1)
        return tree

    @staticmethod
    def _scrolled_listbox(parent, **list_options):
        frame = ttk.Frame(parent)
        frame.pack(fill="both", expand=True, pady=4)
        listbox = tk.Listbox(frame, **list_options)
        vertical = ttk.Scrollbar(frame, orient="vertical", command=listbox.yview)
        horizontal = ttk.Scrollbar(frame, orient="horizontal", command=listbox.xview)
        listbox.configure(yscrollcommand=vertical.set, xscrollcommand=horizontal.set)
        listbox.grid(row=0, column=0, sticky="nsew")
        vertical.grid(row=0, column=1, sticky="ns")
        horizontal.grid(row=1, column=0, sticky="ew")
        frame.rowconfigure(0, weight=1)
        frame.columnconfigure(0, weight=1)
        return listbox

    def _text_with_copy(self, parent):
        frame = ttk.Frame(parent)
        frame.pack(fill="both", expand=True)
        text = tk.Text(frame, wrap="word", height=12, undo=True)
        scroll = ttk.Scrollbar(frame, orient="vertical", command=text.yview)
        text.configure(yscrollcommand=scroll.set)
        text.pack(side="left", fill="both", expand=True)
        scroll.pack(side="right", fill="y")
        ttk.Button(parent, text="复制", command=lambda: self._copy_text(text)).pack(anchor="e", padx=5, pady=3)
        return text

    def _build_rules_tab(self):
        panes = ttk.Panedwindow(self.rules_tab, orient="horizontal")
        panes.pack(fill="both", expand=True, padx=8, pady=8)
        left, right = ttk.Frame(panes, width=270), ttk.Frame(panes)
        panes.add(left, weight=1)
        panes.add(right, weight=3)
        ttk.Label(left, text="规则优先级（从上至下）").pack(anchor="w")
        self.rule_list = self._scrolled_listbox(left, exportselection=False, selectmode="extended")
        self.rule_list.bind("<<ListboxSelect>>", self._select_rule)
        actions = ttk.Frame(left)
        actions.pack(fill="x")
        for label, action in (("新增", self._new_rule), ("删除", self._delete_rule), ("上移", lambda: self._move_rule(-1)), ("下移", lambda: self._move_rule(1))):
            ttk.Button(actions, text=label, command=action).pack(fill="x", pady=2)
        form = ttk.Frame(right)
        form.pack(fill="both", expand=True)
        self.rule_fields = {}
        for key, label in (("id", "规则 ID"), ("name", "规则名称"), ("system", "所属系统"), ("request_type", "请求类型"), ("keywords", "触发关键词（逗号分隔）")):
            row = ttk.Frame(form)
            row.pack(fill="x", pady=3)
            ttk.Label(row, text=label, width=23).pack(side="left")
            var = tk.StringVar()
            self.rule_fields[key] = var
            ttk.Entry(row, textvariable=var).pack(side="left", fill="x", expand=True)
        ttk.Label(form, text="排查 / 订正 SQL 模板").pack(anchor="w", pady=(7, 0))
        self.rule_sql = tk.Text(form, height=8, wrap="word")
        self.rule_sql.pack(fill="both", expand=True)
        ttk.Label(form, text="标准日志意见模板").pack(anchor="w", pady=(7, 0))
        self.rule_opinion = tk.Text(form, height=5, wrap="word")
        self.rule_opinion.pack(fill="both", expand=True)
        vars_frame = ttk.Frame(form)
        vars_frame.pack(fill="x", pady=3)
        for variable in ("srm_id", "policy_no", "endorsement_no", "db_table_col", "menu_path"):
            ttk.Button(vars_frame, text="{{ " + variable + " }}", command=lambda v=variable: self._insert_variable(v)).pack(side="left", padx=2)
        ttk.Button(form, text="保存并生效", command=self._save_rules).pack(anchor="e", pady=4)
        ttk.Label(form, text="规则测试沙盒（测试文本会按当前规则顺序匹配）").pack(anchor="w")
        self.sandbox = tk.Text(form, height=3, wrap="word")
        self.sandbox.pack(fill="x")
        ttk.Button(form, text="测试匹配与渲染", command=self._test_rule).pack(anchor="e", pady=3)
        self.rule_result = tk.Text(form, height=6, wrap="word", state="disabled")
        self.rule_result.pack(fill="both", expand=True)

    def _build_history_tab(self):
        top = ttk.Frame(self.history_tab)
        top.pack(fill="x", padx=8, pady=8)
        ttk.Button(top, text="批量导入历史 XLSX/CSV", command=self.import_history).pack(side="left", padx=3)
        self.train_button = ttk.Button(top, text="执行本地模型训练", command=self.train_local)
        self.train_button.pack(side="left", padx=3)
        self.training_status = tk.StringVar(value="")
        ttk.Label(top, textvariable=self.training_status).pack(side="left", padx=8)
        self.rule_recommendations = []
        ttk.Label(self.history_tab, text="规则库智能优化建议（勾选新增规则草稿或关键词扩充建议后同步）").pack(anchor="w", padx=10)
        self.recommendation_tree = self._scrolled_tree(self.history_tab, columns=("checked", "title", "detail"), show="headings", height=14)
        for col, title, width in (("checked", "同步", 55), ("title", "建议 / 规则统计", 360), ("detail", "说明", 650)):
            self.recommendation_tree.heading(col, text=title)
            self.recommendation_tree.column(col, width=width, stretch=True)
        self.recommendation_tree.bind("<Button-1>", self._toggle_recommendation)
        actions = ttk.Frame(self.history_tab)
        actions.pack(fill="x", padx=8, pady=6)
        ttk.Button(actions, text="一键全选", command=self._select_all_recommendations).pack(side="left")
        ttk.Button(actions, text="重新分析规则库", command=self._analyze_rule_library).pack(side="left", padx=6)
        ttk.Button(actions, text="一键同步更新至 rules.yaml", command=self._sync_recommendations).pack(side="right")

    def _all_text(self, record):
        return " ".join(str(record.get(key, "")) for key in ("标题", "详述", "日志意见", "运维号"))

    def import_work(self):
        paths = filedialog.askopenfilenames(title="选择待处理台账", filetypes=[("台账", "*.xlsx *.csv")])
        if not paths:
            return
        try:
            loaded = []
            for path in paths:
                loaded.extend(excel_io.read_records(path))
            self.records.extend(loaded)
            self.tickets = excel_io.aggregate_tickets(self.records)
            self._refresh_ticket_list()
        except Exception as exc:
            messagebox.showerror("导入失败", str(exc))

    def paste_work(self):
        try:
            rows = excel_io.import_clipboard_text(self.root.clipboard_get())
            self.records.extend(rows)
            self.tickets = excel_io.aggregate_tickets(self.records)
            self._refresh_ticket_list()
        except Exception as exc:
            messagebox.showerror("粘贴失败", str(exc))

    def _refresh_ticket_list(self):
        statuses = sorted({row.get("状态", "") for row in self.tickets if row.get("状态", "")})
        systems = sorted({row.get("所属系统", "") for row in self.tickets if row.get("所属系统", "")})
        self.status_combo.configure(values=["全部"] + statuses)
        self.system_combo.configure(values=["全部"] + systems)
        status, system = self.status_filter.get(), self.system_filter.get()
        self.filtered_tickets = [row for row in self.tickets if (status == "全部" or row.get("状态") == status)
                                 and (system == "全部" or row.get("所属系统") == system)]
        self.ticket_tree.delete(*self.ticket_tree.get_children())
        for row in self.filtered_tickets:
            self.ticket_tree.insert("", "end", iid=str(len(self.ticket_tree.get_children())),
                                    values=(row.get("运维号", ""), row.get("状态", ""), row.get("所属系统", "")))

    def _select_ticket(self, _event=None):
        selected = self.ticket_tree.selection()
        if not selected:
            return
        index = int(selected[0])
        if index >= len(self.filtered_tickets):
            return
        self.current_ticket = self.filtered_tickets[index]
        self._suspend_entity_trace = True
        try:
            entities = engine.extract_entities(self._all_text(self.current_ticket), self.config.get("extractors", {}))
            for key, var in self.entity_vars.items():
                var.set(entities.get(key, ""))
        finally:
            self._suspend_entity_trace = False
        self._render_current()

    def _on_entity_change(self, *_args):
        if not self._suspend_entity_trace:
            self._render_current()

    def _render_current(self):
        if not self.current_ticket:
            return
        record = self.current_ticket
        combined = self._all_text(record)
        entities = engine.extract_entities(combined, self.config.get("extractors", {}))
        context = {name: "" for name in self.config.get("extractors", {})}
        context.update(entities)
        context.update({key: var.get() for key, var in self.entity_vars.items()})
        for name in ("srm_id", "policy_no", "endorsement_no", "db_table_col", "menu_path",
                     "transferd_policy_code", "effective_date"):
            context.setdefault(name, "")
        rule = engine.match_rule(self.rules, combined, record)
        sql, opinion = engine.render_rule(rule, context)
        sensitive = self._is_sensitive(record.get("是否涉及客户敏感信息提取", ""))
        if sensitive and sql:
            sql = "-- ⚠️ 涉及客户敏感信息：请脱敏处理，严禁明文导出！\n" + sql
        self.warning.pack(fill="x", before=self.notebook) if sensitive else self.warning.pack_forget()
        if not rule:
            opinion = record.get("日志意见", "")
        self._replace_text(self.sql_text, sql)
        self._replace_text(self.opinion_text, opinion)
        self._refresh_similar(record)

    @staticmethod
    def _is_sensitive(value):
        return str(value or "").strip().casefold() in {"1", "是", "true"}

    @staticmethod
    def _replace_text(widget, text):
        widget.delete("1.0", "end")
        widget.insert("1.0", text or "")

    def _refresh_similar(self, record):
        self.similar_tree.delete(*self.similar_tree.get_children())
        if self._tfidf_index is None:
            self._tfidf_index = engine.load_tfidf(self.index_path)
        query = "{} {}".format(record.get("标题", ""), record.get("详述", ""))
        for item in engine.search_similar(query, self._tfidf_index, 3,
                                          semantic_engine=self.semantic_engine,
                                          semantic_index=self._semantic_index):
            self.similar_tree.insert("", "end", values=(item.get("ticket", ""), "{:.3f}".format(item.get("score", 0)),
                                                           item.get("title", ""), item.get("opinion", "")))

    def _use_similar_opinion(self, _event=None):
        selected = self.similar_tree.selection()
        if selected:
            self._replace_text(self.opinion_text, self.similar_tree.item(selected[0], "values")[3])

    def _copy_text(self, widget):
        self.root.clipboard_clear()
        self.root.clipboard_append(widget.get("1.0", "end-1c"))

    def export_work(self):
        if not self.tickets:
            messagebox.showinfo("无数据", "请先导入待处理台账。")
            return
        path = filedialog.asksaveasfilename(defaultextension=".xlsx", filetypes=[("Excel 工作簿", "*.xlsx")])
        if not path:
            return
        try:
            excel_io.write_xlsx(path, self.tickets)
            messagebox.showinfo("导出完成", "已导出 {} 条聚合工单。".format(len(self.tickets)))
        except Exception as exc:
            messagebox.showerror("导出失败", str(exc))

    def save_current_ticket(self):
        if not self.current_ticket:
            messagebox.showinfo("未选择工单", "请先在左侧选择一条工单。")
            return
        self.current_ticket["日志意见"] = self.opinion_text.get("1.0", "end-1c").strip()
        self._persist_history([self.current_ticket])
        messagebox.showinfo("已沉淀", "当前工单已合并写入历史台账。")

    def _reload_history(self):
        try:
            self.history_records = excel_io.read_records(self.history_path)
        except Exception as exc:
            messagebox.showerror("历史台账读取失败", str(exc))
            self.history_records = []
        self._refresh_suggestions()

    def _persist_history(self, incoming):
        merged = excel_io.merge_history(self.history_records, incoming)
        excel_io.write_xlsx(self.history_path, merged)
        self.history_records = merged
        self._refresh_suggestions()

    def import_history(self):
        paths = filedialog.askopenfilenames(title="选择历史台账", filetypes=[("台账", "*.xlsx *.csv")])
        if not paths:
            return
        try:
            imported = []
            for path in paths:
                imported.extend(excel_io.read_records(path))
            self._persist_history(imported)
            messagebox.showinfo("导入完成", "已合并保存 {} 条有效历史记录。".format(len(self.history_records)))
        except Exception as exc:
            messagebox.showerror("导入失败", str(exc))

    def train_local(self):
        if self._training_thread is not None and self._training_thread.is_alive():
            return
        snapshot = [dict(record) for record in self.history_records]
        self.train_button.configure(state="disabled")
        self.training_status.set("正在构建 TF-IDF 与语义索引…")
        self._training_thread = threading.Thread(target=self._train_local_worker, args=(snapshot,), daemon=True)
        self._training_thread.start()

    def _train_local_worker(self, records):
        try:
            tfidf_index = engine.build_tfidf(records)
            engine.save_tfidf(tfidf_index, self.index_path)
            semantic_ready = self.semantic_engine.is_available()
            if semantic_ready:
                try:
                    self.semantic_engine.build_index(records, self.semantic_index_path, incremental=False)
                except Exception:
                    semantic_ready = False
            self.root.after(0, lambda: self._finish_training(tfidf_index["document_count"], semantic_ready, None))
        except Exception as exc:
            self.root.after(0, lambda error=str(exc): self._finish_training(0, False, error))

    def _finish_training(self, document_count, semantic_ready, error):
        self.train_button.configure(state="normal")
        if error:
            self.training_status.set("训练失败")
            messagebox.showerror("训练失败", error)
            return
        self._tfidf_index = engine.load_tfidf(self.index_path)
        self._semantic_index = self.semantic_engine.load_index(self.semantic_index_path)
        semantic_status = "语义引擎已就绪" if semantic_ready else "语义引擎不可用，已保留 TF-IDF 检索"
        self.training_status.set(semantic_status)
        self._refresh_suggestions()
        messagebox.showinfo("训练完成", "TF-IDF 索引已更新，共 {} 条记录。\\n{}。".format(
            document_count, semantic_status))

    def _refresh_suggestions(self):
        if not hasattr(self, "recommendation_tree"):
            return
        self._analyze_rule_library()

    def _analyze_rule_library(self):
        result = engine.build_rule_recommendations(self.history_records, self.rules)
        self.rule_recommendations = result["recommendations"]
        self.recommendation_tree.delete(*self.recommendation_tree.get_children())
        if not self.rule_recommendations and not result["rule_stats"]:
            self.recommendation_tree.insert("", "end", values=("—", "暂无建议", "导入足够的历史台账后可生成规则优化建议。"))
            return
        for index, suggestion in enumerate(self.rule_recommendations):
            self.recommendation_tree.insert("", "end", iid="rec-{}".format(index),
                                            values=("☐", suggestion["title"], suggestion["detail"]))
        for index, stat in enumerate(result["rule_stats"]):
            self.recommendation_tree.insert("", "end", iid="stat-{}".format(index),
                                            values=("—", stat["title"], stat["detail"]))
        self.recommendation_tree.insert("", "end", iid="summary",
                                        values=("—", "历史工单分析",
                                                "命中 {} 单；未命中 {} 单（同系统+请求类型至少 3 单才生成新增规则草稿）".format(
                                                    result["matched_count"], result["unmatched_count"])))

    def _select_all_recommendations(self):
        for index, suggestion in enumerate(self.rule_recommendations):
            suggestion["selected"] = True
            item = "rec-{}".format(index)
            if self.recommendation_tree.exists(item):
                values = list(self.recommendation_tree.item(item, "values"))
                values[0] = "☑"
                self.recommendation_tree.item(item, values=values)

    def _toggle_recommendation(self, event):
        item = self.recommendation_tree.identify_row(event.y)
        column = self.recommendation_tree.identify_column(event.x)
        if not item or not item.startswith("rec-") or column != "#1":
            return
        index = int(item.split("-", 1)[1])
        self.rule_recommendations[index]["selected"] = not self.rule_recommendations[index].get("selected", False)
        values = list(self.recommendation_tree.item(item, "values"))
        values[0] = "☑" if self.rule_recommendations[index]["selected"] else "☐"
        self.recommendation_tree.item(item, values=values)
        return "break"

    def _sync_recommendations(self):
        selected = [item for item in self.rule_recommendations if item.get("selected")]
        if not selected:
            messagebox.showinfo("未选择建议", "请先勾选要同步的新增规则或关键词扩充建议。")
            return
        updated_config = dict(self.config)
        updated_rules = [dict(rule) for rule in self.rules]
        used_ids = {str(rule.get("id", "")) for rule in updated_rules}
        next_auto_id = 1
        for item in selected:
            payload = item.get("payload") or {}
            if item["kind"] == "new_rule":
                rule = dict(payload)
                while "RULE_AUTO_{:03d}".format(next_auto_id) in used_ids:
                    next_auto_id += 1
                rule["id"] = "RULE_AUTO_{:03d}".format(next_auto_id)
                next_auto_id += 1
                updated_rules.append(rule)
                used_ids.add(rule["id"])
            elif item["kind"] == "keyword":
                for rule in updated_rules:
                    if str(rule.get("id", "")) == str(payload.get("rule_id", "")):
                        keywords = rule.get("keywords", []) or []
                        if isinstance(keywords, str):
                            keywords = [keywords]
                        keyword = str(payload.get("keyword", "")).strip()
                        if keyword and keyword.casefold() not in {str(value).casefold() for value in keywords}:
                            rule["keywords"] = list(keywords) + [keyword]
                        break
        updated_config["rules"] = updated_rules
        backup_path = self.config_path + ".bak"
        backup_created = False
        try:
            import shutil
            import tempfile
            directory = os.path.dirname(os.path.abspath(self.config_path))
            os.makedirs(directory, exist_ok=True)
            if os.path.isfile(self.config_path):
                shutil.copy2(self.config_path, backup_path)
                backup_created = True
            with tempfile.NamedTemporaryFile("w", encoding="utf-8", newline="", dir=directory,
                                             suffix=".tmp", delete=False) as stream:
                yaml.safe_dump(updated_config, stream, allow_unicode=True, sort_keys=False)
                temporary_path = stream.name
            os.replace(temporary_path, self.config_path)
        except Exception as exc:
            try:
                if "temporary_path" in locals() and os.path.exists(temporary_path):
                    os.remove(temporary_path)
            except OSError:
                pass
            messagebox.showerror("同步失败", "规则文件未更新：{}".format(exc))
            return
        self.config = updated_config
        self.rules = updated_rules
        self._refresh_rule_list()
        self._analyze_rule_library()
        backup_note = "原文件已备份至 rules.yaml.bak。" if backup_created else "原文件不存在，已创建 rules.yaml（无旧文件可备份）。"
        messagebox.showinfo("同步完成", "已更新 rules.yaml。{}规则已在 Tab 2 同步生效。".format(backup_note))


    def _refresh_rule_list(self):
        if not hasattr(self, "rule_list"):
            return
        self.rule_list.delete(0, "end")
        for rule in self.rules:
            self.rule_list.insert("end", "{} | {}".format(rule.get("id", ""), rule.get("name", "")))

    def _select_rule(self, _event=None):
        selected = self.rule_list.curselection()
        if not selected:
            return
        rule = self.rules[selected[0]]
        for key, var in self.rule_fields.items():
            value = rule.get(key, "")
            var.set(", ".join(value) if isinstance(value, list) else str(value))
        self._replace_text(self.rule_sql, rule.get("sql_template", ""))
        self._replace_text(self.rule_opinion, rule.get("opinion_template", ""))

    def _read_rule_form(self):
        return {"id": self.rule_fields["id"].get().strip(), "name": self.rule_fields["name"].get().strip(),
                "system": self.rule_fields["system"].get().strip() or "*", "request_type": self.rule_fields["request_type"].get().strip() or "*",
                "keywords": [item.strip() for item in self.rule_fields["keywords"].get().split(",") if item.strip()],
                "sql_template": self.rule_sql.get("1.0", "end-1c"), "opinion_template": self.rule_opinion.get("1.0", "end-1c")}

    def _new_rule(self):
        self.rules.append({"id": "RULE_NEW", "name": "新规则", "system": "*", "request_type": "*", "keywords": [], "sql_template": "", "opinion_template": ""})
        self._refresh_rule_list()
        self.rule_list.selection_set("end")
        self._select_rule()

    def _delete_rule(self):
        selected = list(self.rule_list.curselection())
        if not selected:
            return
        for index in reversed(selected):
            del self.rules[index]
        self._refresh_rule_list()
        self.config["rules"] = self.rules


    def _move_rule(self, offset):
        selected = self.rule_list.curselection()
        if not selected:
            return
        old = selected[0]
        new = old + offset
        if 0 <= new < len(self.rules):
            self.rules[old], self.rules[new] = self.rules[new], self.rules[old]
            self._refresh_rule_list()
            self.rule_list.selection_set(new)

    def _insert_variable(self, name):
        self.rule_sql.insert("insert", "{{ " + name + " }}")

    def _save_rules(self):
        selected = self.rule_list.curselection()
        rule = self._read_rule_form()
        if not rule["id"] or not rule["name"]:
            messagebox.showwarning("字段缺失", "规则 ID 和规则名称不能为空。")
            return
        if selected:
            self.rules[selected[0]] = rule
        else:
            self.rules.append(rule)
        self.config["rules"] = self.rules
        try:
            os.makedirs(os.path.dirname(self.config_path), exist_ok=True)
            with open(self.config_path, "w", encoding="utf-8") as stream:
                yaml_text = yaml.safe_dump(self.config, allow_unicode=True, sort_keys=False)
                stream.write(yaml_text)
            self._refresh_rule_list()
            messagebox.showinfo("保存成功", "规则已保存并立即生效。")
        except Exception as exc:
            messagebox.showerror("保存失败", str(exc))

    def _test_rule(self):
        text = self.sandbox.get("1.0", "end-1c")
        rule = engine.match_rule(self.rules, text)
        entities = {name: "" for name in self.config.get("extractors", {})}
        entities.update(engine.extract_entities(text, self.config.get("extractors", {})))
        for name in ("srm_id", "policy_no", "endorsement_no", "db_table_col", "menu_path",
                     "transferd_policy_code", "effective_date"):
            entities.setdefault(name, "")
        sql, opinion = engine.render_rule(rule, entities)
        result = "匹配规则：{}\n\nSQL：\n{}\n\n标准意见：\n{}".format(rule.get("id") if rule else "未匹配", sql, opinion)
        self.rule_result.configure(state="normal")
        self._replace_text(self.rule_result, result)
        self.rule_result.configure(state="disabled")


def main():
    root = tk.Tk()
    OperationsApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
