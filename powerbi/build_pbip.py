"""Generate the Power BI Project (PBIP) for the real-time fraud platform.

Report-as-code: this script writes the semantic model (TMDL) and the report (PBIR JSON) so the
whole Power BI report lives in Git as readable text. The model reads the warehouse marts that the
release run exports to data/.
"""
from __future__ import annotations

import json
import shutil
import uuid
from pathlib import Path

NAME = "FraudPlatform"
ROOT = Path(__file__).resolve().parent
REPORT = ROOT / f"{NAME}.Report"
MODEL = ROOT / f"{NAME}.SemanticModel"
RAW = "https://raw.githubusercontent.com/Khoro2001/realtime-fraud-detection-platform/main/data/"
S = "https://developer.microsoft.com/json-schemas/fabric"
NS = uuid.UUID("7d1e2f3a-4b5c-4d6e-8f70-81a2b3c4d5e6")


def gid(*parts: str) -> str:
    """Stable GUID so regenerating the project produces no noise in Git diffs."""
    return str(uuid.uuid5(NS, "/".join(parts)))


def write(path: Path, content) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not isinstance(content, str):
        content = json.dumps(content, indent=2, ensure_ascii=False)
    path.write_text(content + "\n", encoding="utf-8", newline="\n")


# ---------------------------------------------------------------------------
# Semantic model (TMDL)
# ---------------------------------------------------------------------------
TABLES = {
    "payment_decisions": [("payment_id", "string"), ("event_ts", "dateTime"), ("minute", "dateTime"), ("type", "string"),
                          ("amount", "double"), ("model_version", "string"), ("score", "double"), ("decision", "string"),
                          ("latency_ms", "double"), ("is_fraud", "boolean"), ("typology", "string")],
    "fraud_by_minute": [("minute", "dateTime"), ("model_version", "string"), ("payments", "int64"), ("payment_value", "double"),
                        ("alerts", "int64"), ("fraud_payments", "int64"), ("fraud_caught", "int64"), ("fraud_value", "double"),
                        ("fraud_value_blocked", "double"), ("fraud_value_caught", "double"), ("fraud_value_missed", "double"),
                        ("false_alerts", "int64"), ("good_customers_blocked", "int64")],
    "typology_performance": [("model_version", "string"), ("typology", "string"), ("fraud_payments", "int64"), ("caught", "int64"),
                             ("recall", "double"), ("fraud_value", "double"), ("value_missed", "double")],
    "latency_by_minute": [("minute", "dateTime"), ("payments", "int64"), ("p50_ms", "double"), ("p95_ms", "double"),
                          ("p99_ms", "double"), ("model_p99_ms", "double")],
    "models": [("version", "string"), ("created_ts", "dateTime"), ("status", "string"), ("reason", "string"),
               ("git_commit", "string"), ("pr_auc", "double"), ("recall", "double"), ("previous_pr_auc", "double"),
               ("previous_recall", "double")],
    "alert_queue_sample": [("payment_id", "string"), ("event_ts", "dateTime"), ("type", "string"), ("amount", "double"),
                           ("orig", "string"), ("dest", "string"), ("model_version", "string"), ("score", "double"),
                           ("decision", "string"), ("status", "string")],
}
PATHS = {t: f"{t}.csv" for t in TABLES}
M_TYPES = {"string": "type text", "int64": "Int64.Type", "double": "type number", "dateTime": "type datetimezone", "boolean": "type logical"}
FORMATS = {"amount": "#,0", "payment_value": "#,0", "fraud_value": "#,0", "fraud_value_caught": "#,0",
           "fraud_value_missed": "#,0", "fraud_value_blocked": "#,0", "value_missed": "#,0",
           "minute": "hh:nn", "event_ts": "yyyy-mm-dd hh:nn:ss", "score": "0.0000", "recall": "0%"}
SORT_BY = {}
PD, FM, TP, LM, MD, AQ = "payment_decisions", "fraud_by_minute", "typology_performance", "latency_by_minute", "models", "alert_queue_sample"
FRAUD = "payment_decisions[is_fraud] = TRUE ()"
FLAG = 'payment_decisions[decision] <> "approve"'
MEASURES = {
    PD: [
        ("Payments", "COUNTROWS ( payment_decisions )", "#,0"),
        ("Payment Value", "SUM ( payment_decisions[amount] )", "#,0"),
        ("Fraud Payments", f"CALCULATE ( COUNTROWS ( payment_decisions ), {FRAUD} )", "#,0"),
        ("Fraud Caught", f"CALCULATE ( COUNTROWS ( payment_decisions ), {FRAUD}, {FLAG} )", "#,0"),
        ("Fraud Recall", "DIVIDE ( [Fraud Caught], [Fraud Payments] )", "0.0%"),
        ("Alerts", f"CALCULATE ( COUNTROWS ( payment_decisions ), {FLAG} )", "#,0"),
        ("Alert Rate", "DIVIDE ( [Alerts], [Payments] )", "0.00%"),
        ("Alert Precision", f"DIVIDE ( [Fraud Caught], CALCULATE ( COUNTROWS ( payment_decisions ), {FLAG}, NOT ISBLANK ( payment_decisions[is_fraud] ) ) )", "0.0%"),
        ("False Alarms", f"CALCULATE ( COUNTROWS ( payment_decisions ), payment_decisions[is_fraud] = FALSE (), {FLAG} )", "#,0"),
        ("Fraud Value", f"CALCULATE ( SUM ( payment_decisions[amount] ), {FRAUD} )", "#,0"),
        ("Fraud Value Caught", f"CALCULATE ( SUM ( payment_decisions[amount] ), {FRAUD}, {FLAG} )", "#,0"),
        ("Fraud Value Missed", f'CALCULATE ( SUM ( payment_decisions[amount] ), {FRAUD}, payment_decisions[decision] = "approve" )', "#,0"),
        ("Value Caught %", "DIVIDE ( [Fraud Value Caught], [Fraud Value] )", "0.0%"),
        ("Avg Decision ms", "AVERAGE ( payment_decisions[latency_ms] )", "0.0"),
        ("p99 Decision ms", "PERCENTILEX.INC ( payment_decisions, payment_decisions[latency_ms], 0.99 )", "0.0"),
    ],
    FM: [("Value Caught", "SUM ( fraud_by_minute[fraud_value_caught] )", "#,0"),
         ("Value Missed", "SUM ( fraud_by_minute[fraud_value_missed] )", "#,0")],
    TP: [("Pattern Recall", "DIVIDE ( SUM ( typology_performance[caught] ), SUM ( typology_performance[fraud_payments] ) )", "0%")],
    LM: [("p50 ms", "AVERAGE ( latency_by_minute[p50_ms] )", "0.0"), ("p99 ms", "AVERAGE ( latency_by_minute[p99_ms] )", "0.0")],
    MD: [("Models Trained", "COUNTROWS ( models )", "#,0")],
}
RELATIONSHIPS = []


def q(name: str) -> str:
    return f"'{name}'" if any(c in name for c in " %()-") else name


def table_tmdl(table: str, cols: list[tuple[str, str]]) -> str:
    t = "\t"
    out = [f"table {table}", f"{t}lineageTag: {gid(table)}", ""]
    for mname, expr, fmt in MEASURES.get(table, []):
        out.append(f"{t}measure {q(mname)} = {expr}")
        if fmt:
            out.append(f"{t*2}formatString: {fmt}")
        out.append(f"{t*2}lineageTag: {gid(table, 'm', mname)}")
        out.append("")
    for col, dtype in cols:
        out.append(f"{t}column {col}")
        out.append(f"{t*2}dataType: {dtype}")
        if col in FORMATS:
            out.append(f"{t*2}formatString: {FORMATS[col]}")
        out.append(f"{t*2}lineageTag: {gid(table, col)}")
        out.append(f"{t*2}summarizeBy: none")
        out.append(f"{t*2}sourceColumn: {col}")
        if (table, col) in SORT_BY:
            out.append(f"{t*2}sortByColumn: {SORT_BY[(table, col)]}")
        out.append("")
        out.append(f"{t*2}annotation SummarizationSetBy = User")
        out.append("")
    names = ", ".join(f'"{c}"' for c, _ in cols)
    types = ", ".join(f'{{"{c}", {M_TYPES[d]}}}' for c, d in cols)
    m = [
        "let",
        f'    Source = Csv.Document(Web.Contents("{RAW}{PATHS[table]}"), [Delimiter = ",", Encoding = 65001, QuoteStyle = QuoteStyle.Csv]),',
        "    Promoted = Table.PromoteHeaders(Source, [PromoteAllScalars = true]),",
        f"    Selected = Table.SelectColumns(Promoted, {{{names}}}, MissingField.UseNull),",
        "    Blanks = Table.ReplaceValue(Selected, \"\", null, Replacer.ReplaceValue, Table.ColumnNames(Selected)),",
        f'    Typed = Table.TransformColumnTypes(Blanks, {{{types}}}, "en-US")',
        "in",
        "    Typed",
    ]
    out.append(f"{t}partition {table} = m")
    out.append(f"{t*2}mode: import")
    out.append(f"{t*2}source =")
    out.extend(f"{t*4}{line}" for line in m)
    out.append("")
    return "\n".join(out)


def build_model() -> None:
    write(MODEL / "definition.pbism", {
        "$schema": f"{S}/item/semanticModel/definitionProperties/1.0.0/schema.json",
        "version": "4.0", "settings": {}})
    write(MODEL / ".platform", {
        "$schema": f"{S}/gitIntegration/platformProperties/2.0.0/schema.json",
        "metadata": {"type": "SemanticModel", "displayName": NAME},
        "config": {"version": "2.0", "logicalId": gid("model")}})
    d = MODEL / "definition"
    write(d / "database.tmdl", "database\n\tcompatibilityLevel: 1567\n")
    refs = "\n".join(f"ref table {t}" for t in TABLES)
    write(d / "model.tmdl",
          "model Model\n\tculture: en-US\n\tdefaultPowerBIDataSourceVersion: powerBI_V3\n"
          "\tsourceQueryCulture: en-US\n\tdataAccessOptions\n\t\tlegacyRedirects\n\t\treturnErrorValuesAsNull\n\n"
          "annotation PBI_QueryOrder = " + json.dumps(list(TABLES)) + "\n\n"
          f"{refs}\n")
    for table, cols in TABLES.items():
        write(d / "tables" / f"{table}.tmdl", table_tmdl(table, cols))
    rels = [f"relationship {gid('rel', f, fc)}\n\tfromColumn: {f}.{fc}\n\ttoColumn: {t}.{tc}\n"
            for f, fc, t, tc in RELATIONSHIPS]
    if rels:
        write(d / "relationships.tmdl", "\n".join(rels))


# ---------------------------------------------------------------------------
# Report (PBIR)
# ---------------------------------------------------------------------------
def lit(v) -> dict:
    if isinstance(v, bool):
        s = "true" if v else "false"
    elif isinstance(v, (int, float)):
        s = f"{v}D"
    else:
        s = "'" + str(v).replace("'", "''") + "'"
    return {"expr": {"Literal": {"Value": s}}}


def col(table: str, column: str) -> dict:
    return {"field": {"Column": {"Expression": {"SourceRef": {"Entity": table}}, "Property": column}},
            "queryRef": f"{table}.{column}", "nativeQueryRef": column}


def measure(table: str, name: str) -> dict:
    return {"field": {"Measure": {"Expression": {"SourceRef": {"Entity": table}}, "Property": name}},
            "queryRef": f"{table}.{name}", "nativeQueryRef": name}


def title(text: str) -> dict:
    return {"title": [{"properties": {"show": lit(True), "text": lit(text)}}]}


def visual(name, vtype, x, y, w, h, roles: dict, heading=None, objects=None, z=0):
    v = {"visualType": vtype,
         "query": {"queryState": {role: {"projections": projs} for role, projs in roles.items()}},
         "drillFilterOtherVisuals": True}
    if objects:
        v["objects"] = objects
    if heading:
        v["visualContainerObjects"] = title(heading)
    return name, {
        "$schema": f"{S}/item/report/definition/visualContainer/1.0.0/schema.json",
        "name": name,
        "position": {"x": x, "y": y, "z": z, "width": w, "height": h, "tabOrder": z},
        "visual": v,
    }


def slicer(name, x, y, w, h, table, column, heading):
    return visual(name, "slicer", x, y, w, h, {"Values": [col(table, column)]}, heading,
                  objects={"data": [{"properties": {"mode": lit("Dropdown")}}]})


def card(name, x, y, w, h, table, m, heading):
    return visual(name, "card", x, y, w, h, {"Values": [measure(table, m)]}, heading)


def colour_rule(table, colour_measure, prop="fill", obj="dataPoint", metadata=None):
    sel = {"data": [{"dataViewWildcard": {"matchingOption": 1}}]}
    if metadata:
        sel["metadata"] = metadata
    return {obj: [{"properties": {prop: {"solid": {"color": {"expr": {"Measure": {
        "Expression": {"SourceRef": {"Entity": table}}, "Property": colour_measure}}}}}}, "selector": sel}]}


PAGES = {
    "overview": ("Overview", [
        slicer("slicerModel", 20, 16, 220, 64, PD, "model_version", "Model version"),
        card("cardPayments", 256, 16, 160, 64, PD, "Payments", "Payments scored"),
        card("cardRecall", 432, 16, 160, 64, PD, "Fraud Recall", "Fraud caught"),
        card("cardValue", 608, 16, 160, 64, PD, "Value Caught %", "Fraud value caught"),
        card("cardAlertRate", 784, 16, 160, 64, PD, "Alert Rate", "Alert rate"),
        card("cardPrecision", 960, 16, 140, 64, PD, "Alert Precision", "Alerts that were fraud"),
        card("cardP99", 1116, 16, 144, 64, PD, "p99 Decision ms", "p99 decision (ms)"),
        visual("colMinute", "clusteredColumnChart", 20, 96, 1240, 300,
               {"Category": [col(FM, "minute")], "Y": [measure(FM, "Value Caught"), measure(FM, "Value Missed")]},
               "Fraud value caught and missed, per minute"),
        visual("colPattern", "clusteredColumnChart", 20, 412, 610, 288,
               {"Category": [col(TP, "typology")], "Series": [col(TP, "model_version")], "Y": [measure(TP, "Pattern Recall")]},
               "Share of fraud caught, by pattern and model"),
        visual("barType", "clusteredBarChart", 650, 412, 610, 288,
               {"Category": [col(PD, "type")], "Y": [measure(PD, "Fraud Value Missed")]}, "Fraud value missed, by payment type"),
    ]),
    "models": ("Models", [
        card("cardModels", 20, 16, 240, 64, MD, "Models Trained", "Models on record"),
        visual("tableModels", "tableEx", 20, 96, 1240, 260, {"Values": [
            col(MD, "version"), col(MD, "created_ts"), col(MD, "status"), col(MD, "previous_pr_auc"), col(MD, "pr_auc"),
            col(MD, "previous_recall"), col(MD, "recall"), col(MD, "git_commit"), col(MD, "reason")]}, "Model registry"),
        visual("lineLatency", "lineChart", 20, 372, 1240, 328,
               {"Category": [col(LM, "minute")], "Y": [measure(LM, "p50 ms"), measure(LM, "p99 ms")]},
               "Time to decision per minute (ms)"),
    ]),
    "investigations": ("Investigations", [
        slicer("slicerStatus", 20, 16, 260, 64, AQ, "status", "Alert status"),
        slicer("slicerDecision", 296, 16, 260, 64, AQ, "decision", "Decision"),
        card("cardFalse", 572, 16, 220, 64, PD, "False Alarms", "False alarms"),
        card("cardMissed", 808, 16, 220, 64, PD, "Fraud Value Missed", "Fraud value missed"),
        visual("tableAlerts", "tableEx", 20, 96, 1240, 604, {"Values": [
            col(AQ, "payment_id"), col(AQ, "event_ts"), col(AQ, "type"), col(AQ, "amount"), col(AQ, "orig"), col(AQ, "dest"),
            col(AQ, "model_version"), col(AQ, "score"), col(AQ, "decision"), col(AQ, "status")]}, "Riskiest alerts"),
    ]),
}


def build_report() -> None:
    write(REPORT / "definition.pbir", {
        "$schema": f"{S}/item/report/definitionProperties/2.0.0/schema.json",
        "version": "4.0", "datasetReference": {"byPath": {"path": f"../{NAME}.SemanticModel"}}})
    write(REPORT / ".platform", {
        "$schema": f"{S}/gitIntegration/platformProperties/2.0.0/schema.json",
        "metadata": {"type": "Report", "displayName": NAME},
        "config": {"version": "2.0", "logicalId": gid("report")}})
    d = REPORT / "definition"
    write(d / "version.json", {"$schema": f"{S}/item/report/definition/versionMetadata/1.0.0/schema.json",
                               "version": "2.0.0"})
    theme = json.loads((ROOT / "theme.json").read_text())
    write(REPORT / "StaticResources" / "RegisteredResources" / "FraudPlatform.json", theme)
    write(REPORT / "StaticResources" / "SharedResources" / "BaseThemes" / "CY24SU10.json",
          {"name": "CY24SU10", "dataColors": theme["dataColors"], "foreground": "#252423",
           "background": "#FFFFFF", "tableAccent": theme["tableAccent"]})
    write(d / "report.json", {
        "$schema": f"{S}/item/report/definition/report/1.0.0/schema.json",
        "themeCollection": {
            "baseTheme": {"name": "CY24SU10", "reportVersionAtImport": "5.61", "type": "SharedResources"},
            "customTheme": {"name": "FraudPlatform.json", "reportVersionAtImport": "5.61",
                            "type": "RegisteredResources"}},
        "layoutOptimization": "None",
        "resourcePackages": [
            {"name": "SharedResources", "type": "SharedResources",
             "items": [{"name": "CY24SU10", "path": "BaseThemes/CY24SU10.json", "type": "BaseTheme"}]},
            {"name": "RegisteredResources", "type": "RegisteredResources",
             "items": [{"name": "FraudPlatform.json", "path": "FraudPlatform.json", "type": "CustomTheme"}]}],
        "settings": {"useStylableVisualContainerHeader": True, "exportDataMode": "AllowSummarized",
                     "defaultDrillFilterOtherVisuals": True, "allowChangeFilterTypes": True,
                     "useEnhancedTooltips": True, "useDefaultAggregateDisplayName": True},
    })
    write(d / "pages" / "pages.json", {"$schema": f"{S}/item/report/definition/pagesMetadata/1.0.0/schema.json",
                                       "pageOrder": list(PAGES), "activePageName": "overview"})
    for page, (display, visuals) in PAGES.items():
        write(d / "pages" / page / "page.json", {
            "$schema": f"{S}/item/report/definition/page/1.0.0/schema.json",
            "name": page, "displayName": display, "displayOption": "FitToPage", "height": 720, "width": 1280})
        for i, (vname, body) in enumerate(visuals):
            body["position"]["z"] = i * 1000
            body["position"]["tabOrder"] = i * 1000
            write(d / "pages" / page / "visuals" / vname / "visual.json", body)


def main() -> None:
    for folder in (REPORT, MODEL):
        if folder.exists():
            shutil.rmtree(folder)
    build_model()
    build_report()
    write(ROOT / f"{NAME}.pbip", {
        "$schema": f"{S}/pbip/pbipProperties/1.0.0/schema.json",
        "version": "1.0",
        "artifacts": [{"report": {"path": f"{NAME}.Report"}}],
        "settings": {"enableAutoRecovery": True}})
    write(ROOT / ".gitignore", "**/.pbi/localSettings.json\n**/.pbi/cache.abf\n")
    print("Power BI project written to", ROOT / f"{NAME}.pbip")


if __name__ == "__main__":
    main()
