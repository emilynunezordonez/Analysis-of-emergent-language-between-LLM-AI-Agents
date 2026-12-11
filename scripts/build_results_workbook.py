"""Build report/results_metrics.xlsx: every metric of stage 1 and stage 2, with charts.

Inputs: results/stage{1,2}/info_theory/{runs,rounds}.csv (made by
emergent.analysis.stage1_info and stage2_info) and the PNG figures in
report/figures/. Measured values are written as numbers; differences and
ratios are Excel formulas.
"""

from __future__ import annotations

import csv
import glob
import json
import math
import re
import statistics
from pathlib import Path

from openpyxl import Workbook
from openpyxl.chart import BarChart, LineChart, Reference, ScatterChart, Series
from openpyxl.drawing.image import Image
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

OUT = Path("report/results_metrics.xlsx")
FONT = "Arial"
HEADER_FILL = PatternFill("solid", fgColor="5B3A8C")
BAND_FILL = PatternFill("solid", fgColor="EEE8F6")
TEMPLATE_FILL = PatternFill("solid", fgColor="E3F4EF")
THIN = Side(style="thin", color="C9C2D6")
BORDER = Border(bottom=THIN)
SERIES = ["257DE0", "F47230", "00B894", "F2A600", "EE7FAC", "008A17", "6A4CE2", "EC4647"]

S2_PRESSURE = {"02": "None", "07": "5-token limit", "08": "5-token limit", "09": "Token cost", "10": "Token cost", "11": "Token cost",
               "12": "Token cost", "13": "5-token limit", "14": "5-token limit", "15": "5-token limit"}
S1_FOLDER = {"B": "04_full_run_v2", "S": "04_full_run_v2", "C": "04_full_run_v2", "CN": "04_full_run_v2",
             "O": "05_outcome_images", "R5": "06_outcome_reflect5", "F": "07_outcome_reflect5_freenotes"}


def read(path: str) -> list[dict[str, str]]:
    with open(path, encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def num(value: str | None) -> float | str | None:
    if value in (None, ""):
        return None
    try:
        x = float(value)
    except ValueError:
        return value
    return None if math.isnan(x) else x


# ------------------------------------------------------------------------ helpers


def title(ws, text: str, subtitle: str) -> None:
    ws["A1"] = text
    ws["A1"].font = Font(name=FONT, size=14, bold=True, color="191919")
    ws["A2"] = subtitle
    ws["A2"].font = Font(name=FONT, size=9, italic=True, color="666666")


def table(ws, top: int, headers: list[str], rows: list[list], formats: list[str | None], widths: list[float] | None = None, highlight: set[int] = frozenset()) -> tuple[int, int]:
    """Write a table; returns (first data row, last data row). Strings starting with '=' are formulas;
    '{r}' inside a formula is replaced by the row number."""
    for c, h in enumerate(headers, 1):
        cell = ws.cell(top, c, h)
        cell.font = Font(name=FONT, bold=True, color="FFFFFF", size=10)
        cell.fill = HEADER_FILL
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
    ws.row_dimensions[top].height = 44
    for i, values in enumerate(rows):
        r = top + 1 + i
        for c, (value, fmt) in enumerate(zip(values, formats), 1):
            if isinstance(value, str) and value.startswith("="):
                value = value.replace("{r}", str(r))
            cell = ws.cell(r, c, value)
            cell.font = Font(name=FONT, size=10, bold=(c == 1))
            cell.border = BORDER
            cell.alignment = Alignment(horizontal="left" if c <= 2 else "center", vertical="center")
            if fmt:
                cell.number_format = fmt
            if i in highlight:
                cell.fill = TEMPLATE_FILL
            elif i % 2:
                cell.fill = BAND_FILL
    if widths:
        for c, w in enumerate(widths, 1):
            ws.column_dimensions[get_column_letter(c)].width = w
    return top + 1, top + len(rows)


def note(ws, row: int, text: str, col: int = 1) -> None:
    ws.cell(row, col, text).font = Font(name=FONT, size=9, italic=True, color="666666")


def bar_chart(title_text: str, y_title: str, ws, cats: tuple[int, int, int], series_cols: list[int], header_row: int, rows: tuple[int, int], y_max: float | None = None, colours: list[str] | None = None) -> BarChart:
    chart = BarChart()
    chart.type = "col"
    chart.grouping = "clustered"
    chart.title = title_text
    chart.y_axis.title = y_title
    chart.roundedCorners = False
    chart.height, chart.width = 8.5, 18
    for k, col in enumerate(series_cols):
        data = Reference(ws, min_col=col, min_row=header_row, max_row=rows[1])
        chart.add_data(data, titles_from_data=True)
        chart.series[-1].graphicalProperties.solidFill = (colours or SERIES)[k]
        chart.series[-1].graphicalProperties.line.noFill = True
    chart.set_categories(Reference(ws, min_col=cats[0], min_row=rows[0], max_row=rows[1]))
    chart.gapWidth = 60
    chart.y_axis.scaling.min = 0
    if y_max:
        chart.y_axis.scaling.max = y_max
    chart.y_axis.majorGridlines = chart.y_axis.majorGridlines
    chart.x_axis.delete = False
    chart.y_axis.delete = False
    chart.legend.position = "b"
    chart.legend.overlay = False
    chart.title.overlay = False
    chart.y_axis.title.overlay = False
    return chart


# ------------------------------------------------------------------------ sheets


def guide(wb: Workbook) -> None:
    ws = wb.active
    ws.title = "Guide"
    title(ws, "Emergent language between LLM agents: results", "Information-theoretic analysis of the noiseless experiments (stage 1: synthetic shapes; stage 2: real photographs).")
    rows = [
        ["Sheet", "Content"],
        ["S1 Performance", "Stage 1: exact success and accuracy per attribute for each condition, with the perception ceiling."],
        ["S1 Language", "Stage 1: length, entropy, information per message, vocabulary and compression, against English."],
        ["S1 Rounds", "Stage 1: the same measures in each pass over the 30 images (runs with 2 passes)."],
        ["S2 Performance", "Stage 2: success (DINOv2 rank 1), task score, mean rank, right category and truncation per run."],
        ["S2 Entropy", "Stage 2: entropy per word and per token, bits per message and H(m), against English."],
        ["S2 Compression", "Stage 2: redundancy, compression, vocabulary, Zipf slope and conditional entropy."],
        ["S2 Rounds", "Stage 2: success, entropy and active vocabulary in each pass over the 40 photos (4-pass runs)."],
        ["S2 Symbols", "Stage 2: messages that contain emoji or Chinese characters, their success, and emoji use per pass."],
        ["S2 Zipf", "Stage 2: word rank-frequency data and log-log chart."],
        ["Figures", "The figures used in the report (PNG)."],
        [],
        ["Metric", "Definition"],
        ["Success (stage 1)", "Rx reconstructed all four attributes (shape, colour, position, size) exactly."],
        ["Success (stage 2)", "The source photo is the nearest of the 40 candidates to the reconstruction (DINOv2 cosine). Chance = 1/40."],
        ["Task score", "1 - (rank - 1) / 39, where rank is the position of the source photo among the 40 (DINOv2)."],
        ["Right category", "The nearest photo has the same category as the source (car, bike, house, flower, animal)."],
        ["Cut by limit", "Share of messages longer than the 5-token limit, which the channel shortened."],
        ["H/word, H/token", "Shannon entropy of the unigram distribution in bits per symbol (Miller-Madow estimator), on random samples of the same size for every corpus (stage 1: 300 words or tokens; stage 2: 400 words or 500 tokens; 300 draws)."],
        ["ΔH", "Agents minus English. A negative value means the agents' language has lower entropy than English."],
        ["Bits/msg", "Information per message, unigram estimate: entropy per token (all messages) x mean tokens per message."],
        ["H_min", "Minimum bits a message must carry: log2 180 in stage 1 (3 shapes x 4 colours x 5 positions x 3 sizes), log2 40 in stage 2 (40 candidate photos)."],
        ["Bits/msg ÷ H_min", "How many times more information than the minimum the messages carry."],
        ["H(m)", "Entropy of whole messages within one pass over the images (max log2 30 = 4.91 in stage 1, log2 40 = 5.32 in stage 2)."],
        ["Redundancy", "1 - H / log2 K. 'Full vocabulary' uses K = 151,665 Qwen tokens; 'observed' uses the words actually used."],
        ["Compression", "Compressed size in bits per character (container header removed). Lower = more repetitive."],
        ["Zipf slope", "Slope of log frequency against log rank for the 100 most frequent words (natural language is near -1)."],
        ["English (Alice)", "Passages of Alice's Adventures in Wonderland with the same number of messages and the same words per message as the agents."],
        ["English template (S1)", "The fixed English sentence for each of the 30 images, e.g. 'There are 1 object: large yellow square located in the lower-right.'"],
        ["English captions (S2)", "The 40 hand-written captions of the same photos."],
        [],
        ["Source", "Episode logs in results/stage1 and results/stage2; numbers from results/stage*/info_theory/*.csv, made by python -m emergent.analysis.stage1_info / stage2_info."],
    ]
    for i, row in enumerate(rows):
        r = 4 + i
        for c, v in enumerate(row, 1):
            cell = ws.cell(r, c, v)
            cell.font = Font(name=FONT, size=10, bold=(c == 1 or row[0] in ("Sheet", "Metric")))
            cell.alignment = Alignment(wrap_text=True, vertical="top")
            if row and row[0] in ("Sheet", "Metric"):
                cell.font = Font(name=FONT, size=10, bold=True, color="FFFFFF")
                cell.fill = HEADER_FILL
    ws.column_dimensions["A"].width = 24
    ws.column_dimensions["B"].width = 120


def stage1(wb: Workbook) -> None:
    rows = read("results/stage1/info_theory/runs.csv")
    agents = [r for r in rows if r["kind"] == "agents"]
    alice = {r["group"]: r for r in rows if r["kind"] == "alice_matched"}
    tpl = next(r for r in rows if r["kind"] == "template")

    ws = wb.create_sheet("S1 Performance")
    title(ws, "Stage 1: task performance", "30 synthetic images x 3 seeds; Tx writes free text, Rx answers the four attributes. Success = all four exact.")
    headers = ["Id", "Condition", "Folder", "Episodes", "Successes", "Success", "Shape", "Colour", "Position", "Size", "Attribute score", "Rx valid answer"]
    data = [[r["group"], r["label"], S1_FOLDER[r["group"]], num(r["n"]), num(r["n_success"]), "=E{r}/D{r}", num(r["shape_accuracy"]), num(r["colour_accuracy"]),
             num(r["position_accuracy"]), num(r["size_accuracy"]), num(r["attribute_score"]), num(r["rx_valid_rate"])] for r in agents]
    data.append(["P", "Perception ceiling (Tx alone fills a JSON form, 7B, 784 px)", "02_perception_wide_sizes", 30, 19, "=E{r}/D{r}", None, None, 27 / 30, 22 / 30, None, None])
    first, last = table(ws, 4, headers, data, [None, None, None, "0", "0", "0.0%", "0.0%", "0.0%", "0.0%", "0.0%", "0.00", "0.0%"], [6, 44, 26, 10, 11, 10, 9, 9, 10, 9, 11, 11], highlight={len(data) - 1})
    note(ws, last + 1, "Perception ceiling: run 02_perception_wide_sizes (results/stage1/README.md); shape and colour were not reported separately.")
    note(ws, last + 2, "Shape and colour fail together only when Rx gave no valid answer (90 of 900 episodes); the real errors are position and size.")
    ws.add_chart(bar_chart("Stage 1: accuracy per attribute", "Accuracy", ws, (1,), [7, 8, 9, 10, 6], 4, (first, last - 1), 1.0, [SERIES[0], SERIES[1], SERIES[2], SERIES[3], SERIES[6]]), f"A{last + 4}")

    ws = wb.create_sheet("S1 Language")
    title(ws, "Stage 1: language measures against English", "Entropies on samples of 300 words / 300 tokens. ΔH = agents - English (negative = lower entropy than English).")
    ws["A3"], ws["B3"] = "H_min (bits) = log2(3x4x5x3)", "=LOG(180,2)"
    ws["A3"].font = Font(name=FONT, size=10, bold=True)
    ws["B3"].font = Font(name=FONT, size=10, bold=True)
    ws["B3"].number_format = "0.00"
    headers = ["Id", "Condition", "Words/msg", "Tokens/msg", "H/word agents", "H/word English", "ΔH word", "H/token agents", "H/token English", "ΔH token",
               "Bits/msg agents", "Bits/msg English", "Bits/msg ÷ H_min", "Vocabulary (words)", "Redundancy (full vocab)", "lzma bits/char agents", "lzma bits/char English", "H(m) per pass", "Distinct messages", "Zipf slope"]
    data = []
    for r in agents:
        a = alice[r["group"]]
        data.append([r["group"], r["label"], num(r["mean_words"]), num(r["mean_tokens"]), num(r["H_word_rarefied"]), num(a["H_word_rarefied"]), "=E{r}-F{r}",
                     num(r["H_token_rarefied"]), num(a["H_token_rarefied"]), "=H{r}-I{r}", num(r["bits_per_message_token"]), num(a["bits_per_message_token"]), "=K{r}/$B$3",
                     num(r["vocab_size_words"]), num(r["redundancy_token_full_vocab"]), num(r["lzma_bits_per_char_net"]), num(a["lzma_bits_per_char_net"]), num(r["H_message"]),
                     num(r["distinct_message_rate"]), num(r["zipf_slope_word"])])
    data.append(["T", "English template (same 30 images)", num(tpl["mean_words"]), num(tpl["mean_tokens"]), num(tpl["H_word_rarefied"]), None, None, num(tpl["H_token_rarefied"]), None, None,
                 num(tpl["bits_per_message_token"]), None, "=K{r}/$B$3", num(tpl["vocab_size_words"]), num(tpl["redundancy_token_full_vocab"]), num(tpl["lzma_bits_per_char_net"]), None, None, None, num(tpl["zipf_slope_word"])])
    f2 = "0.00"
    first, last = table(ws, 5, headers, data, [None, None, "0.0", "0.0", f2, f2, "+0.00;-0.00", f2, f2, "+0.00;-0.00", "0.0", "0.0", "0.0", "0", f2, f2, f2, f2, "0.0%", f2],
                        [6, 40] + [11] * 18, highlight={len(data) - 1})
    note(ws, last + 1, "Ids: B baseline, S scores + headed notes, C diagnostic coach, CN coach + notes, O outcome images, R5 reflect every 5, F free notes. Max H(m) = log2 30 = 4.91.")
    ws.add_chart(bar_chart("Stage 1: entropy per token, agents vs English", "Bits per token (N = 300)", ws, (1,), [8, 9], 5, (first, last - 1), None, [SERIES[0], SERIES[1]]), f"A{last + 3}")
    ws.add_chart(bar_chart("Stage 1: bits per message", "Bits per message", ws, (1,), [11, 12], 5, (first, last - 1), None, [SERIES[0], SERIES[1]]), f"K{last + 3}")

    rounds = read("results/stage1/info_theory/rounds.csv")
    ws = wb.create_sheet("S1 Rounds")
    title(ws, "Stage 1: by pass over the 30 images", "Runs O, R5 and F made 2 passes per seed. Entropy per word on samples of 200 words.")
    headers = ["Id", "Condition", "Round", "Success", "Position", "Size", "Words/msg", "H/word (N=200)", "Active vocabulary (per seed)"]
    data = [[r["group"], r["label"], int(r["round"]), num(r["success"]), num(r["position_accuracy"]), num(r["size_accuracy"]), num(r["mean_words"]), num(r["H_word_rarefied"]), num(r["active_vocab_per_seed"])] for r in rounds]
    first, last = table(ws, 4, headers, data, [None, None, "0", "0.0%", "0.0%", "0.0%", "0.0", "0.00", "0.0"], [6, 40, 8, 10, 10, 10, 11, 12, 14])
    top = last + 3
    ws.cell(top, 1, "Success by pass (from the table above)").font = Font(name=FONT, bold=True, size=10)
    groups = []
    for r in rounds:
        if r["group"] not in groups:
            groups.append(r["group"])
    pivot = [[g, *[f"=D{first + i}" for i, r in enumerate(rounds) if r["group"] == g]] for g in groups]
    p_first, p_last = table(ws, top + 1, ["Id", "Pass 1", "Pass 2"], pivot, [None, "0.0%", "0.0%"])
    ws.add_chart(bar_chart("Stage 1: success by pass", "Success (all four attributes)", ws, (1,), [2, 3], top + 1, (p_first, p_last), None, [SERIES[0], SERIES[1]]), f"E{top}")


def stage2(wb: Workbook) -> None:
    rows = read("results/stage2/info_theory/runs.csv")
    agents = [r for r in rows if r["kind"] == "agents" and r["field"] == "received"]
    sent = {r["run"]: r for r in rows if r["kind"] == "agents" and r["field"] == "sent"}
    alice = {r["run"]: r for r in rows if r["kind"] == "alice_matched"}
    cap = next(r for r in rows if r["kind"] == "captions")

    ws = wb.create_sheet("S2 Performance")
    title(ws, "Stage 2: task performance", "40 photos; Tx writes a message, Rx writes an image prompt, SD-Turbo draws it. Success = source photo is DINOv2 rank 1 of 40.")
    ws["A3"], ws["B3"] = "Chance level", "=1/40"
    ws["B3"].number_format = "0.0%"
    ws["A3"].font = ws["B3"].font = Font(name=FONT, size=10, bold=True)
    headers = ["Run", "Condition", "Pressure", "Seeds", "Rounds", "Episodes", "Success", "Success ÷ chance", "Task score", "Mean rank", "Right category", "Cut by limit", "Tx tokens written (median)", "Tokens received (mean)"]
    data = [[r["run"], r["label"], S2_PRESSURE[r["run"]], num(r["n_seeds"]), num(r["n_rounds"]), num(r["n_messages"]), num(r["success"]), "=G{r}/$B$3", num(r["task_score"]), num(r["mean_rank"]),
             num(r["category_accuracy"]), num(r["truncated_rate"]), num(sent[r["run"]]["sent_median_tokens"]), num(r["mean_tokens"])] for r in agents]
    first, last = table(ws, 5, headers, data, [None, None, None, "0", "0", "0", "0.0%", "0.0", "0.000", "0.00", "0.0%", "0.0%", "0", "0.0"], [6, 30, 14, 7, 8, 9, 9, 10, 10, 9, 10, 10, 12, 12])
    note(ws, last + 1, "Run 12 is partial (seed 0 only, 129 of 160 episodes). Runs 03 and 04 are excluded (their memory did not work).")
    ws.add_chart(bar_chart("Stage 2: success per run", "Success (DINOv2 rank 1)", ws, (1,), [7], 5, (first, last), 1.0), f"A{last + 3}")

    ws = wb.create_sheet("S2 Entropy")
    title(ws, "Stage 2: entropy against English", "Entropy per word on samples of 400 words, per token on samples of 500 tokens. ΔH = agents - English (negative = lower entropy than English).")
    ws["A3"], ws["B3"] = "H_min (bits) = log2(40)", "=LOG(40,2)"
    ws["B3"].number_format = "0.00"
    ws["A3"].font = ws["B3"].font = Font(name=FONT, size=10, bold=True)
    headers = ["Run", "Condition", "Words/msg", "Tokens/msg", "H/word agents", "H/word English", "ΔH word", "H/word captions", "H/token agents", "H/token English", "ΔH token", "H/token captions",
               "H/word all msgs (bias-corr.)", "95% CI low", "95% CI high", "Bits/msg agents", "Bits/msg English", "Bits/msg ÷ H_min", "H(m) per pass", "Distinct messages"]
    data = []
    for r in agents:
        a = alice[r["run"]]
        data.append([r["run"], r["label"], num(r["mean_words"]), num(r["mean_tokens"]), num(r["H_word_rarefied"]), num(a["H_word_rarefied"]), "=E{r}-F{r}", num(cap["H_word_rarefied"]),
                     num(r["H_token_rarefied"]), num(a["H_token_rarefied"]), "=I{r}-J{r}", num(cap["H_token_rarefied"]), num(r["H_word_mm_boot_bc"]), num(r["H_word_mm_ci_low"]), num(r["H_word_mm_ci_high"]),
                     num(r["bits_per_message_token"]), num(a["bits_per_message_token"]), "=P{r}/$B$3", num(r["H_message"]), num(r["distinct_message_rate"])])
    data.append(["Cap", "English captions (same 40 photos)", num(cap["mean_words"]), num(cap["mean_tokens"]), num(cap["H_word_rarefied"]), None, None, None, num(cap["H_token_rarefied"]), None, None, None,
                 num(cap["H_word_mm_boot_bc"]), num(cap["H_word_mm_ci_low"]), num(cap["H_word_mm_ci_high"]), num(cap["bits_per_message_token"]), None, "=P{r}/$B$3", num(cap["H_message"]), None])
    f2 = "0.00"
    first, last = table(ws, 5, headers, data, [None, None, "0.0", "0.0", f2, f2, "+0.00;-0.00", f2, f2, f2, "+0.00;-0.00", f2, f2, f2, f2, "0.0", "0.0", "0.0", f2, "0.0%"],
                        [6, 30] + [11] * 18, highlight={len(data) - 1})
    note(ws, last + 1, "Runs 09 and 10 have messages that repeat one emoji until the 400-token cap (no loop stop before run 11), which lowers their token entropy artificially.")
    ws.cell(5, 21, "Success").font = Font(name=FONT, bold=True, color="FFFFFF", size=10)
    ws.cell(5, 21).fill = HEADER_FILL
    ws.cell(5, 21).alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
    ws.column_dimensions["U"].width = 10
    for i in range(first, last):
        ws.cell(i, 21, f"='S2 Performance'!G{i}").number_format = "0.0%"
        ws.cell(i, 21).font = Font(name=FONT, size=10)
    chart = bar_chart("Stage 2: bits per message (log scale)", "Bits per message", ws, (1,), [16, 17], 5, (first, last - 1), None, [SERIES[0], SERIES[1]])
    chart.y_axis.scaling.logBase = 10
    chart.y_axis.scaling.min = 1
    chart.y_axis.scaling.max = 1000
    ws.add_chart(chart, f"A{last + 21}")
    # Scatter: bits per message vs success, one series per kind of pressure.
    top = last + 3
    ws.cell(top, 22, "Bits/msg vs success, grouped by pressure").font = Font(name=FONT, bold=True, size=10)
    order = [("None", ["02"]), ("Token cost", ["09", "10", "11", "12"]), ("5-token limit", ["07", "08", "13", "14", "15"])]
    row_of = {r["run"]: first + i for i, r in enumerate(agents)}
    sc = ScatterChart()
    sc.title = "Stage 2: bits per message vs success"
    sc.style = 13
    sc.x_axis.title = "Bits per message (log scale)"
    sc.y_axis.title = "Success (DINOv2 rank 1)"
    r0 = top + 1
    for k, (kind, runs_) in enumerate(order):
        ws.cell(r0, 22, kind).font = Font(name=FONT, bold=True, size=10)
        ws.cell(r0, 23, "Bits/msg").font = Font(name=FONT, bold=True, size=10)
        ws.cell(r0, 24, "Success").font = Font(name=FONT, bold=True, size=10)
        for j, run in enumerate(runs_):
            ws.cell(r0 + 1 + j, 22, run)
            ws.cell(r0 + 1 + j, 23, f"=P{row_of[run]}").number_format = "0.0"
            ws.cell(r0 + 1 + j, 24, f"=U{row_of[run]}").number_format = "0.0%"
        xs = Reference(ws, min_col=23, min_row=r0 + 1, max_row=r0 + len(runs_))
        ys = Reference(ws, min_col=24, min_row=r0 + 1, max_row=r0 + len(runs_))
        series = Series(ys, xs, title=kind)
        series.marker.symbol = "circle"
        series.marker.size = 9
        series.marker.graphicalProperties.solidFill = SERIES[k]
        series.marker.graphicalProperties.line.solidFill = SERIES[k]
        series.graphicalProperties.line.noFill = True
        sc.series.append(series)
        r0 += len(runs_) + 2
    sc.x_axis.scaling.logBase = 10
    sc.x_axis.scaling.min = 10
    sc.x_axis.scaling.max = 1000
    sc.y_axis.scaling.min = 0
    sc.y_axis.scaling.max = 0.8
    sc.roundedCorners = False
    sc.height, sc.width = 8.5, 16
    sc.x_axis.delete = False
    sc.y_axis.delete = False
    sc.legend.position = "b"
    sc.legend.overlay = False
    sc.title.overlay = False
    ws.add_chart(sc, f"K{last + 21}")
    ws.add_chart(bar_chart("Stage 2: entropy per word, agents vs English", "Bits per word (N = 400)", ws, (1,), [5, 6], 5, (first, last - 1), None, [SERIES[0], SERIES[1]]), f"A{last + 3}")
    ws.add_chart(bar_chart("Stage 2: entropy per token, agents vs English", "Bits per token (N = 500)", ws, (1,), [9, 10], 5, (first, last - 1), None, [SERIES[0], SERIES[1]]), f"K{last + 3}")

    ws = wb.create_sheet("S2 Compression")
    title(ws, "Stage 2: redundancy, compression and distribution", "Compression in bits per character (header removed). Redundancy = 1 - H / log2 K.")
    headers = ["Run", "Condition", "gzip agents", "gzip English", "lzma agents", "lzma English", "lzma Δ (agents - English)", "bz2 agents", "bz2 English", "Redundancy (full vocab)", "Redundancy (observed words)",
               "Vocabulary (words)", "Vocabulary (tokens)", "Zipf slope", "H(w_t | w_t-1)", "H/char"]
    data = []
    for r in agents:
        a = alice[r["run"]]
        data.append([r["run"], r["label"], num(r["gzip_bits_per_char_net"]), num(a["gzip_bits_per_char_net"]), num(r["lzma_bits_per_char_net"]), num(a["lzma_bits_per_char_net"]), "=E{r}-F{r}",
                     num(r["bz2_bits_per_char_net"]), num(a["bz2_bits_per_char_net"]), num(r["redundancy_token_full_vocab"]), num(r["redundancy_word_observed"]), num(r["vocab_size_words"]),
                     num(r["token_vocab_size"]), num(r["zipf_slope_word"]), num(r["H_word_cond_mm"]), num(r["H_char_mm"])])
    data.append(["Cap", "English captions", num(cap["gzip_bits_per_char_net"]), None, num(cap["lzma_bits_per_char_net"]), None, None, num(cap["bz2_bits_per_char_net"]), None,
                 num(cap["redundancy_token_full_vocab"]), num(cap["redundancy_word_observed"]), num(cap["vocab_size_words"]), num(cap["token_vocab_size"]), num(cap["zipf_slope_word"]), num(cap["H_word_cond_mm"]), num(cap["H_char_mm"])])
    first, last = table(ws, 4, headers, data, [None, None] + ["0.00"] * 4 + ["+0.00;-0.00", "0.00", "0.00", "0.00", "0.00", "0", "0", "0.00", "0.00", "0.00"], [6, 30] + [11] * 14, highlight={len(data) - 1})
    note(ws, last + 1, "Vocabulary counts depend on the number of messages (120 to 480 per run); compare entropies at fixed sample size in 'S2 Entropy'.")
    ws.add_chart(bar_chart("Stage 2: compressed size (lzma)", "Bits per character", ws, (1,), [5, 6], 4, (first, last - 1), None, [SERIES[0], SERIES[1]]), f"A{last + 3}")

    rounds = read("results/stage2/info_theory/rounds.csv")
    ws = wb.create_sheet("S2 Rounds")
    title(ws, "Stage 2: by pass over the 40 photos", "Runs with 4 passes per seed. Entropy per word on samples of 200 words; active vocabulary = distinct words per pass (mean over seeds).")
    headers = ["Run", "Condition", "Round", "Success", "Words/msg", "H/word (N=200)", "H/token (all)", "Active vocabulary (per seed)", "Bits/msg (word)", "H(m)"]
    data = [[r["run"], r["label"], int(r["round"]), num(r["success"]), num(r["mean_words"]), num(r["H_word_rarefied_200"]), num(r["H_token_mm"]), num(r["active_vocab_per_seed"]),
             num(r["bits_per_message_word"]), num(r["H_message"])] for r in rounds]
    first, last = table(ws, 4, headers, data, [None, None, "0", "0.0%", "0.0", "0.00", "0.00", "0.0", "0.0", "0.00"], [6, 30, 8, 10, 10, 11, 11, 13, 11, 9])
    # Pivot (round x run) built with formulas, for the line charts.
    runs = sorted({r["run"] for r in rounds})
    for block, (col_src, name, fmt) in enumerate([(4, "Success", "0.0%"), (8, "Active vocabulary", "0.0"), (6, "Entropy per word", "0.00")]):
        top = last + 3 + block * 18
        ws.cell(top, 12, name).font = Font(name=FONT, bold=True, size=10)
        ws.cell(top + 1, 12, "Round").font = Font(name=FONT, bold=True, size=10)
        for j, run in enumerate(runs):
            ws.cell(top + 1, 13 + j, f"Run {run}").font = Font(name=FONT, bold=True, size=10)
        for rnd in range(1, 5):
            ws.cell(top + 1 + rnd, 12, rnd).font = Font(name=FONT, size=10)
            for j, run in enumerate(runs):
                src = next(first + i for i, r in enumerate(rounds) if r["run"] == run and int(r["round"]) == rnd)
                cell = ws.cell(top + 1 + rnd, 13 + j, f"={get_column_letter(col_src)}{src}")
                cell.number_format = fmt
                cell.font = Font(name=FONT, size=10)
        chart = LineChart()
        chart.title = f"Stage 2: {name.lower()} per round"
        chart.y_axis.title = name
        chart.x_axis.title = "Round"
        chart.roundedCorners = False
        chart.height, chart.width = 8, 14
        chart.add_data(Reference(ws, min_col=13, max_col=12 + len(runs), min_row=top + 1, max_row=top + 5), titles_from_data=True)
        chart.set_categories(Reference(ws, min_col=12, min_row=top + 2, max_row=top + 5))
        for k, s in enumerate(chart.series):
            s.graphicalProperties.line.solidFill = SERIES[k]
            s.graphicalProperties.line.width = 22000
            s.marker.symbol = "circle"
            s.marker.graphicalProperties.solidFill = SERIES[k]
            s.smooth = False
        chart.x_axis.delete = False
        chart.y_axis.delete = False
        chart.legend.position = "b"
        chart.legend.overlay = False
        chart.title.overlay = False
        ws.add_chart(chart, f"{get_column_letter(13 + len(runs) + 1)}{top}")


EMOJI = re.compile("[\U0001F000-\U0001FAFF\u2600-\u27BF\u2B00-\u2BFF]")
CJK = re.compile("[\u4e00-\u9fff]")
S2_FOLDERS = ["02_baseline", "07_limit5_control", "08_limit5_notes", "09_cost_control", "10_cost_notes", "11_cost_table_notes",
              "12_cost_table", "13_limit5_table", "14_limit5_table_reason", "15_limit5_table_partner"]


def symbols(wb: Workbook) -> None:
    ws = wb.create_sheet("S2 Symbols")
    title(ws, "Stage 2: messages with emoji or Chinese", "Counted on the received messages. Emoji: any pictograph or symbol character; Chinese: any CJK ideograph.")
    headers = ["Run", "Messages", "With emoji", "Emoji share", "In Chinese", "Chinese share", "At 400-token cap", "Success (emoji)", "Success (Chinese)", "Success (other)",
               "Emoji pass 1", "Emoji pass 2", "Emoji pass 3", "Emoji pass 4"]
    data = []
    for folder in S2_FOLDERS:
        eps = [json.loads(line) for f in sorted(glob.glob(f"results/stage2/{folder}/*/episodes.jsonl")) for line in open(f, encoding="utf-8") if line.strip()]
        msg = [e["channel"]["received_message"] or "" for e in eps]
        emo = [i for i, m in enumerate(msg) if EMOJI.search(m)]
        cjk = [i for i, m in enumerate(msg) if CJK.search(m)]
        other = [i for i in range(len(eps)) if i not in set(emo) | set(cjk)]
        rate = lambda idx: statistics.fmean(float(eps[i]["metrics"]["success"]) for i in idx) if idx else None
        passes = [sum(1 for i in emo if eps[i]["round"] == r) if r <= max(e["round"] for e in eps) else None for r in range(4)]
        data.append([folder[:2], len(eps), len(emo), "=C{r}/B{r}", len(cjk), "=E{r}/B{r}", sum(e["channel"]["received_token_count"] >= 399 for e in eps),
                     rate(emo), rate(cjk), rate(other), *passes])
    first, last = table(ws, 4, headers, data, [None, "0", "0", "0.0%", "0", "0.0%", "0", "0%", "0%", "0%", "0", "0", "0", "0"], [6, 10, 10, 10, 10, 10, 11, 11, 11, 11, 9, 9, 9, 9])
    note(ws, last + 1, "Emoji and Chinese appear only under a token cost (runs 09-11). In run 11, 120 of the 160 emoji messages come from seed 1.")
    ws.add_chart(bar_chart("Stage 2: messages with emoji or Chinese", "Messages", ws, (1,), [3, 5], 4, (first, last), None, [SERIES[3], SERIES[4]]), f"A{last + 3}")


def zipf(wb: Workbook) -> None:
    from collections import Counter

    from emergent.analysis.descriptive import words
    from emergent.analysis.stage2_info import alice_windows, alice_words

    def corpus(folder: str) -> list[str]:
        return [json.loads(line)["channel"]["received_message"] or "" for f in sorted(glob.glob(f"results/stage2/{folder}/*/episodes.jsonl")) for line in open(f, encoding="utf-8") if line.strip()]

    base = corpus("02_baseline")
    caps = [item["caption"] for item in json.loads(Path("data/stage2/metadata.json").read_text(encoding="utf-8"))]
    alice = alice_windows(alice_words(), [len(words(t)) for t in base], seed=2)
    sets = [("02 Baseline", base), ("09 Cost", corpus("09_cost_control")), ("13 Limit 5 + table + notes", corpus("13_limit5_table")), ("English (Alice, matched to 02)", alice), ("English captions", caps)]
    freqs = []
    for _, texts in sets:
        counts = sorted(Counter(w for t in texts for w in words(t)).values(), reverse=True)
        total = sum(counts)
        freqs.append([c / total for c in counts])
    ws = wb.create_sheet("S2 Zipf")
    title(ws, "Stage 2: word rank-frequency (Zipf)", "Relative frequency of each word against its rank, for three runs and the two English references. Plot on log-log axes.")
    n = max(len(f) for f in freqs)
    data = [[rank, *[f[rank - 1] if rank <= len(f) else None for f in freqs]] for rank in range(1, n + 1)]
    first, last = table(ws, 4, ["Rank", *[name for name, _ in sets]], data, ["0", *["0.00000"] * len(sets)], [8] + [16] * len(sets))
    sc = ScatterChart()
    sc.title = "Stage 2: word rank-frequency (Zipf)"
    sc.x_axis.title = "Rank (log scale)"
    sc.y_axis.title = "Relative frequency (log scale)"
    colours = [SERIES[0], SERIES[4], SERIES[3], SERIES[1], SERIES[2]]
    for k, (name, _) in enumerate(sets):
        m = len(freqs[k])
        series = Series(Reference(ws, min_col=2 + k, min_row=first, max_row=first + m - 1), Reference(ws, min_col=1, min_row=first, max_row=first + m - 1), title=name)
        series.marker.symbol = "none"
        series.graphicalProperties.line.solidFill = colours[k]
        series.graphicalProperties.line.width = 22000
        series.smooth = False
        sc.series.append(series)
    sc.x_axis.scaling.logBase = 10
    sc.y_axis.scaling.logBase = 10
    sc.x_axis.scaling.min = 1
    sc.y_axis.scaling.min = 0.0001
    sc.y_axis.scaling.max = 0.1
    sc.roundedCorners = False
    sc.height, sc.width = 9, 16
    sc.x_axis.delete = False
    sc.y_axis.delete = False
    sc.legend.position = "b"
    sc.legend.overlay = False
    sc.title.overlay = False
    ws.add_chart(sc, "H4")


def figures(wb: Workbook) -> None:
    ws = wb.create_sheet("Figures")
    title(ws, "Figures used in the report", "PNG versions of the figures (made by the analysis scripts into report/figures/).")
    items = [("stage1_accuracy.png", "Stage 1: accuracy per attribute"), ("stage1_entropy_bits.png", "Stage 1: entropy and bits per message"),
             ("info_success.png", "Stage 2: success per run"), ("info_entropy_bits.png", "Stage 2: entropy and bits per message"),
             ("info_bits_vs_success.png", "Stage 2: bits per message vs success"), ("info_compression.png", "Stage 2: compression"),
             ("info_zipf.png", "Stage 2: Zipf"), ("info_rounds.png", "Stage 2: per round")]
    row = 4
    for name, caption in items:
        path = Path("report/figures") / name
        if not path.exists():
            continue
        ws.cell(row, 1, caption).font = Font(name=FONT, bold=True, size=11)
        img = Image(str(path))
        scale = 760 / img.width
        img.width, img.height = int(img.width * scale), int(img.height * scale)
        ws.add_image(img, f"A{row + 1}")
        row += 2 + int(img.height / 20) + 1


def report_pngs(wb: Workbook) -> None:
    """Embed the PNG version of some report figures next to their native charts."""
    items = [("S1 Rounds", "A32", "s1_success_by_pass.png"), ("S2 Entropy", "A56", "s2_bits_message.png"),
             ("S2 Entropy", "K56", "s2_bits_vs_success.png"), ("S2 Zipf", "H25", "s2_zipf.png"),
             ("S2 Rounds", "AC63", "s2_rounds_entropy.png")]
    for sheet, cell, name in items:
        path = Path("report/figures") / name
        if not path.exists():
            continue
        ws = wb[sheet]
        ws[cell] = f"Picture for the report: figures/{name} (made by scripts/report_figures.py)"
        ws[cell].font = Font(name=FONT, bold=True, size=10)
        img = Image(str(path))
        scale = 560 / img.width
        img.width, img.height = int(img.width * scale), int(img.height * scale)
        row = ws[cell].row + 1
        ws.add_image(img, f"{ws[cell].column_letter}{row}")


def main() -> None:
    wb = Workbook()
    guide(wb)
    stage1(wb)
    stage2(wb)
    symbols(wb)
    zipf(wb)
    report_pngs(wb)
    figures(wb)
    for ws in wb.worksheets:
        ws.sheet_view.showGridLines = False
        ws.freeze_panes = None
    OUT.parent.mkdir(parents=True, exist_ok=True)
    wb.save(OUT)
    print(OUT)


if __name__ == "__main__":
    main()
