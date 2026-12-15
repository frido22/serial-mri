"""Render the review with the private text and local measurements."""

from pathlib import Path
from string import ascii_uppercase
from xml.sax.saxutils import escape
import csv
import json
import numpy as np
import SimpleITK as sitk
from scipy import ndimage as nd
from common import Project, parser, xyz
from PIL import Image
from datetime import date
from reportlab.pdfgen import canvas
from reportlab.lib.utils import ImageReader
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import Paragraph, Table, TableStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib import colors
from functools import lru_cache


def render(project, doc, fonts):
    file = project.out / "review.pdf"
    names = project.site_names
    labels = (*names, project.loss_name)
    titles = [name.title() for name in labels]
    first, second = project.primary
    here = project.results
    visits = project.rows

    def scan_date(i):
        return date.fromisoformat(visits[i]["date"])

    followup = sorted(project.followup, key=scan_date)
    primary = sorted(first + second, key=scan_date)

    brain = xyz(project.grid) > 0
    load = project.aligned
    total = len(doc["pages"])
    y = 0
    F, B = "AR", "AB"
    for key, font in [(F, "Arial"), (B, "Arial Bold")]:
        pdfmetrics.registerFont(TTFont(key, str(fonts / (font + ".ttf"))))
    c = canvas.Canvas(str(file), pagesize=(612, 792), pageCompression=1)
    c.setTitle(doc["title"])
    c.setSubject(doc["credit"])
    c.setAuthor("Independent case review")
    X, W = 44, 524

    def text(x, y, s, bold=False, align="left"):
        c.setFont(B if bold else F, 11)
        {"left": c.drawString, "center": c.drawCentredString, "right": c.drawRightString}[align](x, y, s)

    def page(title, n):
        nonlocal y
        text(X, 751, title, True)
        text(568, 751, "Confidential     /     " + str(n), "", "right")
        c.setLineWidth(0.55)
        c.line(X, 742, 568, 742)
        c.bookmarkPage("p" + str(n))
        c.addOutlineEntry(title, "p" + str(n))
        text(568, 27, doc["date"], False, "right")
        if n != total:
            text(X, 27, f"Contents   /   {total}")
            c.linkRect("", f"p{total}", (X, 20, X + 97, 39), thickness=0)
        y = 726

    def style(bold=False, lead=14.5):
        return ParagraphStyle(
            "text", fontName=B if bold else F, fontSize=11, leading=lead, textColor=colors.black
        )

    def para(s, b=False, gap=9):
        nonlocal y
        p = Paragraph(s, style(b))
        h = p.wrap(W, 740)[1]
        y -= h
        p.drawOn(c, X, y)
        y -= gap

    def head(s):
        nonlocal y
        y -= 4
        para(s, True, 4)

    def grid(widths, rows):
        nonlocal y
        lines = [[Paragraph(str(x), style(i == 0, 13.6)) for x in row] for i, row in enumerate(rows)]
        t = Table(lines, colWidths=widths)
        t.setStyle(
            TableStyle(
                [
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ("LINEABOVE", (0, 0), (-1, 0), 0.6, colors.black),
                    ("LINEBELOW", (0, 0), (-1, 0), 0.45, colors.black),
                    ("LINEBELOW", (0, -1), (-1, -1), 0.6, colors.black),
                    ("TOPPADDING", (0, 0), (-1, -1), 5),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                    ("LEFTPADDING", (0, 0), (-1, -1), 4),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 4),
                ]
            )
        )
        y -= t.wrap(W, 740)[1]
        t.drawOn(c, X, y)
        y -= 12

    def border(m, px, py, s):
        path = c.beginPath()
        for i, j in zip(*np.where(m)):
            for u, v in [(0, 1), (0, -1), (1, 0), (-1, 0)]:
                if 0 <= i + u < m.shape[0] and 0 <= j + v < m.shape[1] and m[i + u, j + v]:
                    continue
                x0, y0 = i + 0.5 + u * 0.5, j + 0.5 + v * 0.5
                path.moveTo(px + (x0 - v * 0.5) * s, py + (y0 - u * 0.5) * s)
                path.lineTo(px + (x0 + v * 0.5) * s, py + (y0 + u * 0.5) * s)
        c.saveState()
        c.setLineCap(1)
        for gray, w in [(0, 1.85), (1, 0.8)]:
            c.setStrokeGray(gray)
            c.setLineWidth(w)
            c.drawPath(path, stroke=1, fill=0)
        c.restoreState()

    def table(path):
        with (here / path).open() as stream:
            return list(csv.DictReader(stream))

    def stamp(i):
        return i + "   " + scan_date(i).strftime("%d %b %Y")

    depth = np.load(project.geometry)["brain_depth"]
    left = (depth > 3) & (np.arange(len(depth))[:, None, None] < project.reference_stop)
    regions = load(here / "symmetric/trajectory/regions.nii.gz")
    masks = {name: regions == code for code, name in enumerate(labels, 2)}
    # First maximum breaks ties at the lower axial index.
    slices = {name: int(m.sum(axis=(0, 1)).argmax()) for name, m in masks.items()}

    # Keep the same whole-brain field of view across visits.
    xs, ys = np.where(brain.any(axis=2))
    frame = (
        max(0, xs.min() - 10), min(brain.shape[0], xs.max() + 11),
        max(0, ys.min() - 10), min(brain.shape[1], ys.max() + 11),
    )

    def crop(name, side):
        z, mask = slices[name], masks[name]
        center = np.rint(nd.center_of_mass(mask[:, :, z])).astype(int)
        a, b = np.clip(center - side // 2, 0, np.array(mask.shape[:2]) - side)
        return a, b, z

    @lru_cache(maxsize=6)
    def display(i):
        v = project.array(i, "flair")
        hi = doc["white_levels"]["flair"] * np.median(v[left])
        return np.clip(v * (255 / hi), 0, 255).astype("uint8")

    def ax(i, k, x, top, width, span=None, mark=None):
        a, b, h, j = span or frame
        s = width / (b - a)
        pic = Image.fromarray(np.ascontiguousarray(display(i)[a:b, h:j, k].T[::-1]))
        bottom = top - s * (j - h)
        c.drawImage(ImageReader(pic), x, bottom, width, s * (j - h))
        if mark is not None:
            border(mark[a:b, h:j, k], x, bottom, s)

    def series(group):
        nonlocal y
        dates = {"same_unit": same_unit, "recent": recent}[group]
        step = 459 / len(dates)
        w = min(141, step - 6)
        a, b, h, j = frame
        height = w * (j - h) / (b - a)
        cols = [109 + (j + 0.5) * step - w / 2 for j in range(len(dates))]
        for x, i in zip(cols, dates):
            text(x + w / 2, y - 10, stamp(i), True, "center")
        y -= 18
        for name in labels:
            z, m = slices[name], masks[name]
            text(X, y - 21, name.title(), True)
            text(X, y - 38, "z = " + str(z))
            text(X, y - 58, "L         R")
            for x, i in zip(cols, dates):
                ax(i, z, x, y, w, mark=m)
                text(x + w / 2, y - height - 13, f"{sense(i)[name]:.2f}×", True, "center")
            y -= height + 20

    def sense(i):
        return {r["region"]: float(r["relative"]) for r in native_rows if r["visit"] == i}

    native_rows = table("symmetric/trajectory/native_grid.csv")
    t2_rows = {(r["visit"], r["region"]): r for r in table("panels/native_grid.csv")}
    scanners = {
        r["visit"]: r for r in table("symmetric/trajectory/protocol.csv") if r["sequence"] == "FLAIR"
    }

    units = {}
    for i in followup:
        unit = scanners[i]["device_group"]
        if unit:
            units.setdefault(unit, []).append(i)
    # Equal visit counts favor the first unit encountered in date order.
    same_unit = max(units.values(), key=len, default=[])
    recent = [i for i in followup if scan_date(i) > scan_date(primary[-1])]
    if len(same_unit) < 2 or not recent:
        raise ValueError("Panels require repeat scans on one unit and follow-up after the primary comparison")

    def chart(model, legend):
        nonlocal y
        base = y - 258
        rows = followup
        other = {i for i in rows if scanners[i]["model"] != model}
        dates = [scan_date(i) for i in rows]
        span = (dates[-1] - dates[0]).days
        steps = [91 + 461 * (d - dates[0]).days / span for d in dates]

        def yp(v):
            return base + (v - 0.6) * 140

        def marker(x, height, hollow, color=colors.black):
            c.setLineWidth(1.3)
            c.setStrokeColor(color)
            c.setFillColor(colors.white if hollow else color)
            c.circle(x, height, 3 if hollow else 1.9, fill=1)

        c.saveState()
        marker(103, y - 31, False)
        text(114, y - 35, f"{legend} ({len(rows) - len(other)} scans)")
        marker(362, y - 31, True)
        c.setFillColor(colors.black)
        text(373, y - 35, f"Other scanner models ({len(other)} scans)")
        c.setLineWidth(0.65)
        c.line(82, base, 82, yp(2) + 8)
        c.line(82, base, 561, base)
        for v in (0.75, 1, 1.25, 1.5, 1.75, 2):
            c.line(79, yp(v), 82, yp(v))
            text(74, yp(v) - 4, f"{v:g}×", False, "right")
        years = {}
        for xx, i, d in zip(steps, rows, dates):
            years.setdefault(d.year, []).append(xx)
            bold = i in same_unit
            c.line(xx, base, xx, base - 4)
            text(xx, base - 16, str(d.day), bold, "center")
            text(xx, base - 29, d.strftime("%b"), bold, "center")
        for year, xs in years.items():
            c.setLineWidth(0.45)
            c.line(xs[0] - 10, base - 35, xs[-1] + 10, base - 35)
            text((xs[0] + xs[-1]) / 2, base - 49, str(year), True, "center")

        styles = [("#66c2a5", []), ("#fc8d62", [6, 2.5]), ("#8da0cb", [1.5, 2.5])]
        for j, (label, (color, dash)) in enumerate(zip(labels, styles)):
            px = 99 + 163 * j
            c.setStrokeColor(colors.HexColor(color))
            c.setFillColor(colors.HexColor(color))
            c.setDash(dash)
            c.setLineWidth(1.65)
            c.line(px, y - 13, px + 31, y - 13)
            c.setDash([])
            text(px + 38, y - 17, label.title(), True)
            p = c.beginPath()
            for xx, i in zip(steps, rows):
                (p.moveTo if i == rows[0] else p.lineTo)(xx, yp(sense(i)[label]))
            c.setDash(dash)
            c.drawPath(p)
            c.setDash([])
            for xx, i in zip(steps, rows):
                marker(xx, yp(sense(i)[label]), i in other, colors.HexColor(color))
        c.restoreState()
        y = base - 59

    def aligned_t2():
        nonlocal y
        dates = (same_unit[0], same_unit[-1])
        radius = project.config["t2_radius_mm"]
        side = 2 * radius
        for j, i in enumerate(dates):
            text(212 + 235 * j, y - 10, stamp(i), True, "center")
        y -= 17
        for name in names:
            a, b, z = crop(name, side)
            outline = masks[name][a : a + side, b : b + side, z]

            # Align the outer edges of the 0.25 mm display pixels and the 1 mm mask.
            plane = sitk.Image(side * 4, side * 4, 1, sitk.sitkFloat32)
            plane.SetDirection(project.grid.GetDirection())
            plane.SetSpacing((0.25, 0.25, 1.0))
            start = (a - 0.375, b - 0.375, float(z))
            plane.SetOrigin(project.grid.TransformContinuousIndexToPhysicalPoint(start))
            text(X, y - 16, name.title(), True)
            text(X, y - 33, f"z = {z}")
            for j, i in enumerate(dates):
                row = t2_rows[i, name]
                data = project.resample(i, "t2", plane)[:, :, 0]
                white = project.config["t2_window"] * float(row["reference"])
                pic = Image.fromarray(np.clip(data.T[::-1] * (255 / white), 0, 255).astype("uint8"))
                x = 104 + 235 * j
                c.drawImage(ImageReader(pic), x, y - 216, 216, 216)
                border(outline, x, y - 216, 216 / side)
                text(x + 108, y - 230, f"{float(row['site_left']):.2f}×", True, "center")
            y -= 242

    def signal():
        samples = {
            (v["visit"], v["site"]): v
            for v in table("sites/region_samples.csv")
            if v["region"] == "site"
        }

        def pair(k, seq):
            return " / ".join(format(float(samples[k, site][seq]), ".2f") for site in names)

        grid(
            [106, 98, 98, 98, 124],
            [["Scan", "FLAIR", "T2", "ADC", "T1 before contrast"]]
            + [
                [date.fromisoformat(visits[v]["date"]).strftime("%d %b %Y")]
                + [pair(v, seq) for seq in ("flair", "t2", "adc", "pre")]
                for v in first + second
            ],
        )

    periods = {
        (r["early"], r["late"], r["method"], r["margin"], r["sector"]): int(r["net"]) / 1000
        for r in table("symmetric/periods.csv")
    }

    def amount(v):
        from decimal import Decimal, ROUND_HALF_UP

        value = Decimal(str(v)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
        return f"{value:+.2f}".replace("-", "−")

    methods = [
        ("raw", "FLAIR threshold"),
        ("corrected", "After N4 correction"),
        ("model", "Raidionics model"),
        ("combined", "Combined map"),
    ]

    def changes(m):
        return [
            amount(periods["+".join(first), "+".join(second), m, w, k])
            for w, k in [
                *(("main", label) for label in labels),
                ("main", "all"),
                ("wide", "all"),
            ]
        ]

    def volumes():
        grid(
            [146, 77, 69, 68, 73, 91],
            [["Definition", *titles, "Total", "Total, wider"]]
            + [[label] + changes(m) for m, label in methods],
        )

    def visits_table():
        fluidml = {q["visit"]: float(q["primary_ml"]) for q in table("cavity/summary.csv")}
        header = ["Visit", "Date", "Unit and model"]
        header += ["FLAIR<br/>" + t for t in titles]
        header += ["T2<br/>" + t for t in titles[:2]]
        rows = [header + ["Fluid<br/>mL"]]
        for i in followup:
            d = scan_date(i).strftime("%d %b %Y")
            group = scanners[i]["device_group"]
            unit = ascii_uppercase[int(group) - 1] if group and int(group) <= 26 else group or "–"
            scanner = f"<b>{unit}</b>&nbsp;&nbsp;{escape(scanners[i]['model'])}"
            ratios = sense(i)
            flair = [f"{ratios[tag]:.2f}" for tag in labels]
            t2 = [f"{float(t2_rows[i, tag]['site_left']):.2f}" for tag in names]
            rows.append([i, d, scanner, *flair, *t2, f"{fluidml[i]:.1f}"])
        grid([32, 72, 130, 59, 46, 43, 59, 46, 37], rows)

    def cavity():
        nonlocal y
        with np.load(here / "cavity/cavity_t1_adc.npz") as data:
            fluid = {i: data[i] for i in primary}
        points = np.argwhere(np.logical_or.reduce(list(fluid.values())))
        center = (points.min(0) + points.max(0)) // 2
        size = np.array([100, 110])
        x, h = np.clip(center[:2] - size // 2, 0, np.array(brain.shape[:2]) - size)
        span = (x, x + 100, h, h + 110)
        change = load(here / "symmetric/change.nii.gz")
        maps = {"Gain": change == 1, "Loss": change == 2}
        step = 459 / (len(primary) + len(maps))
        w = step - 5
        cols = [111 + step * j for j in range(len(primary))]
        map_cols = [111 + step * (len(primary) + j) for j in range(len(maps))]
        for x0, i in zip(cols, primary):
            text(x0 + w / 2, y - 10, i, True, "center")
            text(x0 + w / 2, y - 25, scan_date(i).strftime("%d %b %Y"), False, "center")
        for x0, label in zip(map_cols, maps):
            text(x0 + w / 2, y - 10, label, True, "center")
            text(x0 + w / 2, y - 25, "All four", False, "center")
        y -= 33
        for name in labels:
            z = slices[name]
            text(X, y - 17, name.title(), True)
            text(X, y - 34, f"z = {z}")
            for x0, i in zip(cols, primary):
                ax(i, z, x0, y, w, span, mark=fluid[i])
            for x0, mask in zip(map_cols, maps.values()):
                ax(primary[-1], z, x0, y, w, span, mark=mask)
            y -= w * 1.1 + 9

    def fluid_table(widths, header):
        rows = [header]
        summary = {r["visit"]: r for r in table("cavity/summary.csv")}
        for i in primary:
            r = summary[i]
            limits = "–".join(f"{float(r[k]):.1f}" for k in ("strict_ml", "broad_ml"))
            rows.append([stamp(i), f"{float(r['primary_ml']):.1f}", limits])
        grid(widths, rows)

    def drift_table(widths, header):
        data = {(r["site"], r["sequence"]): r for r in table("sites/drift.csv")}
        rows = [header]
        for seq, name in [
            ("flair", "FLAIR"),
            ("t2", "Conventional T2"),
            ("adc", "ADC"),
            ("pre", "T1 before contrast"),
        ]:
            row = [name]
            for site in names:
                r = data[site, seq]
                row += [
                    f"{float(r['site_delta']):+.3f}".replace("-", "−"),
                    f"{float(r['max_abs_left_drift']):.3f}",
                ]
            rows.append(row)
        grid(widths, rows)

    def adc_table(widths, header):
        data = {
            (r["visit"], r["site"]): r for r in table("diffusion/adc.csv") if r["registration"] == "adc"
        }
        rows = [header]
        for k in project.config["diffusion"]["pairs"]:
            row = [date.fromisoformat(visits[k]["date"]).strftime("%b %Y")]
            for site in (*names, "left"):
                r = data[k, site]
                row.append(f"{float(r['adc']):,g}")
                if site != "left":
                    row.append(f"{float(r['direct']):,.0f}")
            rows.append(row)
        grid(widths, rows)

    def spatial():
        regions = {r["region"]: r for r in table("symmetric/spatial.csv")}

        def counts(key):
            row = regions[key]
            n, a, b, k = [int(row[x]) for x in ("n", "first", "other", "both")]
            return [f"{n:,}", f"{a:,}", f"{b:,}", f"{k:,} ({100 * k / n:.1f}%)"]

        grid(
            [173, 72, 76, 79, 124],
            [["Newly bright area", "Points", "First", "Second", "Both"]]
            + [
                [label] + counts(k)
                for k, label in [
                    ("original", "All locations"),
                    *((name, name.title() + " side") for name in names),
                    ("wider margin", "Wider margin¹"),
                    ("outside", "Farther from both sites²"),
                ]
            ],
        )

    def thresholds():
        rows = table("symmetric/overlap.csv")

        def overlap(r):
            return f"{int(r['agree']):,} ({float(r['percent']):.1f}%)"

        columns = ["Main margin", "Wider margin", "Neither early scan bright"]
        headers = [
            label + "<br/>" + format(int(rows[4 * j]["locations"]), ",") + " locations"
            for j, label in enumerate(columns)
        ]
        grid(
            [113, 122, 131, 158],
            [["Minimum shift", *headers]]
            + [
                [s, overlap(rows[j]), overlap(rows[4 + j]), overlap(rows[8 + j])]
                for j, s in enumerate(["Direction only", "Over 5%", "Over 10%", "Over 20%"])
            ],
        )

    def paired():
        nonlocal y
        joint = load(here / "symmetric/support.nii.gz") == 4
        levels = {k: doc["white_levels"][k] for k in ("t2", "adc", "pre")}
        before, after = project.config["secondary"]
        dates = (min(before, key=scan_date), max(after, key=scan_date))
        side = doc["crop_width"]
        crops = [crop(name, side) for name in names]
        imgs = {}
        for k in dates:
            for name in levels:
                a = project.array(k, name)
                top = levels[name] * np.median(a[left & (a > 0)])
                imgs[k, name] = np.clip(a * 255 / top, 0, 255).astype("uint8")
        w = 110
        for j, (_, _, z) in enumerate(crops):
            x0 = 109 + 233 * j
            text(x0 + w + 3, y - 11, f"{titles[j]}, z = {z}", True, "center")
            for t, k in enumerate(dates):
                text(x0 + w / 2 + t * (w + 6), y - 29, k, False, "center")
        y -= 36
        for tag, lab in [("t2", "T2"), ("adc", "ADC"), ("pre", "T1 before")]:
            text(X, y - 18, lab, True)
            if tag == "pre":
                text(X, y - 33, "contrast", True)
            for j, (a, b, z) in enumerate(crops):
                x0 = 109 + 233 * j
                for t, k in enumerate(dates):
                    x = x0 + t * (w + 6)
                    block = imgs[k, tag][a : a + side, b : b + side, z]
                    pic = Image.fromarray(np.ascontiguousarray(block.T[::-1]))
                    c.drawImage(ImageReader(pic), x, y - w, w, w)
                    if t:
                        border(joint[a : a + side, b : b + side, z], x, y - w, w / side)
            y -= w + 7

    def visit_label(ids):
        if len(ids) == 1:
            return ids[0]
        start = followup.index(ids[0])
        if ids == followup[start : start + len(ids)]:
            return f"{ids[0]}–{ids[-1]}"
        return ", ".join(ids)

    windows = sorted(project.windows, key=lambda pair: len(pair[0]) != len(pair[1]))

    def volume_plot():
        nonlocal y
        c.saveState()

        def at(v):
            return 320 + 125 * v

        for x0, lab in [(X, "Earlier"), (111, "Later"), (501, "Main"), (562, "Wider")]:
            text(x0, y - 12, lab, True, "right" if x0 > 450 else "left")
        text(321, y - 12, "Net volume change, mL", True, "center")
        y -= 20
        c.setLineWidth(0.5)
        c.line(X, y, 568, y)
        c.setDash(2, 2)
        c.line(at(0), y - 4, at(0), y - 28 * len(windows))
        c.setDash()
        for i, (before, after) in enumerate(windows):
            yp = y - 14 - 28 * i
            if len(before) != len(after):
                c.setLineWidth(0.4)
                c.line(X, yp + 14, 568, yp + 14)
            text(X, yp - 4, visit_label(before), i == 0)
            text(111, yp - 4, visit_label(after), i == 0)
            early, late = "+".join(before), "+".join(after)
            main, wide = [periods[early, late, "combined", m, "all"] for m in ("main", "wide")]
            c.setLineWidth(0.8)
            c.line(at(wide), yp, at(main), yp)
            for value, xx, fill in [(wide, 562, 1), (main, 501, 0)]:
                c.setFillGray(fill)
                c.circle(at(value), yp, 3.4, stroke=1, fill=1)
                c.setFillGray(0)
                text(xx, yp - 4, amount(value), i == 0, "right")
        y -= 28 * len(windows) + 2
        c.line(at(-1), y, at(1), y)
        for k in [-1, -0.5, 0, 0.5, 1]:
            c.line(at(k), y, at(k), y - 3)
            text(at(k), y - 16, str(k).replace("-", "−"), False, "center")
        c.restoreState()
        y -= 26

    def contents():
        nonlocal y
        for n, pp, label in doc["contents"]:
            y -= 14
            text(X + 3, y, pp, True)
            if n >= doc["appendices_start"]:
                letter, rest = label.split(None, 1)
                text(X + 70, y, letter)
                text(X + 116, y, rest)
            else:
                text(X + 70, y, label)
            c.linkRect("", "p" + str(n), (X, y - 5, 568, y + 14), thickness=0)
            y -= 6
        y -= 12
        c.line(X, y, 568, y)
        y -= 9

    def references():
        nonlocal y
        for label, url in doc["references"]:
            y -= 17
            text(X, y, label)
            text(X + 190, y, url)
            c.linkURL(url, (X + 190, y - 3, 568, y + 11), relative=0, thickness=0)
        y -= 13

    draw = {
        f.__name__: f
        for f in (
            para,
            head,
            grid,
            series,
            chart,
            aligned_t2,
            signal,
            volumes,
            visits_table,
            cavity,
            drift_table,
            adc_table,
            fluid_table,
            spatial,
            thresholds,
            paired,
            volume_plot,
            contents,
            references,
        )
    }
    for n, sheet in enumerate(doc["pages"], 1):
        page(sheet["title"], n)
        for name, *args in sheet["blocks"]:
            draw[name](*args)
        if y < 40:
            raise ValueError(f"Content overflows page {n}")
        c.showPage()
    c.save()


if __name__ == "__main__":
    p = parser(__doc__)
    p.add_argument("--review", type=Path, required=True, help="Authorized review JSON")
    p.add_argument("--fonts", type=Path, default=Path("/System/Library/Fonts/Supplemental"))
    args = p.parse_args()
    if not args.measurements:
        p.error("--measurements is required to render the report")
    render(Project(args), json.loads(args.review.read_text()), args.fonts)
