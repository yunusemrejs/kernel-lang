// Native macOS CoreGraphics + CoreText + ImageIO renderer for M5 1080x1350 PNG figures.
// Reads a JSON figure specification from stdin and writes exact 1080x1350 RGBA PNGs.

import CoreGraphics
import CoreText
import Foundation
import ImageIO
import UniformTypeIdentifiers

let W: CGFloat = 1080.0
let H: CGFloat = 1350.0

struct RGB {
    let r: CGFloat
    let g: CGFloat
    let b: CGFloat
    let a: CGFloat
    init(_ hex: UInt32, _ alpha: CGFloat = 1.0) {
        self.r = CGFloat((hex >> 16) & 0xFF) / 255.0
        self.g = CGFloat((hex >> 8) & 0xFF) / 255.0
        self.b = CGFloat(hex & 0xFF) / 255.0
        self.a = alpha
    }
    var cgColor: CGColor {
        CGColor(colorSpace: CGColorSpaceCreateDeviceRGB(), components: [r, g, b, a])!
    }
}

let cBg = RGB(0xFAFAFC)
let cCard = RGB(0xFFFFFF)
let cBorder = RGB(0xCBD5E1)
let cGrid = RGB(0xE2E8F0)
let cInk = RGB(0x0F172A)
let cSub = RGB(0x475569)
let cMuted = RGB(0x64748B)
let cCobalt = RGB(0x1D4ED8)
let cCobaltSoft = RGB(0xDBEAFE)
let cSlate = RGB(0x64748B)
let cSlateBar = RGB(0x94A3B8)
let cAmber = RGB(0xD97706)
let cAmberSoft = RGB(0xFEF3C7)
let cEmerald = RGB(0x047857)
let cEmeraldSoft = RGB(0xD1FAE5)
let cRed = RGB(0xB91C1C)
let cRedSoft = RGB(0xFEE2E2)
let cTeal = RGB(0x0F766E)
let cTealSoft = RGB(0xCCFBF1)

func makeContext() -> CGContext {
    let cs = CGColorSpaceCreateDeviceRGB()
    let ctx = CGContext(
        data: nil,
        width: Int(W),
        height: Int(H),
        bitsPerComponent: 8,
        bytesPerRow: Int(W) * 4,
        space: cs,
        bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
    )!
    // Flip to top-left origin for intuitive layout math, with text matrix adjusted per draw.
    ctx.setAllowsAntialiasing(true)
    ctx.setShouldAntialias(true)
    ctx.setAllowsFontSmoothing(true)
    ctx.setShouldSmoothFonts(true)
    ctx.setFillColor(cBg.cgColor)
    ctx.fill(CGRect(x: 0, y: 0, width: W, height: H))
    return ctx
}

func savePNG(_ ctx: CGContext, to path: String) throws {
    guard let img = ctx.makeImage() else {
        throw NSError(domain: "render_figs", code: 1, userInfo: [NSLocalizedDescriptionKey: "makeImage failed"])
    }
    let url = URL(fileURLWithPath: path)
    try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
    guard let dest = CGImageDestinationCreateWithURL(url as CFURL, UTType.png.identifier as CFString, 1, nil) else {
        throw NSError(domain: "render_figs", code: 2, userInfo: [NSLocalizedDescriptionKey: "CGImageDestination failed"])
    }
    CGImageDestinationAddImage(dest, img, nil)
    if !CGImageDestinationFinalize(dest) {
        throw NSError(domain: "render_figs", code: 3, userInfo: [NSLocalizedDescriptionKey: "Finalize PNG failed"])
    }
}

// Coordinate conversion: top-down y -> CG bottom-up y
func cy(_ y: CGFloat) -> CGFloat { H - y }

func fillRoundedRect(_ ctx: CGContext, x: CGFloat, y: CGFloat, w: CGFloat, h: CGFloat, r: CGFloat, fill: RGB, stroke: RGB? = nil, lineWidth: CGFloat = 1.0, dashed: Bool = false) {
    let rect = CGRect(x: x, y: cy(y + h), width: w, height: h)
    let path = CGPath(roundedRect: rect, cornerWidth: r, cornerHeight: r, transform: nil)
    ctx.saveGState()
    ctx.addPath(path)
    ctx.setFillColor(fill.cgColor)
    ctx.fillPath()
    if let s = stroke {
        ctx.addPath(path)
        ctx.setStrokeColor(s.cgColor)
        ctx.setLineWidth(lineWidth)
        if dashed {
            ctx.setLineDash(phase: 0, lengths: [8, 5])
        }
        ctx.strokePath()
    }
    ctx.restoreGState()
}

func drawLine(_ ctx: CGContext, x1: CGFloat, y1: CGFloat, x2: CGFloat, y2: CGFloat, color: RGB, width: CGFloat = 1.0, dashed: Bool = false) {
    ctx.saveGState()
    ctx.setStrokeColor(color.cgColor)
    ctx.setLineWidth(width)
    if dashed {
        ctx.setLineDash(phase: 0, lengths: [7, 5])
    }
    ctx.move(to: CGPoint(x: x1, y: cy(y1)))
    ctx.addLine(to: CGPoint(x: x2, y: cy(y2)))
    ctx.strokePath()
    ctx.restoreGState()
}

func drawCircle(_ ctx: CGContext, cx: CGFloat, y: CGFloat, r: CGFloat, fill: RGB, stroke: RGB? = nil, lineWidth: CGFloat = 2.0) {
    let rect = CGRect(x: cx - r, y: cy(y + r), width: r * 2, height: r * 2)
    ctx.saveGState()
    ctx.setFillColor(fill.cgColor)
    ctx.fillEllipse(in: rect)
    if let s = stroke {
        ctx.setStrokeColor(s.cgColor)
        ctx.setLineWidth(lineWidth)
        ctx.strokeEllipse(in: rect)
    }
    ctx.restoreGState()
}

enum TextAlign { case left, center, right }

func makeFont(_ size: CGFloat, bold: Bool = false, mono: Bool = false) -> CTFont {
    let name: String
    if mono {
        name = bold ? "Menlo-Bold" : "Menlo-Regular"
    } else {
        name = bold ? "HelveticaNeue-Bold" : "HelveticaNeue"
    }
    return CTFontCreateWithName(name as CFString, size, nil)
}

@discardableResult
func drawText(_ ctx: CGContext, _ text: String, x: CGFloat, y: CGFloat, size: CGFloat, color: RGB = cInk, bold: Bool = false, mono: Bool = false, align: TextAlign = .left) -> CGFloat {
    let font = makeFont(size, bold: bold, mono: mono)
    let attrs: [NSAttributedString.Key: Any] = [
        NSAttributedString.Key(kCTFontAttributeName as String): font,
        NSAttributedString.Key(kCTForegroundColorAttributeName as String): color.cgColor,
    ]
    let astr = NSAttributedString(string: text, attributes: attrs)
    let line = CTLineCreateWithAttributedString(astr)
    var ascent: CGFloat = 0
    var descent: CGFloat = 0
    var leading: CGFloat = 0
    let width = CGFloat(CTLineGetTypographicBounds(line, &ascent, &descent, &leading))
    let drawX: CGFloat
    switch align {
    case .left: drawX = x
    case .center: drawX = x - width / 2.0
    case .right: drawX = x - width
    }
    // y is baseline top-down
    ctx.saveGState()
    ctx.textMatrix = .identity
    ctx.textPosition = CGPoint(x: drawX, y: cy(y))
    CTLineDraw(line, ctx)
    ctx.restoreGState()
    return width
}

func drawWrappedText(_ ctx: CGContext, _ text: String, x: CGFloat, y: CGFloat, maxWidth: CGFloat, size: CGFloat, lineHeight: CGFloat, color: RGB = cInk, bold: Bool = false, mono: Bool = false) -> CGFloat {
    let words = text.split(separator: " ").map(String.init)
    var lines: [String] = []
    var current = ""
    let font = makeFont(size, bold: bold, mono: mono)
    let attrs: [NSAttributedString.Key: Any] = [NSAttributedString.Key(kCTFontAttributeName as String): font]

    func measure(_ s: String) -> CGFloat {
        let line = CTLineCreateWithAttributedString(NSAttributedString(string: s, attributes: attrs))
        return CGFloat(CTLineGetTypographicBounds(line, nil, nil, nil))
    }

    for w in words {
        let cand = current.isEmpty ? w : "\(current) \(w)"
        if measure(cand) <= maxWidth || current.isEmpty {
            current = cand
        } else {
            lines.append(current)
            current = w
        }
    }
    if !current.isEmpty { lines.append(current) }
    var curY = y
    for ln in lines {
        drawText(ctx, ln, x: x, y: curY, size: size, color: color, bold: bold, mono: mono, align: .left)
        curY += lineHeight
    }
    return curY
}

func drawHeader(_ ctx: CGContext, tag: String, title: String, subtitle: String, titleSize: CGFloat = 34.0) {
    // Top accent rule
    fillRoundedRect(ctx, x: 0, y: 0, w: W, h: 10, r: 0, fill: cCobalt)
    // Eyebrow pill (auto-sized to tag text so wider tags never clip)
    let pillW: CGFloat = max(230, CGFloat(tag.count) * 8.6 + 34)
    fillRoundedRect(ctx, x: 56, y: 38, w: pillW, h: 30, r: 15, fill: cCobaltSoft)
    drawText(ctx, tag, x: 56 + pillW / 2.0, y: 58, size: 13.5, color: cCobalt, bold: true, mono: true, align: .center)
    // Title & subtitle
    drawText(ctx, title, x: 56, y: 112, size: titleSize, color: cInk, bold: true)
    drawText(ctx, subtitle, x: 56, y: 146, size: 18, color: cSub)
    drawLine(ctx, x1: 56, y1: 168, x2: W - 56, y2: 168, color: cGrid, width: 1.5)
}

func drawFooter(_ ctx: CGContext, commitsLine: String, thermalLine: String, extraLine: String? = nil, wrapExtra: Bool = false, topYOverride: CGFloat? = nil) {
    let topY: CGFloat = topYOverride ?? (wrapExtra ? 1230 : 1236)
    drawLine(ctx, x1: 56, y1: topY, x2: W - 56, y2: topY, color: cGrid, width: 1.5)
    var y = topY + 24
    let commitSize: CGFloat = commitsLine.count > 95 ? 12.2 : 13.5
    drawText(ctx, commitsLine, x: 56, y: y, size: commitSize, color: cInk, bold: true, mono: true)
    y += 21
    if let extra = extraLine {
        if wrapExtra {
            y = drawWrappedText(ctx, extra, x: 56, y: y, maxWidth: W - 112, size: 12.0, lineHeight: 16.0, color: cSub)
            y += 2
        } else {
            drawText(ctx, extra, x: 56, y: y, size: 13.0, color: cSub)
            y += 20
        }
    }
    _ = drawWrappedText(ctx, thermalLine, x: 56, y: y, maxWidth: W - 112, size: 12.0, lineHeight: 16.0, color: cMuted)
}

// =========================================================================
// FIGURE A: Per-Op TF/s by Shape (M=8192 + M=512/2048/8192 summary card)
// =========================================================================
func renderFigA(_ data: [String: Any], outPath: String) throws {
    let ctx = makeContext()
    drawHeader(
        ctx,
        tag: "M5 PER-OP ROOFLINE",
        title: "4-Bit Quantized Matmul: Per-Op TF/s",
        subtitle: data["subtitle"] as! String
    )

    // Legend row
    let legY: CGFloat = 196
    fillRoundedRect(ctx, x: 56, y: legY, w: 18, h: 18, r: 4, fill: cCobalt)
    drawText(ctx, "kernel-lang 4-bit QMM (M5)", x: 80, y: legY + 14, size: 14.5, color: cInk, bold: true)

    fillRoundedRect(ctx, x: 304, y: legY, w: 18, h: 18, r: 4, fill: cSlateBar)
    drawText(ctx, data["baseline_legend"] as! String, x: 328, y: legY + 14, size: 14.5, color: cInk, bold: false)

    fillRoundedRect(ctx, x: 604, y: legY, w: 18, h: 18, r: 4, fill: cAmberSoft, stroke: cAmber, lineWidth: 2.0, dashed: true)
    drawText(ctx, "llama.cpp Q4_0 (M0 Step A, not same-run)", x: 628, y: legY + 14, size: 14.5, color: cInk, bold: false)

    // Chart card
    let cardX: CGFloat = 56
    let cardY: CGFloat = 236
    let cardW: CGFloat = W - 112
    let cardH: CGFloat = 670
    fillRoundedRect(ctx, x: cardX, y: cardY, w: cardW, h: cardH, r: 16, fill: cCard, stroke: cBorder, lineWidth: 1.2)

    let plotL: CGFloat = 256
    let plotR: CGFloat = W - 128
    let plotW: CGFloat = plotR - plotL
    let plotT: CGFloat = cardY + 46
    let plotB: CGFloat = cardY + cardH - 58
    let xMax: CGFloat = 5.6
    let fPeak: CGFloat = CGFloat(data["f_peak"] as! Double)

    func xOf(_ v: CGFloat) -> CGFloat { plotL + (v / xMax) * plotW }

    // Gridlines 0..5 TF/s
    for tick in 0...5 {
        let tx = xOf(CGFloat(tick))
        drawLine(ctx, x1: tx, y1: plotT, x2: tx, y2: plotB, color: cGrid, width: 1.0)
        drawText(ctx, "\(tick).0", x: tx, y: plotB + 24, size: 14, color: cMuted, mono: true, align: .center)
    }
    drawText(ctx, "Throughput (TFLOP/s, higher is better)", x: (plotL + plotR) / 2.0, y: plotB + 46, size: 14.5, color: cSub, bold: true, align: .center)

    // F_peak dashed vertical line
    let peakX = xOf(fPeak)
    drawLine(ctx, x1: peakX, y1: plotT - 8, x2: peakX, y2: plotB, color: cRed, width: 2.0, dashed: true)
    drawText(ctx, String(format: "M1 Pro F_peak = %.1f TF/s", fPeak), x: peakX - 8, y: plotT - 14, size: 13.5, color: cRed, bold: true, mono: true, align: .right)

    let rows = data["rows"] as! [[String: Any]]
    let groupH: CGFloat = (plotB - plotT - 16) / CGFloat(rows.count)
    let barH: CGFloat = 31.0
    let barGap: CGFloat = 7.0

    for (idx, row) in rows.enumerated() {
        let gTop = plotT + 14 + CGFloat(idx) * groupH
        let label = row["label"] as! String
        let shape = row["shape"] as! String
        let klTf = CGFloat(row["kl_tflops"] as! Double)
        let mlxTf = CGFloat(row["mlx_tflops"] as! Double)
        let llamaTf = CGFloat(row["llama_tflops"] as! Double)
        let speedup = row["speedup_vs_mlx"] as! Double
        let klMfu = row["kl_mfu_pct"] as! Double

        // Left projection label
        let centerY = gTop + 48
        drawText(ctx, label, x: plotL - 18, y: centerY - 6, size: 18, color: cInk, bold: true, align: .right)
        drawText(ctx, shape, x: plotL - 18, y: centerY + 16, size: 13.5, color: cMuted, mono: true, align: .right)
        // Speedup pill under shape
        fillRoundedRect(ctx, x: plotL - 154, y: centerY + 26, w: 136, h: 24, r: 12, fill: cEmeraldSoft)
        drawText(ctx, String(format: "%.2fx vs MLX", speedup), x: plotL - 86, y: centerY + 42.5, size: 13, color: cEmerald, bold: true, mono: true, align: .center)

        // Bar 1: kernel-lang
        let y1 = gTop
        let w1 = max(4, xOf(klTf) - plotL)
        fillRoundedRect(ctx, x: plotL, y: y1, w: w1, h: barH, r: 5, fill: cCobalt)
        drawText(ctx, String(format: "%.2f TF/s (%.1f%%)", klTf, klMfu), x: plotL + w1 + 10, y: y1 + 21, size: 14.5, color: cCobalt, bold: true, mono: true)

        // Bar 2: Stock MLX
        let y2 = y1 + barH + barGap
        let w2 = max(4, xOf(mlxTf) - plotL)
        fillRoundedRect(ctx, x: plotL, y: y2, w: w2, h: barH, r: 5, fill: cSlateBar)
        drawText(ctx, String(format: "%.2f TF/s", mlxTf), x: plotL + w2 + 10, y: y2 + 21, size: 14, color: cSub, mono: true)

        // Bar 3: llama.cpp Q4_0
        let y3 = y2 + barH + barGap
        let w3 = max(4, xOf(llamaTf) - plotL)
        fillRoundedRect(ctx, x: plotL, y: y3, w: w3, h: barH, r: 5, fill: cAmberSoft, stroke: cAmber, lineWidth: 2.0, dashed: true)
        drawText(ctx, String(format: "%.2f TF/s", llamaTf), x: plotL + w3 + 10, y: y3 + 21, size: 14, color: cAmber, bold: true, mono: true)

        if idx < rows.count - 1 {
            drawLine(ctx, x1: cardX + 24, y1: gTop + groupH - 10, x2: cardX + cardW - 24, y2: gTop + groupH - 10, color: cGrid, width: 1.0)
        }
    }

    // Bottom insights & M-scaling summary card
    let sumY: CGFloat = 928
    let sumH: CGFloat = 282
    fillRoundedRect(ctx, x: 56, y: sumY, w: W - 112, h: sumH, r: 16, fill: cCard, stroke: cBorder, lineWidth: 1.2)
    drawText(ctx, "All Prefill Lengths (M = 512, 2048, 8192) — Paired ABBA vs Stock MLX", x: 82, y: sumY + 34, size: 18, color: cInk, bold: true)

    let tableRows = data["m_scaling_rows"] as! [[String: Any]]
    let cols: [CGFloat] = [82, 270, 440, 620, 810]
    let hdrY = sumY + 66
    drawText(ctx, "Projection", x: cols[0], y: hdrY, size: 14, color: cMuted, bold: true)
    drawText(ctx, "M=512 KL / MLX", x: cols[1], y: hdrY, size: 14, color: cMuted, bold: true)
    drawText(ctx, "M=2048 KL / MLX", x: cols[2], y: hdrY, size: 14, color: cMuted, bold: true)
    drawText(ctx, "M=8192 KL / MLX", x: cols[3], y: hdrY, size: 14, color: cMuted, bold: true)
    drawText(ctx, "M=8192 Speedup", x: cols[4], y: hdrY, size: 14, color: cMuted, bold: true)
    drawLine(ctx, x1: 80, y1: hdrY + 10, x2: W - 80, y2: hdrY + 10, color: cGrid, width: 1.2)

    var ry = hdrY + 36
    for tr in tableRows {
        drawText(ctx, tr["label"] as! String, x: cols[0], y: ry, size: 15, color: cInk, bold: true, mono: true)
        drawText(ctx, tr["m512"] as! String, x: cols[1], y: ry, size: 14.5, color: cSub, mono: true)
        drawText(ctx, tr["m2048"] as! String, x: cols[2], y: ry, size: 14.5, color: cSub, mono: true)
        drawText(ctx, tr["m8192"] as! String, x: cols[3], y: ry, size: 14.5, color: cCobalt, bold: true, mono: true)
        drawText(ctx, tr["speedup_8192"] as! String, x: cols[4], y: ry, size: 14.5, color: cEmerald, bold: true, mono: true)
        ry += 34
    }

    let note = data["highlight_note"] as! String
    _ = drawWrappedText(ctx, note, x: 82, y: sumY + 230, maxWidth: W - 164, size: 14.5, lineHeight: 20, color: cSub)

    drawFooter(
        ctx,
        commitsLine: data["commits_footer"] as! String,
        thermalLine: data["thermal_disclosure"] as! String,
        extraLine: "Per-op shapes at M=8192 shown in chart; llama.cpp Q4_0 per-op measured separately in M0 Step A (b3a9694, not same-run)."
    )
    try savePNG(ctx, to: outPath)
}

// =========================================================================
// FIGURE B: End-to-End Prefill tok/s (1k & 8k, 95% CIs + llama.cpp ref)
// =========================================================================
func renderFigB(_ data: [String: Any], outPath: String) throws {
    let ctx = makeContext()
    drawHeader(
        ctx,
        tag: "M5 END-TO-END PREFILL",
        title: "Qwen3.5-9B 4-Bit Prefill Throughput",
        subtitle: data["subtitle"] as! String
    )

    // Legend row
    let legY: CGFloat = 196
    fillRoundedRect(ctx, x: 56, y: legY, w: 18, h: 18, r: 4, fill: cSlateBar)
    drawText(ctx, data["baseline_legend"] as! String, x: 80, y: legY + 14, size: 14.5, color: cInk)

    fillRoundedRect(ctx, x: 368, y: legY, w: 18, h: 18, r: 4, fill: cCobalt)
    drawText(ctx, "Patched kernel-lang (Arm B)", x: 392, y: legY + 14, size: 14.5, color: cInk, bold: true)

    fillRoundedRect(ctx, x: 656, y: legY, w: 18, h: 18, r: 4, fill: cAmberSoft, stroke: cAmber, lineWidth: 2.0, dashed: true)
    drawText(ctx, "llama.cpp Q4_0 (not same-run)", x: 680, y: legY + 14, size: 14.5, color: cInk)

    // Main chart card
    let cardX: CGFloat = 56
    let cardY: CGFloat = 236
    let cardW: CGFloat = W - 112
    let cardH: CGFloat = 596
    fillRoundedRect(ctx, x: cardX, y: cardY, w: cardW, h: cardH, r: 16, fill: cCard, stroke: cBorder, lineWidth: 1.2)

    let plotL: CGFloat = 136
    let plotR: CGFloat = W - 92
    let plotT: CGFloat = cardY + 58
    let plotB: CGFloat = cardY + cardH - 94
    let plotH: CGFloat = plotB - plotT
    let yMax: CGFloat = CGFloat(data["y_max"] as! Double)

    func yOf(_ v: CGFloat) -> CGFloat { plotB - (v / yMax) * plotH }

    // Horizontal gridlines every 50 tok/s
    var tick: CGFloat = 0
    while tick <= yMax + 0.1 {
        let ty = yOf(tick)
        drawLine(ctx, x1: plotL, y1: ty, x2: plotR, y2: ty, color: cGrid, width: 1.0)
        drawText(ctx, String(format: "%.0f", tick), x: plotL - 14, y: ty + 5, size: 14, color: cMuted, mono: true, align: .right)
        tick += 50.0
    }
    drawText(ctx, "Prefill Throughput (tok/s, Student-t 95% CI whiskers)", x: plotL, y: cardY + 34, size: 15.5, color: cSub, bold: true)

    let groups = data["groups"] as! [[String: Any]]
    let groupSpan: CGFloat = (plotR - plotL) / CGFloat(groups.count)
    let barW: CGFloat = 92.0
    let gap: CGFloat = 22.0

    for (gi, grp) in groups.enumerated() {
        let gCenter = plotL + (CGFloat(gi) + 0.5) * groupSpan
        let startX = gCenter - (3 * barW + 2 * gap) / 2.0
        let bars = grp["bars"] as! [[String: Any]]
        let speedupLabel = grp["speedup_badge"] as! String

        for (bi, b) in bars.enumerated() {
            let bx = startX + CGFloat(bi) * (barW + gap)
            let med = CGFloat(b["median"] as! Double)
            let ciLo = CGFloat(b["ci_low"] as! Double)
            let ciHi = CGFloat(b["ci_high"] as! Double)
            let kind = b["kind"] as! String

            let topY = yOf(med)
            let bh = max(4.0, plotB - topY)

            if kind == "stock" {
                fillRoundedRect(ctx, x: bx, y: topY, w: barW, h: bh, r: 8, fill: cSlateBar)
            } else if kind == "patched" {
                fillRoundedRect(ctx, x: bx, y: topY, w: barW, h: bh, r: 8, fill: cCobalt)
            } else {
                fillRoundedRect(ctx, x: bx, y: topY, w: barW, h: bh, r: 8, fill: cAmberSoft, stroke: cAmber, lineWidth: 2.5, dashed: true)
            }

            // 95% CI whisker
            let cx = bx + barW / 2.0
            let yLo = yOf(ciLo)
            let yHi = yOf(ciHi)
            let wCol = (kind == "patched") ? cInk : cInk
            drawLine(ctx, x1: cx, y1: yHi, x2: cx, y2: yLo, color: wCol, width: 2.5)
            drawLine(ctx, x1: cx - 10, y1: yHi, x2: cx + 10, y2: yHi, color: wCol, width: 2.5)
            drawLine(ctx, x1: cx - 10, y1: yLo, x2: cx + 10, y2: yLo, color: wCol, width: 2.5)

            // Value above whisker
            let valY = min(topY, yHi) - 12
            let valCol = (kind == "patched") ? cCobalt : ((kind == "llama") ? cAmber : cSub)
            drawText(ctx, String(format: "%.1f", med), x: cx, y: valY, size: 17, color: valCol, bold: true, mono: true, align: .center)

            // Short label under bar
            let sub1 = b["sub1"] as! String
            let sub2 = b["sub2"] as! String
            drawText(ctx, sub1, x: cx, y: plotB + 22, size: 13.5, color: cInk, bold: (kind == "patched"), align: .center)
            drawText(ctx, sub2, x: cx, y: plotB + 39, size: 12, color: (kind == "llama") ? cAmber : cMuted, align: .center)
        }

        // Group title & speedup pill
        drawText(ctx, grp["title"] as! String, x: gCenter, y: plotB + 68, size: 18, color: cInk, bold: true, align: .center)
        fillRoundedRect(ctx, x: gCenter - 115, y: cardY + 56, w: 230, h: 30, r: 15, fill: cEmeraldSoft)
        drawText(ctx, speedupLabel, x: gCenter, y: cardY + 76, size: 14.5, color: cEmerald, bold: true, mono: true, align: .center)
    }

    // Divider between 1k and 8k groups
    let midX = plotL + groupSpan
    drawLine(ctx, x1: midX, y1: plotT + 40, x2: midX, y2: plotB + 50, color: cGrid, width: 1.5, dashed: true)

    // Bottom detail & parity verification card
    let dY: CGFloat = 856
    let dH: CGFloat = 356
    fillRoundedRect(ctx, x: 56, y: dY, w: W - 112, h: dH, r: 16, fill: cCard, stroke: cBorder, lineWidth: 1.2)
    drawText(ctx, "Exact ABBA Statistics & Parity Gate (Qwen3.5-9B 4-Bit MLX Weights)", x: 82, y: dY + 34, size: 18, color: cInk, bold: true)

    let tableRows = data["table_rows"] as! [[String: Any]]
    let cols: [CGFloat] = [82, 330, 470, 660, 845]
    let hdrY = dY + 66
    drawText(ctx, "Arm & Context", x: cols[0], y: hdrY, size: 13.5, color: cMuted, bold: true)
    drawText(ctx, "Median tok/s", x: cols[1], y: hdrY, size: 13.5, color: cMuted, bold: true)
    drawText(ctx, "95% Student-t CI", x: cols[2], y: hdrY, size: 13.5, color: cMuted, bold: true)
    drawText(ctx, "Paired Speedup", x: cols[3], y: hdrY, size: 13.5, color: cMuted, bold: true)
    drawText(ctx, "Run Scope", x: cols[4], y: hdrY, size: 13.5, color: cMuted, bold: true)
    drawLine(ctx, x1: 80, y1: hdrY + 10, x2: W - 80, y2: hdrY + 10, color: cGrid, width: 1.2)

    var ry = hdrY + 32
    for tr in tableRows {
        let isPatched = (tr["highlight"] as? Bool) ?? false
        let isRef = (tr["is_ref"] as? Bool) ?? false
        let col = isPatched ? cCobalt : (isRef ? cAmber : cInk)
        drawText(ctx, tr["name"] as! String, x: cols[0], y: ry, size: 13.5, color: col, bold: isPatched)
        drawText(ctx, tr["median"] as! String, x: cols[1], y: ry, size: 14, color: col, bold: isPatched, mono: true)
        drawText(ctx, tr["ci"] as! String, x: cols[2], y: ry, size: 13.5, color: cSub, mono: true)
        drawText(ctx, tr["speedup"] as! String, x: cols[3], y: ry, size: 14, color: isPatched ? cEmerald : cMuted, bold: isPatched, mono: true)
        drawText(ctx, tr["scope"] as! String, x: cols[4], y: ry, size: 13, color: isRef ? cAmber : cSub)
        ry += 29
    }

    // Parity & Decode strip inside bottom of card
    fillRoundedRect(ctx, x: 80, y: dY + 266, w: W - 160, h: 68, r: 10, fill: cEmeraldSoft)
    drawText(ctx, data["parity_line_1"] as! String, x: 96, y: dY + 294, size: 11.8, color: cEmerald, bold: true, mono: true)
    drawText(ctx, data["parity_line_2"] as! String, x: 96, y: dY + 318, size: 11.8, color: cInk, mono: true)

    drawFooter(
        ctx,
        commitsLine: data["commits_footer"] as! String,
        thermalLine: data["thermal_disclosure"] as! String,
        extraLine: data["extra_footer"] as! String,
        wrapExtra: true
    )
    try savePNG(ctx, to: outPath)
}

// =========================================================================
// FIGURE C: Milestone Timeline (M0 -> M1 -> M2 -> M3 -> M4 -> M5)
// =========================================================================
func renderFigC(_ data: [String: Any], outPath: String) throws {
    let ctx = makeContext()
    drawHeader(
        ctx,
        tag: "PROJECT TRAJECTORY",
        title: data["title"] as! String,
        subtitle: data["subtitle"] as! String
    )

    let stages = data["stages"] as! [[String: Any]]
    let spineX: CGFloat = 108
    let cardX: CGFloat = 158
    let cardW: CGFloat = W - cardX - 56
    let startY: CGFloat = 186
    let cardH: CGFloat = 158
    let gapY: CGFloat = 16

    // Vertical timeline spine
    let firstCY = startY + cardH / 2.0
    let lastCY = startY + CGFloat(stages.count - 1) * (cardH + gapY) + cardH / 2.0
    drawLine(ctx, x1: spineX, y1: firstCY, x2: spineX, y2: lastCY, color: cBorder, width: 4.0)

    for (idx, st) in stages.enumerated() {
        let cyCard = startY + CGFloat(idx) * (cardH + gapY)
        let midY = cyCard + cardH / 2.0
        let tone = st["tone"] as! String
        let accent: RGB
        let pillBg: RGB
        switch tone {
        case "gap":
            accent = cAmber; pillBg = cAmberSoft
        case "win":
            accent = cCobalt; pillBg = cCobaltSoft
        case "green":
            accent = cEmerald; pillBg = cEmeraldSoft
        case "partial":
            accent = cTeal; pillBg = cTealSoft
        default:
            accent = cSlate; pillBg = RGB(0xF1F5F9)
        }

        // Node circle on spine
        drawCircle(ctx, cx: spineX, y: midY, r: 25, fill: accent, stroke: cBg, lineWidth: 3.5)
        drawText(ctx, st["code"] as! String, x: spineX, y: midY + 6, size: 16, color: RGB(0xFFFFFF), bold: true, mono: true, align: .center)

        // Connector tick
        drawLine(ctx, x1: spineX + 25, y1: midY, x2: cardX, y2: midY, color: cBorder, width: 2.5)

        // Milestone card
        let isHighlight = (tone == "win")
        fillRoundedRect(
            ctx,
            x: cardX,
            y: cyCard,
            w: cardW,
            h: cardH,
            r: 13,
            fill: cCard,
            stroke: isHighlight ? cCobalt : cBorder,
            lineWidth: isHighlight ? 2.5 : 1.2
        )
        // Left accent stripe
        fillRoundedRect(ctx, x: cardX, y: cyCard + 10, w: 6, h: cardH - 20, r: 3, fill: accent)

        // Title + commit pill
        drawText(ctx, st["title"] as! String, x: cardX + 22, y: cyCard + 30, size: 18.5, color: cInk, bold: true)

        let badge = st["badge"] as! String
        let badgeW: CGFloat = max(130, CGFloat(badge.count) * 8.2 + 24)
        fillRoundedRect(ctx, x: cardX + cardW - badgeW - 16, y: cyCard + 11, w: badgeW, h: 25, r: 12.5, fill: pillBg)
        drawText(ctx, badge, x: cardX + cardW - badgeW / 2.0 - 16, y: cyCard + 28, size: 12.0, color: accent, bold: true, mono: true, align: .center)

        // Metric headline
        let metricStr = st["metric"] as! String
        let metricSize: CGFloat = metricStr.count > 90 ? 12.6 : (metricStr.count > 78 ? 13.4 : 14.5)
        drawText(ctx, metricStr, x: cardX + 22, y: cyCard + 58, size: metricSize, color: accent, bold: true, mono: true)

        // 2-to-3-line factual detail
        _ = drawWrappedText(ctx, st["detail"] as! String, x: cardX + 22, y: cyCard + 82, maxWidth: cardW - 40, size: 13.5, lineHeight: 18.5, color: cSub)

        // Source commit & file
        drawText(ctx, st["source"] as! String, x: cardX + 22, y: cyCard + cardH - 13, size: 11.8, color: cMuted, mono: true)
    }

    drawFooter(
        ctx,
        commitsLine: data["commits_footer"] as! String,
        thermalLine: data["thermal_disclosure"] as! String,
        extraLine: "All milestone metrics loaded programmatically from committed JSON files in results/m0..m5/ (zero hardcoded numbers)."
    )
    try savePNG(ctx, to: outPath)
}

// =========================================================================
// FIGURE D: Post-M3 M2 Authoring Eval (T01-T13, PARTIAL 13/20)
// =========================================================================
func formatInt(_ n: Int) -> String {
    let nf = NumberFormatter()
    nf.locale = Locale(identifier: "en_US_POSIX")
    nf.numberStyle = .decimal
    nf.groupingSeparator = ","
    nf.usesGroupingSeparator = true
    return nf.string(from: NSNumber(value: n)) ?? "\(n)"
}

func renderFigD(_ data: [String: Any], outPath: String) throws {
    let ctx = makeContext()
    drawHeader(
        ctx,
        tag: data["tag"] as! String,
        title: data["title"] as! String,
        subtitle: data["subtitle"] as! String,
        titleSize: 25.5
    )

    // Top KPI summary strip (3 cards)
    let kpis = data["kpis"] as! [[String: Any]]
    let kpiY: CGFloat = 180
    let kpiH: CGFloat = 76
    let kpiGap: CGFloat = 16
    let kpiW: CGFloat = (W - 112 - 2 * kpiGap) / 3.0
    for (i, kpi) in kpis.enumerated() {
        let kx = 56 + CGFloat(i) * (kpiW + kpiGap)
        let tone = kpi["tone"] as! String
        let accent: RGB
        switch tone {
        case "emerald": accent = cEmerald
        case "cobalt": accent = cCobalt
        default: accent = cTeal
        }
        fillRoundedRect(ctx, x: kx, y: kpiY, w: kpiW, h: kpiH, r: 11, fill: cCard, stroke: cBorder, lineWidth: 1.2)
        fillRoundedRect(ctx, x: kx, y: kpiY + 8, w: 5, h: kpiH - 16, r: 2.5, fill: accent)
        drawText(ctx, kpi["label"] as! String, x: kx + 16, y: kpiY + 21, size: 12.2, color: cMuted, bold: true)
        drawText(ctx, kpi["value"] as! String, x: kx + 16, y: kpiY + 47, size: 20.0, color: accent, bold: true, mono: true)
        drawText(ctx, kpi["sub"] as! String, x: kx + 16, y: kpiY + 66, size: 11.2, color: cSub)
    }

    // Legend row
    let legY: CGFloat = 266
    fillRoundedRect(ctx, x: 56, y: legY, w: 16, h: 12, r: 3, fill: cCobalt)
    drawText(ctx, "kernel-lang (output tokens)", x: 80, y: legY + 10.5, size: 13.5, color: cInk, bold: true)

    fillRoundedRect(ctx, x: 306, y: legY, w: 16, h: 12, r: 3, fill: cSlateBar)
    drawText(ctx, "mlx_metal_kernel raw MSL", x: 330, y: legY + 10.5, size: 13.5, color: cInk)

    fillRoundedRect(ctx, x: 556, y: legY - 2, w: 50, h: 16, r: 8, fill: cEmeraldSoft)
    drawText(ctx, "PASS", x: 581, y: legY + 10, size: 10.5, color: cEmerald, bold: true, mono: true, align: .center)
    drawText(ctx, "Full pass@3", x: 614, y: legY + 10.5, size: 13.0, color: cSub)

    fillRoundedRect(ctx, x: 718, y: legY - 2, w: 50, h: 16, r: 8, fill: cRedSoft)
    drawText(ctx, "FAIL", x: 743, y: legY + 10, size: 10.5, color: cRed, bold: true, mono: true, align: .center)
    drawText(ctx, "Failed @3 (attempts shown)", x: 776, y: legY + 10.5, size: 13.0, color: cSub)

    // Card 1: Expressible tasks T01-T13 output tokens & full pass@3
    let cardX: CGFloat = 56
    let cardY: CGFloat = 290
    let cardW: CGFloat = W - 112
    let cardH: CGFloat = 626
    fillRoundedRect(ctx, x: cardX, y: cardY, w: cardW, h: cardH, r: 14, fill: cCard, stroke: cBorder, lineWidth: 1.2)

    let plotL: CGFloat = 304
    let plotR: CGFloat = 718
    let plotW: CGFloat = plotR - plotL
    let xMax: CGFloat = CGFloat(data["x_max"] as! Double)
    func xOf(_ v: CGFloat) -> CGFloat { plotL + (v / xMax) * plotW }

    let ratioX: CGFloat = 778
    let klStatusX: CGFloat = 862
    let mslStatusX: CGFloat = 954

    // Column headers
    let hdrY: CGFloat = cardY + 25
    drawText(ctx, "Expressible Task (T01-T13)", x: cardX + 20, y: hdrY, size: 13.0, color: cMuted, bold: true)
    drawText(ctx, "Output Tokens (lower is more concise)", x: plotL, y: hdrY, size: 13.0, color: cMuted, bold: true)
    drawText(ctx, "MSL/KL", x: ratioX, y: hdrY, size: 12.5, color: cMuted, bold: true, align: .center)
    drawText(ctx, "KL @3", x: klStatusX, y: hdrY, size: 12.5, color: cCobalt, bold: true, align: .center)
    drawText(ctx, "MSL @3", x: mslStatusX, y: hdrY, size: 12.5, color: cSub, bold: true, align: .center)
    drawLine(ctx, x1: cardX + 18, y1: hdrY + 9, x2: cardX + cardW - 18, y2: hdrY + 9, color: cGrid, width: 1.2)

    let rows = data["rows"] as! [[String: Any]]
    let rowH: CGFloat = 37.5
    let bannerH: CGFloat = 21.0
    let plotTopY: CGFloat = hdrY + 14
    let plotBotY: CGFloat = plotTopY + bannerH * 2 + CGFloat(rows.count) * rowH + 4

    // Vertical gridlines in bar region
    var tick: CGFloat = 0
    while tick <= xMax + 0.1 {
        let tx = xOf(tick)
        drawLine(ctx, x1: tx, y1: plotTopY, x2: tx, y2: plotBotY, color: cGrid, width: 1.0)
        let lbl = tick == 0 ? "0" : String(format: "%.0fk", tick / 1000.0)
        drawText(ctx, lbl, x: tx, y: plotBotY + 16, size: 11.5, color: cMuted, mono: true, align: .center)
        tick += 2000.0
    }

    var curY = plotTopY
    var currentSubset = ""
    for (idx, row) in rows.enumerated() {
        let subset = row["subset"] as! String
        if subset != currentSubset {
            currentSubset = subset
            let bannerText = (subset == "A")
                ? "SUBSET A: T01-T06 (Re-run on M3 Compiler)"
                : "SUBSET B: T07-T13 (Fresh Post-M3 Tasks)"
            fillRoundedRect(ctx, x: cardX + 18, y: curY + 2, w: cardW - 36, h: bannerH - 3, r: 4, fill: RGB(0xF1F5F9))
            drawText(ctx, bannerText, x: cardX + 26, y: curY + 15.0, size: 11.0, color: cSub, bold: true, mono: true)
            curY += bannerH
        }

        let tid = row["task_id"] as! String
        let tname = row["task_name"] as! String
        let kt = row["kl_tokens"] as! Int
        let mt = row["msl_tokens"] as! Int
        let ratio = row["ratio"] as! Double
        let klPass = row["kl_pass3"] as! Bool
        let mslPass = row["msl_pass3"] as! Bool
        let klAtt = row["kl_attempts"] as! Int
        let mslAtt = row["msl_attempts"] as! Int

        // Task label on left
        let midY = curY + rowH / 2.0
        drawText(ctx, tid, x: cardX + 20, y: midY + 4, size: 12.4, color: cCobalt, bold: true, mono: true)
        drawText(ctx, tname, x: cardX + 52, y: midY + 4, size: 12.4, color: cInk, bold: false)

        // Paired horizontal bars
        let barH: CGFloat = 11.5
        let barGap: CGFloat = 2.5
        let b1Y = curY + (rowH - (2 * barH + barGap)) / 2.0
        let b2Y = b1Y + barH + barGap

        let w1 = max(3.0, xOf(CGFloat(kt)) - plotL)
        let w2 = max(3.0, xOf(CGFloat(mt)) - plotL)
        fillRoundedRect(ctx, x: plotL, y: b1Y, w: w1, h: barH, r: 2.5, fill: cCobalt)
        drawText(ctx, formatInt(kt), x: plotL + w1 + 5, y: b1Y + 9.5, size: 10.8, color: cCobalt, bold: true, mono: true)

        fillRoundedRect(ctx, x: plotL, y: b2Y, w: w2, h: barH, r: 2.5, fill: cSlateBar)
        drawText(ctx, formatInt(mt), x: plotL + w2 + 5, y: b2Y + 9.5, size: 10.8, color: cSub, mono: true)

        // Ratio column
        drawText(ctx, String(format: "%.1fx", ratio), x: ratioX, y: midY + 4, size: 12.2, color: cInk, bold: true, mono: true, align: .center)

        // KL pass@3 pill
        let pillW: CGFloat = 72
        let pillH: CGFloat = 20
        let pillY = midY - pillH / 2.0
        fillRoundedRect(ctx, x: klStatusX - pillW / 2.0, y: pillY, w: pillW, h: pillH, r: 10, fill: klPass ? cEmeraldSoft : cRedSoft)
        drawText(ctx, klPass ? "PASS(\(klAtt))" : "FAIL(\(klAtt))", x: klStatusX, y: midY + 3.8, size: 10.6, color: klPass ? cEmerald : cRed, bold: true, mono: true, align: .center)

        // MSL pass@3 pill
        fillRoundedRect(ctx, x: mslStatusX - pillW / 2.0, y: pillY, w: pillW, h: pillH, r: 10, fill: mslPass ? cEmeraldSoft : cRedSoft)
        drawText(ctx, mslPass ? "PASS(\(mslAtt))" : "FAIL(\(mslAtt))", x: mslStatusX, y: midY + 3.8, size: 10.6, color: mslPass ? cEmerald : cRed, bold: true, mono: true, align: .center)

        curY += rowH
        if idx < rows.count - 1 {
            let nextSub = rows[idx + 1]["subset"] as! String
            if nextSub == subset {
                drawLine(ctx, x1: cardX + 20, y1: curY, x2: cardX + cardW - 20, y2: curY, color: RGB(0xF1F5F9), width: 1.0)
            }
        }
    }

    // Compact totals strip at bottom of Card 1
    let stripY = cardY + cardH - 36
    fillRoundedRect(ctx, x: cardX + 18, y: stripY, w: cardW - 36, h: 26, r: 6, fill: cCobaltSoft)
    drawText(ctx, data["summary_line"] as! String, x: cardX + 30, y: stripY + 17.5, size: 11.2, color: cCobalt, bold: true, mono: true)

    // Card 2: Still-Deferred Tasks (T14-T20) with missing feature per task
    let defY: CGFloat = 928
    let defH: CGFloat = 272
    fillRoundedRect(ctx, x: cardX, y: defY, w: cardW, h: defH, r: 14, fill: cCard, stroke: cBorder, lineWidth: 1.2)
    fillRoundedRect(ctx, x: cardX, y: defY + 10, w: 5, h: defH - 20, r: 2.5, fill: cAmber)

    drawText(ctx, "Still-Deferred Tasks (T14-T20) — Missing Language/Compiler Features at M3", x: cardX + 20, y: defY + 27, size: 15.0, color: cInk, bold: true)
    let defBadge = data["deferred_badge"] as! String
    let defBadgeW: CGFloat = 128
    fillRoundedRect(ctx, x: cardX + cardW - defBadgeW - 18, y: defY + 10, w: defBadgeW, h: 24, r: 12, fill: cAmberSoft)
    drawText(ctx, defBadge, x: cardX + cardW - defBadgeW / 2.0 - 18, y: defY + 26, size: 11.2, color: cAmber, bold: true, mono: true, align: .center)
    drawLine(ctx, x1: cardX + 18, y1: defY + 39, x2: cardX + cardW - 18, y2: defY + 39, color: cGrid, width: 1.2)

    let deferredRows = data["deferred_rows"] as! [[String: Any]]
    var dy: CGFloat = defY + 58
    let reasonX: CGFloat = cardX + 252
    let reasonW: CGFloat = cardX + cardW - reasonX - 18
    for (di, drow) in deferredRows.enumerated() {
        let did = drow["id"] as! String
        let dname = drow["name"] as! String
        let dreason = drow["reason"] as! String

        drawText(ctx, did, x: cardX + 20, y: dy, size: 12.0, color: cAmber, bold: true, mono: true)
        drawText(ctx, dname, x: cardX + 52, y: dy, size: 12.0, color: cInk, bold: true)
        let nextY = drawWrappedText(ctx, dreason, x: reasonX, y: dy, maxWidth: reasonW, size: 11.6, lineHeight: 15.0, color: cSub)
        let rowEndY = max(dy + 15.0, nextY)
        if di < deferredRows.count - 1 {
            drawLine(ctx, x1: cardX + 20, y1: rowEndY - 3, x2: cardX + cardW - 20, y2: rowEndY - 3, color: RGB(0xF1F5F9), width: 1.0)
        }
        dy = rowEndY + 11.5
    }

    drawFooter(
        ctx,
        commitsLine: data["commits_footer"] as! String,
        thermalLine: data["thermal_disclosure"] as! String,
        extraLine: data["extra_footer"] as! String,
        wrapExtra: true,
        topYOverride: 1212
    )
    try savePNG(ctx, to: outPath)
}

// Entrypoint
let stdinData = FileHandle.standardInput.readDataToEndOfFile()
guard let root = try JSONSerialization.jsonObject(with: stdinData) as? [String: Any] else {
    fputs("Invalid JSON spec on stdin\n", stderr)
    exit(1)
}
let figA = root["fig_a"] as! [String: Any]
let figB = root["fig_b"] as! [String: Any]
let figC = root["fig_c"] as! [String: Any]
let figD = root["fig_d"] as! [String: Any]

try renderFigA(figA["data"] as! [String: Any], outPath: figA["out"] as! String)
try renderFigB(figB["data"] as! [String: Any], outPath: figB["out"] as! String)
try renderFigC(figC["data"] as! [String: Any], outPath: figC["out"] as! String)
try renderFigD(figD["data"] as! [String: Any], outPath: figD["out"] as! String)
print("Rendered 4 PNG figures at 1080x1350.")
