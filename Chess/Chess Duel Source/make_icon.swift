import AppKit
import CoreGraphics

let outDir = CommandLine.arguments.count > 1 ? CommandLine.arguments[1] : "."
let iconsetURL = URL(fileURLWithPath: outDir).appendingPathComponent("ChessDuel.iconset")
try? FileManager.default.removeItem(at: iconsetURL)
try FileManager.default.createDirectory(at: iconsetURL, withIntermediateDirectories: true)

func renderIcon(px: Int) -> Data? {
    let cs = CGColorSpaceCreateDeviceRGB()
    guard let ctx = CGContext(data: nil, width: px, height: px, bitsPerComponent: 8, bytesPerRow: px * 4, space: cs, bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue) else { return nil }
    let s = CGFloat(px)
    // Flip to top-left origin
    ctx.translateBy(x: 0, y: s)
    ctx.scaleBy(x: 1, y: -1)

    // Rounded walnut/maple board background
    let pad = s * 0.06
    let rect = CGRect(x: pad, y: pad, width: s - pad * 2, height: s - pad * 2)
    let path = CGPath(roundedRect: rect, cornerWidth: s * 0.20, cornerHeight: s * 0.20, transform: nil)
    ctx.saveGState()
    ctx.addPath(path)
    ctx.clip()

    let tile = rect.width / 2.0
    for r in 0..<2 {
        for c in 0..<2 {
            let light = ((r + c) % 2 == 0)
            ctx.setFillColor(light
                ? CGColor(red: 0.92, green: 0.84, blue: 0.70, alpha: 1)
                : CGColor(red: 0.56, green: 0.37, blue: 0.23, alpha: 1))
            ctx.fill(CGRect(x: rect.minX + CGFloat(c) * tile, y: rect.minY + CGFloat(r) * tile, width: tile, height: tile))
        }
    }
    ctx.restoreGState()

    // Crisp dark border
    ctx.addPath(path)
    ctx.setStrokeColor(CGColor(red: 0.24, green: 0.15, blue: 0.09, alpha: 1))
    ctx.setLineWidth(max(2, s * 0.035))
    ctx.strokePath()

    // Staunton Knight silhouette in center
    func pt(_ x: CGFloat, _ y: CGFloat) -> CGPoint { CGPoint(x: x * s, y: y * s) }
    let k = CGMutablePath()
    k.move(to: pt(0.26, 0.84))
    k.addLine(to: pt(0.74, 0.84))
    k.addLine(to: pt(0.74, 0.75))
    k.addLine(to: pt(0.68, 0.70))
    k.addCurve(to: pt(0.66, 0.30), control1: pt(0.74, 0.55), control2: pt(0.74, 0.39))
    k.addQuadCurve(to: pt(0.54, 0.16), control: pt(0.62, 0.21))
    k.addLine(to: pt(0.49, 0.22))
    k.addQuadCurve(to: pt(0.39, 0.24), control: pt(0.44, 0.21))
    k.addQuadCurve(to: pt(0.24, 0.43), control: pt(0.30, 0.30))
    k.addQuadCurve(to: pt(0.29, 0.50), control: pt(0.23, 0.49))
    k.addLine(to: pt(0.39, 0.46))
    k.addQuadCurve(to: pt(0.46, 0.53), control: pt(0.44, 0.48))
    k.addQuadCurve(to: pt(0.32, 0.70), control: pt(0.36, 0.59))
    k.addLine(to: pt(0.26, 0.75))
    k.closeSubpath()

    ctx.saveGState()
    ctx.setShadow(offset: CGSize(width: 0, height: s * 0.03), blur: s * 0.05, color: CGColor(red: 0, green: 0, blue: 0, alpha: 0.45))
    ctx.addPath(k)
    ctx.setFillColor(CGColor(red: 0.14, green: 0.15, blue: 0.18, alpha: 1))
    ctx.fillPath()
    ctx.restoreGState()

    ctx.addPath(k)
    ctx.setStrokeColor(CGColor(red: 0.96, green: 0.94, blue: 0.89, alpha: 1))
    ctx.setLineWidth(max(1.5, s * 0.03))
    ctx.setLineJoin(.round)
    ctx.strokePath()

    guard let cg = ctx.makeImage() else { return nil }
    let rep = NSBitmapImageRep(cgImage: cg)
    return rep.representation(using: .png, properties: [:])
}

let sizes: [(String, Int)] = [
    ("icon_16x16.png", 16), ("icon_16x16@2x.png", 32),
    ("icon_32x32.png", 32), ("icon_32x32@2x.png", 64),
    ("icon_128x128.png", 128), ("icon_128x128@2x.png", 256),
    ("icon_256x256.png", 256), ("icon_256x256@2x.png", 512),
    ("icon_512x512.png", 512), ("icon_512x512@2x.png", 1024),
]
for (name, px) in sizes {
    if let data = renderIcon(px: px) {
        try data.write(to: iconsetURL.appendingPathComponent(name))
    }
}

