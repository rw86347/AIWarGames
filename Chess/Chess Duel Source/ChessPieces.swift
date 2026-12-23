import SwiftUI

struct ChessPieceView: View {
    let piece: ChessPiece

    var body: some View {
        if let kind = piece.kind, let side = piece.side {
            Canvas { ctx, size in
                let w = size.width
                let h = size.height
                let s = min(w, h)
                let ox = (w - s) * 0.5
                let oy = (h - s) * 0.5

                func pt(_ x: CGFloat, _ y: CGFloat) -> CGPoint {
                    CGPoint(x: ox + x * s, y: oy + y * s)
                }

                let isWhite = (side == .white)
                let fillGradient = isWhite
                    ? Gradient(colors: [Color(red: 1.0, green: 0.99, blue: 0.95), Color(red: 0.87, green: 0.82, blue: 0.72)])
                    : Gradient(colors: [Color(red: 0.25, green: 0.27, blue: 0.31), Color(red: 0.08, green: 0.09, blue: 0.11)])
                let shading = GraphicsContext.Shading.linearGradient(
                    fillGradient,
                    startPoint: pt(0.25, 0.10),
                    endPoint: pt(0.75, 0.92)
                )
                let strokeColor = isWhite
                    ? Color(red: 0.12, green: 0.10, blue: 0.09)
                    : Color(red: 0.86, green: 0.84, blue: 0.79)
                let detailColor = isWhite
                    ? Color(red: 0.24, green: 0.20, blue: 0.17, opacity: 0.72)
                    : Color(red: 0.86, green: 0.84, blue: 0.79, opacity: 0.78)
                let strokeWidth = max(1.3, s * 0.036)
                let detailWidth = max(1.0, s * 0.026)

                var bodyPath = Path()
                var detailPath = Path()

                switch kind {
                case .pawn:
                    // Head
                    bodyPath.addEllipse(in: CGRect(x: ox + 0.36 * s, y: oy + 0.18 * s, width: 0.28 * s, height: 0.28 * s))
                    // Collar + stem + base
                    var stem = Path()
                    stem.move(to: pt(0.36, 0.44))
                    stem.addLine(to: pt(0.64, 0.44))
                    stem.addQuadCurve(to: pt(0.58, 0.50), control: pt(0.65, 0.48))
                    stem.addQuadCurve(to: pt(0.68, 0.76), control: pt(0.60, 0.65))
                    stem.addLine(to: pt(0.75, 0.82))
                    stem.addLine(to: pt(0.75, 0.89))
                    stem.addLine(to: pt(0.25, 0.89))
                    stem.addLine(to: pt(0.25, 0.82))
                    stem.addLine(to: pt(0.32, 0.76))
                    stem.addQuadCurve(to: pt(0.42, 0.50), control: pt(0.40, 0.65))
                    stem.addQuadCurve(to: pt(0.36, 0.44), control: pt(0.35, 0.48))
                    stem.closeSubpath()
                    bodyPath.addPath(stem)

                    detailPath.move(to: pt(0.31, 0.81))
                    detailPath.addLine(to: pt(0.69, 0.81))

                case .rook:
                    // Battlements + body + pedestal
                    bodyPath.move(to: pt(0.24, 0.18))
                    bodyPath.addLine(to: pt(0.36, 0.18))
                    bodyPath.addLine(to: pt(0.36, 0.26))
                    bodyPath.addLine(to: pt(0.44, 0.26))
                    bodyPath.addLine(to: pt(0.44, 0.18))
                    bodyPath.addLine(to: pt(0.56, 0.18))
                    bodyPath.addLine(to: pt(0.56, 0.26))
                    bodyPath.addLine(to: pt(0.64, 0.26))
                    bodyPath.addLine(to: pt(0.64, 0.18))
                    bodyPath.addLine(to: pt(0.76, 0.18))
                    bodyPath.addLine(to: pt(0.76, 0.34))
                    bodyPath.addLine(to: pt(0.68, 0.41))
                    bodyPath.addLine(to: pt(0.66, 0.72))
                    bodyPath.addLine(to: pt(0.76, 0.80))
                    bodyPath.addLine(to: pt(0.76, 0.89))
                    bodyPath.addLine(to: pt(0.24, 0.89))
                    bodyPath.addLine(to: pt(0.24, 0.80))
                    bodyPath.addLine(to: pt(0.34, 0.72))
                    bodyPath.addLine(to: pt(0.32, 0.41))
                    bodyPath.addLine(to: pt(0.24, 0.34))
                    bodyPath.closeSubpath()

                    detailPath.move(to: pt(0.28, 0.35))
                    detailPath.addLine(to: pt(0.72, 0.35))
                    detailPath.move(to: pt(0.34, 0.73))
                    detailPath.addLine(to: pt(0.66, 0.73))
                    detailPath.move(to: pt(0.27, 0.81))
                    detailPath.addLine(to: pt(0.73, 0.81))

                case .knight:
                    // Sculpted Staunton horse head + mane + pedestal
                    bodyPath.move(to: pt(0.24, 0.89))
                    bodyPath.addLine(to: pt(0.76, 0.89))
                    bodyPath.addLine(to: pt(0.76, 0.80))
                    bodyPath.addLine(to: pt(0.70, 0.74))
                    bodyPath.addCurve(to: pt(0.68, 0.30), control1: pt(0.76, 0.58), control2: pt(0.76, 0.40))
                    bodyPath.addQuadCurve(to: pt(0.55, 0.14), control: pt(0.64, 0.20))
                    // Ear
                    bodyPath.addLine(to: pt(0.49, 0.21))
                    bodyPath.addQuadCurve(to: pt(0.38, 0.23), control: pt(0.44, 0.20))
                    // Muzzle
                    bodyPath.addQuadCurve(to: pt(0.22, 0.44), control: pt(0.28, 0.30))
                    bodyPath.addQuadCurve(to: pt(0.27, 0.52), control: pt(0.20, 0.50))
                    bodyPath.addLine(to: pt(0.38, 0.48))
                    // Jaw & chest
                    bodyPath.addQuadCurve(to: pt(0.46, 0.55), control: pt(0.44, 0.49))
                    bodyPath.addQuadCurve(to: pt(0.31, 0.74), control: pt(0.35, 0.62))
                    bodyPath.addLine(to: pt(0.24, 0.80))
                    bodyPath.closeSubpath()

                    // Eye + mane curve + base line
                    detailPath.addEllipse(in: CGRect(x: ox + 0.36 * s, y: oy + 0.31 * s, width: 0.05 * s, height: 0.05 * s))
                    detailPath.move(to: pt(0.59, 0.25))
                    detailPath.addQuadCurve(to: pt(0.61, 0.68), control: pt(0.68, 0.46))
                    detailPath.move(to: pt(0.27, 0.81))
                    detailPath.addLine(to: pt(0.73, 0.81))

                case .bishop:
                    // Finial ball
                    bodyPath.addEllipse(in: CGRect(x: ox + 0.44 * s, y: oy + 0.11 * s, width: 0.12 * s, height: 0.12 * s))
                    // Mitre + collar + base
                    var mitre = Path()
                    mitre.move(to: pt(0.50, 0.22))
                    mitre.addCurve(to: pt(0.68, 0.52), control1: pt(0.66, 0.28), control2: pt(0.72, 0.42))
                    mitre.addQuadCurve(to: pt(0.60, 0.62), control: pt(0.65, 0.58))
                    mitre.addLine(to: pt(0.65, 0.74))
                    mitre.addLine(to: pt(0.76, 0.80))
                    mitre.addLine(to: pt(0.76, 0.89))
                    mitre.addLine(to: pt(0.24, 0.89))
                    mitre.addLine(to: pt(0.24, 0.80))
                    mitre.addLine(to: pt(0.35, 0.74))
                    mitre.addLine(to: pt(0.40, 0.62))
                    mitre.addQuadCurve(to: pt(0.32, 0.52), control: pt(0.35, 0.58))
                    mitre.addCurve(to: pt(0.50, 0.22), control1: pt(0.28, 0.42), control2: pt(0.34, 0.28))
                    mitre.closeSubpath()
                    bodyPath.addPath(mitre)

                    // Classic diagonal mitre slot + collar + base
                    detailPath.move(to: pt(0.45, 0.36))
                    detailPath.addLine(to: pt(0.58, 0.46))
                    detailPath.move(to: pt(0.38, 0.62))
                    detailPath.addLine(to: pt(0.62, 0.62))
                    detailPath.move(to: pt(0.28, 0.81))
                    detailPath.addLine(to: pt(0.72, 0.81))

                case .queen:
                    // 5-point crown + pearls + base
                    bodyPath.move(to: pt(0.24, 0.89))
                    bodyPath.addLine(to: pt(0.76, 0.89))
                    bodyPath.addLine(to: pt(0.76, 0.79))
                    bodyPath.addLine(to: pt(0.69, 0.72))
                    bodyPath.addLine(to: pt(0.82, 0.30))
                    bodyPath.addLine(to: pt(0.65, 0.52))
                    bodyPath.addLine(to: pt(0.66, 0.22))
                    bodyPath.addLine(to: pt(0.54, 0.48))
                    bodyPath.addLine(to: pt(0.50, 0.19))
                    bodyPath.addLine(to: pt(0.46, 0.48))
                    bodyPath.addLine(to: pt(0.34, 0.22))
                    bodyPath.addLine(to: pt(0.35, 0.52))
                    bodyPath.addLine(to: pt(0.18, 0.30))
                    bodyPath.addLine(to: pt(0.31, 0.72))
                    bodyPath.addLine(to: pt(0.24, 0.79))
                    bodyPath.closeSubpath()

                    // Crown pearls
                    let pearls: [(CGFloat, CGFloat)] = [(0.18, 0.27), (0.34, 0.19), (0.50, 0.16), (0.66, 0.19), (0.82, 0.27)]
                    for (px, py) in pearls {
                        bodyPath.addEllipse(in: CGRect(x: ox + (px - 0.042) * s, y: oy + (py - 0.042) * s, width: 0.084 * s, height: 0.084 * s))
                    }
                    detailPath.move(to: pt(0.31, 0.72))
                    detailPath.addLine(to: pt(0.69, 0.72))
                    detailPath.move(to: pt(0.27, 0.80))
                    detailPath.addLine(to: pt(0.73, 0.80))

                case .king:
                    // Cross finial
                    var cross = Path()
                    cross.addRect(CGRect(x: ox + 0.465 * s, y: oy + 0.09 * s, width: 0.07 * s, height: 0.19 * s))
                    cross.addRect(CGRect(x: ox + 0.40 * s, y: oy + 0.145 * s, width: 0.20 * s, height: 0.065 * s))
                    bodyPath.addPath(cross)

                    // Crown lobes + stem + base
                    var crown = Path()
                    crown.move(to: pt(0.50, 0.29))
                    crown.addCurve(to: pt(0.78, 0.44), control1: pt(0.63, 0.26), control2: pt(0.79, 0.32))
                    crown.addCurve(to: pt(0.67, 0.72), control1: pt(0.77, 0.56), control2: pt(0.71, 0.65))
                    crown.addLine(to: pt(0.76, 0.80))
                    crown.addLine(to: pt(0.76, 0.89))
                    crown.addLine(to: pt(0.24, 0.89))
                    crown.addLine(to: pt(0.24, 0.80))
                    crown.addLine(to: pt(0.33, 0.72))
                    crown.addCurve(to: pt(0.22, 0.44), control1: pt(0.29, 0.65), control2: pt(0.23, 0.56))
                    crown.addCurve(to: pt(0.50, 0.29), control1: pt(0.21, 0.32), control2: pt(0.37, 0.26))
                    crown.closeSubpath()
                    bodyPath.addPath(crown)

                    // Center crown rib + bands
                    detailPath.move(to: pt(0.50, 0.31))
                    detailPath.addLine(to: pt(0.50, 0.67))
                    detailPath.move(to: pt(0.33, 0.71))
                    detailPath.addLine(to: pt(0.67, 0.71))
                    detailPath.move(to: pt(0.27, 0.80))
                    detailPath.addLine(to: pt(0.73, 0.80))
                }

                // Subtle drop shadow under piece
                ctx.drawLayer { layer in
                    layer.addFilter(.shadow(color: Color.black.opacity(0.38), radius: max(1.5, s * 0.04), x: 0, y: max(1.0, s * 0.03)))
                    layer.fill(bodyPath, with: shading)
                    layer.stroke(bodyPath, with: .color(strokeColor), style: StrokeStyle(lineWidth: strokeWidth, lineCap: .round, lineJoin: .round))
                }
                ctx.stroke(detailPath, with: .color(detailColor), style: StrokeStyle(lineWidth: detailWidth, lineCap: .round, lineJoin: .round))
            }
            .accessibilityLabel(Text("\(side.label) \(String(describing: kind))"))
        }
    }
}

