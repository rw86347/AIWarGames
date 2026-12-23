import AppKit
import CoreImage
import Vision

enum QRHelper {
    struct ContactSummary {
        let name: String
        let md5: String
        var shortMD5: String { String(md5.prefix(10)) }
    }

    static func generateCGImage(from text: String, size: CGFloat = 320) -> CGImage? {
        guard let data = text.data(using: .utf8),
              let filter = CIFilter(name: "CIQRCodeGenerator") else { return nil }
        filter.setValue(data, forKey: "inputMessage")
        filter.setValue("L", forKey: "inputCorrectionLevel")
        guard let qrCI = filter.outputImage else { return nil }

        let extent = qrCI.extent.integral
        guard extent.width > 0 && extent.height > 0 else { return nil }

        let quietZone = 16
        let innerSize = max(64, Int(size) - quietZone * 2)
        let scale = max(1, Int(floor(CGFloat(innerSize) / extent.width)))
        let scaledW = Int(extent.width) * scale
        let scaledH = Int(extent.height) * scale
        let totalW = scaledW + quietZone * 2
        let totalH = scaledH + quietZone * 2

        let context = CIContext(options: [.useSoftwareRenderer: false])
        guard let rawQR = context.createCGImage(qrCI, from: extent) else { return nil }

        let colorSpace = CGColorSpaceCreateDeviceRGB()
        guard let cgCtx = CGContext(
            data: nil,
            width: totalW,
            height: totalH,
            bitsPerComponent: 8,
            bytesPerRow: totalW * 4,
            space: colorSpace,
            bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
        ) else { return nil }

        cgCtx.setFillColor(CGColor(red: 1, green: 1, blue: 1, alpha: 1))
        cgCtx.fill(CGRect(x: 0, y: 0, width: totalW, height: totalH))
        cgCtx.interpolationQuality = .none
        cgCtx.draw(rawQR, in: CGRect(x: quietZone, y: quietZone, width: scaledW, height: scaledH))
        return cgCtx.makeImage()
    }

    static func generateNSImage(from text: String, size: CGFloat = 320) -> NSImage? {
        guard let cg = generateCGImage(from: text, size: size) else { return nil }
        return NSImage(cgImage: cg, size: NSSize(width: size, height: size))
    }

    static func savePNG(from text: String, to url: URL, size: CGFloat = 512) throws {
        guard let cg = generateCGImage(from: text, size: size) else {
            throw NSError(domain: "QRHelper", code: 1, userInfo: [NSLocalizedDescriptionKey: "QR generation failed"])
        }
        let rep = NSBitmapImageRep(cgImage: cg)
        guard let pngData = rep.representation(using: .png, properties: [:]) else {
            throw NSError(domain: "QRHelper", code: 2, userInfo: [NSLocalizedDescriptionKey: "PNG encoding failed"])
        }
        try pngData.write(to: url, options: .atomic)
    }

    static func decode(cgImage: CGImage) -> String? {
        let request = VNDetectBarcodesRequest()
        request.symbologies = [.qr]
        let handler = VNImageRequestHandler(cgImage: cgImage, options: [:])
        do {
            try handler.perform([request])
            guard let results = request.results else { return nil }
            for obs in results {
                if let payload = obs.payloadStringValue, !payload.isEmpty {
                    return payload
                }
            }
        } catch {
            return nil
        }
        return nil
    }

    static func decode(url: URL) -> String? {
        guard let img = NSImage(contentsOf: url) else { return nil }
        var rect = CGRect(origin: .zero, size: img.size)
        guard let cg = img.cgImage(forProposedRect: &rect, context: nil, hints: nil) else { return nil }
        return decode(cgImage: cg)
    }

    static func parseContactQR(_ json: String) -> ContactSummary? {
        guard let data = json.data(using: .utf8),
              let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              let contact = obj["contact"] as? [String: Any],
              let md5 = contact["md5"] as? String, !md5.isEmpty else { return nil }
        let name = (contact["name"] as? String) ?? "Friend"
        return ContactSummary(name: name, md5: md5)
    }
}

