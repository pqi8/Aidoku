//
//  BubbleColorSampler.swift
//  Aidoku
//
//  Created by Aidoku Contributors on 11/30/26.
//

import CoreGraphics

enum BubbleColorSampler {
    struct SampleResult: Equatable, Sendable {
        let backgroundColor: RGBAColor
        let textColor: RGBAColor
        let isArtworkBackdrop: Bool
    }

    private struct ColorBucket {
        var pixelCount: Int = 0
        var sumR: Int = 0
        var sumG: Int = 0
        var sumB: Int = 0
    }

    private struct RGBPixel {
        let r: Int
        let g: Int
        let b: Int
    }

    /// Samples border pixels around `normalizedRect` to estimate bubble fill and readable text color.
    static func sampleColors(in cgImage: CGImage, normalizedRect: NormalizedRect) -> SampleResult {
        let fallback = SampleResult(backgroundColor: .white, textColor: .black, isArtworkBackdrop: false)
        let imageWidth = cgImage.width
        let imageHeight = cgImage.height
        guard imageWidth > 0, imageHeight > 0 else { return fallback }

        let clamped = normalizedRect.clamped()
        let padding = 8
        let minX = max(0, Int(floor(clamped.minX * Double(imageWidth))) - padding)
        let minY = max(0, Int(floor(clamped.minY * Double(imageHeight))) - padding)
        let maxX = min(imageWidth, Int(ceil(clamped.maxX * Double(imageWidth))) + padding)
        let maxY = min(imageHeight, Int(ceil(clamped.maxY * Double(imageHeight))) + padding)
        let cropWidth = maxX - minX
        let cropHeight = maxY - minY
        guard cropWidth > 0, cropHeight > 0 else { return fallback }

        let cropRect = CGRect(x: minX, y: minY, width: cropWidth, height: cropHeight)
        guard let cropped = cgImage.cropping(to: cropRect) else { return fallback }

        let targetWidth = max(1, min(cropWidth, 48))
        let targetHeight = max(1, min(cropHeight, 48))
        let bytesPerRow = targetWidth * 4
        var pixels = [UInt8](repeating: 0, count: targetHeight * bytesPerRow)
        let bitmapInfo = CGImageAlphaInfo.premultipliedLast.rawValue | CGBitmapInfo.byteOrder32Big.rawValue

        guard
            let context = CGContext(
                data: &pixels,
                width: targetWidth,
                height: targetHeight,
                bitsPerComponent: 8,
                bytesPerRow: bytesPerRow,
                space: CGColorSpaceCreateDeviceRGB(),
                bitmapInfo: bitmapInfo
            )
        else {
            return fallback
        }

        let drawRect = CGRect(x: 0, y: 0, width: targetWidth, height: targetHeight)
        context.interpolationQuality = .low
        context.setFillColor(red: 1, green: 1, blue: 1, alpha: 1)
        context.fill(drawRect)
        context.draw(cropped, in: drawRect)

        var borderPixels: [RGBPixel] = []
        borderPixels.reserveCapacity(targetWidth * 4 + targetHeight * 4)

        var buckets: [Int: ColorBucket] = [:]
        var totalR = 0
        var totalG = 0
        var totalB = 0

        for y in 0..<targetHeight {
            for x in 0..<targetWidth {
                guard x < 2 || x >= targetWidth - 2 || y < 2 || y >= targetHeight - 2 else { continue }
                let offset = y * bytesPerRow + x * 4
                let r = Int(pixels[offset])
                let g = Int(pixels[offset + 1])
                let b = Int(pixels[offset + 2])

                borderPixels.append(RGBPixel(r: r, g: g, b: b))
                totalR += r
                totalG += g
                totalB += b

                let key = ((r / 16) << 8) | ((g / 16) << 4) | (b / 16)
                var bucket = buckets[key] ?? ColorBucket()
                bucket.pixelCount += 1
                bucket.sumR += r
                bucket.sumG += g
                bucket.sumB += b
                buckets[key] = bucket
            }
        }

        guard !borderPixels.isEmpty else { return fallback }

        var modeBucket: ColorBucket?
        for key in buckets.keys.sorted() {
            guard let bucket = buckets[key] else { continue }
            if let best = modeBucket {
                if bucket.pixelCount > best.pixelCount {
                    modeBucket = bucket
                }
            } else {
                modeBucket = bucket
            }
        }

        guard let bestBucket = modeBucket, bestBucket.pixelCount > 0 else { return fallback }

        let modeR = Double(bestBucket.sumR) / Double(bestBucket.pixelCount)
        let modeG = Double(bestBucket.sumG) / Double(bestBucket.pixelCount)
        let modeB = Double(bestBucket.sumB) / Double(bestBucket.pixelCount)
        let modeColor = RGBAColor(red: modeR / 255, green: modeG / 255, blue: modeB / 255, alpha: 1)

        var uniformCount = 0
        let maxDistanceSquared: Double = 40 * 40
        for pixel in borderPixels {
            let dr = Double(pixel.r) - modeR
            let dg = Double(pixel.g) - modeG
            let db = Double(pixel.b) - modeB
            if dr * dr + dg * dg + db * db <= maxDistanceSquared {
                uniformCount += 1
            }
        }

        let uniformityRatio = Double(uniformCount) / Double(borderPixels.count)
        if uniformityRatio < 0.55 {
            let denominator = Double(borderPixels.count * 255)
            let avgLuminance = 0.299 * (Double(totalR) / denominator)
                + 0.587 * (Double(totalG) / denominator)
                + 0.114 * (Double(totalB) / denominator)
            let isDarker = avgLuminance < 0.5
            return SampleResult(
                backgroundColor: isDarker ? .darkCard : .lightCard,
                textColor: isDarker ? .white : .black,
                isArtworkBackdrop: true
            )
        }

        let luminance = 0.299 * modeColor.red + 0.587 * modeColor.green + 0.114 * modeColor.blue
        let backgroundColor = luminance > 0.92 ? RGBAColor.white : modeColor
        let textColor: RGBAColor = luminance > 0.55 ? .black : .white
        return SampleResult(
            backgroundColor: backgroundColor,
            textColor: textColor,
            isArtworkBackdrop: false
        )
    }
}
