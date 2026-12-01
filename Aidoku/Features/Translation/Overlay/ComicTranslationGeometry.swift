//
//  ComicTranslationGeometry.swift
//  Aidoku
//
//  Created by Aidoku Contributors on 11/30/26.
//

import CoreGraphics
import UIKit

enum ComicTranslationGeometry {
    static func imageDisplayRect(
        in viewBounds: CGRect,
        imageSize: CGSize,
        contentMode: UIView.ContentMode
    ) -> CGRect {
        guard
            viewBounds.width > 0,
            viewBounds.height > 0,
            imageSize.width > 0,
            imageSize.height > 0
        else {
            return .zero
        }

        if contentMode == .scaleToFill {
            return viewBounds
        }

        let scale = min(viewBounds.width / imageSize.width, viewBounds.height / imageSize.height)
        let width = imageSize.width * scale
        let height = imageSize.height * scale
        let originX = viewBounds.minX + (viewBounds.width - width) * 0.5
        let originY = viewBounds.minY + (viewBounds.height - height) * 0.5
        return CGRect(x: originX, y: originY, width: width, height: height)
    }

    static func viewRect(
        from normalized: NormalizedRect,
        in viewBounds: CGRect,
        imageSize: CGSize,
        contentMode: UIView.ContentMode
    ) -> CGRect {
        let displayRect = imageDisplayRect(in: viewBounds, imageSize: imageSize, contentMode: contentMode)
        guard displayRect.width > 0, displayRect.height > 0 else {
            return .zero
        }

        let clamped = normalized.clamped()
        return CGRect(
            x: displayRect.minX + CGFloat(clamped.x) * displayRect.width,
            y: displayRect.minY + CGFloat(clamped.y) * displayRect.height,
            width: CGFloat(clamped.width) * displayRect.width,
            height: CGFloat(clamped.height) * displayRect.height
        )
    }

    static func expandedBubbleFrame(
        baseRect: CGRect,
        padding: CGFloat,
        textLength: Int,
        in bounds: CGRect
    ) -> CGRect {
        guard bounds.width > 0, bounds.height > 0 else {
            return .zero
        }

        let safeBounds = bounds.width > 4 && bounds.height > 4 ? bounds.insetBy(dx: 2, dy: 2) : bounds
        let horizontalPadding = max(padding, 3)
        let verticalPadding = max(padding, 0)
        var rect = baseRect.insetBy(dx: -horizontalPadding, dy: -verticalPadding)

        if textLength > 18 || baseRect.width < 80 {
            let boxArea = max(baseRect.width * baseRect.height, 1)
            let densityFactor = min(max(CGFloat(max(textLength, 1)) * 90 / boxArea, 0), 1)
            let lengthFactor = min(max(CGFloat(max(textLength - 12, 0)) / 68, 0), 1)
            let expansionFactor = max(densityFactor, lengthFactor * 0.85)
            let extraWidth = rect.width * 0.22 * expansionFactor
            let extraHeight = rect.height * 0.16 * expansionFactor
            rect = rect.insetBy(dx: -extraWidth * 0.5, dy: -extraHeight * 0.5)
        }

        let clampedWidth = min(max(rect.width, 0), safeBounds.width)
        let clampedHeight = min(max(rect.height, 0), safeBounds.height)
        let clampedX = min(max(rect.minX, safeBounds.minX), safeBounds.maxX - clampedWidth)
        let clampedY = min(max(rect.minY, safeBounds.minY), safeBounds.maxY - clampedHeight)

        return CGRect(x: clampedX, y: clampedY, width: clampedWidth, height: clampedHeight)
    }

    static func bestFontSize(
        for text: String,
        in maxSize: CGSize,
        fontScale: CGFloat,
        minSize: CGFloat = 9,
        maxSizeLimit: CGFloat = 24
    ) -> CGFloat {
        guard !text.isEmpty, maxSize.width > 4, maxSize.height > 4 else {
            return minSize
        }

        let lowerLimit = min(minSize, maxSizeLimit)
        let upperLimit = max(minSize, maxSizeLimit)

        let paragraphStyle = NSMutableParagraphStyle()
        paragraphStyle.lineHeightMultiple = 1.06
        paragraphStyle.alignment = .center
        paragraphStyle.lineBreakMode = .byWordWrapping

        var low = Int((lowerLimit * 2).rounded(.up))
        var high = Int((upperLimit * 2).rounded(.down))
        var best = lowerLimit
        let constraintSize = CGSize(width: maxSize.width, height: .greatestFiniteMagnitude)

        while low <= high {
            let mid = (low + high) / 2
            let candidate = CGFloat(mid) * 0.5
            let attributes: [NSAttributedString.Key: Any] = [
                .font: bubbleFont(ofSize: candidate),
                .paragraphStyle: paragraphStyle
            ]
            let bounding = NSAttributedString(string: text, attributes: attributes).boundingRect(
                with: constraintSize,
                options: [.usesLineFragmentOrigin, .usesFontLeading],
                context: nil
            )
            if bounding.height <= maxSize.height && bounding.width <= maxSize.width + 0.5 {
                best = candidate
                low = mid + 1
            } else {
                high = mid - 1
            }
        }

        let scaled = best * fontScale
        let clampedUpper = max(minSize, maxSizeLimit * max(fontScale, 1))
        return min(max(scaled, minSize), clampedUpper)
    }

    static func bubbleFont(ofSize size: CGFloat) -> UIFont {
        let base = UIFont.systemFont(ofSize: size, weight: .semibold)
        if let descriptor = base.fontDescriptor.withDesign(.rounded) {
            return UIFont(descriptor: descriptor, size: size)
        }
        return base
    }
}
