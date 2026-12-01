//
//  ComicBubbleClusterer.swift
//  Aidoku
//
//  Created by Aidoku Contributors on 11/30/26.
//

import CoreGraphics

enum ComicBubbleClusterer {
    struct VerticalTile: Equatable, Sendable {
        let topPx: Int
        let heightPx: Int
        let isTopEdge: Bool
        let isBottomEdge: Bool
    }

    private struct PixelLine {
        let observation: OCRLineObservation
        let pixelRect: CGRect
    }

    private struct IndexedObservation {
        let index: Int
        let observation: OCRLineObservation
        let touchesInternalTileEdge: Bool
    }

    private struct BuiltBubble {
        let text: String
        let pixelRect: CGRect
        let normalizedRect: NormalizedRect
    }

    /// Computes overlapping vertical tiles for tall comic strips so OCR preserves fine text detail.
    static func computeVerticalTiles(imageWidth: Int, imageHeight: Int) -> [VerticalTile] {
        guard imageWidth > 0 && imageHeight > 0 else { return [] }

        if imageHeight <= Int(Double(imageWidth) * 2.2) {
            return [
                VerticalTile(
                    topPx: 0,
                    heightPx: imageHeight,
                    isTopEdge: true,
                    isBottomEdge: true
                )
            ]
        }

        let tileHeight = max(min(Int(Double(imageWidth) * 1.8), 1800), 600)
        let overlap = max(min(Int(Double(tileHeight) * 0.15), 240), 80)
        let stride = max(tileHeight - overlap, 200)

        var tiles: [VerticalTile] = []
        var top = 0

        while true {
            if top + tileHeight >= imageHeight {
                let finalTop = max(0, imageHeight - tileHeight)
                let finalHeight = imageHeight - finalTop
                let finalTile = VerticalTile(
                    topPx: finalTop,
                    heightPx: finalHeight,
                    isTopEdge: finalTop == 0,
                    isBottomEdge: finalTop + finalHeight >= imageHeight
                )
                if tiles.last != finalTile {
                    tiles.append(finalTile)
                }
                break
            }

            tiles.append(
                VerticalTile(
                    topPx: top,
                    heightPx: tileHeight,
                    isTopEdge: top == 0,
                    isBottomEdge: false
                )
            )
            top += stride
        }

        return tiles
    }

    /// Maps a Vision bottom-left normalized rect within `tile` into a full-image top-left `NormalizedRect`.
    static func mapVisionRectToFullImageTopLeft(
        visionRect: CGRect,
        tile: VerticalTile,
        fullImageHeight: Int
    ) -> NormalizedRect {
        guard fullImageHeight > 0 else {
            return NormalizedRect(x: 0, y: 0, width: 0, height: 0)
        }

        let topPx = Double(tile.topPx) + (1 - Double(visionRect.origin.y) - Double(visionRect.height)) * Double(tile.heightPx)
        let heightPx = Double(visionRect.height) * Double(tile.heightPx)

        return NormalizedRect(
            x: Double(visionRect.origin.x),
            y: topPx / Double(fullImageHeight),
            width: Double(visionRect.width),
            height: heightPx / Double(fullImageHeight)
        ).clamped()
    }

    /// Deduplicates overlapping OCR observations emitted across adjacent vertical tile overlap bands.
    static func deduplicateTiledObservations(
        _ observations: [(observation: OCRLineObservation, touchesInternalTileEdge: Bool)]
    ) -> [OCRLineObservation] {
        guard !observations.isEmpty else { return [] }

        let ranked = observations
            .enumerated()
            .map {
                IndexedObservation(
                    index: $0.offset,
                    observation: $0.element.observation,
                    touchesInternalTileEdge: $0.element.touchesInternalTileEdge
                )
            }
            .sorted { isHigherPriority($0, than: $1) }

        var kept: [(index: Int, observation: OCRLineObservation)] = []
        for candidate in ranked {
            let overlapsKept = kept.contains { existing in
                boxesOverlap(candidate.observation.normalizedRect, existing.observation.normalizedRect)
            }
            if !overlapsKept {
                kept.append((index: candidate.index, observation: candidate.observation))
            }
        }

        return kept
            .sorted { $0.index < $1.index }
            .map(\.observation)
    }

    /// Groups line-level OCR observations into Korean speech bubbles and sorts them into reading order.
    static func clusterLines(
        _ lines: [OCRLineObservation],
        imageSize: CGSize,
        readingRightToLeft: Bool = false
    ) -> [(text: String, rect: NormalizedRect)] {
        clusterAllLines(lines, imageSize: imageSize, readingRightToLeft: readingRightToLeft)
            .filter { HangulTextFilter.shouldTranslateBubble($0.text) }
    }

    /// Groups line-level OCR observations across supported scripts into speech bubbles in reading order.
    static func clusterAllLines(
        _ lines: [OCRLineObservation],
        imageSize: CGSize,
        readingRightToLeft: Bool = false,
        image: CGImage? = nil
    ) -> [(text: String, rect: NormalizedRect)] {
        guard !lines.isEmpty, imageSize.width > 0, imageSize.height > 0 else { return [] }

        let buffer = image.flatMap { GrayscaleBuffer(cgImage: $0, fullSize: imageSize) }
        let pixelLines = lines.map { line in
            PixelLine(
                observation: line,
                pixelRect: CGRect(
                    x: line.normalizedRect.x * Double(imageSize.width),
                    y: line.normalizedRect.y * Double(imageSize.height),
                    width: line.normalizedRect.width * Double(imageSize.width),
                    height: line.normalizedRect.height * Double(imageSize.height)
                )
            )
        }

        var visited = [Bool](repeating: false, count: pixelLines.count)
        var components: [[PixelLine]] = []

        for startIndex in pixelLines.indices where !visited[startIndex] {
            visited[startIndex] = true
            var queue = [startIndex]
            var head = 0
            var component: [PixelLine] = []

            while head < queue.count {
                let currentIndex = queue[head]
                head += 1
                component.append(pixelLines[currentIndex])

                for candidateIndex in pixelLines.indices where !visited[candidateIndex] {
                    if areNeighbors(pixelLines[currentIndex], pixelLines[candidateIndex], buffer: buffer) {
                        visited[candidateIndex] = true
                        queue.append(candidateIndex)
                    }
                }
            }

            components.append(component)
        }

        let bubbles = components.compactMap { buildBubble(from: $0, imageSize: imageSize) }
        return sortBubblesInReadingOrder(bubbles, readingRightToLeft: readingRightToLeft)
    }

    private static func isHigherPriority(
        _ lhs: IndexedObservation,
        than rhs: IndexedObservation
    ) -> Bool {
        if lhs.touchesInternalTileEdge != rhs.touchesInternalTileEdge {
            return !lhs.touchesInternalTileEdge
        }

        let lhsLength = HangulTextFilter.normalizedKoreanText(lhs.observation.text).count
        let rhsLength = HangulTextFilter.normalizedKoreanText(rhs.observation.text).count
        if lhsLength != rhsLength {
            return lhsLength > rhsLength
        }

        if lhs.observation.confidence != rhs.observation.confidence {
            return lhs.observation.confidence > rhs.observation.confidence
        }

        let lhsArea = lhs.observation.normalizedRect.area
        let rhsArea = rhs.observation.normalizedRect.area
        if lhsArea != rhsArea {
            return lhsArea > rhsArea
        }

        return lhs.index < rhs.index
    }

    private static func boxesOverlap(_ a: NormalizedRect, _ b: NormalizedRect) -> Bool {
        let interWidth = max(0, min(a.maxX, b.maxX) - max(a.minX, b.minX))
        let interHeight = max(0, min(a.maxY, b.maxY) - max(a.minY, b.minY))
        let intersectionArea = interWidth * interHeight
        guard intersectionArea > 0 else { return false }

        let areaA = a.area
        let areaB = b.area
        let minArea = min(areaA, areaB)
        let unionArea = areaA + areaB - intersectionArea

        let iou = unionArea > 0 ? intersectionArea / unionArea : 0
        let containment = minArea > 0 ? intersectionArea / minArea : 0
        return iou > 0.35 || containment > 0.65
    }

    private static func isVerticalLine(_ line: PixelLine) -> Bool {
        let trimmed = line.observation.text.trimmingCharacters(in: .whitespacesAndNewlines)
        return line.pixelRect.height > line.pixelRect.width * 1.35
            && (trimmed.count >= 2 || line.pixelRect.height > line.pixelRect.width * 1.5)
    }

    private static func isVerticalClusterPair(_ lhs: PixelLine, _ rhs: PixelLine) -> Bool {
        if isVerticalLine(lhs) && isVerticalLine(rhs) {
            return true
        }
        let pair: (vertical: PixelLine, short: PixelLine)? = if isVerticalLine(lhs) {
            (lhs, rhs)
        } else if isVerticalLine(rhs) {
            (rhs, lhs)
        } else {
            nil
        }
        guard let pair else { return false }
        let trimmed = pair.short.observation.text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty, trimmed.count <= 2 else { return false }
        return pair.short.pixelRect.height <= pair.vertical.pixelRect.height
            && pair.short.pixelRect.width <= pair.vertical.pixelRect.width * 1.6
    }

    private static func areNeighbors(
        _ lhs: PixelLine,
        _ rhs: PixelLine,
        buffer: GrayscaleBuffer?
    ) -> Bool {
        guard areGeometricNeighbors(lhs, rhs) else { return false }
        guard let buffer else { return true }
        return !buffer.hasBubbleBorderBetween(lhs.pixelRect, rhs.pixelRect)
    }

    private static func areGeometricNeighbors(_ lhs: PixelLine, _ rhs: PixelLine) -> Bool {
        let a = lhs.pixelRect
        let b = rhs.pixelRect

        if isVerticalClusterPair(lhs, rhs) {
            let minWidth = min(a.width, b.width)
            let maxWidth = max(a.width, b.width)
            let fontRatio = maxWidth / max(minWidth, 1)
            guard fontRatio <= 2.4 else { return false }

            let colWidth = max(minWidth, 8)
            let overlapWidth = max(0, min(a.maxX, b.maxX) - max(a.minX, b.minX))
            let horizontalOverlapRatio = minWidth > 0 ? overlapWidth / minWidth : 0
            let verticalGap = max(b.minY - a.maxY, a.minY - b.maxY)
            if horizontalOverlapRatio > 0.4 && verticalGap >= -colWidth * 0.5 && verticalGap <= colWidth * 1.8 {
                return true
            }

            let overlapHeight = max(0, min(a.maxY, b.maxY) - max(a.minY, b.minY))
            let minHeight = min(a.height, b.height)
            let verticalOverlapRatio = minHeight > 0 ? overlapHeight / minHeight : 0
            let horizontalGap = max(b.minX - a.maxX, a.minX - b.maxX)
            return verticalOverlapRatio > 0.35
                && horizontalGap >= -colWidth * 0.4
                && horizontalGap <= colWidth * 1.35
        }

        let minHeight = min(a.height, b.height)
        let maxHeight = max(a.height, b.height)
        let fontRatio = maxHeight / max(minHeight, 1)
        guard fontRatio <= 2.4 else { return false }

        let lineHeight = max(minHeight, 8)
        let overlapWidth = max(0, min(a.maxX, b.maxX) - max(a.minX, b.minX))
        let minWidth = min(a.width, b.width)
        let horizontalOverlapRatio = minWidth > 0 ? overlapWidth / minWidth : 0
        let horizontalCenterDistance = abs(a.midX - b.midX)
        let maxWidth = max(a.width, b.width)
        let verticalGap = max(b.minY - a.maxY, a.minY - b.maxY)

        let horizontallyAligned = horizontalOverlapRatio > 0.15 || horizontalCenterDistance <= maxWidth * 0.6
        if horizontallyAligned && verticalGap >= -lineHeight * 0.5 && verticalGap <= lineHeight * 1.35 {
            return true
        }

        let overlapHeight = max(0, min(a.maxY, b.maxY) - max(a.minY, b.minY))
        let verticalOverlapRatio = minHeight > 0 ? overlapHeight / minHeight : 0
        let horizontalGap = max(b.minX - a.maxX, a.minX - b.maxX)
        return verticalOverlapRatio > 0.55
            && horizontalGap >= -lineHeight * 0.4
            && horizontalGap <= lineHeight * 1.6
    }

    private static func buildBubble(
        from component: [PixelLine],
        imageSize: CGSize
    ) -> BuiltBubble? {
        guard !component.isEmpty else { return nil }

        var verticalCount = 0
        for line in component where isVerticalLine(line) {
            verticalCount += 1
        }

        let joinedText = verticalCount > component.count / 2
            ? joinedVerticalText(from: component)
            : joinedHorizontalText(from: component)
        guard !ComicLanguageDetector.isNoiseOrNonTranslatable(joinedText) else { return nil }

        var unionRect = component[0].pixelRect
        for item in component.dropFirst() {
            unionRect = unionRect.union(item.pixelRect)
        }

        let normalizedRect = NormalizedRect(
            x: Double(unionRect.origin.x) / Double(imageSize.width),
            y: Double(unionRect.origin.y) / Double(imageSize.height),
            width: Double(unionRect.width) / Double(imageSize.width),
            height: Double(unionRect.height) / Double(imageSize.height)
        ).clamped()

        return BuiltBubble(text: joinedText, pixelRect: unionRect, normalizedRect: normalizedRect)
    }

    private static func joinedVerticalText(from component: [PixelLine]) -> String {
        let sortedWidths = component.map(\.pixelRect.width).sorted()
        let medianWidth = max(sortedWidths[sortedWidths.count / 2], 1)
        let colBand = medianWidth * 0.55

        struct Column {
            var centerX: CGFloat
            var items: [PixelLine]
        }

        let sortedByX = component.sorted { $0.pixelRect.midX > $1.pixelRect.midX }
        var columns: [Column] = []

        for item in sortedByX {
            let midX = item.pixelRect.midX
            if
                let columnIndex = columns.indices.min(by: {
                    abs(columns[$0].centerX - midX) < abs(columns[$1].centerX - midX)
                }),
                abs(columns[columnIndex].centerX - midX) <= colBand
            {
                columns[columnIndex].items.append(item)
                let count = CGFloat(columns[columnIndex].items.count)
                columns[columnIndex].centerX = (columns[columnIndex].centerX * (count - 1) + midX) / count
            } else {
                columns.append(Column(centerX: midX, items: [item]))
            }
        }

        columns.sort { $0.centerX > $1.centerX }

        let orderedTexts = columns.flatMap { column in
            column.items
                .sorted { lhs, rhs in
                    if lhs.pixelRect.midY != rhs.pixelRect.midY {
                        return lhs.pixelRect.midY < rhs.pixelRect.midY
                    }
                    return lhs.pixelRect.midX > rhs.pixelRect.midX
                }
                .map(\.observation.text)
        }

        return ComicLanguageDetector.normalizeBubbleText(orderedTexts.joined(), usesSpaces: false)
    }

    private static func joinedHorizontalText(from component: [PixelLine]) -> String {
        let sortedHeights = component.map(\.pixelRect.height).sorted()
        let medianHeight = max(sortedHeights[sortedHeights.count / 2], 1)
        let rowThreshold = medianHeight * 0.55

        struct Row {
            var centerY: CGFloat
            var items: [PixelLine]
        }

        let sortedByY = component.sorted { $0.pixelRect.midY < $1.pixelRect.midY }
        var rows: [Row] = []

        for item in sortedByY {
            let midY = item.pixelRect.midY
            if
                let rowIndex = rows.indices.min(by: {
                    abs(rows[$0].centerY - midY) < abs(rows[$1].centerY - midY)
                }),
                abs(rows[rowIndex].centerY - midY) <= rowThreshold
            {
                rows[rowIndex].items.append(item)
                let count = CGFloat(rows[rowIndex].items.count)
                rows[rowIndex].centerY = (rows[rowIndex].centerY * (count - 1) + midY) / count
            } else {
                rows.append(Row(centerY: midY, items: [item]))
            }
        }

        rows.sort { $0.centerY < $1.centerY }

        let rowStrings = rows.map { row in
            row.items
                .sorted { lhs, rhs in
                    if lhs.pixelRect.midX != rhs.pixelRect.midX {
                        return lhs.pixelRect.midX < rhs.pixelRect.midX
                    }
                    return lhs.pixelRect.midY < rhs.pixelRect.midY
                }
                .map(\.observation.text)
                .joined(separator: " ")
        }

        let rawText = rowStrings.joined(separator: "\n")
        let usesSpaces = ComicLanguageDetector.containsHangul(rawText)
            || ComicLanguageDetector.containsLatinLetters(rawText)
        return ComicLanguageDetector.normalizeBubbleText(rawText, usesSpaces: usesSpaces)
    }

    private static func sortBubblesInReadingOrder(
        _ bubbles: [BuiltBubble],
        readingRightToLeft: Bool
    ) -> [(text: String, rect: NormalizedRect)] {
        guard !bubbles.isEmpty else { return [] }

        struct Band {
            var anchorMidY: CGFloat
            var minHeight: CGFloat
            var items: [BuiltBubble]
        }

        let sortedByY = bubbles.sorted { $0.pixelRect.midY < $1.pixelRect.midY }
        var bands: [Band] = []

        for bubble in sortedByY {
            if
                let lastIndex = bands.indices.last,
                abs(bands[lastIndex].anchorMidY - bubble.pixelRect.midY)
                    <= min(bands[lastIndex].minHeight, bubble.pixelRect.height) * 1.5
            {
                bands[lastIndex].items.append(bubble)
                let count = CGFloat(bands[lastIndex].items.count)
                bands[lastIndex].anchorMidY =
                    (bands[lastIndex].anchorMidY * (count - 1) + bubble.pixelRect.midY) / count
                bands[lastIndex].minHeight = min(bands[lastIndex].minHeight, bubble.pixelRect.height)
            } else {
                bands.append(
                    Band(
                        anchorMidY: bubble.pixelRect.midY,
                        minHeight: bubble.pixelRect.height,
                        items: [bubble]
                    )
                )
            }
        }

        bands.sort { $0.anchorMidY < $1.anchorMidY }

        return bands.flatMap { band in
            band.items
                .sorted { lhs, rhs in
                    if lhs.pixelRect.midX != rhs.pixelRect.midX {
                        return readingRightToLeft
                            ? (lhs.pixelRect.midX > rhs.pixelRect.midX)
                            : (lhs.pixelRect.midX < rhs.pixelRect.midX)
                    }
                    return lhs.pixelRect.midY < rhs.pixelRect.midY
                }
                .map { (text: $0.text, rect: $0.normalizedRect) }
        }
    }
}

private struct GrayscaleBuffer {
    let width: Int
    let height: Int
    let pixels: [UInt8]
    let fullSize: CGSize

    private var scaleX: Double { Double(width) / Double(fullSize.width) }
    private var scaleY: Double { Double(height) / Double(fullSize.height) }

    init?(cgImage: CGImage, fullSize: CGSize) {
        let sourceWidth = cgImage.width
        let sourceHeight = cgImage.height
        guard sourceWidth > 0, sourceHeight > 0, fullSize.width > 0, fullSize.height > 0 else {
            return nil
        }

        var scale = min(1, 600 / Double(sourceWidth))
        scale = min(scale, 4096 / Double(sourceHeight))
        let targetWidth = max(1, Int((Double(sourceWidth) * scale).rounded()))
        let targetHeight = max(1, Int((Double(sourceHeight) * scale).rounded()))

        var buffer = [UInt8](repeating: 255, count: targetWidth * targetHeight)
        guard
            let context = CGContext(
                data: &buffer,
                width: targetWidth,
                height: targetHeight,
                bitsPerComponent: 8,
                bytesPerRow: targetWidth,
                space: CGColorSpaceCreateDeviceGray(),
                bitmapInfo: CGImageAlphaInfo.none.rawValue
            )
        else {
            return nil
        }

        let drawRect = CGRect(x: 0, y: 0, width: targetWidth, height: targetHeight)
        context.interpolationQuality = .low
        context.setFillColor(gray: 1, alpha: 1)
        context.fill(drawRect)
        context.draw(cgImage, in: drawRect)

        self.width = targetWidth
        self.height = targetHeight
        self.pixels = buffer
        self.fullSize = fullSize
    }

    func hasBubbleBorderBetween(_ a: CGRect, _ b: CGRect) -> Bool {
        let verticalGap = max(b.minY - a.maxY, a.minY - b.maxY)
        let horizontalGap = max(b.minX - a.maxX, a.minX - b.maxX)

        if verticalGap > horizontalGap && verticalGap > 4 {
            return hasVerticalBorder(between: a, and: b)
        }
        if horizontalGap > 4 {
            return hasHorizontalBorder(between: a, and: b)
        }
        return false
    }

    private func hasVerticalBorder(between a: CGRect, and b: CGRect) -> Bool {
        let topRect = a.minY <= b.minY ? a : b
        let bottomRect = a.minY <= b.minY ? b : a
        guard hasLightBackground(topRect) && hasLightBackground(bottomRect) else { return false }

        let span = spanBounds(for: topRect, and: bottomRect, horizontalSpan: true)
        let gap = bottomRect.minY - topRect.maxY
        let inset = gap > 6 ? min(4, max(2, gap * 0.1)) : gap * 0.15
        let gapStartY = topRect.maxY + inset
        let gapEndY = bottomRect.minY - inset
        guard gapEndY > gapStartY else { return false }

        let gapStartRow = clampedRow(floor(gapStartY * scaleY))
        let gapEndRow = max(gapStartRow, clampedRow(ceil(gapEndY * scaleY) - 1))
        let topStartRow = clampedRow(floor(topRect.minY * scaleY))
        let bottomEndRow = max(gapEndRow, clampedRow(ceil(bottomRect.maxY * scaleY) - 1))

        let fractions: [CGFloat] = [0.25, 0.5, 0.75]
        for fraction in fractions {
            let col = clampedCol((span.min + (span.max - span.min) * fraction) * scaleX)
            var gapMinLuma: UInt8 = 255
            var barrierRow = gapStartRow
            for row in gapStartRow...gapEndRow {
                let luma = pixel(col: col, row: row)
                if luma < gapMinLuma {
                    gapMinLuma = luma
                    barrierRow = row
                }
            }
            guard gapMinLuma < 85, topStartRow < barrierRow, barrierRow < bottomEndRow else {
                return false
            }

            let colRange = max(col - 1, 0)...min(col + 1, width - 1)
            let topSideMax = maxLuminance(cols: colRange, rows: topStartRow...(barrierRow - 1))
            let bottomSideMax = maxLuminance(cols: colRange, rows: (barrierRow + 1)...bottomEndRow)
            guard
                topSideMax >= 160,
                bottomSideMax >= 160,
                min(topSideMax, bottomSideMax) - Int(gapMinLuma) >= 80
            else {
                return false
            }
        }
        return true
    }

    private func hasHorizontalBorder(between a: CGRect, and b: CGRect) -> Bool {
        let leftRect = a.minX <= b.minX ? a : b
        let rightRect = a.minX <= b.minX ? b : a
        guard hasLightBackground(leftRect) && hasLightBackground(rightRect) else { return false }

        let span = spanBounds(for: leftRect, and: rightRect, horizontalSpan: false)
        let gap = rightRect.minX - leftRect.maxX
        let inset = gap > 6 ? min(4, max(2, gap * 0.1)) : gap * 0.15
        let gapStartX = leftRect.maxX + inset
        let gapEndX = rightRect.minX - inset
        guard gapEndX > gapStartX else { return false }

        let gapStartCol = clampedCol(floor(gapStartX * scaleX))
        let gapEndCol = max(gapStartCol, clampedCol(ceil(gapEndX * scaleX) - 1))
        let leftStartCol = clampedCol(floor(leftRect.minX * scaleX))
        let rightEndCol = max(gapEndCol, clampedCol(ceil(rightRect.maxX * scaleX) - 1))

        let fractions: [CGFloat] = [0.25, 0.5, 0.75]
        for fraction in fractions {
            let row = clampedRow((span.min + (span.max - span.min) * fraction) * scaleY)
            var gapMinLuma: UInt8 = 255
            var barrierCol = gapStartCol
            for col in gapStartCol...gapEndCol {
                let luma = pixel(col: col, row: row)
                if luma < gapMinLuma {
                    gapMinLuma = luma
                    barrierCol = col
                }
            }
            guard gapMinLuma < 85, leftStartCol < barrierCol, barrierCol < rightEndCol else {
                return false
            }

            let rowRange = max(row - 1, 0)...min(row + 1, height - 1)
            let leftSideMax = maxLuminance(cols: leftStartCol...(barrierCol - 1), rows: rowRange)
            let rightSideMax = maxLuminance(cols: (barrierCol + 1)...rightEndCol, rows: rowRange)
            guard
                leftSideMax >= 160,
                rightSideMax >= 160,
                min(leftSideMax, rightSideMax) - Int(gapMinLuma) >= 80
            else {
                return false
            }
        }
        return true
    }

    private func hasLightBackground(_ rect: CGRect) -> Bool {
        let padX: CGFloat = rect.width < 12 ? 4 : 0
        let padY: CGFloat = rect.height < 12 ? 4 : 0
        let minX = max(0, rect.minX - padX)
        let maxX = min(fullSize.width, rect.maxX + padX)
        let minY = max(0, rect.minY - padY)
        let maxY = min(fullSize.height, rect.maxY + padY)

        var samples: [UInt8] = []
        samples.reserveCapacity(25)
        for yi in 0..<5 {
            let fy = CGFloat(yi + 1) / 6
            let row = clampedRow((minY + (maxY - minY) * fy) * scaleY)
            for xi in 0..<5 {
                let fx = CGFloat(xi + 1) / 6
                let col = clampedCol((minX + (maxX - minX) * fx) * scaleX)
                samples.append(pixel(col: col, row: row))
            }
        }
        samples.sort()
        return samples[samples.count / 2] >= 140
    }

    private func spanBounds(for a: CGRect, and b: CGRect, horizontalSpan: Bool) -> (min: CGFloat, max: CGFloat) {
        let minA = horizontalSpan ? a.minX : a.minY
        let maxA = horizontalSpan ? a.maxX : a.maxY
        let midA = horizontalSpan ? a.midX : a.midY
        let minB = horizontalSpan ? b.minX : b.minY
        let maxB = horizontalSpan ? b.maxX : b.maxY
        let midB = horizontalSpan ? b.midX : b.midY
        let limit = horizontalSpan ? fullSize.width : fullSize.height

        let overlapMin = max(minA, minB)
        let overlapMax = min(maxA, maxB)
        if overlapMax - overlapMin >= 4 {
            return (overlapMin, overlapMax)
        }
        let centerMin = min(midA, midB)
        let centerMax = max(midA, midB)
        if centerMax - centerMin >= 4 {
            return (centerMin, centerMax)
        }
        let center = (midA + midB) * 0.5
        return (max(0, center - 4), min(limit, center + 4))
    }

    private func maxLuminance(cols: ClosedRange<Int>, rows: ClosedRange<Int>) -> Int {
        var best = 0
        for row in rows {
            for col in cols {
                best = max(best, Int(pixel(col: col, row: row)))
            }
        }
        return best
    }

    private func pixel(col: Int, row: Int) -> UInt8 {
        pixels[row * width + col]
    }

    private func clampedCol(_ value: Double) -> Int {
        min(max(Int(value), 0), width - 1)
    }

    private func clampedRow(_ value: Double) -> Int {
        min(max(Int(value), 0), height - 1)
    }
}
