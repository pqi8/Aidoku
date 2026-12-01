//
//  ComicTranslationTests.swift
//  AidokuTests
//
//  Created by Aidoku Contributors on 11/30/26.
//

@testable import Aidoku
import CoreGraphics
import Foundation
import Testing
import UIKit

@Suite struct HangulTextFilterTests {
    @Test("Recognizes Hangul syllables, compatibility Jamo, and mixed Korean strings")
    func recognizesKoreanText() {
        #expect(HangulTextFilter.containsHangul("안녕하세요"))
        #expect(HangulTextFilter.containsHangul("ㅋㅋㅋ"))
        #expect(HangulTextFilter.containsHangul("Level 99 달성!"))
        #expect(HangulTextFilter.containsHangul("\u{1100}\u{1161}"))

        #expect(HangulTextFilter.shouldTranslateBubble("안녕하세요"))
        #expect(HangulTextFilter.shouldTranslateBubble("ㅋㅋㅋ"))
        #expect(HangulTextFilter.shouldTranslateBubble("Level 99 달성!"))
    }

    @Test("Rejects pure English, Japanese kana/kanji, symbols, numbers, and blank strings")
    func rejectsNonKoreanText() {
        #expect(!HangulTextFilter.containsHangul("Chapter 1"))
        #expect(!HangulTextFilter.containsHangul("こんにちは 世界"))
        #expect(!HangulTextFilter.containsHangul("123..."))

        #expect(!HangulTextFilter.shouldTranslateBubble("Chapter 1"))
        #expect(!HangulTextFilter.shouldTranslateBubble("こんにちは 世界"))
        #expect(!HangulTextFilter.shouldTranslateBubble("123..."))
        #expect(!HangulTextFilter.shouldTranslateBubble("   \n\t  "))
    }

    @Test("Normalizes newlines and repeated whitespace into single spaces")
    func normalizesWhitespace() {
        let input = "  안녕   하세요 \n\n  반갑습니다\t!  "
        #expect(HangulTextFilter.normalizedKoreanText(input) == "안녕 하세요 반갑습니다 !")
        #expect(HangulTextFilter.normalizedKoreanText("첫째 줄\n둘째   줄\n\n셋째 줄") == "첫째 줄 둘째 줄 셋째 줄")
        #expect(HangulTextFilter.normalizedKoreanText(" \n\t ").isEmpty)
    }
}

@Suite struct ComicBubbleClustererTests {
    @Test("Normal page produces a single full-height tile with both edge flags set")
    func computeVerticalTilesNormalPage() {
        let tiles = ComicBubbleClusterer.computeVerticalTiles(imageWidth: 800, imageHeight: 1200)

        #expect(tiles == [
            ComicBubbleClusterer.VerticalTile(
                topPx: 0,
                heightPx: 1200,
                isTopEdge: true,
                isBottomEdge: true
            )
        ])
    }

    @Test("Tall webtoon strip produces overlapping gap-free tiles with accurate edge flags")
    func computeVerticalTilesTallStrip() throws {
        let tiles = ComicBubbleClusterer.computeVerticalTiles(imageWidth: 800, imageHeight: 8000)

        #expect(tiles.count > 1)
        let first = try #require(tiles.first)
        let last = try #require(tiles.last)

        #expect(first.topPx == 0)
        #expect(first.isTopEdge)
        #expect(!first.isBottomEdge)

        #expect(last.topPx + last.heightPx == 8000)
        #expect(!last.isTopEdge)
        #expect(last.isBottomEdge)

        for index in 1..<(tiles.count - 1) {
            #expect(!tiles[index].isTopEdge)
            #expect(!tiles[index].isBottomEdge)
        }

        for index in 1..<tiles.count {
            let previous = tiles[index - 1]
            let current = tiles[index]
            let previousBottom = previous.topPx + previous.heightPx
            #expect(current.topPx > previous.topPx)
            #expect(current.topPx < previousBottom)
        }
    }

    @Test("Maps Vision bottom-left tile coordinates to top-left full-strip normalized coordinates")
    func mapVisionRectToFullImageTopLeft() {
        let tile = ComicBubbleClusterer.VerticalTile(
            topPx: 1000,
            heightPx: 1000,
            isTopEdge: false,
            isBottomEdge: false
        )
        let visionRect = CGRect(x: 0.2, y: 0.25, width: 0.5, height: 0.15)
        let mapped = ComicBubbleClusterer.mapVisionRectToFullImageTopLeft(
            visionRect: visionRect,
            tile: tile,
            fullImageHeight: 4000
        )

        #expect(abs(mapped.x - 0.2) < 0.0001)
        #expect(abs(mapped.y - 0.4) < 0.0001)
        #expect(abs(mapped.width - 0.5) < 0.0001)
        #expect(abs(mapped.height - 0.0375) < 0.0001)
    }

    @Test("Deduplicates overlap duplicates and prefers observations away from internal tile edges")
    func deduplicateTiledObservations() {
        let edgeClipped = OCRLineObservation(
            text: "안녕",
            normalizedRect: NormalizedRect(x: 0.2, y: 0.18, width: 0.3, height: 0.04),
            confidence: 0.99
        )
        let cleanFull = OCRLineObservation(
            text: "안녕하세요",
            normalizedRect: NormalizedRect(x: 0.2, y: 0.181, width: 0.31, height: 0.04),
            confidence: 0.85
        )
        let separateLine = OCRLineObservation(
            text: "잘 가",
            normalizedRect: NormalizedRect(x: 0.2, y: 0.6, width: 0.3, height: 0.04),
            confidence: 0.9
        )

        let kept = ComicBubbleClusterer.deduplicateTiledObservations([
            (observation: edgeClipped, touchesInternalTileEdge: true),
            (observation: cleanFull, touchesInternalTileEdge: false),
            (observation: separateLine, touchesInternalTileEdge: false)
        ])

        #expect(kept == [cleanFull, separateLine])
    }

    @Test("Clusters multi-line Korean bubble on tall strip and joins lines with spaces")
    func clusterLinesJoinsMultilineKoreanWithSpace() throws {
        let imageSize = CGSize(width: 800, height: 8000)
        let line1 = OCRLineObservation(
            text: "오늘 밤",
            normalizedRect: NormalizedRect(x: 0.2, y: 0.1, width: 0.3, height: 0.004),
            confidence: 0.95
        )
        let line2 = OCRLineObservation(
            text: "만나자",
            normalizedRect: NormalizedRect(x: 0.21, y: 0.105, width: 0.28, height: 0.004),
            confidence: 0.94
        )

        let bubbles = ComicBubbleClusterer.clusterLines([line2, line1], imageSize: imageSize)
        #expect(bubbles.count == 1)

        let bubble = try #require(bubbles.first)
        #expect(bubble.text == "오늘 밤 만나자")
        #expect(abs(bubble.rect.x - 0.2) < 0.0001)
        #expect(abs(bubble.rect.y - 0.1) < 0.0001)
        #expect(abs(bubble.rect.width - 0.3) < 0.0001)
        #expect(abs(bubble.rect.height - 0.009) < 0.0001)
    }

    @Test("Keeps separate bubbles apart, sorts top-to-bottom, and filters non-Hangul lines")
    func clusterLinesReadingOrderAndFiltering() {
        let imageSize = CGSize(width: 800, height: 8000)
        let bottomBubble = OCRLineObservation(
            text: "밑에 말풍선",
            normalizedRect: NormalizedRect(x: 0.3, y: 0.7, width: 0.25, height: 0.005),
            confidence: 0.95
        )
        let middleRightBubble = OCRLineObservation(
            text: "오른쪽 말풍선",
            normalizedRect: NormalizedRect(x: 0.55, y: 0.3, width: 0.25, height: 0.005),
            confidence: 0.95
        )
        let middleLeftBubble = OCRLineObservation(
            text: "왼쪽 말풍선",
            normalizedRect: NormalizedRect(x: 0.1, y: 0.301, width: 0.25, height: 0.005),
            confidence: 0.95
        )
        let topBubble = OCRLineObservation(
            text: "맨 위 말풍선",
            normalizedRect: NormalizedRect(x: 0.3, y: 0.05, width: 0.25, height: 0.005),
            confidence: 0.95
        )
        let pageNumber = OCRLineObservation(
            text: "PAGE 12",
            normalizedRect: NormalizedRect(x: 0.4, y: 0.95, width: 0.15, height: 0.004),
            confidence: 0.99
        )
        let watermark = OCRLineObservation(
            text: "www.example.com",
            normalizedRect: NormalizedRect(x: 0.1, y: 0.95, width: 0.25, height: 0.004),
            confidence: 0.99
        )

        let observations = [
            bottomBubble,
            middleRightBubble,
            pageNumber,
            middleLeftBubble,
            watermark,
            topBubble
        ]

        let ltrBubbles = ComicBubbleClusterer.clusterLines(
            observations,
            imageSize: imageSize,
            readingRightToLeft: false
        )
        #expect(ltrBubbles.map(\.text) == [
            "맨 위 말풍선",
            "왼쪽 말풍선",
            "오른쪽 말풍선",
            "밑에 말풍선"
        ])

        let rtlBubbles = ComicBubbleClusterer.clusterLines(
            observations,
            imageSize: imageSize,
            readingRightToLeft: true
        )
        #expect(rtlBubbles.map(\.text) == [
            "맨 위 말풍선",
            "오른쪽 말풍선",
            "왼쪽 말풍선",
            "밑에 말풍선"
        ])
    }
}

@Suite struct BubbleColorSamplerTests {
    private let sampleRect = NormalizedRect(x: 0.25, y: 0.25, width: 0.5, height: 0.5)

    private func makeBitmapImage(
        width: Int = 120,
        height: Int = 80,
        draw: (CGContext) -> Void
    ) throws -> CGImage {
        let bitmapInfo = CGImageAlphaInfo.premultipliedLast.rawValue | CGBitmapInfo.byteOrder32Big.rawValue
        let context = try #require(
            CGContext(
                data: nil,
                width: width,
                height: height,
                bitsPerComponent: 8,
                bytesPerRow: width * 4,
                space: CGColorSpaceCreateDeviceRGB(),
                bitmapInfo: bitmapInfo
            )
        )
        draw(context)
        return try #require(context.makeImage())
    }

    @Test("Samples white bubble with dark interior as light background and dark text")
    func samplesWhiteBubble() throws {
        let cgImage = try makeBitmapImage { context in
            context.setFillColor(red: 1, green: 1, blue: 1, alpha: 1)
            context.fill(CGRect(x: 0, y: 0, width: 120, height: 80))
            context.setFillColor(red: 0.05, green: 0.05, blue: 0.05, alpha: 1)
            context.fill(CGRect(x: 34, y: 24, width: 52, height: 32))
        }

        let result = BubbleColorSampler.sampleColors(in: cgImage, normalizedRect: sampleRect)
        #expect(result.backgroundColor.red > 0.9)
        #expect(result.backgroundColor.green > 0.9)
        #expect(result.backgroundColor.blue > 0.9)
        #expect(result.textColor.red < 0.2)
        #expect(result.textColor.green < 0.2)
        #expect(result.textColor.blue < 0.2)
        #expect(!result.isArtworkBackdrop)
    }

    @Test("Samples dark #1A1A1A bubble with bright interior as dark background and white text")
    func samplesDarkBubble() throws {
        let darkChannel = CGFloat(0x1A) / 255
        let cgImage = try makeBitmapImage { context in
            context.setFillColor(red: darkChannel, green: darkChannel, blue: darkChannel, alpha: 1)
            context.fill(CGRect(x: 0, y: 0, width: 120, height: 80))
            context.setFillColor(red: 0.96, green: 0.96, blue: 0.96, alpha: 1)
            context.fill(CGRect(x: 34, y: 24, width: 52, height: 32))
        }

        let result = BubbleColorSampler.sampleColors(in: cgImage, normalizedRect: sampleRect)
        let expected = Double(0x1A) / 255
        #expect(abs(result.backgroundColor.red - expected) < 0.02)
        #expect(abs(result.backgroundColor.green - expected) < 0.02)
        #expect(abs(result.backgroundColor.blue - expected) < 0.02)
        #expect(result.textColor == .white)
        #expect(!result.isArtworkBackdrop)
    }

    @Test("Detects high-variance multicolor checkerboard as an artwork backdrop")
    func detectsArtworkBackdrop() throws {
        struct RGB {
            let r: CGFloat
            let g: CGFloat
            let b: CGFloat
        }

        let palette: [RGB] = [
            RGB(r: 1, g: 0, b: 0),
            RGB(r: 0, g: 1, b: 0),
            RGB(r: 0, g: 0, b: 1),
            RGB(r: 1, g: 1, b: 0)
        ]
        let tileSize = 10

        let cgImage = try makeBitmapImage { context in
            for row in 0..<(80 / tileSize) {
                for col in 0..<(120 / tileSize) {
                    let color = palette[(row * 3 + col) % palette.count]
                    context.setFillColor(red: color.r, green: color.g, blue: color.b, alpha: 1)
                    context.fill(
                        CGRect(
                            x: col * tileSize,
                            y: row * tileSize,
                            width: tileSize,
                            height: tileSize
                        )
                    )
                }
            }
        }

        let result = BubbleColorSampler.sampleColors(in: cgImage, normalizedRect: sampleRect)
        #expect(result.isArtworkBackdrop)
    }
}

@Suite struct ComicTranslationGeometryTests {
    @Test("Maps normalized rect accurately for aspect-fit letterboxing, pillarboxing, and scale-to-fill")
    func viewRectMapping() {
        let letterboxRect = ComicTranslationGeometry.viewRect(
            from: NormalizedRect(x: 0.25, y: 0.5, width: 0.5, height: 0.25),
            in: CGRect(x: 0, y: 0, width: 400, height: 800),
            imageSize: CGSize(width: 800, height: 800),
            contentMode: .scaleAspectFit
        )
        #expect(abs(letterboxRect.minX - 100) < 0.01)
        #expect(abs(letterboxRect.minY - 400) < 0.01)
        #expect(abs(letterboxRect.width - 200) < 0.01)
        #expect(abs(letterboxRect.height - 100) < 0.01)

        let pillarboxRect = ComicTranslationGeometry.viewRect(
            from: NormalizedRect(x: 0.5, y: 0.25, width: 0.5, height: 0.5),
            in: CGRect(x: 10, y: 20, width: 600, height: 400),
            imageSize: CGSize(width: 400, height: 800),
            contentMode: .scaleAspectFit
        )
        #expect(abs(pillarboxRect.minX - 310) < 0.01)
        #expect(abs(pillarboxRect.minY - 120) < 0.01)
        #expect(abs(pillarboxRect.width - 100) < 0.01)
        #expect(abs(pillarboxRect.height - 200) < 0.01)

        let fillRect = ComicTranslationGeometry.viewRect(
            from: NormalizedRect(x: 0.25, y: 0.5, width: 0.5, height: 0.25),
            in: CGRect(x: 10, y: 20, width: 400, height: 800),
            imageSize: CGSize(width: 800, height: 800),
            contentMode: .scaleToFill
        )
        #expect(abs(fillRect.minX - 110) < 0.01)
        #expect(abs(fillRect.minY - 420) < 0.01)
        #expect(abs(fillRect.width - 200) < 0.01)
        #expect(abs(fillRect.height - 200) < 0.01)
    }

    @Test("Chooses larger or equal font size for shorter text within configured limits")
    func bestFontSizeBoundsAndOrdering() {
        let box = CGSize(width: 140, height: 60)
        let minSize: CGFloat = 9
        let maxSizeLimit: CGFloat = 24

        let shortSize = ComicTranslationGeometry.bestFontSize(
            for: "Hi!",
            in: box,
            fontScale: 1,
            minSize: minSize,
            maxSizeLimit: maxSizeLimit
        )
        let longText = "This is a much longer speech bubble translation that needs multiple wrapped lines inside the box."
        let longSize = ComicTranslationGeometry.bestFontSize(
            for: longText,
            in: box,
            fontScale: 1,
            minSize: minSize,
            maxSizeLimit: maxSizeLimit
        )
        let emptySize = ComicTranslationGeometry.bestFontSize(
            for: "",
            in: box,
            fontScale: 1,
            minSize: minSize,
            maxSizeLimit: maxSizeLimit
        )

        #expect(shortSize >= longSize)
        #expect(shortSize > longSize)
        #expect(shortSize >= minSize && shortSize <= maxSizeLimit)
        #expect(longSize >= minSize && longSize <= maxSizeLimit)
        #expect(emptySize == minSize)
    }
}

@Suite struct ComicTranslationCacheTests {
    private func makeSampleResult(
        cacheKey: String,
        engineId: String = "mock-engine",
        translatedText: String = "Hello!"
    ) -> PageTranslationResult {
        PageTranslationResult(
            cacheKey: cacheKey,
            engineId: engineId,
            sourceLanguage: "ko",
            targetLanguage: "en",
            bubbles: [
                TranslatedBubble(
                    id: 0,
                    originalText: "안녕!",
                    translatedText: translatedText,
                    normalizedRect: NormalizedRect(x: 0.2, y: 0.2, width: 0.4, height: 0.15),
                    backgroundColor: .white,
                    textColor: .black,
                    isArtworkBackdrop: false
                )
            ],
            createdAt: Date(timeIntervalSince1970: 1_700_000_000)
        )
    }

    @Test("Persists results on disk across cache instances and supports stats, remove, and clearAll")
    func persistenceStatsRemoveAndClearAll() async {
        let tempDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("ComicTranslationCacheTests-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: tempDir) }

        let key1 = ComicTranslationCache.makeCacheKey(pageIdentifier: "series/ch1/p1", engineId: "mock-engine")
        let key2 = ComicTranslationCache.makeCacheKey(pageIdentifier: "series/ch1/p2", engineId: "mock-engine")
        #expect(key1 != key2)
        #expect(key1 == ComicTranslationCache.makeCacheKey(pageIdentifier: "series/ch1/p1", engineId: "mock-engine"))

        let result1 = makeSampleResult(cacheKey: key1, translatedText: "First page")
        let result2 = makeSampleResult(cacheKey: key2, translatedText: "Second page")

        let writerCache = ComicTranslationCache(directoryURL: tempDir)
        let initialStats = await writerCache.stats()
        #expect(initialStats.pageCount == 0)
        #expect(initialStats.totalBytes == 0)

        await writerCache.store(result1)
        await writerCache.store(result2)

        let storedStats = await writerCache.stats()
        #expect(storedStats.pageCount == 2)
        #expect(storedStats.totalBytes > 0)

        let readerCache = ComicTranslationCache(directoryURL: tempDir)
        #expect(await readerCache.result(forKey: key1) == result1)
        #expect(await readerCache.result(forKey: key2) == result2)

        await readerCache.remove(forKey: key1)
        #expect(await readerCache.result(forKey: key1) == nil)
        #expect(await readerCache.result(forKey: key2) == result2)
        let afterRemoveStats = await readerCache.stats()
        #expect(afterRemoveStats.pageCount == 1)
        #expect(afterRemoveStats.totalBytes > 0)

        await readerCache.clearAll()
        #expect(await readerCache.result(forKey: key2) == nil)
        let afterClearStats = await readerCache.stats()
        #expect(afterClearStats.pageCount == 0)
        #expect(afterClearStats.totalBytes == 0)
    }
}

@available(iOS 18.0, *)
private struct MockTranslationEngine: ComicTranslationEngine {
    actor Recorder {
        private(set) var callCount = 0
        private(set) var batches: [[String]] = []

        func record(_ texts: [String]) {
            callCount += 1
            batches.append(texts)
        }
    }

    let id: String
    let displayName: String
    let recorder = Recorder()
    let handler: @Sendable ([OCRTextBubble]) async throws -> [String]

    func translate(
        bubbles: [OCRTextBubble],
        sourceLanguage: Locale.Language,
        targetLanguage: Locale.Language,
        context: PageTranslationContext
    ) async throws -> [String] {
        await recorder.record(bubbles.map(\.text))
        return try await handler(bubbles)
    }
}

@Suite struct ComicTranslationServiceTests {
    private func makeKoreanTextPageImage(text: String = "안녕하세요") -> UIImage {
        let size = CGSize(width: 600, height: 300)
        let format = UIGraphicsImageRendererFormat()
        format.scale = 1
        format.opaque = true
        let renderer = UIGraphicsImageRenderer(size: size, format: format)
        return renderer.image { rendererContext in
            UIColor.white.setFill()
            rendererContext.fill(CGRect(origin: .zero, size: size))
            let attributes: [NSAttributedString.Key: Any] = [
                .font: UIFont.systemFont(ofSize: 64, weight: .bold),
                .foregroundColor: UIColor.black
            ]
            NSString(string: text).draw(at: CGPoint(x: 100, y: 110), withAttributes: attributes)
        }
    }

    @Test("Primary engine success caches result under expected key and returns primary engineId")
    func primarySuccessCachesResult() async throws {
        let tempDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("ComicTranslationServiceSuccess-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: tempDir) }

        let cache = ComicTranslationCache(directoryURL: tempDir)
        let primary = MockTranslationEngine(id: "mock-primary", displayName: "Mock Primary") { bubbles in
            bubbles.map { "Primary: \($0.text)" }
        }
        let fallback = MockTranslationEngine(id: "mock-fallback", displayName: "Mock Fallback") { _ in
            throw ComicTranslationError.translationFailed("Fallback should not be called")
        }
        let service = ComicTranslationService(cache: cache) { _ in
            (primary, fallback)
        }

        let context = PageTranslationContext(pageIdentifier: "webtoon/ch1/page-1")
        let expectedKey = service.cacheKey(for: context.pageIdentifier, mode: .automatic)
        let manualKey = ComicTranslationCache.makeCacheKey(
            pageIdentifier: context.pageIdentifier,
            engineId: primary.id
        )
        #expect(expectedKey == manualKey)

        let image = makeKoreanTextPageImage()
        let result = try await service.translatePage(image: image, context: context, mode: .automatic)

        #expect(result.cacheKey == expectedKey)
        #expect(result.engineId == primary.id)
        #expect(!result.bubbles.isEmpty)
        let hasExpectedPrimaryTranslation = result.bubbles.contains {
            $0.originalText.contains("안녕하세요") && $0.translatedText == "Primary: \($0.originalText)"
        }
        #expect(hasExpectedPrimaryTranslation)
        #expect(await primary.recorder.callCount == 1)
        #expect(await fallback.recorder.callCount == 0)
        #expect(await cache.result(forKey: expectedKey) == result)

        let cachedHit = try await service.translatePage(image: image, context: context, mode: .automatic)
        #expect(cachedHit == result)
        #expect(await primary.recorder.callCount == 1)
    }

    @Test("Primary engine failure triggers fallback engine, returns fallback result, and caches it")
    func primaryFailureTriggersFallbackAndCaches() async throws {
        let tempDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("ComicTranslationServiceFallback-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: tempDir) }

        let cache = ComicTranslationCache(directoryURL: tempDir)
        let primary = MockTranslationEngine(id: "mock-primary", displayName: "Mock Primary") { _ in
            throw ComicTranslationError.translationFailed("Primary failure")
        }
        let fallback = MockTranslationEngine(id: "mock-fallback", displayName: "Mock Fallback") { bubbles in
            bubbles.map { "Fallback: \($0.text)" }
        }
        let service = ComicTranslationService(cache: cache) { _ in
            (primary, fallback)
        }

        let context = PageTranslationContext(pageIdentifier: "webtoon/ch1/page-2")
        let expectedKey = service.cacheKey(for: context.pageIdentifier, mode: .automatic)
        let image = makeKoreanTextPageImage()
        let result = try await service.translatePage(image: image, context: context, mode: .automatic)

        #expect(result.cacheKey == expectedKey)
        #expect(result.engineId == fallback.id)
        #expect(!result.bubbles.isEmpty)
        #expect(result.bubbles.allSatisfy { $0.translatedText == "Fallback: \($0.originalText)" })
        #expect(result.bubbles.contains { $0.originalText.contains("안녕하세요") })
        #expect(await primary.recorder.callCount == 1)
        #expect(await fallback.recorder.callCount == 1)
        #expect(await cache.result(forKey: expectedKey) == result)

        let cachedHit = try await service.translatePage(image: image, context: context, mode: .automatic)
        #expect(cachedHit == result)
        #expect(await primary.recorder.callCount == 1)
        #expect(await fallback.recorder.callCount == 1)
    }

    @Test("translateBubbles falls back only for non-cancellation errors when fallback exists")
    func translateBubblesFallbackAndCancellation() async throws {
        let bubbles = [
            OCRTextBubble(
                id: 0,
                text: "조심해!",
                normalizedRect: NormalizedRect(x: 0.2, y: 0.3, width: 0.3, height: 0.1),
                backgroundColor: .white,
                textColor: .black,
                isArtworkBackdrop: false
            )
        ]
        let tempDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("ComicTranslationServiceDirect-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: tempDir) }

        let context = PageTranslationContext(pageIdentifier: "webtoon/ch1/page-3")
        let service = ComicTranslationService(cache: ComicTranslationCache(directoryURL: tempDir))

        let failingPrimary = MockTranslationEngine(id: "primary", displayName: "Primary") { _ in
            throw ComicTranslationError.translationFailed("boom")
        }
        let succeedingFallback = MockTranslationEngine(id: "fallback", displayName: "Fallback") { items in
            items.map { "Watch out (\($0.text))" }
        }

        let (engineId, translated) = try await service.translateBubbles(
            bubbles,
            context: context,
            primary: failingPrimary,
            fallback: succeedingFallback
        )
        #expect(engineId == "fallback")
        #expect(translated.count == 1)
        #expect(translated[0].originalText == "조심해!")
        #expect(translated[0].translatedText == "Watch out (조심해!)")

        let cancellingPrimary = MockTranslationEngine(id: "cancelling", displayName: "Cancelling") { _ in
            throw ComicTranslationError.cancelled
        }
        let uncalledFallback = MockTranslationEngine(id: "uncalled", displayName: "Uncalled") { items in
            items.map(\.text)
        }

        await #expect(throws: ComicTranslationError.self) {
            _ = try await service.translateBubbles(
                bubbles,
                context: context,
                primary: cancellingPrimary,
                fallback: uncalledFallback
            )
        }
        #expect(await uncalledFallback.recorder.callCount == 0)
    }
}
