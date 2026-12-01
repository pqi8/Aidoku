//
//  KoreanComicOCR.swift
//  Aidoku
//
//  Created by Aidoku Contributors on 11/30/26.
//

import UIKit
import Vision

@available(iOS 18.0, *)
enum KoreanComicOCR {
    struct ExtractedPage: Sendable {
        let detectedLanguage: ComicSourceLanguage?
        let bubbles: [OCRTextBubble]
    }

    private static let defaultRecognitionLanguageIdentifiers = [
        "ko-KR",
        "ja-JP",
        "zh-Hans",
        "zh-Hant",
        "es-ES",
        "en-US"
    ]

    /// Recognizes speech-bubble text in `image`, auto-detecting comic language and tiling tall strips when needed.
    static func extractPage(
        from image: UIImage,
        chapterLanguageHint: String? = nil,
        readingRightToLeft: Bool = false
    ) async throws -> ExtractedPage {
        guard let cgImage = orientedCGImage(from: image) else {
            throw ComicTranslationError.emptyImage
        }

        let tiles = ComicBubbleClusterer.computeVerticalTiles(
            imageWidth: cgImage.width,
            imageHeight: cgImage.height
        )
        guard !tiles.isEmpty else {
            throw ComicTranslationError.emptyImage
        }

        let prioritizedLanguages = prioritizedRecognitionLanguages(chapterLanguageHint: chapterLanguageHint)
        var tiledObservations: [(observation: OCRLineObservation, touchesInternalTileEdge: Bool)] = []

        for tile in tiles {
            try Task.checkCancellation()

            let tileImage: CGImage
            if tile.topPx == 0 && tile.heightPx == cgImage.height {
                tileImage = cgImage
            } else {
                let cropRect = CGRect(x: 0, y: tile.topPx, width: cgImage.width, height: tile.heightPx)
                guard let cropped = cgImage.cropping(to: cropRect) else { continue }
                tileImage = cropped
            }

            let results = try await recognizeText(in: tileImage, prioritizedLanguages: prioritizedLanguages)
            for observation in results {
                guard let candidate = observation.topCandidates(1).first else { continue }
                let text = candidate.string.trimmingCharacters(in: .whitespacesAndNewlines)
                guard !text.isEmpty else { continue }

                let visionBox = observation.boundingBox.cgRect
                let touchesInternalTileEdge =
                    (!tile.isTopEdge && visionBox.maxY > 0.985) ||
                    (!tile.isBottomEdge && visionBox.minY < 0.015)

                let mappedRect = ComicBubbleClusterer.mapVisionRectToFullImageTopLeft(
                    visionRect: visionBox,
                    tile: tile,
                    fullImageHeight: cgImage.height
                )
                tiledObservations.append(
                    (
                        observation: OCRLineObservation(
                            text: text,
                            normalizedRect: mappedRect,
                            confidence: candidate.confidence
                        ),
                        touchesInternalTileEdge: touchesInternalTileEdge
                    )
                )
            }
        }

        let deduplicated = ComicBubbleClusterer.deduplicateTiledObservations(tiledObservations)
        let clustered = ComicBubbleClusterer.clusterAllLines(
            deduplicated,
            imageSize: CGSize(width: cgImage.width, height: cgImage.height),
            readingRightToLeft: readingRightToLeft
        )

        guard
            let detectedLanguage = ComicLanguageDetector.detectPageLanguage(
                bubbles: clustered.map(\.text),
                chapterLanguageHint: chapterLanguageHint
            )
        else {
            return ExtractedPage(detectedLanguage: nil, bubbles: [])
        }

        let filteredBubbles: [(text: String, rect: NormalizedRect)] = clustered.compactMap { bubble in
            guard ComicLanguageDetector.shouldIncludeBubble(bubble.text, pageLanguage: detectedLanguage) else {
                return nil
            }
            let normalizedText = ComicLanguageDetector.normalizeBubbleText(
                bubble.text,
                usesSpaces: detectedLanguage.usesSpacesBetweenLines
            )
            guard !normalizedText.isEmpty else { return nil }
            return (text: normalizedText, rect: bubble.rect)
        }

        let ocrBubbles = filteredBubbles.enumerated().map { index, bubble in
            let colors = BubbleColorSampler.sampleColors(in: cgImage, normalizedRect: bubble.rect)
            return OCRTextBubble(
                id: index,
                text: bubble.text,
                normalizedRect: bubble.rect,
                backgroundColor: colors.backgroundColor,
                textColor: colors.textColor,
                isArtworkBackdrop: colors.isArtworkBackdrop
            )
        }

        return ExtractedPage(detectedLanguage: detectedLanguage, bubbles: ocrBubbles)
    }

    /// Recognizes speech-bubble text in `image`, tiling tall webtoon strips when needed.
    static func extractBubbles(
        from image: UIImage,
        readingRightToLeft: Bool = false
    ) async throws -> [OCRTextBubble] {
        try await extractPage(from: image, readingRightToLeft: readingRightToLeft).bubbles
    }

    private static func prioritizedRecognitionLanguages(chapterLanguageHint: String?) -> [Locale.Language] {
        var identifiers: [String] = []
        if let hintIdentifier = ComicSourceLanguage.from(chapterLanguage: chapterLanguageHint)?.visionLanguageIdentifier {
            identifiers.append(hintIdentifier)
        }
        for identifier in defaultRecognitionLanguageIdentifiers where !identifiers.contains(identifier) {
            identifiers.append(identifier)
        }
        return identifiers.map { Locale.Language(identifier: $0) }
    }

    private static func recognizeText(
        in cgImage: CGImage,
        prioritizedLanguages: [Locale.Language]
    ) async throws -> [RecognizedTextObservation] {
        var request = RecognizeTextRequest()
        request.recognitionLevel = .accurate
        request.usesLanguageCorrection = true
        request.automaticallyDetectsLanguage = true
        request.recognitionLanguages = prioritizedLanguages

        do {
            return try await request.perform(on: cgImage)
        } catch let error as VisionError {
            if case .requestCancelled = error {
                throw CancellationError()
            }
            throw error
        }
    }

    private static func orientedCGImage(from image: UIImage) -> CGImage? {
        if image.imageOrientation == .up, let cgImage = image.cgImage {
            guard cgImage.width > 0, cgImage.height > 0 else { return nil }
            return cgImage
        }

        guard image.size.width > 0, image.size.height > 0 else { return nil }

        let format = UIGraphicsImageRendererFormat()
        format.scale = image.scale > 0 ? image.scale : 1
        format.opaque = false
        format.preferredRange = .standard

        let renderer = UIGraphicsImageRenderer(size: image.size, format: format)
        let uprightImage = renderer.image { _ in
            image.draw(in: CGRect(origin: .zero, size: image.size))
        }
        guard
            let cgImage = uprightImage.cgImage,
            cgImage.width > 0,
            cgImage.height > 0
        else {
            return nil
        }
        return cgImage
    }
}
