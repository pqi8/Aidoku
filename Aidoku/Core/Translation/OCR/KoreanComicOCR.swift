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
    /// Recognizes Korean speech-bubble text in `image`, tiling tall webtoon strips when needed.
    static func extractBubbles(
        from image: UIImage,
        readingRightToLeft: Bool = false
    ) async throws -> [OCRTextBubble] {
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

            let results = try await recognizeText(in: tileImage)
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
        let clustered = ComicBubbleClusterer.clusterLines(
            deduplicated,
            imageSize: CGSize(width: cgImage.width, height: cgImage.height),
            readingRightToLeft: readingRightToLeft
        )

        return clustered.enumerated().map { index, bubble in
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
    }

    private static func recognizeText(in cgImage: CGImage) async throws -> [RecognizedTextObservation] {
        var request = RecognizeTextRequest()
        request.recognitionLevel = .accurate
        request.usesLanguageCorrection = true
        request.automaticallyDetectsLanguage = false
        request.recognitionLanguages = [
            Locale.Language(identifier: "ko-KR"),
            Locale.Language(identifier: "en-US")
        ]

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
