//
//  ComicTranslationModels.swift
//  Aidoku
//
//  Created by Aidoku Contributors on 11/30/26.
//

import CoreGraphics
import Foundation
import UIKit

struct RGBAColor: Codable, Equatable, Sendable {
    var red: Double
    var green: Double
    var blue: Double
    var alpha: Double

    static let white = Self(red: 1, green: 1, blue: 1, alpha: 1)
    static let black = Self(red: 0.08, green: 0.08, blue: 0.08, alpha: 1)
    static let darkCard = Self(red: 0.1, green: 0.1, blue: 0.12, alpha: 0.88)
    static let lightCard = Self(red: 0.98, green: 0.98, blue: 0.98, alpha: 0.9)

    var uiColor: UIColor {
        UIColor(red: red, green: green, blue: blue, alpha: alpha)
    }

    func withAlpha(_ newAlpha: Double) -> Self {
        Self(red: red, green: green, blue: blue, alpha: min(max(newAlpha, 0), 1))
    }
}

/// Top-left normalized `[0, 1]` bounding rectangle where `y = 0` is the top edge of the image.
struct NormalizedRect: Codable, Equatable, Sendable {
    var x: Double
    var y: Double
    var width: Double
    var height: Double

    var cgRect: CGRect {
        CGRect(x: x, y: y, width: width, height: height)
    }

    var area: Double {
        max(0, width) * max(0, height)
    }

    var minX: Double { x }
    var maxX: Double { x + width }
    var minY: Double { y }
    var maxY: Double { y + height }
    var midX: Double { x + width * 0.5 }
    var midY: Double { y + height * 0.5 }

    func clamped() -> Self {
        let clampedX = min(max(x, 0), 1)
        let clampedY = min(max(y, 0), 1)
        let clampedW = min(max(width, 0), 1 - clampedX)
        let clampedH = min(max(height, 0), 1 - clampedY)
        return Self(x: clampedX, y: clampedY, width: clampedW, height: clampedH)
    }
}

struct OCRLineObservation: Equatable, Sendable {
    let text: String
    let normalizedRect: NormalizedRect
    let confidence: Float
}

struct OCRTextBubble: Equatable, Sendable {
    let id: Int
    let text: String
    let normalizedRect: NormalizedRect
    let backgroundColor: RGBAColor
    let textColor: RGBAColor
    let isArtworkBackdrop: Bool
}

struct TranslatedBubble: Codable, Equatable, Sendable {
    let id: Int
    let originalText: String
    let translatedText: String
    let normalizedRect: NormalizedRect
    let backgroundColor: RGBAColor
    let textColor: RGBAColor
    let isArtworkBackdrop: Bool
}

struct PageTranslationResult: Codable, Equatable, Sendable {
    let cacheKey: String
    let engineId: String
    let sourceLanguage: String
    let targetLanguage: String
    let bubbles: [TranslatedBubble]
    let createdAt: Date
}

struct PageTranslationContext: Sendable {
    let pageIdentifier: String
    let chapterLanguage: String?
    let previousBubbles: [String]
    let readingRightToLeft: Bool

    init(
        pageIdentifier: String,
        chapterLanguage: String? = nil,
        previousBubbles: [String] = [],
        readingRightToLeft: Bool = false
    ) {
        self.pageIdentifier = pageIdentifier
        self.chapterLanguage = chapterLanguage
        self.previousBubbles = previousBubbles
        self.readingRightToLeft = readingRightToLeft
    }
}

enum PageTranslationState: Sendable {
    case idle
    case translating
    case translated(PageTranslationResult)
    case needsLanguagePack
    case failed(String)
}

enum ComicTranslationError: Error, LocalizedError, Sendable {
    case unsupportedOS
    case unsupportedLanguagePair
    case languagePackNotInstalled
    case appleIntelligenceUnavailable(String)
    case emptyImage
    case translationFailed(String)
    case cancelled

    var errorDescription: String? {
        switch self {
            case .unsupportedOS:
                NSLocalizedString("TRANSLATION_ERROR_UNSUPPORTED_OS")
            case .unsupportedLanguagePair:
                NSLocalizedString("TRANSLATION_ERROR_UNSUPPORTED_PAIR")
            case .languagePackNotInstalled:
                NSLocalizedString("TRANSLATION_ERROR_PACK_REQUIRED")
            case let .appleIntelligenceUnavailable(reason):
                reason
            case .emptyImage:
                NSLocalizedString("TRANSLATION_ERROR_EMPTY_IMAGE")
            case let .translationFailed(message):
                message
            case .cancelled:
                NSLocalizedString("CANCELLED")
        }
    }
}
