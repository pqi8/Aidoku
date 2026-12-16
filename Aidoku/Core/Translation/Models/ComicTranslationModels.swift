//
//  ComicTranslationModels.swift
//  Aidoku
//
//  Created by Aidoku Contributors on 11/30/26.
//

import CoreGraphics
import Foundation
import UIKit

enum ComicSourceLanguage: String, CaseIterable, Codable, Equatable, Sendable {
    case korean = "ko"
    case japanese = "ja"
    case chineseSimplified = "zh-Hans"
    case chineseTraditional = "zh-Hant"
    case spanish = "es"

    @available(iOS 16.0, *)
    var localeLanguage: Locale.Language {
        Locale.Language(identifier: rawValue)
    }

    var visionLanguageIdentifier: String {
        switch self {
            case .korean: "ko-KR"
            case .japanese: "ja-JP"
            case .chineseSimplified: "zh-Hans"
            case .chineseTraditional: "zh-Hant"
            case .spanish: "es-ES"
        }
    }

    var usesSpacesBetweenLines: Bool {
        switch self {
            case .korean, .spanish: true
            case .japanese, .chineseSimplified, .chineseTraditional: false
        }
    }

    var displayName: String {
        switch self {
            case .korean: NSLocalizedString("TRANSLATION_LANG_KOREAN")
            case .japanese: NSLocalizedString("TRANSLATION_LANG_JAPANESE")
            case .chineseSimplified: NSLocalizedString("TRANSLATION_LANG_CHINESE_SIMPLIFIED")
            case .chineseTraditional: NSLocalizedString("TRANSLATION_LANG_CHINESE_TRADITIONAL")
            case .spanish: NSLocalizedString("TRANSLATION_LANG_SPANISH")
        }
    }

    static func from(chapterLanguage: String?) -> ComicSourceLanguage? {
        guard
            let normalized = chapterLanguage?
                .trimmingCharacters(in: .whitespacesAndNewlines)
                .lowercased()
                .replacingOccurrences(of: "_", with: "-"),
            !normalized.isEmpty
        else {
            return nil
        }

        if normalized == "ko" || normalized.hasPrefix("ko-") || normalized == "kor" || normalized == "korean" {
            return .korean
        }
        if normalized == "ja" || normalized == "jp" || normalized.hasPrefix("ja-") || normalized == "jpn" || normalized == "japanese" {
            return .japanese
        }
        if
            normalized == "zh-hant"
            || normalized.hasPrefix("zh-hant-")
            || normalized == "zh-tw"
            || normalized == "zh-hk"
            || normalized == "zh-mo"
            || normalized.contains("traditional")
        {
            return .chineseTraditional
        }
        if normalized == "zh" || normalized.hasPrefix("zh-") || normalized == "zho" || normalized == "chi" || normalized.contains("chinese") {
            return .chineseSimplified
        }
        if normalized == "es" || normalized.hasPrefix("es-") || normalized == "spa" || normalized == "spanish" {
            return .spanish
        }
        return nil
    }

    @available(iOS 16.0, *)
    static func from(localeLanguage: Locale.Language) -> ComicSourceLanguage? {
        let code = localeLanguage.languageCode?.identifier.lowercased()
        switch code {
            case "ko":
                return .korean
            case "ja":
                return .japanese
            case "es":
                return .spanish
            case "zh":
                let script = localeLanguage.script?.identifier.lowercased()
                let region = localeLanguage.region?.identifier.lowercased()
                if script == "hant" || region == "tw" || region == "hk" || region == "mo" {
                    return .chineseTraditional
                }
                return .chineseSimplified
            default:
                return from(chapterLanguage: localeLanguage.maximalIdentifier)
        }
    }

    static func isEnglishChapter(_ language: String?) -> Bool {
        guard
            let normalized = language?
                .trimmingCharacters(in: .whitespacesAndNewlines)
                .lowercased()
                .replacingOccurrences(of: "_", with: "-"),
            !normalized.isEmpty
        else {
            return false
        }
        return normalized == "en"
            || normalized.hasPrefix("en-")
            || normalized == "eng"
            || normalized == "english"
    }
}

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
    let sourceLanguage: ComicSourceLanguage

    init(
        id: Int,
        text: String,
        normalizedRect: NormalizedRect,
        backgroundColor: RGBAColor,
        textColor: RGBAColor,
        isArtworkBackdrop: Bool,
        sourceLanguage: ComicSourceLanguage = .korean
    ) {
        self.id = id
        self.text = text
        self.normalizedRect = normalizedRect
        self.backgroundColor = backgroundColor
        self.textColor = textColor
        self.isArtworkBackdrop = isArtworkBackdrop
        self.sourceLanguage = sourceLanguage
    }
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

struct BilingualContextPair: Codable, Equatable, Sendable {
    let source: String
    let translated: String
}

struct PageTranslationContext: Sendable {
    let pageIdentifier: String
    let chapterIdentifier: String?
    let chapterLanguage: String?
    let previousBubbles: [String]
    let readingRightToLeft: Bool
    let mangaIdentifier: String?
    let mangaTitle: String?
    let mangaGenres: [String]
    let glossaryTerms: [String]
    let previousPairs: [BilingualContextPair]
    let nextBubbles: [String]

    init(
        pageIdentifier: String,
        chapterIdentifier: String? = nil,
        chapterLanguage: String? = nil,
        previousBubbles: [String] = [],
        readingRightToLeft: Bool = false,
        mangaIdentifier: String? = nil,
        mangaTitle: String? = nil,
        mangaGenres: [String] = [],
        glossaryTerms: [String] = [],
        previousPairs: [BilingualContextPair] = [],
        nextBubbles: [String] = []
    ) {
        self.pageIdentifier = pageIdentifier
        self.chapterIdentifier = chapterIdentifier
        self.chapterLanguage = chapterLanguage
        self.previousBubbles = previousBubbles
        self.readingRightToLeft = readingRightToLeft
        self.mangaIdentifier = mangaIdentifier
        self.mangaTitle = mangaTitle
        self.mangaGenres = mangaGenres
        self.glossaryTerms = glossaryTerms
        self.previousPairs = previousPairs
        self.nextBubbles = nextBubbles
    }
}

enum PageTranslationState: Sendable {
    case idle
    case translating
    case translated(PageTranslationResult)
    case needsLanguagePack(ComicSourceLanguage)
    case needsLocalModel(LocalLLMModel)
    case failed(String)
}

enum ComicTranslationError: Error, LocalizedError, Sendable {
    case unsupportedOS
    case unsupportedLanguagePair
    case languagePackNotInstalled(ComicSourceLanguage)
    case localModelNotDownloaded(LocalLLMModel)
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
            case let .languagePackNotInstalled(language):
                String(format: NSLocalizedString("TRANSLATION_ERROR_PACK_REQUIRED_FORMAT"), language.displayName)
            case let .localModelNotDownloaded(model):
                String(format: NSLocalizedString("TRANSLATION_ERROR_LOCAL_MODEL_REQUIRED_FORMAT"), model.displayName)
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

extension Page {
    func comicTranslationIdentifier(fallbackImage: UIImage? = nil) -> String {
        let base = "\(sourceId)|\(chapterId)|\(index)|\(imageURL ?? zipURL ?? "")"
        if imageURL == nil, zipURL == nil, base64 == nil, let fallbackImage {
            return "\(base)|mem:\(ObjectIdentifier(fallbackImage).hashValue)"
        }
        return base
    }

    var comicTranslationChapterIdentifier: String {
        "\(sourceId)|\(chapterId)"
    }
}
