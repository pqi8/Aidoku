import CoreGraphics
import Foundation

enum ComicSourceLanguage: String, CaseIterable, Codable, Equatable, Sendable {
    case korean = "ko"
    case japanese = "ja"
    case chineseSimplified = "zh-Hans"
    case chineseTraditional = "zh-Hant"
    case spanish = "es"

    @available(macOS 13.0, *)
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
