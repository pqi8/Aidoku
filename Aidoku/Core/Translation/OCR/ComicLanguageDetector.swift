//
//  ComicLanguageDetector.swift
//  Aidoku
//
//  Created by Aidoku Contributors on 11/30/26.
//

import Foundation
import NaturalLanguage

enum ComicLanguageDetector {
    private static let spanishDiacritics: Set<Character> = Set("¿¡ñÑáéíóúüÁÉÍÓÚÜ")
    private static let domainRegex = try? NSRegularExpression(
        pattern: #"^[a-z0-9-]+(\.[a-z0-9-]+)*\.(com|net|org|io|tv|kr|jp|es)([/?#].*)?$"#,
        options: [.caseInsensitive]
    )

    /// Returns `true` if `text` contains any Hangul scalar.
    static func containsHangul(_ text: String) -> Bool {
        HangulTextFilter.containsHangul(text)
    }

    /// Returns `true` if `text` contains Hiragana, Katakana, or Halfwidth Katakana scalars.
    static func containsJapaneseKana(_ text: String) -> Bool {
        text.unicodeScalars.contains { isKanaScalar($0) }
    }

    /// Returns `true` if `text` contains CJK unified or compatibility ideographs.
    static func containsCJKIdeographs(_ text: String) -> Bool {
        text.unicodeScalars.contains { isCJKIdeographScalar($0) }
    }

    /// Returns `true` if `text` contains ASCII or Latin-extended alphabetic letters.
    static func containsLatinLetters(_ text: String) -> Bool {
        text.unicodeScalars.contains { isLatinLetterScalar($0) }
    }

    /// Returns `true` if `text` contains Spanish-specific punctuation or diacritical letters.
    static func containsSpanishDiacritics(_ text: String) -> Bool {
        text.contains { spanishDiacritics.contains($0) }
    }

    /// Returns `true` for blank strings, pure punctuation/digits, URLs/domains, and single `@handle` tokens.
    static func isNoiseOrNonTranslatable(_ text: String) -> Bool {
        let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return true }
        guard trimmed.unicodeScalars.contains(where: CharacterSet.letters.contains) else { return true }

        if trimmed.hasPrefix("@") && !trimmed.contains(where: \.isWhitespace) {
            return true
        }

        return looksLikeURLOrDomain(trimmed)
    }

    /// Detects the dominant translatable comic language across OCR bubbles on a page.
    static func detectPageLanguage(
        bubbles: [String],
        chapterLanguageHint: String? = nil
    ) -> ComicSourceLanguage? {
        let validBubbles = bubbles.filter { !isNoiseOrNonTranslatable($0) }
        guard !validBubbles.isEmpty else { return nil }

        var hangulCount = 0
        var kanaCount = 0
        var cjkCount = 0

        for bubble in validBubbles {
            for scalar in bubble.unicodeScalars {
                if isHangulScalar(scalar) {
                    hangulCount += 1
                } else if isKanaScalar(scalar) {
                    kanaCount += 1
                } else if isCJKIdeographScalar(scalar) {
                    cjkCount += 1
                }
            }
        }

        if hangulCount > 0 && hangulCount >= kanaCount {
            return .korean
        }

        if kanaCount > 0 {
            return .japanese
        }

        let hintLanguage = ComicSourceLanguage.from(chapterLanguage: chapterLanguageHint)

        if cjkCount > 0 {
            if
                let hintLanguage,
                hintLanguage == .japanese || hintLanguage == .chineseSimplified || hintLanguage == .chineseTraditional
            {
                return hintLanguage
            }

            let recognizer = NLLanguageRecognizer()
            recognizer.languageConstraints = [.japanese, .simplifiedChinese, .traditionalChinese]
            recognizer.processString(validBubbles.joined(separator: " "))

            switch recognizer.dominantLanguage {
                case .japanese:
                    return .japanese
                case .traditionalChinese:
                    return .chineseTraditional
                case .simplifiedChinese:
                    return .chineseSimplified
                default:
                    return .chineseSimplified
            }
        }

        let joined = validBubbles.joined(separator: " ")
        guard containsLatinLetters(joined) else { return nil }

        let recognizer = NLLanguageRecognizer()
        recognizer.languageConstraints = [.spanish, .english]
        if hintLanguage == .spanish {
            recognizer.languageHints = [.spanish: 0.7, .english: 0.3]
        }
        recognizer.processString(joined)

        let hypotheses = recognizer.languageHypotheses(withMaximum: 2)
        let esScore = hypotheses[.spanish] ?? 0
        let enScore = hypotheses[.english] ?? 0

        if containsSpanishDiacritics(joined) && enScore < 0.75 {
            return .spanish
        }
        if esScore >= 0.45 && esScore >= enScore {
            return .spanish
        }
        if hintLanguage == .spanish && enScore < 0.8 {
            return .spanish
        }
        return nil
    }

    /// Returns `true` when `text` is non-noise and matches the target page's script.
    static func shouldIncludeBubble(_ text: String, pageLanguage: ComicSourceLanguage) -> Bool {
        guard !isNoiseOrNonTranslatable(text) else { return false }

        switch pageLanguage {
            case .korean:
                return containsHangul(text)
            case .japanese:
                return containsJapaneseKana(text) || containsCJKIdeographs(text)
            case .chineseSimplified, .chineseTraditional:
                return containsCJKIdeographs(text)
            case .spanish:
                return containsLatinLetters(text)
        }
    }

    /// Normalizes whitespace runs, joining tokens with spaces or compact CJK rules.
    static func normalizeBubbleText(_ text: String, usesSpaces: Bool) -> String {
        let tokens = text.split(whereSeparator: \.isWhitespace)
        guard !tokens.isEmpty else { return "" }

        if usesSpaces {
            return tokens.joined(separator: " ")
        }

        var result = String(tokens[0])
        for token in tokens.dropFirst() {
            if isASCIIAlphanumeric(result.last) && isASCIIAlphanumeric(token.first) {
                result.append(" ")
            }
            result.append(contentsOf: token)
        }
        return result
    }

    private static func looksLikeURLOrDomain(_ text: String) -> Bool {
        let lowered = text.lowercased()
        if lowered.contains("http://") || lowered.contains("https://") || lowered.contains("www.") {
            return true
        }

        guard let domainRegex else { return false }
        let wrapperCharacters = CharacterSet(charactersIn: "()[]<>\"',;:")

        return lowered
            .split(whereSeparator: \.isWhitespace)
            .contains { rawToken in
                let token = String(rawToken).trimmingCharacters(in: wrapperCharacters)
                guard !token.isEmpty else { return false }
                let range = NSRange(token.startIndex..<token.endIndex, in: token)
                return domainRegex.firstMatch(in: token, range: range) != nil
            }
    }

    private static func isHangulScalar(_ scalar: Unicode.Scalar) -> Bool {
        (0xAC00...0xD7A3).contains(scalar.value)
            || (0x1100...0x11FF).contains(scalar.value)
            || (0x3130...0x318F).contains(scalar.value)
    }

    private static func isKanaScalar(_ scalar: Unicode.Scalar) -> Bool {
        (0x3040...0x309F).contains(scalar.value)
            || (0x30A0...0x30FF).contains(scalar.value)
            || (0xFF66...0xFF9F).contains(scalar.value)
    }

    private static func isCJKIdeographScalar(_ scalar: Unicode.Scalar) -> Bool {
        (0x4E00...0x9FFF).contains(scalar.value)
            || (0x3400...0x4DBF).contains(scalar.value)
            || (0xF900...0xFAFF).contains(scalar.value)
    }

    private static func isLatinLetterScalar(_ scalar: Unicode.Scalar) -> Bool {
        let value = scalar.value
        if (0x0041...0x005A).contains(value) || (0x0061...0x007A).contains(value) {
            return true
        }
        return (0x00C0...0x024F).contains(value) && value != 0x00D7 && value != 0x00F7
    }

    private static func isASCIIAlphanumeric(_ character: Character?) -> Bool {
        guard let character, character.isASCII else { return false }
        return character.isLetter || character.isNumber
    }
}
