//
//  ComicLanguageDetector.swift
//  Aidoku
//
//  Created by Aidoku Contributors on 11/30/26.
//

import Foundation
import NaturalLanguage

enum ComicLanguageDetector {
    struct BubbleLanguageDetection: Equatable, Sendable {
        let dominant: ComicSourceLanguage?
        let perBubble: [Int: ComicSourceLanguage]
    }

    private enum ScriptCategory {
        case hangul
        case kana
        case cjk
        case latin
    }

    private struct AnalyzedBubble {
        let index: Int
        let text: String
        let hangulCount: Int
        let kanaCount: Int
        let cjkCount: Int
        let latinCount: Int
        let category: ScriptCategory?
    }

    private struct SpanishEnglishScores {
        let es: Double
        let en: Double
    }

    private static let spanishDiacritics: Set<Character> = Set("¿¡ñÑáéíóúüÁÉÍÓÚÜ")
    private static let sentenceStartPunctuation: Set<Character> = Set(".!?¡¿")
    private static let sentenceOpeningWrappers: Set<Character> = Set("\"'«»“”‘’()[]{}—–-")
    private static let domainRegex = try? NSRegularExpression(
        pattern: #"^[a-z0-9-]+(\.[a-z0-9-]+)*\.(com|net|org|io|tv|kr|jp|es)([/?#].*)?$"#,
        options: [.caseInsensitive]
    )
    private static let pirateWatermarkRegex = try? NSRegularExpression(
        pattern: [
            #"(?:뉴엑스툰|뉴엑스톤|뉴엑스분|뉴엑스|뉴엑|듀엑스[툰톤분]?|유엑스[툰톤분]?|뉴역스|뉴액|엑스톤|뉴욕스토|뉴토끼|마나토끼|블랙툰|툰코|호두코믹스|짬툰|잡툰|구글\s*검색|"#,
            #"(?:가장\s*(?:빠른|빠라|다른|마른|나는)\s*)?(?:\d*\s*(?:웹|업|맵)[툰문통분눈]\s*(?:[제세]?\s*공\s*[사자시]이?트?|[제세]공사)|"#,
            #"입문\s*(?:[제세]\s*공\s*[사자]이?트?|공사이)|남은\s*공[사자]이?트)|(?:웹|맵)[툰문통분눈]\s*(?:왕국|장국)(?:[가-힣]*\s*\d*%?)?|"#,
            #"무료\s*웹툰|웹툰\s*미리보기|최신화\s*[업언]데이트[!?.]*|지금\s*바로\s*여기서\s*읽어보세요[!?.]*|야툰|늑대닷컴|newxtoon\d*|wxtoor\w*|"#,
            #"(?:(?:https?|htp?s|hups|hi\s*ips):(?://)?\s*)?(?:new\s*tok[a-z0-9@._-]*|nextok[a-z0-9@._-]*|neintok[a-z0-9@._-]*|"#,
            #"inemto[a-z0-9@._-]*|nemionito[a-z0-9:._-]*|wnentoki[a-z0-9,\s._‚-]*|nenton\w*|ji\s*aes\.com[a-z]?)|"#,
            #"manatoki\d*|blacktoon\d*|toonkor\d*|toontop|toonily|manhwa\s*18(?:\.[a-z]+)?|manga\s*18(?:fx)?(?:\.[a-z]+)?|submanhwa\.com\*?|"#,
            #"¡?lee\s+en\s+[np]uestra\s+web!?|read\s+(?:webtoons?|manga)\s*(?:(?:&|and)\s*(?:korean\s+)?manhwa\s*)?(?:online\s*)?in\s+english\s*(?:online\s*)?free!?|"#,
            #"online\s+for\s+free\s+manga\s*18(?:\.[a-z]+)?|manhwaweb|templesca\w*|calidad\s+temple|"#,
            #"l?escribi\w*\s+est[aei]\s+link\s+en\s+el\s+navegador[\s,;:.]*usted\s+podr\w*\s+lee\w*\s+con\s+la?\s*(?:m?ejor\s+)?calidad\w*|"#,
            #"usted\s+podr\w*\s+leer\s+con\s+la?\s*(?:m?ejor\s+)?calidad\w*|"#,
            #"yugenmangas|olympusscan\w*|lectormanga|falco\s*scan|lust\s+uchuujin|"#,
            #"thanks\s+for\s+visiting\s+and\s+reading|manga\s*[-–—]\s*manhua\s*[-–—]\s*manhwa)"#
        ].joined(),
        options: [.caseInsensitive]
    )
    private static let standaloneWatermarkLogoRegex = try? NSRegularExpression(
        pattern: #"^\W*(?:(?:as\s+toon|[ihms]?a?toon|toan|noo\.?|noc|pru)|(?:[ihms]?a?toon|toan|noo\.?|noc|pru)\s*[(\[《{]?\s*(?:뉴엑스[툰톤분]?|뉴엑|듀엑스[툰톤분]?|유엑스[툰톤분]?|뉴역스|뉴액|뉴욕스토|뉴토끼|블랙툰)[)\]》}]?)\W*$"#,
        options: [.caseInsensitive]
    )
    private static let inlineWatermarkRegex = try? NSRegularExpression(
        pattern: [
            #"(?:(?:[ihms]?a?toon|toan|noo\.?|noc|pru)\s*)?[(\[《{]?(?:뉴엑스[툰톤분]?|뉴엑스|뉴엑|듀엑스[툰톤분]?|유엑스[툰톤분]?|뉴역스|뉴액|엑스톤|뉴욕스토|뉴토끼|마나토끼|블랙툰|툰코|호두코믹스|짬툰|잡툰|"#,
            #"(?:가장\s*(?:빠른|빠라|다른|마른|나는)\s*)?(?:\d*\s*(?:웹|업|맵)[툰문통분눈]\s*(?:[제세]?\s*공\s*[사자시]이?트?|[제세]공사)|"#,
            #"입문\s*(?:[제세]\s*공\s*[사자]이?트?|공사이)|남은\s*공[사자]이?트)|(?:웹|맵)[툰문통분눈]\s*(?:왕국|장국)(?:[가-힣]*\s*\d*%?)?|"#,
            #"최신화\s*[업언]데이트[!?.]*|지금\s*바로\s*여기서\s*읽어보세요[!?.]*|newxtoon\d*(?:\.[a-z]+)?|wxtoor\w*|"#,
            #"(?:(?:https?|htp?s|hups|hi\s*ips):(?://)?\s*)?(?:new\s*tok[a-z0-9@._/-]*|nextok[a-z0-9@._/-]*|neintok[a-z0-9@._/-]*|"#,
            #"inemto[a-z0-9@._/-]*|nemionito[a-z0-9:._-]*|wnentoki[a-z0-9,\s._‚-]*|nenton\w*|ji\s*aes\.com[a-z]?)|"#,
            #"manatoki\d*(?:\.[a-z]+)?|blacktoon\d*(?:\.[a-z]+)?|manhwa\s*18(?:\.[a-z]+)?|manga\s*18(?:fx)?(?:\.[a-z]+)?|submanhwa\.com\*?|"#,
            #"¡?lee\s+en\s+[np]uestra\s+web!?|read\s+(?:webtoons?|manga)\s*(?:(?:&|and)\s*(?:korean\s+)?manhwa\s*)?(?:online\s*)?in\s+english\s*(?:online\s*)?free!?|"#,
            #"online\s+for\s+free\s+manga\s*18(?:\.[a-z]+)?|templesca\w*|calidad\s+temple|"#,
            #"l?escribi\w*\s+est[aei]\s+link\s+en\s+el\s+navegador[\s,;:.]*usted\s+podr\w*\s+lee\w*\s+con\s+la?\s*(?:m?ejor\s+)?calidad\w*|"#,
            #"usted\s+podr\w*\s+leer\s+con\s+la?\s*(?:m?ejor\s+)?calidad\w*|"#,
            #"thanks\s+for\s+visiting\s+and\s+reading|manga\s*[-–—]\s*manhua\s*[-–—]\s*manhwa)[)\]》}]?"#
        ].joined(),
        options: [.caseInsensitive]
    )
    private static let leadingAllCapsToonWatermarkRegex = try? NSRegularExpression(
        pattern: #"^\s*(?:AS\s+TOON|STOON|MATOON|TOON)\b\s*(?=[\uAC00-\uD7A3])"#
    )
    private static let leadingSymbolNoiseBeforeHangulRegex = try? NSRegularExpression(
        pattern: #"^[&@#%^*][A-Za-z0-9]{1,6}\s+(?=[\uAC00-\uD7A3])"#
    )
    private static let digitGluedHangulFragmentRegex = try? NSRegularExpression(
        pattern: #"^\d[-\s]?([\uAC00-\uD7A3]{1,2})$"#
    )
    private static let hangulSymbolNoiseRegex = try? NSRegularExpression(
        pattern: #"^(?:[\uAC00-\uD7A3]{1,2}[&@#%^*]+|[&@#%^*]+[\uAC00-\uD7A3]{1,2})$"#
    )
    private static let artworkHangulTrailingLatinNoiseRegex = try? NSRegularExpression(
        pattern: #"^[\uAC00-\uD7A3]{1,2}[A-Za-z]$"#
    )
    private static let validKoreanCounters: Set<Character> = Set("층시분초일월년번개명원화권살회차호등배쪽장잔병달주")
    private static let artworkSpanishSingleWords: Set<String> = [
        "sí", "si", "no", "qué", "que", "basta", "espera", "cállate", "vamos",
        "perdón", "mierda", "joder", "dios", "ay", "oye", "mira", "para",
        "hola", "adiós", "gracias", "claro", "genial", "exacto", "cuidado"
    ]
    private static let ocrSlRegex = try? NSRegularExpression(
        pattern: #"(?<![A-Za-zÀ-ÿ])S[lL](?=[.,!?…~\s]|$)"#
    )
    private static let ocrLeadingEqueRegex = try? NSRegularExpression(
        pattern: #"^\s*e(qu[eé])\b"#,
        options: [.caseInsensitive]
    )
    private static let ocrSpanishInvertedExclamationRegex = try? NSRegularExpression(
        pattern: [
            #"(?:^|([.!?…]\s+))[Ii](no|s[ií]|qu[eé]|espera|mierda|vaya|vamos|claro|maldita|basta|"#,
            #"c[aá]llate|cuidado|dios|carajo|joder|qu[eé]date|d[eé]jame|su[eé]ltame|"#,
            #"para|oye|mira|te|lo|la|me|se|ya|ni|por|pero|as[ií])\b"#
        ].joined()
    )
    private static let ocrSpanishDoubleBangIRegex = try? NSRegularExpression(
        pattern: #"¡[Il](s[ií]|no|qu[eé]|espera|mierda|vaya|vamos|claro|maldita|basta|c[aá]llate|cuidado|dios|carajo|joder|para|oye|mira)\b"#
    )
    private static let ocrKoreanSevenStutterRegex = try? NSRegularExpression(
        pattern: #"^7,\s*(?=[\uAC00-\uD7A3])"#
    )
    private static let ocrKoreanZeroStutterRegex = try? NSRegularExpression(
        pattern: #"^0,\s*(?=[\uAC00-\uD7A3])"#
    )
    private static let ocrKoreanLeadingZeroWordRegex = try? NSRegularExpression(
        pattern: #"^0([\uAC00-\uD7A3]{2,})"#
    )
    private static let ocrKoreanTrailingSevenEllipsisRegex = try? NSRegularExpression(
        pattern: #"(?<=[\uAC00-\uD7A3])7(?=\.\.\.|…)"#
    )
    private static let openingPunctuationSpaceRegex = try? NSRegularExpression(pattern: #"([¿¡]) +"#)
    private static let separatedEllipsisRegex = try? NSRegularExpression(pattern: #"\. \. \."#)
    private static let trailingPunctuationSpaceRegex = try? NSRegularExpression(pattern: #" +([?!,.;:])"#)
    private static let doubleDotRegex = try? NSRegularExpression(pattern: #"(?<!\.)\.\.(?!\.)"#)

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

    /// Strips known pirate watermarks merged inline with dialogue while collapsing extra spaces.
    static func stripInlineWatermarks(_ text: String) -> String {
        var cleaned = replacingMatches(of: inlineWatermarkRegex, in: text, with: " ")
        cleaned = replacingMatches(of: leadingAllCapsToonWatermarkRegex, in: cleaned, with: "")
        cleaned = replacingMatches(of: leadingSymbolNoiseBeforeHangulRegex, in: cleaned, with: "")
        cleaned = cleaned.split(whereSeparator: \.isWhitespace).joined(separator: " ")
        if cleaned != text {
            while let first = cleaned.first, first == "!" || first == "?" || first == "." || first == "·" {
                cleaned.removeFirst()
                cleaned = cleaned.trimmingCharacters(in: .whitespaces)
            }
        }
        return cleaned
    }

    /// Returns `true` when `text` is a standalone pirate watermark logo or pure watermark banner.
    static func isPirateWatermark(_ text: String) -> Bool {
        let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return false }

        if matchesRegex(standaloneWatermarkLogoRegex, in: trimmed) {
            return true
        }

        let stripped = stripInlineWatermarks(trimmed)
        if hasOnlyNonTranslatableNoise(stripped) {
            return true
        }

        if matchesRegex(pirateWatermarkRegex, in: trimmed) {
            let withoutWatermarks = replacingMatches(of: pirateWatermarkRegex, in: stripped, with: " ")
            let remainingLetters = withoutWatermarks.unicodeScalars.reduce(0) { count, scalar in
                count + (CharacterSet.letters.contains(scalar) ? 1 : 0)
            }
            if remainingLetters < 4 {
                return true
            }
        }

        return false
    }

    /// Returns `true` when an artwork-backdrop bubble on a Spanish page looks like non-dialogue English/sign/shirt noise.
    static func shouldSkipArtworkBackdropBubble(_ text: String, language: ComicSourceLanguage) -> Bool {
        if language == .korean {
            let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
            return matchesRegex(artworkHangulTrailingLatinNoiseRegex, in: trimmed)
        }
        guard language == .spanish else { return false }

        let alphabeticWords = text.split(whereSeparator: \.isWhitespace).filter { token in
            token.unicodeScalars.contains(where: CharacterSet.letters.contains)
        }
        if alphabeticWords.count <= 1 {
            if text.contains("¡") || text.contains("¿") {
                return false
            }
            let word = String(alphabeticWords.first ?? "")
                .trimmingCharacters(in: .punctuationCharacters)
                .lowercased(with: Locale(identifier: "es"))
            return !artworkSpanishSingleWords.contains(word)
        }

        if containsSpanishDiacritics(text) {
            return false
        }

        let scores = bestSpanishEnglishScores(for: text, hasSpanishHint: false)
        return scores.es < 0.75 || scores.en >= scores.es
    }

    /// Returns `true` for blank strings, pure punctuation/digits, URLs/domains, `@handle` tokens, and pirate watermarks.
    static func isNoiseOrNonTranslatable(_ text: String) -> Bool {
        let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
        return hasOnlyNonTranslatableNoise(trimmed) || isPirateWatermark(trimmed)
    }

    private static func hasOnlyNonTranslatableNoise(_ trimmed: String) -> Bool {
        let trimmed = trimmed.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return true }
        guard trimmed.unicodeScalars.contains(where: CharacterSet.letters.contains) else { return true }

        if trimmed.hasPrefix("@") && !trimmed.contains(where: \.isWhitespace) {
            return true
        }

        if looksLikeURLOrDomain(trimmed) {
            return true
        }

        var hasModernHangulSyllable = false
        var hasModernHangulJamo = false
        var hasArchaicHangulJamo = false
        var kanaCount = 0
        var cjkCount = 0
        var latinCount = 0

        for scalar in trimmed.unicodeScalars {
            if (0xAC00...0xD7A3).contains(scalar.value) {
                hasModernHangulSyllable = true
            } else if (0x1100...0x11FF).contains(scalar.value) || (0x3131...0x3163).contains(scalar.value) {
                hasModernHangulJamo = true
            } else if (0x3165...0x318E).contains(scalar.value) {
                hasArchaicHangulJamo = true
            } else if isKanaScalar(scalar) {
                kanaCount += 1
            } else if isCJKIdeographScalar(scalar) {
                cjkCount += 1
            } else if isLatinLetterScalar(scalar) {
                latinCount += 1
            }
        }

        // Pure archaic Hangul Jamo hallucinations (e.g. "ㅾㅶ") with no modern Hangul.
        if hasArchaicHangulJamo && !hasModernHangulSyllable && !hasModernHangulJamo && kanaCount == 0 && cjkCount == 0 && latinCount == 0 {
            return true
        }

        // Single stray ASCII/Latin letter wrapped in punctuation (e.g. "-u.").
        if !hasModernHangulSyllable && !hasModernHangulJamo && !hasArchaicHangulJamo && kanaCount == 0 && cjkCount == 0 && latinCount == 1 {
            return true
        }

        // Lone Katakana stroke/slash fragment (e.g. "ノ", "ス/") without Japanese sentence punctuation.
        if !hasModernHangulSyllable && cjkCount == 0 && latinCount == 0 && kanaCount == 1 {
            let hasJapaneseSentenceMark = trimmed.contains { "。？！…?!.".contains($0) }
            let hasKatakanaOnly = trimmed.unicodeScalars.contains { (0x30A0...0x30FF).contains($0.value) || (0xFF66...0xFF9F).contains($0.value) }
            if hasKatakanaOnly && !hasJapaneseSentenceMark {
                return true
            }
        }

        // Short Hangul fragments glued directly to symbol noise (e.g. "큠&").
        if matchesRegex(hangulSymbolNoiseRegex, in: trimmed) {
            return true
        }

        // Leading single digit glued to 1-2 Hangul syllables that are not a Korean counter/unit (e.g. "4임", "4잉", "1-함을").
        if let digitGluedHangulFragmentRegex {
            let nsString = trimmed as NSString
            let range = NSRange(location: 0, length: nsString.length)
            if let match = digitGluedHangulFragmentRegex.firstMatch(in: trimmed, range: range),
               match.range(at: 1).location != NSNotFound
            {
                let hangulPart = nsString.substring(with: match.range(at: 1))
                if let firstChar = hangulPart.first, !validKoreanCounters.contains(firstChar) {
                    return true
                }
            }
        }

        return false
    }

    /// Returns `true` when non-noise Latin bubbles appear to be Spanish rather than English or indeterminate text.
    static func detectSpanishInLatinBubbles(
        _ latinBubbles: [String],
        chapterLanguageHint: String? = nil
    ) -> Bool {
        let validBubbles = latinBubbles.filter { !isNoiseOrNonTranslatable($0) }
        guard !validBubbles.isEmpty else { return false }

        let hasSpanishHint = ComicSourceLanguage.from(chapterLanguage: chapterLanguageHint) == .spanish
        var diacriticBubbles = 0
        var spanishBubbleCount = 0
        var englishBubbleCount = 0
        var totalWordCount = 0

        for bubble in validBubbles {
            if containsSpanishDiacritics(bubble) {
                diacriticBubbles += 1
            }

            let words = bubble.split(whereSeparator: \.isWhitespace)
            totalWordCount += words.count
            guard words.count >= 2 else { continue }

            let scores = bestSpanishEnglishScores(for: bubble, hasSpanishHint: hasSpanishHint)
            if scores.es > scores.en && scores.es >= 0.6 {
                spanishBubbleCount += 1
            } else if scores.en > scores.es && scores.en >= 0.7 {
                englishBubbleCount += 1
            }
        }

        let joined = validBubbles.joined(separator: " ")
        let joinedScores = bestSpanishEnglishScores(for: joined, hasSpanishHint: hasSpanishHint)

        if diacriticBubbles > 0 && englishBubbleCount <= diacriticBubbles && joinedScores.en < 0.8 {
            return true
        }
        if spanishBubbleCount > 0 && spanishBubbleCount >= englishBubbleCount {
            return true
        }
        if joinedScores.es >= 0.45 && joinedScores.es >= joinedScores.en {
            return true
        }
        if hasSpanishHint && totalWordCount <= 2 && englishBubbleCount == 0 {
            return true
        }
        if hasSpanishHint && englishBubbleCount <= diacriticBubbles && joinedScores.en < 0.8 {
            return true
        }
        return false
    }

    /// Detects the dominant translatable language and per-bubble source languages across OCR bubbles on a page.
    static func detectBubbleLanguages(
        bubbles: [String],
        chapterLanguageHint: String? = nil,
        artworkBackdropIndices: Set<Int> = []
    ) -> BubbleLanguageDetection {
        let analyzed = bubbles.enumerated().compactMap { index, text -> AnalyzedBubble? in
            guard !isNoiseOrNonTranslatable(text) else { return nil }
            let entry = analyzeBubble(index: index, text: text)
            if artworkBackdropIndices.contains(index) {
                if entry.category == .latin,
                   shouldSkipArtworkBackdropBubble(entry.text, language: .spanish) {
                    return nil
                }
                if entry.category == .hangul,
                   shouldSkipArtworkBackdropBubble(entry.text, language: .korean) {
                    return nil
                }
            }
            return entry
        }
        guard !analyzed.isEmpty else {
            return BubbleLanguageDetection(dominant: nil, perBubble: [:])
        }

        var totalHangul = 0
        var totalKana = 0
        var totalCJK = 0
        var totalLatin = 0
        var latinBubbleTexts: [String] = []
        var cjkBubbleTexts: [String] = []

        for entry in analyzed {
            totalHangul += entry.hangulCount
            totalKana += entry.kanaCount
            totalCJK += entry.cjkCount
            totalLatin += entry.latinCount

            switch entry.category {
                case .latin:
                    latinBubbleTexts.append(entry.text)
                case .hangul, .kana, .cjk:
                    cjkBubbleTexts.append(entry.text)
                case nil:
                    break
            }
        }

        let hasSpanishHint = ComicSourceLanguage.from(chapterLanguage: chapterLanguageHint) == .spanish
        let isSpanishLatin = detectSpanishInLatinBubbles(
            latinBubbleTexts,
            chapterLanguageHint: chapterLanguageHint
        )
        let cjkWeight = (totalHangul + totalKana + totalCJK) * 3
        let cjkLanguage = resolveCJKPageLanguage(
            totalHangul: totalHangul,
            totalKana: totalKana,
            totalCJK: totalCJK,
            cjkTexts: cjkBubbleTexts,
            chapterLanguageHint: chapterLanguageHint
        )
        let allowMixedSpanishOnCJKPage = hasSpanishHint
            || cjkLanguage == nil
            || totalLatin >= cjkWeight
            || hasStrongSpanishDialogue(in: latinBubbleTexts, totalLatinLetters: totalLatin)

        if isSpanishLatin && allowMixedSpanishOnCJKPage {
            let perBubble = mapSpanishPageBubbles(analyzed: analyzed, cjkLanguage: cjkLanguage)
            let dominant: ComicSourceLanguage? = (totalLatin >= cjkWeight || cjkLanguage == nil)
                ? .spanish
                : cjkLanguage
            return BubbleLanguageDetection(dominant: dominant, perBubble: perBubble)
        }

        if totalLatin > cjkWeight {
            return BubbleLanguageDetection(dominant: nil, perBubble: [:])
        }

        if let cjkLanguage {
            let perBubble = mapCJKPageBubbles(analyzed: analyzed, cjkLanguage: cjkLanguage)
            return BubbleLanguageDetection(dominant: cjkLanguage, perBubble: perBubble)
        }

        return BubbleLanguageDetection(dominant: nil, perBubble: [:])
    }

    /// Detects the dominant translatable comic language across OCR bubbles on a page.
    static func detectPageLanguage(
        bubbles: [String],
        chapterLanguageHint: String? = nil
    ) -> ComicSourceLanguage? {
        detectBubbleLanguages(bubbles: bubbles, chapterLanguageHint: chapterLanguageHint).dominant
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

    /// Normalizes whitespace runs, de-hyphenates line breaks, and cleans punctuation spacing or compact CJK joins.
    static func normalizeBubbleText(_ text: String, usesSpaces: Bool) -> String {
        if usesSpaces {
            let dehyphenated = dehyphenateLineBreaks(text)
            let tokens = dehyphenated.split(whereSeparator: \.isWhitespace)
            guard !tokens.isEmpty else { return "" }

            var normalized = tokens.joined(separator: " ")
            normalized = replacingMatches(of: openingPunctuationSpaceRegex, in: normalized, with: "$1")
            normalized = replacingMatches(of: separatedEllipsisRegex, in: normalized, with: "...")
            normalized = replacingMatches(of: trailingPunctuationSpaceRegex, in: normalized, with: "$1")
            normalized = replacingMatches(of: doubleDotRegex, in: normalized, with: "...")
            return normalized
        }

        let tokens = text.split(whereSeparator: \.isWhitespace)
        guard !tokens.isEmpty else { return "" }

        var result = String(tokens[0])
        for token in tokens.dropFirst() {
            if isASCIIAlphanumeric(result.last) && isASCIIAlphanumeric(token.first) {
                result.append(" ")
            }
            result.append(contentsOf: token)
        }
        return result
    }

    /// Normalizes comic text and repairs high-precision Korean/Spanish OCR artifacts for translation.
    static func normalizeForTranslation(_ text: String, language: ComicSourceLanguage) -> String {
        if language == .korean {
            return repairKoreanOCRArtifacts(text)
        }
        guard language == .spanish else { return text }

        var output = text
        var latinLetterCount = 0
        var uppercaseLatinCount = 0
        for scalar in text.unicodeScalars where isLatinLetterScalar(scalar) {
            latinLetterCount += 1
            if CharacterSet.uppercaseLetters.contains(scalar) {
                uppercaseLatinCount += 1
            }
        }

        if latinLetterCount >= 4, uppercaseLatinCount * 5 >= latinLetterCount * 4 {
            let spanishLocale = Locale(identifier: "es")
            let lowered = text.lowercased(with: spanishLocale)
            var result = ""
            result.reserveCapacity(lowered.count)

            var shouldCapitalizeNext = true
            for character in lowered {
                if sentenceStartPunctuation.contains(character) {
                    shouldCapitalizeNext = true
                    result.append(character)
                } else if shouldCapitalizeNext && isLetterCharacter(character) {
                    result.append(contentsOf: String(character).uppercased(with: spanishLocale))
                    shouldCapitalizeNext = false
                } else {
                    if shouldCapitalizeNext && !isSkippableBeforeSentenceCapital(character) {
                        shouldCapitalizeNext = false
                    }
                    result.append(character)
                }
            }
            output = result
        }

        return repairSpanishOCRArtifacts(output)
    }

    private static func repairSpanishOCRArtifacts(_ text: String) -> String {
        var repaired = replacingMatches(of: ocrSlRegex, in: text, with: "Sí")

        if repaired.contains("?"), let ocrLeadingEqueRegex {
            let range = NSRange(repaired.startIndex..<repaired.endIndex, in: repaired)
            if ocrLeadingEqueRegex.firstMatch(in: repaired, range: range) != nil {
                repaired = ocrLeadingEqueRegex.stringByReplacingMatches(
                    in: repaired,
                    range: range,
                    withTemplate: "¿Qué"
                )
            }
        }

        if let ocrSpanishInvertedExclamationRegex {
            let nsString = repaired as NSString
            let matches = ocrSpanishInvertedExclamationRegex.matches(
                in: repaired,
                range: NSRange(location: 0, length: nsString.length)
            )
            if !matches.isEmpty {
                let mutable = NSMutableString(string: repaired)
                for match in matches.reversed() {
                    let prefixRange = match.range(at: 1)
                    let wordRange = match.range(at: 2)
                    guard wordRange.location != NSNotFound else { continue }

                    let prefix = prefixRange.location != NSNotFound
                        ? nsString.substring(with: prefixRange)
                        : ""
                    let rawWord = nsString.substring(with: wordRange)
                    let fixedWord: String
                    if rawWord.lowercased() == "si" || rawWord.lowercased() == "sí" {
                        fixedWord = "Sí"
                    } else if let first = rawWord.first {
                        fixedWord = String(first).uppercased(with: Locale(identifier: "es")) + rawWord.dropFirst()
                    } else {
                        fixedWord = rawWord
                    }
                    mutable.replaceCharacters(in: match.range, with: "\(prefix)¡\(fixedWord)")
                }
                repaired = String(mutable)
            }
        }

        if let ocrSpanishDoubleBangIRegex {
            let nsString = repaired as NSString
            let matches = ocrSpanishDoubleBangIRegex.matches(
                in: repaired,
                range: NSRange(location: 0, length: nsString.length)
            )
            if !matches.isEmpty {
                let mutable = NSMutableString(string: repaired)
                for match in matches.reversed() {
                    let wordRange = match.range(at: 1)
                    guard wordRange.location != NSNotFound else { continue }
                    let rawWord = nsString.substring(with: wordRange)
                    let fixedWord: String
                    if rawWord.lowercased() == "si" || rawWord.lowercased() == "sí" {
                        fixedWord = "Sí"
                    } else if let first = rawWord.first {
                        fixedWord = String(first).uppercased(with: Locale(identifier: "es")) + rawWord.dropFirst()
                    } else {
                        fixedWord = rawWord
                    }
                    mutable.replaceCharacters(in: match.range, with: "¡\(fixedWord)")
                }
                repaired = String(mutable)
            }
        }

        return repaired
    }

    private static func repairKoreanOCRArtifacts(_ text: String) -> String {
        var repaired = replacingMatches(of: ocrKoreanSevenStutterRegex, in: text, with: "그, ")
        repaired = replacingMatches(of: ocrKoreanZeroStutterRegex, in: repaired, with: "어, ")
        repaired = replacingMatches(of: ocrKoreanTrailingSevenEllipsisRegex, in: repaired, with: "고")

        if let ocrKoreanLeadingZeroWordRegex {
            let nsString = repaired as NSString
            let range = NSRange(location: 0, length: nsString.length)
            if let match = ocrKoreanLeadingZeroWordRegex.firstMatch(in: repaired, range: range),
               match.range(at: 1).location != NSNotFound
            {
                let hangulWord = nsString.substring(with: match.range(at: 1))
                if let firstChar = hangulWord.first, !validKoreanCounters.contains(firstChar) {
                    repaired = (repaired as NSString).replacingCharacters(in: match.range, with: hangulWord)
                }
            }
        }
        return repaired
    }

    private static func matchesRegex(_ regex: NSRegularExpression?, in text: String) -> Bool {
        guard let regex else { return false }
        let range = NSRange(text.startIndex..<text.endIndex, in: text)
        return regex.firstMatch(in: text, range: range) != nil
    }

    private static func dehyphenateLineBreaks(_ text: String) -> String {
        guard text.contains("-") else { return text }

        let characters = Array(text)
        var result: [Character] = []
        result.reserveCapacity(characters.count)

        var index = 0
        while index < characters.count {
            let current = characters[index]
            if
                current == "-",
                let previous = result.last,
                isLetterCharacter(previous),
                index + 1 < characters.count,
                characters[index + 1] == "\n" || characters[index + 1] == "\r\n"
            {
                var nextIndex = index + 2
                while nextIndex < characters.count && (characters[nextIndex] == " " || characters[nextIndex] == "\t") {
                    nextIndex += 1
                }
                if nextIndex < characters.count && isLetterCharacter(characters[nextIndex]) {
                    index = nextIndex
                    continue
                }
            }
            result.append(current)
            index += 1
        }

        return String(result)
    }

    private static func replacingMatches(
        of regex: NSRegularExpression?,
        in text: String,
        with template: String
    ) -> String {
        guard let regex else { return text }
        let range = NSRange(text.startIndex..<text.endIndex, in: text)
        return regex.stringByReplacingMatches(in: text, range: range, withTemplate: template)
    }

    private static func isLetterCharacter(_ character: Character) -> Bool {
        character.unicodeScalars.first.map(CharacterSet.letters.contains) ?? false
    }

    private static func isSkippableBeforeSentenceCapital(_ character: Character) -> Bool {
        character.isWhitespace || sentenceOpeningWrappers.contains(character)
    }

    private static func hasStrongSpanishDialogue(
        in latinBubbles: [String],
        totalLatinLetters: Int
    ) -> Bool {
        if latinBubbles.contains(where: { containsSpanishDiacritics($0) }) {
            return true
        }
        guard totalLatinLetters >= 12 else { return false }
        return latinBubbles.contains { bubble in
            bubble.split(whereSeparator: \.isWhitespace).count >= 2
        }
    }

    private static func bestSpanishEnglishScores(
        for text: String,
        hasSpanishHint: Bool
    ) -> SpanishEnglishScores {
        let raw = recognizeSpanishEnglish(text, hasSpanishHint: hasSpanishHint)
        let loweredText = text.lowercased()
        guard loweredText != text else { return raw }

        let lowered = recognizeSpanishEnglish(loweredText, hasSpanishHint: hasSpanishHint)
        return max(lowered.es, lowered.en) > max(raw.es, raw.en) ? lowered : raw
    }

    private static func recognizeSpanishEnglish(
        _ text: String,
        hasSpanishHint: Bool
    ) -> SpanishEnglishScores {
        let recognizer = NLLanguageRecognizer()
        recognizer.languageConstraints = [.spanish, .english]
        if hasSpanishHint {
            recognizer.languageHints = [.spanish: 0.7, .english: 0.3]
        }
        recognizer.processString(text)
        let hypotheses = recognizer.languageHypotheses(withMaximum: 2)
        return SpanishEnglishScores(
            es: hypotheses[.spanish] ?? 0,
            en: hypotheses[.english] ?? 0
        )
    }

    private static func analyzeBubble(index: Int, text: String) -> AnalyzedBubble {
        var hangulCount = 0
        var kanaCount = 0
        var cjkCount = 0
        var latinCount = 0

        for scalar in text.unicodeScalars {
            if isHangulScalar(scalar) {
                hangulCount += 1
            } else if isKanaScalar(scalar) {
                kanaCount += 1
            } else if isCJKIdeographScalar(scalar) {
                cjkCount += 1
            } else if isLatinLetterScalar(scalar) {
                latinCount += 1
            }
        }

        let category: ScriptCategory?
        if hangulCount > 0 && hangulCount >= kanaCount {
            category = .hangul
        } else if kanaCount > 0 {
            category = .kana
        } else if cjkCount > 0 {
            category = .cjk
        } else if latinCount > 0 {
            category = .latin
        } else {
            category = nil
        }

        return AnalyzedBubble(
            index: index,
            text: text,
            hangulCount: hangulCount,
            kanaCount: kanaCount,
            cjkCount: cjkCount,
            latinCount: latinCount,
            category: category
        )
    }

    private static func resolveCJKPageLanguage(
        totalHangul: Int,
        totalKana: Int,
        totalCJK: Int,
        cjkTexts: [String],
        chapterLanguageHint: String?
    ) -> ComicSourceLanguage? {
        if totalHangul > 0 && totalHangul >= totalKana {
            return .korean
        }
        if totalKana > 0 {
            return .japanese
        }
        guard totalCJK > 0 else { return nil }

        let hintLanguage = ComicSourceLanguage.from(chapterLanguage: chapterLanguageHint)
        if
            let hintLanguage,
            hintLanguage == .japanese || hintLanguage == .chineseSimplified || hintLanguage == .chineseTraditional
        {
            return hintLanguage
        }

        let recognizer = NLLanguageRecognizer()
        recognizer.languageConstraints = [.japanese, .simplifiedChinese, .traditionalChinese]
        recognizer.processString(cjkTexts.joined(separator: " "))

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

    private static func mapSpanishPageBubbles(
        analyzed: [AnalyzedBubble],
        cjkLanguage: ComicSourceLanguage?
    ) -> [Int: ComicSourceLanguage] {
        var perBubble: [Int: ComicSourceLanguage] = [:]
        for entry in analyzed {
            let cjkScalarCount = entry.hangulCount + entry.kanaCount + entry.cjkCount
            switch entry.category {
                case .latin:
                    perBubble[entry.index] = .spanish
                case .hangul:
                    if cjkScalarCount >= 2 {
                        perBubble[entry.index] = .korean
                    }
                case .kana:
                    if cjkScalarCount >= 2 {
                        perBubble[entry.index] = .japanese
                    }
                case .cjk:
                    if cjkScalarCount >= 2, let cjkLanguage {
                        perBubble[entry.index] = cjkLanguage
                    }
                case nil:
                    break
            }
        }
        return perBubble
    }

    private static func mapCJKPageBubbles(
        analyzed: [AnalyzedBubble],
        cjkLanguage: ComicSourceLanguage
    ) -> [Int: ComicSourceLanguage] {
        var perBubble: [Int: ComicSourceLanguage] = [:]
        for entry in analyzed {
            let matchesScript: Bool
            switch cjkLanguage {
                case .korean:
                    matchesScript = entry.category == .hangul
                case .japanese:
                    matchesScript = entry.category == .kana || entry.category == .cjk
                case .chineseSimplified, .chineseTraditional:
                    matchesScript = entry.category == .cjk
                case .spanish:
                    matchesScript = false
            }
            if matchesScript {
                perBubble[entry.index] = cjkLanguage
            }
        }
        return perBubble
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
