//
//  ComicTranslationTests.swift
//  AidokuTests
//
//  Created by Aidoku Contributors on 11/30/26.
//

@testable import Aidoku
import CoreGraphics
import CryptoKit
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

@Suite struct ComicLanguageDetectorTests {
    @Test("Detects Spanish dialogue including short replies")
    func detectsSpanishDialogue() {
        #expect(ComicLanguageDetector.detectPageLanguage(bubbles: ["fue mejor que conmigo"]) == .spanish)
        #expect(ComicLanguageDetector.detectPageLanguage(bubbles: ["¡No puede ser!"]) == .spanish)
        #expect(
            ComicLanguageDetector.detectPageLanguage(
                bubbles: ["fue mejor que conmigo", "¡No puede ser!", "Sí", "No..."]
            ) == .spanish
        )

        #expect(ComicLanguageDetector.shouldIncludeBubble("Sí", pageLanguage: .spanish))
        #expect(ComicLanguageDetector.shouldIncludeBubble("No...", pageLanguage: .spanish))
        #expect(ComicLanguageDetector.shouldIncludeBubble("fue mejor que conmigo", pageLanguage: .spanish))
        #expect(!ComicLanguageDetector.shouldIncludeBubble("www.example.com", pageLanguage: .spanish))
        #expect(!ComicLanguageDetector.shouldIncludeBubble("@scanlator", pageLanguage: .spanish))
    }

    @Test("Detects Korean pages and filters non-Korean English watermarks")
    func detectsKoreanAndFiltersEnglishWatermark() {
        #expect(ComicLanguageDetector.detectPageLanguage(bubbles: ["안녕하세요", "조심해!"]) == .korean)
        #expect(
            ComicLanguageDetector.detectPageLanguage(
                bubbles: ["안녕하세요", "조심해!", "Presented by ScanGroup", "www.example.com"]
            ) == .korean
        )

        #expect(ComicLanguageDetector.shouldIncludeBubble("안녕하세요", pageLanguage: .korean))
        #expect(ComicLanguageDetector.shouldIncludeBubble("조심해!", pageLanguage: .korean))
        #expect(ComicLanguageDetector.shouldIncludeBubble("Level 99 달성!", pageLanguage: .korean))
        #expect(!ComicLanguageDetector.shouldIncludeBubble("Presented by ScanGroup", pageLanguage: .korean))
        #expect(!ComicLanguageDetector.shouldIncludeBubble("www.example.com", pageLanguage: .korean))
    }

    @Test("Detects Japanese kana and mixed kanji pages")
    func detectsJapanesePages() {
        #expect(ComicLanguageDetector.detectPageLanguage(bubbles: ["どうしたの？", "待て！これは何だ"]) == .japanese)
        #expect(ComicLanguageDetector.detectPageLanguage(bubbles: ["どうしたの？"]) == .japanese)

        #expect(ComicLanguageDetector.shouldIncludeBubble("どうしたの？", pageLanguage: .japanese))
        #expect(ComicLanguageDetector.shouldIncludeBubble("待て！これは何だ", pageLanguage: .japanese))
        #expect(!ComicLanguageDetector.shouldIncludeBubble("12345", pageLanguage: .japanese))
        #expect(!ComicLanguageDetector.shouldIncludeBubble("Scanlation Team", pageLanguage: .japanese))
    }

    @Test("Detects Chinese Simplified and Traditional and uses chapter hints for shared Han characters")
    func detectsChineseVariantsAndHintDisambiguation() {
        #expect(ComicLanguageDetector.detectPageLanguage(bubbles: ["你在干什么？", "快点跑吧！"]) == .chineseSimplified)
        #expect(ComicLanguageDetector.detectPageLanguage(bubbles: ["你在做什麼？", "這到底是怎麼回事？"]) == .chineseTraditional)

        let sharedHanBubbles = ["今天", "大家"]
        #expect(
            ComicLanguageDetector.detectPageLanguage(
                bubbles: sharedHanBubbles,
                chapterLanguageHint: "zh-Hant"
            ) == .chineseTraditional
        )
        #expect(
            ComicLanguageDetector.detectPageLanguage(
                bubbles: sharedHanBubbles,
                chapterLanguageHint: "zh-TW"
            ) == .chineseTraditional
        )
        #expect(
            ComicLanguageDetector.detectPageLanguage(
                bubbles: sharedHanBubbles,
                chapterLanguageHint: "zh-Hans"
            ) == .chineseSimplified
        )
        #expect(
            ComicLanguageDetector.detectPageLanguage(
                bubbles: sharedHanBubbles,
                chapterLanguageHint: "ja"
            ) == .japanese
        )

        #expect(ComicLanguageDetector.shouldIncludeBubble("今天", pageLanguage: .chineseSimplified))
        #expect(ComicLanguageDetector.shouldIncludeBubble("這到底是怎麼回事？", pageLanguage: .chineseTraditional))
        #expect(!ComicLanguageDetector.shouldIncludeBubble("English only", pageLanguage: .chineseSimplified))
    }

    @Test("Preserves Spanish dialogue on mixed Korean/Japanese scanlations while rejecting English+SFX")
    func detectsMixedScriptSpanishScanlationsAndRejectsEnglish() {
        let spanishKorean = ComicLanguageDetector.detectBubbleLanguages(
            bubbles: ["fue mejor que conmigo", "¡No puede ser!", "두근"]
        )
        #expect(spanishKorean.dominant == .spanish)
        #expect(spanishKorean.perBubble[0] == .spanish)
        #expect(spanishKorean.perBubble[1] == .spanish)

        let spanishJapaneseAllCaps = ComicLanguageDetector.detectBubbleLanguages(
            bubbles: ["FUE MEJOR QUE CONMIGO", "VAMOS A VER", "ドン"]
        )
        #expect(spanishJapaneseAllCaps.dominant == .spanish)
        #expect(spanishJapaneseAllCaps.perBubble[0] == .spanish)
        #expect(spanishJapaneseAllCaps.perBubble[1] == .spanish)

        let spanishWithEnglishSFX = ComicLanguageDetector.detectBubbleLanguages(
            bubbles: ["FUE MEJOR QUE CONMIGO", "CRASH!", "BOOM!"]
        )
        #expect(spanishWithEnglishSFX.dominant == .spanish)
        #expect(spanishWithEnglishSFX.perBubble[0] == .spanish)

        let englishWithJapaneseSFX = ComicLanguageDetector.detectBubbleLanguages(
            bubbles: ["Wait a second! What happened here?", "I don't know.", "ドン"]
        )
        #expect(englishWithJapaneseSFX.dominant == nil)
        #expect(englishWithJapaneseSFX.perBubble.isEmpty)

        let koreanWithShortLatinSFX = ComicLanguageDetector.detectBubbleLanguages(
            bubbles: ["네 비위 맞추면서 그렇게 열심히...", "DON", "야! 그런 얘기까지 왜...!"]
        )
        #expect(koreanWithShortLatinSFX.dominant == .korean)
        #expect(koreanWithShortLatinSFX.perBubble[0] == .korean)
        #expect(koreanWithShortLatinSFX.perBubble[1] == nil)
        #expect(koreanWithShortLatinSFX.perBubble[2] == .korean)
    }

    @Test("Rejects English comic pages so English comics are not translated")
    func rejectsEnglishPages() {
        let englishBubbles = ["Wait a second! What happened here?", "I don't know."]
        #expect(ComicLanguageDetector.detectPageLanguage(bubbles: englishBubbles) == nil)
        #expect(ComicLanguageDetector.detectPageLanguage(bubbles: englishBubbles, chapterLanguageHint: "es") == nil)
    }

    @Test("Rejects URLs, pure digits, and @handles as noise")
    func rejectsNoiseAndURLs() {
        #expect(ComicLanguageDetector.isNoiseOrNonTranslatable("www.example.com"))
        #expect(ComicLanguageDetector.isNoiseOrNonTranslatable("https://example.com/manga"))
        #expect(ComicLanguageDetector.isNoiseOrNonTranslatable("12345"))
        #expect(ComicLanguageDetector.isNoiseOrNonTranslatable("@scanlator"))
        #expect(ComicLanguageDetector.isNoiseOrNonTranslatable("   \n\t  "))
        #expect(!ComicLanguageDetector.isNoiseOrNonTranslatable("¡No puede ser!"))

        #expect(
            ComicLanguageDetector.detectPageLanguage(
                bubbles: ["www.example.com", "12345", "@scanlator"]
            ) == nil
        )
    }

    @Test("Filters live OCR watermarks, archaic Jamo, and stray fragments while preserving valid dialogue")
    func filtersLiveOCRArtifactsWithoutDroppingDialogue() {
        // Pirate banners & OCR typos of Newxtoon / scanlation footers
        #expect(ComicLanguageDetector.isPirateWatermark("최신화 업데이트!"))
        #expect(ComicLanguageDetector.isPirateWatermark("지금 바로 여기서 읽어보세요!"))
        #expect(ComicLanguageDetector.isPirateWatermark("《뉴역스]"))
        #expect(ComicLanguageDetector.isPirateWatermark("PRU 뉴액"))
        #expect(ComicLanguageDetector.isPirateWatermark("THANKS FOR VISITING AND READING"))
        #expect(ComicLanguageDetector.isPirateWatermark("MANGA - MANHUA - MANHWA"))

        // Inline banner/prefix stripping preserves real dialogue
        #expect(
            ComicLanguageDetector.stripInlineWatermarks(
                "최신화 업데이트! 지금 바로 여기서 읽어보세요! 이걸로 뭐 wxtoor 하려고….?!"
            ) == "이걸로 뭐 하려고….?!"
        )
        #expect(
            ComicLanguageDetector.stripInlineWatermarks(
                "다음 화에 계속 THANKS FOR VISITING AND READING MANGA - MANHUA - MANHWA"
            ) == "다음 화에 계속"
        )
        #expect(ComicLanguageDetector.stripInlineWatermarks("&ogl 삐력") == "삐력")

        // Archaic Jamo, stray single-char Latin/Katakana, and digit/symbol-glued Hangul noise
        #expect(ComicLanguageDetector.isNoiseOrNonTranslatable("ㅾㅶ"))
        #expect(ComicLanguageDetector.isNoiseOrNonTranslatable("-u."))
        #expect(ComicLanguageDetector.isNoiseOrNonTranslatable("ノ"))
        #expect(ComicLanguageDetector.isNoiseOrNonTranslatable("ス/"))
        #expect(ComicLanguageDetector.isNoiseOrNonTranslatable("4임"))
        #expect(ComicLanguageDetector.isNoiseOrNonTranslatable("4잉"))
        #expect(ComicLanguageDetector.isNoiseOrNonTranslatable("1임"))
        #expect(ComicLanguageDetector.isNoiseOrNonTranslatable("1-함을"))
        #expect(ComicLanguageDetector.isNoiseOrNonTranslatable("큠&"))

        // Artwork-backdrop stray Latin with accent or Hangul+Latin stroke noise
        let mixedPage = ComicLanguageDetector.detectBubbleLanguages(
            bubbles: ["안녕하세요", "Vovés", "큠o", "2층"],
            artworkBackdropIndices: [1, 2, 3]
        )
        #expect(mixedPage.dominant == .korean)
        #expect(mixedPage.perBubble[0] == .korean)
        #expect(mixedPage.perBubble[1] == nil)
        #expect(mixedPage.perBubble[2] == nil)
        #expect(mixedPage.perBubble[3] == .korean)

        // Valid short dialogue, counters, modern Jamo laughter, and Japanese ellipsis preserved
        #expect(!ComicLanguageDetector.isNoiseOrNonTranslatable("2층"))
        #expect(!ComicLanguageDetector.isNoiseOrNonTranslatable("9시"))
        #expect(!ComicLanguageDetector.isNoiseOrNonTranslatable("ㅋㅋㅋ"))
        #expect(!ComicLanguageDetector.isNoiseOrNonTranslatable("귀엽네ㆅ"))
        #expect(!ComicLanguageDetector.isNoiseOrNonTranslatable("つ。。。"))
        #expect(!ComicLanguageDetector.shouldSkipArtworkBackdropBubble("¡Sí!", language: .spanish))
        #expect(!ComicLanguageDetector.shouldSkipArtworkBackdropBubble("¡Basta!", language: .spanish))
    }

    @Test("Filters Webtoon Kingdom / Jjamtoon watermarks and repairs Korean/Spanish OCR stutters")
    func filtersWebtoonKingdomWatermarksAndRepairsOCRStutters() {
        #expect(ComicLanguageDetector.isPirateWatermark("가장 빠른 웹툰제공사이트 웹툰왕국토끼469 NEWTOKL/@65.COM"))
        #expect(ComicLanguageDetector.isPirateWatermark("가장 빠른 웹문제공사이트 웹툰왕국 469 NEXTOKJ99COM"))
        #expect(ComicLanguageDetector.isPirateWatermark("가장 빠른 웹문제공사이트) 웹툰왕국유토71469) NEINTOKIDOSCOM"))
        #expect(ComicLanguageDetector.isPirateWatermark("가장 빠른 웹문제공사! 웹문왕국 46 INEMTOMLJOOCOM"))
        #expect(ComicLanguageDetector.isPirateWatermark("가장 다른 웹문제공사이트 웹툰왕국 COM"))
        #expect(ComicLanguageDetector.isPirateWatermark("가장 빠른웹문제공사이트 웹툰왕국 468 HTPS://NEWTOK1468.COM"))
        #expect(ComicLanguageDetector.isPirateWatermark("가장나는 입문 공사이 웹툰왕국 468 HTTPS:JI AES.COMI"))
        #expect(ComicLanguageDetector.isPirateWatermark("7802업문제공사이트 1웹툰왕국 468 HI IPS://NEW TOKM66.COMT"))
        #expect(ComicLanguageDetector.isPirateWatermark("가장 빠른 입문제 공사이트 웹분장국뉴도 46% NEMIONITOg:COM"))
        #expect(ComicLanguageDetector.isPirateWatermark("가장마른 남은공자이트 웹분왕국뉴토] HUPS:WNENTOKI4 ‚COV"))
        #expect(ComicLanguageDetector.isPirateWatermark("가장빠라업문세공시이트, 맵분왕국토) 14681"))
        #expect(ComicLanguageDetector.isPirateWatermark("¡Lee en puestra web! submanhwa.com*"))
        #expect(ComicLanguageDetector.isPirateWatermark("Read WEBTOONS & MANHWA in English Online Free"))
        #expect(ComicLanguageDetector.isPirateWatermark("Read Webtoons and Korean Manhwa in English Online Free"))
        #expect(ComicLanguageDetector.stripInlineWatermarks("AS TOON 누나 몸이 개 꼴려서 미칠 것 같긴 했지...") == "누나 몸이 개 꼴려서 미칠 것 같긴 했지...")
        #expect(!ComicLanguageDetector.isPirateWatermark("ETOON 에서 가장 빠른 웹 내 가토 모르는 다른 팀 사람인가?"))
        #expect(ComicLanguageDetector.isPirateWatermark("짬툰"))
        #expect(ComicLanguageDetector.isPirateWatermark("MANGA18FX.COM"))

        #expect(ComicLanguageDetector.normalizeForTranslation("7, 그러는 팀장님도...", language: .korean) == "그, 그러는 팀장님도...")
        #expect(ComicLanguageDetector.normalizeForTranslation("0, 어때? 평소에 안 입어봤던 스타일이라...", language: .korean) == "어, 어때? 평소에 안 입어봤던 스타일이라...")
        #expect(ComicLanguageDetector.normalizeForTranslation("0뭐원 소리예요 갑자기!!!", language: .korean) == "뭐원 소리예요 갑자기!!!")
        #expect(ComicLanguageDetector.normalizeForTranslation("저번에 제가 분명 잘못했다7...", language: .korean) == "저번에 제가 분명 잘못했다고...")
        // Must not alter real numeric counters or currency
        #expect(ComicLanguageDetector.normalizeForTranslation("7,000원이에요", language: .korean) == "7,000원이에요")
        #expect(ComicLanguageDetector.normalizeForTranslation("0명", language: .korean) == "0명")

        // Spanish double-bang OCR repair
        #expect(ComicLanguageDetector.normalizeForTranslation("¡Isí!! ¡Correte dentro de mí!", language: .spanish) == "¡Sí!! ¡Correte dentro de mí!")
    }

    @Test("Maps chapter language identifiers and identifies English chapters")
    func mapsChapterLanguagesAndDetectsEnglish() {
        #expect(ComicSourceLanguage.from(chapterLanguage: "ko") == .korean)
        #expect(ComicSourceLanguage.from(chapterLanguage: "ko-KR") == .korean)
        #expect(ComicSourceLanguage.from(chapterLanguage: "Korean") == .korean)
        #expect(ComicSourceLanguage.from(chapterLanguage: "ja") == .japanese)
        #expect(ComicSourceLanguage.from(chapterLanguage: "jp") == .japanese)
        #expect(ComicSourceLanguage.from(chapterLanguage: "ja-JP") == .japanese)
        #expect(ComicSourceLanguage.from(chapterLanguage: "zh-Hant") == .chineseTraditional)
        #expect(ComicSourceLanguage.from(chapterLanguage: "zh_TW") == .chineseTraditional)
        #expect(ComicSourceLanguage.from(chapterLanguage: "zh-HK") == .chineseTraditional)
        #expect(ComicSourceLanguage.from(chapterLanguage: "zh") == .chineseSimplified)
        #expect(ComicSourceLanguage.from(chapterLanguage: "zh-Hans") == .chineseSimplified)
        #expect(ComicSourceLanguage.from(chapterLanguage: "zh_CN") == .chineseSimplified)
        #expect(ComicSourceLanguage.from(chapterLanguage: "es") == .spanish)
        #expect(ComicSourceLanguage.from(chapterLanguage: "es-419") == .spanish)
        #expect(ComicSourceLanguage.from(chapterLanguage: "Spanish") == .spanish)
        #expect(ComicSourceLanguage.from(chapterLanguage: "en") == nil)
        #expect(ComicSourceLanguage.from(chapterLanguage: "en-US") == nil)
        #expect(ComicSourceLanguage.from(chapterLanguage: " ") == nil)
        #expect(ComicSourceLanguage.from(chapterLanguage: nil) == nil)

        #expect(ComicSourceLanguage.isEnglishChapter("en"))
        #expect(ComicSourceLanguage.isEnglishChapter("en-US"))
        #expect(ComicSourceLanguage.isEnglishChapter("en_GB"))
        #expect(ComicSourceLanguage.isEnglishChapter("eng"))
        #expect(ComicSourceLanguage.isEnglishChapter("English"))
        #expect(!ComicSourceLanguage.isEnglishChapter("es"))
        #expect(!ComicSourceLanguage.isEnglishChapter("ko"))
        #expect(!ComicSourceLanguage.isEnglishChapter("ja"))
        #expect(!ComicSourceLanguage.isEnglishChapter("zh"))
        #expect(!ComicSourceLanguage.isEnglishChapter(""))
        #expect(!ComicSourceLanguage.isEnglishChapter(nil))
    }

    @Test("Evaluates TranslationSettings.isTranslationActive with skipEnglishChapters and sessionOverride")
    func translationSettingsSkipEnglishBehavior() {
        let settings = TranslationSettings()
        let enableKey = settings.enable.key
        let skipKey = settings.skipEnglishChapters.key
        let previousEnable = UserDefaults.standard.object(forKey: enableKey)
        let previousSkip = UserDefaults.standard.object(forKey: skipKey)
        defer {
            if let previousEnable {
                UserDefaults.standard.set(previousEnable, forKey: enableKey)
            } else {
                UserDefaults.standard.removeObject(forKey: enableKey)
            }
            if let previousSkip {
                UserDefaults.standard.set(previousSkip, forKey: skipKey)
            } else {
                UserDefaults.standard.removeObject(forKey: skipKey)
            }
        }

        settings.enable.set(false)
        settings.skipEnglishChapters.set(true)
        #expect(!settings.isTranslationActive(forLanguage: "ko", sessionOverride: nil))
        #expect(!settings.isTranslationActive(forLanguage: "en", sessionOverride: nil))
        #expect(settings.isTranslationActive(forLanguage: "en", sessionOverride: true))

        settings.enable.set(true)
        settings.skipEnglishChapters.set(false)
        #expect(settings.isTranslationActive(forLanguage: "en", sessionOverride: nil))
        #expect(settings.isTranslationActive(forLanguage: "es", sessionOverride: nil))

        settings.skipEnglishChapters.set(true)
        #expect(!settings.isTranslationActive(forLanguage: "en", sessionOverride: nil))
        #expect(!settings.isTranslationActive(forLanguage: "en-US", sessionOverride: nil))
        #expect(!settings.isTranslationActive(forLanguage: "English", sessionOverride: nil))
        #expect(settings.isTranslationActive(forLanguage: "es", sessionOverride: nil))
        #expect(settings.isTranslationActive(forLanguage: "ko", sessionOverride: nil))
        #expect(settings.isTranslationActive(forLanguage: nil, sessionOverride: nil))
        #expect(settings.isTranslationActive(forLanguage: "en", sessionOverride: true))
        #expect(!settings.isTranslationActive(forLanguage: "es", sessionOverride: false))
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

    @Test("Clusters vertical Japanese manga columns right-to-left then top-to-bottom without spaces")
    func clusterAllLinesVerticalJapaneseManga() throws {
        let imageSize = CGSize(width: 800, height: 1200)
        let rightColumnTop = OCRLineObservation(
            text: "どう",
            normalizedRect: NormalizedRect(x: 0.65, y: 0.2, width: 0.05, height: 0.08),
            confidence: 0.96
        )
        let rightColumnBottom = OCRLineObservation(
            text: "した",
            normalizedRect: NormalizedRect(x: 0.652, y: 0.295, width: 0.048, height: 0.08),
            confidence: 0.95
        )
        let leftColumn = OCRLineObservation(
            text: "の？",
            normalizedRect: NormalizedRect(x: 0.57, y: 0.22, width: 0.05, height: 0.09),
            confidence: 0.94
        )

        let bubbles = ComicBubbleClusterer.clusterAllLines(
            [leftColumn, rightColumnBottom, rightColumnTop],
            imageSize: imageSize,
            readingRightToLeft: true
        )
        #expect(bubbles.count == 1)

        let bubble = try #require(bubbles.first)
        #expect(bubble.text == "どうしたの？")
        #expect(abs(bubble.rect.x - 0.57) < 0.0001)
        #expect(abs(bubble.rect.y - 0.2) < 0.0001)
        #expect(abs(bubble.rect.width - 0.13) < 0.0001)
        #expect(abs(bubble.rect.height - 0.175) < 0.0001)
    }

    @Test("Clusters multi-line Spanish bubble and joins lines with spaces")
    func clusterAllLinesMultilineSpanishWithSpace() throws {
        let imageSize = CGSize(width: 800, height: 1200)
        let line1 = OCRLineObservation(
            text: "fue mejor",
            normalizedRect: NormalizedRect(x: 0.2, y: 0.2, width: 0.3, height: 0.03),
            confidence: 0.96
        )
        let line2 = OCRLineObservation(
            text: "que conmigo",
            normalizedRect: NormalizedRect(x: 0.21, y: 0.24, width: 0.32, height: 0.03),
            confidence: 0.95
        )

        let bubbles = ComicBubbleClusterer.clusterAllLines([line2, line1], imageSize: imageSize)
        #expect(bubbles.count == 1)

        let bubble = try #require(bubbles.first)
        #expect(bubble.text == "fue mejor que conmigo")
        #expect(abs(bubble.rect.x - 0.2) < 0.0001)
        #expect(abs(bubble.rect.y - 0.2) < 0.0001)
        #expect(abs(bubble.rect.width - 0.33) < 0.0001)
        #expect(abs(bubble.rect.height - 0.07) < 0.0001)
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

    @Test("makeCacheKey defaults to v6 auto-detected source language")
    func cacheKeyDefaultsToAutoV6() {
        let defaultKey = ComicTranslationCache.makeCacheKey(
            pageIdentifier: "series/ch1/p1",
            engineId: "mock-engine"
        )
        let explicitAutoKey = ComicTranslationCache.makeCacheKey(
            pageIdentifier: "series/ch1/p1",
            engineId: "mock-engine",
            sourceLanguage: "auto",
            targetLanguage: "en"
        )
        let explicitKoreanKey = ComicTranslationCache.makeCacheKey(
            pageIdentifier: "series/ch1/p1",
            engineId: "mock-engine",
            sourceLanguage: "ko"
        )
        let expectedV6Digest = SHA256.hash(data: Data("v6|auto|en|mock-engine|series/ch1/p1".utf8))
            .map { String(format: "%02x", $0) }
            .joined()

        #expect(defaultKey == explicitAutoKey)
        #expect(defaultKey == expectedV6Digest)
        #expect(defaultKey != explicitKoreanKey)
    }
}

@available(iOS 18.0, *)
private struct MockTranslationEngine: ComicTranslationEngine {
    actor Recorder {
        private(set) var callCount = 0
        private(set) var batches: [[String]] = []
        private(set) var sourceLanguages: [Locale.Language] = []
        private(set) var targetLanguages: [Locale.Language] = []

        func record(
            _ texts: [String],
            sourceLanguage: Locale.Language,
            targetLanguage: Locale.Language
        ) {
            callCount += 1
            batches.append(texts)
            sourceLanguages.append(sourceLanguage)
            targetLanguages.append(targetLanguage)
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
        await recorder.record(
            bubbles.map(\.text),
            sourceLanguage: sourceLanguage,
            targetLanguage: targetLanguage
        )
        return try await handler(bubbles)
    }
}

@Suite struct ComicTranslationServiceTests {
    private func makeTextPageImage(
        text: String,
        size: CGSize = CGSize(width: 600, height: 300),
        fontSize: CGFloat = 64,
        origin: CGPoint = CGPoint(x: 100, y: 110)
    ) -> UIImage {
        let format = UIGraphicsImageRendererFormat()
        format.scale = 1
        format.opaque = true
        let renderer = UIGraphicsImageRenderer(size: size, format: format)
        return renderer.image { rendererContext in
            UIColor.white.setFill()
            rendererContext.fill(CGRect(origin: .zero, size: size))
            let attributes: [NSAttributedString.Key: Any] = [
                .font: UIFont.systemFont(ofSize: fontSize, weight: .bold),
                .foregroundColor: UIColor.black
            ]
            NSString(string: text).draw(at: origin, withAttributes: attributes)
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
            engineId: primary.id,
            sourceLanguage: "auto"
        )
        #expect(expectedKey == manualKey)

        let image = makeTextPageImage(text: "안녕하세요")
        let result = try await service.translatePage(image: image, context: context, mode: .automatic)

        #expect(result.cacheKey == expectedKey)
        #expect(result.engineId == primary.id)
        #expect(result.sourceLanguage == "ko")
        #expect(result.targetLanguage == "en")
        #expect(!result.bubbles.isEmpty)
        let hasExpectedPrimaryTranslation = result.bubbles.contains {
            $0.originalText.contains("안녕하세요") && $0.translatedText == "Primary: \($0.originalText)"
        }
        #expect(hasExpectedPrimaryTranslation)
        #expect(await primary.recorder.callCount == 1)
        #expect(await primary.recorder.sourceLanguages.first?.languageCode?.identifier == "ko")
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
        let image = makeTextPageImage(text: "안녕하세요")
        let result = try await service.translatePage(image: image, context: context, mode: .automatic)

        #expect(result.cacheKey == expectedKey)
        #expect(result.engineId == fallback.id)
        #expect(result.sourceLanguage == "ko")
        #expect(result.targetLanguage == "en")
        #expect(!result.bubbles.isEmpty)
        #expect(result.bubbles.allSatisfy { $0.translatedText == "Fallback: \($0.originalText)" })
        #expect(result.bubbles.contains { $0.originalText.contains("안녕하세요") })
        #expect(await primary.recorder.callCount == 1)
        #expect(await primary.recorder.sourceLanguages.first?.languageCode?.identifier == "ko")
        #expect(await fallback.recorder.callCount == 1)
        #expect(await fallback.recorder.sourceLanguages.first?.languageCode?.identifier == "ko")
        #expect(await cache.result(forKey: expectedKey) == result)

        let cachedHit = try await service.translatePage(image: image, context: context, mode: .automatic)
        #expect(cachedHit == result)
        #expect(await primary.recorder.callCount == 1)
        #expect(await fallback.recorder.callCount == 1)
    }

    @Test("Auto-detects Spanish comic page end-to-end and passes es sourceLanguage to engine")
    func translatesSpanishPageEndToEnd() async throws {
        let tempDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("ComicTranslationServiceSpanish-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: tempDir) }

        let cache = ComicTranslationCache(directoryURL: tempDir)
        let primary = MockTranslationEngine(id: "mock-primary", displayName: "Mock Primary") { bubbles in
            bubbles.map { "Translated: \($0.text)" }
        }
        let service = ComicTranslationService(cache: cache) { _ in
            (primary, nil)
        }

        let context = PageTranslationContext(pageIdentifier: "comic/es/ch1/page-1")
        let expectedKey = service.cacheKey(for: context.pageIdentifier, mode: .automatic)
        let image = makeTextPageImage(
            text: "fue mejor que conmigo",
            size: CGSize(width: 1000, height: 300),
            fontSize: 48,
            origin: CGPoint(x: 80, y: 110)
        )
        let result = try await service.translatePage(image: image, context: context, mode: .automatic)

        #expect(result.cacheKey == expectedKey)
        #expect(result.engineId == primary.id)
        #expect(result.sourceLanguage == "es")
        #expect(result.targetLanguage == "en")
        #expect(!result.bubbles.isEmpty)
        let hasSpanishTranslation = result.bubbles.contains {
            $0.originalText.lowercased().contains("fue mejor que conmigo")
                && $0.translatedText == "Translated: \($0.originalText)"
        }
        #expect(hasSpanishTranslation)

        let recordedSourceLanguages = await primary.recorder.sourceLanguages
        #expect(recordedSourceLanguages.count == 1)
        #expect(recordedSourceLanguages.first?.languageCode?.identifier == "es")
        #expect(await cache.result(forKey: expectedKey) == result)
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
        #expect(await failingPrimary.recorder.sourceLanguages.first?.languageCode?.identifier == "ko")
        #expect(await succeedingFallback.recorder.sourceLanguages.first?.languageCode?.identifier == "ko")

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

private func makeTranslationBitmapImage(
    width: Int = 200,
    height: Int = 200,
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

private func makeTranslationTextPageImage(
    text: String,
    size: CGSize = CGSize(width: 900, height: 300),
    fontSize: CGFloat = 46,
    origin: CGPoint = CGPoint(x: 80, y: 110)
) -> UIImage {
    let format = UIGraphicsImageRendererFormat()
    format.scale = 1
    format.opaque = true
    let renderer = UIGraphicsImageRenderer(size: size, format: format)
    return renderer.image { rendererContext in
        UIColor.white.setFill()
        rendererContext.fill(CGRect(origin: .zero, size: size))
        let attributes: [NSAttributedString.Key: Any] = [
            .font: UIFont.systemFont(ofSize: fontSize, weight: .bold),
            .foregroundColor: UIColor.black
        ]
        NSString(string: text).draw(at: origin, withAttributes: attributes)
    }
}

@Suite struct OCRCleanupLanguageLockAndLocalLLMTests {

    @Test("Cleans Spanish hyphenated line wraps, spacing artifacts, and all-caps lettering")
    func spanishCleanupAndSentenceCasing() {
        #expect(
            ComicLanguageDetector.normalizeBubbleText("INCRE-\nÍBLE", usesSpaces: true) == "INCREÍBLE"
        )
        #expect(
            ComicLanguageDetector.normalizeBubbleText("CON-\n MIGO", usesSpaces: true) == "CONMIGO"
        )
        #expect(
            ComicLanguageDetector.normalizeBubbleText("ex-novio", usesSpaces: true) == "ex-novio"
        )
        #expect(
            ComicLanguageDetector.normalizeBubbleText("¿ QUÉ ? . . .", usesSpaces: true) == "¿QUÉ?..."
        )
        #expect(
            ComicLanguageDetector.normalizeBubbleText("¡ HOLA !", usesSpaces: true) == "¡HOLA!"
        )

        let upper = "¡FUE MEJOR QUE CONMIGO!"
        #expect(
            ComicLanguageDetector.normalizeForTranslation(upper, language: .spanish)
                == "¡Fue mejor que conmigo!"
        )

        let mixed = "Fue mejor que conmigo en Madrid."
        #expect(
            ComicLanguageDetector.normalizeForTranslation(mixed, language: .spanish) == mixed
        )

        #expect(
            ComicLanguageDetector.normalizeForTranslation("안녕하세요", language: .korean) == "안녕하세요"
        )

        #expect(
            ComicLanguageDetector.normalizeForTranslation("Sl...", language: .spanish) == "Sí..."
        )
        #expect(
            ComicLanguageDetector.normalizeForTranslation("Eque tal?", language: .spanish) == "¿Qué tal?"
        )
        #expect(
            ComicLanguageDetector.normalizeForTranslation("Ino puede ser!", language: .spanish) == "¡No puede ser!"
        )
        #expect(
            ComicLanguageDetector.normalizeForTranslation("Incluso así", language: .spanish) == "Incluso así"
        )
        #expect(
            ComicLanguageDetector.normalizeForTranslation("Increíble", language: .spanish) == "Increíble"
        )
    }

    @Test("Strips inline pirate watermarks, drops pure watermarks, and filters English artwork-backdrop signs")
    func watermarkStrippingAndArtworkBackdropFiltering() {
        #expect(ComicLanguageDetector.isPirateWatermark("NOO. (뉴엑스톤)"))
        #expect(ComicLanguageDetector.isPirateWatermark("NEWXTOON4.COM"))
        #expect(ComicLanguageDetector.isPirateWatermark("Toon"))
        #expect(ComicLanguageDetector.isPirateWatermark("ITOON 뉴엑스"))
        #expect(!ComicLanguageDetector.isPirateWatermark("Cartoon network"))
        #expect(!ComicLanguageDetector.isPirateWatermark("¡No puede ser!"))

        let merged = "QUÉ LINDO ES ESTE TOAN 뉴욕스토 TIPO DE RUTINA..."
        #expect(!ComicLanguageDetector.isPirateWatermark(merged))
        #expect(
            ComicLanguageDetector.stripInlineWatermarks(merged)
                == "QUÉ LINDO ES ESTE TIPO DE RUTINA..."
        )

        let pageBubbles = [
            "Bueno, a mí no me importa.",
            "Pensaste bien.",
            "A toosoom place",
            "COFFEE #ESPRESSO snow looses PREMIUM COFFEE DESSERT",
            "Waxinu — salon —",
            "Future",
            "Future®",
            "00 o",
            "¡Lealtad! ¡Bienvenidos al centro de entrenamiento del ejército!"
        ]
        let artworkIndices: Set<Int> = [2, 3, 4, 5, 6, 7, 8]
        let detection = ComicLanguageDetector.detectBubbleLanguages(
            bubbles: pageBubbles,
            artworkBackdropIndices: artworkIndices
        )
        #expect(detection.dominant == .spanish)
        #expect(detection.perBubble[0] == .spanish)
        #expect(detection.perBubble[1] == .spanish)
        #expect(detection.perBubble[2] == nil)
        #expect(detection.perBubble[3] == nil)
        #expect(detection.perBubble[4] == nil)
        #expect(detection.perBubble[5] == nil)
        #expect(detection.perBubble[6] == nil)
        #expect(detection.perBubble[7] == nil)
        #expect(detection.perBubble[8] == .spanish)
    }

    @Test("Keeps separate speech bubbles divided by dark border apart while merging inside single bubble")
    func borderAwareBubbleSeparation() throws {
        let cgImage = try makeTranslationBitmapImage(width: 200, height: 200) { context in
            // White background representing bright bubble interiors.
            context.setFillColor(red: 1, green: 1, blue: 1, alpha: 1)
            context.fill(CGRect(x: 0, y: 0, width: 200, height: 200))
            // Draw a dark horizontal bubble border across CG y = 96..104 (top-left y ~ 96..104).
            context.setFillColor(red: 0.05, green: 0.05, blue: 0.05, alpha: 1)
            context.fill(CGRect(x: 10, y: 96, width: 180, height: 8))
        }

        let topBubbleLine1 = OCRLineObservation(
            text: "Primera línea",
            normalizedRect: NormalizedRect(x: 0.2, y: 0.25, width: 0.6, height: 0.08),
            confidence: 0.96
        )
        let topBubbleLine2 = OCRLineObservation(
            text: "segunda línea",
            normalizedRect: NormalizedRect(x: 0.2, y: 0.36, width: 0.6, height: 0.08),
            confidence: 0.95
        )
        let bottomBubbleLine = OCRLineObservation(
            text: "Otro globo",
            normalizedRect: NormalizedRect(x: 0.2, y: 0.56, width: 0.6, height: 0.08),
            confidence: 0.96
        )

        let clustered = ComicBubbleClusterer.clusterAllLines(
            [topBubbleLine1, topBubbleLine2, bottomBubbleLine],
            imageSize: CGSize(width: 200, height: 200),
            readingRightToLeft: false,
            image: cgImage
        )
        #expect(clustered.count == 2)
        #expect(clustered.first?.text == "Primera línea segunda línea")
        #expect(clustered.last?.text == "Otro globo")
    }

    @Test("Chapter language lock waits for confident dialogue, helps short follow-up bubbles, and honors overrides")
    func chapterLanguageLockLifecycle() async {
        let lock = ComicChapterLanguageLock(maxEntries: 4)
        let chapterKey = "src|es-ch-1"

        let lowEvidence = [
            OCRTextBubble(
                id: 0,
                text: "MIRA",
                normalizedRect: NormalizedRect(x: 0.1, y: 0.1, width: 0.2, height: 0.1),
                backgroundColor: .white,
                textColor: .black,
                isArtworkBackdrop: false,
                sourceLanguage: .spanish
            )
        ]
        await lock.recordDetection(chapterKey: chapterKey, detectedLanguage: .spanish, bubbles: lowEvidence)
        #expect(await lock.lockedLanguage(for: chapterKey) == nil)

        let confidentDialogue = [
            OCRTextBubble(
                id: 0,
                text: "¡Fue mejor que conmigo!",
                normalizedRect: NormalizedRect(x: 0.1, y: 0.1, width: 0.5, height: 0.1),
                backgroundColor: .white,
                textColor: .black,
                isArtworkBackdrop: false,
                sourceLanguage: .spanish
            )
        ]
        await lock.recordDetection(chapterKey: chapterKey, detectedLanguage: .spanish, bubbles: confidentDialogue)
        #expect(await lock.lockedLanguage(for: chapterKey) == .spanish)

        let hint = await lock.effectiveLanguageHint(for: chapterKey, explicitChapterLanguage: nil)
        #expect(hint == "es")

        let shortPageDetection = ComicLanguageDetector.detectBubbleLanguages(
            bubbles: ["MIRA", "BIEN"],
            chapterLanguageHint: hint
        )
        #expect(shortPageDetection.dominant == .spanish)
        #expect(shortPageDetection.perBubble.count == 2)

        await lock.setUserOverride(.korean, for: chapterKey)
        #expect(await lock.hasOverride(for: chapterKey))
        #expect(await lock.userOverride(for: chapterKey) == .korean)
        #expect(await lock.effectiveLanguageHint(for: chapterKey, explicitChapterLanguage: "es") == "ko")

        await lock.clear(chapterKey: chapterKey)
        #expect(await lock.lockedLanguage(for: chapterKey) == nil)
        #expect(await lock.userOverride(for: chapterKey) == nil)
    }

    @Test("LlamaCPPTranslationEngine strips think tags and parses numbered or JSON batch outputs")
    func llamaEngineResponseParsing() {
        let tagged = """
        <think>
        Thinking about nuance...
        </think>
        "1. Wait a second!"
        2. Don't look back.
        [|endofturn|]
        """
        let stripped = LlamaCPPTranslationEngine.stripReasoningTags(tagged)
        #expect(!stripped.contains("Thinking about nuance"))
        #expect(!stripped.contains("[|endofturn|]"))

        let numbered = """
        <think>reasoning</think>
        1. Wait a second!
        2) Don't look back.
        [3] Let's go!
        """
        let parsedNumbered = LlamaCPPTranslationEngine.parseBatchResponse(numbered, expectedCount: 3)
        #expect(parsedNumbered == ["Wait a second!", "Don't look back.", "Let's go!"])

        let json = """
        <think>drafting</think>
        ["First line", "Second line"]
        """
        #expect(LlamaCPPTranslationEngine.parseBatchResponse(json, expectedCount: 2) == ["First line", "Second line"])
        #expect(LlamaCPPTranslationEngine.parseBatchResponse("1. Only one line", expectedCount: 2) == nil)

        let hyMTStopToken = "<\u{FF5C}hy_place\u{2581}holder\u{2581}no\u{2581}2\u{FF5C}>"
        let strippedHyMT = LlamaCPPTranslationEngine.stripReasoningTags("Wait a second!\(hyMTStopToken)")
        #expect(strippedHyMT == "Wait a second!")
        #expect(LocalLLMModel.hyMT2_1_8B_Q4.chatFormat == .hyMT2)
    }

    @Test("LlamaCPPTranslationEngine validates untranslated scripts and embeds language names in prompts")
    func llamaEngineValidationAndPrompting() {
        let englishTarget = Locale.Language(identifier: "en")
        #expect(
            LlamaCPPTranslationEngine.containsUntranslatedSourceScript(
                "100점으로 10억을 받아야 해.",
                sourceLanguage: .korean,
                targetLanguage: englishTarget
            )
        )
        #expect(
            LlamaCPPTranslationEngine.containsUntranslatedSourceScript(
                "どうしたの？",
                sourceLanguage: .japanese,
                targetLanguage: englishTarget
            )
        )
        #expect(
            LlamaCPPTranslationEngine.containsUntranslatedSourceScript(
                "你好世界",
                sourceLanguage: .chineseSimplified,
                targetLanguage: englishTarget
            )
        )
        #expect(
            !LlamaCPPTranslationEngine.containsUntranslatedSourceScript(
                "You need 100 points to get a billion won.",
                sourceLanguage: .korean,
                targetLanguage: englishTarget
            )
        )
        #expect(
            !LlamaCPPTranslationEngine.containsUntranslatedSourceScript(
                "¡No puede ser!",
                sourceLanguage: .spanish,
                targetLanguage: englishTarget
            )
        )
        #expect(
            LlamaCPPTranslationEngine.isUntranslatedOutput(
                "¿Por qué?",
                originalText: "¿Por qué?",
                sourceLanguage: .spanish,
                targetLanguage: englishTarget
            )
        )
        #expect(
            LlamaCPPTranslationEngine.isUntranslatedOutput(
                "No me importa nada",
                originalText: "No me importa nada",
                sourceLanguage: .spanish,
                targetLanguage: englishTarget
            )
        )
        #expect(
            !LlamaCPPTranslationEngine.isUntranslatedOutput(
                "I don't care.",
                originalText: "No me importa nada",
                sourceLanguage: .spanish,
                targetLanguage: englishTarget
            )
        )
        #expect(
            !LlamaCPPTranslationEngine.isUntranslatedOutput(
                "Lee Minho",
                originalText: "Lee minho...",
                sourceLanguage: .spanish,
                targetLanguage: englishTarget
            )
        )
        #expect(
            !LlamaCPPTranslationEngine.isUntranslatedOutput(
                "café",
                originalText: "café",
                sourceLanguage: .spanish,
                targetLanguage: englishTarget
            )
        )

        let bubble1 = OCRTextBubble(
            id: 0,
            text: "100점 만들어야 10억을 주니까.",
            normalizedRect: NormalizedRect(x: 0.1, y: 0.1, width: 0.3, height: 0.1),
            backgroundColor: .white,
            textColor: .black,
            isArtworkBackdrop: false
        )
        let bubble2 = OCRTextBubble(
            id: 1,
            text: "야! 그런 얘기까지 왜...!",
            normalizedRect: NormalizedRect(x: 0.1, y: 0.3, width: 0.3, height: 0.1),
            backgroundColor: .white,
            textColor: .black,
            isArtworkBackdrop: false
        )

        let batchPrompt = LlamaCPPTranslationEngine.buildBatchPrompt(
            bubbles: [bubble1, bubble2],
            previousLines: ["Earlier line"],
            sourceLanguage: .korean,
            targetLanguage: englishTarget
        )
        #expect(batchPrompt.contains("Korean"))
        #expect(batchPrompt.contains("English"))

        let singlePrompt = LlamaCPPTranslationEngine.buildSinglePrompt(
            bubble: bubble1,
            previousLines: ["Earlier line"],
            sourceLanguage: .korean,
            targetLanguage: englishTarget
        )
        #expect(singlePrompt.contains("Korean"))
        #expect(singlePrompt.contains("English"))
    }

    @Test("Configures Gemma 4 E4B Aidoku v7.1 (Q5 default, Q4 option) with rich prompts and no Pass-2 polish")
    func gemma4AidokuV71LocalModelIntegration() {
        let q5 = LocalLLMModel.gemma4_E4B_Aidoku_v7_1_Q5
        let q4 = LocalLLMModel.gemma4_E4B_Aidoku_v7_1_Q4
        #expect(LocalLLMModel.allCases.first == q5)
        #expect(LocalLLMModel.allCases.contains(q4))
        #expect(TranslationSettings().localModel.defaultValue == q5)
        #expect(q5.displayName == "Gemma 4 E4B Aidoku v7.1 (Q5)")
        #expect(q4.displayName == "Gemma 4 E4B Aidoku v7.1 (Q4)")
        #expect(q5.chatFormat == .gemma4)
        #expect(q4.chatFormat == .gemma4)
        #expect(q5.filename == "Gemma4-E4B-Aidoku-v7.1-Q5_K_M.gguf")
        #expect(q4.filename == "Gemma4-E4B-Aidoku-v7.1-Q4_K_M.gguf")
        #expect(q5.approximateBytes == 5_723_992_992)
        #expect(q4.approximateBytes == 5_302_268_832)
        #expect(q5.engineId == "local-gguf-gemma4-e4b-aidoku-v7.1-q5")
        #expect(q4.engineId == "local-gguf-gemma4-e4b-aidoku-v7.1-q4")
        #expect(q5.usesRichV6Prompts)
        #expect(q4.usesRichV6Prompts)
        #expect(!q5.supportsScenePolish)
        #expect(!q4.supportsScenePolish)
        #expect(
            LocalLLMModel.resolvedDownloadURL(
                for: q5,
                serverBaseURL: " 192.168.50.77:11436/ "
            ).absoluteString == "http://192.168.50.77:11436/Gemma4-E4B-Aidoku-v7.1-Q5_K_M.gguf"
        )
        #expect(
            LocalLLMModel.resolvedDownloadURL(
                for: q4,
                serverBaseURL: " 192.168.50.77:11436/ "
            ).absoluteString == "http://192.168.50.77:11436/Gemma4-E4B-Aidoku-v7.1-Q4_K_M.gguf"
        )
    }

    @Test("Keeps Gemma 4 E4B & E2B Aidoku v6.2 local models available with Gemma 4 formatting")
    func gemma4AidokuV62LocalModelIntegration() {
        let e4b = LocalLLMModel.gemma4_E4B_Aidoku_v6_2_Q4
        let e2b = LocalLLMModel.gemma4_E2B_Aidoku_v6_2_Q4
        #expect(LocalLLMModel.allCases.contains(e4b))
        #expect(LocalLLMModel.allCases.contains(e2b))
        #expect(e4b.displayName == "Gemma 4 E4B Aidoku v6.2 (Q4)")
        #expect(e2b.displayName == "Gemma 4 E2B Aidoku v6.2 (Q4)")
        #expect(e4b.chatFormat == .gemma4)
        #expect(e2b.chatFormat == .gemma4)
        #expect(e4b.filename == "Gemma4-E4B-Aidoku-v6.2-Q4_K_M.gguf")
        #expect(e2b.filename == "Gemma4-E2B-Aidoku-v6.2-Q4_K_M.gguf")
        #expect(e4b.approximateBytes == 5_302_268_832)
        #expect(e2b.approximateBytes == 3_416_114_496)
        #expect(e4b.engineId == "local-gguf-gemma4-e4b-aidoku-v6.2-q4")
        #expect(e2b.engineId == "local-gguf-gemma4-e2b-aidoku-v6.2-q4")
        #expect(!e4b.usesRichV6Prompts)
        #expect(!e2b.usesRichV6Prompts)
        #expect(
            LocalLLMModel.resolvedDownloadURL(
                for: e4b,
                serverBaseURL: " 192.168.50.77:11436/ "
            ).absoluteString == "http://192.168.50.77:11436/Gemma4-E4B-Aidoku-v6.2-Q4_K_M.gguf"
        )
        #expect(
            LocalLLMModel.resolvedDownloadURL(
                for: e2b,
                serverBaseURL: " 192.168.50.77:11436/ "
            ).absoluteString == "http://192.168.50.77:11436/Gemma4-E2B-Aidoku-v6.2-Q4_K_M.gguf"
        )
    }

    @Test("Configures Gemma 4 E4B & E2B Aidoku v5 local models with Gemma 4 chat formatting and stop stripping")
    func gemma4AidokuV5LocalModelIntegration() {
        let e4b = LocalLLMModel.gemma4_E4B_Aidoku_v5_IQ4
        let e2b = LocalLLMModel.gemma4_E2B_Aidoku_v5_Q4
        #expect(LocalLLMModel.allCases.contains(e4b))
        #expect(LocalLLMModel.allCases.contains(e2b))

        #expect(e4b.chatFormat == .gemma4)
        #expect(e4b.filename == "Gemma4-E4B-Aidoku-v5-IQ4_XS.gguf")
        #expect(e4b.approximateBytes == 5_057_873_504)
        #expect(e4b.engineId == "local-gguf-gemma4-e4b-aidoku-v5-iq4")
        #expect(
            LocalLLMModel.resolvedDownloadURL(
                for: e4b,
                serverBaseURL: " 192.168.50.77:11436/ "
            ).absoluteString == "http://192.168.50.77:11436/Gemma4-E4B-Aidoku-v5-IQ4_XS.gguf"
        )

        #expect(e2b.chatFormat == .gemma4)
        #expect(e2b.filename == "Gemma4-E2B-Aidoku-v5-Q4_K_M.gguf")
        #expect(e2b.approximateBytes == 3_416_124_992)
        #expect(e2b.engineId == "local-gguf-gemma4-e2b-aidoku-v5-q4")
        #expect(
            LocalLLMModel.resolvedDownloadURL(
                for: e2b,
                serverBaseURL: " 192.168.50.77:11436/ "
            ).absoluteString == "http://192.168.50.77:11436/Gemma4-E2B-Aidoku-v5-Q4_K_M.gguf"
        )

        let formattedWithSystem = LlamaCPPRuntime.formatChatPrompt(
            chatFormat: .gemma4,
            systemPrompt: "SYS",
            userPrompt: "USR"
        )
        #expect(
            formattedWithSystem == "<|turn>system\nSYS<turn|>\n"
                + "<|turn>user\nUSR<turn|>\n"
                + "<|turn>model\n"
        )

        let formattedWithoutSystem = LlamaCPPRuntime.formatChatPrompt(
            chatFormat: .gemma4,
            systemPrompt: "",
            userPrompt: "USR"
        )
        #expect(
            formattedWithoutSystem == "<|turn>user\nUSR<turn|>\n"
                + "<|turn>model\n"
        )

        #expect(
            LlamaCPPTranslationEngine.stripReasoningTags("<|channel>thought\nplanning<channel|>Hello!<turn|>") == "Hello!"
        )
    }

    @Test("Preserves Qwen3.5 4B Aidoku v4 local model metadata and LAN URL resolution")
    func qwen35AidokuV4LocalModelIntegration() {
        let qwen35 = LocalLLMModel.qwen35_4B_Aidoku_v4_Q4
        #expect(LocalLLMModel.allCases.contains(qwen35))
        #expect(qwen35.chatFormat == .qwen3)
        #expect(qwen35.filename == "Qwen3.5-4B-Aidoku-v4-Q4_K_M.gguf")
        #expect(qwen35.approximateBytes == 2_741_241_664)
        #expect(qwen35.engineId == "local-gguf-qwen35-4b-aidoku-v4-q4")
        #expect(
            LocalLLMModel.resolvedDownloadURL(
                for: qwen35,
                serverBaseURL: " 192.168.50.77:11436/ "
            ).absoluteString == "http://192.168.50.77:11436/Qwen3.5-4B-Aidoku-v4-Q4_K_M.gguf"
        )
    }

    @Test("Preserves Qwen3.5 4B Aidoku v3 local model metadata and LAN URL resolution")
    func qwen35AidokuV3LocalModelIntegration() {
        let qwen35 = LocalLLMModel.qwen35_4B_Aidoku_v3_Q4
        #expect(LocalLLMModel.allCases.contains(qwen35))
        #expect(qwen35.chatFormat == .qwen3)
        #expect(qwen35.filename == "Qwen3.5-4B-Aidoku-v3-Q4_K_M.gguf")
        #expect(qwen35.approximateBytes == 2_741_241_664)
        #expect(qwen35.engineId == "local-gguf-qwen35-4b-aidoku-v3-q4")
        #expect(
            LocalLLMModel.resolvedDownloadURL(
                for: qwen35,
                serverBaseURL: " 192.168.50.77:11436/ "
            ).absoluteString == "http://192.168.50.77:11436/Qwen3.5-4B-Aidoku-v3-Q4_K_M.gguf"
        )
    }

    @Test("Configures Qwen3 4B Aidoku v2 local model metadata, LAN URL resolution, and ChatML formatting")
    func qwen3AidokuV2LocalModelIntegration() {
        let qwen = LocalLLMModel.qwen3_4B_Aidoku_v2_Q4
        #expect(LocalLLMModel.allCases.contains(qwen))
        #expect(qwen.chatFormat == .qwen3)
        #expect(qwen.filename == "Qwen3-4B-Aidoku-v2-Q4_K_M.gguf")
        #expect(qwen.engineId == "local-gguf-qwen3-4b-aidoku-v2-q4")

        #expect(
            LocalLLMModel.resolvedDownloadURL(
                for: qwen,
                serverBaseURL: " 192.168.50.77:11436/ "
            ).absoluteString == "http://192.168.50.77:11436/Qwen3-4B-Aidoku-v2-Q4_K_M.gguf"
        )
        #expect(
            LocalLLMModel.resolvedDownloadURL(
                for: qwen,
                serverBaseURL: "https://models.local:8443///"
            ).absoluteString == "https://models.local:8443/Qwen3-4B-Aidoku-v2-Q4_K_M.gguf"
        )
        #expect(
            LocalLLMModel.resolvedDownloadURL(
                for: qwen,
                serverBaseURL: "   "
            ).absoluteString == "http://192.168.50.77:11436/Qwen3-4B-Aidoku-v2-Q4_K_M.gguf"
        )
        #expect(
            LocalLLMModel.resolvedDownloadURL(
                for: .exaone4_1_2B_Q4,
                serverBaseURL: "http://10.0.0.5:9000"
            ).host == "huggingface.co"
        )

        let formattedWithSystem = LlamaCPPRuntime.formatChatPrompt(
            chatFormat: .qwen3,
            systemPrompt: "SYS",
            userPrompt: "USR"
        )
        #expect(
            formattedWithSystem == "<|im_start|>system\nSYS<|im_end|>\n"
                + "<|im_start|>user\nUSR<|im_end|>\n"
                + "<|im_start|>assistant\n<think>\n\n</think>\n\n"
        )

        let formattedWithoutSystem = LlamaCPPRuntime.formatChatPrompt(
            chatFormat: .qwen3,
            systemPrompt: "",
            userPrompt: "USR"
        )
        #expect(
            formattedWithoutSystem == "<|im_start|>user\nUSR<|im_end|>\n"
                + "<|im_start|>assistant\n<think>\n\n</think>\n\n"
        )

        let englishTarget = Locale.Language(identifier: "en")
        let koInstructions = LlamaCPPTranslationEngine.buildInstructions(
            sourceLanguage: .korean,
            targetLanguage: englishTarget,
            model: qwen
        )
        let esInstructions = LlamaCPPTranslationEngine.buildInstructions(
            sourceLanguage: .spanish,
            targetLanguage: englishTarget,
            model: qwen
        )
        #expect(koInstructions.contains("Korean-to-English"))
        #expect(esInstructions.contains("Spanish-to-English"))

        let spanishBubbles = [
            OCRTextBubble(
                id: 0,
                text: "¡No puede ser!",
                normalizedRect: NormalizedRect(x: 0.1, y: 0.1, width: 0.3, height: 0.1),
                backgroundColor: .white,
                textColor: .black,
                isArtworkBackdrop: false
            ),
            OCRTextBubble(
                id: 1,
                text: "Vámonos de aquí.",
                normalizedRect: NormalizedRect(x: 0.1, y: 0.3, width: 0.3, height: 0.1),
                backgroundColor: .white,
                textColor: .black,
                isArtworkBackdrop: false
            )
        ]
        let esBatchPrompt = LlamaCPPTranslationEngine.buildBatchPrompt(
            bubbles: spanishBubbles,
            previousLines: ["Wait up!"],
            sourceLanguage: .spanish,
            targetLanguage: englishTarget,
            chatFormat: qwen.chatFormat
        )
        #expect(esBatchPrompt.contains("Translate these 2 Spanish comic speech bubbles"))
        #expect(esBatchPrompt.contains("1. ¡No puede ser!"))

        let koSinglePrompt = LlamaCPPTranslationEngine.buildSinglePrompt(
            bubble: OCRTextBubble(
                id: 0,
                text: "100점 만들어야 10억을 주니까.",
                normalizedRect: NormalizedRect(x: 0.1, y: 0.1, width: 0.3, height: 0.1),
                backgroundColor: .white,
                textColor: .black,
                isArtworkBackdrop: false
            ),
            previousLines: ["We need a perfect score."],
            sourceLanguage: .korean,
            targetLanguage: englishTarget,
            chatFormat: qwen.chatFormat
        )
        #expect(koSinglePrompt.contains("Translate this Korean line into natural English."))
        #expect(koSinglePrompt.contains("Previous translated lines for reference only"))

        let shortKoSinglePrompt = LlamaCPPTranslationEngine.buildSinglePrompt(
            bubble: OCRTextBubble(
                id: 0,
                text: "괜찮아?",
                normalizedRect: NormalizedRect(x: 0.1, y: 0.1, width: 0.2, height: 0.1),
                backgroundColor: .white,
                textColor: .black,
                isArtworkBackdrop: false
            ),
            previousLines: ["Did that hurt?"],
            sourceLanguage: .korean,
            targetLanguage: englishTarget,
            chatFormat: qwen.chatFormat
        )
        #expect(shortKoSinglePrompt.contains("Previous translated lines for reference only"))

        let shortEsSinglePrompt = LlamaCPPTranslationEngine.buildSinglePrompt(
            bubble: OCRTextBubble(
                id: 0,
                text: "¿Por qué?",
                normalizedRect: NormalizedRect(x: 0.1, y: 0.1, width: 0.2, height: 0.1),
                backgroundColor: .white,
                textColor: .black,
                isArtworkBackdrop: false
            ),
            previousLines: ["We need to leave now."],
            sourceLanguage: .spanish,
            targetLanguage: englishTarget,
            chatFormat: qwen.chatFormat
        )
        #expect(shortEsSinglePrompt.contains("Previous translated lines for reference only"))
    }

    @Test("ComicTranslationService propagates cross-page context, normalizes ALL-CAPS Spanish, and routes .localLLM")
    func crossPageContextAndLocalLLMRouting() async throws {
        let tempDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("ComicTranslationContextRouting-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: tempDir) }

        actor ContextRecorder {
            private(set) var receivedContexts: [PageTranslationContext] = []
            private(set) var receivedTexts: [[String]] = []

            func record(texts: [String], context: PageTranslationContext) {
                receivedTexts.append(texts)
                receivedContexts.append(context)
            }
        }

        struct ContextRecordingEngine: ComicTranslationEngine {
            let id = "mock-context-engine"
            let displayName = "Context Engine"
            let recorder = ContextRecorder()

            func translate(
                bubbles: [OCRTextBubble],
                sourceLanguage _: Locale.Language,
                targetLanguage _: Locale.Language,
                context: PageTranslationContext
            ) async throws -> [String] {
                await recorder.record(texts: bubbles.map(\.text), context: context)
                return bubbles.enumerated().map { index, bubble in
                    "Line \(index + 1): \(bubble.text)"
                }
            }
        }

        let cache = ComicTranslationCache(directoryURL: tempDir)
        let lock = ComicChapterLanguageLock()
        let recordingEngine = ContextRecordingEngine()
        let service = ComicTranslationService(cache: cache, languageLock: lock) { _ in
            (recordingEngine, nil)
        }

        let page1 = makeTranslationTextPageImage(text: "¡FUE MEJOR QUE CONMIGO!")
        let page1Result = try await service.translatePage(
            image: page1,
            context: PageTranslationContext(
                pageIdentifier: "src|ch42|0|p0",
                chapterIdentifier: "src|ch42"
            ),
            mode: .automatic
        )
        #expect(!page1Result.bubbles.isEmpty)

        let page2 = makeTranslationTextPageImage(text: "¿Qué está pasando aquí?")
        _ = try await service.translatePage(
            image: page2,
            context: PageTranslationContext(
                pageIdentifier: "src|ch42|1|p1",
                chapterIdentifier: "src|ch42"
            ),
            mode: .automatic
        )

        let recordedContexts = await recordingEngine.recorder.receivedContexts
        let recordedTexts = await recordingEngine.recorder.receivedTexts
        #expect(recordedContexts.count == 2)
        #expect(recordedContexts.first?.previousBubbles.isEmpty == true)
        #expect(recordedContexts.last?.previousBubbles.isEmpty == false)
        #expect(recordedTexts.first?.contains("¡Fue mejor que conmigo!") == true)

        let defaultService = ComicTranslationService(cache: cache, languageLock: ComicChapterLanguageLock())
        let activeModel = AppSettings.translation.localModel.get()
        let expectedLocalKey = ComicTranslationCache.makeCacheKey(
            pageIdentifier: "src|ch42|0|p0",
            engineId: activeModel.engineId
        )
        #expect(defaultService.cacheKey(for: "src|ch42|0|p0", mode: .localLLM) == expectedLocalKey)

        if !LlamaCPPModelManager.shared.isDownloaded(activeModel) {
            await #expect(throws: ComicTranslationError.self) {
                _ = try await defaultService.translatePage(
                    image: page1,
                    context: PageTranslationContext(
                        pageIdentifier: "src|ch42|9|p9",
                        chapterIdentifier: "src|ch42"
                    ),
                    mode: .localLLM
                )
            }
        }
    }

    @Test("RemoteLLMClient builds Ollama and OpenAI requests, parses model lists, and extracts chat responses")
    func remoteLLMClientAndEngine() throws {
        #expect(RemoteLLMClient.normalizedBaseURL(" 192.168.50.77:11434/ ") == "http://192.168.50.77:11434")
        #expect(RemoteLLMClient.apiStyle(for: "http://192.168.50.77:11434") == .ollama)
        #expect(RemoteLLMClient.apiStyle(for: "http://192.168.50.77:11434/v1/") == .openAICompatible)

        let ollamaReq = try RemoteLLMClient.buildChatRequest(
            baseURL: "192.168.50.77:11434/",
            model: "glm-4.7-flash:latest",
            systemPrompt: "Translate Korean to English.",
            userPrompt: "1. 안녕"
        )
        #expect(ollamaReq.url?.absoluteString == "http://192.168.50.77:11434/api/chat")
        let ollamaBodyData = try #require(ollamaReq.httpBody)
        let ollamaBody = try #require(try JSONSerialization.jsonObject(with: ollamaBodyData) as? [String: Any])
        #expect(ollamaBody["model"] as? String == "glm-4.7-flash:latest")
        #expect(ollamaBody["stream"] as? Bool == false)
        #expect(ollamaBody["think"] as? Bool == false)
        #expect(ollamaBody["keep_alive"] as? String == "15m")

        let openAIReq = try RemoteLLMClient.buildChatRequest(
            baseURL: "https://example.com/v1",
            model: "qwen3.6:27b",
            apiKey: "secret-key",
            systemPrompt: "Translate Korean to English.",
            userPrompt: "1. 안녕"
        )
        #expect(openAIReq.url?.absoluteString == "https://example.com/v1/chat/completions")
        #expect(openAIReq.value(forHTTPHeaderField: "Authorization") == "Bearer secret-key")

        let ollamaTagsJSON = """
        {
          "models": [
            { "name": "nomic-embed-text:v1.5", "size": 274000000, "details": { "parameter_size": "137M" } },
            { "name": "glm-4.7-flash:latest", "size": 19000000000, "details": { "parameter_size": "29.9B" } },
            { "name": "gemma4:31b", "size": 19500000000, "details": { "parameter_size": "31.3B" } }
          ]
        }
        """
        let parsedOllama = RemoteLLMClient.parseModelsResponse(from: Data(ollamaTagsJSON.utf8))
        #expect(parsedOllama.map(\.name) == ["glm-4.7-flash:latest", "gemma4:31b"])
        #expect(parsedOllama.first?.parameterSize == "29.9B")
        #expect(parsedOllama.first?.sizeBytes == 19_000_000_000)

        let openAIModelsJSON = """
        { "data": [ { "id": "text-embedding-3-small" }, { "id": "qwen3.6:27b" } ] }
        """
        let parsedOpenAI = RemoteLLMClient.parseModelsResponse(from: Data(openAIModelsJSON.utf8))
        #expect(parsedOpenAI.map(\.name) == ["qwen3.6:27b"])

        let ollamaChatJSON = #"{"message":{"role":"assistant","content":"1. Hey!"}}"#
        #expect(
            try RemoteLLMClient.extractChatContent(from: Data(ollamaChatJSON.utf8), style: .ollama) == "1. Hey!"
        )

        let openAIChatJSON = #"{"choices":[{"message":{"content":"1. Hi there!"}}]}"#
        #expect(
            try RemoteLLMClient.extractChatContent(from: Data(openAIChatJSON.utf8), style: .openAICompatible) == "1. Hi there!"
        )

        let errorJSON = #"{"error":{"message":"model not found"}}"#
        #expect(throws: ComicTranslationError.self) {
            _ = try RemoteLLMClient.extractChatContent(from: Data(errorJSON.utf8), style: .ollama)
        }

        let glmEngine = RemoteLLMTranslationEngine(
            serverURL: "http://192.168.50.77:11434",
            modelName: "glm-4.7-flash:latest",
            apiKey: ""
        )
        let qwenEngine = RemoteLLMTranslationEngine(
            serverURL: "http://192.168.50.77:11434",
            modelName: "qwen3.6:27b",
            apiKey: ""
        )
        #expect(glmEngine.id != qwenEngine.id)

        let tempDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("RemoteLLMClientTest-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: tempDir) }

        let service = ComicTranslationService(
            cache: ComicTranslationCache(directoryURL: tempDir),
            languageLock: ComicChapterLanguageLock()
        )
        let configuredRemote = RemoteLLMTranslationEngine()
        let expectedRemoteKey = ComicTranslationCache.makeCacheKey(
            pageIdentifier: "src|ch42|0|p0",
            engineId: configuredRemote.id
        )
        #expect(service.cacheKey(for: "src|ch42|0|p0", mode: .remoteLLM) == expectedRemoteKey)
    }

    @Test("LlamaCPPModelManager deletes individual models, all models, and orphaned files")
    @MainActor
    func localModelManagerDeletion() throws {
        let tempDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("LocalModelManagerDeletion-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: tempDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tempDir) }

        let modelA = LocalLLMModel.exaone4_1_2B_Q4
        let modelB = LocalLLMModel.hyMT2_1_8B_Q4
        let payloadA = Data(repeating: 0x41, count: 128)
        let payloadB = Data(repeating: 0x42, count: 256)
        let orphanURL = tempDir.appendingPathComponent("stale-model.gguf", isDirectory: false)

        try payloadA.write(to: LlamaCPPModelManager.modelFileURL(for: modelA, in: tempDir))
        try payloadB.write(to: LlamaCPPModelManager.modelFileURL(for: modelB, in: tempDir))
        try Data(repeating: 0x43, count: 64).write(to: orphanURL)

        let manager = LlamaCPPModelManager(storageDirectory: tempDir, minimumValidBytes: 16)
        #expect(manager.downloadedModels == [modelA, modelB])
        #expect(manager.diskBytes(for: modelA) == 128)
        #expect(manager.diskBytes(for: modelB) == 256)
        #expect(manager.totalDownloadedBytes == 384)
        #expect(manager.isDownloaded(modelA))
        #expect(manager.isDownloaded(modelB))

        manager.delete(modelA)
        #expect(!FileManager.default.fileExists(atPath: manager.modelFileURL(for: modelA).path))
        #expect(manager.states[modelA] == .notDownloaded)
        #expect(manager.downloadedModels == [modelB])
        #expect(manager.totalDownloadedBytes == 256)
        #expect(!manager.isDownloaded(modelA))
        #expect(manager.isDownloaded(modelB))

        manager.deleteAll()
        #expect(!FileManager.default.fileExists(atPath: manager.modelFileURL(for: modelB).path))
        #expect(!FileManager.default.fileExists(atPath: orphanURL.path))
        #expect(manager.downloadedModels.isEmpty)
        #expect(manager.totalDownloadedBytes == 0)
        for model in LocalLLMModel.allCases {
            #expect(manager.states[model] == .notDownloaded)
        }
    }
}

@Suite struct ContinuousChapterTranslationTests {
    @Test("Sync memory snapshot, chapter override snapshot, runner traversal, empty page cache, and coalescing")
    @MainActor
    func continuousChapterTranslationPrimitives() async throws {
        let tempDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("ContinuousChapterTranslation-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: tempDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tempDir) }

        // 1. Sync memory cache snapshot stays in sync across store, remove, and clearAll.
        let cache = ComicTranslationCache(directoryURL: tempDir)
        let keyA = ComicTranslationCache.makeCacheKey(pageIdentifier: "src|ch1|0", engineId: "mock")
        let keyB = ComicTranslationCache.makeCacheKey(pageIdentifier: "src|ch1|1", engineId: "mock")
        let resultA = PageTranslationResult(
            cacheKey: keyA,
            engineId: "mock",
            sourceLanguage: "ko",
            targetLanguage: "en",
            bubbles: [],
            createdAt: Date(timeIntervalSince1970: 1_700_000_000)
        )
        let resultB = PageTranslationResult(
            cacheKey: keyB,
            engineId: "mock",
            sourceLanguage: "ko",
            targetLanguage: "en",
            bubbles: [],
            createdAt: Date(timeIntervalSince1970: 1_700_000_001)
        )

        #expect(cache.cachedResultInMemory(forKey: keyA) == nil)
        await cache.store(resultA)
        await cache.store(resultB)
        #expect(cache.cachedResultInMemory(forKey: keyA) == resultA)
        #expect(cache.cachedResultInMemory(forKey: keyB) == resultB)

        await cache.remove(forKey: keyA)
        #expect(cache.cachedResultInMemory(forKey: keyA) == nil)
        #expect(cache.cachedResultInMemory(forKey: keyB) == resultB)

        await cache.clearAll()
        #expect(cache.cachedResultInMemory(forKey: keyB) == nil)

        // 2. Sync chapter language override snapshot tracks setUserOverride, clear, and clearAll.
        let lock = ComicChapterLanguageLock()
        let chapterKey = "src|ch10"
        #expect(lock.cachedUserOverride(for: chapterKey) == nil)
        await lock.setUserOverride(.japanese, for: chapterKey)
        #expect(lock.cachedUserOverride(for: chapterKey) == .japanese)
        await lock.clear(chapterKey: chapterKey)
        #expect(lock.cachedUserOverride(for: chapterKey) == nil)
        await lock.setUserOverride(.spanish, for: chapterKey)
        #expect(lock.cachedUserOverride(for: chapterKey) == .spanish)
        await lock.clearAll()
        #expect(lock.cachedUserOverride(for: chapterKey) == nil)

        // 3. ChapterTranslationRunner.nextPageIndex walks forward from anchor, wraps around, and finishes cleanly.
        #expect(ChapterTranslationRunner.nextPageIndex(totalCount: 5, anchorIndex: 2, completed: [2, 3]) == 4)
        #expect(ChapterTranslationRunner.nextPageIndex(totalCount: 5, anchorIndex: 3, completed: [0, 3, 4]) == 1)
        #expect(ChapterTranslationRunner.nextPageIndex(totalCount: 5, anchorIndex: 0, completed: [0, 1, 2, 3, 4]) == nil)

        // 4. Empty-bubble pages are persisted in cache so subsequent lookups avoid re-running OCR/engine.
        let countingEngine = MockTranslationEngine(id: "mock-empty-cache", displayName: "Mock") { bubbles in
            bubbles.map { "Translated: \($0.text)" }
        }
        let emptyTestService = ComicTranslationService(
            cache: cache,
            languageLock: lock,
            primaryEngineBuilder: { _ in (countingEngine, nil) }
        )
        let blankCGImage = try makeTranslationBitmapImage { context in
            context.setFillColor(red: 1, green: 1, blue: 1, alpha: 1)
            context.fill(CGRect(x: 0, y: 0, width: 120, height: 80))
        }
        let blankImage = UIImage(cgImage: blankCGImage)
        let blankContext = PageTranslationContext(pageIdentifier: "src|ch10|blank", chapterIdentifier: chapterKey)
        let firstBlank = try await emptyTestService.translatePage(
            image: blankImage,
            context: blankContext,
            mode: .automatic
        )
        #expect(firstBlank.bubbles.isEmpty)
        let emptyKey = emptyTestService.cacheKey(for: "src|ch10|blank", mode: .automatic)
        #expect(cache.cachedResultInMemory(forKey: emptyKey) != nil)
        #expect(await cache.result(forKey: emptyKey)?.bubbles.isEmpty == true)

        // 5. ComicTranslationScheduler.translate coalesces concurrent calls and survives single-waiter cancellation.
        let slowEngine = MockTranslationEngine(id: "mock-coalesce", displayName: "Mock Slow") { bubbles in
            try await Task.sleep(nanoseconds: 100_000_000)
            return bubbles.map { "Coalesced: \($0.text)" }
        }
        let coalescedService = ComicTranslationService(
            cache: cache,
            languageLock: ComicChapterLanguageLock(),
            primaryEngineBuilder: { _ in (slowEngine, nil) }
        )
        let textImage = makeTranslationTextPageImage(text: "안녕하세요! 반갑습니다.")
        let sharedContext = PageTranslationContext(
            pageIdentifier: "src|ch10|coalesce",
            chapterIdentifier: chapterKey
        )

        let waiter1 = Task {
            try await ComicTranslationScheduler.translate(
                image: textImage,
                context: sharedContext,
                mode: .automatic,
                priority: .preload,
                forceRefresh: false,
                service: coalescedService,
                cache: cache,
                languageLock: lock
            )
        }
        let waiter2 = Task {
            try await ComicTranslationScheduler.translate(
                image: textImage,
                context: sharedContext,
                mode: .automatic,
                priority: .visible,
                forceRefresh: false,
                service: coalescedService,
                cache: cache,
                languageLock: lock
            )
        }

        try? await Task.sleep(nanoseconds: 25_000_000)
        waiter1.cancel()
        let waiter2Result = try await waiter2.value
        #expect(!waiter2Result.bubbles.isEmpty)
        #expect(await slowEngine.recorder.callCount == 1)
    }
}

@Suite struct TranslationTelemetryTests {
    @Test("Identifies Tailscale CGNAT IPv4 and ULA IPv6 ranges accurately")
    func detectsTailscaleAddresses() {
        // 100.64.0.1 and 100.127.255.254 are inside 100.64.0.0/10
        #expect(TranslationTailscaleDetector.isTailscaleIPv4(0x6440_0001))
        #expect(TranslationTailscaleDetector.isTailscaleIPv4(0x647F_FFFE))
        // 100.63.255.255 and 100.128.0.1 and 192.168.50.77 are outside
        #expect(!TranslationTailscaleDetector.isTailscaleIPv4(0x643F_FFFF))
        #expect(!TranslationTailscaleDetector.isTailscaleIPv4(0x6480_0001))
        #expect(!TranslationTailscaleDetector.isTailscaleIPv4(0xC0A8_324D))

        // fd7a:115c:a1e0::1 is Tailscale IPv6; fe80::1 is link-local
        #expect(TranslationTailscaleDetector.isTailscaleIPv6([0xFD, 0x7A, 0x11, 0x5C, 0xA1, 0xE0, 0x00, 0x01]))
        #expect(!TranslationTailscaleDetector.isTailscaleIPv6([0xFE, 0x80, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01]))
    }

    @Test("Prefers Tailscale when available and waits on cellular when Tailscale is off")
    func resolvesTailscaleAndHomeLANRoutes() {
        let cellularWithTailscale = TranslationSyncNetworkState(
            isSatisfied: true,
            usesWiFi: false,
            usesWiredEthernet: false,
            usesCellular: true,
            usesOther: true,
            hasTailscaleInterface: true
        )
        let routeWithCustomTS = TranslationTailscaleDetector.resolveRoute(
            network: cellularWithTailscale,
            tailscaleURLString: "http://100.88.1.5:11436",
            homeLANURLString: "http://192.168.50.77:11436"
        )
        #expect(
            routeWithCustomTS == .tailscale(candidates: [
                URL(string: "http://100.88.1.5:11436")!,
                URL(string: "http://192.168.50.77:11436")!
            ])
        )

        let routeSubnetRouterOnly = TranslationTailscaleDetector.resolveRoute(
            network: cellularWithTailscale,
            tailscaleURLString: "",
            homeLANURLString: "http://192.168.50.77:11436"
        )
        #expect(
            routeSubnetRouterOnly == .tailscale(candidates: [
                URL(string: "http://192.168.50.77:11436")!
            ])
        )

        let cellularWithoutTailscale = TranslationSyncNetworkState(
            isSatisfied: true,
            usesWiFi: false,
            usesWiredEthernet: false,
            usesCellular: true,
            usesOther: false,
            hasTailscaleInterface: false
        )
        let waitingRoute = TranslationTailscaleDetector.resolveRoute(
            network: cellularWithoutTailscale,
            tailscaleURLString: "http://100.88.1.5:11436",
            homeLANURLString: "http://192.168.50.77:11436"
        )
        #expect(waitingRoute == .waitingForTailscaleOrHomeNetwork)

        let homeWiFiNoTailscale = TranslationSyncNetworkState(
            isSatisfied: true,
            usesWiFi: true,
            usesWiredEthernet: false,
            usesCellular: false,
            usesOther: false,
            hasTailscaleInterface: false
        )
        let homeRoute = TranslationTailscaleDetector.resolveRoute(
            network: homeWiFiNoTailscale,
            tailscaleURLString: "http://100.88.1.5:11436",
            homeLANURLString: "http://192.168.50.77:11436"
        )
        #expect(
            homeRoute == .homeLAN(candidates: [
                URL(string: "http://192.168.50.77:11436")!
            ])
        )
    }

    @available(iOS 18.0, *)
    @Test("Spools events while on cellular and flushes over Tailscale when connected")
    func spoolsAndFlushesOverTailscale() async throws {
        final class NetworkBox: @unchecked Sendable {
            private let lock = NSLock()
            private var state: TranslationSyncNetworkState
            var requests: [URL] = []

            init(_ initial: TranslationSyncNetworkState) {
                self.state = initial
            }

            func get() -> TranslationSyncNetworkState {
                lock.lock()
                defer { lock.unlock() }
                return state
            }

            func set(_ newState: TranslationSyncNetworkState) {
                lock.lock()
                state = newState
                lock.unlock()
            }

            func recordRequest(_ url: URL) {
                lock.lock()
                requests.append(url)
                lock.unlock()
            }
        }

        let tempDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("TranslationTelemetryTests-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: tempDir) }

        let netBox = NetworkBox(
            TranslationSyncNetworkState(
                isSatisfied: true,
                usesWiFi: false,
                usesWiredEthernet: false,
                usesCellular: true,
                usesOther: false,
                hasTailscaleInterface: false
            )
        )

        let logger = TranslationTelemetryLogger(
            spoolDirectoryURL: tempDir,
            transport: { request in
                let url = request.url!
                netBox.recordRequest(url)
                let body: Data
                if url.path.hasSuffix("/healthz") {
                    body = Data(#"{"ok":true,"telemetry":true}"#.utf8)
                } else {
                    body = Data(#"{"ok":true,"accepted":1}"#.utf8)
                }
                let http = HTTPURLResponse(
                    url: url,
                    statusCode: 200,
                    httpVersion: "HTTP/1.1",
                    headerFields: nil
                )!
                return (body, http)
            },
            networkProvider: { netBox.get() },
            tailscaleURLProvider: { "http://100.88.1.5:11436" },
            homeLANURLProvider: { "http://192.168.50.77:11436" },
            enabledProvider: { true },
            enableSystemMonitors: false
        )

        await logger.recordPageTranslation(
            chapterKey: "toontop|ch-71",
            pageIdentifier: "toontop|ch-71|0|https://example.com/p0.jpg",
            engineId: "local-gguf-qwen35-4b-aidoku-v3-q4",
            sourceLanguage: "ko",
            targetLanguage: "en",
            latencyMs: 420,
            previousBubbles: ["Hey!"],
            bubbles: [
                TranslationBubbleLog(
                    id: 1,
                    rawOCRText: "잠깐만!",
                    normalizedText: "잠깐만!",
                    translatedText: "Wait a second!",
                    normalizedRect: NormalizedRect(x: 0.1, y: 0.2, width: 0.3, height: 0.1),
                    isArtworkBackdrop: false,
                    sourceLanguage: "ko"
                )
            ]
        )

        // Cellular without Tailscale: must NOT attempt any upload
        let flushedOnCellular = await logger.flushPending(force: true)
        #expect(flushedOnCellular == 0)
        #expect(netBox.requests.isEmpty)
        #expect(await logger.status().pendingCount == 1)

        // Turn Tailscale ON: must probe Tailscale URL first and flush the spooled event
        netBox.set(
            TranslationSyncNetworkState(
                isSatisfied: true,
                usesWiFi: false,
                usesWiredEthernet: false,
                usesCellular: true,
                usesOther: true,
                hasTailscaleInterface: true
            )
        )
        let flushedOnTailscale = await logger.flushPending(force: true)
        #expect(flushedOnTailscale == 1)
        #expect(await logger.status().pendingCount == 0)
        #expect(netBox.requests.first?.absoluteString == "http://100.88.1.5:11436/healthz")
        #expect(netBox.requests.last?.absoluteString == "http://100.88.1.5:11436/api/translation-logs")
    }
}

@Suite struct AidokuV6PipelineTests {
    @Test("Extracts recurring character names and honorifics deterministically for Series Bible")
    func extractsSeriesGlossaryTerms() async {
        let tempDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("aidoku-glossary-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: tempDir) }

        let glossary = ComicSeriesGlossary(directoryURL: tempDir)
        await glossary.recordTranslatedLines(
            [
                "Hey, Han Jungwoo, wait up!",
                "Good morning, Haena.",
                "Are you okay, Haena?",
                "Please don't go, Oppa..."
            ],
            forSeriesKey: "test-series-1"
        )
        let terms = await glossary.terms(forSeriesKey: "test-series-1")
        #expect(terms.contains("Han Jungwoo"))
        #expect(terms.contains("Haena"))
        #expect(terms.contains("Oppa"))
        #expect(!terms.contains("Good"))
        #expect(!terms.contains("Please"))
    }

    @Test("Builds canonical Aidoku v6 rich-context and Pass-2 scene editor prompts")
    func buildsV6RichAndEditorPrompts() {
        let bubbles = [
            OCRTextBubble(
                id: 1,
                text: "여자 따먹고 싶단",
                normalizedRect: NormalizedRect(x: 0.1, y: 0.1, width: 0.3, height: 0.1),
                backgroundColor: .white,
                textColor: .black,
                isArtworkBackdrop: false,
                sourceLanguage: .korean
            ),
            OCRTextBubble(
                id: 2,
                text: "생각 말곤 안해?",
                normalizedRect: NormalizedRect(x: 0.1, y: 0.3, width: 0.3, height: 0.1),
                backgroundColor: .white,
                textColor: .black,
                isArtworkBackdrop: false,
                sourceLanguage: .korean
            )
        ]

        let rich = LlamaCPPTranslationEngine.buildV6RichPrompts(
            bubbles: bubbles,
            sourceLanguage: .korean,
            mangaTitle: "Love Cheer",
            mangaGenres: ["Drama", "Romance"],
            glossaryTerms: ["Kim Namwoo", "Team Leader"],
            previousPairs: [BilingualContextPair(source: "미친...", translated: "You're crazy...")],
            nextBubbles: ["아니..."]
        )
        #expect(rich.system.contains("senior Korean-to-English comic localization translator"))
        #expect(rich.user.contains("Series: Love Cheer | Genres: Drama, Romance"))
        #expect(rich.user.contains("Series Glossary (keep consistent):"))
        #expect(rich.user.contains("- Kim Namwoo"))
        #expect(rich.user.contains("- 미친... => You're crazy..."))
        #expect(rich.user.contains("Upcoming next bubbles (lookahead for split sentences ONLY — do NOT translate):"))
        #expect(rich.user.contains("- 아니..."))

        let editor = LlamaCPPTranslationEngine.buildV6EditorPrompts(
            sourceTexts: ["여자 따먹고 싶단", "생각 말곤 안해?"],
            draftTranslations: ["I want to fuck a woman.", "Do you not do anything but think?"],
            sourceLanguage: .korean,
            mangaTitle: "Love Cheer",
            mangaGenres: ["Drama"],
            glossaryTerms: ["Kim Namwoo"],
            previousPairs: [BilingualContextPair(source: "미친...", translated: "You're crazy...")]
        )
        #expect(editor.system.contains("senior Korean-to-English comic localization editor"))
        #expect(editor.user.contains("Prior scene context (do NOT repeat):\n- 미친... => You're crazy..."))
        #expect(editor.user.contains("1. Korean: 여자 따먹고 싶단\n   Draft: I want to fuck a woman."))
        #expect(editor.user.contains("2. Korean: 생각 말곤 안해?\n   Draft: Do you not do anything but think?"))
        #expect(!LocalLLMModel.gemma4_E4B_Aidoku_v6_2_Q4.usesRichV6Prompts)
        #expect(!LocalLLMModel.gemma4_E2B_Aidoku_v6_2_Q4.usesRichV6Prompts)
        #expect(!LocalLLMModel.gemma4_E4B_Aidoku_v5_IQ4.usesRichV6Prompts)
    }

    @Test("LlamaCPPRuntime recovery policy handles background revocation, poisoned GPU sessions, and CPU fallback")
    func llamaRuntimeRecoveryPolicy() {
        #expect(
            LlamaCPPRuntime.recoveryAction(
                usedGPU: true,
                wasReusedSession: true,
                suspendedDuringCall: true,
                detail: nil,
                backgroundRetriesRemaining: 2,
                freshGPURetryUsed: false,
                alreadyForcedCPU: false
            ) == .waitForForegroundAndRetryGPU
        )
        #expect(
            LlamaCPPRuntime.recoveryAction(
                usedGPU: true,
                wasReusedSession: false,
                suspendedDuringCall: false,
                detail: "ggml_metal_synchronize: error: Insufficient Permission (to submit GPU work from background)",
                backgroundRetriesRemaining: 1,
                freshGPURetryUsed: false,
                alreadyForcedCPU: false
            ) == .waitForForegroundAndRetryGPU
        )
        #expect(
            LlamaCPPRuntime.recoveryAction(
                usedGPU: true,
                wasReusedSession: true,
                suspendedDuringCall: false,
                detail: "backend is in error state from a previous command buffer failure",
                backgroundRetriesRemaining: 2,
                freshGPURetryUsed: false,
                alreadyForcedCPU: false
            ) == .retryFreshGPU
        )
        #expect(
            LlamaCPPRuntime.recoveryAction(
                usedGPU: true,
                wasReusedSession: false,
                suspendedDuringCall: false,
                detail: "ggml_metal_synchronize: error: command buffer 0 failed with status 5",
                backgroundRetriesRemaining: 2,
                freshGPURetryUsed: false,
                alreadyForcedCPU: false
            ) == .fallbackToCPU
        )
        #expect(
            LlamaCPPRuntime.recoveryAction(
                usedGPU: true,
                wasReusedSession: true,
                suspendedDuringCall: false,
                detail: "Insufficient Memory",
                backgroundRetriesRemaining: 2,
                freshGPURetryUsed: true,
                alreadyForcedCPU: false
            ) == .fallbackToCPU
        )
        #expect(
            LlamaCPPRuntime.recoveryAction(
                usedGPU: false,
                wasReusedSession: false,
                suspendedDuringCall: false,
                detail: "invalid input batch",
                backgroundRetriesRemaining: 2,
                freshGPURetryUsed: true,
                alreadyForcedCPU: true
            ) == .fail
        )

        #expect(
            LlamaCPPRuntime.formatProcessFailureMessage(
                phase: "Prompt prefill",
                status: -3,
                detail: nil
            ) == "Prompt prefill failed (code -3)."
        )
        #expect(
            LlamaCPPRuntime.formatProcessFailureMessage(
                phase: "Prompt prefill",
                status: -3,
                detail: "command buffer 0 failed with status 5"
            ) == "Prompt prefill failed (code -3: command buffer 0 failed with status 5)."
        )
    }

    @Test("LlamaForegroundExecutionGate suspends GPU calls during backgrounding and resumes or cancels cleanly")
    func llamaForegroundExecutionGateLifecycle() async throws {
        let center = NotificationCenter()
        let gate = LlamaForegroundExecutionGate(
            notificationCenter: center,
            initialBackgroundCheck: { false }
        )

        let before = gate.currentSnapshot
        #expect(!before.isSuspended)
        try await gate.waitUntilActive()

        center.post(name: UIApplication.willResignActiveNotification, object: nil)
        let suspended = gate.currentSnapshot
        #expect(suspended.isSuspended)
        #expect(suspended.generation == before.generation + 1)

        let resumeTask = Task {
            try await gate.waitUntilActive()
            return true
        }
        try await Task.sleep(for: .milliseconds(30))
        center.post(name: UIApplication.didBecomeActiveNotification, object: nil)
        let resumed = try await resumeTask.value
        #expect(resumed)
        #expect(!gate.currentSnapshot.isSuspended)

        center.post(name: UIApplication.didEnterBackgroundNotification, object: nil)
        let cancelTask = Task {
            try await gate.waitUntilActive()
        }
        try await Task.sleep(for: .milliseconds(30))
        cancelTask.cancel()
        await #expect(throws: CancellationError.self) {
            try await cancelTask.value
        }
    }
}
