import CoreGraphics
import Foundation
import ImageIO
import NaturalLanguage
import Vision

struct OCRBubbleJSON: Codable {
    let id: Int
    let x: Double
    let y: Double
    let w: Double
    let h: Double
    let text: String
}

struct ImageOCRResultJSON: Codable {
    let path: String
    let width: Int
    let height: Int
    let detected_lang: String?
    let bubbles: [OCRBubbleJSON]
    let error: String?
}

enum TargetLang: String {
    case ko
    case es
    case en
    case auto
}

func loadCGImage(at path: String) -> CGImage? {
    let url = URL(fileURLWithPath: path)
    guard let source = CGImageSourceCreateWithURL(url as CFURL, nil) else {
        return nil
    }
    return CGImageSourceCreateImageAtIndex(source, 0, nil)
}

func recognizeTextLines(in cgImage: CGImage, lang: TargetLang) -> [(text: String, boundingBox: CGRect, confidence: Float)] {
    let request = VNRecognizeTextRequest()
    request.recognitionLevel = .accurate
    request.usesLanguageCorrection = true
    request.automaticallyDetectsLanguage = true
    switch lang {
        case .ko, .es, .auto:
            request.recognitionLanguages = ["ko-KR", "es-ES", "en-US", "ja-JP", "zh-Hans", "zh-Hant"]
        case .en:
            request.recognitionLanguages = ["en-US"]
    }

    let handler = VNImageRequestHandler(cgImage: cgImage, options: [:])
    do {
        try handler.perform([request])
    } catch {
        return []
    }

    var results: [(text: String, boundingBox: CGRect, confidence: Float)] = []
    for observation in request.results ?? [] {
        guard let candidate = observation.topCandidates(1).first else { continue }
        let text = candidate.string.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !text.isEmpty else { continue }
        results.append((text: text, boundingBox: observation.boundingBox, confidence: candidate.confidence))
    }
    return results
}

private func containsUnsupportedNonLatinScript(_ text: String) -> Bool {
    for scalar in text.unicodeScalars {
        let v = scalar.value
        if v > 0x024F && CharacterSet.letters.contains(scalar) {
            return true
        }
    }
    return false
}

private let portugueseDiacritics: Set<Character> = Set("ãõçÃÕÇàÀêÊôÔ")
private let portugueseStopwords: Set<String> = [
    "não", "nao", "você", "voce", "vocês", "então", "entao", "nossa",
    "são", "sao", "obrigado", "obrigada", "também", "tambem", "muito",
    "isso", "estou", "mesmo", "pra", "meu", "minha", "seu", "sua"
]
private let spanishSpecificChars: Set<Character> = Set("¿¡ñÑ")

private struct LanguageHypotheses {
    let topLang: NLLanguage?
    let es: Double
    let pt: Double
    let en: Double
}

private func bestHypotheses(for text: String) -> LanguageHypotheses {
    let rec = NLLanguageRecognizer()
    rec.languageConstraints = [.spanish, .english, .portuguese, .french, .italian, .indonesian]
    rec.processString(text)
    let h = rec.languageHypotheses(withMaximum: 6)
    let top = h.max(by: { $0.value < $1.value })?.key
    return LanguageHypotheses(
        topLang: top,
        es: h[.spanish] ?? 0,
        pt: h[.portuguese] ?? 0,
        en: h[.english] ?? 0
    )
}

func detectLatinLanguage(_ bubbles: [String]) -> String {
    let valid = bubbles.filter {
        !ComicLanguageDetector.isNoiseOrNonTranslatable($0)
            && ComicLanguageDetector.containsLatinLetters($0)
            && !ComicLanguageDetector.containsHangul($0)
            && !ComicLanguageDetector.containsJapaneseKana($0)
            && !ComicLanguageDetector.containsCJKIdeographs($0)
            && !containsUnsupportedNonLatinScript($0)
    }
    guard !valid.isEmpty else { return "other" }

    let joined = valid.joined(separator: " ")
    let lowered = joined.lowercased()
    let hasPortugueseMarkers =
        joined.contains(where: { portugueseDiacritics.contains($0) }) ||
        lowered.split(whereSeparator: { !$0.isLetter }).contains(where: { portugueseStopwords.contains(String($0)) })
    let hasStrongSpanishDiacritics = joined.contains(where: { spanishSpecificChars.contains($0) })

    let rawH = bestHypotheses(for: joined)
    let lowH = bestHypotheses(for: lowered)
    let es = max(rawH.es, lowH.es)
    let pt = max(rawH.pt, lowH.pt)
    let en = max(rawH.en, lowH.en)

    if !hasPortugueseMarkers {
        let esIsTop = (rawH.topLang == .spanish || lowH.topLang == .spanish)
        if (esIsTop && es >= 0.55 && es > pt * 1.5 && es > en * 1.3)
            || (hasStrongSpanishDiacritics && pt < 0.35 && en < 0.45)
        {
            return "es"
        }
    }

    if hasPortugueseMarkers || ((rawH.topLang == .portuguese || lowH.topLang == .portuguese) && pt >= 0.45 && pt >= es) {
        return "pt"
    }
    if (rawH.topLang == .english || lowH.topLang == .english) && en >= 0.50 && en > es {
        return "en"
    }
    return "other"
}

private func isCleanLatinBubble(_ text: String) -> Bool {
    guard !ComicLanguageDetector.isNoiseOrNonTranslatable(text) else { return false }
    guard ComicLanguageDetector.containsLatinLetters(text) else { return false }
    guard !ComicLanguageDetector.containsHangul(text),
          !ComicLanguageDetector.containsJapaneseKana(text),
          !ComicLanguageDetector.containsCJKIdeographs(text),
          !containsUnsupportedNonLatinScript(text)
    else { return false }
    return true
}

func extractKoreanBubbles(from clustered: [(rect: NormalizedRect, text: String)]) -> [OCRBubbleJSON] {
    let detection = ComicLanguageDetector.detectBubbleLanguages(
        bubbles: clustered.map(\.text),
        chapterLanguageHint: "ko"
    )
    var out: [OCRBubbleJSON] = []
    for (index, bubble) in clustered.enumerated() {
        let detectedLang = detection.perBubble[index]
        let isKorean = detectedLang == .korean || (
            detectedLang == nil
            && HangulTextFilter.containsHangul(bubble.text)
            && !ComicLanguageDetector.isNoiseOrNonTranslatable(bubble.text)
        )
        guard isKorean else { continue }
        let normalizedText = ComicLanguageDetector.normalizeBubbleText(
            bubble.text,
            usesSpaces: true
        )
        guard !normalizedText.isEmpty, HangulTextFilter.containsHangul(normalizedText) else { continue }
        out.append(
            OCRBubbleJSON(
                id: out.count,
                x: bubble.rect.x,
                y: bubble.rect.y,
                w: bubble.rect.width,
                h: bubble.rect.height,
                text: normalizedText
            )
        )
    }
    return out
}

func extractSpanishBubbles(from clustered: [(rect: NormalizedRect, text: String)]) -> [OCRBubbleJSON] {
    var out: [OCRBubbleJSON] = []
    for bubble in clustered {
        guard isCleanLatinBubble(bubble.text) else { continue }
        let normalizedText = ComicLanguageDetector.normalizeBubbleText(
            bubble.text,
            usesSpaces: true
        )
        guard !normalizedText.isEmpty, ComicLanguageDetector.containsLatinLetters(normalizedText) else { continue }
        let finalText = ComicLanguageDetector.normalizeForTranslation(normalizedText, language: .spanish)
        out.append(
            OCRBubbleJSON(
                id: out.count,
                x: bubble.rect.x,
                y: bubble.rect.y,
                w: bubble.rect.width,
                h: bubble.rect.height,
                text: finalText
            )
        )
    }
    return out
}

func extractEnglishBubbles(from clustered: [(rect: NormalizedRect, text: String)]) -> [OCRBubbleJSON] {
    var out: [OCRBubbleJSON] = []
    for bubble in clustered {
        guard isCleanLatinBubble(bubble.text) else { continue }
        let normalizedText = ComicLanguageDetector.normalizeBubbleText(
            bubble.text,
            usesSpaces: true
        )
        guard !normalizedText.isEmpty, ComicLanguageDetector.containsLatinLetters(normalizedText) else { continue }
        out.append(
            OCRBubbleJSON(
                id: out.count,
                x: bubble.rect.x,
                y: bubble.rect.y,
                w: bubble.rect.width,
                h: bubble.rect.height,
                text: normalizedText
            )
        )
    }
    return out
}

func extractBubbles(from path: String, lang: TargetLang) -> ImageOCRResultJSON {
    guard let cgImage = loadCGImage(at: path), cgImage.width > 0, cgImage.height > 0 else {
        return ImageOCRResultJSON(path: path, width: 0, height: 0, detected_lang: nil, bubbles: [], error: "failed_to_decode_image")
    }

    let tiles = ComicBubbleClusterer.computeVerticalTiles(
        imageWidth: cgImage.width,
        imageHeight: cgImage.height
    )
    guard !tiles.isEmpty else {
        return ImageOCRResultJSON(path: path, width: cgImage.width, height: cgImage.height, detected_lang: nil, bubbles: [], error: "empty_tiles")
    }

    var tiledObservations: [(observation: OCRLineObservation, touchesInternalTileEdge: Bool)] = []
    for tile in tiles {
        let tileImage: CGImage
        if tile.topPx == 0 && tile.heightPx == cgImage.height {
            tileImage = cgImage
        } else {
            let cropRect = CGRect(x: 0, y: tile.topPx, width: cgImage.width, height: tile.heightPx)
            guard let cropped = cgImage.cropping(to: cropRect) else { continue }
            tileImage = cropped
        }

        let results = recognizeTextLines(in: tileImage, lang: lang)
        for item in results {
            let text = item.text
            if
                item.confidence < 0.25
                && text.count <= 2
                && !ComicLanguageDetector.containsHangul(text)
                && !ComicLanguageDetector.containsJapaneseKana(text)
                && !ComicLanguageDetector.containsCJKIdeographs(text)
            {
                continue
            }

            let visionBox = item.boundingBox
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
                        confidence: item.confidence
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
        readingRightToLeft: false,
        image: cgImage
    ).map { (rect: $0.rect, text: $0.text) }

    var detectedLang: String? = nil
    var outputBubbles: [OCRBubbleJSON] = []

    switch lang {
        case .ko:
            outputBubbles = extractKoreanBubbles(from: clustered)
            detectedLang = outputBubbles.isEmpty ? "other" : "ko"

        case .es:
            let latinTexts = clustered.map(\.text).filter(isCleanLatinBubble)
            let latinLang = detectLatinLanguage(latinTexts)
            detectedLang = latinLang == "es" ? "es" : latinLang
            if latinLang != "pt" {
                outputBubbles = extractSpanishBubbles(from: clustered)
            }

        case .en:
            outputBubbles = extractEnglishBubbles(from: clustered)
            detectedLang = outputBubbles.isEmpty ? "other" : "en"

        case .auto:
            let hangulBubbles = clustered.filter {
                !ComicLanguageDetector.isNoiseOrNonTranslatable($0.text) && HangulTextFilter.containsHangul($0.text)
            }
            let latinBubbles = clustered.filter { isCleanLatinBubble($0.text) }

            if hangulBubbles.count >= 3 && hangulBubbles.count >= latinBubbles.count {
                outputBubbles = extractKoreanBubbles(from: clustered)
                detectedLang = outputBubbles.isEmpty ? "other" : "ko"
            } else {
                let latinLang = detectLatinLanguage(latinBubbles.map(\.text))
                detectedLang = latinLang
                if latinLang == "es" {
                    outputBubbles = extractSpanishBubbles(from: clustered)
                }
            }
    }

    return ImageOCRResultJSON(
        path: path,
        width: cgImage.width,
        height: cgImage.height,
        detected_lang: detectedLang,
        bubbles: outputBubbles,
        error: nil
    )
}

// Replay already recognized text through the same filters used by the reader.
private struct ReplayLine: Decodable {
    let language: ComicSourceLanguage
    let text: String
}

private struct ReplayResult: Encodable {
    let filtered: Bool
    let normalized: String
}

private func replayOCR() throws {
    let data = FileHandle.standardInput.readDataToEndOfFile()
    let lines = try JSONDecoder().decode([ReplayLine].self, from: data)
    let results = lines.map { line in
        let clean = ComicLanguageDetector.stripInlineWatermarks(line.text)
        let filtered = ComicLanguageDetector.isPirateWatermark(line.text)
            || ComicLanguageDetector.isNoiseOrNonTranslatable(clean)
        return ReplayResult(
            filtered: filtered,
            normalized: ComicLanguageDetector.normalizeForTranslation(clean, language: line.language)
        )
    }
    FileHandle.standardOutput.write(try JSONEncoder().encode(results))
}

func runCLI() {
    let args = Array(CommandLine.arguments.dropFirst())
    if args == ["--normalize-stdin"] {
        do {
            try replayOCR()
        } catch {
            fputs("Invalid OCR replay input: \(error)\n", stderr)
            exit(2)
        }
        return
    }
    var lang: TargetLang?
    var imagePaths: [String] = []
    var manifestPath: String?

    var i = 0
    while i < args.count {
        let arg = args[i]
        if arg == "--lang", i + 1 < args.count {
            lang = TargetLang(rawValue: args[i + 1])
            i += 2
        } else if arg == "--images-file", i + 1 < args.count {
            manifestPath = args[i + 1]
            i += 2
        } else if arg == "--images" {
            i += 1
            while i < args.count && !args[i].hasPrefix("--") {
                imagePaths.append(args[i])
                i += 1
            }
        } else {
            i += 1
        }
    }

    if let manifestPath, let content = try? String(contentsOfFile: manifestPath, encoding: .utf8) {
        for line in content.components(separatedBy: .newlines) {
            let trimmed = line.trimmingCharacters(in: .whitespacesAndNewlines)
            if !trimmed.isEmpty {
                imagePaths.append(trimmed)
            }
        }
    }

    guard let lang, !imagePaths.isEmpty else {
        fputs("Usage: aidoku-ocr --lang ko|es|en|auto (--images <img1> ... | --images-file <path>)\n", stderr)
        exit(2)
    }

    let results = imagePaths.map { extractBubbles(from: $0, lang: lang) }
    let encoder = JSONEncoder()
    encoder.outputFormatting = [.withoutEscapingSlashes]
    do {
        let data = try encoder.encode(results)
        if let json = String(data: data, encoding: .utf8) {
            print(json)
        }
    } catch {
        fputs("JSON encode error: \(error)\n", stderr)
        exit(1)
    }
}

runCLI()
