//
//  LlamaCPPTranslationEngine.swift
//  Aidoku
//
//  Created by Aidoku Contributors on 11/30/26.
//

import Foundation

/// On-device comic translation engine powered by local GGUF models via llama.cpp.
@available(iOS 18.0, *)
struct LlamaCPPTranslationEngine: ComicTranslationEngine {
    let model: LocalLLMModel

    var id: String { model.engineId }
    var displayName: String { model.displayName }

    private static let maxChunkSize = 5
    private static let maxContextLines = 5

    private static let thinkBlockRegex = try? NSRegularExpression(
        pattern: #"<think>.*?</think>"#,
        options: [.caseInsensitive, .dotMatchesLineSeparators]
    )
    private static let unclosedThinkRegex = try? NSRegularExpression(
        pattern: #"<think>.*$"#,
        options: [.caseInsensitive, .dotMatchesLineSeparators]
    )
    private static let closingThinkRegex = try? NSRegularExpression(
        pattern: #"</think>"#,
        options: [.caseInsensitive]
    )
    private static let numberedLineRegex = try? NSRegularExpression(
        pattern: #"^\s*(?:\[(\d+)\]|(\d+)[\.\)\:])\s*(.+)$"#
    )
    private static let leadingNumberPrefixRegex = try? NSRegularExpression(
        pattern: #"^\s*(?:\[\d+\]|\d+[\.\)\:])\s+"#
    )

    init(model: LocalLLMModel = AppSettings.translation.localModel.get()) {
        self.model = model
    }

    func translate(
        bubbles: [OCRTextBubble],
        sourceLanguage: Locale.Language,
        targetLanguage: Locale.Language,
        context: PageTranslationContext
    ) async throws -> [String] {
        try Task.checkCancellation()

        guard LlamaCPPModelManager.isDownloaded(model) else {
            throw ComicTranslationError.localModelNotDownloaded(model)
        }

        guard !bubbles.isEmpty else { return [] }

        let resolvedSource = ComicSourceLanguage.from(localeLanguage: sourceLanguage) ?? .korean
        let instructions = Self.buildInstructions(
            sourceLanguage: resolvedSource,
            targetLanguage: targetLanguage
        )

        var results: [String] = []
        results.reserveCapacity(bubbles.count)
        var rollingContext = Array(context.previousBubbles.suffix(Self.maxContextLines))

        for startIndex in stride(from: 0, to: bubbles.count, by: Self.maxChunkSize) {
            try Task.checkCancellation()
            let endIndex = min(startIndex + Self.maxChunkSize, bubbles.count)
            let chunk = Array(bubbles[startIndex..<endIndex])

            let chunkTranslations = try await translateChunk(
                chunk,
                sourceLanguage: resolvedSource,
                targetLanguage: targetLanguage,
                instructions: instructions,
                previousLines: rollingContext
            )
            results.append(contentsOf: chunkTranslations)
            rollingContext = Array((rollingContext + chunkTranslations).suffix(Self.maxContextLines))
        }

        return results
    }

    static func stripReasoningTags(_ text: String) -> String {
        var cleaned = text

        if let thinkBlockRegex {
            let range = NSRange(cleaned.startIndex..<cleaned.endIndex, in: cleaned)
            cleaned = thinkBlockRegex.stringByReplacingMatches(in: cleaned, range: range, withTemplate: "")
        }
        if let unclosedThinkRegex {
            let range = NSRange(cleaned.startIndex..<cleaned.endIndex, in: cleaned)
            cleaned = unclosedThinkRegex.stringByReplacingMatches(in: cleaned, range: range, withTemplate: "")
        }
        if let closingThinkRegex {
            let range = NSRange(cleaned.startIndex..<cleaned.endIndex, in: cleaned)
            cleaned = closingThinkRegex.stringByReplacingMatches(in: cleaned, range: range, withTemplate: "")
        }

        for token in ["[|endofturn|]", "<|im_end|>", "<|endoftext|>", "<|eos|>"] {
            cleaned = cleaned.replacingOccurrences(of: token, with: "")
        }

        cleaned = cleaned.trimmingCharacters(in: .whitespacesAndNewlines)
        return stripEnclosingQuotes(cleaned)
    }

    static func parseBatchResponse(_ raw: String, expectedCount: Int) -> [String]? {
        guard expectedCount > 0 else { return [] }

        let cleaned = stripReasoningTags(raw)
        guard !cleaned.isEmpty else { return nil }

        if cleaned.hasPrefix("["), let jsonData = cleaned.data(using: .utf8),
           let decoded = try? JSONDecoder().decode([String].self, from: jsonData) {
            let normalized = decoded.map { stripReasoningTags($0) }
            if normalized.count == expectedCount && normalized.allSatisfy({ !$0.isEmpty }) {
                return normalized
            }
        }

        guard let numberedLineRegex else { return nil }
        let lines = cleaned.components(separatedBy: .newlines)
        var itemsByIndex: [Int: String] = [:]
        var activeIndex: Int?

        for rawLine in lines {
            let trimmedLine = rawLine.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !trimmedLine.isEmpty else { continue }

            let nsRange = NSRange(trimmedLine.startIndex..<trimmedLine.endIndex, in: trimmedLine)
            if let match = numberedLineRegex.firstMatch(in: trimmedLine, range: nsRange) {
                let indexRange = match.range(at: 1).location != NSNotFound
                    ? match.range(at: 1)
                    : match.range(at: 2)
                let bodyRange = match.range(at: 3)

                guard
                    let swiftIndexRange = Range(indexRange, in: trimmedLine),
                    let swiftBodyRange = Range(bodyRange, in: trimmedLine),
                    let index = Int(trimmedLine[swiftIndexRange]),
                    index >= 1,
                    index <= expectedCount,
                    itemsByIndex[index] == nil
                else {
                    return nil
                }

                let body = String(trimmedLine[swiftBodyRange]).trimmingCharacters(in: .whitespacesAndNewlines)
                itemsByIndex[index] = body
                activeIndex = index
            } else if let current = activeIndex, let existing = itemsByIndex[current] {
                itemsByIndex[current] = existing.isEmpty ? trimmedLine : "\(existing) \(trimmedLine)"
            }
        }

        guard itemsByIndex.count == expectedCount else { return nil }

        var ordered: [String] = []
        ordered.reserveCapacity(expectedCount)
        for index in 1...expectedCount {
            guard let item = itemsByIndex[index] else { return nil }
            let finalized = stripReasoningTags(item)
            guard !finalized.isEmpty else { return nil }
            ordered.append(finalized)
        }
        return ordered
    }

    static func buildInstructions(
        sourceLanguage: ComicSourceLanguage,
        targetLanguage: Locale.Language
    ) -> String {
        let targetName = targetLanguageDisplayName(for: targetLanguage)
        let languageGuidance = switch sourceLanguage {
            case .korean:
                "Respect Korean honorifics, speech levels, slang, and omitted subjects by inferring natural speaker relationships."
            case .japanese:
                "Resolve omitted Japanese subjects, sentence-ending particles, and sound effects into natural comic phrasing."
            case .chineseSimplified, .chineseTraditional:
                "Translate Chinese colloquial phrasing, idioms, and conversational particles into natural, idiomatic dialogue."
            case .spanish:
                "Preserve Spanish informal speech, idioms, and omitted subject pronouns naturally."
        }

        return [
            "You are translating \(sourceLanguage.displayName) comic/manga/manhwa/webtoon speech bubbles "
                + "into natural, concise \(targetName) comic dialogue that fits comfortably inside speech bubbles.",
            languageGuidance,
            "Output ONLY the numbered translations matching the input count (e.g. '1. ...' through 'N. ...'). "
                + "Do not add explanations, notes, or romanization."
        ].joined(separator: "\n")
    }

    private func translateChunk(
        _ chunk: [OCRTextBubble],
        sourceLanguage: ComicSourceLanguage,
        targetLanguage: Locale.Language,
        instructions: String,
        previousLines: [String]
    ) async throws -> [String] {
        let prompt = Self.buildBatchPrompt(bubbles: chunk, previousLines: previousLines)

        do {
            let response = try await LlamaCPPRuntime.shared.generate(
                model: model,
                systemPrompt: instructions,
                userPrompt: prompt,
                maxTokens: 512,
                temperature: 0.2
            )
            if let parsed = Self.parseBatchResponse(response, expectedCount: chunk.count) {
                return parsed
            }
            if chunk.count == 1 {
                let single = Self.cleanSingleTranslation(response)
                if !single.isEmpty {
                    return [single]
                }
            }
        } catch is CancellationError {
            throw CancellationError()
        } catch let error as ComicTranslationError {
            switch error {
                case .cancelled, .localModelNotDownloaded:
                    throw error
                default:
                    if chunk.count == 1 {
                        throw error
                    }
            }
        } catch {
            if chunk.count == 1 {
                throw ComicTranslationError.translationFailed(error.localizedDescription)
            }
        }

        guard chunk.count > 1 else {
            throw ComicTranslationError.translationFailed(
                "\(model.displayName) returned an empty or malformed comic translation."
            )
        }

        return try await translateIndividually(
            chunk,
            sourceLanguage: sourceLanguage,
            targetLanguage: targetLanguage,
            previousLines: previousLines
        )
    }

    private func translateIndividually(
        _ chunk: [OCRTextBubble],
        sourceLanguage: ComicSourceLanguage,
        targetLanguage: Locale.Language,
        previousLines: [String]
    ) async throws -> [String] {
        let targetName = Self.targetLanguageDisplayName(for: targetLanguage)
        let singleInstructions = [
            "You are translating a single \(sourceLanguage.displayName) comic/manga/manhwa/webtoon speech bubble "
                + "into natural, concise \(targetName) comic dialogue that fits inside a speech bubble.",
            "Output ONLY the single translated line. Do not add numbering, explanations, notes, or romanization."
        ].joined(separator: "\n")

        var translated: [String?] = []
        translated.reserveCapacity(chunk.count)
        var rollingContext = previousLines
        var succeededCount = 0
        var lastError: Error?

        for bubble in chunk {
            try Task.checkCancellation()
            let prompt = Self.buildSinglePrompt(bubble: bubble, previousLines: rollingContext)

            do {
                let response = try await LlamaCPPRuntime.shared.generate(
                    model: model,
                    systemPrompt: singleInstructions,
                    userPrompt: prompt,
                    maxTokens: 256,
                    temperature: 0.2
                )
                let cleaned = Self.cleanSingleTranslation(response)
                guard !cleaned.isEmpty else {
                    translated.append(nil)
                    lastError = ComicTranslationError.translationFailed(
                        "\(model.displayName) returned an empty comic bubble translation."
                    )
                    continue
                }
                translated.append(cleaned)
                succeededCount += 1
                rollingContext = Array((rollingContext + [cleaned]).suffix(Self.maxContextLines))
            } catch is CancellationError {
                throw CancellationError()
            } catch let error as ComicTranslationError {
                switch error {
                    case .cancelled, .localModelNotDownloaded:
                        throw error
                    default:
                        translated.append(nil)
                        lastError = error
                }
            } catch {
                translated.append(nil)
                lastError = ComicTranslationError.translationFailed(error.localizedDescription)
            }
        }

        guard succeededCount > 0 else {
            throw lastError ?? ComicTranslationError.translationFailed(
                "\(model.displayName) failed to translate all bubbles in chunk."
            )
        }

        return zip(chunk, translated).map { bubble, text in
            text ?? bubble.text
        }
    }

    private static func buildBatchPrompt(bubbles: [OCRTextBubble], previousLines: [String]) -> String {
        var sections: [String] = []

        if !previousLines.isEmpty {
            let contextBody = previousLines
                .map { "- \(sanitizeLine($0))" }
                .joined(separator: "\n")
            sections.append("Previous dialogue for context:\n\(contextBody)")
        }

        let numberedLines = bubbles.enumerated().map { index, bubble in
            "\(index + 1). \(sanitizeLine(bubble.text))"
        }.joined(separator: "\n")
        sections.append("Translate these \(bubbles.count) comic bubbles in exact order:\n\(numberedLines)")

        return sections.joined(separator: "\n\n")
    }

    private static func buildSinglePrompt(bubble: OCRTextBubble, previousLines: [String]) -> String {
        var sections: [String] = []

        if !previousLines.isEmpty {
            let contextBody = previousLines
                .map { "- \(sanitizeLine($0))" }
                .joined(separator: "\n")
            sections.append("Previous dialogue for context:\n\(contextBody)")
        }

        sections.append("Translate this single comic bubble:\n\(sanitizeLine(bubble.text))")
        return sections.joined(separator: "\n\n")
    }

    private static func cleanSingleTranslation(_ raw: String) -> String {
        var cleaned = stripReasoningTags(raw)
        if let leadingNumberPrefixRegex {
            let range = NSRange(cleaned.startIndex..<cleaned.endIndex, in: cleaned)
            cleaned = leadingNumberPrefixRegex.stringByReplacingMatches(in: cleaned, range: range, withTemplate: "")
        }
        cleaned = cleaned.trimmingCharacters(in: .whitespacesAndNewlines)
        return stripEnclosingQuotes(cleaned)
    }

    private static func stripEnclosingQuotes(_ text: String) -> String {
        guard text.count >= 2 else { return text }
        if text.hasPrefix("\"") && text.hasSuffix("\"") {
            let inner = String(text.dropFirst().dropLast())
            if !inner.contains("\"") {
                return inner.trimmingCharacters(in: .whitespacesAndNewlines)
            }
        } else if text.hasPrefix("'") && text.hasSuffix("'") {
            let inner = String(text.dropFirst().dropLast())
            if !inner.contains("'") {
                return inner.trimmingCharacters(in: .whitespacesAndNewlines)
            }
        }
        return text
    }

    private static func sanitizeLine(_ text: String) -> String {
        text
            .replacingOccurrences(of: "\n", with: " ")
            .trimmingCharacters(in: .whitespacesAndNewlines)
    }

    private static func targetLanguageDisplayName(for language: Locale.Language) -> String {
        let englishLocale = Locale(identifier: "en")
        return englishLocale.localizedString(forIdentifier: language.minimalIdentifier) ?? "English"
    }
}
