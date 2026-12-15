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
    private static let gemmaThoughtBlockRegex = try? NSRegularExpression(
        pattern: #"<\|channel>thought.*?<channel\|>"#,
        options: [.caseInsensitive, .dotMatchesLineSeparators]
    )
    private static let gemmaUnclosedThoughtRegex = try? NSRegularExpression(
        pattern: #"<\|channel>thought.*$"#,
        options: [.caseInsensitive, .dotMatchesLineSeparators]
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
            targetLanguage: targetLanguage,
            model: model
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
            let validContextLines = zip(chunk, chunkTranslations).compactMap { bubble, translated in
                Self.isUntranslatedOutput(
                    translated,
                    originalText: bubble.text,
                    sourceLanguage: resolvedSource,
                    targetLanguage: targetLanguage
                ) ? nil : translated
            }
            rollingContext = Array((rollingContext + validContextLines).suffix(Self.maxContextLines))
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
        if let gemmaThoughtBlockRegex {
            let range = NSRange(cleaned.startIndex..<cleaned.endIndex, in: cleaned)
            cleaned = gemmaThoughtBlockRegex.stringByReplacingMatches(in: cleaned, range: range, withTemplate: "")
        }
        if let gemmaUnclosedThoughtRegex {
            let range = NSRange(cleaned.startIndex..<cleaned.endIndex, in: cleaned)
            cleaned = gemmaUnclosedThoughtRegex.stringByReplacingMatches(in: cleaned, range: range, withTemplate: "")
        }

        let stopTokens = [
            "[|endofturn|]",
            "<|im_end|>",
            "<|endoftext|>",
            "<|eos|>",
            "<turn|>",
            "<eos>",
            "<\u{FF5C}hy_place\u{2581}holder\u{2581}no\u{2581}2\u{FF5C}>",
            "<\u{FF5C}hy_EOT\u{FF5C}>",
            "<\u{FF5C}hy_end\u{2581}of\u{2581}sentence\u{FF5C}>",
            "<\u{FF5C}hy_begin\u{2581}of\u{2581}sentence\u{FF5C}>",
            "<\u{FF5C}hy_Assistant\u{FF5C}>"
        ]
        for token in stopTokens {
            cleaned = cleaned.replacingOccurrences(of: token, with: "")
        }

        cleaned = cleaned.trimmingCharacters(in: .whitespacesAndNewlines)
        return stripEnclosingQuotes(cleaned)
    }

    static func containsUntranslatedSourceScript(
        _ text: String,
        sourceLanguage: ComicSourceLanguage,
        targetLanguage: Locale.Language
    ) -> Bool {
        guard targetLanguage.minimalIdentifier.lowercased().hasPrefix("en") else {
            return false
        }
        switch sourceLanguage {
            case .korean:
                return ComicLanguageDetector.containsHangul(text)
            case .japanese:
                return ComicLanguageDetector.containsJapaneseKana(text)
                    || ComicLanguageDetector.containsCJKIdeographs(text)
            case .chineseSimplified, .chineseTraditional:
                return ComicLanguageDetector.containsCJKIdeographs(text)
            case .spanish:
                return false
        }
    }

    static func isUntranslatedOutput(
        _ output: String,
        originalText: String,
        sourceLanguage: ComicSourceLanguage,
        targetLanguage: Locale.Language
    ) -> Bool {
        if containsUntranslatedSourceScript(
            output,
            sourceLanguage: sourceLanguage,
            targetLanguage: targetLanguage
        ) {
            return true
        }
        guard
            sourceLanguage == .spanish,
            targetLanguage.minimalIdentifier.lowercased().hasPrefix("en")
        else {
            return false
        }

        if output.contains(where: { "¿¡ñÑ".contains($0) }) {
            return true
        }

        let normalizedOutput = normalizedComparisonText(output)
        let normalizedOriginal = normalizedComparisonText(originalText)
        guard !normalizedOutput.isEmpty, normalizedOutput == normalizedOriginal else {
            return false
        }

        let wordCount = normalizedOutput.split(whereSeparator: \.isWhitespace).count
        let letterCount = normalizedOutput.unicodeScalars.reduce(0) { count, scalar in
            count + (CharacterSet.letters.contains(scalar) ? 1 : 0)
        }
        guard wordCount >= 2, letterCount >= 10 else {
            return false
        }

        return ComicLanguageDetector.detectSpanishInLatinBubbles([output], chapterLanguageHint: nil)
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
        targetLanguage: Locale.Language,
        model: LocalLLMModel = .exaone4_1_2B_Q4
    ) -> String {
        if model.chatFormat == .hyMT2 {
            return ""
        }
        let targetName = targetLanguageDisplayName(for: targetLanguage)
        return "You are a professional \(sourceLanguage.displayName)-to-\(targetName) comic translator. "
            + "Translate accurately into natural, concise \(targetName) speech bubble dialogue. "
            + "Never output \(sourceLanguage.displayName), notes, or explanations."
    }

    private func translateChunk(
        _ chunk: [OCRTextBubble],
        sourceLanguage: ComicSourceLanguage,
        targetLanguage: Locale.Language,
        instructions: String,
        previousLines: [String]
    ) async throws -> [String] {
        guard chunk.count > 1 else {
            return try await translateIndividually(
                chunk,
                sourceLanguage: sourceLanguage,
                targetLanguage: targetLanguage,
                previousLines: previousLines
            )
        }

        let prompt = Self.buildBatchPrompt(
            bubbles: chunk,
            previousLines: previousLines,
            sourceLanguage: sourceLanguage,
            targetLanguage: targetLanguage,
            chatFormat: model.chatFormat
        )

        do {
            let response = try await LlamaCPPRuntime.shared.generate(
                model: model,
                systemPrompt: instructions,
                userPrompt: prompt,
                maxTokens: 512,
                temperature: 0
            )
            if let parsed = Self.parseBatchResponse(response, expectedCount: chunk.count),
               zip(chunk, parsed).allSatisfy({ bubble, translated in
                   !Self.isUntranslatedOutput(
                       translated,
                       originalText: bubble.text,
                       sourceLanguage: sourceLanguage,
                       targetLanguage: targetLanguage
                   )
               })
            {
                return parsed
            }
        } catch is CancellationError {
            throw CancellationError()
        } catch let error as ComicTranslationError {
            switch error {
                case .cancelled, .localModelNotDownloaded:
                    throw error
                default:
                    break
            }
        } catch {
            // Fall back to bubble-by-bubble translation.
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
        let singleInstructions = model.chatFormat == .hyMT2
            ? ""
            : "Translate \(sourceLanguage.displayName) into natural \(targetName). "
                + "Output only the \(targetName) translation."

        var translated: [String?] = []
        translated.reserveCapacity(chunk.count)
        var rollingContext = previousLines
        var succeededCount = 0
        var lastError: Error?

        for bubble in chunk {
            try Task.checkCancellation()
            do {
                if let validTranslation = try await translateSingleBubble(
                    bubble,
                    sourceLanguage: sourceLanguage,
                    targetLanguage: targetLanguage,
                    singleInstructions: singleInstructions,
                    rollingContext: rollingContext
                ) {
                    translated.append(validTranslation)
                    succeededCount += 1
                    rollingContext = Array((rollingContext + [validTranslation]).suffix(Self.maxContextLines))
                } else {
                    translated.append(nil)
                    lastError = ComicTranslationError.translationFailed(
                        "\(model.displayName) returned untranslated or empty \(sourceLanguage.displayName) text."
                    )
                }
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
                "\(model.displayName) failed to translate \(sourceLanguage.displayName) into \(targetName)."
            )
        }

        return zip(chunk, translated).map { bubble, text in
            text ?? bubble.text
        }
    }

    private func translateSingleBubble(
        _ bubble: OCRTextBubble,
        sourceLanguage: ComicSourceLanguage,
        targetLanguage: Locale.Language,
        singleInstructions: String,
        rollingContext: [String]
    ) async throws -> String? {
        let primaryPrompt = Self.buildSinglePrompt(
            bubble: bubble,
            previousLines: rollingContext,
            sourceLanguage: sourceLanguage,
            targetLanguage: targetLanguage,
            chatFormat: model.chatFormat,
            includeContext: true
        )
        let primaryResponse = try await LlamaCPPRuntime.shared.generate(
            model: model,
            systemPrompt: singleInstructions,
            userPrompt: primaryPrompt,
            maxTokens: 256,
            temperature: 0
        )
        let cleaned = Self.cleanSingleTranslation(primaryResponse)
        if !cleaned.isEmpty,
           !Self.isUntranslatedOutput(
               cleaned,
               originalText: bubble.text,
               sourceLanguage: sourceLanguage,
               targetLanguage: targetLanguage
           )
        {
            return cleaned
        }

        let retryPrompt = Self.buildSinglePrompt(
            bubble: bubble,
            previousLines: [],
            sourceLanguage: sourceLanguage,
            targetLanguage: targetLanguage,
            chatFormat: model.chatFormat,
            includeContext: false
        )
        let retryResponse = try await LlamaCPPRuntime.shared.generate(
            model: model,
            systemPrompt: singleInstructions,
            userPrompt: retryPrompt,
            maxTokens: 256,
            temperature: 0
        )
        let retryCleaned = Self.cleanSingleTranslation(retryResponse)
        guard !retryCleaned.isEmpty,
              !Self.isUntranslatedOutput(
                  retryCleaned,
                  originalText: bubble.text,
                  sourceLanguage: sourceLanguage,
                  targetLanguage: targetLanguage
              )
        else {
            return nil
        }
        return retryCleaned
    }

    static func buildBatchPrompt(
        bubbles: [OCRTextBubble],
        previousLines: [String],
        sourceLanguage: ComicSourceLanguage = .korean,
        targetLanguage: Locale.Language = Locale.Language(identifier: "en"),
        chatFormat: LocalLLMModel.ChatFormat = .exaone4
    ) -> String {
        let targetName = targetLanguageDisplayName(for: targetLanguage)
        var sections: [String] = []

        if !previousLines.isEmpty {
            let contextBody = previousLines
                .map { "- \(sanitizeLine($0))" }
                .joined(separator: "\n")
            if chatFormat == .hyMT2 {
                sections.append("[Background Information]\n\(contextBody)")
            } else {
                sections.append("Previous translated lines for reference only (do NOT repeat them):\n\(contextBody)")
            }
        }

        let numberedLines = bubbles.enumerated().map { index, bubble in
            "\(index + 1). \(sanitizeLine(bubble.text))"
        }.joined(separator: "\n")
        sections.append(
            "Translate these \(bubbles.count) \(sourceLanguage.displayName) comic speech bubbles "
                + "into natural \(targetName). Output ONLY the numbered \(targetName) translations "
                + "(1. to \(bubbles.count).) with no \(sourceLanguage.displayName) text or explanations:\n"
                + numberedLines
        )

        return sections.joined(separator: "\n\n")
    }

    static func buildSinglePrompt(
        bubble: OCRTextBubble,
        previousLines: [String],
        sourceLanguage: ComicSourceLanguage = .korean,
        targetLanguage: Locale.Language = Locale.Language(identifier: "en"),
        chatFormat: LocalLLMModel.ChatFormat = .exaone4,
        includeContext: Bool = true
    ) -> String {
        let targetName = targetLanguageDisplayName(for: targetLanguage)
        let effectiveContext = (includeContext && !previousLines.isEmpty) ? previousLines : []
        let sanitizedText = sanitizeLine(bubble.text)

        if chatFormat == .hyMT2 {
            if effectiveContext.isEmpty {
                return "Translate the following \(sourceLanguage.displayName) text into natural \(targetName). "
                    + "Note that you should only output the translated result without any additional explanation:\n\n"
                    + sanitizedText
            }
            let contextBody = effectiveContext
                .map { "- \(sanitizeLine($0))" }
                .joined(separator: "\n")
            return "[Background Information]\n\(contextBody)\n\n"
                + "Please translate the following \(sourceLanguage.displayName) comic line into natural \(targetName), "
                + "taking the provided background information into consideration. "
                + "Only output the translated result without any additional explanation.\n\n"
                + "[Source Text]\n\(sanitizedText)"
        }

        var sections: [String] = []
        if !effectiveContext.isEmpty {
            let contextBody = effectiveContext
                .map { "- \(sanitizeLine($0))" }
                .joined(separator: "\n")
            sections.append("Previous translated lines for reference only (do NOT repeat them):\n\(contextBody)")
        }
        sections.append(
            "Translate this \(sourceLanguage.displayName) line into natural \(targetName). "
                + "Output ONLY the \(targetName) translation, nothing else:\n\(sanitizedText)"
        )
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

    private static func normalizedComparisonText(_ text: String) -> String {
        let filtered = text.lowercased().unicodeScalars.filter { scalar in
            CharacterSet.letters.contains(scalar)
                || CharacterSet.decimalDigits.contains(scalar)
                || CharacterSet.whitespaces.contains(scalar)
        }
        return String(String.UnicodeScalarView(filtered))
            .split(whereSeparator: \.isWhitespace)
            .joined(separator: " ")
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
