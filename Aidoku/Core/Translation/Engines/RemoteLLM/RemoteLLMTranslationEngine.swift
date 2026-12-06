//
//  RemoteLLMTranslationEngine.swift
//  Aidoku
//
//  Created by Aidoku Contributors on 12/01/26.
//

import Foundation

/// Comic translation engine backed by a remote Ollama or OpenAI-compatible server (e.g. M1 Max Mac on LAN).
@available(iOS 18.0, *)
struct RemoteLLMTranslationEngine: ComicTranslationEngine {
    let serverURL: String
    let modelName: String
    let apiKey: String

    var id: String { "remote-llm-\(Self.sanitizedModelId(modelName))" }
    var displayName: String {
        let trimmed = modelName.trimmingCharacters(in: .whitespacesAndNewlines)
        return trimmed.isEmpty ? "Remote Server" : trimmed
    }

    private static let maxChunkSize = 12
    private static let maxContextLines = 5
    private static let singleLeadingNumberRegex = try? NSRegularExpression(
        pattern: #"^\s*(?:\[\d+\]|\d+[\.\)\:])\s+"#
    )

    init(
        serverURL: String = AppSettings.translation.remoteURL.get(),
        modelName: String = AppSettings.translation.remoteModel.get(),
        apiKey: String = AppSettings.translation.remoteAPIKey.get()
    ) {
        self.serverURL = serverURL
        self.modelName = modelName
        self.apiKey = apiKey
    }

    static func sanitizedModelId(_ modelName: String) -> String {
        let lowered = modelName
            .trimmingCharacters(in: .whitespacesAndNewlines)
            .lowercased()
        let allowed = lowered.map { character -> Character in
            if character.isASCII && (character.isLetter || character.isNumber || character == "." || character == "-") {
                return character
            }
            return "-"
        }
        let collapsed = String(allowed)
            .trimmingCharacters(in: CharacterSet(charactersIn: "-"))
        return collapsed.isEmpty ? "default" : collapsed
    }

    func translate(
        bubbles: [OCRTextBubble],
        sourceLanguage: Locale.Language,
        targetLanguage: Locale.Language,
        context: PageTranslationContext
    ) async throws -> [String] {
        try Task.checkCancellation()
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

            let validContextLines = zip(chunk, chunkTranslations).compactMap { bubble, translated in
                LlamaCPPTranslationEngine.isUntranslatedOutput(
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

    static func buildInstructions(
        sourceLanguage: ComicSourceLanguage,
        targetLanguage: Locale.Language
    ) -> String {
        let targetName = targetLanguageDisplayName(for: targetLanguage)
        let languageGuidance = switch sourceLanguage {
            case .korean:
                "Respect Korean honorifics, speech levels, slang, idioms (e.g. 비위 맞추다, 10억), and omitted subjects."
            case .japanese:
                "Resolve omitted Japanese subjects, sentence-ending particles, and sound effects into natural dialogue."
            case .chineseSimplified, .chineseTraditional:
                "Translate Chinese colloquial phrasing, idioms, and conversational particles into natural dialogue."
            case .spanish:
                "Preserve Spanish informal speech, idioms, and omitted subject pronouns naturally."
        }

        return "You are a professional \(sourceLanguage.displayName)-to-\(targetName) comic/manga/manhwa translator. "
            + "Translate speech bubbles into natural, idiomatic, concise \(targetName) comic dialogue that fits inside bubbles. "
            + "\(languageGuidance) "
            + "Output ONLY the numbered \(targetName) translations (1. to N.) matching the input count. "
            + "Never output \(sourceLanguage.displayName), notes, or explanations."
    }

    static func buildBatchPrompt(
        bubbles: [OCRTextBubble],
        previousLines: [String],
        sourceLanguage: ComicSourceLanguage = .korean,
        targetLanguage: Locale.Language = Locale.Language(identifier: "en")
    ) -> String {
        let targetName = targetLanguageDisplayName(for: targetLanguage)
        var sections: [String] = []

        if !previousLines.isEmpty {
            let contextBody = previousLines
                .map { "- \(sanitizeLine($0))" }
                .joined(separator: "\n")
            sections.append("Previous translated lines for reference only (do NOT repeat them):\n\(contextBody)")
        }

        let numberedLines = bubbles.enumerated().map { index, bubble in
            "\(index + 1). \(sanitizeLine(bubble.text))"
        }.joined(separator: "\n")
        sections.append(
            "Translate these \(bubbles.count) \(sourceLanguage.displayName) comic speech bubbles "
                + "into natural \(targetName) (1. to \(bubbles.count).):\n\(numberedLines)"
        )

        return sections.joined(separator: "\n\n")
    }

    static func buildSinglePrompt(
        bubble: OCRTextBubble,
        previousLines: [String],
        sourceLanguage: ComicSourceLanguage = .korean,
        targetLanguage: Locale.Language = Locale.Language(identifier: "en"),
        includeContext: Bool = true
    ) -> String {
        let targetName = targetLanguageDisplayName(for: targetLanguage)
        let effectiveContext = (includeContext && !previousLines.isEmpty) ? previousLines : []
        let sanitizedText = sanitizeLine(bubble.text)

        var sections: [String] = []
        if !effectiveContext.isEmpty {
            let contextBody = effectiveContext
                .map { "- \(sanitizeLine($0))" }
                .joined(separator: "\n")
            sections.append("Previous translated lines for reference only (do NOT repeat them):\n\(contextBody)")
        }
        sections.append(
            "Translate this \(sourceLanguage.displayName) comic speech bubble into natural \(targetName). "
                + "Output ONLY the \(targetName) translation with no numbering or notes:\n\(sanitizedText)"
        )
        return sections.joined(separator: "\n\n")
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
            targetLanguage: targetLanguage
        )

        let rawResponse = try await RemoteLLMClient.sendChat(
            baseURL: serverURL,
            model: modelName,
            apiKey: apiKey,
            systemPrompt: instructions,
            userPrompt: prompt,
            maxTokens: 768,
            temperature: 0.1
        )
        let stripped = Self.stripCodeFences(rawResponse)
        if let parsed = LlamaCPPTranslationEngine.parseBatchResponse(stripped, expectedCount: chunk.count),
           zip(chunk, parsed).allSatisfy({ bubble, translated in
               !LlamaCPPTranslationEngine.isUntranslatedOutput(
                   translated,
                   originalText: bubble.text,
                   sourceLanguage: sourceLanguage,
                   targetLanguage: targetLanguage
               )
           })
        {
            return parsed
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
        let singleInstructions =
            "You are a professional \(sourceLanguage.displayName)-to-\(targetName) comic translator. "
            + "Translate into natural, concise \(targetName) speech bubble dialogue. "
            + "Output ONLY the \(targetName) translation with no numbering, \(sourceLanguage.displayName) text, or explanations."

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
                        "\(displayName) returned untranslated or empty \(sourceLanguage.displayName) text."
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
                "\(displayName) failed to translate \(sourceLanguage.displayName) into \(targetName)."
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
            includeContext: true
        )
        let primaryResponse = try await RemoteLLMClient.sendChat(
            baseURL: serverURL,
            model: modelName,
            apiKey: apiKey,
            systemPrompt: singleInstructions,
            userPrompt: primaryPrompt,
            maxTokens: 256,
            temperature: 0.1
        )
        let cleaned = Self.cleanSingleTranslation(primaryResponse)
        if !cleaned.isEmpty,
           !LlamaCPPTranslationEngine.isUntranslatedOutput(
               cleaned,
               originalText: bubble.text,
               sourceLanguage: sourceLanguage,
               targetLanguage: targetLanguage
           )
        {
            return cleaned
        }

        let targetName = Self.targetLanguageDisplayName(for: targetLanguage)
        let retryPrompt = "Translate from \(sourceLanguage.displayName) to \(targetName):\n"
            + Self.sanitizeLine(bubble.text)
        let retryResponse = try await RemoteLLMClient.sendChat(
            baseURL: serverURL,
            model: modelName,
            apiKey: apiKey,
            systemPrompt: "Output ONLY the \(targetName) translation.",
            userPrompt: retryPrompt,
            maxTokens: 256,
            temperature: 0.1
        )
        let retryCleaned = Self.cleanSingleTranslation(retryResponse)
        guard !retryCleaned.isEmpty,
              !LlamaCPPTranslationEngine.isUntranslatedOutput(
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

    private static func stripCodeFences(_ raw: String) -> String {
        let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        guard trimmed.hasPrefix("```") else { return trimmed }
        var lines = trimmed.components(separatedBy: .newlines)
        if !lines.isEmpty, lines[0].trimmingCharacters(in: .whitespaces).hasPrefix("```") {
            lines.removeFirst()
        }
        if !lines.isEmpty, lines[lines.count - 1].trimmingCharacters(in: .whitespaces) == "```" {
            lines.removeLast()
        }
        return lines.joined(separator: "\n")
    }

    private static func cleanSingleTranslation(_ raw: String) -> String {
        var cleaned = LlamaCPPTranslationEngine.stripReasoningTags(stripCodeFences(raw))
        if let singleLeadingNumberRegex {
            let range = NSRange(cleaned.startIndex..<cleaned.endIndex, in: cleaned)
            cleaned = singleLeadingNumberRegex.stringByReplacingMatches(in: cleaned, range: range, withTemplate: "")
        }
        return cleaned.trimmingCharacters(in: .whitespacesAndNewlines)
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
