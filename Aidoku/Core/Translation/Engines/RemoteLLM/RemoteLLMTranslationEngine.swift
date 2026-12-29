//
//  RemoteLLMTranslationEngine.swift
//  Aidoku
//
//  Created by Aidoku Contributors on 12/01/26.
//

import Foundation

/// Comic translation engine backed by a remote Ollama or OpenAI-compatible server (e.g. M1 Max Mac on LAN or Tailscale).
@available(iOS 18.0, *)
struct RemoteLLMTranslationEngine: ComicTranslationEngine {
    let serverURL: String
    let tailscaleURL: String
    let modelName: String
    let apiKey: String

    var id: String { "remote-llm-\(Self.sanitizedModelId(modelName))" }
    var displayName: String {
        let trimmed = modelName.trimmingCharacters(in: .whitespacesAndNewlines)
        return trimmed.isEmpty ? "Remote Server" : trimmed
    }

    private static let maxChunkSize = 12
    private static let maxContextLines = 6
    private static let maxContextPairs = 10
    private static let singleLeadingNumberRegex = try? NSRegularExpression(
        pattern: #"^\s*(?:\[\d+\]|\d+[\.\)\:])\s+"#
    )

    init(
        serverURL: String = AppSettings.translation.remoteURL.get(),
        tailscaleURL: String = AppSettings.translation.remoteTailscaleURL.get(),
        modelName: String = AppSettings.translation.remoteModel.get(),
        apiKey: String = AppSettings.translation.remoteAPIKey.get()
    ) {
        self.serverURL = serverURL
        self.tailscaleURL = tailscaleURL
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
        var rollingPairs = Array(context.previousPairs.suffix(Self.maxContextPairs))

        for startIndex in stride(from: 0, to: bubbles.count, by: Self.maxChunkSize) {
            try Task.checkCancellation()
            let endIndex = min(startIndex + Self.maxChunkSize, bubbles.count)
            let chunk = Array(bubbles[startIndex..<endIndex])
            let chunkLookahead: [String]
            if endIndex < bubbles.count {
                let nextEnd = min(endIndex + 2, bubbles.count)
                chunkLookahead = bubbles[endIndex..<nextEnd].filter { !$0.isArtworkBackdrop }.map(\.text)
            } else {
                chunkLookahead = Array(context.nextBubbles.prefix(2))
            }

            let chunkTranslations = try await translateChunk(
                chunk,
                sourceLanguage: resolvedSource,
                targetLanguage: targetLanguage,
                instructions: instructions,
                previousLines: rollingContext,
                previousPairs: rollingPairs,
                lookaheadBubbles: chunkLookahead,
                context: context
            )
            results.append(contentsOf: chunkTranslations)

            let validPairs = zip(chunk, chunkTranslations).compactMap { bubble, translated -> BilingualContextPair? in
                guard !LlamaCPPTranslationEngine.isUntranslatedOutput(
                    translated,
                    originalText: bubble.text,
                    sourceLanguage: resolvedSource,
                    targetLanguage: targetLanguage
                ), ComicTranslationService.isDialogueContextCandidate(
                    source: bubble.text,
                    translated: translated,
                    isArtworkBackdrop: bubble.isArtworkBackdrop
                ) else {
                    return nil
                }
                return BilingualContextPair(source: bubble.text, translated: translated)
            }
            rollingContext = Array((rollingContext + validPairs.map(\.translated)).suffix(Self.maxContextLines))
            rollingPairs = Array((rollingPairs + validPairs).suffix(Self.maxContextPairs))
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
                "Preserve exact speaker/subject/gender direction, Korean honorifics, colloquial endings (-래도, -는데, -잖아, -네), slang, adult/explicit dialogue accurately without softening or literalizing, and connect split sentences across bubbles."
            case .japanese:
                "Resolve omitted Japanese subjects, sentence-ending particles, slang, and sound effects into natural dialogue without softening."
            case .chineseSimplified, .chineseTraditional:
                "Translate Chinese colloquial phrasing, idioms, slang, and conversational particles into natural dialogue."
            case .spanish:
                "Preserve Spanish informal speech, idioms, slang, and omitted subject pronouns accurately without softening."
        }

        return "You are a senior \(sourceLanguage.displayName)-to-\(targetName) comic/manga/manhwa localization translator. "
            + "Translate speech bubbles into natural, idiomatic, concise \(targetName) comic dialogue that fits inside speech bubbles. "
            + "\(languageGuidance) Silently repair minor OCR typos. "
            + "Output ONLY the numbered \(targetName) translations (1. to N.) matching the input count. "
            + "Never output \(sourceLanguage.displayName), notes, explanations, or markdown asterisks around sound effects."
    }

    // swiftlint:disable:next function_parameter_count
    static func buildBatchPrompt(
        bubbles: [OCRTextBubble],
        previousLines: [String],
        sourceLanguage: ComicSourceLanguage = .korean,
        targetLanguage: Locale.Language = Locale.Language(identifier: "en"),
        previousPairs: [BilingualContextPair] = [],
        lookaheadBubbles: [String] = [],
        mangaTitle: String? = nil,
        mangaGenres: [String] = [],
        glossaryTerms: [String] = []
    ) -> String {
        let targetName = targetLanguageDisplayName(for: targetLanguage)
        var sections: [String] = []

        appendMetadataAndContext(
            into: &sections,
            mangaTitle: mangaTitle,
            mangaGenres: mangaGenres,
            glossaryTerms: glossaryTerms,
            previousPairs: previousPairs,
            previousLines: previousLines
        )

        let numberedLines = bubbles.enumerated().map { index, bubble in
            "\(index + 1). \(sanitizeLine(bubble.text))"
        }.joined(separator: "\n")
        sections.append(
            "Translate these \(bubbles.count) \(sourceLanguage.displayName) comic speech bubbles "
                + "into natural \(targetName) (output ONLY 1. to \(bubbles.count).):\n\(numberedLines)"
        )

        let lookaheadLines = lookaheadBubbles.prefix(2).map { sanitizeLine($0) }.filter { !$0.isEmpty }
        if !lookaheadLines.isEmpty {
            sections.append(
                "Upcoming next bubbles (context ONLY — do NOT translate or merge their meaning into the current bubbles):\n"
                    + lookaheadLines.map { "- \($0)" }.joined(separator: "\n")
            )
        }

        return sections.joined(separator: "\n\n")
    }

    // swiftlint:disable:next function_parameter_count
    static func buildSinglePrompt(
        bubble: OCRTextBubble,
        previousLines: [String],
        sourceLanguage: ComicSourceLanguage = .korean,
        targetLanguage: Locale.Language = Locale.Language(identifier: "en"),
        includeContext: Bool = true,
        previousPairs: [BilingualContextPair] = [],
        lookaheadBubbles: [String] = [],
        mangaTitle: String? = nil,
        mangaGenres: [String] = [],
        glossaryTerms: [String] = []
    ) -> String {
        let targetName = targetLanguageDisplayName(for: targetLanguage)
        let sanitizedText = sanitizeLine(bubble.text)

        var sections: [String] = []
        if includeContext {
            appendMetadataAndContext(
                into: &sections,
                mangaTitle: mangaTitle,
                mangaGenres: mangaGenres,
                glossaryTerms: glossaryTerms,
                previousPairs: previousPairs,
                previousLines: previousLines
            )
        }
        sections.append(
            "Translate this \(sourceLanguage.displayName) comic speech bubble into natural \(targetName). "
                + "Output ONLY the \(targetName) translation with no numbering or notes:\n\(sanitizedText)"
        )
        if includeContext {
            let lookaheadLines = lookaheadBubbles.prefix(2).map { sanitizeLine($0) }.filter { !$0.isEmpty }
            if !lookaheadLines.isEmpty {
                sections.append(
                    "Upcoming next bubbles (context ONLY — do NOT translate or merge their meaning into the current bubbles):\n"
                        + lookaheadLines.map { "- \($0)" }.joined(separator: "\n")
                )
            }
        }
        return sections.joined(separator: "\n\n")
    }

    // swiftlint:disable:next function_parameter_count
    private static func appendMetadataAndContext(
        into sections: inout [String],
        mangaTitle: String?,
        mangaGenres: [String],
        glossaryTerms: [String],
        previousPairs: [BilingualContextPair],
        previousLines: [String]
    ) {
        let cleanTitle = sanitizeLine(mangaTitle ?? "")
        let cleanGenres = mangaGenres.prefix(5).map { sanitizeLine($0) }.filter { !$0.isEmpty }
        if !cleanTitle.isEmpty || !cleanGenres.isEmpty {
            var meta = cleanTitle.isEmpty ? "Series: Unknown" : "Series: \(cleanTitle)"
            if !cleanGenres.isEmpty {
                meta += " | Genres: \(cleanGenres.joined(separator: ", "))"
            }
            sections.append(meta)
        }

        let cleanGlossary = glossaryTerms.prefix(10).map { sanitizeLine($0) }.filter { !$0.isEmpty }
        if !cleanGlossary.isEmpty {
            sections.append(
                "Series Glossary (keep consistent):\n" + cleanGlossary.map { "- \($0)" }.joined(separator: "\n")
            )
        }

        let pairLines = previousPairs.suffix(maxContextPairs).compactMap { pair -> String? in
            let s = sanitizeLine(pair.source)
            let e = sanitizeLine(pair.translated)
            guard !s.isEmpty, !e.isEmpty else { return nil }
            return "- \(s) => \(e)"
        }
        if !pairLines.isEmpty {
            sections.append("Recent dialogue for reference only (do NOT repeat):\n" + pairLines.joined(separator: "\n"))
        } else if !previousLines.isEmpty {
            let contextBody = previousLines
                .map { "- \(sanitizeLine($0))" }
                .joined(separator: "\n")
            sections.append("Previous translated lines for reference only (do NOT repeat them):\n\(contextBody)")
        }
    }

    // swiftlint:disable:next function_parameter_count
    private func translateChunk(
        _ chunk: [OCRTextBubble],
        sourceLanguage: ComicSourceLanguage,
        targetLanguage: Locale.Language,
        instructions: String,
        previousLines: [String],
        previousPairs: [BilingualContextPair],
        lookaheadBubbles: [String],
        context: PageTranslationContext
    ) async throws -> [String] {
        guard chunk.count > 1 else {
            return try await translateIndividually(
                chunk,
                sourceLanguage: sourceLanguage,
                targetLanguage: targetLanguage,
                previousLines: previousLines,
                previousPairs: previousPairs,
                lookaheadBubbles: lookaheadBubbles,
                context: context
            )
        }

        let prompt = Self.buildBatchPrompt(
            bubbles: chunk,
            previousLines: previousLines,
            sourceLanguage: sourceLanguage,
            targetLanguage: targetLanguage,
            previousPairs: previousPairs,
            lookaheadBubbles: lookaheadBubbles,
            mangaTitle: context.mangaTitle,
            mangaGenres: context.mangaGenres,
            glossaryTerms: context.glossaryTerms
        )

        let rawResponse = try await RemoteLLMClient.sendChat(
            baseURL: serverURL,
            tailscaleURL: tailscaleURL,
            model: modelName,
            apiKey: apiKey,
            systemPrompt: instructions,
            userPrompt: prompt,
            maxTokens: 768,
            temperature: 0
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
            previousLines: previousLines,
            previousPairs: previousPairs,
            lookaheadBubbles: lookaheadBubbles,
            context: context
        )
    }

    // swiftlint:disable:next function_parameter_count
    private func translateIndividually(
        _ chunk: [OCRTextBubble],
        sourceLanguage: ComicSourceLanguage,
        targetLanguage: Locale.Language,
        previousLines: [String],
        previousPairs: [BilingualContextPair],
        lookaheadBubbles: [String],
        context: PageTranslationContext
    ) async throws -> [String] {
        let targetName = Self.targetLanguageDisplayName(for: targetLanguage)
        let singleInstructions =
            "You are a senior \(sourceLanguage.displayName)-to-\(targetName) comic localization translator. "
            + "Translate into natural, concise, uncensored \(targetName) speech bubble dialogue preserving speaker direction and slang. "
            + "Output ONLY the \(targetName) translation with no numbering, \(sourceLanguage.displayName) text, or explanations."

        var translated: [String?] = []
        translated.reserveCapacity(chunk.count)
        var rollingContext = previousLines
        var rollingPairs = previousPairs
        var succeededCount = 0
        var lastError: Error?

        for (index, bubble) in chunk.enumerated() {
            try Task.checkCancellation()
            let nextForBubble: [String]
            if index + 1 < chunk.count {
                nextForBubble = chunk[(index + 1)..<min(index + 3, chunk.count)]
                    .filter { !$0.isArtworkBackdrop }
                    .map(\.text)
            } else {
                nextForBubble = Array(lookaheadBubbles.prefix(2))
            }
            do {
                if let validTranslation = try await translateSingleBubble(
                    bubble,
                    sourceLanguage: sourceLanguage,
                    targetLanguage: targetLanguage,
                    singleInstructions: singleInstructions,
                    rollingContext: rollingContext,
                    rollingPairs: rollingPairs,
                    lookaheadBubbles: nextForBubble,
                    context: context
                ) {
                    translated.append(validTranslation)
                    succeededCount += 1
                    if ComicTranslationService.isDialogueContextCandidate(
                        source: bubble.text,
                        translated: validTranslation,
                        isArtworkBackdrop: bubble.isArtworkBackdrop
                    ) {
                        rollingContext = Array((rollingContext + [validTranslation]).suffix(Self.maxContextLines))
                        rollingPairs = Array(
                            (rollingPairs + [BilingualContextPair(source: bubble.text, translated: validTranslation)])
                                .suffix(Self.maxContextPairs)
                        )
                    }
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

    // swiftlint:disable:next function_parameter_count
    private func translateSingleBubble(
        _ bubble: OCRTextBubble,
        sourceLanguage: ComicSourceLanguage,
        targetLanguage: Locale.Language,
        singleInstructions: String,
        rollingContext: [String],
        rollingPairs: [BilingualContextPair],
        lookaheadBubbles: [String],
        context: PageTranslationContext
    ) async throws -> String? {
        let primaryPrompt = Self.buildSinglePrompt(
            bubble: bubble,
            previousLines: rollingContext,
            sourceLanguage: sourceLanguage,
            targetLanguage: targetLanguage,
            includeContext: true,
            previousPairs: rollingPairs,
            lookaheadBubbles: lookaheadBubbles,
            mangaTitle: context.mangaTitle,
            mangaGenres: context.mangaGenres,
            glossaryTerms: context.glossaryTerms
        )
        let primaryResponse = try await RemoteLLMClient.sendChat(
            baseURL: serverURL,
            tailscaleURL: tailscaleURL,
            model: modelName,
            apiKey: apiKey,
            systemPrompt: singleInstructions,
            userPrompt: primaryPrompt,
            maxTokens: 256,
            temperature: 0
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
            tailscaleURL: tailscaleURL,
            model: modelName,
            apiKey: apiKey,
            systemPrompt: "Output ONLY the \(targetName) translation.",
            userPrompt: retryPrompt,
            maxTokens: 256,
            temperature: 0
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
