//
//  FoundationModelsTranslationEngine.swift
//  Aidoku
//
//  Created by Aidoku Contributors on 11/30/26.
//

#if canImport(FoundationModels)
import Foundation
import FoundationModels

@available(iOS 26.0, *)
@Generable
struct ComicBubbleTranslationBatch: Sendable {
    @Guide(
        description: "Natural, concise English comic dialogue translations in the exact same count and order as the numbered comic speech bubbles."
    )
    var translations: [String]
}

@available(iOS 26.0, *)
@Generable
private struct ComicBubbleSingleTranslation: Sendable {
    @Guide(description: "A single natural, concise English comic dialogue translation without numbering or extra commentary.")
    var translation: String
}

/// On-device Apple Intelligence translation engine using FoundationModels guided generation.
@available(iOS 26.0, *)
struct FoundationModelsTranslationEngine: ComicTranslationEngine {
    let id = "apple-intelligence"
    let displayName = "On-Device LLM"

    private static let maxChunkSize = 10
    private static let maxContextLines = 3

    func translate(
        bubbles: [OCRTextBubble],
        sourceLanguage: Locale.Language,
        targetLanguage: Locale.Language,
        context: PageTranslationContext
    ) async throws -> [String] {
        try Task.checkCancellation()

        let model = SystemLanguageModel(useCase: .general, guardrails: .permissiveContentTransformations)
        try ensureModelAvailable(model)

        guard !bubbles.isEmpty else { return [] }

        let instructions = buildInstructions(sourceLanguage: sourceLanguage, targetLanguage: targetLanguage)
        var results: [String] = []
        results.reserveCapacity(bubbles.count)

        var rollingContext = Array(context.previousBubbles.suffix(Self.maxContextLines))

        for startIndex in stride(from: 0, to: bubbles.count, by: Self.maxChunkSize) {
            try Task.checkCancellation()
            let endIndex = min(startIndex + Self.maxChunkSize, bubbles.count)
            let chunk = Array(bubbles[startIndex..<endIndex])

            let chunkTranslations = try await translateChunk(
                chunk,
                model: model,
                instructions: instructions,
                previousLines: rollingContext
            )
            results.append(contentsOf: chunkTranslations)
            rollingContext = Array((rollingContext + chunkTranslations).suffix(Self.maxContextLines))
        }

        return results
    }

    private func ensureModelAvailable(_ model: SystemLanguageModel) throws {
        switch model.availability {
            case .available:
                return
            case let .unavailable(reason):
                switch reason {
                    case .appleIntelligenceNotEnabled:
                        throw ComicTranslationError.appleIntelligenceUnavailable(
                            "Apple Intelligence is not enabled on this device."
                        )
                    case .modelNotReady:
                        throw ComicTranslationError.appleIntelligenceUnavailable(
                            "The on-device Apple Intelligence model is still preparing."
                        )
                    case .deviceNotEligible:
                        throw ComicTranslationError.appleIntelligenceUnavailable(
                            "This device is not eligible for Apple Intelligence."
                        )
                    @unknown default:
                        throw ComicTranslationError.appleIntelligenceUnavailable(
                            "Apple Intelligence is currently unavailable."
                        )
                }
        }
    }

    private func translateChunk(
        _ chunk: [OCRTextBubble],
        model: SystemLanguageModel,
        instructions: String,
        previousLines: [String]
    ) async throws -> [String] {
        let prompt = buildBatchPrompt(bubbles: chunk, previousLines: previousLines)

        do {
            let session = LanguageModelSession(model: model, instructions: instructions)
            let response = try await session.respond(
                to: prompt,
                generating: ComicBubbleTranslationBatch.self,
                options: GenerationOptions(temperature: 0.2)
            )
            let cleaned = response.content.translations.map(Self.cleanTranslation)
            if cleaned.count == chunk.count && cleaned.allSatisfy({ !$0.isEmpty }) {
                return cleaned
            }
        } catch is CancellationError {
            throw CancellationError()
        } catch let generationError as LanguageModelSession.GenerationError {
            if case .assetsUnavailable = generationError {
                throw ComicTranslationError.appleIntelligenceUnavailable(generationError.localizedDescription)
            }
            // Fall through to single-bubble retry for multi-item chunks on decoding or context-size errors.
            if chunk.count == 1 {
                throw ComicTranslationError.translationFailed(generationError.localizedDescription)
            }
        } catch {
            if chunk.count == 1 {
                throw ComicTranslationError.translationFailed(error.localizedDescription)
            }
        }

        guard chunk.count > 1 else {
            throw ComicTranslationError.translationFailed(
                "On-device LLM returned an empty or mismatched translation."
            )
        }

        return try await translateIndividually(
            chunk,
            model: model,
            instructions: instructions,
            previousLines: previousLines
        )
    }

    private func translateIndividually(
        _ chunk: [OCRTextBubble],
        model: SystemLanguageModel,
        instructions: String,
        previousLines: [String]
    ) async throws -> [String] {
        var translated: [String?] = []
        translated.reserveCapacity(chunk.count)
        var rollingContext = previousLines
        var succeededCount = 0
        var lastError: Error?

        for bubble in chunk {
            try Task.checkCancellation()
            let prompt = buildSinglePrompt(bubble: bubble, previousLines: rollingContext)
            do {
                let session = LanguageModelSession(model: model, instructions: instructions)
                let response = try await session.respond(
                    to: prompt,
                    generating: ComicBubbleSingleTranslation.self,
                    options: GenerationOptions(temperature: 0.2)
                )
                let cleaned = Self.cleanTranslation(response.content.translation)
                guard !cleaned.isEmpty else {
                    translated.append(nil)
                    lastError = ComicTranslationError.translationFailed(
                        "On-device LLM returned an empty comic bubble translation."
                    )
                    continue
                }
                translated.append(cleaned)
                succeededCount += 1
                rollingContext = Array((rollingContext + [cleaned]).suffix(Self.maxContextLines))
            } catch is CancellationError {
                throw CancellationError()
            } catch let generationError as LanguageModelSession.GenerationError {
                translated.append(nil)
                if case .assetsUnavailable = generationError {
                    lastError = ComicTranslationError.appleIntelligenceUnavailable(generationError.localizedDescription)
                } else {
                    lastError = ComicTranslationError.translationFailed(generationError.localizedDescription)
                }
            } catch let error as ComicTranslationError {
                if case .cancelled = error {
                    throw error
                }
                translated.append(nil)
                lastError = error
            } catch {
                translated.append(nil)
                lastError = ComicTranslationError.translationFailed(error.localizedDescription)
            }
        }

        guard succeededCount > 0 else {
            throw lastError ?? ComicTranslationError.translationFailed(
                "On-device LLM failed to translate all bubbles in chunk."
            )
        }

        return zip(chunk, translated).map { bubble, text in
            text ?? bubble.text
        }
    }

    private func buildInstructions(
        sourceLanguage: Locale.Language,
        targetLanguage: Locale.Language
    ) -> String {
        let sourceName = Self.languageDisplayName(for: sourceLanguage, fallback: "Source")
        let targetName = Self.languageDisplayName(for: targetLanguage, fallback: "English")
        return """
        You are translating \(sourceName) comic/manga/manhwa/webtoon speech bubbles into natural \(targetName) comic dialogue.
        Preserve the speaker's tone, emotion, casual slang, and sound effects naturally.
        Keep each line concise so it fits comfortably inside a comic speech bubble.
        Do not add explanations, translator notes, or numbering prefixes.
        Return one translation per input bubble in the exact same count and order.
        """
    }

    private func buildBatchPrompt(bubbles: [OCRTextBubble], previousLines: [String]) -> String {
        var sections: [String] = []

        if !previousLines.isEmpty {
            let contextBody = previousLines
                .map { "- \(Self.sanitizeLine($0))" }
                .joined(separator: "\n")
            sections.append("Previous lines:\n\(contextBody)")
        }

        let numberedLines = bubbles.enumerated().map { index, bubble in
            "\(index + 1). \(Self.sanitizeLine(bubble.text))"
        }.joined(separator: "\n")
        sections.append("Translate these \(bubbles.count) comic bubbles in exact order:\n\(numberedLines)")

        return sections.joined(separator: "\n\n")
    }

    private func buildSinglePrompt(bubble: OCRTextBubble, previousLines: [String]) -> String {
        var sections: [String] = []

        if !previousLines.isEmpty {
            let contextBody = previousLines
                .map { "- \(Self.sanitizeLine($0))" }
                .joined(separator: "\n")
            sections.append("Previous lines:\n\(contextBody)")
        }

        sections.append("Translate this single comic bubble:\n\(Self.sanitizeLine(bubble.text))")
        return sections.joined(separator: "\n\n")
    }

    private static func languageDisplayName(for language: Locale.Language, fallback: String) -> String {
        let englishLocale = Locale(identifier: "en")
        return englishLocale.localizedString(forIdentifier: language.minimalIdentifier) ?? fallback
    }

    private static func sanitizeLine(_ text: String) -> String {
        text
            .replacingOccurrences(of: "\n", with: " ")
            .trimmingCharacters(in: .whitespacesAndNewlines)
    }

    private static func cleanTranslation(_ text: String) -> String {
        var cleaned = text.trimmingCharacters(in: .whitespacesAndNewlines)
        if let prefixRange = cleaned.range(of: #"^\s*\d+[.):]\s+"#, options: .regularExpression) {
            cleaned.removeSubrange(prefixRange)
            cleaned = cleaned.trimmingCharacters(in: .whitespacesAndNewlines)
        }
        return cleaned
    }
}
#endif
