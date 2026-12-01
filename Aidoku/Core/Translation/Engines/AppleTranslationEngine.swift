//
//  AppleTranslationEngine.swift
//  Aidoku
//
//  Created by Aidoku Contributors on 11/30/26.
//

#if canImport(Translation)
import Foundation
import Translation

/// On-device neural machine translation engine backed by Apple's `Translation` framework.
@available(iOS 18.0, *)
struct AppleTranslationEngine: ComicTranslationEngine {
    let id = "apple-translation"
    let displayName = "Apple Translate"

    func translate(
        bubbles: [OCRTextBubble],
        sourceLanguage: Locale.Language,
        targetLanguage: Locale.Language,
        context: PageTranslationContext
    ) async throws -> [String] {
        try Task.checkCancellation()

        let availability = LanguageAvailability()
        let status = await availability.status(from: sourceLanguage, to: targetLanguage)

        switch status {
            case .unsupported:
                throw ComicTranslationError.unsupportedLanguagePair
            case .supported:
                throw ComicTranslationError.languagePackNotInstalled(
                    ComicSourceLanguage.from(localeLanguage: sourceLanguage) ?? .korean
                )
            case .installed:
                guard !bubbles.isEmpty else { return [] }
                let texts = bubbles.map(\.text)

                if #available(iOS 26.0, *) {
                    do {
                        let session = TranslationSession(installedSource: sourceLanguage, target: targetLanguage)
                        return try await session.translateInOrder(texts)
                    } catch {
                        throw ComicTranslationError.mapped(from: error, sourceLanguage: sourceLanguage)
                    }
                } else {
                    return try await TranslationSessionBridge.shared.translateWithHostedSession(
                        texts: texts,
                        source: sourceLanguage,
                        target: targetLanguage
                    )
                }
            @unknown default:
                throw ComicTranslationError.unsupportedLanguagePair
        }
    }
}

@available(iOS 18.0, *)
extension TranslationSession {
    func translateInOrder(_ texts: [String]) async throws -> [String] {
        let nonEmptyEntries = texts.enumerated().filter {
            !$0.element.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
        }
        guard !nonEmptyEntries.isEmpty else { return texts }

        let requests = nonEmptyEntries.map { index, text in
            TranslationSession.Request(sourceText: text, clientIdentifier: String(index))
        }
        let responses = try await translations(from: requests)

        var ordered = [String?](repeating: nil, count: texts.count)
        var unmatched: [TranslationSession.Response] = []

        for response in responses {
            if let identifier = response.clientIdentifier,
               let index = Int(identifier),
               ordered.indices.contains(index) {
                ordered[index] = response.targetText
            } else {
                unmatched.append(response)
            }
        }

        if !unmatched.isEmpty {
            let remainingIndices = nonEmptyEntries.map(\.offset).filter { ordered[$0] == nil }
            for (index, response) in zip(remainingIndices, unmatched) {
                ordered[index] = response.targetText
            }
        }

        return ordered.enumerated().map { index, translated in
            translated ?? texts[index]
        }
    }
}

@available(iOS 18.0, *)
extension ComicTranslationError {
    static func mapped(from error: Error, sourceLanguage: Locale.Language? = nil) -> Error {
        if error is CancellationError || error is ComicTranslationError {
            return error
        }
        switch error {
            case TranslationError.unsupportedSourceLanguage,
                 TranslationError.unsupportedTargetLanguage,
                 TranslationError.unsupportedLanguagePairing:
                return ComicTranslationError.unsupportedLanguagePair
            default:
                if #available(iOS 26.0, *) {
                    if case TranslationError.notInstalled = error {
                        return ComicTranslationError.languagePackNotInstalled(
                            sourceLanguage.flatMap(ComicSourceLanguage.from(localeLanguage:)) ?? .korean
                        )
                    }
                    if case TranslationError.alreadyCancelled = error {
                        return CancellationError()
                    }
                }
                return ComicTranslationError.translationFailed(error.localizedDescription)
        }
    }
}
#endif
