//
//  ComicTranslationService.swift
//  Aidoku
//
//  Created by Aidoku Contributors on 11/30/26.
//

import UIKit
#if canImport(FoundationModels)
import FoundationModels
#endif

/// Coordinates OCR extraction, caching, engine selection, and automatic fallback for comic pages.
@available(iOS 18.0, *)
actor ComicTranslationService {
    static let shared = ComicTranslationService()

    private let cache: ComicTranslationCache
    private let llmAvailabilityProvider: @Sendable () -> Bool
    private let primaryEngineBuilder: (@Sendable (TranslationEngineMode) -> (
        primary: any ComicTranslationEngine,
        fallback: (any ComicTranslationEngine)?
    ))?

    init(
        cache: ComicTranslationCache = .shared,
        llmAvailabilityProvider: (@Sendable () -> Bool)? = nil,
        primaryEngineBuilder: (@Sendable (TranslationEngineMode) -> (
            primary: any ComicTranslationEngine,
            fallback: (any ComicTranslationEngine)?
        ))? = nil
    ) {
        self.cache = cache
        self.llmAvailabilityProvider = llmAvailabilityProvider ?? { Self.defaultIsLLMAvailable() }
        self.primaryEngineBuilder = primaryEngineBuilder
    }

    nonisolated func cacheKey(for pageIdentifier: String, mode: TranslationEngineMode) -> String {
        let (primary, _) = resolveEngines(for: mode)
        return ComicTranslationCache.makeCacheKey(
            pageIdentifier: pageIdentifier,
            engineId: primary.id,
            sourceLanguage: "auto"
        )
    }

    func translatePage(
        image: UIImage,
        context: PageTranslationContext,
        mode: TranslationEngineMode,
        forceRefresh: Bool = false
    ) async throws -> PageTranslationResult {
        try Task.checkCancellation()

        let (primary, fallback) = resolveEngines(for: mode)
        let primaryKey = ComicTranslationCache.makeCacheKey(
            pageIdentifier: context.pageIdentifier,
            engineId: primary.id,
            sourceLanguage: "auto"
        )

        if !forceRefresh, let cached = await cache.result(forKey: primaryKey) {
            return cached
        }

        let extracted = try await KoreanComicOCR.extractPage(
            from: image,
            chapterLanguageHint: context.chapterLanguage,
            readingRightToLeft: context.readingRightToLeft
        )
        try Task.checkCancellation()

        guard !extracted.bubbles.isEmpty, let detectedLanguage = extracted.detectedLanguage else {
            return PageTranslationResult(
                cacheKey: primaryKey,
                engineId: primary.id,
                sourceLanguage: extracted.detectedLanguage?.rawValue ?? "none",
                targetLanguage: "en",
                bubbles: [],
                createdAt: Date()
            )
        }

        let groupedByLanguage = Dictionary(grouping: extracted.bubbles, by: \.sourceLanguage)
        let usedEngineId: String
        let translatedBubbles: [TranslatedBubble]

        if groupedByLanguage.count == 1, let (singleLanguage, groupBubbles) = groupedByLanguage.first {
            (usedEngineId, translatedBubbles) = try await translateBubbles(
                groupBubbles,
                sourceLanguage: singleLanguage,
                context: context,
                primary: primary,
                fallback: fallback
            )
        } else {
            var orderedLanguages: [ComicSourceLanguage] = []
            if groupedByLanguage[.spanish] != nil {
                orderedLanguages.append(.spanish)
            }
            if groupedByLanguage[detectedLanguage] != nil, !orderedLanguages.contains(detectedLanguage) {
                orderedLanguages.append(detectedLanguage)
            }
            for bubble in extracted.bubbles where !orderedLanguages.contains(bubble.sourceLanguage) {
                orderedLanguages.append(bubble.sourceLanguage)
            }

            var translatedById: [Int: TranslatedBubble] = [:]
            translatedById.reserveCapacity(extracted.bubbles.count)
            var resolvedEngineId: String?

            for (groupIndex, language) in orderedLanguages.enumerated() {
                guard let groupBubbles = groupedByLanguage[language] else { continue }
                do {
                    let (groupEngineId, groupTranslated) = try await translateBubbles(
                        groupBubbles,
                        sourceLanguage: language,
                        context: context,
                        primary: primary,
                        fallback: fallback
                    )
                    if resolvedEngineId == nil {
                        resolvedEngineId = groupEngineId
                    }
                    for item in groupTranslated {
                        translatedById[item.id] = item
                    }
                } catch {
                    if error is CancellationError || Task.isCancelled {
                        throw error
                    }
                    if case ComicTranslationError.cancelled = error {
                        throw error
                    }
                    guard groupIndex > 0, resolvedEngineId != nil else {
                        throw error
                    }
                    LogManager.logger.warn(
                        "Skipping secondary language group \(language.rawValue): \(error.localizedDescription)"
                    )
                    for bubble in groupBubbles {
                        translatedById[bubble.id] = TranslatedBubble(
                            id: bubble.id,
                            originalText: bubble.text,
                            translatedText: bubble.text,
                            normalizedRect: bubble.normalizedRect,
                            backgroundColor: bubble.backgroundColor,
                            textColor: bubble.textColor,
                            isArtworkBackdrop: bubble.isArtworkBackdrop
                        )
                    }
                }
            }

            usedEngineId = resolvedEngineId ?? primary.id
            translatedBubbles = extracted.bubbles.compactMap { translatedById[$0.id] }
        }
        try Task.checkCancellation()

        let result = PageTranslationResult(
            cacheKey: primaryKey,
            engineId: usedEngineId,
            sourceLanguage: detectedLanguage.rawValue,
            targetLanguage: "en",
            bubbles: translatedBubbles,
            createdAt: Date()
        )
        await cache.store(result)
        return result
    }

    func translateBubbles(
        _ bubbles: [OCRTextBubble],
        sourceLanguage: ComicSourceLanguage = .korean,
        context: PageTranslationContext,
        primary: any ComicTranslationEngine,
        fallback: (any ComicTranslationEngine)?
    ) async throws -> (engineId: String, bubbles: [TranslatedBubble]) {
        try Task.checkCancellation()
        guard !bubbles.isEmpty else { return (primary.id, []) }

        let sourceLocaleLanguage = sourceLanguage.localeLanguage
        let targetLanguage = Locale.Language(identifier: "en")

        let usedEngineId: String
        let translatedStrings: [String]

        do {
            translatedStrings = try await primary.translate(
                bubbles: bubbles,
                sourceLanguage: sourceLocaleLanguage,
                targetLanguage: targetLanguage,
                context: context
            )
            usedEngineId = primary.id
        } catch {
            if error is CancellationError || Task.isCancelled {
                throw error
            }
            if case ComicTranslationError.cancelled = error {
                throw error
            }
            guard let fallback else {
                throw error
            }
            LogManager.logger.warn(
                "Primary translation engine \(primary.id) failed: \(error.localizedDescription). Falling back to \(fallback.id)."
            )
            translatedStrings = try await fallback.translate(
                bubbles: bubbles,
                sourceLanguage: sourceLocaleLanguage,
                targetLanguage: targetLanguage,
                context: context
            )
            usedEngineId = fallback.id
        }

        guard translatedStrings.count == bubbles.count else {
            throw ComicTranslationError.translationFailed(
                "Translation count mismatch: expected \(bubbles.count), got \(translatedStrings.count)."
            )
        }

        let translatedBubbles = zip(bubbles, translatedStrings).map { bubble, translatedText in
            TranslatedBubble(
                id: bubble.id,
                originalText: bubble.text,
                translatedText: translatedText,
                normalizedRect: bubble.normalizedRect,
                backgroundColor: bubble.backgroundColor,
                textColor: bubble.textColor,
                isArtworkBackdrop: bubble.isArtworkBackdrop
            )
        }

        return (usedEngineId, translatedBubbles)
    }

    func invalidateCache(pageIdentifier: String, mode: TranslationEngineMode) async {
        let (primary, fallback) = resolveEngines(for: mode)
        let primaryKey = ComicTranslationCache.makeCacheKey(
            pageIdentifier: pageIdentifier,
            engineId: primary.id,
            sourceLanguage: "auto"
        )
        await cache.remove(forKey: primaryKey)
        if let fallback {
            let fallbackKey = ComicTranslationCache.makeCacheKey(
                pageIdentifier: pageIdentifier,
                engineId: fallback.id,
                sourceLanguage: "auto"
            )
            await cache.remove(forKey: fallbackKey)
        }
    }

    nonisolated private func resolveEngines(
        for mode: TranslationEngineMode
    ) -> (primary: any ComicTranslationEngine, fallback: (any ComicTranslationEngine)?) {
        if let primaryEngineBuilder {
            return primaryEngineBuilder(mode)
        }

        let fallbackEngine = makeAppleTranslationEngine()
        switch mode {
            case .appleTranslation:
                return (fallbackEngine, nil)
            case .appleIntelligence:
                #if canImport(FoundationModels)
                if #available(iOS 26.0, *) {
                    return (FoundationModelsTranslationEngine(), fallbackEngine)
                }
                #endif
                return (fallbackEngine, nil)
            case .automatic:
                #if canImport(FoundationModels)
                if #available(iOS 26.0, *), llmAvailabilityProvider() {
                    return (FoundationModelsTranslationEngine(), fallbackEngine)
                }
                #endif
                return (fallbackEngine, nil)
        }
    }

    nonisolated private func makeAppleTranslationEngine() -> any ComicTranslationEngine {
        #if canImport(Translation)
        return AppleTranslationEngine()
        #else
        return UnsupportedComicTranslationEngine()
        #endif
    }

    private static func defaultIsLLMAvailable() -> Bool {
        #if canImport(FoundationModels)
        if #available(iOS 26.0, *) {
            return SystemLanguageModel.default.isAvailable
        }
        #endif
        return false
    }
}

#if !canImport(Translation)
@available(iOS 18.0, *)
private struct UnsupportedComicTranslationEngine: ComicTranslationEngine {
    let id = "apple-translation"
    let displayName = "Apple Translate"

    func translate(
        bubbles: [OCRTextBubble],
        sourceLanguage: Locale.Language,
        targetLanguage: Locale.Language,
        context: PageTranslationContext
    ) async throws -> [String] {
        throw ComicTranslationError.unsupportedOS
    }
}
#endif
