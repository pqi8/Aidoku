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
        return ComicTranslationCache.makeCacheKey(pageIdentifier: pageIdentifier, engineId: primary.id)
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
            engineId: primary.id
        )

        if !forceRefresh, let cached = await cache.result(forKey: primaryKey) {
            return cached
        }

        let ocrBubbles = try await KoreanComicOCR.extractBubbles(
            from: image,
            readingRightToLeft: context.readingRightToLeft
        )
        try Task.checkCancellation()

        if ocrBubbles.isEmpty {
            let emptyResult = PageTranslationResult(
                cacheKey: primaryKey,
                engineId: primary.id,
                sourceLanguage: "ko",
                targetLanguage: "en",
                bubbles: [],
                createdAt: Date()
            )
            await cache.store(emptyResult)
            return emptyResult
        }

        let (usedEngineId, translatedBubbles) = try await translateBubbles(
            ocrBubbles,
            context: context,
            primary: primary,
            fallback: fallback
        )
        try Task.checkCancellation()

        let result = PageTranslationResult(
            cacheKey: primaryKey,
            engineId: usedEngineId,
            sourceLanguage: "ko",
            targetLanguage: "en",
            bubbles: translatedBubbles,
            createdAt: Date()
        )
        await cache.store(result)
        return result
    }

    func translateBubbles(
        _ bubbles: [OCRTextBubble],
        context: PageTranslationContext,
        primary: any ComicTranslationEngine,
        fallback: (any ComicTranslationEngine)?
    ) async throws -> (engineId: String, bubbles: [TranslatedBubble]) {
        try Task.checkCancellation()
        guard !bubbles.isEmpty else { return (primary.id, []) }

        let sourceLanguage = Locale.Language(identifier: "ko")
        let targetLanguage = Locale.Language(identifier: "en")

        let usedEngineId: String
        let translatedStrings: [String]

        do {
            translatedStrings = try await primary.translate(
                bubbles: bubbles,
                sourceLanguage: sourceLanguage,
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
                sourceLanguage: sourceLanguage,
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
            engineId: primary.id
        )
        await cache.remove(forKey: primaryKey)
        if let fallback {
            let fallbackKey = ComicTranslationCache.makeCacheKey(
                pageIdentifier: pageIdentifier,
                engineId: fallback.id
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
