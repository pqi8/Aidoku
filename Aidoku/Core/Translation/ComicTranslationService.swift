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

    private static let maxChapterHistoryEntries = 12
    private static let maxChapterHistoryLines = 5

    private let cache: ComicTranslationCache
    private let languageLock: ComicChapterLanguageLock
    private let telemetryLogger: TranslationTelemetryLogger?
    private let llmAvailabilityProvider: @Sendable () -> Bool
    private let primaryEngineBuilder: (@Sendable (TranslationEngineMode) -> (
        primary: any ComicTranslationEngine,
        fallback: (any ComicTranslationEngine)?
    ))?

    private var chapterHistory: [String: [String]] = [:]
    private var chapterHistoryOrder: [String] = []

    init(
        cache: ComicTranslationCache = .shared,
        languageLock: ComicChapterLanguageLock = .shared,
        telemetryLogger: TranslationTelemetryLogger? = .shared,
        llmAvailabilityProvider: (@Sendable () -> Bool)? = nil,
        primaryEngineBuilder: (@Sendable (TranslationEngineMode) -> (
            primary: any ComicTranslationEngine,
            fallback: (any ComicTranslationEngine)?
        ))? = nil
    ) {
        self.cache = cache
        self.languageLock = languageLock
        self.telemetryLogger = telemetryLogger
        self.llmAvailabilityProvider = llmAvailabilityProvider ?? { Self.defaultIsLLMAvailable() }
        self.primaryEngineBuilder = primaryEngineBuilder
    }

    static func deriveChapterKey(from pageIdentifier: String) -> String {
        let pipeParts = pageIdentifier.split(separator: "|", omittingEmptySubsequences: false)
        if pipeParts.count >= 2 {
            return "\(pipeParts[0])|\(pipeParts[1])"
        }
        let slashParts = pageIdentifier.split(separator: "/", omittingEmptySubsequences: false)
        if slashParts.count >= 2 {
            return slashParts.dropLast().joined(separator: "/")
        }
        return pageIdentifier
    }

    nonisolated func cacheKey(
        for pageIdentifier: String,
        mode: TranslationEngineMode,
        sourceLanguage: String = "auto"
    ) -> String {
        let (primary, _) = resolveEngines(for: mode)
        return ComicTranslationCache.makeCacheKey(
            pageIdentifier: pageIdentifier,
            engineId: primary.id,
            sourceLanguage: sourceLanguage
        )
    }

    func clearChapterHistory(for chapterKey: String?) {
        guard
            let trimmed = chapterKey?.trimmingCharacters(in: .whitespacesAndNewlines),
            !trimmed.isEmpty
        else {
            return
        }
        chapterHistory.removeValue(forKey: trimmed)
        chapterHistoryOrder.removeAll { $0 == trimmed }
    }

    func translatePage(
        image: UIImage,
        context: PageTranslationContext,
        mode: TranslationEngineMode,
        forceRefresh: Bool = false
    ) async throws -> PageTranslationResult {
        try Task.checkCancellation()

        let chapterKey = context.chapterIdentifier ?? Self.deriveChapterKey(from: context.pageIdentifier)
        let userOverrideLanguage = await languageLock.userOverride(for: chapterKey)
        let cacheSourceLanguage = userOverrideLanguage?.rawValue ?? "auto"

        let (primary, fallback) = resolveEngines(for: mode)
        let primaryKey = ComicTranslationCache.makeCacheKey(
            pageIdentifier: context.pageIdentifier,
            engineId: primary.id,
            sourceLanguage: cacheSourceLanguage
        )

        if !forceRefresh, let cached = await cache.result(forKey: primaryKey) {
            recordChapterHistory(for: chapterKey, lines: cached.bubbles.map(\.translatedText))
            return cached
        }

        let translationStart = Date()
        let effectiveLanguageHint = await languageLock.effectiveLanguageHint(
            for: chapterKey,
            explicitChapterLanguage: context.chapterLanguage
        )
        let extracted = try await KoreanComicOCR.extractPage(
            from: image,
            chapterLanguageHint: effectiveLanguageHint,
            readingRightToLeft: context.readingRightToLeft
        )
        try Task.checkCancellation()

        await languageLock.recordDetection(
            chapterKey: chapterKey,
            detectedLanguage: extracted.detectedLanguage,
            bubbles: extracted.bubbles
        )

        guard !extracted.bubbles.isEmpty, let detectedLanguage = extracted.detectedLanguage else {
            let emptyResult = PageTranslationResult(
                cacheKey: primaryKey,
                engineId: primary.id,
                sourceLanguage: extracted.detectedLanguage?.rawValue ?? "none",
                targetLanguage: "en",
                bubbles: [],
                createdAt: Date()
            )
            await cache.store(emptyResult)
            return emptyResult
        }

        let recentHistory = recentLines(forChapterKey: chapterKey)
        let previousLines = context.previousBubbles.isEmpty ? recentHistory : context.previousBubbles
        let enrichedContext = PageTranslationContext(
            pageIdentifier: context.pageIdentifier,
            chapterIdentifier: chapterKey,
            chapterLanguage: effectiveLanguageHint,
            previousBubbles: previousLines,
            readingRightToLeft: context.readingRightToLeft
        )

        let groupedByLanguage = Dictionary(grouping: extracted.bubbles, by: \.sourceLanguage)
        let usedEngineId: String
        let translatedBubbles: [TranslatedBubble]

        if groupedByLanguage.count == 1, let (singleLanguage, groupBubbles) = groupedByLanguage.first {
            (usedEngineId, translatedBubbles) = try await translateBubbles(
                groupBubbles,
                sourceLanguage: singleLanguage,
                context: enrichedContext,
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
                        context: enrichedContext,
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
        recordChapterHistory(for: chapterKey, lines: translatedBubbles.map(\.translatedText))
        await cache.store(result)

        if let telemetryLogger, !translatedBubbles.isEmpty {
            let latencyMs = max(0, Int((Date().timeIntervalSince(translationStart) * 1000).rounded()))
            let sourceById = Dictionary(uniqueKeysWithValues: extracted.bubbles.map { ($0.id, $0) })
            let bubbleLogs = translatedBubbles.map { translated -> TranslationBubbleLog in
                let sourceBubble = sourceById[translated.id]
                let bubbleLanguage = sourceBubble?.sourceLanguage ?? detectedLanguage
                let normalized = ComicLanguageDetector.normalizeForTranslation(
                    translated.originalText,
                    language: bubbleLanguage
                )
                return TranslationBubbleLog(
                    id: translated.id,
                    rawOCRText: translated.originalText,
                    normalizedText: normalized,
                    translatedText: translated.translatedText,
                    normalizedRect: translated.normalizedRect,
                    isArtworkBackdrop: translated.isArtworkBackdrop,
                    sourceLanguage: bubbleLanguage.rawValue
                )
            }
            Task {
                await telemetryLogger.recordPageTranslation(
                    chapterKey: chapterKey,
                    pageIdentifier: context.pageIdentifier,
                    engineId: usedEngineId,
                    sourceLanguage: detectedLanguage.rawValue,
                    targetLanguage: "en",
                    latencyMs: latencyMs,
                    previousBubbles: previousLines,
                    bubbles: bubbleLogs
                )
            }
        }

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

        let normalizedBubbles = bubbles.map { bubble in
            let normalizedText = ComicLanguageDetector.normalizeForTranslation(
                bubble.text,
                language: sourceLanguage
            )
            guard normalizedText != bubble.text else { return bubble }
            return OCRTextBubble(
                id: bubble.id,
                text: normalizedText,
                normalizedRect: bubble.normalizedRect,
                backgroundColor: bubble.backgroundColor,
                textColor: bubble.textColor,
                isArtworkBackdrop: bubble.isArtworkBackdrop,
                sourceLanguage: bubble.sourceLanguage
            )
        }

        let sourceLocaleLanguage = sourceLanguage.localeLanguage
        let targetLanguage = Locale.Language(identifier: "en")

        let usedEngineId: String
        let translatedStrings: [String]

        do {
            translatedStrings = try await primary.translate(
                bubbles: normalizedBubbles,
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
                bubbles: normalizedBubbles,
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

    func invalidateCache(
        pageIdentifier: String,
        mode: TranslationEngineMode,
        sourceLanguage: String = "auto"
    ) async {
        let (primary, fallback) = resolveEngines(for: mode)
        let primaryKey = ComicTranslationCache.makeCacheKey(
            pageIdentifier: pageIdentifier,
            engineId: primary.id,
            sourceLanguage: sourceLanguage
        )
        await cache.remove(forKey: primaryKey)
        if let fallback {
            let fallbackKey = ComicTranslationCache.makeCacheKey(
                pageIdentifier: pageIdentifier,
                engineId: fallback.id,
                sourceLanguage: sourceLanguage
            )
            await cache.remove(forKey: fallbackKey)
        }
    }

    private func recentLines(forChapterKey chapterKey: String) -> [String] {
        guard !chapterKey.isEmpty, let lines = chapterHistory[chapterKey] else { return [] }
        touchChapterHistoryKey(chapterKey)
        return lines
    }

    private func recordChapterHistory(for chapterKey: String, lines: [String]) {
        guard !chapterKey.isEmpty else { return }
        let cleaned = lines
            .map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
            .filter { !$0.isEmpty }
        guard !cleaned.isEmpty else { return }

        let combined = (chapterHistory[chapterKey] ?? []) + cleaned
        chapterHistory[chapterKey] = Array(combined.suffix(Self.maxChapterHistoryLines))
        touchChapterHistoryKey(chapterKey)

        while chapterHistoryOrder.count > Self.maxChapterHistoryEntries && !chapterHistoryOrder.isEmpty {
            let evicted = chapterHistoryOrder.removeFirst()
            chapterHistory.removeValue(forKey: evicted)
        }
    }

    private func touchChapterHistoryKey(_ chapterKey: String) {
        chapterHistoryOrder.removeAll { $0 == chapterKey }
        chapterHistoryOrder.append(chapterKey)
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
            case .localLLM:
                return (LlamaCPPTranslationEngine(model: AppSettings.translation.localModel.get()), nil)
            case .remoteLLM:
                return (
                    RemoteLLMTranslationEngine(
                        serverURL: AppSettings.translation.remoteURL.get(),
                        modelName: AppSettings.translation.remoteModel.get(),
                        apiKey: AppSettings.translation.remoteAPIKey.get()
                    ),
                    nil
                )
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
