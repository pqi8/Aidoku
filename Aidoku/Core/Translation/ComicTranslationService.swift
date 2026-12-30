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

    struct ChapterSeriesMetadata: Sendable {
        let mangaIdentifier: String?
        let mangaTitle: String?
        let mangaGenres: [String]
    }

    private struct CachedPreExtractedOCR {
        let page: KoreanComicOCR.ExtractedPage
        let chapterKey: String
        let languageHint: String?
        let readingRightToLeft: Bool
    }

    private static let maxChapterHistoryEntries = 12
    private static let maxChapterHistoryLines = 5
    private static let maxChapterHistoryPairs = 20
    private static let maxSeriesMetadataEntries = 24
    private static let maxPreExtractedOCREntries = 6
    private static let maxPolishWindowBubbles = 14
    private static let maxPolishWindowChars = 2400

    private let cache: ComicTranslationCache
    private let languageLock: ComicChapterLanguageLock
    private let seriesGlossary: ComicSeriesGlossary
    private let telemetryLogger: TranslationTelemetryLogger?
    private let llmAvailabilityProvider: @Sendable () -> Bool
    private let primaryEngineBuilder: (@Sendable (TranslationEngineMode) -> (
        primary: any ComicTranslationEngine,
        fallback: (any ComicTranslationEngine)?
    ))?

    private var chapterHistory: [String: [String]] = [:]
    private var chapterPairHistory: [String: [BilingualContextPair]] = [:]
    private var chapterHistoryOrder: [String] = []
    private var chapterSeriesMetadata: [String: ChapterSeriesMetadata] = [:]
    private var chapterSeriesMetadataOrder: [String] = []
    private var preExtractedOCR: [String: CachedPreExtractedOCR] = [:]
    private var preExtractedOCROrder: [String] = []
    private var preExtractedGeneration: UInt64 = 0

    init(
        cache: ComicTranslationCache = .shared,
        languageLock: ComicChapterLanguageLock = .shared,
        seriesGlossary: ComicSeriesGlossary = .shared,
        telemetryLogger: TranslationTelemetryLogger? = .shared,
        llmAvailabilityProvider: (@Sendable () -> Bool)? = nil,
        primaryEngineBuilder: (@Sendable (TranslationEngineMode) -> (
            primary: any ComicTranslationEngine,
            fallback: (any ComicTranslationEngine)?
        ))? = nil
    ) {
        self.cache = cache
        self.languageLock = languageLock
        self.seriesGlossary = seriesGlossary
        self.telemetryLogger = telemetryLogger
        self.llmAvailabilityProvider = llmAvailabilityProvider ?? { Self.defaultIsLLMAvailable() }
        self.primaryEngineBuilder = primaryEngineBuilder
    }

    func registerSeriesMetadata(
        forChapterKey chapterKey: String,
        mangaIdentifier: String?,
        mangaTitle: String?,
        mangaGenres: [String]
    ) {
        let trimmed = chapterKey.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return }
        chapterSeriesMetadata[trimmed] = ChapterSeriesMetadata(
            mangaIdentifier: mangaIdentifier,
            mangaTitle: mangaTitle,
            mangaGenres: mangaGenres
        )
        chapterSeriesMetadataOrder.removeAll { $0 == trimmed }
        chapterSeriesMetadataOrder.append(trimmed)
        while chapterSeriesMetadataOrder.count > Self.maxSeriesMetadataEntries, !chapterSeriesMetadataOrder.isEmpty {
            let evicted = chapterSeriesMetadataOrder.removeFirst()
            chapterSeriesMetadata.removeValue(forKey: evicted)
        }
    }

    /// Pre-extracts OCR bubbles for the upcoming page so the current page gets cross-page lookahead
    /// with zero duplicate OCR work when the upcoming page is translated next.
    func preExtractLookahead(
        image: UIImage,
        pageIdentifier: String,
        chapterIdentifier: String?,
        chapterLanguage: String?,
        readingRightToLeft: Bool
    ) async -> [String] {
        guard !Task.isCancelled else { return [] }
        let chapterKey = chapterIdentifier ?? Self.deriveChapterKey(from: pageIdentifier)
        let hint = await languageLock.effectiveLanguageHint(
            for: chapterKey,
            explicitChapterLanguage: chapterLanguage
        )
        guard !Task.isCancelled else { return [] }
        let extracted: KoreanComicOCR.ExtractedPage
        if let cached = preExtractedOCR[pageIdentifier],
           cached.chapterKey == chapterKey,
           cached.languageHint == hint,
           cached.readingRightToLeft == readingRightToLeft
        {
            preExtractedOCROrder.removeAll { $0 == pageIdentifier }
            preExtractedOCROrder.append(pageIdentifier)
            extracted = cached.page
        } else {
            let generation = preExtractedGeneration
            guard let fresh = try? await KoreanComicOCR.extractPage(
                from: image,
                chapterLanguageHint: hint,
                readingRightToLeft: readingRightToLeft
            ) else {
                return []
            }
            guard !Task.isCancelled, generation == preExtractedGeneration else { return [] }
            storePreExtractedOCR(
                CachedPreExtractedOCR(
                    page: fresh,
                    chapterKey: chapterKey,
                    languageHint: hint,
                    readingRightToLeft: readingRightToLeft
                ),
                forKey: pageIdentifier
            )
            extracted = fresh
        }
        let speechBubbles = extracted.bubbles.filter { !$0.isArtworkBackdrop }
        let lookaheadSource = speechBubbles.isEmpty ? extracted.bubbles : speechBubbles
        return lookaheadSource.prefix(2).map { bubble in
            ComicLanguageDetector.normalizeForTranslation(bubble.text, language: bubble.sourceLanguage)
        }
    }

    private static let nonDialogueSFXTokens: Set<String> = [
        "ah", "ahh", "ahhh", "ha", "haa", "haah", "hah", "hahaha", "hehe", "hm", "hmm",
        "uh", "ugh", "ngh", "hngh", "mm", "mmm", "mmph", "mph", "pant", "gasp", "sigh",
        "slurp", "squeeze", "squelch", "thump", "thud", "thwack", "smack", "splash",
        "slide", "swoosh", "swish", "flinch", "shiver", "nod", "yawn", "glow", "step",
        "pfft", "tsk", "hmph", "pull", "rummage", "woof", "bark", "drip", "clench", "gulp"
    ]

    /// Filters out artwork SFX, watermarks, and tiny non-dialogue interjections so rolling context
    /// preserves actual story dialogue and speaker continuity across pages.
    nonisolated static func isDialogueContextCandidate(
        source: String,
        translated: String,
        isArtworkBackdrop: Bool
    ) -> Bool {
        guard !isArtworkBackdrop else { return false }
        let trimmedSource = source.trimmingCharacters(in: .whitespacesAndNewlines)
        let trimmedTranslated = translated.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmedSource.isEmpty, !trimmedTranslated.isEmpty else { return false }
        if ComicLanguageDetector.isPirateWatermark(trimmedSource) {
            return false
        }

        let words = trimmedTranslated
            .lowercased()
            .split { !($0.isLetter || $0 == "'") }
            .map(String.init)
        guard !words.isEmpty else { return false }

        let totalLetters = words.reduce(0) { $0 + $1.count }
        if totalLetters <= 2 {
            return false
        }
        if words.count <= 2 && words.allSatisfy({ nonDialogueSFXTokens.contains($0) }) {
            return false
        }
        return true
    }

    private static func dialogueHistoryPayload(
        from bubbles: [TranslatedBubble]
    ) -> (lines: [String], pairs: [BilingualContextPair]) {
        let filtered = bubbles.filter {
            isDialogueContextCandidate(
                source: $0.originalText,
                translated: $0.translatedText,
                isArtworkBackdrop: $0.isArtworkBackdrop
            )
        }
        let lines = filtered.map(\.translatedText)
        let pairs = filtered.map {
            BilingualContextPair(source: $0.originalText, translated: $0.translatedText)
        }
        return (lines, pairs)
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
        chapterPairHistory.removeValue(forKey: trimmed)
        chapterHistoryOrder.removeAll { $0 == trimmed }
        preExtractedGeneration &+= 1
        let stalePreExtractedKeys = preExtractedOCR.compactMap { key, entry -> String? in
            (entry.chapterKey == trimmed || Self.deriveChapterKey(from: key) == trimmed) ? key : nil
        }
        for staleKey in stalePreExtractedKeys {
            preExtractedOCR.removeValue(forKey: staleKey)
            preExtractedOCROrder.removeAll { $0 == staleKey }
        }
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
            let history = Self.dialogueHistoryPayload(from: cached.bubbles)
            recordChapterHistory(
                for: chapterKey,
                lines: history.lines,
                pairs: history.pairs
            )
            return cached
        }

        let translationStart = Date()
        let effectiveLanguageHint = await languageLock.effectiveLanguageHint(
            for: chapterKey,
            explicitChapterLanguage: context.chapterLanguage
        )
        let extracted: KoreanComicOCR.ExtractedPage
        if !forceRefresh,
           let cachedOCR = consumePreExtractedOCR(
               forKey: context.pageIdentifier,
               languageHint: effectiveLanguageHint,
               readingRightToLeft: context.readingRightToLeft
           )
        {
            extracted = cachedOCR
        } else {
            extracted = try await KoreanComicOCR.extractPage(
                from: image,
                chapterLanguageHint: effectiveLanguageHint,
                readingRightToLeft: context.readingRightToLeft
            )
        }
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
        let recentPairs = recentBilingualPairs(forChapterKey: chapterKey)
        let previousLines = context.previousBubbles.isEmpty ? recentHistory : context.previousBubbles
        let previousPairs = context.previousPairs.isEmpty ? recentPairs : context.previousPairs
        let registeredMeta = seriesMetadata(forChapterKey: chapterKey)
        let resolvedMangaId = context.mangaIdentifier ?? registeredMeta?.mangaIdentifier ?? chapterKey
        let resolvedTitle = context.mangaTitle ?? registeredMeta?.mangaTitle
        let resolvedGenres = context.mangaGenres.isEmpty ? (registeredMeta?.mangaGenres ?? []) : context.mangaGenres
        let glossaryTerms = context.glossaryTerms.isEmpty
            ? await seriesGlossary.terms(forSeriesKey: resolvedMangaId)
            : context.glossaryTerms

        let enrichedContext = PageTranslationContext(
            pageIdentifier: context.pageIdentifier,
            chapterIdentifier: chapterKey,
            chapterLanguage: effectiveLanguageHint,
            previousBubbles: previousLines,
            readingRightToLeft: context.readingRightToLeft,
            mangaIdentifier: resolvedMangaId,
            mangaTitle: resolvedTitle,
            mangaGenres: resolvedGenres,
            glossaryTerms: glossaryTerms,
            previousPairs: previousPairs,
            nextBubbles: context.nextBubbles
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
        let history = Self.dialogueHistoryPayload(from: translatedBubbles)
        recordChapterHistory(
            for: chapterKey,
            lines: history.lines,
            pairs: history.pairs
        )
        await seriesGlossary.recordTranslatedLines(
            translatedBubbles.map(\.translatedText),
            forSeriesKey: resolvedMangaId
        )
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
        preExtractedGeneration &+= 1
        preExtractedOCROrder.removeAll { $0 == pageIdentifier }
        preExtractedOCR.removeValue(forKey: pageIdentifier)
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

    /// Runs trained v6 Pass-2 scene localization polishing across a contiguous batch of cached pages,
    /// atomically upgrading cached results when the editor improves dialogue flow or cross-page splits.
    func polishCachedChapterScene(
        pageIdentifiers: [String],
        chapterKey: String,
        mode: TranslationEngineMode
    ) async -> Int {
        guard mode == .localLLM, !pageIdentifiers.isEmpty else { return 0 }
        let localModel = AppSettings.translation.localModel.get()
        guard localModel.supportsScenePolish, LlamaCPPModelManager.isDownloaded(localModel) else {
            return 0
        }

        let userOverrideLanguage = await languageLock.userOverride(for: chapterKey)
        let cacheSourceLanguage = userOverrideLanguage?.rawValue ?? "auto"
        let (primary, _) = resolveEngines(for: mode)

        var loadedPages: [(pageId: String, result: PageTranslationResult)] = []
        var flatSources: [String] = []
        var flatDrafts: [String] = []
        var windowRawPairs: [BilingualContextPair] = []
        var totalChars = 0
        var dominantLang: ComicSourceLanguage?

        for pageId in pageIdentifiers {
            let key = ComicTranslationCache.makeCacheKey(
                pageIdentifier: pageId,
                engineId: primary.id,
                sourceLanguage: cacheSourceLanguage
            )
            guard let cached = await cache.result(forKey: key), !cached.bubbles.isEmpty else { continue }
            guard let lang = ComicSourceLanguage(rawValue: cached.sourceLanguage),
                  lang == .korean || lang == .spanish
            else {
                continue
            }
            if let existing = dominantLang, existing != lang {
                continue
            }
            let pageSources = cached.bubbles.map {
                ComicLanguageDetector.normalizeForTranslation($0.originalText, language: lang)
            }
            let pageDrafts = cached.bubbles.map(\.translatedText)
            let pageChars = zip(pageSources, pageDrafts).reduce(0) { $0 + $1.0.count + $1.1.count }
            if !loadedPages.isEmpty,
               flatSources.count + pageSources.count > Self.maxPolishWindowBubbles
                   || totalChars + pageChars > Self.maxPolishWindowChars
            {
                break
            }
            dominantLang = lang
            loadedPages.append((pageId, cached))
            flatSources.append(contentsOf: pageSources)
            flatDrafts.append(contentsOf: pageDrafts)
            windowRawPairs.append(contentsOf: cached.bubbles.map {
                BilingualContextPair(source: $0.originalText, translated: $0.translatedText)
            })
            totalChars += pageChars
        }

        guard let sourceLanguage = dominantLang,
              flatSources.count >= 4,
              flatSources.count <= Self.maxPolishWindowBubbles,
              totalChars <= Self.maxPolishWindowChars
        else {
            return 0
        }

        let meta = seriesMetadata(forChapterKey: chapterKey)
        let seriesKey = meta?.mangaIdentifier ?? chapterKey
        let glossary = await seriesGlossary.terms(forSeriesKey: seriesKey)
        let priorScenePairs = Array(
            recentBilingualPairs(forChapterKey: chapterKey)
                .filter { !windowRawPairs.contains($0) }
                .suffix(6)
        )
        guard !Task.isCancelled else { return 0 }
        let engine = LlamaCPPTranslationEngine(model: localModel)

        guard let polished = try? await engine.polishScene(
            sourceTexts: flatSources,
            draftTranslations: flatDrafts,
            sourceLanguage: sourceLanguage,
            previousPairs: priorScenePairs,
            mangaTitle: meta?.mangaTitle,
            mangaGenres: meta?.mangaGenres ?? [],
            glossaryTerms: glossary
        ), !Task.isCancelled, polished.count == flatSources.count else {
            return 0
        }

        var cursor = 0
        var updatedCount = 0
        for entry in loadedPages {
            let count = entry.result.bubbles.count
            let newTexts = Array(polished[cursor..<(cursor + count)])
            cursor += count

            var changed = false
            let newBubbles = zip(entry.result.bubbles, newTexts).map { oldBubble, newText -> TranslatedBubble in
                if newText != oldBubble.translatedText {
                    changed = true
                }
                return TranslatedBubble(
                    id: oldBubble.id,
                    originalText: oldBubble.originalText,
                    translatedText: newText,
                    normalizedRect: oldBubble.normalizedRect,
                    backgroundColor: oldBubble.backgroundColor,
                    textColor: oldBubble.textColor,
                    isArtworkBackdrop: oldBubble.isArtworkBackdrop
                )
            }
            if changed {
                let updated = PageTranslationResult(
                    cacheKey: entry.result.cacheKey,
                    engineId: entry.result.engineId,
                    sourceLanguage: entry.result.sourceLanguage,
                    targetLanguage: entry.result.targetLanguage,
                    bubbles: newBubbles,
                    createdAt: Date()
                )
                await cache.store(updated)
                updatedCount += 1
            }
        }

        if updatedCount > 0 {
            await seriesGlossary.recordTranslatedLines(polished, forSeriesKey: seriesKey)
        }
        return updatedCount
    }

    private func seriesMetadata(forChapterKey chapterKey: String) -> ChapterSeriesMetadata? {
        guard let metadata = chapterSeriesMetadata[chapterKey] else { return nil }
        chapterSeriesMetadataOrder.removeAll { $0 == chapterKey }
        chapterSeriesMetadataOrder.append(chapterKey)
        return metadata
    }

    private func storePreExtractedOCR(_ entry: CachedPreExtractedOCR, forKey key: String) {
        preExtractedOCR[key] = entry
        preExtractedOCROrder.removeAll { $0 == key }
        preExtractedOCROrder.append(key)
        while preExtractedOCROrder.count > Self.maxPreExtractedOCREntries, !preExtractedOCROrder.isEmpty {
            let evicted = preExtractedOCROrder.removeFirst()
            preExtractedOCR.removeValue(forKey: evicted)
        }
    }

    private func consumePreExtractedOCR(
        forKey key: String,
        languageHint: String?,
        readingRightToLeft: Bool
    ) -> KoreanComicOCR.ExtractedPage? {
        preExtractedOCROrder.removeAll { $0 == key }
        guard
            let entry = preExtractedOCR.removeValue(forKey: key),
            entry.languageHint == languageHint,
            entry.readingRightToLeft == readingRightToLeft
        else {
            return nil
        }
        return entry.page
    }

    private func recentLines(forChapterKey chapterKey: String) -> [String] {
        guard !chapterKey.isEmpty, let lines = chapterHistory[chapterKey] else { return [] }
        touchChapterHistoryKey(chapterKey)
        return lines
    }

    private func recentBilingualPairs(forChapterKey chapterKey: String) -> [BilingualContextPair] {
        guard !chapterKey.isEmpty, let pairs = chapterPairHistory[chapterKey] else { return [] }
        touchChapterHistoryKey(chapterKey)
        return pairs
    }

    private func recordChapterHistory(
        for chapterKey: String,
        lines: [String],
        pairs: [BilingualContextPair] = []
    ) {
        guard !chapterKey.isEmpty else { return }
        let cleaned = lines
            .map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
            .filter { !$0.isEmpty }
        guard !cleaned.isEmpty else { return }

        let combined = (chapterHistory[chapterKey] ?? []) + cleaned
        chapterHistory[chapterKey] = Array(combined.suffix(Self.maxChapterHistoryLines))

        if !pairs.isEmpty {
            let cleanedPairs = pairs.filter {
                !$0.source.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
                    && !$0.translated.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
            }
            if !cleanedPairs.isEmpty {
                let combinedPairs = (chapterPairHistory[chapterKey] ?? []) + cleanedPairs
                chapterPairHistory[chapterKey] = Array(combinedPairs.suffix(Self.maxChapterHistoryPairs))
            }
        }
        touchChapterHistoryKey(chapterKey)

        while chapterHistoryOrder.count > Self.maxChapterHistoryEntries && !chapterHistoryOrder.isEmpty {
            let evicted = chapterHistoryOrder.removeFirst()
            chapterHistory.removeValue(forKey: evicted)
            chapterPairHistory.removeValue(forKey: evicted)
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
                let localModel = AppSettings.translation.localModel.get()
                let localFallback: (any ComicTranslationEngine)? = LlamaCPPModelManager.isDownloaded(localModel)
                    ? LlamaCPPTranslationEngine(model: localModel)
                    : nil
                return (
                    RemoteLLMTranslationEngine(
                        serverURL: AppSettings.translation.remoteURL.get(),
                        tailscaleURL: AppSettings.translation.remoteTailscaleURL.get(),
                        modelName: AppSettings.translation.remoteModel.get(),
                        apiKey: AppSettings.translation.remoteAPIKey.get()
                    ),
                    localFallback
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
