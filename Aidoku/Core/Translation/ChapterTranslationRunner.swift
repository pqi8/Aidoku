//
//  ChapterTranslationRunner.swift
//  Aidoku
//
//  Created by Aidoku Contributors on 12/01/26.
//

import AidokuRunner
import Nuke
import UIKit

/// Continuously pre-translates all image pages in the active chapter ahead of the reader's scroll position.
@available(iOS 18.0, *)
@MainActor
final class ChapterTranslationRunner {
    struct Progress: Equatable, Sendable {
        let completed: Int
        let total: Int
        let isRunning: Bool
    }

    private(set) var progress = Progress(completed: 0, total: 0, isRunning: false)
    var isRunning: Bool { progress.isRunning }

    var onProgressChange: ((Progress) -> Void)?
    var onBlockingState: ((PageTranslationState) -> Void)?

    private let prefetcher = ImagePrefetcher(pipeline: .shared, destination: .diskCache)
    private var runTask: Task<Void, Never>?
    private var lookaheadPrefetchTask: Task<Void, Never>?
    private var activeRunKey: String?
    private var isCompletedForActiveRun = false
    private var anchorIndex = 0
    private nonisolated(unsafe) var memoryWarningObserver: NSObjectProtocol?

    init() {
        memoryWarningObserver = NotificationCenter.default.addObserver(
            forName: UIApplication.didReceiveMemoryWarningNotification,
            object: nil,
            queue: nil
        ) { _ in
            Task { @MainActor [weak self] in
                self?.stop()
            }
        }
    }

    deinit {
        if let memoryWarningObserver {
            NotificationCenter.default.removeObserver(memoryWarningObserver)
        }
    }

    /// Selects the next untranslated page index starting at `anchorIndex` forward, wrapping around to earlier pages.
    nonisolated static func nextPageIndex(
        totalCount: Int,
        anchorIndex: Int,
        completed: Set<Int>
    ) -> Int? {
        guard totalCount > 0, completed.count < totalCount else { return nil }
        let clampedAnchor = min(max(anchorIndex, 0), totalCount - 1)
        for index in clampedAnchor..<totalCount where !completed.contains(index) {
            return index
        }
        for index in 0..<clampedAnchor where !completed.contains(index) {
            return index
        }
        return nil
    }

    func updateAnchorPage(_ oneBasedPage: Int) {
        anchorIndex = max(0, oneBasedPage - 1)
    }

    func stop() {
        runTask?.cancel()
        runTask = nil
        lookaheadPrefetchTask?.cancel()
        lookaheadPrefetchTask = nil
        prefetcher.stopPrefetching()
        activeRunKey = nil
        isCompletedForActiveRun = false
        if progress.isRunning {
            let updated = Progress(completed: progress.completed, total: progress.total, isRunning: false)
            progress = updated
            onProgressChange?(updated)
        }
    }

    // swiftlint:disable:next function_parameter_count
    func start(
        pages: [Page],
        startPage: Int,
        chapterIdentifier: String,
        chapterLanguage: String?,
        readingRightToLeft: Bool,
        source: AidokuRunner.Source?,
        temporaryPageStore: ReaderTemporaryPageStore,
        mode: TranslationEngineMode,
        forceRestart: Bool = false
    ) {
        let imagePages = pages.filter { $0.type == .imagePage && !$0.isTextPage }
        guard !imagePages.isEmpty else {
            stop()
            return
        }

        let overrideCode = ComicChapterLanguageLock.shared.cachedUserOverride(for: chapterIdentifier)?.rawValue ?? "auto"
        let runKey = "\(chapterIdentifier)|\(AppSettings.translation.activeEngineSignature)|\(overrideCode)|\(imagePages.count)"

        if !forceRestart, runKey == activeRunKey, isRunning || isCompletedForActiveRun {
            updateAnchorPage(startPage)
            return
        }

        stop()
        activeRunKey = runKey
        isCompletedForActiveRun = false
        anchorIndex = min(max(0, startPage - 1), imagePages.count - 1)

        runTask = Task { @MainActor [weak self] in
            guard let self else { return }
            await self.runLoop(
                runKey: runKey,
                imagePages: imagePages,
                chapterIdentifier: chapterIdentifier,
                chapterLanguage: chapterLanguage,
                readingRightToLeft: readingRightToLeft,
                overrideCode: overrideCode,
                source: source,
                temporaryPageStore: temporaryPageStore,
                mode: mode
            )
        }
    }

    // swiftlint:disable:next function_parameter_count
    private func runLoop(
        runKey: String,
        imagePages: [Page],
        chapterIdentifier: String,
        chapterLanguage: String?,
        readingRightToLeft: Bool,
        overrideCode: String,
        source: AidokuRunner.Source?,
        temporaryPageStore: ReaderTemporaryPageStore,
        mode: TranslationEngineMode
    ) async {
        var completedIndices: Set<Int> = []
        completedIndices.reserveCapacity(imagePages.count)

        for (index, page) in imagePages.enumerated() {
            if Task.isCancelled { return }
            let cacheKey = ComicTranslationService.shared.cacheKey(
                for: page.comicTranslationIdentifier(),
                mode: mode,
                sourceLanguage: overrideCode
            )
            if await ComicTranslationCache.shared.hasResult(forKey: cacheKey) {
                completedIndices.insert(index)
            }
        }

        guard !Task.isCancelled, activeRunKey == runKey else { return }

        if completedIndices.count == imagePages.count {
            isCompletedForActiveRun = true
            publishProgress(completed: imagePages.count, total: imagePages.count, isRunning: false)
            runTask = nil
            return
        }

        publishProgress(completed: completedIndices.count, total: imagePages.count, isRunning: true)

        var consecutiveFailures = 0
        var pendingPolishPageIds: [String] = []

        while !Task.isCancelled, activeRunKey == runKey {
            guard let nextIndex = Self.nextPageIndex(
                totalCount: imagePages.count,
                anchorIndex: anchorIndex,
                completed: completedIndices
            ) else {
                break
            }

            let pendingCompleted = completedIndices.union([nextIndex])
            if let lookaheadIndex = Self.nextPageIndex(
                totalCount: imagePages.count,
                anchorIndex: nextIndex + 1,
                completed: pendingCompleted
            ) {
                let lookaheadPage = imagePages[lookaheadIndex]
                lookaheadPrefetchTask?.cancel()
                lookaheadPrefetchTask = Task { @MainActor [weak self] in
                    await self?.prefetchImage(for: lookaheadPage, source: source, runKey: runKey)
                }
            }

            let page = imagePages[nextIndex]
            let nextSequentialPage = (nextIndex + 1 < imagePages.count) ? imagePages[nextIndex + 1] : nil
            let outcome = await processPage(
                page,
                nextSequentialPage: nextSequentialPage,
                chapterIdentifier: chapterIdentifier,
                chapterLanguage: chapterLanguage,
                readingRightToLeft: readingRightToLeft,
                source: source,
                temporaryPageStore: temporaryPageStore,
                mode: mode
            )

            guard !Task.isCancelled, activeRunKey == runKey else { return }

            switch outcome {
                case .succeeded:
                    consecutiveFailures = 0
                    completedIndices.insert(nextIndex)
                    publishProgress(completed: completedIndices.count, total: imagePages.count, isRunning: true)
                    if mode == .localLLM, AppSettings.translation.localModel.get().supportsScenePolish {
                        pendingPolishPageIds.append(page.comicTranslationIdentifier())
                        if pendingPolishPageIds.count >= 3 {
                            let windowIds = pendingPolishPageIds
                            pendingPolishPageIds.removeAll(keepingCapacity: true)
                            _ = await ComicTranslationService.shared.polishCachedChapterScene(
                                pageIdentifiers: windowIds,
                                chapterKey: chapterIdentifier,
                                mode: mode
                            )
                        }
                    }
                case .cancelled:
                    return
                case let .blocking(state):
                    lookaheadPrefetchTask?.cancel()
                    lookaheadPrefetchTask = nil
                    publishProgress(completed: completedIndices.count, total: imagePages.count, isRunning: false)
                    runTask = nil
                    onBlockingState?(state)
                    return
                case let .nonBlockingError(message):
                    consecutiveFailures += 1
                    let isUnreachableRemote = mode == .remoteLLM && message.contains("Cannot reach server")
                    if isUnreachableRemote || consecutiveFailures >= 2 {
                        lookaheadPrefetchTask?.cancel()
                        lookaheadPrefetchTask = nil
                        publishProgress(completed: completedIndices.count, total: imagePages.count, isRunning: false)
                        runTask = nil
                        onBlockingState?(.failed(message))
                        return
                    }
                    completedIndices.insert(nextIndex)
            }
        }

        if !Task.isCancelled, activeRunKey == runKey, pendingPolishPageIds.count >= 2,
           mode == .localLLM, AppSettings.translation.localModel.get().supportsScenePolish
        {
            _ = await ComicTranslationService.shared.polishCachedChapterScene(
                pageIdentifiers: pendingPolishPageIds,
                chapterKey: chapterIdentifier,
                mode: mode
            )
        }

        guard !Task.isCancelled, activeRunKey == runKey else { return }
        lookaheadPrefetchTask?.cancel()
        lookaheadPrefetchTask = nil
        isCompletedForActiveRun = completedIndices.count == imagePages.count
        publishProgress(completed: completedIndices.count, total: imagePages.count, isRunning: false)
        runTask = nil
    }

    private enum PageOutcome {
        case succeeded
        case cancelled
        case blocking(PageTranslationState)
        case nonBlockingError(String)
    }

    // swiftlint:disable:next function_parameter_count
    private func processPage(
        _ page: Page,
        nextSequentialPage: Page? = nil,
        chapterIdentifier: String,
        chapterLanguage: String?,
        readingRightToLeft: Bool,
        source: AidokuRunner.Source?,
        temporaryPageStore: ReaderTemporaryPageStore,
        mode: TranslationEngineMode
    ) async -> PageOutcome {
        guard let image = await loadImage(for: page, source: source, temporaryPageStore: temporaryPageStore) else {
            return Task.isCancelled ? .cancelled : .succeeded
        }

        var nextBubbles: [String] = []
        let wantsLookahead = mode == .remoteLLM
            || (mode == .localLLM && AppSettings.translation.localModel.get().usesRichV6Prompts)
        if wantsLookahead,
           let nextSequentialPage,
           let nextImage = await loadImage(
               for: nextSequentialPage,
               source: source,
               temporaryPageStore: temporaryPageStore
           )
        {
            nextBubbles = await ComicTranslationService.shared.preExtractLookahead(
                image: nextImage,
                pageIdentifier: nextSequentialPage.comicTranslationIdentifier(fallbackImage: nextImage),
                chapterIdentifier: chapterIdentifier,
                chapterLanguage: nextSequentialPage.language ?? chapterLanguage,
                readingRightToLeft: readingRightToLeft
            )
        }

        let context = PageTranslationContext(
            pageIdentifier: page.comicTranslationIdentifier(fallbackImage: image),
            chapterIdentifier: chapterIdentifier,
            chapterLanguage: page.language ?? chapterLanguage,
            readingRightToLeft: readingRightToLeft,
            nextBubbles: nextBubbles
        )

        do {
            _ = try await ComicTranslationScheduler.translate(
                image: image,
                context: context,
                mode: mode,
                priority: .preload,
                forceRefresh: false
            )
            return .succeeded
        } catch is CancellationError, ComicTranslationError.cancelled {
            return .cancelled
        } catch let ComicTranslationError.localModelNotDownloaded(model) {
            return .blocking(.needsLocalModel(model))
        } catch let ComicTranslationError.languagePackNotInstalled(language) {
            return .blocking(.needsLanguagePack(language))
        } catch {
            return .nonBlockingError(error.localizedDescription)
        }
    }

    private func publishProgress(completed: Int, total: Int, isRunning: Bool) {
        let updated = Progress(completed: completed, total: total, isRunning: isRunning)
        guard progress != updated else { return }
        progress = updated
        onProgressChange?(updated)
    }

    private func prefetchImage(for page: Page, source: AidokuRunner.Source?, runKey: String) async {
        guard
            !Task.isCancelled,
            activeRunKey == runKey,
            page.image == nil,
            page.zipURL == nil,
            let imageURL = page.imageURL,
            let url = URL(string: imageURL),
            !url.isFileURL
        else { return }
        let request = await ReaderPageView.imageRequest(url: url, context: page.context, source: source)
        guard !Task.isCancelled, activeRunKey == runKey else { return }
        prefetcher.startPrefetching(with: [request])
    }

    private func loadImage(
        for page: Page,
        source: AidokuRunner.Source?,
        temporaryPageStore: ReaderTemporaryPageStore
    ) async -> UIImage? {
        guard !Task.isCancelled else { return nil }

        if let image = page.image {
            return image
        }
        if let zipURLString = page.zipURL, let zipURL = URL(string: zipURLString), let filePath = page.imageURL {
            guard !filePath.lowercased().hasSuffix(".txt") else { return nil }
            guard let extractedURL = await temporaryPageStore.storeArchiveEntry(from: zipURL, path: filePath) else {
                return nil
            }
            return await loadImage(url: extractedURL, context: nil, source: source)
        }
        if let urlString = page.imageURL, let url = URL(string: urlString) {
            return await loadImage(url: url, context: page.context, source: source)
        }
        if let base64 = page.base64 {
            return await loadBase64Image(base64: base64, pageKey: page.key)
        }
        return nil
    }

    private func loadImage(
        url: URL,
        context: PageContext?,
        source: AidokuRunner.Source?
    ) async -> UIImage? {
        let request = await ReaderPageView.imageRequest(url: url, context: context, source: source)
        guard !Task.isCancelled else { return nil }

        let imageTask = ImagePipeline.shared.loadImage(with: request, completion: { _ in })
        return await withTaskCancellationHandler {
            do {
                return try await imageTask.response.image
            } catch {
                guard !Task.isCancelled else { return nil }
                if request.userInfo[.processesKey] as? Bool == true,
                   let processor = request.processors.first(where: { $0 is PageInterceptorProcessor }) as? PageInterceptorProcessor
                {
                    let result = await Task.detached {
                        try? processor.processWithoutImage(request: request)
                    }.value
                    return result?.image
                }
                return nil
            }
        } onCancel: {
            imageTask.cancel()
        }
    }

    private func loadBase64Image(base64: String, pageKey: String) async -> UIImage? {
        let fullKey = "\(pageKey)-\(ImageProcessingSettingsKey.getProcessorSettingsKey())"
        let request = ImageRequest(id: fullKey, data: { Data() })
        if let cached = ImagePipeline.shared.cache.cachedImage(for: request) {
            return cached.image
        }
        return await Task.detached {
            guard let data = Data(base64Encoded: base64) else { return nil }
            return UIImage(data: data)
        }.value
    }
}
