//
//  ComicTranslationScheduler.swift
//  Aidoku
//
//  Created by Aidoku Contributors on 11/30/26.
//

import UIKit

/// Prioritized serial scheduler ensuring visible pages preempt preloads while capping concurrency to 1.
@available(iOS 18.0, *)
enum ComicTranslationScheduler {
    enum Priority: Int, Comparable, Sendable {
        case preload = 0
        case visible = 1

        static func < (lhs: Self, rhs: Self) -> Bool {
            lhs.rawValue < rhs.rawValue
        }
    }

    static func schedule(
        image: UIImage,
        context: PageTranslationContext,
        mode: TranslationEngineMode,
        priority: Priority,
        forceRefresh: Bool = false,
        onStateChange: @MainActor @Sendable @escaping (PageTranslationState) -> Void
    ) -> Task<Void, Never> {
        Task {
            guard !Task.isCancelled else { return }
            let pageIdentifier = context.pageIdentifier
            let chapterKey = context.chapterIdentifier ?? ComicTranslationService.deriveChapterKey(from: pageIdentifier)
            let overrideLanguage = await ComicChapterLanguageLock.shared.userOverride(for: chapterKey)?.rawValue ?? "auto"

            if !forceRefresh {
                let cacheKey = ComicTranslationService.shared.cacheKey(
                    for: pageIdentifier,
                    mode: mode,
                    sourceLanguage: overrideLanguage
                )
                if let cached = await ComicTranslationCache.shared.result(forKey: cacheKey) {
                    guard !Task.isCancelled else { return }
                    await onStateChange(.translated(cached))
                    return
                }
            } else {
                await ComicTranslationService.shared.invalidateCache(
                    pageIdentifier: pageIdentifier,
                    mode: mode,
                    sourceLanguage: overrideLanguage
                )
            }

            guard !Task.isCancelled else { return }
            await onStateChange(.translating)

            do {
                let result = try await ComicTranslationQueue.shared.withPermit(priority: priority) {
                    try Task.checkCancellation()
                    return try await ComicTranslationService.shared.translatePage(
                        image: image,
                        context: context,
                        mode: mode,
                        forceRefresh: forceRefresh
                    )
                }
                guard !Task.isCancelled else { return }
                await onStateChange(.translated(result))
            } catch is CancellationError, ComicTranslationError.cancelled {
                // Cancelled translations should leave UI state undisturbed.
            } catch let ComicTranslationError.languagePackNotInstalled(language) {
                guard !Task.isCancelled else { return }
                await onStateChange(.needsLanguagePack(language))
            } catch let ComicTranslationError.localModelNotDownloaded(model) {
                guard !Task.isCancelled else { return }
                await onStateChange(.needsLocalModel(model))
            } catch {
                guard !Task.isCancelled else { return }
                await onStateChange(.failed(error.localizedDescription))
            }
        }
    }
}

@available(iOS 18.0, *)
private actor ComicTranslationQueue {
    static let shared = ComicTranslationQueue()

    private struct Waiter {
        let id: UUID
        let priority: ComicTranslationScheduler.Priority
        let sequence: UInt64
        let continuation: CheckedContinuation<Void, Error>
    }

    private var isRunning = false
    private var nextSequence: UInt64 = 0
    private var waiters: [Waiter] = []

    func withPermit<T: Sendable>(
        priority: ComicTranslationScheduler.Priority,
        operation: @Sendable () async throws -> T
    ) async throws -> T {
        try await acquire(priority: priority)
        do {
            let result = try await operation()
            release()
            return result
        } catch {
            release()
            throw error
        }
    }

    private func acquire(priority: ComicTranslationScheduler.Priority) async throws {
        try Task.checkCancellation()
        if !isRunning {
            isRunning = true
            return
        }

        let waiterID = UUID()
        try await withTaskCancellationHandler {
            try await withCheckedThrowingContinuation { (continuation: CheckedContinuation<Void, Error>) in
                if Task.isCancelled {
                    continuation.resume(throwing: CancellationError())
                    return
                }
                if !isRunning {
                    isRunning = true
                    continuation.resume()
                    return
                }
                let sequence = nextSequence
                nextSequence &+= 1
                waiters.append(
                    Waiter(
                        id: waiterID,
                        priority: priority,
                        sequence: sequence,
                        continuation: continuation
                    )
                )
            }
        } onCancel: {
            Task {
                await self.cancelWaiter(id: waiterID)
            }
        }
    }

    private func release() {
        guard !waiters.isEmpty else {
            isRunning = false
            return
        }
        var bestIndex = 0
        for index in waiters.indices.dropFirst() {
            let candidate = waiters[index]
            let currentBest = waiters[bestIndex]
            if candidate.priority > currentBest.priority
                || (candidate.priority == currentBest.priority && candidate.sequence < currentBest.sequence) {
                bestIndex = index
            }
        }
        let next = waiters.remove(at: bestIndex)
        next.continuation.resume()
    }

    private func cancelWaiter(id: UUID) {
        guard let index = waiters.firstIndex(where: { $0.id == id }) else { return }
        let waiter = waiters.remove(at: index)
        waiter.continuation.resume(throwing: CancellationError())
    }
}
