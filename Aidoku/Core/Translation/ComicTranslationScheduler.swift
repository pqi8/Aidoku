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

    static func translate(
        image: UIImage,
        context: PageTranslationContext,
        mode: TranslationEngineMode,
        priority: Priority,
        forceRefresh: Bool = false,
        service: ComicTranslationService = .shared,
        cache: ComicTranslationCache = .shared,
        languageLock: ComicChapterLanguageLock = .shared
    ) async throws -> PageTranslationResult {
        try Task.checkCancellation()
        let pageIdentifier = context.pageIdentifier
        let chapterKey = context.chapterIdentifier ?? ComicTranslationService.deriveChapterKey(from: pageIdentifier)
        let overrideLanguage = await languageLock.userOverride(for: chapterKey)?.rawValue ?? "auto"
        let cacheKey = service.cacheKey(
            for: pageIdentifier,
            mode: mode,
            sourceLanguage: overrideLanguage
        )

        if !forceRefresh, let cached = await cache.result(forKey: cacheKey) {
            return cached
        }
        if forceRefresh {
            await service.invalidateCache(
                pageIdentifier: pageIdentifier,
                mode: mode,
                sourceLanguage: overrideLanguage
            )
        }

        try Task.checkCancellation()

        let lease = await ComicTranslationInFlightStore.shared.acquireOrStart(
            cacheKey: cacheKey,
            forceRefresh: forceRefresh
        ) {
            try await ComicTranslationQueue.shared.withPermit(priority: priority) {
                try Task.checkCancellation()
                return try await service.translatePage(
                    image: image,
                    context: context,
                    mode: mode,
                    forceRefresh: forceRefresh
                )
            }
        }

        let waiterBridge = InFlightWaiterBridge()
        let relayTask = Task<Void, Never> {
            do {
                let value = try await lease.task.value
                waiterBridge.resolve(.success(value))
            } catch {
                waiterBridge.resolve(.failure(error))
            }
        }

        do {
            let result = try await withTaskCancellationHandler {
                try await withCheckedThrowingContinuation { continuation in
                    waiterBridge.install(continuation)
                }
            } onCancel: {
                waiterBridge.resolve(.failure(CancellationError()))
                Task {
                    await ComicTranslationInFlightStore.shared.releaseWaiter(
                        cacheKey: cacheKey,
                        token: lease.token,
                        waiterId: lease.waiterId,
                        cancelIfLast: true
                    )
                }
            }
            relayTask.cancel()
            await ComicTranslationInFlightStore.shared.releaseWaiter(
                cacheKey: cacheKey,
                token: lease.token,
                waiterId: lease.waiterId,
                cancelIfLast: false
            )
            return result
        } catch {
            relayTask.cancel()
            await ComicTranslationInFlightStore.shared.releaseWaiter(
                cacheKey: cacheKey,
                token: lease.token,
                waiterId: lease.waiterId,
                cancelIfLast: true
            )
            throw error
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
            }

            guard !Task.isCancelled else { return }
            await onStateChange(.translating)

            do {
                let result = try await translate(
                    image: image,
                    context: context,
                    mode: mode,
                    priority: priority,
                    forceRefresh: forceRefresh
                )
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
private actor ComicTranslationInFlightStore {
    static let shared = ComicTranslationInFlightStore()

    struct Lease: Sendable {
        let token: UUID
        let waiterId: UUID
        let task: Task<PageTranslationResult, Error>
    }

    private struct Entry {
        let token: UUID
        let task: Task<PageTranslationResult, Error>
        var activeWaiters: Set<UUID>
    }

    private var entries: [String: Entry] = [:]

    func acquireOrStart(
        cacheKey: String,
        forceRefresh: Bool,
        operation: @escaping @Sendable () async throws -> PageTranslationResult
    ) -> Lease {
        let waiterId = UUID()
        if !forceRefresh, var existing = entries[cacheKey] {
            existing.activeWaiters.insert(waiterId)
            entries[cacheKey] = existing
            return Lease(token: existing.token, waiterId: waiterId, task: existing.task)
        }

        let token = UUID()
        let task = Task<PageTranslationResult, Error> {
            defer {
                Task {
                    await self.finish(cacheKey: cacheKey, token: token)
                }
            }
            return try await operation()
        }
        entries[cacheKey] = Entry(token: token, task: task, activeWaiters: [waiterId])
        return Lease(token: token, waiterId: waiterId, task: task)
    }

    func releaseWaiter(
        cacheKey: String,
        token: UUID,
        waiterId: UUID,
        cancelIfLast: Bool
    ) {
        guard var entry = entries[cacheKey], entry.token == token else { return }
        entry.activeWaiters.remove(waiterId)
        if cancelIfLast && entry.activeWaiters.isEmpty {
            entries.removeValue(forKey: cacheKey)
            entry.task.cancel()
        } else {
            entries[cacheKey] = entry
        }
    }

    private func finish(cacheKey: String, token: UUID) {
        guard let entry = entries[cacheKey], entry.token == token else { return }
        entries.removeValue(forKey: cacheKey)
    }
}

private final class InFlightWaiterBridge: @unchecked Sendable {
    private enum State {
        case waiting(CheckedContinuation<PageTranslationResult, Error>?)
        case resolved(Result<PageTranslationResult, Error>)
    }

    private let lock = NSLock()
    private var state: State = .waiting(nil)

    func install(_ continuation: CheckedContinuation<PageTranslationResult, Error>) {
        lock.lock()
        switch state {
            case .waiting:
                state = .waiting(continuation)
                lock.unlock()
            case let .resolved(result):
                lock.unlock()
                continuation.resume(with: result)
        }
    }

    func resolve(_ result: Result<PageTranslationResult, Error>) {
        lock.lock()
        switch state {
            case let .waiting(continuation):
                state = .resolved(result)
                lock.unlock()
                continuation?.resume(with: result)
            case .resolved:
                lock.unlock()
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
