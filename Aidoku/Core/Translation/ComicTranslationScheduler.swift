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
            priority: priority,
            forceRefresh: forceRefresh,
            queue: ComicTranslationQueue.shared
        ) { ticketID in
            try await ComicTranslationQueue.shared.withPermit(priority: priority, ticketID: ticketID) {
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
actor ComicTranslationInFlightStore {
    static let shared = ComicTranslationInFlightStore()

    struct Lease: Sendable {
        let token: UUID
        let waiterId: UUID
        let task: Task<PageTranslationResult, Error>
        let didCoalesce: Bool
    }

    private struct Entry {
        let token: UUID
        let queueTicketID: UUID
        var priority: ComicTranslationScheduler.Priority
        let task: Task<PageTranslationResult, Error>
        var activeWaiters: Set<UUID>
    }

    private var entries: [String: Entry] = [:]

    init() {}

    func acquireOrStart(
        cacheKey: String,
        priority: ComicTranslationScheduler.Priority = .preload,
        forceRefresh: Bool,
        queue: ComicTranslationQueue = .shared,
        operation: @escaping @Sendable (UUID) async throws -> PageTranslationResult
    ) async -> Lease {
        let waiterId = UUID()
        if !forceRefresh, var existing = entries[cacheKey] {
            existing.activeWaiters.insert(waiterId)
            let shouldPromote = priority > existing.priority
            if shouldPromote {
                existing.priority = priority
            }
            entries[cacheKey] = existing
            if shouldPromote {
                await queue.promote(ticketID: existing.queueTicketID, to: priority)
            }
            return Lease(token: existing.token, waiterId: waiterId, task: existing.task, didCoalesce: true)
        }

        let displaced = forceRefresh ? entries.removeValue(forKey: cacheKey) : nil
        displaced?.task.cancel()

        let token = UUID()
        let queueTicketID = UUID()
        let task = Task<PageTranslationResult, Error> {
            defer {
                Task {
                    await self.finish(cacheKey: cacheKey, token: token)
                    await queue.clearTicket(queueTicketID)
                }
            }
            return try await operation(queueTicketID)
        }
        entries[cacheKey] = Entry(
            token: token,
            queueTicketID: queueTicketID,
            priority: priority,
            task: task,
            activeWaiters: [waiterId]
        )
        if let displaced {
            await queue.clearTicket(displaced.queueTicketID)
        }
        return Lease(token: token, waiterId: waiterId, task: task, didCoalesce: false)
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
actor ComicTranslationQueue {
    static let shared = ComicTranslationQueue()

    private struct Waiter {
        let id: UUID
        let ticketID: UUID?
        var priority: ComicTranslationScheduler.Priority
        let sequence: UInt64
        let continuation: CheckedContinuation<Void, Error>
    }

    private static let maxRetiredTickets = 256

    private var isRunning = false
    private var activeTicketID: UUID?
    private var nextSequence: UInt64 = 0
    private var waiters: [Waiter] = []
    private var promotedPriorities: [UUID: ComicTranslationScheduler.Priority] = [:]
    private var retiredTickets: Set<UUID> = []
    private var retiredTicketOrder: [UUID] = []

    var pendingPromotionCount: Int { promotedPriorities.count }

    init() {}

    func withPermit<T: Sendable>(
        priority: ComicTranslationScheduler.Priority,
        ticketID: UUID? = nil,
        operation: @Sendable () async throws -> T
    ) async throws -> T {
        try await acquire(priority: priority, ticketID: ticketID)
        do {
            let result = try await operation()
            release()
            return result
        } catch {
            release()
            throw error
        }
    }

    func promote(ticketID: UUID, to priority: ComicTranslationScheduler.Priority) {
        if activeTicketID == ticketID || retiredTickets.contains(ticketID) {
            return
        }
        if let index = waiters.firstIndex(where: { $0.ticketID == ticketID }) {
            if priority > waiters[index].priority {
                waiters[index].priority = priority
            }
            return
        }
        if let existing = promotedPriorities[ticketID] {
            if priority > existing {
                promotedPriorities[ticketID] = priority
            }
        } else {
            promotedPriorities[ticketID] = priority
        }
    }

    func clearTicket(_ ticketID: UUID) {
        retireTicket(ticketID)
    }

    private func retireTicket(_ ticketID: UUID?) {
        guard let ticketID else { return }
        promotedPriorities.removeValue(forKey: ticketID)
        if retiredTickets.insert(ticketID).inserted {
            retiredTicketOrder.append(ticketID)
            while retiredTicketOrder.count > Self.maxRetiredTickets, !retiredTicketOrder.isEmpty {
                let evicted = retiredTicketOrder.removeFirst()
                retiredTickets.remove(evicted)
            }
        }
    }

    private func acquire(
        priority: ComicTranslationScheduler.Priority,
        ticketID: UUID?
    ) async throws {
        if Task.isCancelled {
            retireTicket(ticketID)
            throw CancellationError()
        }
        let effectivePriority: ComicTranslationScheduler.Priority
        if let ticketID, let promoted = promotedPriorities.removeValue(forKey: ticketID) {
            effectivePriority = max(priority, promoted)
        } else {
            effectivePriority = priority
        }

        if !isRunning {
            isRunning = true
            activeTicketID = ticketID
            return
        }

        let waiterID = UUID()
        try await withTaskCancellationHandler {
            try await withCheckedThrowingContinuation { (continuation: CheckedContinuation<Void, Error>) in
                let finalPriority: ComicTranslationScheduler.Priority
                if let ticketID, let latePromoted = promotedPriorities.removeValue(forKey: ticketID) {
                    finalPriority = max(effectivePriority, latePromoted)
                } else {
                    finalPriority = effectivePriority
                }
                if Task.isCancelled {
                    retireTicket(ticketID)
                    continuation.resume(throwing: CancellationError())
                    return
                }
                if !isRunning {
                    isRunning = true
                    activeTicketID = ticketID
                    continuation.resume()
                    return
                }
                let sequence = nextSequence
                nextSequence &+= 1
                waiters.append(
                    Waiter(
                        id: waiterID,
                        ticketID: ticketID,
                        priority: finalPriority,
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
        retireTicket(activeTicketID)
        guard !waiters.isEmpty else {
            isRunning = false
            activeTicketID = nil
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
        activeTicketID = next.ticketID
        next.continuation.resume()
    }

    private func cancelWaiter(id: UUID) {
        guard let index = waiters.firstIndex(where: { $0.id == id }) else { return }
        let waiter = waiters.remove(at: index)
        retireTicket(waiter.ticketID)
        waiter.continuation.resume(throwing: CancellationError())
    }
}
