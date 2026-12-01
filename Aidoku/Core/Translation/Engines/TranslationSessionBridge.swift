//
//  TranslationSessionBridge.swift
//  Aidoku
//
//  Created by Aidoku Contributors on 11/30/26.
//

#if canImport(Translation)
import SwiftUI
import Translation

/// Bridges SwiftUI's `.translationTask` lifecycle to async callers for language pack downloads
/// and iOS 18-25 hosted translation sessions.
@available(iOS 18.0, *)
@MainActor
final class TranslationSessionBridge: ObservableObject {
    static let shared = TranslationSessionBridge()

    @Published var configuration: TranslationSession.Configuration?

    private enum JobKind: Sendable {
        case prepare
        case translate([String])
    }

    private enum JobOutcome: Sendable {
        case prepared
        case translated([String])
    }

    private struct PendingJob {
        let id: UUID
        let kind: JobKind
        let source: Locale.Language
        let continuation: CheckedContinuation<JobOutcome, Error>
    }

    private var activeHostCount = 0
    private var isTurnBusy = false
    private var turnWaiters: [(id: UUID, continuation: CheckedContinuation<Void, Error>)] = []
    private var pendingJob: PendingJob?
    private var inFlightContinuations: [UUID: CheckedContinuation<JobOutcome, Error>] = [:]

    private init() {}

    func registerHost() {
        activeHostCount += 1
    }

    func unregisterHost() {
        activeHostCount = max(0, activeHostCount - 1)
        guard activeHostCount == 0 else { return }

        if let job = pendingJob {
            pendingJob = nil
            job.continuation.resume(throwing: Self.packNotInstalledError(for: job.source))
        }
        let inFlight = inFlightContinuations
        inFlightContinuations.removeAll()
        for continuation in inFlight.values {
            continuation.resume(throwing: CancellationError())
        }
        configuration = nil
    }

    func requestLanguagePackDownload(source: Locale.Language, target: Locale.Language) async throws {
        guard activeHostCount > 0 else {
            throw Self.packNotInstalledError(for: source)
        }
        _ = try await runHostedJob(kind: .prepare, source: source, target: target)
    }

    func translateWithHostedSession(
        texts: [String],
        source: Locale.Language,
        target: Locale.Language
    ) async throws -> [String] {
        guard !texts.isEmpty else { return [] }
        let outcome = try await runHostedJob(kind: .translate(texts), source: source, target: target)
        switch outcome {
            case let .translated(results):
                return results
            case .prepared:
                return texts
        }
    }

    nonisolated func handleSession(_ session: TranslationSession) async {
        guard let job = await takePendingJob() else { return }
        do {
            switch job.kind {
                case .prepare:
                    try await session.prepareTranslation()
                    await completeJob(id: job.id, result: .success(.prepared))
                case let .translate(texts):
                    let translated = try await session.translateInOrder(texts)
                    await completeJob(id: job.id, result: .success(.translated(translated)))
            }
        } catch {
            await completeJob(
                id: job.id,
                result: .failure(ComicTranslationError.mapped(from: error, sourceLanguage: job.source))
            )
        }
    }

    private func runHostedJob(
        kind: JobKind,
        source: Locale.Language,
        target: Locale.Language
    ) async throws -> JobOutcome {
        try await acquireTurn()
        defer {
            configuration = nil
            releaseTurn()
        }

        try Task.checkCancellation()
        guard activeHostCount > 0 else {
            throw Self.packNotInstalledError(for: source)
        }

        // Reset to nil and yield a runloop turn so SwiftUI always fires `.translationTask`.
        configuration = nil
        try await Task.sleep(nanoseconds: 10_000_000)

        try Task.checkCancellation()
        guard activeHostCount > 0 else {
            throw Self.packNotInstalledError(for: source)
        }

        let jobID = UUID()
        return try await withTaskCancellationHandler {
            try await withCheckedThrowingContinuation { continuation in
                if Task.isCancelled {
                    continuation.resume(throwing: CancellationError())
                    return
                }
                guard activeHostCount > 0 else {
                    continuation.resume(throwing: Self.packNotInstalledError(for: source))
                    return
                }
                pendingJob = PendingJob(id: jobID, kind: kind, source: source, continuation: continuation)
                configuration = TranslationSession.Configuration(source: source, target: target)
            }
        } onCancel: {
            Task { @MainActor [weak self] in
                self?.cancelJob(id: jobID)
            }
        }
    }

    private func acquireTurn() async throws {
        try Task.checkCancellation()
        if !isTurnBusy {
            isTurnBusy = true
            return
        }

        let waiterID = UUID()
        try await withTaskCancellationHandler {
            try await withCheckedThrowingContinuation { (continuation: CheckedContinuation<Void, Error>) in
                if Task.isCancelled {
                    continuation.resume(throwing: CancellationError())
                    return
                }
                if !isTurnBusy {
                    isTurnBusy = true
                    continuation.resume()
                    return
                }
                turnWaiters.append((id: waiterID, continuation: continuation))
            }
        } onCancel: {
            Task { @MainActor [weak self] in
                self?.cancelTurnWaiter(id: waiterID)
            }
        }
    }

    private func releaseTurn() {
        if turnWaiters.isEmpty {
            isTurnBusy = false
            return
        }
        let next = turnWaiters.removeFirst()
        next.continuation.resume()
    }

    private func cancelTurnWaiter(id: UUID) {
        guard let index = turnWaiters.firstIndex(where: { $0.id == id }) else { return }
        let waiter = turnWaiters.remove(at: index)
        waiter.continuation.resume(throwing: CancellationError())
    }

    private struct TakenJob: Sendable {
        let id: UUID
        let kind: JobKind
        let source: Locale.Language
    }

    private func takePendingJob() -> TakenJob? {
        guard let job = pendingJob else { return nil }
        pendingJob = nil
        inFlightContinuations[job.id] = job.continuation
        return TakenJob(id: job.id, kind: job.kind, source: job.source)
    }

    private nonisolated static func packNotInstalledError(for source: Locale.Language) -> ComicTranslationError {
        .languagePackNotInstalled(ComicSourceLanguage.from(localeLanguage: source) ?? .korean)
    }

    private func completeJob(id: UUID, result: Result<JobOutcome, Error>) {
        guard let continuation = inFlightContinuations.removeValue(forKey: id) else { return }
        continuation.resume(with: result)
    }

    private func cancelJob(id: UUID) {
        if let job = pendingJob, job.id == id {
            pendingJob = nil
            configuration = nil
            job.continuation.resume(throwing: CancellationError())
            return
        }
        if let continuation = inFlightContinuations.removeValue(forKey: id) {
            configuration = nil
            continuation.resume(throwing: CancellationError())
        }
    }
}

/// Zero-size invisible host view that supplies a SwiftUI `.translationTask` environment.
@available(iOS 18.0, *)
@MainActor
struct TranslationSessionHostView: View {
    @ObservedObject private var bridge: TranslationSessionBridge

    init(bridge: TranslationSessionBridge? = nil) {
        self.bridge = bridge ?? .shared
    }

    var body: some View {
        ZStack {
            Color.clear
            if let config = bridge.configuration {
                Color.clear
                    .translationTask(config) { session in
                        await bridge.handleSession(session)
                    }
            }
        }
        .frame(width: 1, height: 1)
        .allowsHitTesting(false)
        .onAppear {
            bridge.registerHost()
        }
        .onDisappear {
            bridge.unregisterHost()
        }
    }
}
#endif
