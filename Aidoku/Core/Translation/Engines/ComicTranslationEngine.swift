//
//  ComicTranslationEngine.swift
//  Aidoku
//
//  Created by Aidoku Contributors on 11/30/26.
//

import Foundation
#if canImport(Translation)
import Translation
#endif
#if canImport(FoundationModels)
import FoundationModels
#endif

/// Protocol implemented by local on-device comic translation engines.
@available(iOS 18.0, *)
protocol ComicTranslationEngine: Sendable {
    var id: String { get }
    var displayName: String { get }

    func translate(
        bubbles: [OCRTextBubble],
        sourceLanguage: Locale.Language,
        targetLanguage: Locale.Language,
        context: PageTranslationContext
    ) async throws -> [String]
}

/// Availability probes for Apple Translation language packs and Apple Intelligence models.
struct ComicTranslationCapabilities: Sendable {
    enum PackStatus: Equatable, Sendable {
        case installed
        case downloadable
        case unsupported
        case unavailableOS
    }

    enum LLMAvailability: Equatable, Sendable {
        case available
        case notEnabled
        case modelNotReady
        case deviceNotEligible
        case unavailableOS
    }

    @available(iOS 16.0, *)
    static func packStatus(
        for source: ComicSourceLanguage,
        to target: Locale.Language = Locale.Language(identifier: "en")
    ) async -> PackStatus {
        #if canImport(Translation)
        if #available(iOS 18.0, *) {
            return await Task.detached(priority: .userInitiated) {
                await statusWithTimeout(source: source, target: target)
            }.value
        }
        #endif
        return .unavailableOS
    }

    static func koreanEnglishPackStatus() async -> PackStatus {
        if #available(iOS 16.0, *) {
            return await packStatus(for: .korean)
        }
        return .unavailableOS
    }

    static func allPackStatuses() async -> [ComicSourceLanguage: PackStatus] {
        #if canImport(Translation)
        if #available(iOS 18.0, *) {
            let target = Locale.Language(identifier: "en")
            return await Task.detached(priority: .userInitiated) {
                await withTaskGroup(of: (ComicSourceLanguage, PackStatus).self) { group in
                    for language in ComicSourceLanguage.allCases {
                        group.addTask {
                            let status = await statusWithTimeout(source: language, target: target)
                            return (language, status)
                        }
                    }

                    var statuses: [ComicSourceLanguage: PackStatus] = [:]
                    for await (language, status) in group {
                        statuses[language] = status
                    }
                    return statuses
                }
            }.value
        }
        #endif
        return ComicSourceLanguage.allCases.reduce(into: [:]) { statuses, language in
            statuses[language] = .unavailableOS
        }
    }

    static func appleIntelligenceStatus() -> LLMAvailability {
        #if canImport(FoundationModels)
        if #available(iOS 26.0, *) {
            switch SystemLanguageModel.default.availability {
                case .available:
                    return .available
                case let .unavailable(reason):
                    switch reason {
                        case .appleIntelligenceNotEnabled:
                            return .notEnabled
                        case .modelNotReady:
                            return .modelNotReady
                        case .deviceNotEligible:
                            return .deviceNotEligible
                        @unknown default:
                            return .deviceNotEligible
                    }
            }
        }
        #endif
        return .unavailableOS
    }

    /// Evaluates Apple Intelligence availability off the main actor.
    static func appleIntelligenceStatusAsync() async -> LLMAvailability {
        await Task.detached(priority: .userInitiated) {
            appleIntelligenceStatus()
        }.value
    }

    #if canImport(Translation)
    @available(iOS 18.0, *)
    private static func statusWithTimeout(
        source: ComicSourceLanguage,
        target: Locale.Language
    ) async -> PackStatus {
        await withTimeout(seconds: 3, fallback: .downloadable) {
            // Instantiate per detached probe so non-Sendable LanguageAvailability never crosses concurrency domains.
            let availability = LanguageAvailability()
            let status = await availability.status(
                from: source.localeLanguage,
                to: target
            )
            switch status {
                case .installed:
                    return .installed
                case .supported:
                    return .downloadable
                case .unsupported:
                    return .unsupported
                @unknown default:
                    return .unsupported
            }
        }
    }

    /// Races an async operation against a deadline without blocking on hung XPC continuations.
    private static func withTimeout<T: Sendable>(
        seconds: Double,
        fallback: T,
        operation: @escaping @Sendable () async -> T
    ) async -> T {
        let gate = TimeoutContinuation<T>()
        let nanoseconds = UInt64(max(0, seconds) * 1_000_000_000)

        let workTask = Task.detached(priority: .userInitiated) {
            let result = await operation()
            gate.resolve(with: result)
        }
        let timeoutTask = Task.detached(priority: .userInitiated) {
            try? await Task.sleep(nanoseconds: nanoseconds)
            gate.resolve(with: fallback)
        }

        return await withTaskCancellationHandler {
            let value = await withCheckedContinuation { continuation in
                gate.install(continuation)
            }
            workTask.cancel()
            timeoutTask.cancel()
            return value
        } onCancel: {
            workTask.cancel()
            timeoutTask.cancel()
            gate.resolve(with: fallback)
        }
    }
    #endif
}

#if canImport(Translation)
/// Thread-safe single-shot continuation bridge ensuring exactly-once resolution across timeout races.
private final class TimeoutContinuation<Value: Sendable>: @unchecked Sendable {
    private enum State {
        case waiting(CheckedContinuation<Value, Never>?)
        case resolved(Value)
    }

    private let lock = NSLock()
    private var state: State = .waiting(nil)

    func install(_ continuation: CheckedContinuation<Value, Never>) {
        lock.lock()
        switch state {
            case .waiting:
                state = .waiting(continuation)
                lock.unlock()
            case let .resolved(value):
                lock.unlock()
                continuation.resume(returning: value)
        }
    }

    func resolve(with value: Value) {
        lock.lock()
        switch state {
            case let .waiting(continuation):
                state = .resolved(value)
                lock.unlock()
                continuation?.resume(returning: value)
            case .resolved:
                lock.unlock()
        }
    }
}
#endif
