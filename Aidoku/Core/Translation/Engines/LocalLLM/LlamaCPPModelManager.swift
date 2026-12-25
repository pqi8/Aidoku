//
//  LlamaCPPModelManager.swift
//  Aidoku
//
//  Created by Aidoku Contributors on 11/30/26.
//

import Combine
import Foundation
import UIKit
#if canImport(llama)
import llama
#endif

/// Manages on-disk storage, download lifecycle, and status of local GGUF translation models.
@MainActor
final class LlamaCPPModelManager: NSObject, ObservableObject {
    enum ModelState: Equatable, Sendable {
        case notDownloaded
        case downloading(progress: Double, downloadedBytes: Int64, totalBytes: Int64)
        case downloaded(diskBytes: Int64)
        case failed(String)
    }

    private struct DownloadWaiter {
        let id: UUID
        let continuation: CheckedContinuation<URL, Error>
    }

    private struct ActiveDownload {
        let task: URLSessionDownloadTask
        var startedInBackground: Bool
        var waiters: [DownloadWaiter]
    }

    static let shared = LlamaCPPModelManager()

    private static let minimumValidFileBytes: Int64 = 10_000_000

    nonisolated static var modelDirectory: URL {
        FileManager.default.applicationSupportDirectory
            .appendingPathComponent("LocalLLMModels", isDirectory: true)
    }

    nonisolated static func modelFileURL(
        for model: LocalLLMModel,
        in directory: URL = modelDirectory
    ) -> URL {
        directory.appendingPathComponent(model.filename, isDirectory: false)
    }

    nonisolated static func fileSizeOnDisk(
        for model: LocalLLMModel,
        in directory: URL = modelDirectory,
        minimumValidBytes: Int64 = minimumValidFileBytes
    ) -> Int64? {
        let url = modelFileURL(for: model, in: directory)
        guard FileManager.default.fileExists(atPath: url.path) else { return nil }
        guard
            let attributes = try? FileManager.default.attributesOfItem(atPath: url.path),
            let fileSize = (attributes[.size] as? NSNumber)?.int64Value,
            fileSize >= minimumValidBytes
        else {
            return nil
        }
        return fileSize
    }

    nonisolated static func ensureModelDirectoryExists(at directory: URL = modelDirectory) throws {
        var directory = directory
        if !FileManager.default.fileExists(atPath: directory.path) {
            try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        }
        var resourceValues = URLResourceValues()
        resourceValues.isExcludedFromBackup = true
        try? directory.setResourceValues(resourceValues)
    }

    @Published private(set) var states: [LocalLLMModel: ModelState] = [:]

    nonisolated let storageDirectory: URL
    private nonisolated let minimumValidBytes: Int64
    private let delegateProxy = DownloadDelegateProxy()
    private lazy var urlSession: URLSession = URLSession(
        configuration: .default,
        delegate: delegateProxy,
        delegateQueue: nil
    )
    private var activeDownloads: [LocalLLMModel: ActiveDownload] = [:]

    init(
        storageDirectory: URL = LlamaCPPModelManager.modelDirectory,
        minimumValidBytes: Int64 = LlamaCPPModelManager.minimumValidFileBytes
    ) {
        self.storageDirectory = storageDirectory
        self.minimumValidBytes = minimumValidBytes
        super.init()
        delegateProxy.onProgress = { [weak self] model, progress, downloadedBytes, totalBytes in
            Task { @MainActor [weak self] in
                self?.handleDownloadProgress(
                    for: model,
                    progress: progress,
                    downloadedBytes: downloadedBytes,
                    totalBytes: totalBytes
                )
            }
        }
        delegateProxy.onCompletion = { [weak self] taskId, model, result in
            Task { @MainActor [weak self] in
                self?.handleDownloadCompletion(taskId: taskId, model: model, result: result)
            }
        }
        refreshStatesFromDisk()
    }

    nonisolated func modelFileURL(for model: LocalLLMModel) -> URL {
        Self.modelFileURL(for: model, in: storageDirectory)
    }

    nonisolated static func isDownloaded(_ model: LocalLLMModel) -> Bool {
        fileSizeOnDisk(for: model) != nil
    }

    nonisolated func isDownloaded(_ model: LocalLLMModel) -> Bool {
        Self.fileSizeOnDisk(for: model, in: storageDirectory, minimumValidBytes: minimumValidBytes) != nil
    }

    var downloadedModels: [LocalLLMModel] {
        LocalLLMModel.allCases.filter {
            if case .downloaded = states[$0] {
                return true
            }
            return false
        }
    }

    var totalDownloadedBytes: Int64 {
        LocalLLMModel.allCases.reduce(into: Int64(0)) { total, model in
            if case let .downloaded(diskBytes) = states[model] {
                total += diskBytes
            }
        }
    }

    func diskBytes(for model: LocalLLMModel) -> Int64? {
        if case let .downloaded(diskBytes) = states[model] {
            return diskBytes
        }
        return nil
    }

    func refreshStatesFromDisk() {
        for model in LocalLLMModel.allCases {
            if activeDownloads[model] != nil {
                continue
            }
            if let bytes = Self.fileSizeOnDisk(
                for: model,
                in: storageDirectory,
                minimumValidBytes: minimumValidBytes
            ) {
                states[model] = .downloaded(diskBytes: bytes)
            } else if case .failed = states[model] {
                continue
            } else {
                states[model] = .notDownloaded
            }
        }
    }

    func startDownload(_ model: LocalLLMModel) {
        if let bytes = Self.fileSizeOnDisk(
            for: model,
            in: storageDirectory,
            minimumValidBytes: minimumValidBytes
        ) {
            states[model] = .downloaded(diskBytes: bytes)
            return
        }
        if var existing = activeDownloads[model] {
            existing.startedInBackground = true
            activeDownloads[model] = existing
            return
        }
        _ = enqueueDownloadTask(for: model, startedInBackground: true)
    }

    func download(_ model: LocalLLMModel) async throws -> URL {
        try Task.checkCancellation()

        if let bytes = Self.fileSizeOnDisk(
            for: model,
            in: storageDirectory,
            minimumValidBytes: minimumValidBytes
        ) {
            states[model] = .downloaded(diskBytes: bytes)
            return modelFileURL(for: model)
        }

        let waiterID = UUID()
        return try await withTaskCancellationHandler {
            try await withCheckedThrowingContinuation { continuation in
                if Task.isCancelled {
                    continuation.resume(throwing: CancellationError())
                    return
                }
                if let bytes = Self.fileSizeOnDisk(
                    for: model,
                    in: storageDirectory,
                    minimumValidBytes: minimumValidBytes
                ) {
                    states[model] = .downloaded(diskBytes: bytes)
                    continuation.resume(returning: modelFileURL(for: model))
                    return
                }
                if activeDownloads[model] == nil {
                    _ = enqueueDownloadTask(for: model, startedInBackground: false)
                }
                activeDownloads[model]?.waiters.append(
                    DownloadWaiter(id: waiterID, continuation: continuation)
                )
            }
        } onCancel: {
            Task { @MainActor [weak self] in
                self?.cancelWaiter(id: waiterID, for: model)
            }
        }
    }

    func cancelDownload(_ model: LocalLLMModel) {
        guard let active = activeDownloads.removeValue(forKey: model) else {
            states[model] = diskState(for: model)
            return
        }
        delegateProxy.unregister(taskId: active.task.taskIdentifier)
        active.task.cancel()
        for waiter in active.waiters {
            waiter.continuation.resume(throwing: CancellationError())
        }
        states[model] = diskState(for: model)
    }

    func delete(_ model: LocalLLMModel) {
        cancelDownload(model)
        let fileURL = modelFileURL(for: model)
        if FileManager.default.fileExists(atPath: fileURL.path) {
            do {
                try FileManager.default.removeItem(at: fileURL)
            } catch {
                states[model] = .failed(error.localizedDescription)
                return
            }
        }
        states[model] = diskState(for: model)
        Task {
            await LlamaCPPRuntime.shared.unload(ifMatching: model)
        }
    }

    func deleteAll() {
        for model in LocalLLMModel.allCases {
            cancelDownload(model)
        }

        var failedDeletions: [LocalLLMModel: String] = [:]
        for model in LocalLLMModel.allCases {
            let fileURL = modelFileURL(for: model)
            if FileManager.default.fileExists(atPath: fileURL.path) {
                do {
                    try FileManager.default.removeItem(at: fileURL)
                } catch {
                    failedDeletions[model] = error.localizedDescription
                }
            }
        }

        if let contents = try? FileManager.default.contentsOfDirectory(
            at: storageDirectory,
            includingPropertiesForKeys: nil
        ) {
            for itemURL in contents {
                try? FileManager.default.removeItem(at: itemURL)
            }
        }

        for model in LocalLLMModel.allCases {
            if let errorMessage = failedDeletions[model] {
                states[model] = .failed(errorMessage)
            } else {
                states[model] = diskState(for: model)
            }
        }

        Task {
            await LlamaCPPRuntime.shared.unloadAll()
        }
    }

    private func enqueueDownloadTask(
        for model: LocalLLMModel,
        startedInBackground: Bool
    ) -> URLSessionDownloadTask {
        let request = URLRequest(url: model.downloadURL)
        let task = urlSession.downloadTask(with: request)
        delegateProxy.register(
            taskId: task.taskIdentifier,
            model: model,
            destinationURL: modelFileURL(for: model),
            minimumValidBytes: minimumValidBytes
        )
        activeDownloads[model] = ActiveDownload(
            task: task,
            startedInBackground: startedInBackground,
            waiters: []
        )
        states[model] = .downloading(
            progress: 0,
            downloadedBytes: 0,
            totalBytes: model.approximateBytes
        )
        task.resume()
        return task
    }

    private func cancelWaiter(id: UUID, for model: LocalLLMModel) {
        guard var active = activeDownloads[model] else { return }
        guard let index = active.waiters.firstIndex(where: { $0.id == id }) else { return }
        let waiter = active.waiters.remove(at: index)
        waiter.continuation.resume(throwing: CancellationError())

        if active.waiters.isEmpty && !active.startedInBackground {
            activeDownloads.removeValue(forKey: model)
            delegateProxy.unregister(taskId: active.task.taskIdentifier)
            active.task.cancel()
            states[model] = diskState(for: model)
        } else {
            activeDownloads[model] = active
        }
    }

    private func handleDownloadProgress(
        for model: LocalLLMModel,
        progress: Double,
        downloadedBytes: Int64,
        totalBytes: Int64
    ) {
        guard activeDownloads[model] != nil else { return }
        states[model] = .downloading(
            progress: progress,
            downloadedBytes: downloadedBytes,
            totalBytes: totalBytes
        )
    }

    private func handleDownloadCompletion(
        taskId: Int,
        model: LocalLLMModel,
        result: Result<URL, Error>
    ) {
        guard let active = activeDownloads[model], active.task.taskIdentifier == taskId else {
            return
        }
        activeDownloads.removeValue(forKey: model)

        switch result {
            case let .success(fileURL):
                let bytes = Self.fileSizeOnDisk(
                    for: model,
                    in: storageDirectory,
                    minimumValidBytes: minimumValidBytes
                ) ?? model.approximateBytes
                states[model] = .downloaded(diskBytes: bytes)
                for waiter in active.waiters {
                    waiter.continuation.resume(returning: fileURL)
                }
            case let .failure(error):
                if error is CancellationError {
                    states[model] = diskState(for: model)
                } else {
                    states[model] = .failed(error.localizedDescription)
                }
                for waiter in active.waiters {
                    waiter.continuation.resume(throwing: error)
                }
        }
    }

    private func diskState(for model: LocalLLMModel) -> ModelState {
        if let bytes = Self.fileSizeOnDisk(
            for: model,
            in: storageDirectory,
            minimumValidBytes: minimumValidBytes
        ) {
            return .downloaded(diskBytes: bytes)
        }
        return .notDownloaded
    }
}

private final class DownloadDelegateProxy: NSObject, URLSessionDownloadDelegate, @unchecked Sendable {
    private struct TrackedTask {
        let model: LocalLLMModel
        let destinationURL: URL
        let minimumValidBytes: Int64
        var lastReportedBytes: Int64 = 0
        var lastReportedProgress: Double = 0
        var didMoveFile = false
    }

    var onProgress: (@Sendable (LocalLLMModel, Double, Int64, Int64) -> Void)?
    var onCompletion: (@Sendable (Int, LocalLLMModel, Result<URL, Error>) -> Void)?

    private let lock = NSLock()
    private var tasks: [Int: TrackedTask] = [:]

    func register(
        taskId: Int,
        model: LocalLLMModel,
        destinationURL: URL,
        minimumValidBytes: Int64
    ) {
        lock.lock()
        tasks[taskId] = TrackedTask(
            model: model,
            destinationURL: destinationURL,
            minimumValidBytes: minimumValidBytes
        )
        lock.unlock()
    }

    func unregister(taskId: Int) {
        lock.lock()
        tasks.removeValue(forKey: taskId)
        lock.unlock()
    }

    func urlSession(
        _: URLSession,
        downloadTask: URLSessionDownloadTask,
        didWriteData _: Int64,
        totalBytesWritten: Int64,
        totalBytesExpectedToWrite: Int64
    ) {
        let taskId = downloadTask.taskIdentifier
        lock.lock()
        guard var tracked = tasks[taskId] else {
            lock.unlock()
            return
        }

        let expectedBytes = totalBytesExpectedToWrite > 0
            ? totalBytesExpectedToWrite
            : tracked.model.approximateBytes
        let progress = expectedBytes > 0
            ? min(max(Double(totalBytesWritten) / Double(expectedBytes), 0), 1)
            : 0
        let byteDelta = totalBytesWritten - tracked.lastReportedBytes
        let progressDelta = abs(progress - tracked.lastReportedProgress)
        let shouldReport = tracked.lastReportedBytes == 0
            || byteDelta >= 262_144
            || progressDelta >= 0.01
            || totalBytesWritten == expectedBytes

        if shouldReport {
            tracked.lastReportedBytes = totalBytesWritten
            tracked.lastReportedProgress = progress
            tasks[taskId] = tracked
        }
        let model = tracked.model
        lock.unlock()

        if shouldReport {
            onProgress?(model, progress, totalBytesWritten, expectedBytes)
        }
    }

    func urlSession(
        _: URLSession,
        downloadTask: URLSessionDownloadTask,
        didFinishDownloadingTo location: URL
    ) {
        let taskId = downloadTask.taskIdentifier
        lock.lock()
        guard var tracked = tasks[taskId] else {
            lock.unlock()
            return
        }
        lock.unlock()

        do {
            if let httpResponse = downloadTask.response as? HTTPURLResponse,
               !(200..<300).contains(httpResponse.statusCode) {
                throw ComicTranslationError.translationFailed(
                    "Model download failed with HTTP status \(httpResponse.statusCode)."
                )
            }

            let tempAttributes = try FileManager.default.attributesOfItem(atPath: location.path)
            let tempSize = (tempAttributes[.size] as? NSNumber)?.int64Value ?? 0
            guard tempSize >= tracked.minimumValidBytes else {
                throw ComicTranslationError.translationFailed(
                    "Downloaded file for \(tracked.model.displayName) was incomplete."
                )
            }

            try LlamaCPPModelManager.ensureModelDirectoryExists(
                at: tracked.destinationURL.deletingLastPathComponent()
            )
            if FileManager.default.fileExists(atPath: tracked.destinationURL.path) {
                try FileManager.default.removeItem(at: tracked.destinationURL)
            }
            try FileManager.default.moveItem(at: location, to: tracked.destinationURL)

            lock.lock()
            tracked.didMoveFile = true
            tasks[taskId] = tracked
            lock.unlock()

            onCompletion?(taskId, tracked.model, .success(tracked.destinationURL))
        } catch {
            lock.lock()
            tasks.removeValue(forKey: taskId)
            lock.unlock()
            onCompletion?(taskId, tracked.model, .failure(error))
        }
    }

    func urlSession(
        _: URLSession,
        task: URLSessionTask,
        didCompleteWithError error: Error?
    ) {
        let taskId = task.taskIdentifier
        lock.lock()
        guard let tracked = tasks.removeValue(forKey: taskId) else {
            lock.unlock()
            return
        }
        lock.unlock()

        if tracked.didMoveFile && error == nil {
            return
        }

        if let error {
            let nsError = error as NSError
            if nsError.domain == NSURLErrorDomain && nsError.code == NSURLErrorCancelled {
                onCompletion?(taskId, tracked.model, .failure(CancellationError()))
            } else {
                onCompletion?(
                    taskId,
                    tracked.model,
                    .failure(ComicTranslationError.translationFailed(error.localizedDescription))
                )
            }
        } else {
            onCompletion?(
                taskId,
                tracked.model,
                .failure(ComicTranslationError.translationFailed("Model download ended unexpectedly."))
            )
        }
    }
}

/// Coordinates foreground-only Metal GPU execution so iOS background transitions do not abort command buffers.
final class LlamaForegroundExecutionGate: @unchecked Sendable {
    struct Snapshot: Equatable, Sendable {
        let isSuspended: Bool
        let generation: UInt64
    }

    private struct Waiter {
        let id: UUID
        let continuation: CheckedContinuation<Void, Error>
    }

    private let lock = NSLock()
    private let notificationCenter: NotificationCenter
    private let initialBackgroundCheck: (@Sendable () async -> Bool)?
    private var isSuspended = false
    private var hasObservedLifecycleEvent = false
    private var hasCheckedInitialState = false
    private var generation: UInt64 = 0
    private var waiters: [Waiter] = []
    private var observers: [NSObjectProtocol] = []

    init(
        notificationCenter: NotificationCenter = .default,
        initialBackgroundCheck: (@Sendable () async -> Bool)? = {
            await MainActor.run {
                UIApplication.shared.applicationState == .background
            }
        }
    ) {
        self.notificationCenter = notificationCenter
        self.initialBackgroundCheck = initialBackgroundCheck

        let resignObserver = notificationCenter.addObserver(
            forName: UIApplication.willResignActiveNotification,
            object: nil,
            queue: nil
        ) { [weak self] _ in
            self?.markSuspended()
        }
        let backgroundObserver = notificationCenter.addObserver(
            forName: UIApplication.didEnterBackgroundNotification,
            object: nil,
            queue: nil
        ) { [weak self] _ in
            self?.markSuspended()
        }
        let activeObserver = notificationCenter.addObserver(
            forName: UIApplication.didBecomeActiveNotification,
            object: nil,
            queue: nil
        ) { [weak self] _ in
            self?.markActive()
        }
        observers = [resignObserver, backgroundObserver, activeObserver]
    }

    deinit {
        for observer in observers {
            notificationCenter.removeObserver(observer)
        }
    }

    var currentSnapshot: Snapshot {
        lock.lock()
        let snapshot = Snapshot(isSuspended: isSuspended, generation: generation)
        lock.unlock()
        return snapshot
    }

    func markSuspended() {
        lock.lock()
        hasObservedLifecycleEvent = true
        isSuspended = true
        generation &+= 1
        lock.unlock()
    }

    func markActive() {
        lock.lock()
        hasObservedLifecycleEvent = true
        isSuspended = false
        let pending = waiters
        waiters.removeAll(keepingCapacity: false)
        lock.unlock()

        for waiter in pending {
            waiter.continuation.resume()
        }
    }

    func waitUntilActive() async throws {
        try Task.checkCancellation()

        let shouldCheckInitialState: Bool = {
            lock.lock()
            let needed = !hasCheckedInitialState && !hasObservedLifecycleEvent
            lock.unlock()
            return needed
        }()

        if shouldCheckInitialState, let initialBackgroundCheck {
            let initiallyBackgrounded = await initialBackgroundCheck()
            lock.lock()
            hasCheckedInitialState = true
            if initiallyBackgrounded && !hasObservedLifecycleEvent {
                isSuspended = true
                generation &+= 1
            }
            lock.unlock()
        } else {
            lock.lock()
            hasCheckedInitialState = true
            lock.unlock()
        }

        try Task.checkCancellation()

        let alreadyActive: Bool = {
            lock.lock()
            let active = !isSuspended
            lock.unlock()
            return active
        }()
        if alreadyActive {
            return
        }

        let waiterID = UUID()
        try await withTaskCancellationHandler {
            try await withCheckedThrowingContinuation { (continuation: CheckedContinuation<Void, Error>) in
                lock.lock()
                if Task.isCancelled {
                    lock.unlock()
                    continuation.resume(throwing: CancellationError())
                    return
                }
                if !isSuspended {
                    lock.unlock()
                    continuation.resume()
                    return
                }
                waiters.append(Waiter(id: waiterID, continuation: continuation))
                lock.unlock()
            }
        } onCancel: { [weak self] in
            self?.cancelWaiter(id: waiterID)
        }
    }

    private func cancelWaiter(id: UUID) {
        lock.lock()
        let removed: Waiter?
        if let index = waiters.firstIndex(where: { $0.id == id }) {
            removed = waiters.remove(at: index)
        } else {
            removed = nil
        }
        lock.unlock()
        removed?.continuation.resume(throwing: CancellationError())
    }
}

/// Serialized actor runtime managing a single loaded llama.cpp model and KV context.
actor LlamaCPPRuntime {
    static let shared = LlamaCPPRuntime()

    enum RecoveryAction: Equatable, Sendable {
        case waitForForegroundAndRetryGPU
        case retryFreshGPU
        case fallbackToCPU
        case fail
    }

    private struct LockWaiter {
        let id: UUID
        let continuation: CheckedContinuation<Void, Error>
    }

    #if canImport(llama)
    fileprivate struct LoadedSession {
        let model: LocalLLMModel
        let modelPtr: OpaquePointer
        let ctxPtr: OpaquePointer
        let vocab: OpaquePointer
        let usedGPU: Bool
    }

    fileprivate struct DecodeConfiguration {
        let startPosition: Int32
        let maxTokens: Int
        let temperature: Float
        let stopSequences: [String]
    }

    fileprivate struct InferenceFailure: Error {
        let phase: String
        let status: Int32
        let detail: String?
        let suspendedDuringCall: Bool

        var translationError: ComicTranslationError {
            .translationFailed(
                LlamaCPPRuntime.formatProcessFailureMessage(
                    phase: phase,
                    status: status,
                    detail: detail
                )
            )
        }
    }

    private final class LogRecorder: @unchecked Sendable {
        static let shared = LogRecorder()
        private let lock = NSLock()
        private var recentErrors: [String] = []

        func reset() {
            lock.lock()
            recentErrors.removeAll(keepingCapacity: true)
            lock.unlock()
        }

        func record(level: ggml_log_level, message: String) {
            guard level == GGML_LOG_LEVEL_ERROR || level == GGML_LOG_LEVEL_WARN else { return }
            let trimmed = message.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !trimmed.isEmpty else { return }
            lock.lock()
            recentErrors.append(trimmed)
            if recentErrors.count > 8 {
                recentErrors.removeFirst(recentErrors.count - 8)
            }
            lock.unlock()
        }

        func summary() -> String? {
            lock.lock()
            let joined = recentErrors.joined(separator: " | ")
            lock.unlock()
            return joined.isEmpty ? nil : joined
        }
    }

    private static let ensureBackendInitialized: Void = {
        let logCallback: ggml_log_callback = { level, text, _ in
            guard let text else { return }
            LogRecorder.shared.record(level: level, message: String(cString: text))
        }
        llama_log_set(logCallback, nil)
        ggml_log_set(logCallback, nil)
        llama_backend_init()
    }()

    private static let contextSize: UInt32 = 2048
    private static let batchSize: UInt32 = 256
    private static let microBatchSize: UInt32 = 128

    private var loadedSession: LoadedSession?
    #endif

    private let foregroundGate = LlamaForegroundExecutionGate()
    private var isBusy = false
    private var pendingUnload = false
    private var lockWaiters: [LockWaiter] = []
    private let memoryWarningObserver: NSObjectProtocol

    private init() {
        memoryWarningObserver = NotificationCenter.default.addObserver(
            forName: UIApplication.didReceiveMemoryWarningNotification,
            object: nil,
            queue: nil
        ) { _ in
            Task {
                await LlamaCPPRuntime.shared.unloadAll()
            }
        }
    }

    static func isBackgroundPermissionDetail(_ detail: String?) -> Bool {
        guard let detail, !detail.isEmpty else { return false }
        let lowered = detail.lowercased()
        return lowered.contains("insufficient permission")
            || lowered.contains("backgroundexecutionnotpermitted")
            || lowered.contains("from background")
    }

    // swiftlint:disable:next function_parameter_count
    static func recoveryAction(
        usedGPU: Bool,
        wasReusedSession: Bool,
        suspendedDuringCall: Bool,
        detail: String?,
        backgroundRetriesRemaining: Int,
        freshGPURetryUsed: Bool,
        alreadyForcedCPU: Bool
    ) -> RecoveryAction {
        if usedGPU,
           backgroundRetriesRemaining > 0,
           suspendedDuringCall || isBackgroundPermissionDetail(detail)
        {
            return .waitForForegroundAndRetryGPU
        }
        if usedGPU, wasReusedSession, !freshGPURetryUsed {
            return .retryFreshGPU
        }
        if usedGPU, !alreadyForcedCPU {
            return .fallbackToCPU
        }
        return .fail
    }

    static func formatProcessFailureMessage(
        phase: String,
        status: Int32,
        detail: String?
    ) -> String {
        guard let detail = detail?.trimmingCharacters(in: .whitespacesAndNewlines), !detail.isEmpty else {
            return "\(phase) failed (code \(status))."
        }
        let compact = detail.count > 180 ? String(detail.prefix(180)) + "…" : detail
        return "\(phase) failed (code \(status): \(compact))."
    }

    func unload(ifMatching model: LocalLLMModel) {
        #if canImport(llama)
        if isBusy {
            if loadedSession?.model == model {
                pendingUnload = true
            }
            return
        }
        if loadedSession?.model == model {
            freeLoadedSession()
        }
        #endif
    }

    func unloadAll() {
        #if canImport(llama)
        if isBusy {
            pendingUnload = true
            return
        }
        freeLoadedSession()
        #endif
    }

    func generate(
        model: LocalLLMModel,
        systemPrompt: String,
        userPrompt: String,
        maxTokens: Int = 512,
        temperature: Float = 0,
        stopSequences: [String] = [
            "[|endofturn|]",
            "<|im_end|>",
            "<|endoftext|>",
            "<|eos|>",
            "<turn|>",
            "<eos>",
            "<\u{FF5C}hy_place\u{2581}holder\u{2581}no\u{2581}2\u{FF5C}>",
            "<\u{FF5C}hy_EOT\u{FF5C}>",
            "<\u{FF5C}hy_end\u{2581}of\u{2581}sentence\u{FF5C}>"
        ]
    ) async throws -> String {
        try Task.checkCancellation()

        #if canImport(llama)
        guard LlamaCPPModelManager.isDownloaded(model) else {
            throw ComicTranslationError.localModelNotDownloaded(model)
        }

        try await acquireLock()
        defer { releaseLockAndHandlePendingUnload() }

        var forceCPU = false
        var backgroundRetriesRemaining = 2
        var freshGPURetryUsed = false

        while true {
            try Task.checkCancellation()
            if !forceCPU {
                try await foregroundGate.waitUntilActive()
            }

            let wasReusedSession = loadedSession.map { existing in
                existing.model == model && (!forceCPU || !existing.usedGPU)
            } ?? false
            let session = try ensureLoaded(model: model, forceCPU: forceCPU)

            do {
                return try await runGenerationAttempt(
                    session: session,
                    model: model,
                    systemPrompt: systemPrompt,
                    userPrompt: userPrompt,
                    maxTokens: maxTokens,
                    temperature: temperature,
                    stopSequences: stopSequences
                )
            } catch let failure as InferenceFailure {
                // Tear down the llama context immediately because Metal command buffer failures
                // leave ggml_metal in a sticky error state until recreated.
                freeLoadedSession()

                let action = Self.recoveryAction(
                    usedGPU: session.usedGPU,
                    wasReusedSession: wasReusedSession,
                    suspendedDuringCall: failure.suspendedDuringCall,
                    detail: failure.detail,
                    backgroundRetriesRemaining: backgroundRetriesRemaining,
                    freshGPURetryUsed: freshGPURetryUsed,
                    alreadyForcedCPU: forceCPU
                )
                switch action {
                    case .waitForForegroundAndRetryGPU:
                        backgroundRetriesRemaining -= 1
                        try await foregroundGate.waitUntilActive()
                        continue
                    case .retryFreshGPU:
                        freshGPURetryUsed = true
                        continue
                    case .fallbackToCPU:
                        forceCPU = true
                        continue
                    case .fail:
                        throw failure.translationError
                }
            }
        }
        #else
        throw ComicTranslationError.translationFailed("Local GGUF runtime is unavailable on this build.")
        #endif
    }

    private func acquireLock() async throws {
        try Task.checkCancellation()
        if !isBusy {
            isBusy = true
            return
        }

        let waiterID = UUID()
        try await withTaskCancellationHandler {
            try await withCheckedThrowingContinuation { (continuation: CheckedContinuation<Void, Error>) in
                if Task.isCancelled {
                    continuation.resume(throwing: CancellationError())
                    return
                }
                if !isBusy {
                    isBusy = true
                    continuation.resume()
                    return
                }
                lockWaiters.append(LockWaiter(id: waiterID, continuation: continuation))
            }
        } onCancel: {
            Task {
                await self.cancelLockWaiter(id: waiterID)
            }
        }
    }

    private func cancelLockWaiter(id: UUID) {
        guard let index = lockWaiters.firstIndex(where: { $0.id == id }) else { return }
        let waiter = lockWaiters.remove(at: index)
        waiter.continuation.resume(throwing: CancellationError())
    }

    private func releaseLockAndHandlePendingUnload() {
        #if canImport(llama)
        if pendingUnload {
            pendingUnload = false
            freeLoadedSession()
        }
        #endif

        if lockWaiters.isEmpty {
            isBusy = false
        } else {
            let next = lockWaiters.removeFirst()
            next.continuation.resume()
        }
    }
}

extension LlamaCPPRuntime {
    static func formatChatPrompt(
        chatFormat: LocalLLMModel.ChatFormat,
        systemPrompt: String,
        userPrompt: String
    ) -> String? {
        switch chatFormat {
            case .exaone4:
                if systemPrompt.isEmpty {
                    "[|user|]\n\(userPrompt)[|endofturn|]\n"
                        + "[|assistant|]\n<think>\n\n</think>\n\n"
                } else {
                    "[|system|]\n\(systemPrompt)[|endofturn|]\n"
                        + "[|user|]\n\(userPrompt)[|endofturn|]\n"
                        + "[|assistant|]\n<think>\n\n</think>\n\n"
                }
            case .exaone35:
                "[|system|]\(systemPrompt)[|endofturn|]\n"
                    + "[|user|]\(userPrompt)\n[|assistant|]"
            case .hyMT2:
                if systemPrompt.isEmpty {
                    "<\u{FF5C}hy_begin\u{2581}of\u{2581}sentence\u{FF5C}>"
                        + "<\u{FF5C}hy_User\u{FF5C}>\(userPrompt)"
                        + "<\u{FF5C}hy_Assistant\u{FF5C}>"
                } else {
                    "<\u{FF5C}hy_begin\u{2581}of\u{2581}sentence\u{FF5C}>\(systemPrompt)"
                        + "<\u{FF5C}hy_place\u{2581}holder\u{2581}no\u{2581}3\u{FF5C}>"
                        + "<\u{FF5C}hy_User\u{FF5C}>\(userPrompt)"
                        + "<\u{FF5C}hy_Assistant\u{FF5C}>"
                }
            case .qwen3:
                if systemPrompt.isEmpty {
                    "<|im_start|>user\n\(userPrompt)<|im_end|>\n"
                        + "<|im_start|>assistant\n<think>\n\n</think>\n\n"
                } else {
                    "<|im_start|>system\n\(systemPrompt)<|im_end|>\n"
                        + "<|im_start|>user\n\(userPrompt)<|im_end|>\n"
                        + "<|im_start|>assistant\n<think>\n\n</think>\n\n"
                }
            case .gemma4:
                if systemPrompt.isEmpty {
                    "<|turn>user\n\(userPrompt)<turn|>\n"
                        + "<|turn>model\n"
                } else {
                    "<|turn>system\n\(systemPrompt)<turn|>\n"
                        + "<|turn>user\n\(userPrompt)<turn|>\n"
                        + "<|turn>model\n"
                }
            case .modelTemplate:
                nil
        }
    }

    /// Scans only the newly appended UTF-8 tail window for the earliest stop-sequence byte match,
    /// avoiding O(N^2) full-buffer String decoding and Unicode searches on every generated token.
    static func earliestStopMatchIndex(
        in bytes: [UInt8],
        previousByteCount: Int,
        stopSequences: [[UInt8]],
        maxStopLength: Int
    ) -> Int? {
        guard !bytes.isEmpty, !stopSequences.isEmpty, maxStopLength > 0 else { return nil }
        let clampedPrevious = min(max(0, previousByteCount), bytes.count)
        var earliestMatch: Int?

        for stop in stopSequences where !stop.isEmpty {
            let stopLen = stop.count
            guard bytes.count >= stopLen else { continue }
            let effectiveWindow = max(maxStopLength, stopLen)
            let searchStart = max(0, clampedPrevious - effectiveWindow + 1)
            let maxStart = bytes.count - stopLen
            guard searchStart <= maxStart else { continue }
            let firstByte = stop[0]

            for idx in searchStart...maxStart {
                if let earliestMatch, idx >= earliestMatch {
                    break
                }
                if bytes[idx] != firstByte {
                    continue
                }
                var matched = true
                if stopLen > 1 {
                    for offset in 1..<stopLen where bytes[idx + offset] != stop[offset] {
                        matched = false
                        break
                    }
                }
                if matched {
                    earliestMatch = idx
                    break
                }
            }
        }

        return earliestMatch
    }

    static func decodeUTF8(_ bytes: [UInt8]) -> String {
        guard !bytes.isEmpty else { return "" }
        if let exact = String(bytes: bytes, encoding: .utf8) {
            return exact
        }
        // Trim only a genuine trailing incomplete multi-byte UTF-8 sequence (lead byte + 0...2
        // continuation bytes whose expected UTF-8 length exceeds the available trailing bytes),
        // never stripping valid trailing multi-byte characters or ASCII around interior errors.
        let trailingTrim = incompleteTrailingUTF8ByteCount(in: bytes)
        let candidate = trailingTrim > 0 ? Array(bytes.dropLast(trailingTrim)) : bytes
        if candidate.isEmpty {
            return ""
        }
        if let decoded = String(bytes: candidate, encoding: .utf8) {
            return decoded
        }
        // swiftlint:disable:next optional_data_string_conversion
        return String(decoding: candidate, as: UTF8.self)
    }

    private static func incompleteTrailingUTF8ByteCount(in bytes: [UInt8]) -> Int {
        guard !bytes.isEmpty else { return 0 }
        var continuationCount = 0
        var index = bytes.count - 1
        while continuationCount < 3, index >= 0, (bytes[index] & 0xC0) == 0x80 {
            continuationCount += 1
            index -= 1
        }
        guard index >= 0 else { return 0 }
        let lead = bytes[index]
        let expectedLength: Int
        switch lead {
            case 0xC2...0xDF:
                expectedLength = 2
            case 0xE0...0xEF:
                expectedLength = 3
            case 0xF0...0xF4:
                expectedLength = 4
            default:
                return 0
        }
        if continuationCount >= 1 {
            let nextByte = bytes[index + 1]
            if (lead == 0xE0 && nextByte < 0xA0)
                || (lead == 0xED && nextByte >= 0xA0)
                || (lead == 0xF0 && nextByte < 0x90)
                || (lead == 0xF4 && nextByte >= 0x90)
            {
                return 0
            }
        }
        let availableLength = continuationCount + 1
        return availableLength < expectedLength ? availableLength : 0
    }
}

#if canImport(llama)
private extension LlamaCPPRuntime {
    func runGenerationAttempt(
        session: LoadedSession,
        model: LocalLLMModel,
        systemPrompt: String,
        userPrompt: String,
        maxTokens: Int,
        temperature: Float,
        stopSequences: [String]
    ) async throws -> String {
        if let memory = llama_get_memory(session.ctxPtr) {
            llama_memory_clear(memory, true)
        }

        let prompt = Self.formatPrompt(
            model: model,
            modelPtr: session.modelPtr,
            systemPrompt: systemPrompt,
            userPrompt: userPrompt
        )
        let promptTokens = Self.tokenize(
            prompt: prompt,
            vocab: session.vocab,
            addSpecial: model.chatFormat != .hyMT2
        )
        guard !promptTokens.isEmpty else {
            throw ComicTranslationError.translationFailed("Local prompt tokenization produced no tokens.")
        }

        let nCtx = Int(llama_n_ctx(session.ctxPtr))
        guard promptTokens.count < nCtx else {
            throw ComicTranslationError.translationFailed(
                "Prompt exceeds local model context window (\(promptTokens.count) / \(nCtx) tokens)."
            )
        }

        guard let batch = llama_batch_ext_init(session.ctxPtr) else {
            throw ComicTranslationError.translationFailed("Failed to allocate llama batch.")
        }
        defer { llama_batch_ext_free(batch) }

        try await prefill(tokens: promptTokens, session: session, batch: batch)

        let remainingCapacity = max(1, nCtx - promptTokens.count)
        let decodeConfig = DecodeConfiguration(
            startPosition: Int32(promptTokens.count),
            maxTokens: min(maxTokens, remainingCapacity),
            temperature: temperature,
            stopSequences: stopSequences
        )

        return try await decodeTokens(
            session: session,
            batch: batch,
            configuration: decodeConfig
        )
    }

    func freeLoadedSession() {
        guard let session = loadedSession else { return }
        loadedSession = nil
        llama_free(session.ctxPtr)
        llama_model_free(session.modelPtr)
    }

    func ensureLoaded(model: LocalLLMModel, forceCPU: Bool = false) throws -> LoadedSession {
        if let loadedSession,
           loadedSession.model == model,
           !forceCPU || !loadedSession.usedGPU
        {
            return loadedSession
        }

        freeLoadedSession()
        _ = Self.ensureBackendInitialized

        let modelURL = LlamaCPPModelManager.modelFileURL(for: model)
        guard FileManager.default.fileExists(atPath: modelURL.path) else {
            throw ComicTranslationError.localModelNotDownloaded(model)
        }

        let preferredLazyMode: llama_lazy_mode = model.chatFormat == .gemma4
            ? LLAMA_LAZY_MODE_ON
            : LLAMA_LAZY_MODE_AUTO
        let loadAttempts: [(gpuLayers: Int32, loadMode: llama_load_mode, lazyMode: llama_lazy_mode)]
        #if targetEnvironment(simulator)
        loadAttempts = [
            (0, LLAMA_LOAD_MODE_MMAP, preferredLazyMode),
            (0, LLAMA_LOAD_MODE_NONE, LLAMA_LAZY_MODE_OFF)
        ]
        #else
        if forceCPU {
            loadAttempts = [
                (0, LLAMA_LOAD_MODE_MMAP, preferredLazyMode),
                (0, LLAMA_LOAD_MODE_NONE, LLAMA_LAZY_MODE_OFF)
            ]
        } else {
            loadAttempts = [
                (99, LLAMA_LOAD_MODE_MMAP, preferredLazyMode),
                (99, LLAMA_LOAD_MODE_NONE, LLAMA_LAZY_MODE_OFF),
                (0, LLAMA_LOAD_MODE_MMAP, preferredLazyMode)
            ]
        }
        #endif

        let threads = Int32(max(2, min(ProcessInfo.processInfo.activeProcessorCount - 2, 6)))
        var lastErrorStage = "load"
        var lastLoadError: String?

        for attempt in loadAttempts {
            LogRecorder.shared.reset()
            var modelParams = llama_model_default_params()
            modelParams.n_gpu_layers = attempt.gpuLayers
            modelParams.load_mode = attempt.loadMode
            modelParams.lazy_mode = attempt.lazyMode
            guard let modelPtr = modelURL.path.withCString({ llama_model_load_from_file($0, modelParams) }) else {
                lastErrorStage = "load"
                lastLoadError = LogRecorder.shared.summary()
                continue
            }

            var ctxParams = llama_context_default_params()
            ctxParams.n_ctx = Self.contextSize
            ctxParams.n_batch = Self.batchSize
            ctxParams.n_ubatch = Self.microBatchSize
            ctxParams.swa_full = false
            ctxParams.n_threads = threads
            ctxParams.n_threads_batch = threads

            LogRecorder.shared.reset()
            guard let ctxPtr = llama_init_from_model(modelPtr, ctxParams) else {
                lastErrorStage = "initialize context for"
                lastLoadError = LogRecorder.shared.summary()
                llama_model_free(modelPtr)
                continue
            }

            guard let vocab = llama_model_get_vocab(modelPtr) else {
                llama_free(ctxPtr)
                llama_model_free(modelPtr)
                throw ComicTranslationError.translationFailed("Failed to read vocabulary for \(model.displayName).")
            }

            let session = LoadedSession(
                model: model,
                modelPtr: modelPtr,
                ctxPtr: ctxPtr,
                vocab: vocab,
                usedGPU: attempt.gpuLayers > 0
            )
            loadedSession = session
            return session
        }

        let detail = lastLoadError.map { " (\($0))" } ?? ""
        throw ComicTranslationError.translationFailed("Failed to \(lastErrorStage) \(model.displayName)\(detail).")
    }

    func prefill(
        tokens: [llama_token],
        session: LoadedSession,
        batch: OpaquePointer
    ) async throws {
        let maxChunk = max(1, min(Int(llama_n_batch(session.ctxPtr)), Int(llama_n_ubatch(session.ctxPtr))))
        var offset = 0

        while offset < tokens.count {
            try Task.checkCancellation()
            if session.usedGPU {
                try await foregroundGate.waitUntilActive()
            }

            let end = min(offset + maxChunk, tokens.count)
            llama_batch_ext_clear(batch)

            for tokenIndex in offset..<end {
                let idx = llama_batch_ext_add_token(batch, 0, tokens[tokenIndex])
                guard idx >= 0 else {
                    throw ComicTranslationError.translationFailed("Failed to populate prompt batch.")
                }
                var pos = llama_pos(tokenIndex)
                llama_batch_ext_set_pos(batch, idx, &pos)
                let isVeryLast = tokenIndex == tokens.count - 1
                llama_batch_ext_set_output_logits(batch, idx, isVeryLast)
            }

            LogRecorder.shared.reset()
            let snapshotBefore = foregroundGate.currentSnapshot
            let status = llama_process(session.ctxPtr, LLAMA_PROCESS_TYPE_DECODE, batch)
            if status != 0 {
                let detail = LogRecorder.shared.summary()
                let snapshotAfter = foregroundGate.currentSnapshot
                let suspendedDuringCall = snapshotAfter.isSuspended || snapshotAfter.generation != snapshotBefore.generation
                LogManager.logger.error(
                    "Local LLM prompt prefill failed (model=\(session.model.rawValue), status=\(status), "
                        + "gpu=\(session.usedGPU), suspended=\(suspendedDuringCall), chunk=\(offset)..<\(end)/\(tokens.count)): "
                        + "\(detail ?? "no llama log")"
                )
                throw InferenceFailure(
                    phase: "Prompt prefill",
                    status: status,
                    detail: detail,
                    suspendedDuringCall: suspendedDuringCall
                )
            }

            offset = end
            if offset < tokens.count {
                await Task.yield()
            }
        }
    }

    func decodeTokens(
        session: LoadedSession,
        batch: OpaquePointer,
        configuration: DecodeConfiguration
    ) async throws -> String {
        var chainParams = llama_sampler_chain_default_params()
        chainParams.no_perf = true
        guard let sampler = llama_sampler_chain_init(chainParams) else {
            throw ComicTranslationError.translationFailed("Failed to initialize local sampler.")
        }
        defer { llama_sampler_free(sampler) }

        if configuration.temperature <= 0 {
            llama_sampler_chain_add(sampler, llama_sampler_init_greedy())
        } else {
            llama_sampler_chain_add(sampler, llama_sampler_init_top_k(40))
            llama_sampler_chain_add(sampler, llama_sampler_init_top_p(0.9, 1))
            llama_sampler_chain_add(sampler, llama_sampler_init_temp(configuration.temperature))
            llama_sampler_chain_add(sampler, llama_sampler_init_dist(UInt32(0xFFFF_FFFF)))
        }

        var currentPos = configuration.startPosition
        var generatedBytes: [UInt8] = []
        var pieceBuffer = [CChar](repeating: 0, count: 64)
        let stopByteSequences = configuration.stopSequences
            .filter { !$0.isEmpty }
            .map { Array($0.utf8) }
        let maxStopByteLength = stopByteSequences.map(\.count).max() ?? 0

        for step in 0..<configuration.maxTokens {
            try Task.checkCancellation()
            if step > 0 && step.isMultiple(of: 8) {
                await Task.yield()
                try Task.checkCancellation()
            }

            let nextToken = llama_sampler_sample(sampler, session.ctxPtr, -1)
            if llama_vocab_is_eog(session.vocab, nextToken) {
                break
            }

            var pieceLength = llama_token_to_piece(
                session.vocab,
                nextToken,
                &pieceBuffer,
                Int32(pieceBuffer.count),
                0,
                true
            )
            if pieceLength < 0 {
                pieceBuffer = [CChar](repeating: 0, count: Int(-pieceLength))
                pieceLength = llama_token_to_piece(
                    session.vocab,
                    nextToken,
                    &pieceBuffer,
                    Int32(pieceBuffer.count),
                    0,
                    true
                )
            }
            let previousByteCount = generatedBytes.count
            if pieceLength > 0 {
                for idx in 0..<Int(pieceLength) {
                    generatedBytes.append(UInt8(bitPattern: pieceBuffer[idx]))
                }
            }

            if !stopByteSequences.isEmpty,
               generatedBytes.count > previousByteCount,
               let earliestStop = Self.earliestStopMatchIndex(
                   in: generatedBytes,
                   previousByteCount: previousByteCount,
                   stopSequences: stopByteSequences,
                   maxStopLength: maxStopByteLength
               )
            {
                return Self.decodeUTF8(Array(generatedBytes[..<earliestStop]))
            }

            if step + 1 < configuration.maxTokens {
                if session.usedGPU {
                    try await foregroundGate.waitUntilActive()
                }
                llama_batch_ext_clear(batch)
                let idx = llama_batch_ext_add_token(batch, 0, nextToken)
                guard idx >= 0 else {
                    throw ComicTranslationError.translationFailed("Failed to queue generated token.")
                }
                var pos = currentPos
                llama_batch_ext_set_pos(batch, idx, &pos)
                llama_batch_ext_set_output_logits(batch, idx, true)
                currentPos += 1

                LogRecorder.shared.reset()
                let snapshotBefore = foregroundGate.currentSnapshot
                let status = llama_process(session.ctxPtr, LLAMA_PROCESS_TYPE_DECODE, batch)
                if status != 0 {
                    let detail = LogRecorder.shared.summary()
                    let snapshotAfter = foregroundGate.currentSnapshot
                    let suspendedDuringCall = snapshotAfter.isSuspended || snapshotAfter.generation != snapshotBefore.generation
                    LogManager.logger.error(
                        "Local LLM token decode failed (model=\(session.model.rawValue), status=\(status), "
                            + "gpu=\(session.usedGPU), suspended=\(suspendedDuringCall), step=\(step)): "
                            + "\(detail ?? "no llama log")"
                    )
                    throw InferenceFailure(
                        phase: "Token decode",
                        status: status,
                        detail: detail,
                        suspendedDuringCall: suspendedDuringCall
                    )
                }
            }
        }

        return Self.decodeUTF8(generatedBytes)
    }

    static func formatPrompt(
        model: LocalLLMModel,
        modelPtr: OpaquePointer,
        systemPrompt: String,
        userPrompt: String
    ) -> String {
        if let formatted = formatChatPrompt(
            chatFormat: model.chatFormat,
            systemPrompt: systemPrompt,
            userPrompt: userPrompt
        ) {
            return formatted
        }
        return applyModelChatTemplate(
            modelPtr: modelPtr,
            systemPrompt: systemPrompt,
            userPrompt: userPrompt
        ) ?? "<|im_start|>system\n\(systemPrompt)<|im_end|>\n"
            + "<|im_start|>user\n\(userPrompt)<|im_end|>\n"
            + "<|im_start|>assistant\n"
    }

    static func applyModelChatTemplate(
        modelPtr: OpaquePointer,
        systemPrompt: String,
        userPrompt: String
    ) -> String? {
        guard let templatePtr = llama_model_chat_template(modelPtr, nil) else {
            return nil
        }

        return "system".withCString { sysRole in
            systemPrompt.withCString { sysContent in
                "user".withCString { userRole in
                    userPrompt.withCString { userContent in
                        let messages = [
                            llama_chat_message(role: sysRole, content: sysContent),
                            llama_chat_message(role: userRole, content: userContent)
                        ]
                        let initialSize = max(1024, (systemPrompt.utf8.count + userPrompt.utf8.count) * 2 + 256)
                        var buffer = [CChar](repeating: 0, count: initialSize)
                        var written = messages.withUnsafeBufferPointer { msgBuffer in
                            llama_chat_apply_template(
                                templatePtr,
                                msgBuffer.baseAddress,
                                msgBuffer.count,
                                true,
                                &buffer,
                                Int32(buffer.count)
                            )
                        }
                        guard written > 0 else { return nil }
                        if Int(written) >= buffer.count {
                            buffer = [CChar](repeating: 0, count: Int(written) + 1)
                            written = messages.withUnsafeBufferPointer { msgBuffer in
                                llama_chat_apply_template(
                                    templatePtr,
                                    msgBuffer.baseAddress,
                                    msgBuffer.count,
                                    true,
                                    &buffer,
                                    Int32(buffer.count)
                                )
                            }
                            guard written > 0, Int(written) < buffer.count else { return nil }
                        }
                        let bytes = buffer.prefix(Int(written)).map { UInt8(bitPattern: $0) }
                        guard let formatted = String(bytes: bytes, encoding: .utf8), !formatted.isEmpty else {
                            return nil
                        }
                        return formatted
                    }
                }
            }
        }
    }

    static func tokenize(
        prompt: String,
        vocab: OpaquePointer,
        addSpecial: Bool = true
    ) -> [llama_token] {
        let utf8Count = Int32(prompt.utf8.count)
        return prompt.withCString { cPrompt in
            var buffer = [llama_token](repeating: 0, count: max(64, Int(utf8Count) + 16))
            var count = llama_tokenize(
                vocab,
                cPrompt,
                utf8Count,
                &buffer,
                Int32(buffer.count),
                addSpecial,
                true
            )
            if count < 0 {
                buffer = [llama_token](repeating: 0, count: Int(-count))
                count = llama_tokenize(
                    vocab,
                    cPrompt,
                    utf8Count,
                    &buffer,
                    Int32(buffer.count),
                    addSpecial,
                    true
                )
            }
            guard count > 0 else { return [] }
            return Array(buffer.prefix(Int(count)))
        }
    }
}
#endif
