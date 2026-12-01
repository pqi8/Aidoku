//
//  TranslationSettingsDetailView.swift
//  Aidoku
//
//  Created by Aidoku Contributors on 11/30/26.
//

import SwiftUI
#if canImport(Translation)
import Translation
#endif

@available(iOS 18.0, *)
struct TranslationSettingsDetailView: View {
    @Environment(\.scenePhase) private var scenePhase

    @ObservedObject private var localModelManager = LlamaCPPModelManager.shared

    @State private var llmStatus: ComicTranslationCapabilities.LLMAvailability = .unavailableOS
    @State private var packStatuses: [ComicSourceLanguage: ComicTranslationCapabilities.PackStatus] = [:]
    @State private var cacheStats: (pageCount: Int, totalBytes: Int) = (0, 0)
    @State private var selectedLocalModel = AppSettings.translation.localModel.get()
    @State private var isClearingCache = false
    @State private var downloadingLanguage: ComicSourceLanguage?
    @State private var downloadError: String?

    #if canImport(Translation)
    @State private var downloadConfig: TranslationSession.Configuration?
    #endif

    var body: some View {
        List {
            statusSection
            localModelsSection
            offlinePacksSection
            cacheSection
        }
        .background { packDownloadHost }
        .navigationTitle(NSLocalizedString("TRANSLATION_STATUS_AND_CACHE"))
        .navigationBarTitleDisplayMode(.inline)
        .task {
            await refreshAll()
        }
        .onChange(of: scenePhase) { newPhase in
            if newPhase == .active {
                Task {
                    await refreshStatus()
                }
            }
        }
        .onReceive(NotificationCenter.default.publisher(for: .translationCacheCleared)) { _ in
            Task {
                await refreshCacheStats()
            }
        }
        .onReceive(
            NotificationCenter.default.publisher(for: .translationSettingsChanged)
                .receive(on: DispatchQueue.main)
        ) { _ in
            selectedLocalModel = AppSettings.translation.localModel.get()
        }
        .onReceive(
            NotificationCenter.default.publisher(for: UserDefaults.didChangeNotification)
                .receive(on: DispatchQueue.main)
        ) { _ in
            let current = AppSettings.translation.localModel.get()
            if selectedLocalModel != current {
                selectedLocalModel = current
            }
        }
    }

    private var statusSection: some View {
        Section {
            HStack {
                Text(NSLocalizedString("TRANSLATION_AI_STATUS"))
                Spacer()
                Text(llmStatusText)
                    .foregroundStyle(.secondary)
            }
        } header: {
            Text(NSLocalizedString("TRANSLATION_ENGINE_STATUS"))
        }
    }

    private var localModelsSection: some View {
        Section {
            ForEach(LocalLLMModel.allCases) { model in
                HStack(spacing: 12) {
                    VStack(alignment: .leading, spacing: 2) {
                        Text(model.displayName)
                        Text(model.subtitle)
                            .font(.caption)
                            .foregroundStyle(.secondary)
                    }
                    Spacer()
                    localModelTrailingView(for: model)
                        .fixedSize(horizontal: true, vertical: false)
                }
            }
        } header: {
            Text(NSLocalizedString("TRANSLATION_LOCAL_MODELS", comment: "Local Models (EXAONE / GGUF)"))
        } footer: {
            if let localModelErrorText {
                Text(localModelErrorText)
                    .foregroundStyle(.red)
            }
        }
    }

    @ViewBuilder
    private func localModelTrailingView(for model: LocalLLMModel) -> some View {
        switch localModelManager.states[model] ?? .notDownloaded {
            case .notDownloaded:
                Button(NSLocalizedString("TRANSLATION_DOWNLOAD_BUTTON")) {
                    localModelManager.startDownload(model)
                }
                .buttonStyle(.borderless)
            case let .downloading(progress, downloadedBytes, totalBytes):
                HStack(spacing: 8) {
                    VStack(alignment: .trailing, spacing: 2) {
                        ProgressView(value: progress)
                            .frame(width: 70)
                        Text(downloadProgressLabel(downloadedBytes: downloadedBytes, totalBytes: totalBytes))
                            .font(.caption2)
                            .foregroundStyle(.secondary)
                            .monospacedDigit()
                    }
                    Button {
                        localModelManager.cancelDownload(model)
                    } label: {
                        Image(systemName: "xmark.circle.fill")
                            .foregroundStyle(.secondary)
                    }
                    .buttonStyle(.borderless)
                    .accessibilityLabel(NSLocalizedString("CANCEL"))
                }
            case let .downloaded(diskBytes):
                HStack(spacing: 8) {
                    Text(ByteCountFormatter.string(fromByteCount: diskBytes, countStyle: .file))
                        .font(.caption)
                        .foregroundStyle(.secondary)
                    if selectedLocalModel == model {
                        Button {
                            selectLocalModel(model)
                        } label: {
                            Image(systemName: "checkmark.circle.fill")
                                .foregroundStyle(.tint)
                        }
                        .buttonStyle(.borderless)
                    } else {
                        Button(NSLocalizedString("TRANSLATION_USE_MODEL", comment: "Use")) {
                            selectLocalModel(model)
                        }
                        .buttonStyle(.borderless)
                    }
                    Button(role: .destructive) {
                        localModelManager.delete(model)
                    } label: {
                        Image(systemName: "trash")
                    }
                    .buttonStyle(.borderless)
                    .accessibilityLabel(NSLocalizedString("DELETE"))
                }
            case .failed:
                Button(NSLocalizedString("RETRY")) {
                    localModelManager.startDownload(model)
                }
                .buttonStyle(.borderless)
        }
    }

    private var localModelErrorText: String? {
        let messages = LocalLLMModel.allCases.compactMap { model -> String? in
            guard case let .failed(error) = localModelManager.states[model] else { return nil }
            return "\(model.displayName): \(error)"
        }
        return messages.isEmpty ? nil : messages.joined(separator: "\n")
    }

    private func downloadProgressLabel(downloadedBytes: Int64, totalBytes: Int64) -> String {
        let downloaded = ByteCountFormatter.string(fromByteCount: downloadedBytes, countStyle: .file)
        let total = ByteCountFormatter.string(fromByteCount: totalBytes, countStyle: .file)
        return "\(downloaded) / \(total)"
    }

    private func selectLocalModel(_ model: LocalLLMModel) {
        AppSettings.translation.localModel.set(model)
        AppSettings.translation.engine.set(.localLLM)
        selectedLocalModel = model
        NotificationCenter.default.post(name: .translationSettingsChanged, object: nil)
    }

    private var offlinePacksSection: some View {
        Section {
            ForEach(ComicSourceLanguage.allCases, id: \.self) { language in
                HStack {
                    Text(language.displayName)
                    Spacer()
                    packTrailingView(for: language)
                }
            }
        } header: {
            Text(NSLocalizedString("TRANSLATION_OFFLINE_PACKS"))
        } footer: {
            if let downloadError {
                Text(downloadError)
                    .foregroundStyle(.red)
            }
        }
    }

    @ViewBuilder
    private func packTrailingView(for language: ComicSourceLanguage) -> some View {
        if downloadingLanguage == language {
            ProgressView()
        } else if let status = packStatuses[language] {
            switch status {
                case .installed:
                    Text(NSLocalizedString("TRANSLATION_PACK_INSTALLED"))
                        .foregroundStyle(.secondary)
                case .downloadable:
                    #if canImport(Translation)
                    Button(NSLocalizedString("TRANSLATION_DOWNLOAD_BUTTON")) {
                        downloadError = nil
                        downloadingLanguage = language
                        downloadConfig = TranslationSession.Configuration(
                            source: language.localeLanguage,
                            target: Locale.Language(identifier: "en")
                        )
                    }
                    .buttonStyle(.borderless)
                    .disabled(downloadingLanguage != nil)
                    #else
                    Text(NSLocalizedString("TRANSLATION_PACK_UNSUPPORTED"))
                        .foregroundStyle(.secondary)
                    #endif
                case .unsupported, .unavailableOS:
                    Text(NSLocalizedString("TRANSLATION_PACK_UNSUPPORTED"))
                        .foregroundStyle(.secondary)
            }
        } else {
            ProgressView()
        }
    }

    private var cacheSection: some View {
        Section(NSLocalizedString("TRANSLATION_CACHE")) {
            Text(
                String(
                    format: NSLocalizedString("TRANSLATION_CACHE_STATS"),
                    Int32(clamping: cacheStats.pageCount),
                    ByteCountFormatter.string(fromByteCount: Int64(cacheStats.totalBytes), countStyle: .file)
                )
            )
            .foregroundStyle(.secondary)

            Button(role: .destructive) {
                Task {
                    isClearingCache = true
                    await ComicTranslationCache.shared.clearAll()
                    cacheStats = await ComicTranslationCache.shared.stats()
                    isClearingCache = false
                }
            } label: {
                HStack {
                    Text(NSLocalizedString("TRANSLATION_CLEAR_CACHE"))
                    if isClearingCache {
                        Spacer()
                        ProgressView()
                    }
                }
            }
            .disabled(isClearingCache || (cacheStats.pageCount == 0 && cacheStats.totalBytes == 0))
        }
    }

    @ViewBuilder
    private var packDownloadHost: some View {
        #if canImport(Translation)
        if let downloadConfig {
            Color.clear
                .frame(width: 1, height: 1)
                .allowsHitTesting(false)
                .translationTask(downloadConfig) { session in
                    await runPackDownload(session: session)
                }
        }
        #endif
    }

    #if canImport(Translation)
    @available(iOS 18.0, *)
    private func runPackDownload(session: TranslationSession) async {
        await MainActor.run {
            downloadError = nil
        }
        do {
            try await session.prepareTranslation()
        } catch {
            if !(error is CancellationError) {
                await MainActor.run {
                    downloadError = error.localizedDescription
                }
            }
        }
        await refreshStatus()
        await MainActor.run {
            downloadingLanguage = nil
            downloadConfig = nil
        }
    }
    #endif

    private var llmStatusText: String {
        switch llmStatus {
            case .available:
                NSLocalizedString("TRANSLATION_AI_AVAILABLE")
            case .notEnabled:
                NSLocalizedString("TRANSLATION_AI_NOT_ENABLED")
            case .modelNotReady:
                NSLocalizedString("TRANSLATION_AI_NOT_READY")
            case .deviceNotEligible:
                NSLocalizedString("TRANSLATION_AI_UNSUPPORTED")
            case .unavailableOS:
                NSLocalizedString("TRANSLATION_AI_REQUIRES_IOS26")
        }
    }

    @MainActor
    private func refreshAll() async {
        await withTaskGroup(of: Void.self) { group in
            group.addTask {
                await refreshCacheStats()
            }
            group.addTask {
                await refreshStatus()
            }
        }
    }

    @MainActor
    private func refreshStatus() async {
        localModelManager.refreshStatesFromDisk()
        selectedLocalModel = AppSettings.translation.localModel.get()
        await withTaskGroup(of: Void.self) { group in
            group.addTask {
                let status = await ComicTranslationCapabilities.appleIntelligenceStatusAsync()
                await MainActor.run {
                    llmStatus = status
                }
            }
            group.addTask {
                let statuses = await ComicTranslationCapabilities.allPackStatuses()
                await MainActor.run {
                    packStatuses = statuses
                }
            }
        }
    }

    @MainActor
    private func refreshCacheStats() async {
        cacheStats = await ComicTranslationCache.shared.stats()
    }
}
