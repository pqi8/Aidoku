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

    @State private var llmStatus: ComicTranslationCapabilities.LLMAvailability = .unavailableOS
    @State private var packStatus: ComicTranslationCapabilities.PackStatus?
    @State private var cacheStats: (pageCount: Int, totalBytes: Int) = (0, 0)
    @State private var isClearingCache = false
    @State private var isDownloadingPack = false
    @State private var downloadError: String?

    #if canImport(Translation)
    @State private var downloadConfig: TranslationSession.Configuration?
    #endif

    var body: some View {
        withPackDownloadTask(
            List {
                statusSection
                cacheSection
            }
        )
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
    }

    private var statusSection: some View {
        Section {
            HStack {
                Text(NSLocalizedString("TRANSLATION_AI_STATUS"))
                Spacer()
                Text(llmStatusText)
                    .foregroundStyle(.secondary)
            }

            HStack {
                Text(NSLocalizedString("TRANSLATION_OFFLINE_PACK"))
                Spacer()
                if let packStatusText {
                    Text(packStatusText)
                        .foregroundStyle(.secondary)
                } else {
                    ProgressView()
                }
            }

            #if canImport(Translation)
            if packStatus == .downloadable {
                Button {
                    downloadError = nil
                    downloadConfig = TranslationSession.Configuration(
                        source: Locale.Language(identifier: "ko"),
                        target: Locale.Language(identifier: "en")
                    )
                } label: {
                    HStack {
                        Text(NSLocalizedString("TRANSLATION_DOWNLOAD_PACK"))
                        if isDownloadingPack {
                            Spacer()
                            ProgressView()
                        }
                    }
                }
                .disabled(isDownloadingPack)
            }
            #endif
        } header: {
            Text(NSLocalizedString("TRANSLATION_ENGINE_STATUS"))
        } footer: {
            if let downloadError {
                Text(downloadError)
                    .foregroundStyle(.red)
            }
        }
    }

    private var cacheSection: some View {
        Section(NSLocalizedString("TRANSLATION_CACHE")) {
            Text(
                String(
                    format: NSLocalizedString("TRANSLATION_CACHE_STATS"),
                    cacheStats.pageCount,
                    ByteCountFormatter.string(fromByteCount: Int64(cacheStats.totalBytes), countStyle: .file)
                )
            )
            .foregroundStyle(.secondary)

            Button(role: .destructive) {
                Task {
                    isClearingCache = true
                    await ComicTranslationCache.shared.clearAll()
                    NotificationCenter.default.post(name: .translationCacheCleared, object: nil)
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
    private func withPackDownloadTask<Content: View>(_ content: Content) -> some View {
        #if canImport(Translation)
        content
            .translationTask(downloadConfig) { session in
                await MainActor.run {
                    isDownloadingPack = true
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
                    isDownloadingPack = false
                    downloadConfig = nil
                }
            }
        #else
        content
        #endif
    }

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

    private var packStatusText: String? {
        guard let packStatus else { return nil }
        switch packStatus {
            case .installed:
                return NSLocalizedString("TRANSLATION_PACK_INSTALLED")
            case .downloadable:
                return NSLocalizedString("TRANSLATION_PACK_NOT_DOWNLOADED")
            case .unsupported, .unavailableOS:
                return NSLocalizedString("TRANSLATION_PACK_UNSUPPORTED")
        }
    }

    @MainActor
    private func refreshAll() async {
        await refreshStatus()
        await refreshCacheStats()
    }

    @MainActor
    private func refreshStatus() async {
        llmStatus = ComicTranslationCapabilities.appleIntelligenceStatus()
        packStatus = await ComicTranslationCapabilities.koreanEnglishPackStatus()
    }

    @MainActor
    private func refreshCacheStats() async {
        cacheStats = await ComicTranslationCache.shared.stats()
    }
}
