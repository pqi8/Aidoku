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
    @State private var packStatuses: [ComicSourceLanguage: ComicTranslationCapabilities.PackStatus] = [:]
    @State private var cacheStats: (pageCount: Int, totalBytes: Int) = (0, 0)
    @State private var isClearingCache = false
    @State private var downloadingLanguage: ComicSourceLanguage?
    @State private var downloadError: String?

    #if canImport(Translation)
    @State private var downloadConfig: TranslationSession.Configuration?
    #endif

    var body: some View {
        List {
            statusSection
            RemoteLLMServerSectionView()
            LocalTranslationModelsSection()
            offlinePacksSection
            TranslationTelemetrySectionView()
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
        LlamaCPPModelManager.shared.refreshStatesFromDisk()
        await withTaskGroup(of: Void.self) { group in
            group.addTask {
                _ = await RemoteLLMServerManager.shared.refreshModels()
            }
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

@available(iOS 18.0, *)
private struct RemoteLLMServerSectionView: View {
    @ObservedObject private var serverManager = RemoteLLMServerManager.shared

    @State private var serverURL = AppSettings.translation.remoteURL.get()
    @State private var tailscaleURL = AppSettings.translation.remoteTailscaleURL.get()
    @State private var modelName = AppSettings.translation.remoteModel.get()
    @State private var apiKey = AppSettings.translation.remoteAPIKey.get()
    @State private var selectedEngine = AppSettings.translation.engine.get()
    @State private var didEditFields = false

    var body: some View {
        Section {
            HStack(spacing: 12) {
                Text(NSLocalizedString("TRANSLATION_REMOTE_SERVER_URL"))
                Spacer()
                TextField("http://192.168.50.77:11434", text: $serverURL)
                    .keyboardType(.URL)
                    .textInputAutocapitalization(.never)
                    .autocorrectionDisabled()
                    .multilineTextAlignment(.trailing)
                    .foregroundStyle(.secondary)
                    .onSubmit {
                        commitAndNotify()
                        Task {
                            await serverManager.refreshModels(
                                serverURL: serverURL,
                                tailscaleURL: tailscaleURL,
                                apiKey: apiKey
                            )
                        }
                    }
            }
            .onChange(of: serverURL) { newValue in
                AppSettings.translation.remoteURL.set(newValue.trimmingCharacters(in: .whitespacesAndNewlines))
                didEditFields = true
            }

            HStack(spacing: 12) {
                Text(NSLocalizedString("TRANSLATION_REMOTE_TAILSCALE_URL"))
                Spacer()
                TextField("Optional (auto via subnet)", text: $tailscaleURL)
                    .keyboardType(.URL)
                    .textInputAutocapitalization(.never)
                    .autocorrectionDisabled()
                    .multilineTextAlignment(.trailing)
                    .foregroundStyle(.secondary)
                    .onSubmit {
                        commitAndNotify()
                        Task {
                            await serverManager.refreshModels(
                                serverURL: serverURL,
                                tailscaleURL: tailscaleURL,
                                apiKey: apiKey
                            )
                        }
                    }
            }
            .onChange(of: tailscaleURL) { newValue in
                AppSettings.translation.remoteTailscaleURL.set(newValue.trimmingCharacters(in: .whitespacesAndNewlines))
                didEditFields = true
            }

            HStack(spacing: 12) {
                Text(NSLocalizedString("TRANSLATION_REMOTE_MODEL_NAME"))
                Spacer()
                TextField("gemma4:26b", text: $modelName)
                    .textInputAutocapitalization(.never)
                    .autocorrectionDisabled()
                    .multilineTextAlignment(.trailing)
                    .foregroundStyle(.secondary)
                    .onSubmit {
                        commitAndNotify()
                    }
            }
            .onChange(of: modelName) { newValue in
                AppSettings.translation.remoteModel.set(newValue.trimmingCharacters(in: .whitespacesAndNewlines))
                didEditFields = true
            }

            HStack(spacing: 12) {
                Text(NSLocalizedString("TRANSLATION_REMOTE_API_KEY"))
                Spacer()
                SecureField("Optional", text: $apiKey)
                    .textInputAutocapitalization(.never)
                    .autocorrectionDisabled()
                    .multilineTextAlignment(.trailing)
                    .foregroundStyle(.secondary)
                    .onSubmit {
                        commitAndNotify()
                    }
            }
            .onChange(of: apiKey) { newValue in
                AppSettings.translation.remoteAPIKey.set(newValue.trimmingCharacters(in: .whitespacesAndNewlines))
                didEditFields = true
            }

            Button {
                commitAndNotify()
                Task {
                    await serverManager.refreshModels(
                        serverURL: serverURL,
                        tailscaleURL: tailscaleURL,
                        apiKey: apiKey
                    )
                }
            } label: {
                HStack {
                    Text(NSLocalizedString("TRANSLATION_REMOTE_REFRESH_MODELS"))
                    Spacer()
                    if serverManager.isRefreshing {
                        ProgressView()
                    } else if let isReachable = serverManager.isReachable {
                        if isReachable {
                            Text(
                                String(
                                    format: NSLocalizedString("TRANSLATION_REMOTE_CONNECTED_FORMAT"),
                                    Int32(clamping: serverManager.availableModels.count)
                                )
                            )
                            .font(.caption)
                            .foregroundStyle(.green)
                        } else {
                            Text(NSLocalizedString("TRANSLATION_REMOTE_OFFLINE"))
                                .font(.caption)
                                .foregroundStyle(.orange)
                        }
                    }
                }
            }
            .disabled(serverManager.isRefreshing)

            ForEach(serverManager.availableModels) { model in
                HStack(spacing: 12) {
                    VStack(alignment: .leading, spacing: 2) {
                        Text(model.name)
                        if let subtitle = model.subtitle {
                            Text(subtitle)
                                .font(.caption)
                                .foregroundStyle(.secondary)
                        }
                    }
                    Spacer()
                    if selectedEngine == .remoteLLM && trimmedModelName == model.name {
                        Button {
                            selectRemoteModel(model.name)
                        } label: {
                            Image(systemName: "checkmark.circle.fill")
                                .foregroundStyle(.tint)
                        }
                        .buttonStyle(.borderless)
                    } else {
                        Button(NSLocalizedString("TRANSLATION_USE_MODEL")) {
                            selectRemoteModel(model.name)
                        }
                        .buttonStyle(.borderless)
                    }
                }
            }
        } header: {
            Text(NSLocalizedString("TRANSLATION_REMOTE_SERVER"))
        } footer: {
            VStack(alignment: .leading, spacing: 4) {
                Text(NSLocalizedString("TRANSLATION_REMOTE_TAILSCALE_FOOTER"))
                if let lastError = serverManager.lastError {
                    Text(lastError)
                        .foregroundStyle(.red)
                }
            }
        }
        .onReceive(
            NotificationCenter.default.publisher(for: .translationSettingsChanged)
                .receive(on: DispatchQueue.main)
        ) { _ in
            selectedEngine = AppSettings.translation.engine.get()
            serverURL = AppSettings.translation.remoteURL.get()
            tailscaleURL = AppSettings.translation.remoteTailscaleURL.get()
            modelName = AppSettings.translation.remoteModel.get()
            apiKey = AppSettings.translation.remoteAPIKey.get()
        }
        .onDisappear {
            if didEditFields {
                commitAndNotify()
            }
        }
    }

    private var trimmedModelName: String {
        modelName.trimmingCharacters(in: .whitespacesAndNewlines)
    }

    private func commitAndNotify() {
        didEditFields = false
        AppSettings.translation.remoteURL.set(serverURL.trimmingCharacters(in: .whitespacesAndNewlines))
        AppSettings.translation.remoteTailscaleURL.set(tailscaleURL.trimmingCharacters(in: .whitespacesAndNewlines))
        AppSettings.translation.remoteModel.set(trimmedModelName)
        AppSettings.translation.remoteAPIKey.set(apiKey.trimmingCharacters(in: .whitespacesAndNewlines))
        NotificationCenter.default.post(name: .translationSettingsChanged, object: nil)
    }

    private func selectRemoteModel(_ name: String) {
        modelName = name
        AppSettings.translation.remoteModel.set(name)
        AppSettings.translation.engine.set(.remoteLLM)
        selectedEngine = .remoteLLM
        NotificationCenter.default.post(name: .translationSettingsChanged, object: nil)
    }
}

@available(iOS 18.0, *)
private struct TranslationTelemetrySectionView: View {
    @Environment(\.scenePhase) private var scenePhase
    @Environment(\.openURL) private var openURL

    @State private var telemetryEnabled = AppSettings.translation.telemetryEnabled.get()
    @State private var tailscaleURL = AppSettings.translation.telemetryTailscaleURL.get()
    @State private var status: TranslationTelemetryStatus?
    @State private var isSyncingNow = false

    var body: some View {
        Section {
            Toggle(NSLocalizedString("TRANSLATION_TELEMETRY_ENABLE"), isOn: $telemetryEnabled)
                .onChange(of: telemetryEnabled) { newValue in
                    AppSettings.translation.telemetryEnabled.set(newValue)
                }

            HStack(spacing: 12) {
                Text(NSLocalizedString("TRANSLATION_TELEMETRY_TAILSCALE_URL"))
                Spacer()
                TextField(
                    NSLocalizedString("TRANSLATION_TELEMETRY_TAILSCALE_PLACEHOLDER"),
                    text: $tailscaleURL
                )
                .keyboardType(.URL)
                .textInputAutocapitalization(.never)
                .autocorrectionDisabled()
                .multilineTextAlignment(.trailing)
                .foregroundStyle(.secondary)
                .onSubmit {
                    commitTailscaleURL()
                }
            }
            .onChange(of: tailscaleURL) { newValue in
                AppSettings.translation.telemetryTailscaleURL.set(
                    newValue.trimmingCharacters(in: .whitespacesAndNewlines)
                )
            }

            HStack {
                Text(NSLocalizedString("TRANSLATION_TELEMETRY_ROUTE"))
                Spacer()
                Text(status?.route.displayLabel ?? NSLocalizedString("TRANSLATION_TELEMETRY_ROUTE_WAITING"))
                    .foregroundStyle(routeColor)
            }

            HStack {
                Text(NSLocalizedString("TRANSLATION_TELEMETRY_PENDING"))
                Spacer()
                Text("\(status?.pendingCount ?? 0)")
                    .foregroundStyle(.secondary)
                    .monospacedDigit()
            }

            if let lastSyncedAt = status?.lastSyncedAt {
                HStack {
                    Text(NSLocalizedString("TRANSLATION_TELEMETRY_LAST_SYNC"))
                    Spacer()
                    Text(lastSyncSummary(date: lastSyncedAt, routeLabel: status?.lastSyncRouteLabel))
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }
            }

            Button {
                commitTailscaleURL()
                Task {
                    isSyncingNow = true
                    _ = await TranslationTelemetryLogger.shared.flushPending(force: true)
                    status = await TranslationTelemetryLogger.shared.status()
                    isSyncingNow = false
                }
            } label: {
                HStack {
                    Text(NSLocalizedString("TRANSLATION_TELEMETRY_SYNC_NOW"))
                    Spacer()
                    if isSyncingNow || status?.isSyncing == true {
                        ProgressView()
                    }
                }
            }
            .disabled(isSyncingNow || (status?.pendingCount ?? 0) == 0)

            if let dashboardURL = evalDashboardURL {
                Button {
                    openURL(dashboardURL)
                } label: {
                    HStack {
                        Text(NSLocalizedString("TRANSLATION_TELEMETRY_OPEN_DASHBOARD"))
                        Spacer()
                        Image(systemName: "arrow.up.right.square")
                            .foregroundStyle(.secondary)
                    }
                }
            }
        } header: {
            Text(NSLocalizedString("TRANSLATION_TELEMETRY_SECTION"))
        } footer: {
            VStack(alignment: .leading, spacing: 4) {
                Text(NSLocalizedString("TRANSLATION_TELEMETRY_FOOTER"))
                if let lastError = status?.lastError {
                    Text(lastError)
                        .foregroundStyle(.red)
                }
            }
        }
        .task {
            status = await TranslationTelemetryLogger.shared.status()
        }
        .onChange(of: scenePhase) { newPhase in
            if newPhase == .active {
                Task {
                    status = await TranslationTelemetryLogger.shared.status()
                }
            }
        }
    }

    private var routeColor: Color {
        guard let route = status?.route else { return .secondary }
        switch route {
            case .tailscale:
                return .green
            case .homeLAN:
                return .blue
            case .waitingForTailscaleOrHomeNetwork:
                return .orange
        }
    }

    private var evalDashboardURL: URL? {
        if let candidate = status?.route.candidates.first {
            return candidate.appendingPathComponent("eval")
        }
        let fallbackBase = LocalLLMModel.normalizedServerBaseURL(
            AppSettings.translation.localModelServerURL.get()
        )
        return URL(string: fallbackBase)?.appendingPathComponent("eval")
    }

    private func commitTailscaleURL() {
        let trimmed = tailscaleURL.trimmingCharacters(in: .whitespacesAndNewlines)
        let saved = trimmed.isEmpty ? "" : LocalLLMModel.normalizedServerBaseURL(trimmed)
        tailscaleURL = saved
        AppSettings.translation.telemetryTailscaleURL.set(saved)
    }

    private func lastSyncSummary(date: Date, routeLabel: String?) -> String {
        let timeStr = date.formatted(date: .omitted, time: .shortened)
        if let routeLabel, !routeLabel.isEmpty {
            return "\(timeStr) · \(routeLabel)"
        }
        return timeStr
    }
}
