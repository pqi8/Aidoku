//
//  LocalTranslationModelsView.swift
//  Aidoku
//
//  Created by Aidoku Contributors on 11/30/26.
//

import SwiftUI

@available(iOS 18.0, *)
struct LocalTranslationModelsView: View {
    @Environment(\.scenePhase) private var scenePhase

    var body: some View {
        List {
            LocalTranslationModelsSection()
        }
        .navigationTitle(NSLocalizedString("TRANSLATION_LOCAL_MODEL"))
        .navigationBarTitleDisplayMode(.inline)
        .onAppear {
            LlamaCPPModelManager.shared.refreshStatesFromDisk()
        }
        .onChange(of: scenePhase) { newPhase in
            if newPhase == .active {
                LlamaCPPModelManager.shared.refreshStatesFromDisk()
            }
        }
    }
}

@available(iOS 18.0, *)
struct LocalTranslationModelNavigationRow: View {
    @State private var selectedLocalModel = AppSettings.translation.localModel.get()

    var body: some View {
        NavigationLink(destination: LocalTranslationModelsView()) {
            HStack {
                Text(NSLocalizedString("TRANSLATION_LOCAL_MODEL"))
                Spacer()
                Text(selectedLocalModel.displayName)
                    .foregroundStyle(.secondary)
                    .lineLimit(1)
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
}

@available(iOS 18.0, *)
struct LocalTranslationModelsSection: View {
    @ObservedObject private var localModelManager = LlamaCPPModelManager.shared
    @State private var selectedLocalModel = AppSettings.translation.localModel.get()
    @State private var customServerURL = AppSettings.translation.localModelServerURL.get()
    @State private var modelPendingDeletion: LocalLLMModel?
    @State private var showDeleteAllConfirmation = false

    var body: some View {
        Section {
            ForEach(LocalLLMModel.allCases) { model in
                modelRow(for: model)
                    .swipeActions(edge: .trailing, allowsFullSwipe: false) {
                        if localModelManager.diskBytes(for: model) != nil {
                            Button(role: .destructive) {
                                modelPendingDeletion = model
                            } label: {
                                Label(NSLocalizedString("DELETE"), systemImage: "trash")
                            }
                        }
                    }
                    .contextMenu {
                        if localModelManager.diskBytes(for: model) != nil {
                            if selectedLocalModel != model {
                                Button {
                                    selectLocalModel(model)
                                } label: {
                                    Label(
                                        NSLocalizedString("TRANSLATION_USE_MODEL", comment: "Use"),
                                        systemImage: "checkmark.circle"
                                    )
                                }
                            }
                            Button(role: .destructive) {
                                modelPendingDeletion = model
                            } label: {
                                Label(NSLocalizedString("DELETE"), systemImage: "trash")
                            }
                        }
                    }
            }

            HStack(spacing: 12) {
                Text(NSLocalizedString("TRANSLATION_LOCAL_MODEL_SERVER_URL"))
                Spacer()
                TextField(LocalLLMModel.defaultLocalModelServerURL, text: $customServerURL)
                    .keyboardType(.URL)
                    .textInputAutocapitalization(.never)
                    .autocorrectionDisabled()
                    .multilineTextAlignment(.trailing)
                    .foregroundStyle(.secondary)
                    .onSubmit {
                        commitServerURL()
                    }
            }
            .onChange(of: customServerURL) { newValue in
                AppSettings.translation.localModelServerURL.set(
                    newValue.trimmingCharacters(in: .whitespacesAndNewlines)
                )
            }

            if !localModelManager.downloadedModels.isEmpty {
                Button(role: .destructive) {
                    showDeleteAllConfirmation = true
                } label: {
                    HStack {
                        Text(NSLocalizedString("TRANSLATION_DELETE_ALL_MODELS"))
                        Spacer()
                        Text(
                            ByteCountFormatter.string(
                                fromByteCount: localModelManager.totalDownloadedBytes,
                                countStyle: .file
                            )
                        )
                        .foregroundStyle(.secondary)
                    }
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
        .onReceive(
            NotificationCenter.default.publisher(for: .translationSettingsChanged)
                .receive(on: DispatchQueue.main)
        ) { _ in
            selectedLocalModel = AppSettings.translation.localModel.get()
            customServerURL = AppSettings.translation.localModelServerURL.get()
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
        .alert(
            modelPendingDeletion.map {
                String(format: NSLocalizedString("TRANSLATION_DELETE_MODEL_TITLE_FORMAT"), $0.displayName)
            } ?? "",
            isPresented: Binding(
                get: { modelPendingDeletion != nil },
                set: { if !$0 { modelPendingDeletion = nil } }
            ),
            presenting: modelPendingDeletion
        ) { model in
            Button(NSLocalizedString("DELETE"), role: .destructive) {
                localModelManager.delete(model)
                modelPendingDeletion = nil
            }
            Button(NSLocalizedString("CANCEL"), role: .cancel) {
                modelPendingDeletion = nil
            }
        } message: { model in
            let sizeText = ByteCountFormatter.string(
                fromByteCount: localModelManager.diskBytes(for: model) ?? model.approximateBytes,
                countStyle: .file
            )
            Text(String(format: NSLocalizedString("TRANSLATION_DELETE_MODEL_MESSAGE_FORMAT"), sizeText))
        }
        .alert(
            NSLocalizedString("TRANSLATION_DELETE_ALL_MODELS_TITLE"),
            isPresented: $showDeleteAllConfirmation
        ) {
            Button(NSLocalizedString("DELETE"), role: .destructive) {
                localModelManager.deleteAll()
            }
            Button(NSLocalizedString("CANCEL"), role: .cancel) {}
        } message: {
            let sizeText = ByteCountFormatter.string(
                fromByteCount: localModelManager.totalDownloadedBytes,
                countStyle: .file
            )
            Text(String(format: NSLocalizedString("TRANSLATION_DELETE_ALL_MODELS_MESSAGE_FORMAT"), sizeText))
        }
    }

    private func modelRow(for model: LocalLLMModel) -> some View {
        HStack(spacing: 12) {
            VStack(alignment: .leading, spacing: 2) {
                Text(model.displayName)
                Text(model.subtitle)
                    .font(.caption)
                    .foregroundStyle(.secondary)
                if let diskBytes = localModelManager.diskBytes(for: model) {
                    Text(
                        String(
                            format: NSLocalizedString("TRANSLATION_LOCAL_MODEL_DOWNLOADED_SIZE_FORMAT"),
                            ByteCountFormatter.string(fromByteCount: diskBytes, countStyle: .file)
                        )
                    )
                    .font(.caption)
                    .foregroundStyle(.secondary)
                }
            }
            Spacer()
            localModelTrailingView(for: model)
                .fixedSize(horizontal: true, vertical: false)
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
            case .downloaded:
                HStack(spacing: 12) {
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
                        modelPendingDeletion = model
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

    private func commitServerURL() {
        let normalized = LocalLLMModel.normalizedServerBaseURL(customServerURL)
        customServerURL = normalized
        AppSettings.translation.localModelServerURL.set(normalized)
        NotificationCenter.default.post(name: .translationSettingsChanged, object: nil)
    }

    private func selectLocalModel(_ model: LocalLLMModel) {
        AppSettings.translation.localModel.set(model)
        AppSettings.translation.engine.set(.localLLM)
        selectedLocalModel = model
        NotificationCenter.default.post(name: .translationSettingsChanged, object: nil)
    }
}
