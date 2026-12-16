//
//  ReaderTranslationCoordinator.swift
//  Aidoku
//
//  Created by Aidoku Contributors on 11/30/26.
//

#if canImport(Translation)
import SwiftUI
#endif
import UIKit

@available(iOS 18.0, *)
@MainActor
final class ReaderTranslationCoordinator {
    fileprivate enum BannerKind: Equatable {
        case translating
        case translatingChapter(completed: Int, total: Int)
        case needsLanguagePack(ComicSourceLanguage)
        case needsLocalModel(LocalLLMModel)
        case downloadingLocalModel(LocalLLMModel)
        case error(String)
    }

    fileprivate final class BannerControl: UIControl {
        weak var capsuleBlurView: UIVisualEffectView?

        override func layoutSubviews() {
            super.layoutSubviews()
            if let capsuleBlurView {
                capsuleBlurView.layer.cornerRadius = bounds.height * 0.5
            }
        }
    }

    private weak var owner: ReaderViewController?
    private var sessionEnabledOverride: Bool?
    private var lastEngineSignature = AppSettings.translation.activeEngineSignature
    private var lastActiveState: Bool?

    #if canImport(Translation)
    private lazy var hostController: UIHostingController<TranslationSessionHostView> = {
        let controller = UIHostingController(rootView: TranslationSessionHostView())
        controller.view.backgroundColor = .clear
        controller.view.isUserInteractionEnabled = false
        controller.view.translatesAutoresizingMaskIntoConstraints = false
        return controller
    }()
    #endif

    fileprivate var bannerView: BannerControl?
    fileprivate var currentBannerKind: BannerKind?
    fileprivate weak var chapterProgressLabel: UILabel?
    fileprivate var bannerDismissTask: Task<Void, Never>?
    private var languagePackDownloadTask: Task<Void, Never>?
    private var localModelDownloadTask: Task<Void, Never>?
    fileprivate let chapterRunner = ChapterTranslationRunner()
    private var currentChapterPages: [Page] = []
    private var currentPageNumber = 1

    var isActiveForCurrentChapter: Bool {
        if let sessionEnabledOverride {
            return sessionEnabledOverride
        }
        return AppSettings.translation.isTranslationActive(
            forLanguage: owner?.currentChapterLanguage,
            sessionOverride: nil
        )
    }

    lazy var barButtonItem: UIBarButtonItem = {
        let iconImage = UIImage(systemName: "translate") ?? UIImage(systemName: "character.bubble")
        let item = UIBarButtonItem(
            image: iconImage,
            primaryAction: UIAction { [weak self] _ in
                self?.toggleTranslation()
            },
            menu: buildMenu()
        )
        item.accessibilityLabel = NSLocalizedString("TRANSLATION")
        return item
    }()

    init(owner: ReaderViewController) {
        self.owner = owner
        chapterRunner.onProgressChange = { [weak self] progress in
            self?.handleChapterProgress(progress)
        }
        chapterRunner.onBlockingState = { [weak self] state in
            self?.handlePageTranslationState(state)
        }
    }

    func attach(to owner: ReaderViewController) {
        self.owner = owner
        #if canImport(Translation)
        if hostController.parent !== owner {
            owner.add(child: hostController)
            NSLayoutConstraint.activate([
                hostController.view.widthAnchor.constraint(equalToConstant: 1),
                hostController.view.heightAnchor.constraint(equalToConstant: 1),
                hostController.view.leadingAnchor.constraint(equalTo: owner.view.leadingAnchor),
                hostController.view.topAnchor.constraint(equalTo: owner.view.topAnchor)
            ])
        }
        #endif
        updateBarButtonAppearance()
        registerCurrentChapterMetadata()
    }

    func configureReader() {
        registerCurrentChapterMetadata()
        let active = isActiveForCurrentChapter
        lastActiveState = active
        lastEngineSignature = AppSettings.translation.activeEngineSignature
        updateBarButtonAppearance()

        if !active {
            stopChapterTranslation()
            dismissBanner()
        } else if !AppSettings.translation.showStatusIndicator.get(), isTranslatingBanner {
            dismissBanner()
        }

        guard let reader = owner?.reader as? ReaderTranslationReader else { return }
        reader.setComicTranslationStateHandler { [weak self] state in
            self?.handlePageTranslationState(state)
        }
        reader.setComicTranslationActive(active)
        if active {
            restartChapterTranslationIfEnabled(forceRestart: false)
        }
    }

    func handleChapterPagesUpdated(pages: [Page], startPage: Int) {
        registerCurrentChapterMetadata()
        currentChapterPages = pages.filter { $0.type == .imagePage && !$0.isTextPage }
        currentPageNumber = max(1, startPage)
        guard isActiveForCurrentChapter, AppSettings.translation.pretranslateChapter.get() else {
            stopChapterTranslation()
            return
        }
        startChapterTranslation(forceRestart: false)
    }

    func handleCurrentPageChanged(_ page: Int) {
        currentPageNumber = max(1, page)
        chapterRunner.updateAnchorPage(currentPageNumber)
    }

    func resumeChapterTranslationIfNeeded() {
        guard isActiveForCurrentChapter, AppSettings.translation.pretranslateChapter.get() else { return }
        startChapterTranslation(forceRestart: false)
    }

    func stopChapterTranslation() {
        chapterRunner.stop()
        if case .translatingChapter = currentBannerKind {
            dismissBanner()
        }
    }

    func toggleTranslation() {
        let targetActive = !isActiveForCurrentChapter
        let requiresSessionOverride =
            AppSettings.translation.skipEnglishChapters.get()
            && ComicSourceLanguage.isEnglishChapter(owner?.currentChapterLanguage)

        if targetActive && requiresSessionOverride {
            sessionEnabledOverride = true
        } else if !targetActive && sessionEnabledOverride == true && requiresSessionOverride {
            sessionEnabledOverride = nil
        } else {
            sessionEnabledOverride = nil
            AppSettings.translation.enable.set(targetActive)
        }

        lastActiveState = targetActive
        updateBarButtonAppearance()

        if !targetActive {
            stopChapterTranslation()
            dismissBanner()
        }

        (owner?.reader as? ReaderTranslationReader)?.setComicTranslationActive(targetActive)
        if targetActive {
            restartChapterTranslationIfEnabled(forceRestart: false)
        }
    }

    func handleSettingsChanged() {
        let active = isActiveForCurrentChapter
        let signature = AppSettings.translation.activeEngineSignature
        let engineChanged = signature != lastEngineSignature
        let activeChanged = lastActiveState != active

        lastEngineSignature = signature
        lastActiveState = active
        updateBarButtonAppearance()

        if !active {
            stopChapterTranslation()
            dismissBanner()
        } else if !AppSettings.translation.showStatusIndicator.get(), isTranslatingBanner {
            dismissBanner()
        }

        guard let reader = owner?.reader as? ReaderTranslationReader else { return }
        reader.reapplyComicTranslationAppearance()
        reader.setComicTranslationActive(active)
        if active && (engineChanged || activeChanged) {
            reader.refreshComicTranslation(force: false)
        }
        if active && AppSettings.translation.pretranslateChapter.get() {
            startChapterTranslation(forceRestart: engineChanged || activeChanged)
        } else if !active || !AppSettings.translation.pretranslateChapter.get() {
            stopChapterTranslation()
        }
    }

    func handleCacheCleared() {
        guard let reader = owner?.reader as? ReaderTranslationReader else { return }
        if !isActiveForCurrentChapter {
            stopChapterTranslation()
            reader.setComicTranslationActive(false)
        }
        reader.refreshComicTranslation(force: false)
        restartChapterTranslationIfEnabled(forceRestart: true)
    }

    func downloadLanguagePack(for language: ComicSourceLanguage = .korean) {
        dismissBanner()
        #if canImport(Translation)
        languagePackDownloadTask?.cancel()
        languagePackDownloadTask = Task { @MainActor [weak self] in
            guard let self else { return }
            do {
                try await TranslationSessionBridge.shared.requestLanguagePackDownload(
                    source: language.localeLanguage,
                    target: Locale.Language(identifier: "en")
                )
                guard !Task.isCancelled else { return }
                (self.owner?.reader as? ReaderTranslationReader)?.refreshComicTranslation(force: false)
                self.restartChapterTranslationIfEnabled(forceRestart: true)
            } catch is CancellationError {
                // Ignore user or lifecycle cancellation.
            } catch {
                guard !Task.isCancelled else { return }
                self.showBanner(kind: .error(error.localizedDescription))
            }
        }
        #endif
    }

    func downloadLocalModel(_ model: LocalLLMModel) {
        localModelDownloadTask?.cancel()
        showBanner(kind: .downloadingLocalModel(model))
        localModelDownloadTask = Task { @MainActor [weak self] in
            guard let self else { return }
            do {
                _ = try await LlamaCPPModelManager.shared.download(model)
                guard !Task.isCancelled else { return }
                if case .downloadingLocalModel = self.currentBannerKind {
                    self.dismissBanner()
                }
                self.updateBarButtonAppearance()
                (self.owner?.reader as? ReaderTranslationReader)?.refreshComicTranslation(force: false)
                self.restartChapterTranslationIfEnabled(forceRestart: true)
            } catch is CancellationError {
                if case .downloadingLocalModel = self.currentBannerKind {
                    self.dismissBanner()
                }
            } catch {
                guard !Task.isCancelled else { return }
                self.showBanner(kind: .error(error.localizedDescription))
            }
        }
    }

    fileprivate func translateWholeChapterManually() {
        ensureActiveForMenuAction()
        updateBarButtonAppearance()
        startChapterTranslation(forceRestart: true)
    }

    fileprivate func restartChapterTranslationIfEnabled(forceRestart: Bool) {
        guard isActiveForCurrentChapter, AppSettings.translation.pretranslateChapter.get() else {
            stopChapterTranslation()
            return
        }
        startChapterTranslation(forceRestart: forceRestart)
    }

    private func startChapterTranslation(forceRestart: Bool) {
        guard
            let owner,
            !currentChapterPages.isEmpty,
            !(owner.reader is ReaderTextViewController),
            !(owner.reader is ReaderPagedTextViewController)
        else { return }

        chapterRunner.start(
            pages: currentChapterPages,
            startPage: currentPageNumber,
            chapterIdentifier: owner.currentChapterIdentifier,
            chapterLanguage: owner.currentChapterLanguage,
            readingRightToLeft: owner.readingMode == .rtl,
            source: owner.source,
            temporaryPageStore: owner.temporaryPageStore,
            mode: AppSettings.translation.engine.get(),
            forceRestart: forceRestart
        )
    }

    private var isTranslatingBanner: Bool {
        switch currentBannerKind {
            case .translating, .translatingChapter:
                return true
            default:
                return false
        }
    }

    private func handleChapterProgress(_ progress: ChapterTranslationRunner.Progress) {
        guard progress.isRunning, isActiveForCurrentChapter else {
            if case .translatingChapter = currentBannerKind {
                dismissBanner()
            }
            return
        }
        guard AppSettings.translation.showStatusIndicator.get() else {
            if case .translatingChapter = currentBannerKind {
                dismissBanner()
            }
            return
        }
        switch currentBannerKind {
            case nil, .translating, .translatingChapter:
                showBanner(kind: .translatingChapter(completed: progress.completed, total: progress.total))
            case .needsLanguagePack, .needsLocalModel, .downloadingLocalModel, .error:
                break
        }
    }

    fileprivate func ensureActiveForMenuAction() {
        guard !isActiveForCurrentChapter else { return }
        let requiresSessionOverride =
            AppSettings.translation.skipEnglishChapters.get()
            && ComicSourceLanguage.isEnglishChapter(owner?.currentChapterLanguage)
        if requiresSessionOverride {
            sessionEnabledOverride = true
        } else {
            sessionEnabledOverride = nil
            AppSettings.translation.enable.set(true)
        }
        lastActiveState = true
        (owner?.reader as? ReaderTranslationReader)?.setComicTranslationActive(true)
    }

    fileprivate func updateBarButtonAppearance() {
        barButtonItem.tintColor = isActiveForCurrentChapter
            ? (owner?.view.tintColor ?? .systemBlue)
            : .label
        barButtonItem.menu = buildMenu()
    }

    private func handlePageTranslationState(_ state: PageTranslationState) {
        switch state {
            case .translating:
                guard isActiveForCurrentChapter else { return }
                guard AppSettings.translation.showStatusIndicator.get() else {
                    if isTranslatingBanner {
                        dismissBanner()
                    }
                    return
                }
                if chapterRunner.isRunning {
                    let progress = chapterRunner.progress
                    showBanner(kind: .translatingChapter(completed: progress.completed, total: progress.total))
                    return
                }
                guard currentBannerKind == nil || currentBannerKind == .translating else { return }
                showBanner(kind: .translating)
            case let .needsLanguagePack(language):
                guard isActiveForCurrentChapter else { return }
                showBanner(kind: .needsLanguagePack(language))
            case let .needsLocalModel(model):
                guard isActiveForCurrentChapter else { return }
                if case let .downloadingLocalModel(activeModel) = currentBannerKind, activeModel == model {
                    return
                }
                showBanner(kind: .needsLocalModel(model))
            case let .failed(message):
                guard isActiveForCurrentChapter else { return }
                showBanner(kind: .error(message))
            case .translated, .idle:
                if let currentBannerKind {
                    switch currentBannerKind {
                        case .translating, .needsLanguagePack, .needsLocalModel:
                            dismissBanner()
                        case .translatingChapter:
                            if !chapterRunner.isRunning {
                                dismissBanner()
                            }
                        case .downloadingLocalModel, .error:
                            break
                    }
                }
        }
    }

    private func showBanner(kind: BannerKind) {
        if case let .translatingChapter(completed, total) = kind,
           case .translatingChapter = currentBannerKind,
           bannerView != nil,
           let chapterProgressLabel
        {
            chapterProgressLabel.text = String(
                format: NSLocalizedString("TRANSLATION_CHAPTER_PROGRESS_FORMAT"),
                Int32(clamping: completed),
                Int32(clamping: total)
            )
            currentBannerKind = kind
            return
        }

        if currentBannerKind == kind, bannerView != nil {
            if case .error = kind {
                scheduleBannerAutoDismiss()
            }
            return
        }

        dismissBanner(animated: false)
        guard let owner else { return }

        let banner = makeBannerView(for: kind)
        owner.view.addSubview(banner)

        var constraints = [
            banner.topAnchor.constraint(equalTo: owner.view.safeAreaLayoutGuide.topAnchor, constant: 8),
            banner.centerXAnchor.constraint(equalTo: owner.view.safeAreaLayoutGuide.centerXAnchor),
            banner.leadingAnchor.constraint(greaterThanOrEqualTo: owner.view.safeAreaLayoutGuide.leadingAnchor, constant: 16),
            banner.trailingAnchor.constraint(lessThanOrEqualTo: owner.view.safeAreaLayoutGuide.trailingAnchor, constant: -16)
        ]

        switch kind {
            case .needsLanguagePack, .needsLocalModel:
                let preferredWidth = banner.widthAnchor.constraint(equalToConstant: 480)
                preferredWidth.priority = .defaultHigh
                constraints.append(preferredWidth)
            case .translating, .translatingChapter, .downloadingLocalModel, .error:
                break
        }

        NSLayoutConstraint.activate(constraints)

        bannerView = banner
        currentBannerKind = kind

        banner.alpha = 0
        banner.transform = CGAffineTransform(translationX: 0, y: -8)
        UIView.animate(
            withDuration: 0.2,
            delay: 0,
            options: [.beginFromCurrentState, .allowUserInteraction, .curveEaseOut]
        ) {
            banner.alpha = 1
            banner.transform = .identity
        }

        if case .error = kind {
            scheduleBannerAutoDismiss()
        }
    }
}

@available(iOS 18.0, *)
private extension ReaderTranslationCoordinator {
    func buildMenu() -> UIMenu {
        let dynamicElement = UIDeferredMenuElement.uncached { [weak self] completion in
            Task { @MainActor [weak self] in
                guard let self else {
                    completion([])
                    return
                }
                let chapterKey = self.owner?.currentChapterIdentifier
                async let lockedTask = ComicChapterLanguageLock.shared.lockedLanguage(for: chapterKey)
                async let overrideTask = ComicChapterLanguageLock.shared.userOverride(for: chapterKey)
                async let remoteModelsTask = RemoteLLMServerManager.shared.refreshModels(timeout: 2.5)
                let (lockedLanguage, overrideLanguage, remoteModels) = await (
                    lockedTask,
                    overrideTask,
                    remoteModelsTask
                )
                completion(
                    self.makeMenuChildren(
                        lockedLanguage: lockedLanguage,
                        overrideLanguage: overrideLanguage,
                        remoteModels: remoteModels
                    )
                )
            }
        }
        return UIMenu(title: "", children: [dynamicElement])
    }

    func makeMenuChildren(
        lockedLanguage: ComicSourceLanguage?,
        overrideLanguage: ComicSourceLanguage?,
        remoteModels: [RemoteLLMModelInfo]
    ) -> [UIMenuElement] {
        let currentEngine = AppSettings.translation.engine.get()

        let engineActions = TranslationEngineMode.allCases.map { mode in
            UIAction(
                title: mode.title,
                state: mode == currentEngine ? .on : .off
            ) { [weak self] _ in
                self?.selectEngine(mode)
            }
        }
        let engineMenu = UIMenu(
            title: NSLocalizedString("TRANSLATION_ENGINE"),
            options: .displayInline,
            children: engineActions
        )

        let remoteModelMenu = makeRemoteModelMenu(
            currentEngine: currentEngine,
            remoteModels: remoteModels
        )

        let localModelMenu = makeLocalModelMenu(currentEngine: currentEngine)

        let autoSubtitle = (overrideLanguage == nil ? lockedLanguage : nil).map {
            String(format: NSLocalizedString("TRANSLATION_LANGUAGE_DETECTED_FORMAT"), $0.displayName)
        }
        let autoLanguageAction = UIAction(
            title: NSLocalizedString("TRANSLATION_LANGUAGE_AUTO"),
            subtitle: autoSubtitle,
            state: overrideLanguage == nil ? .on : .off
        ) { [weak self] _ in
            self?.selectSourceLanguageOverride(nil)
        }
        let explicitLanguageActions = ComicSourceLanguage.allCases.map { language in
            UIAction(
                title: language.displayName,
                state: overrideLanguage == language ? .on : .off
            ) { [weak self] _ in
                self?.selectSourceLanguageOverride(language)
            }
        }
        let sourceLanguageMenu = UIMenu(
            title: NSLocalizedString("TRANSLATION_SOURCE_LANGUAGE"),
            image: UIImage(systemName: "globe"),
            children: [autoLanguageAction] + explicitLanguageActions
        )

        let chapterTranslationAction: UIAction
        if chapterRunner.isRunning {
            let progress = chapterRunner.progress
            chapterTranslationAction = UIAction(
                title: NSLocalizedString("TRANSLATION_STOP_CHAPTER_TRANSLATION"),
                subtitle: String(
                    format: NSLocalizedString("TRANSLATION_CHAPTER_PROGRESS_FORMAT"),
                    Int32(clamping: progress.completed),
                    Int32(clamping: progress.total)
                ),
                image: UIImage(systemName: "stop.circle")
            ) { [weak self] _ in
                self?.stopChapterTranslation()
            }
        } else {
            chapterTranslationAction = UIAction(
                title: NSLocalizedString("TRANSLATION_TRANSLATE_CHAPTER"),
                image: UIImage(systemName: "text.book.closed")
            ) { [weak self] _ in
                self?.translateWholeChapterManually()
            }
        }

        let retranslateAction = UIAction(
            title: NSLocalizedString("TRANSLATION_RETRANSLATE_PAGE"),
            image: UIImage(systemName: "arrow.clockwise")
        ) { [weak self] _ in
            self?.retranslateCurrentPage()
        }

        let flagIssueActions = TranslationIssueReason.allCases.map { reason in
            UIAction(title: reason.localizedTitle) { [weak self] _ in
                self?.flagCurrentPageIssue(reason)
            }
        }
        let flagIssueMenu = UIMenu(
            title: NSLocalizedString("TRANSLATION_FLAG_PAGE"),
            image: UIImage(systemName: "flag"),
            children: flagIssueActions
        )

        let downloadPackActions = ComicSourceLanguage.allCases.map { language in
            UIAction(title: language.displayName) { [weak self] _ in
                self?.downloadLanguagePack(for: language)
            }
        }
        let downloadPacksMenu = UIMenu(
            title: NSLocalizedString("TRANSLATION_DOWNLOAD_PACKS"),
            image: UIImage(systemName: "arrow.down.circle"),
            children: downloadPackActions
        )

        let actionsMenu = UIMenu(
            title: "",
            options: .displayInline,
            children: [chapterTranslationAction, retranslateAction, flagIssueMenu, downloadPacksMenu]
        )

        return [engineMenu, remoteModelMenu, localModelMenu, sourceLanguageMenu, actionsMenu]
    }

    func makeRemoteModelMenu(
        currentEngine: TranslationEngineMode,
        remoteModels: [RemoteLLMModelInfo]
    ) -> UIMenu {
        let currentRemoteModel = AppSettings.translation.remoteModel.get()
            .trimmingCharacters(in: .whitespacesAndNewlines)
        var actions: [UIAction] = []

        if remoteModels.isEmpty {
            if !currentRemoteModel.isEmpty {
                actions.append(
                    UIAction(
                        title: currentRemoteModel,
                        state: currentEngine == .remoteLLM ? .on : .off
                    ) { [weak self] _ in
                        self?.selectRemoteModel(currentRemoteModel)
                    }
                )
            }
            let hostLabel = RemoteLLMClient.endpointLabel(for: AppSettings.translation.remoteURL.get())
            actions.append(
                UIAction(
                    title: String(format: NSLocalizedString("TRANSLATION_REMOTE_OFFLINE_FORMAT"), hostLabel),
                    attributes: .disabled
                ) { _ in }
            )
        } else {
            if !currentRemoteModel.isEmpty,
               !remoteModels.contains(where: { $0.name == currentRemoteModel })
            {
                actions.append(
                    UIAction(
                        title: currentRemoteModel,
                        state: currentEngine == .remoteLLM ? .on : .off
                    ) { [weak self] _ in
                        self?.selectRemoteModel(currentRemoteModel)
                    }
                )
            }
            for model in remoteModels {
                actions.append(
                    UIAction(
                        title: model.name,
                        subtitle: model.subtitle,
                        state: (currentEngine == .remoteLLM && currentRemoteModel == model.name) ? .on : .off
                    ) { [weak self] _ in
                        self?.selectRemoteModel(model.name)
                    }
                )
            }
        }

        return UIMenu(
            title: NSLocalizedString("TRANSLATION_REMOTE_MODEL"),
            image: UIImage(systemName: "desktopcomputer"),
            children: actions
        )
    }

    func makeLocalModelMenu(currentEngine: TranslationEngineMode) -> UIMenu {
        let modelManager = LlamaCPPModelManager.shared
        modelManager.refreshStatesFromDisk()

        let currentLocalModel = AppSettings.translation.localModel.get()
        let modelStates = modelManager.states

        var downloadedEntries: [(LocalLLMModel, Int64)] = []
        let localModelActions: [UIMenuElement] = LocalLLMModel.allCases.map { model in
            let subtitle: String
            switch modelStates[model] ?? .notDownloaded {
                case let .downloaded(diskBytes):
                    downloadedEntries.append((model, diskBytes))
                    subtitle = String(
                        format: NSLocalizedString("TRANSLATION_LOCAL_MODEL_DOWNLOADED_SIZE_FORMAT"),
                        ByteCountFormatter.string(fromByteCount: diskBytes, countStyle: .file)
                    )
                case let .downloading(progress, _, _):
                    subtitle = String(
                        format: NSLocalizedString("TRANSLATION_LOCAL_MODEL_DOWNLOADING_FORMAT"),
                        Int((progress * 100).rounded())
                    )
                case .notDownloaded, .failed:
                    subtitle = NSLocalizedString("TRANSLATION_LOCAL_MODEL_NOT_DOWNLOADED")
            }
            return UIAction(
                title: model.displayName,
                subtitle: subtitle,
                state: (currentEngine == .localLLM && currentLocalModel == model) ? .on : .off
            ) { [weak self] _ in
                self?.selectLocalModel(model)
            }
        }

        var children: [UIMenuElement] = localModelActions

        if !downloadedEntries.isEmpty {
            var deleteChildren: [UIMenuElement] = downloadedEntries.map { model, diskBytes in
                UIAction(
                    title: model.displayName,
                    subtitle: ByteCountFormatter.string(fromByteCount: diskBytes, countStyle: .file),
                    image: UIImage(systemName: "trash"),
                    attributes: .destructive
                ) { [weak self] _ in
                    self?.confirmDeleteLocalModel(model, diskBytes: diskBytes)
                }
            }
            if downloadedEntries.count > 1 {
                let totalBytes = downloadedEntries.reduce(into: Int64(0)) { $0 += $1.1 }
                let deleteAllAction = UIAction(
                    title: NSLocalizedString("TRANSLATION_DELETE_ALL_MODELS"),
                    subtitle: ByteCountFormatter.string(fromByteCount: totalBytes, countStyle: .file),
                    image: UIImage(systemName: "trash"),
                    attributes: .destructive
                ) { [weak self] _ in
                    self?.confirmDeleteAllLocalModels(totalBytes: totalBytes)
                }
                deleteChildren.append(
                    UIMenu(title: "", options: .displayInline, children: [deleteAllAction])
                )
            }
            let deleteSubmenu = UIMenu(
                title: NSLocalizedString("TRANSLATION_DELETE_MODELS"),
                image: UIImage(systemName: "trash"),
                options: .destructive,
                children: deleteChildren
            )
            children.append(
                UIMenu(title: "", options: .displayInline, children: [deleteSubmenu])
            )
        }

        return UIMenu(
            title: NSLocalizedString("TRANSLATION_LOCAL_MODEL"),
            image: UIImage(systemName: "cpu"),
            children: children
        )
    }

    func confirmDeleteLocalModel(_ model: LocalLLMModel, diskBytes: Int64) {
        guard let owner else { return }
        let sizeText = ByteCountFormatter.string(fromByteCount: diskBytes, countStyle: .file)
        let alert = UIAlertController(
            title: String(format: NSLocalizedString("TRANSLATION_DELETE_MODEL_TITLE_FORMAT"), model.displayName),
            message: String(format: NSLocalizedString("TRANSLATION_DELETE_MODEL_MESSAGE_FORMAT"), sizeText),
            preferredStyle: .alert
        )
        alert.addAction(UIAlertAction(title: NSLocalizedString("CANCEL"), style: .cancel))
        alert.addAction(UIAlertAction(title: NSLocalizedString("DELETE"), style: .destructive) { [weak self] _ in
            guard let self else { return }
            LlamaCPPModelManager.shared.delete(model)
            if case let .downloadingLocalModel(activeModel) = self.currentBannerKind, activeModel == model {
                self.dismissBanner()
            }
            self.updateBarButtonAppearance()
        })
        owner.present(alert, animated: true)
    }

    func confirmDeleteAllLocalModels(totalBytes: Int64) {
        guard let owner else { return }
        let sizeText = ByteCountFormatter.string(fromByteCount: totalBytes, countStyle: .file)
        let alert = UIAlertController(
            title: NSLocalizedString("TRANSLATION_DELETE_ALL_MODELS_TITLE"),
            message: String(format: NSLocalizedString("TRANSLATION_DELETE_ALL_MODELS_MESSAGE_FORMAT"), sizeText),
            preferredStyle: .alert
        )
        alert.addAction(UIAlertAction(title: NSLocalizedString("CANCEL"), style: .cancel))
        alert.addAction(UIAlertAction(title: NSLocalizedString("DELETE"), style: .destructive) { [weak self] _ in
            guard let self else { return }
            LlamaCPPModelManager.shared.deleteAll()
            if case .downloadingLocalModel = self.currentBannerKind {
                self.dismissBanner()
            }
            self.updateBarButtonAppearance()
        })
        owner.present(alert, animated: true)
    }

    func registerCurrentChapterMetadata() {
        guard let owner else { return }
        let chapterKey = owner.currentChapterIdentifier
        let metadata = TranslationChapterMetadata(
            sourceId: owner.manga.sourceKey,
            mangaId: owner.manga.key,
            mangaTitle: owner.manga.title,
            chapterId: owner.chapter.key,
            chapterTitle: owner.chapter.title,
            chapterNumber: owner.chapter.chapterNumber,
            chapterLanguage: owner.currentChapterLanguage,
            chapterURL: owner.chapter.url?.absoluteString
        )
        Task {
            await TranslationTelemetryLogger.shared.registerChapterMetadata(metadata, forChapterKey: chapterKey)
            await ComicTranslationService.shared.registerSeriesMetadata(
                forChapterKey: chapterKey,
                mangaIdentifier: owner.manga.key,
                mangaTitle: owner.manga.title,
                mangaGenres: owner.manga.tags ?? []
            )
        }
    }

    func currentPageIdentifierForTelemetry() -> (pageIndex: Int?, pageIdentifier: String?) {
        let zeroBased = currentPageNumber - 1
        guard zeroBased >= 0, zeroBased < currentChapterPages.count else {
            return (currentPageNumber > 0 ? zeroBased : nil, nil)
        }
        let page = currentChapterPages[zeroBased]
        return (page.index, page.comicTranslationIdentifier())
    }

    func flagCurrentPageIssue(_ reason: TranslationIssueReason) {
        guard let chapterKey = owner?.currentChapterIdentifier else { return }
        registerCurrentChapterMetadata()
        let (pageIndex, pageIdentifier) = currentPageIdentifierForTelemetry()
        let engineSignature = AppSettings.translation.activeEngineSignature
        Task {
            await TranslationTelemetryLogger.shared.recordFlagIssue(
                chapterKey: chapterKey,
                pageIdentifier: pageIdentifier,
                pageIndex: pageIndex,
                engineId: engineSignature,
                reason: reason
            )
        }
    }

    func retranslateCurrentPage() {
        if let chapterKey = owner?.currentChapterIdentifier {
            registerCurrentChapterMetadata()
            let (pageIndex, pageIdentifier) = currentPageIdentifierForTelemetry()
            let engineSignature = AppSettings.translation.activeEngineSignature
            Task {
                await TranslationTelemetryLogger.shared.recordRetranslatePage(
                    chapterKey: chapterKey,
                    pageIdentifier: pageIdentifier,
                    pageIndex: pageIndex,
                    engineId: engineSignature
                )
            }
        }
        ensureActiveForMenuAction()
        updateBarButtonAppearance()
        (owner?.reader as? ReaderTranslationReader)?.refreshComicTranslation(force: true)
    }

    func selectEngine(_ mode: TranslationEngineMode) {
        let chapterKey = owner?.currentChapterIdentifier
        let previousSignature = lastEngineSignature
        let pageIndex = currentPageIdentifierForTelemetry().pageIndex
        AppSettings.translation.engine.set(mode)
        lastEngineSignature = AppSettings.translation.activeEngineSignature
        let newSignature = lastEngineSignature
        if let chapterKey {
            registerCurrentChapterMetadata()
            Task {
                await TranslationTelemetryLogger.shared.recordEngineSwitch(
                    chapterKey: chapterKey,
                    pageIndex: pageIndex,
                    from: previousSignature,
                    to: newSignature
                )
            }
        }
        Task { @MainActor [weak self] in
            guard let self else { return }
            await ComicTranslationService.shared.clearChapterHistory(for: chapterKey)
            self.ensureActiveForMenuAction()
            self.updateBarButtonAppearance()
            (self.owner?.reader as? ReaderTranslationReader)?.refreshComicTranslation(force: false)
            self.restartChapterTranslationIfEnabled(forceRestart: true)
        }
    }

    func selectLocalModel(_ model: LocalLLMModel) {
        let chapterKey = owner?.currentChapterIdentifier
        let previousSignature = lastEngineSignature
        let pageIndex = currentPageIdentifierForTelemetry().pageIndex
        AppSettings.translation.localModel.set(model)
        AppSettings.translation.engine.set(.localLLM)
        lastEngineSignature = AppSettings.translation.activeEngineSignature
        let newSignature = lastEngineSignature
        if let chapterKey {
            registerCurrentChapterMetadata()
            Task {
                await TranslationTelemetryLogger.shared.recordEngineSwitch(
                    chapterKey: chapterKey,
                    pageIndex: pageIndex,
                    from: previousSignature,
                    to: newSignature
                )
            }
        }
        if case .downloading = LlamaCPPModelManager.shared.states[model] {
            showBanner(kind: .downloadingLocalModel(model))
        }
        Task { @MainActor [weak self] in
            guard let self else { return }
            await ComicTranslationService.shared.clearChapterHistory(for: chapterKey)
            self.ensureActiveForMenuAction()
            self.updateBarButtonAppearance()
            (self.owner?.reader as? ReaderTranslationReader)?.refreshComicTranslation(force: false)
            self.restartChapterTranslationIfEnabled(forceRestart: true)
        }
    }

    func selectRemoteModel(_ modelName: String) {
        let chapterKey = owner?.currentChapterIdentifier
        let previousSignature = lastEngineSignature
        let pageIndex = currentPageIdentifierForTelemetry().pageIndex
        AppSettings.translation.remoteModel.set(modelName)
        AppSettings.translation.engine.set(.remoteLLM)
        lastEngineSignature = AppSettings.translation.activeEngineSignature
        let newSignature = lastEngineSignature
        if let chapterKey {
            registerCurrentChapterMetadata()
            Task {
                await TranslationTelemetryLogger.shared.recordEngineSwitch(
                    chapterKey: chapterKey,
                    pageIndex: pageIndex,
                    from: previousSignature,
                    to: newSignature
                )
            }
        }
        Task { @MainActor [weak self] in
            guard let self else { return }
            await ComicTranslationService.shared.clearChapterHistory(for: chapterKey)
            self.ensureActiveForMenuAction()
            self.updateBarButtonAppearance()
            (self.owner?.reader as? ReaderTranslationReader)?.refreshComicTranslation(force: false)
            self.restartChapterTranslationIfEnabled(forceRestart: true)
        }
    }

    func selectSourceLanguageOverride(_ language: ComicSourceLanguage?) {
        let chapterKey = owner?.currentChapterIdentifier
        let pageIndex = currentPageIdentifierForTelemetry().pageIndex
        let engineSignature = AppSettings.translation.activeEngineSignature
        if let chapterKey {
            registerCurrentChapterMetadata()
            Task {
                await TranslationTelemetryLogger.shared.recordLanguageOverride(
                    chapterKey: chapterKey,
                    pageIndex: pageIndex,
                    language: language,
                    engineId: engineSignature
                )
            }
        }
        Task { @MainActor [weak self] in
            guard let self else { return }
            if let language {
                await ComicChapterLanguageLock.shared.setUserOverride(language, for: chapterKey)
            } else {
                await ComicChapterLanguageLock.shared.clear(chapterKey: chapterKey)
            }
            await ComicTranslationService.shared.clearChapterHistory(for: chapterKey)
            self.ensureActiveForMenuAction()
            self.updateBarButtonAppearance()
            (self.owner?.reader as? ReaderTranslationReader)?.refreshComicTranslation(force: true)
            self.restartChapterTranslationIfEnabled(forceRestart: true)
        }
    }
}

@available(iOS 18.0, *)
private extension ReaderTranslationCoordinator {
    func makeBannerView(for kind: BannerKind) -> BannerControl {
        let banner = BannerControl()
        banner.translatesAutoresizingMaskIntoConstraints = false
        banner.layer.shadowColor = UIColor.black.cgColor
        banner.layer.shadowOpacity = 0.16
        banner.layer.shadowRadius = 10
        banner.layer.shadowOffset = CGSize(width: 0, height: 4)

        let cornerRadius: CGFloat = switch kind {
            case .translating, .translatingChapter, .downloadingLocalModel: 15
            case .needsLanguagePack, .needsLocalModel: 16
            case .error: 18
        }

        let blurView = UIVisualEffectView(effect: UIBlurEffect(style: .systemChromeMaterial))
        blurView.isUserInteractionEnabled = false
        blurView.translatesAutoresizingMaskIntoConstraints = false
        blurView.layer.cornerRadius = cornerRadius
        blurView.layer.cornerCurve = .continuous
        blurView.clipsToBounds = true
        blurView.layer.borderColor = UIColor.separator.withAlphaComponent(0.35).cgColor
        blurView.layer.borderWidth = 0.5
        banner.addSubview(blurView)

        let stackView = UIStackView()
        stackView.axis = .horizontal
        stackView.alignment = .center
        stackView.spacing = 10
        stackView.isLayoutMarginsRelativeArrangement = true
        stackView.translatesAutoresizingMaskIntoConstraints = false
        banner.addSubview(stackView)

        NSLayoutConstraint.activate([
            blurView.topAnchor.constraint(equalTo: banner.topAnchor),
            blurView.leadingAnchor.constraint(equalTo: banner.leadingAnchor),
            blurView.trailingAnchor.constraint(equalTo: banner.trailingAnchor),
            blurView.bottomAnchor.constraint(equalTo: banner.bottomAnchor),

            stackView.topAnchor.constraint(equalTo: banner.topAnchor),
            stackView.leadingAnchor.constraint(equalTo: banner.leadingAnchor),
            stackView.trailingAnchor.constraint(equalTo: banner.trailingAnchor),
            stackView.bottomAnchor.constraint(equalTo: banner.bottomAnchor)
        ])

        switch kind {
            case .translating:
                chapterProgressLabel = configureSpinnerCapsule(
                    banner: banner,
                    blurView: blurView,
                    stackView: stackView,
                    text: "\(NSLocalizedString("TRANSLATION_TRANSLATING"))…"
                )

            case let .translatingChapter(completed, total):
                let progressText = String(
                    format: NSLocalizedString("TRANSLATION_CHAPTER_PROGRESS_FORMAT"),
                    Int32(clamping: completed),
                    Int32(clamping: total)
                )
                chapterProgressLabel = configureSpinnerCapsule(
                    banner: banner,
                    blurView: blurView,
                    stackView: stackView,
                    text: progressText
                )

            case let .downloadingLocalModel(model):
                banner.capsuleBlurView = blurView
                stackView.layoutMargins = UIEdgeInsets(top: 6, left: 12, bottom: 6, right: 8)
                stackView.spacing = 6

                let spinner = UIActivityIndicatorView(style: .medium)
                spinner.color = .label
                spinner.transform = CGAffineTransform(scaleX: 0.75, y: 0.75)
                spinner.setContentHuggingPriority(.required, for: .horizontal)
                spinner.setContentCompressionResistancePriority(.required, for: .horizontal)
                spinner.startAnimating()

                let messageLabel = UILabel()
                messageLabel.text = String(
                    format: NSLocalizedString("TRANSLATION_LOCAL_MODEL_DOWNLOADING_BANNER_FORMAT"),
                    model.displayName
                )
                messageLabel.font = .systemFont(ofSize: 12, weight: .semibold)
                messageLabel.textColor = .label
                messageLabel.setContentCompressionResistancePriority(.defaultLow, for: .horizontal)

                let closeButton = makeCloseButton { [weak self] in
                    self?.dismissBanner()
                }
                stackView.addArrangedSubview(spinner)
                stackView.addArrangedSubview(messageLabel)
                stackView.addArrangedSubview(closeButton)

            case let .needsLanguagePack(language):
                configureDownloadPrompt(
                    stackView: stackView,
                    message: String(
                        format: NSLocalizedString("TRANSLATION_PACK_REQUIRED_BANNER_FORMAT"),
                        language.displayName
                    )
                ) { [weak self] in
                    self?.downloadLanguagePack(for: language)
                }

            case let .needsLocalModel(model):
                configureDownloadPrompt(
                    stackView: stackView,
                    message: String(
                        format: NSLocalizedString("TRANSLATION_LOCAL_MODEL_REQUIRED_BANNER_FORMAT"),
                        model.displayName
                    )
                ) { [weak self] in
                    self?.downloadLocalModel(model)
                }

            case let .error(message):
                stackView.layoutMargins = UIEdgeInsets(top: 9, left: 14, bottom: 9, right: 14)
                stackView.spacing = 8

                let iconView = UIImageView(image: UIImage(systemName: "exclamationmark.triangle.fill"))
                iconView.tintColor = .systemOrange
                iconView.contentMode = .scaleAspectFit
                iconView.setContentHuggingPriority(.required, for: .horizontal)
                iconView.setContentCompressionResistancePriority(.required, for: .horizontal)

                let messageLabel = UILabel()
                messageLabel.text = message
                messageLabel.font = .systemFont(ofSize: 13, weight: .medium)
                messageLabel.textColor = .label
                messageLabel.numberOfLines = 2
                messageLabel.setContentCompressionResistancePriority(.defaultLow, for: .horizontal)

                stackView.addArrangedSubview(iconView)
                stackView.addArrangedSubview(messageLabel)
                banner.addTarget(self, action: #selector(handleErrorBannerTap), for: .touchUpInside)
        }

        return banner
    }

    @discardableResult
    func configureSpinnerCapsule(
        banner: BannerControl,
        blurView: UIVisualEffectView,
        stackView: UIStackView,
        text: String
    ) -> UILabel {
        banner.isUserInteractionEnabled = false
        banner.capsuleBlurView = blurView
        stackView.isUserInteractionEnabled = false
        stackView.layoutMargins = UIEdgeInsets(top: 5, left: 10, bottom: 5, right: 12)
        stackView.spacing = 4

        let spinner = UIActivityIndicatorView(style: .medium)
        spinner.color = .label
        spinner.transform = CGAffineTransform(scaleX: 0.75, y: 0.75)
        spinner.isUserInteractionEnabled = false
        spinner.setContentHuggingPriority(.required, for: .horizontal)
        spinner.setContentCompressionResistancePriority(.required, for: .horizontal)
        spinner.startAnimating()

        let messageLabel = UILabel()
        messageLabel.text = text
        messageLabel.font = .systemFont(ofSize: 12, weight: .semibold)
        messageLabel.textColor = .label
        messageLabel.isUserInteractionEnabled = false
        messageLabel.setContentCompressionResistancePriority(.required, for: .horizontal)

        stackView.addArrangedSubview(spinner)
        stackView.addArrangedSubview(messageLabel)
        return messageLabel
    }

    func configureDownloadPrompt(
        stackView: UIStackView,
        message: String,
        onDownload: @escaping () -> Void
    ) {
        stackView.layoutMargins = UIEdgeInsets(top: 10, left: 14, bottom: 10, right: 10)

        let iconView = UIImageView(image: UIImage(systemName: "arrow.down.circle.fill"))
        iconView.tintColor = owner?.view.tintColor ?? .systemBlue
        iconView.contentMode = .scaleAspectFit
        iconView.setContentHuggingPriority(.required, for: .horizontal)
        iconView.setContentCompressionResistancePriority(.required, for: .horizontal)

        let messageLabel = UILabel()
        messageLabel.text = message
        messageLabel.font = .systemFont(ofSize: 13, weight: .medium)
        messageLabel.textColor = .label
        messageLabel.numberOfLines = 2
        messageLabel.setContentCompressionResistancePriority(.defaultLow, for: .horizontal)

        var downloadConfig = UIButton.Configuration.filled()
        downloadConfig.cornerStyle = .capsule
        downloadConfig.buttonSize = .small
        downloadConfig.title = NSLocalizedString("TRANSLATION_DOWNLOAD_BUTTON")
        let downloadButton = UIButton(
            configuration: downloadConfig,
            primaryAction: UIAction { _ in
                onDownload()
            }
        )
        downloadButton.setContentHuggingPriority(.required, for: .horizontal)
        downloadButton.setContentCompressionResistancePriority(.required, for: .horizontal)

        let closeButton = makeCloseButton { [weak self] in
            self?.dismissBanner()
        }

        stackView.addArrangedSubview(iconView)
        stackView.addArrangedSubview(messageLabel)
        stackView.addArrangedSubview(downloadButton)
        stackView.addArrangedSubview(closeButton)
    }

    func makeCloseButton(onClose: @escaping () -> Void) -> UIButton {
        let closeImage = UIImage(
            systemName: "xmark",
            withConfiguration: UIImage.SymbolConfiguration(pointSize: 12, weight: .semibold)
        )
        var closeConfig = UIButton.Configuration.plain()
        closeConfig.image = closeImage
        closeConfig.baseForegroundColor = .secondaryLabel
        closeConfig.contentInsets = NSDirectionalEdgeInsets(top: 6, leading: 6, bottom: 6, trailing: 6)
        let closeButton = UIButton(
            configuration: closeConfig,
            primaryAction: UIAction { _ in
                onClose()
            }
        )
        closeButton.accessibilityLabel = NSLocalizedString("CANCEL")
        closeButton.setContentHuggingPriority(.required, for: .horizontal)
        closeButton.setContentCompressionResistancePriority(.required, for: .horizontal)
        return closeButton
    }

    @objc func handleErrorBannerTap() {
        dismissBanner()
    }

    func scheduleBannerAutoDismiss() {
        bannerDismissTask?.cancel()
        bannerDismissTask = Task { @MainActor [weak self] in
            try? await Task.sleep(nanoseconds: 4_000_000_000)
            guard !Task.isCancelled else { return }
            self?.dismissBanner()
        }
    }

    func dismissBanner(animated: Bool = true) {
        bannerDismissTask?.cancel()
        bannerDismissTask = nil
        currentBannerKind = nil
        chapterProgressLabel = nil

        guard let oldBanner = bannerView else { return }
        bannerView = nil

        guard animated else {
            oldBanner.removeFromSuperview()
            return
        }

        UIView.animate(
            withDuration: 0.16,
            delay: 0,
            options: [.beginFromCurrentState, .curveEaseIn]
        ) {
            oldBanner.alpha = 0
            oldBanner.transform = CGAffineTransform(translationX: 0, y: -6)
        } completion: { _ in
            oldBanner.removeFromSuperview()
        }
    }
}
