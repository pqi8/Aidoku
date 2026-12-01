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
    private enum BannerKind: Equatable {
        case translating
        case needsLanguagePack(ComicSourceLanguage)
        case error(String)
    }

    private final class BannerControl: UIControl {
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
    private var lastEngineMode = AppSettings.translation.engine.get()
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

    private var bannerView: BannerControl?
    private var currentBannerKind: BannerKind?
    private var bannerDismissTask: Task<Void, Never>?
    private var languagePackDownloadTask: Task<Void, Never>?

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
    }

    func configureReader() {
        let active = isActiveForCurrentChapter
        lastActiveState = active
        lastEngineMode = AppSettings.translation.engine.get()
        updateBarButtonAppearance()

        if !active {
            dismissBanner()
        } else if !AppSettings.translation.showStatusIndicator.get(), currentBannerKind == .translating {
            dismissBanner()
        }

        guard let reader = owner?.reader as? ReaderTranslationReader else { return }
        reader.setComicTranslationStateHandler { [weak self] state in
            self?.handlePageTranslationState(state)
        }
        reader.setComicTranslationActive(active)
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
            dismissBanner()
        }

        (owner?.reader as? ReaderTranslationReader)?.setComicTranslationActive(targetActive)
    }

    func handleSettingsChanged() {
        let active = isActiveForCurrentChapter
        let engine = AppSettings.translation.engine.get()
        let engineChanged = engine != lastEngineMode
        let activeChanged = lastActiveState != active

        lastEngineMode = engine
        lastActiveState = active
        updateBarButtonAppearance()

        if !active {
            dismissBanner()
        } else if !AppSettings.translation.showStatusIndicator.get(), currentBannerKind == .translating {
            dismissBanner()
        }

        guard let reader = owner?.reader as? ReaderTranslationReader else { return }
        reader.reapplyComicTranslationAppearance()
        reader.setComicTranslationActive(active)
        if active && (engineChanged || activeChanged) {
            reader.refreshComicTranslation(force: false)
        }
    }

    func handleCacheCleared() {
        guard let reader = owner?.reader as? ReaderTranslationReader else { return }
        if !isActiveForCurrentChapter {
            reader.setComicTranslationActive(false)
        }
        reader.refreshComicTranslation(force: false)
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
            } catch is CancellationError {
                // Ignore user or lifecycle cancellation.
            } catch {
                guard !Task.isCancelled else { return }
                self.showBanner(kind: .error(error.localizedDescription))
            }
        }
        #endif
    }

    private func retranslateCurrentPage() {
        if !isActiveForCurrentChapter {
            toggleTranslation()
        }
        (owner?.reader as? ReaderTranslationReader)?.refreshComicTranslation(force: true)
    }

    private func selectEngine(_ mode: TranslationEngineMode) {
        AppSettings.translation.engine.set(mode)
        lastEngineMode = mode
        updateBarButtonAppearance()
        (owner?.reader as? ReaderTranslationReader)?.refreshComicTranslation(force: false)
    }

    private func updateBarButtonAppearance() {
        barButtonItem.tintColor = isActiveForCurrentChapter
            ? (owner?.view.tintColor ?? .systemBlue)
            : .label
        barButtonItem.menu = buildMenu()
    }

    private func buildMenu() -> UIMenu {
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

        let retranslateAction = UIAction(
            title: NSLocalizedString("TRANSLATION_RETRANSLATE_PAGE"),
            image: UIImage(systemName: "arrow.clockwise")
        ) { [weak self] _ in
            self?.retranslateCurrentPage()
        }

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
            children: [retranslateAction, downloadPacksMenu]
        )

        return UIMenu(title: "", children: [engineMenu, actionsMenu])
    }

    private func handlePageTranslationState(_ state: PageTranslationState) {
        switch state {
            case .translating:
                guard isActiveForCurrentChapter else { return }
                guard AppSettings.translation.showStatusIndicator.get() else {
                    if currentBannerKind == .translating {
                        dismissBanner()
                    }
                    return
                }
                guard currentBannerKind == nil || currentBannerKind == .translating else { return }
                showBanner(kind: .translating)
            case let .needsLanguagePack(language):
                guard isActiveForCurrentChapter else { return }
                showBanner(kind: .needsLanguagePack(language))
            case let .failed(message):
                guard isActiveForCurrentChapter else { return }
                showBanner(kind: .error(message))
            case .translated, .idle:
                if let currentBannerKind {
                    switch currentBannerKind {
                        case .translating, .needsLanguagePack:
                            dismissBanner()
                        case .error:
                            break
                    }
                }
        }
    }

    private func showBanner(kind: BannerKind) {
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

        if case .needsLanguagePack = kind {
            let preferredWidth = banner.widthAnchor.constraint(equalToConstant: 480)
            preferredWidth.priority = .defaultHigh
            constraints.append(preferredWidth)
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

    private func makeBannerView(for kind: BannerKind) -> BannerControl {
        let banner = BannerControl()
        banner.translatesAutoresizingMaskIntoConstraints = false
        banner.layer.shadowColor = UIColor.black.cgColor
        banner.layer.shadowOpacity = 0.16
        banner.layer.shadowRadius = 10
        banner.layer.shadowOffset = CGSize(width: 0, height: 4)

        let cornerRadius: CGFloat = switch kind {
            case .translating: 15
            case .needsLanguagePack: 16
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
                messageLabel.text = "\(NSLocalizedString("TRANSLATION_TRANSLATING"))…"
                messageLabel.font = .systemFont(ofSize: 12, weight: .semibold)
                messageLabel.textColor = .label
                messageLabel.isUserInteractionEnabled = false
                messageLabel.setContentCompressionResistancePriority(.required, for: .horizontal)

                stackView.addArrangedSubview(spinner)
                stackView.addArrangedSubview(messageLabel)

            case let .needsLanguagePack(language):
                stackView.layoutMargins = UIEdgeInsets(top: 10, left: 14, bottom: 10, right: 10)

                let iconView = UIImageView(image: UIImage(systemName: "arrow.down.circle.fill"))
                iconView.tintColor = owner?.view.tintColor ?? .systemBlue
                iconView.contentMode = .scaleAspectFit
                iconView.setContentHuggingPriority(.required, for: .horizontal)
                iconView.setContentCompressionResistancePriority(.required, for: .horizontal)

                let messageLabel = UILabel()
                messageLabel.text = String(
                    format: NSLocalizedString("TRANSLATION_PACK_REQUIRED_BANNER_FORMAT"),
                    language.displayName
                )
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
                    primaryAction: UIAction { [weak self] _ in
                        self?.downloadLanguagePack(for: language)
                    }
                )
                downloadButton.setContentHuggingPriority(.required, for: .horizontal)
                downloadButton.setContentCompressionResistancePriority(.required, for: .horizontal)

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
                    primaryAction: UIAction { [weak self] _ in
                        self?.dismissBanner()
                    }
                )
                closeButton.accessibilityLabel = NSLocalizedString("CANCEL")
                closeButton.setContentHuggingPriority(.required, for: .horizontal)
                closeButton.setContentCompressionResistancePriority(.required, for: .horizontal)

                stackView.addArrangedSubview(iconView)
                stackView.addArrangedSubview(messageLabel)
                stackView.addArrangedSubview(downloadButton)
                stackView.addArrangedSubview(closeButton)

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

    @objc private func handleErrorBannerTap() {
        dismissBanner()
    }

    private func scheduleBannerAutoDismiss() {
        bannerDismissTask?.cancel()
        bannerDismissTask = Task { @MainActor [weak self] in
            try? await Task.sleep(nanoseconds: 4_000_000_000)
            guard !Task.isCancelled else { return }
            self?.dismissBanner()
        }
    }

    private func dismissBanner(animated: Bool = true) {
        bannerDismissTask?.cancel()
        bannerDismissTask = nil
        currentBannerKind = nil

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
