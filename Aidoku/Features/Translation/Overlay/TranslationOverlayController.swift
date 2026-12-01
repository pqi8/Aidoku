//
//  TranslationOverlayController.swift
//  Aidoku
//
//  Created by Aidoku Contributors on 11/30/26.
//

import UIKit

final class TranslationOverlayContainerView: UIView {
    override init(frame: CGRect) {
        super.init(frame: frame)
        isUserInteractionEnabled = false
        backgroundColor = .clear
    }

    required init?(coder: NSCoder) {
        fatalError("init(coder:) has not been implemented")
    }

    override func hitTest(_ point: CGPoint, with event: UIEvent?) -> UIView? {
        nil
    }
}

final class TranslationOverlayController {
    weak var containerView: UIView?

    private var bubbles: [TranslatedBubble] = []
    private var imageSize: CGSize = .zero
    private var contentMode: UIView.ContentMode = .scaleAspectFit
    private(set) var isVisible = true
    private(set) var isTranslating = false
    private var lastBounds: CGRect = .zero

    private var bubbleViews: [TranslationBubbleView] = []
    private var pendingFadeIn = false
    private var statusBadgeView: TranslationStatusBadgeView?

    func render(bubbles: [TranslatedBubble], imageSize: CGSize, contentMode: UIView.ContentMode) {
        self.bubbles = bubbles
        self.imageSize = imageSize
        self.contentMode = contentMode
        pendingFadeIn = !bubbles.isEmpty
        layoutOverlaysIfNeeded(force: true)
    }

    func layoutOverlaysIfNeeded(force: Bool = false) {
        guard let containerView, containerView.bounds.width > 0, containerView.bounds.height > 0 else {
            return
        }

        layoutStatusBadge(in: containerView)

        guard force || containerView.bounds.size != lastBounds.size else {
            return
        }
        lastBounds = containerView.bounds

        guard !bubbles.isEmpty, imageSize.width > 0, imageSize.height > 0 else {
            removeBubbleViews()
            return
        }

        let imageRect = ComicTranslationGeometry.imageDisplayRect(
            in: containerView.bounds,
            imageSize: imageSize,
            contentMode: contentMode
        )
        guard imageRect.width > 0, imageRect.height > 0 else {
            removeBubbleViews()
            return
        }

        let padding = CGFloat(AppSettings.translation.overlayPadding.get())
        let fontScale = CGFloat(AppSettings.translation.fontScale.get())
        let opacity = AppSettings.translation.overlayOpacity.get()

        var items: [(bubble: TranslatedBubble, frame: CGRect)] = []
        items.reserveCapacity(bubbles.count)

        for bubble in bubbles {
            guard !bubble.translatedText.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
                continue
            }
            let baseRect = ComicTranslationGeometry.viewRect(
                from: bubble.normalizedRect,
                in: containerView.bounds,
                imageSize: imageSize,
                contentMode: contentMode
            )
            guard baseRect.width > 1, baseRect.height > 1 else { continue }

            let frame = ComicTranslationGeometry.expandedBubbleFrame(
                baseRect: baseRect,
                padding: padding,
                textLength: bubble.translatedText.count,
                in: imageRect
            )
            guard frame.width > 4, frame.height > 4 else { continue }

            items.append((bubble, frame))
        }

        syncBubbleViewCount(to: items.count, in: containerView)

        for (index, item) in items.enumerated() {
            let view = bubbleViews[index]
            view.frame = item.frame
            view.configure(with: item.bubble, fontScale: fontScale, opacity: opacity)
        }

        if let statusBadgeView {
            containerView.bringSubviewToFront(statusBadgeView)
        }

        let targetAlpha: CGFloat = isVisible ? 1 : 0
        if pendingFadeIn {
            pendingFadeIn = false
            if isVisible {
                for view in bubbleViews {
                    view.alpha = 0
                }
                UIView.animate(
                    withDuration: 0.18,
                    delay: 0,
                    options: [.beginFromCurrentState, .allowUserInteraction]
                ) {
                    for view in self.bubbleViews {
                        view.alpha = 1
                    }
                }
            } else {
                for view in bubbleViews {
                    view.alpha = 0
                }
            }
        } else {
            for view in bubbleViews {
                view.alpha = targetAlpha
            }
        }
    }

    func applyAppearanceSettings() {
        pendingFadeIn = false
        updateStatusBadge()
        layoutOverlaysIfNeeded(force: true)
    }

    func setVisible(_ visible: Bool, animated: Bool = true) {
        isVisible = visible
        let targetAlpha: CGFloat = visible ? 1 : 0
        if animated {
            UIView.animate(
                withDuration: 0.18,
                delay: 0,
                options: [.beginFromCurrentState, .allowUserInteraction]
            ) {
                for view in self.bubbleViews {
                    view.alpha = targetAlpha
                }
            }
        } else {
            for view in bubbleViews {
                view.alpha = targetAlpha
            }
        }
    }

    func setTranslating(_ translating: Bool) {
        isTranslating = translating
        updateStatusBadge()
    }

    func clear() {
        removeBubbleViews()
        statusBadgeView?.removeFromSuperview()
        statusBadgeView = nil
        bubbles = []
        imageSize = .zero
        contentMode = .scaleAspectFit
        isVisible = true
        isTranslating = false
        lastBounds = .zero
        pendingFadeIn = false
    }

    private func syncBubbleViewCount(to count: Int, in containerView: UIView) {
        while bubbleViews.count > count {
            bubbleViews.popLast()?.removeFromSuperview()
        }
        while bubbleViews.count < count {
            let view = TranslationBubbleView()
            containerView.addSubview(view)
            bubbleViews.append(view)
        }
    }

    private func removeBubbleViews() {
        for view in bubbleViews {
            view.removeFromSuperview()
        }
        bubbleViews.removeAll()
    }

    private func updateStatusBadge() {
        let shouldShow = isTranslating && AppSettings.translation.showStatusIndicator.get()
        guard shouldShow, let containerView else {
            statusBadgeView?.removeFromSuperview()
            statusBadgeView = nil
            return
        }

        let badge = statusBadgeView ?? {
            let view = TranslationStatusBadgeView()
            containerView.addSubview(view)
            statusBadgeView = view
            return view
        }()

        containerView.bringSubviewToFront(badge)
        badge.startAnimating()
        layoutStatusBadge(in: containerView)
    }

    private func layoutStatusBadge(in containerView: UIView) {
        guard let statusBadgeView, containerView.bounds.width > 0 else { return }
        let badgeSize = statusBadgeView.intrinsicContentSize
        let originX = max(10, containerView.bounds.width - badgeSize.width - 10)
        statusBadgeView.frame = CGRect(x: originX, y: 10, width: badgeSize.width, height: badgeSize.height)
        statusBadgeView.layer.cornerRadius = badgeSize.height * 0.5
    }
}

private final class TranslationStatusBadgeView: UIView {
    private let spinner: UIActivityIndicatorView = {
        let indicator = UIActivityIndicatorView(style: .medium)
        indicator.color = .white
        indicator.transform = CGAffineTransform(scaleX: 0.7, y: 0.7)
        indicator.isUserInteractionEnabled = false
        return indicator
    }()

    private let titleLabel: UILabel = {
        let label = UILabel()
        label.text = NSLocalizedString("TRANSLATION_TRANSLATING")
        label.font = .systemFont(ofSize: 11, weight: .semibold)
        label.textColor = .white
        label.isUserInteractionEnabled = false
        return label
    }()

    private let horizontalPadding: CGFloat = 10
    private let verticalPadding: CGFloat = 5
    private let spacing: CGFloat = 5
    private let spinnerDimension: CGFloat = 14

    override init(frame: CGRect) {
        super.init(frame: frame)
        isUserInteractionEnabled = false
        backgroundColor = UIColor.black.withAlphaComponent(0.72)
        layer.cornerCurve = .continuous
        layer.borderColor = UIColor.white.withAlphaComponent(0.16).cgColor
        layer.borderWidth = 0.5
        addSubview(spinner)
        addSubview(titleLabel)
    }

    required init?(coder: NSCoder) {
        fatalError("init(coder:) has not been implemented")
    }

    func startAnimating() {
        if !spinner.isAnimating {
            spinner.startAnimating()
        }
    }

    override var intrinsicContentSize: CGSize {
        let labelSize = titleLabel.sizeThatFits(CGSize(width: CGFloat.greatestFiniteMagnitude, height: spinnerDimension))
        let width = horizontalPadding * 2 + spinnerDimension + spacing + ceil(labelSize.width)
        let height = verticalPadding * 2 + max(spinnerDimension, ceil(labelSize.height))
        return CGSize(width: width, height: height)
    }

    override func layoutSubviews() {
        super.layoutSubviews()
        let contentHeight = max(0, bounds.height - verticalPadding * 2)
        spinner.frame = CGRect(
            x: horizontalPadding,
            y: verticalPadding + (contentHeight - spinnerDimension) * 0.5,
            width: spinnerDimension,
            height: spinnerDimension
        )
        let labelX = horizontalPadding + spinnerDimension + spacing
        let labelWidth = max(0, bounds.width - labelX - horizontalPadding)
        titleLabel.frame = CGRect(
            x: labelX,
            y: verticalPadding,
            width: labelWidth,
            height: contentHeight
        )
    }
}
