//
//  TranslationBubbleView.swift
//  Aidoku
//
//  Created by Aidoku Contributors on 11/30/26.
//

import UIKit

final class TranslationBubbleView: UIView {
    private let textLabel: UILabel = {
        let label = UILabel()
        label.numberOfLines = 0
        label.textAlignment = .center
        label.lineBreakMode = .byWordWrapping
        label.adjustsFontSizeToFitWidth = true
        label.minimumScaleFactor = 0.7
        label.isUserInteractionEnabled = false
        return label
    }()

    private var bubble: TranslatedBubble?
    private var fontScale: CGFloat = 1
    private var opacity: Double = 0.96
    private var lastLayoutSize: CGSize = .zero
    private var needsFontUpdate = false

    override init(frame: CGRect) {
        super.init(frame: frame)
        isUserInteractionEnabled = false
        layer.cornerCurve = .continuous
        addSubview(textLabel)
    }

    required init?(coder: NSCoder) {
        fatalError("init(coder:) has not been implemented")
    }

    func configure(with bubble: TranslatedBubble, fontScale: CGFloat, opacity: Double) {
        let textChanged = self.bubble?.translatedText != bubble.translatedText
        let scaleChanged = self.fontScale != fontScale

        self.bubble = bubble
        self.fontScale = fontScale
        self.opacity = opacity

        backgroundColor = bubble.backgroundColor.withAlpha(opacity).uiColor
        textLabel.text = bubble.translatedText
        textLabel.textColor = bubble.textColor.uiColor

        if bubble.isArtworkBackdrop {
            let luminance = 0.2126 * bubble.backgroundColor.red
                + 0.7152 * bubble.backgroundColor.green
                + 0.0722 * bubble.backgroundColor.blue
            let borderColor = luminance < 0.5
                ? UIColor.white.withAlphaComponent(0.18)
                : UIColor.black.withAlphaComponent(0.15)
            layer.borderColor = borderColor.cgColor
            layer.borderWidth = 0.5
            layer.shadowColor = UIColor.black.cgColor
            layer.shadowOpacity = 0.2
            layer.shadowRadius = 4
            layer.shadowOffset = CGSize(width: 0, height: 1)
        } else {
            layer.borderColor = nil
            layer.borderWidth = 0
            layer.shadowOpacity = 0
        }

        if textChanged || scaleChanged {
            needsFontUpdate = true
        }
        setNeedsLayout()
    }

    override func layoutSubviews() {
        super.layoutSubviews()

        layer.cornerRadius = min(min(bounds.width, bounds.height) * 0.22, 14)

        let insetRect = bounds.insetBy(dx: 4, dy: 2)
        textLabel.frame = insetRect.width > 0 && insetRect.height > 0 ? insetRect : bounds

        guard let bubble else { return }
        if bounds.size != lastLayoutSize || needsFontUpdate {
            lastLayoutSize = bounds.size
            needsFontUpdate = false
            let fontSize = ComicTranslationGeometry.bestFontSize(
                for: bubble.translatedText,
                in: textLabel.bounds.size,
                fontScale: fontScale
            )
            textLabel.font = ComicTranslationGeometry.bubbleFont(ofSize: fontSize)
        }
    }
}
