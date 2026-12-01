//
//  ReaderPageView.swift
//  Aidoku (iOS)
//
//  Created by Skitty on 8/15/22.
//

import AidokuRunner
import Gifu
import MarkdownUI
import Nuke
import SwiftUI
import Vision
import VisionKit
import ZIPFoundation

class ReaderPageView: UIView {
    weak var parent: UIViewController?

    private let temporaryPageStore: ReaderTemporaryPageStore

    let imageView = GIFImageView()
    let progressView = CircularProgressView(frame: CGRect(x: 0, y: 0, width: 40, height: 40))

    @available(iOS 16.0, *)
    var imageAnalaysisInteraction: ImageAnalysisInteraction? {
        imageView.interactions.first as? ImageAnalysisInteraction
    }

    private var textView: UIHostingController<MarkdownView>?

    private var _textRecognizer: Any?
    @available(iOS 18.0, *)
    var textRecognizer: TextRecognizer? {
        get { _textRecognizer as? TextRecognizer }
        set { _textRecognizer = newValue }
    }

    private var imageWidthConstraint: NSLayoutConstraint?
    private var imageHeightConstraint: NSLayoutConstraint?
    private var imageTask: ImageTask?
    private var sourceId: String?
    private var shouldShowLiveTextButton = false
    @available(iOS 16.0, *)
    private static let sharedImageAnalyzer = ImageAnalyzer()
    private var liveTextTask: Task<Void, Never>?
    private var liveTextGeneration = 0

    private var needsDictionaryOverlayRender = false
    private var dictionaryAnalysisTask: Task<Void, Never>?
    private let dictionaryOverlayContainerView = DictionaryOverlayPassthroughView()
    private let dictionaryOverlayController = DictionaryOverlayController()
    var onDictionaryOverlayTap: ((String, String, CGRect, [CGRect]) -> Void)? {
        get { dictionaryOverlayController.onLookup }
        set { dictionaryOverlayController.onLookup = newValue }
    }

    private var translationTask: Task<Void, Never>?
    private var translationGeneration = 0
    private let translationOverlayContainerView = TranslationOverlayContainerView()
    private let translationOverlayController = TranslationOverlayController()
    private var lastTranslatedEngineMode: TranslationEngineMode?
    private var lastTranslatedLocalModel: LocalLLMModel?
    private var activeTranslationEngineMode: TranslationEngineMode?
    private var activeTranslationLocalModel: LocalLLMModel?
    private(set) var currentComicTranslationState: PageTranslationState?
    var isComicTranslationActive = false
    var onComicTranslationStateChange: ((PageTranslationState) -> Void)?

    private var completion: ((Bool) -> Void)?

    // MARK: - Reload functionality properties
    private var currentPage: Page?
    private var currentImageRequest: ImageRequest?

    init(temporaryPageStore: ReaderTemporaryPageStore) {
        self.temporaryPageStore = temporaryPageStore
        super.init(frame: .zero)
        configure()
        constrain()
    }

    convenience init(parent: UIViewController?, temporaryPageStore: ReaderTemporaryPageStore) {
        self.init(temporaryPageStore: temporaryPageStore)
        self.parent = parent
    }

    required init?(coder: NSCoder) {
        fatalError("init(coder:) has not been implemented")
    }

    deinit {
        cancelDictionaryTextAnalysis()
        cancelComicTranslation(clearOverlay: true)
    }

    func configure() {
        progressView.trackColor = .quaternaryLabel
        progressView.progressColor = tintColor
        progressView.translatesAutoresizingMaskIntoConstraints = false
        addSubview(progressView)

        if #available(iOS 16.0, *), UserDefaults.standard.bool(forKey: "Reader.liveText"), ImageAnalyzer.isSupported {
            let interaction = ImageAnalysisInteraction()
            interaction.preferredInteractionTypes = .automatic
            imageView.addInteraction(interaction)
        }

        imageView.contentMode = .scaleAspectFit
        imageView.isUserInteractionEnabled = true
        imageView.translatesAutoresizingMaskIntoConstraints = false
        addSubview(imageView)

        translationOverlayContainerView.translatesAutoresizingMaskIntoConstraints = false
        imageView.addSubview(translationOverlayContainerView)
        translationOverlayController.containerView = translationOverlayContainerView

        dictionaryOverlayContainerView.translatesAutoresizingMaskIntoConstraints = false
        dictionaryOverlayContainerView.backgroundColor = .clear
        dictionaryOverlayContainerView.isUserInteractionEnabled = true
        imageView.addSubview(dictionaryOverlayContainerView)
        dictionaryOverlayController.containerView = dictionaryOverlayContainerView

        imageWidthConstraint = imageView.widthAnchor.constraint(equalTo: widthAnchor)
        imageWidthConstraint?.isActive = true
    }

    func constrain() {
        NSLayoutConstraint.activate([
            progressView.widthAnchor.constraint(equalToConstant: progressView.frame.width),
            progressView.heightAnchor.constraint(equalToConstant: progressView.frame.height),
            progressView.centerXAnchor.constraint(equalTo: centerXAnchor),
            progressView.centerYAnchor.constraint(equalTo: centerYAnchor),

            imageView.heightAnchor.constraint(lessThanOrEqualTo: heightAnchor),
            imageView.widthAnchor.constraint(lessThanOrEqualTo: widthAnchor),
            imageView.centerXAnchor.constraint(equalTo: centerXAnchor),
            imageView.centerYAnchor.constraint(equalTo: centerYAnchor),

            translationOverlayContainerView.topAnchor.constraint(equalTo: imageView.topAnchor),
            translationOverlayContainerView.leadingAnchor.constraint(equalTo: imageView.leadingAnchor),
            translationOverlayContainerView.trailingAnchor.constraint(equalTo: imageView.trailingAnchor),
            translationOverlayContainerView.bottomAnchor.constraint(equalTo: imageView.bottomAnchor),

            dictionaryOverlayContainerView.topAnchor.constraint(equalTo: imageView.topAnchor),
            dictionaryOverlayContainerView.leadingAnchor.constraint(equalTo: imageView.leadingAnchor),
            dictionaryOverlayContainerView.trailingAnchor.constraint(equalTo: imageView.trailingAnchor),
            dictionaryOverlayContainerView.bottomAnchor.constraint(equalTo: imageView.bottomAnchor)
        ])
    }

    override func layoutSubviews() {
        super.layoutSubviews()

        if needsDictionaryOverlayRender {
            renderDictionaryOverlaysIfNeeded()
        }
        if translationOverlayContainerView.bounds.size != imageView.bounds.size {
            imageView.layoutIfNeeded()
        }
        translationOverlayController.layoutOverlaysIfNeeded()
    }
}

extension ReaderPageView {
    func setPage(_ page: Page, sourceId: String? = nil, skipProcessing: Bool = false) async -> Bool {
        cancelComicTranslation(clearOverlay: true)

        // Store current page data for reload functionality
        self.currentPage = page

        if sourceId != nil {
            self.sourceId = sourceId
        }
        cancelLiveTextAnalysis()

        if var image = page.image {
            if !skipProcessing {
                if UserDefaults.standard.bool(forKey: "Reader.cropBorders") {
                    image = CropBordersProcessor().process(image) ?? image
                }
                if UserDefaults.standard.bool(forKey: "Reader.downsampleImages") {
                    image = DownsampleProcessor(width: UIScreen.main.bounds.width).process(image) ?? image
                } else if UserDefaults.standard.bool(forKey: "Reader.upscaleImages") {
                    image = UpscaleProcessor().process(image) ?? image
                }
            }
            setPageImage(image)
            return true
        } else if let zipURL = page.zipURL, let url = URL(string: zipURL), let filePath = page.imageURL {
            return await setPageImage(zipURL: url, filePath: filePath)
        } else if let urlString = page.imageURL, let url = URL(string: urlString) {
            return await setPageImage(url: url, context: page.context, sourceId: self.sourceId)
        } else if let base64 = page.base64 {
            return await setPageImage(base64: base64, key: page.hashValue)
        } else if let text = page.text {
            setPageText(text: text)
            return true
        } else {
            return false
        }
    }

    /// Creates the image request used to fetch a page image.
    static func imageRequest(url: URL, context: PageContext? = nil, sourceKey: String? = nil) async -> ImageRequest {
        let source: AidokuRunner.Source? = if let sourceKey {
            await SourceManager.shared.source(for: sourceKey)
        } else {
            nil
        }
        return await imageRequest(url: url, context: context, source: source)
    }

    static func imageRequest(url: URL, context: PageContext? = nil, source: AidokuRunner.Source?) async -> ImageRequest {
        let urlRequest = if !url.isFileURL, let source {
            await source.getModifiedImageRequest(url: url, context: context)
        } else {
            URLRequest(url: url)
        }

        var processors: [ImageProcessing] = []
        var usePageProcessor = false
        if let source {
            // only process pages if the source supports it and the image isn't downloaded
            // note: also skips processing raw data pages (assuming final data is already provided and doesn't need to be modified)
            //       this should probably be changed in the future to be more correct though
            if source.features.processesPages, !url.isFileURL {
                processors.append(PageInterceptorProcessor(source: source, pageContext: context))
                usePageProcessor = true
            }
        }
        if UserDefaults.standard.bool(forKey: "Reader.cropBorders") {
            processors.append(CropBordersProcessor())
        }
        if UserDefaults.standard.bool(forKey: "Reader.downsampleImages") {
            processors.append(DownsampleProcessor(width: UIScreen.main.bounds.width))
        } else if UserDefaults.standard.bool(forKey: "Reader.upscaleImages") {
            processors.append(UpscaleProcessor())
        }

        return ImageRequest(
            urlRequest: urlRequest,
            processors: processors,
            userInfo: [.processesKey: usePageProcessor]
        )
    }

    func setPageImage(url: URL, context: PageContext? = nil, sourceId: String? = nil) async -> Bool {
        // remove text view if it exists
        if let textView {
            textView.view.removeFromSuperview()
            textView.didMove(toParent: nil)
            self.textView = nil
        }

        let request: ImageRequest

        if let imageTask {
            switch imageTask.state {
                case .running:
                    if completion != nil {
                        completion!(imageView.image != nil)
                    }
                    return await withCheckedContinuation({ continuation in
                        self.completion = { success in
                            self.completion = nil
                            continuation.resume(returning: success)
                        }
                    })
                case .completed:
                    if imageView.image == nil {
                        request = imageTask.request
                    } else {
                        return true
                    }
                case .cancelled:
                    request = imageTask.request
            }
        } else {
            request = await Self.imageRequest(url: url, context: context, sourceKey: sourceId)
        }

        // Store current image request for reload functionality
        self.currentImageRequest = request

        if imageView.image == nil {
            progressView.setProgress(value: 0, withAnimation: false)
            progressView.isHidden = false
        }

        return await startImageTask(request)
    }

    private func startImageTask(_ request: ImageRequest) async -> Bool {
        imageTask = ImagePipeline.shared.loadImage(
            with: request,
            progress: { [weak self] _, completed, total in
                guard let self else { return }
                self.progressView.setProgress(value: Float(completed) / Float(total), withAnimation: false)
            },
            completion: { _ in }
        )
        // hide progress view when task completes
        defer {
            progressView.isHidden = true
            imageTask = nil
        }
        do {
            let response = try await imageTask?.response
            guard let response else {
                return false
            }
            setPageImage(response.image, gifData: response.container.type == .gif ? response.container.data : nil)
            completion?(true)
            return true
        } catch {
            // we can still send to image processor even if the request failed
            if request.userInfo[.processesKey] as? Bool == true {
                let processor = request.processors.first(where: { $0 is PageInterceptorProcessor }) as? PageInterceptorProcessor
                if let processor {
                    let result: Nuke.ImageContainer?
                    switch error {
                        case .dataLoadingFailed, .dataIsEmpty, .decodingFailed:
                            result = await Task.detached {
                                try? processor.processWithoutImage(request: request)
                            }.value
                        default:
                            result = nil
                    }
                    if let result {
                        setPageImage(result.image, gifData: result.type == .gif ? result.data : nil)
                        completion?(true)
                        return true
                    }
                }
            }
            completion?(false)
            return false
        }
    }

    func setPageImage(base64: String, key: Int) async -> Bool {
        // remove text view if it exists
        if let textView {
            textView.view.removeFromSuperview()
            textView.didMove(toParent: nil)
            self.textView = nil
        }

        let fullKey = "\(key)-\(ImageProcessingSettingsKey.getProcessorSettingsKey())"
        let request = ImageRequest(id: fullKey, data: { Data() })

        // Store current image request for reload functionality
        self.currentImageRequest = request

        progressView.setProgress(value: 0, withAnimation: false)
        progressView.isHidden = false
        defer { progressView.isHidden = true }

        if ImagePipeline.shared.cache.containsCachedImage(for: request) {
            let imageContainer = ImagePipeline.shared.cache.cachedImage(for: request)
            setPageImage(imageContainer?.image)
            return true
        }

        let image: UIImage? = await Task.detached {
            guard
                let imageData = Data(base64Encoded: base64),
                var image = UIImage(data: imageData)
            else {
                return nil
            }

            if UserDefaults.standard.bool(forKey: "Reader.cropBorders") {
                let processor = CropBordersProcessor()
                if let processedImage = processor.process(image) {
                    image = processedImage
                }
            }
            if UserDefaults.standard.bool(forKey: "Reader.downsampleImages") {
                let processor = await DownsampleProcessor(width: UIScreen.main.bounds.width)
                if let processedImage = processor.process(image) {
                    image = processedImage
                }
            } else if UserDefaults.standard.bool(forKey: "Reader.upscaleImages") {
                let processor = UpscaleProcessor()
                if let processedImage = processor.process(image) {
                    image = processedImage
                }
            }

            return image
        }.value
        guard let image else { return false }

        ImagePipeline.shared.cache.storeCachedImage(ImageContainer(image: image), for: request)
        setPageImage(image)

        return true
    }

    func setPageImage(zipURL: URL, filePath: String) async -> Bool {
        guard let extractedURL = await temporaryPageStore.storeArchiveEntry(
            from: zipURL,
            path: filePath
        ) else {
            return false
        }

        if filePath.lowercased().hasSuffix(".txt") {
            guard
                let data = try? Data(contentsOf: extractedURL),
                let text = String(data: data, encoding: .utf8)
            else {
                return false
            }
            setPageText(text: text)
            return true
        }

        // remove text view if it exists
        if let textView {
            textView.view.removeFromSuperview()
            textView.didMove(toParent: nil)
            self.textView = nil
        }

        return await setPageImage(url: extractedURL)
    }

    // match image constraints with image size
    func fixImageSize() {
        guard imageView.image != nil, imageView.image!.size.width > 0 else { return }

        imageHeightConstraint?.isActive = false
        imageWidthConstraint?.isActive = false

        if
            case let height = imageView.image!.size.height * (bounds.width / imageView.image!.size.width),
            height > bounds.height || UIScreen.main.bounds.width > UIScreen.main.bounds.height // fix for double pages
        {
            // max height, variable width
            let multiplier = imageView.image!.size.width / imageView.image!.size.height
            imageWidthConstraint = imageView.widthAnchor.constraint(
                equalTo: imageView.heightAnchor,
                multiplier: multiplier
            )
            imageHeightConstraint = imageView.heightAnchor.constraint(equalTo: heightAnchor)
        } else {
            // max width, variable height
            let multiplier = imageView.image!.size.height / imageView.image!.size.width
            imageWidthConstraint = imageView.widthAnchor.constraint(equalTo: widthAnchor)
            imageHeightConstraint = imageView.heightAnchor.constraint(
                equalTo: imageView.widthAnchor,
                multiplier: multiplier
            )
        }
        imageWidthConstraint?.isActive = true
        imageHeightConstraint?.isActive = true
    }

    func setPageText(text: String) {
        cancelDictionaryTextAnalysis()
        clearDictionaryOverlays()
        cancelComicTranslation(clearOverlay: true)
        imageView.image = nil
        progressView.isHidden = true

        let view = MarkdownView(text)

        if let textView {
            textView.rootView = view
        } else {
            textView = UIHostingController(rootView: view)
            guard let textView else { return }
            if #available(iOS 16.0, *) {
                textView.sizingOptions = .intrinsicContentSize
            }
            if #available(iOS 16.4, *) {
                // fixes text being shifted when navbar is hidden/shown
                textView.safeAreaRegions = []
            }
            textView.view.translatesAutoresizingMaskIntoConstraints = false
            if let parent {
                parent.addChild(textView)
                textView.didMove(toParent: parent)
            }
            addSubview(textView.view)

            NSLayoutConstraint.activate([
                textView.view.topAnchor.constraint(equalTo: topAnchor),
                textView.view.leadingAnchor.constraint(equalTo: leadingAnchor),
                textView.view.trailingAnchor.constraint(equalTo: trailingAnchor),
                // if the text string is too long, it'll just extend downwards out of bounds
                // we should probably make it scrollable as long as it doesn't mess with the existing swipe gesture
                textView.view.heightAnchor.constraint(greaterThanOrEqualTo: heightAnchor)
            ])
        }
    }

    func setPageImage(_ image: UIImage?, gifData: Data? = nil) {
        imageView.image = image
        if let gifData {
            imageView.animate(withGIFData: gifData)
        }
        fixImageSize()
        startLiveTextAnalysis()
        scheduleDictionaryTextAnalysis()
        scheduleComicTranslation(force: false)
    }
}

extension ReaderPageView {
    func clearLiveTextSelection() {
        if #available(iOS 16.0, *) {
            guard let interaction = imageAnalaysisInteraction else { return }
            interaction.resetTextSelection()
            guard let analysis = interaction.analysis else { return }
            interaction.analysis = nil
            interaction.analysis = analysis
            interaction.isSupplementaryInterfaceHidden = !shouldShowLiveTextButton
        }
    }

    private func scheduleDictionaryTextAnalysis() {
        needsDictionaryOverlayRender = false
        clearDictionaryOverlays()

        if #available(iOS 18.0, *) {
            DictionaryTextAnalysisScheduler.schedule(
                task: &dictionaryAnalysisTask,
                recognizer: &textRecognizer,
                image: imageView.image,
                language: currentPage?.language
            ) { [weak self] in
                self?.renderDictionaryOverlaysIfNeeded()
            }
        }
    }

    private func cancelDictionaryTextAnalysis() {
        if #available(iOS 18.0, *) {
            DictionaryTextAnalysisScheduler.cancel(
                task: &dictionaryAnalysisTask,
                recognizer: textRecognizer
            )
        }
    }

    func setLiveTextHidden(_ hidden: Bool) {
        if #available(iOS 16.0, *) {
            shouldShowLiveTextButton = !hidden
            // don't hide if the text highlighting is active
            guard imageAnalaysisInteraction?.selectableItemsHighlighted == false else { return }
            imageAnalaysisInteraction?.isSupplementaryInterfaceHidden = hidden
        }
    }

    // use Task to run LiveText analysis to prevent wide image jumps
    private func startLiveTextAnalysis() {
        guard
            #available(iOS 16.0, *),
            imageAnalaysisInteraction != nil,
            let image = imageView.image,
            (image.cgImage?.height ?? Int(image.size.height * image.scale)) <= 8192
        else {
            return
        }
        liveTextGeneration += 1
        let generation = liveTextGeneration
        liveTextTask?.cancel()
        liveTextTask = Task { [weak self] in
            guard !Task.isCancelled else { return }
            let analysis = try? await Self.sharedImageAnalyzer.analyze(image, configuration: .init([.text, .machineReadableCode]))
            guard !Task.isCancelled else { return }
            await MainActor.run {
                guard let self, generation == self.liveTextGeneration else { return }
                self.imageAnalaysisInteraction?.analysis = analysis
                if analysis != nil {
                    self.imageAnalaysisInteraction?.isSupplementaryInterfaceHidden = !self.shouldShowLiveTextButton
                }
            }
        }
    }

    private func cancelLiveTextAnalysis() {
        liveTextGeneration += 1
        liveTextTask?.cancel()
        liveTextTask = nil
        guard #available(iOS 16.0, *) else { return }
        imageAnalaysisInteraction?.analysis = nil
    }
}

// MARK: - Dictionary Overlay
extension ReaderPageView {
    private func clearDictionaryOverlays() {
        dictionaryOverlayController.clear()
    }

    private func renderDictionaryOverlaysIfNeeded() {
        guard imageView.bounds.width > 0 else {
            needsDictionaryOverlayRender = true
            return
        }

        needsDictionaryOverlayRender = false
        clearDictionaryOverlays()

        guard
            #available(iOS 18.0, *),
            AppSettings.dictionary.enable.get(),
            AppSettings.dictionary.textOverlayMode.get(),
            let textRecognizer,
            let image = imageView.image
        else {
            return
        }

        let overlays = textRecognizer.paragraphOverlays(in: imageView, imageSize: image.size)
        dictionaryOverlayController.render(overlays: overlays)
    }

    func dismissActiveDictionaryOverlay() -> Bool {
        dictionaryOverlayController.dismissActive()
    }

    func setDictionaryOverlayInteractionMode(_ mode: DictionaryOverlayInteractionMode) {
        dictionaryOverlayController.interactionMode = mode
    }
}

// MARK: - Image Reload Functionality
extension ReaderPageView {
    /// Reloads the current image by clearing its cache and re-fetching from the source
    func reloadCurrentImage() async -> Bool {
        guard let currentPage else {
            return false
        }

        // Clear the cache for the current image
        clearCurrentImageCache()

        // Clear the current image to show loading state
        imageView.image = nil

        // Reload the image using the original page data
        return await setPage(currentPage, sourceId: sourceId)
    }

    /// Clears the cache entry for the current image
    private func clearCurrentImageCache() {
        guard let currentPage else { return }

        let settingsKey = ImageProcessingSettingsKey.getProcessorSettingsKey()
        // Handle different image types
        if currentPage.imageURL != nil {
            // For URL-based images, use the stored request if available
            if let currentImageRequest {
                ImagePipeline.shared.cache.removeCachedImage(for: currentImageRequest)
            }
        }
        if currentPage.base64 != nil {
            // For base64 images
            let fullKey = "\(currentPage.hashValue)-\(settingsKey)"
            let request = ImageRequest(id: fullKey, data: { Data() })
            ImagePipeline.shared.cache.removeCachedImage(for: request)
        }
        if let zipURL = currentPage.zipURL, let url = URL(string: zipURL), let filePath = currentPage.imageURL {
            // For zip file images
            var hasher = Hasher()
            hasher.combine(url)
            hasher.combine(filePath)
            let key = String(hasher.finalize())
            let fullKey = "\(key)-\(settingsKey)"
            let request = ImageRequest(id: fullKey, data: { Data() })
            ImagePipeline.shared.cache.removeCachedImage(for: request)
        }
    }

    /// Splits the current image into left and right halves
    func splitImage() -> (left: UIImage, right: UIImage)? {
        guard let image = imageView.image, let cgImage = image.cgImage else { return nil }
        let splitX = CGFloat(cgImage.width) / 2
        let height = CGFloat(cgImage.height)
        guard
            let leftCGImage = cgImage.cropping(
                to: CGRect(x: 0, y: 0, width: splitX, height: height)
            ),
            let rightCGImage = cgImage.cropping(
                to: CGRect(x: splitX, y: 0, width: splitX, height: height)
            )
        else { return nil }

        return (
            UIImage(cgImage: leftCGImage, scale: image.scale, orientation: image.imageOrientation),
            UIImage(cgImage: rightCGImage, scale: image.scale, orientation: image.imageOrientation)
        )
    }
}

// MARK: - Comic Translation
extension ReaderPageView {
    private var pageTranslationIdentifier: String? {
        guard let currentPage else { return nil }
        let base = "\(currentPage.sourceId)|\(currentPage.chapterId)|\(currentPage.index)|\(currentPage.imageURL ?? currentPage.zipURL ?? "")"
        if
            currentPage.imageURL == nil,
            currentPage.zipURL == nil,
            currentPage.base64 == nil,
            let image = currentPage.image ?? imageView.image
        {
            return "\(base)|mem:\(ObjectIdentifier(image).hashValue)"
        }
        return base
    }

    func setComicTranslationActive(_ active: Bool) {
        isComicTranslationActive = active
        if active {
            translationOverlayController.setVisible(true, animated: true)
            let mode = AppSettings.translation.engine.get()
            let localModel = AppSettings.translation.localModel.get()
            if lastTranslatedEngineMode != mode || (mode == .localLLM && lastTranslatedLocalModel != localModel) {
                scheduleComicTranslation(force: false)
            }
        } else {
            cancelComicTranslation(clearOverlay: false)
            translationOverlayController.setVisible(false, animated: true)
        }
    }

    func refreshComicTranslation(force: Bool) {
        guard isComicTranslationActive else {
            clearComicTranslation()
            return
        }
        lastTranslatedEngineMode = nil
        lastTranslatedLocalModel = nil
        if force {
            translationOverlayController.clear()
        }
        scheduleComicTranslation(force: force)
    }

    func reapplyComicTranslationAppearance() {
        translationOverlayController.applyAppearanceSettings()
    }

    func clearComicTranslation() {
        cancelComicTranslation(clearOverlay: true)
    }

    private func cancelComicTranslation(clearOverlay: Bool) {
        translationGeneration += 1
        translationTask?.cancel()
        translationTask = nil
        activeTranslationEngineMode = nil
        activeTranslationLocalModel = nil
        translationOverlayController.setTranslating(false)
        if clearOverlay {
            lastTranslatedEngineMode = nil
            lastTranslatedLocalModel = nil
            currentComicTranslationState = nil
            translationOverlayController.clear()
        }
    }

    private func scheduleComicTranslation(force: Bool) {
        guard
            #available(iOS 18.0, *),
            isComicTranslationActive,
            let image = imageView.image,
            let pageIdentifier = pageTranslationIdentifier
        else {
            return
        }

        let mode = AppSettings.translation.engine.get()
        let localModel = AppSettings.translation.localModel.get()
        let sameActiveRequest = activeTranslationEngineMode == mode
            && (mode != .localLLM || activeTranslationLocalModel == localModel)
        if !force, translationTask != nil, sameActiveRequest {
            return
        }
        let sameTranslatedResult = lastTranslatedEngineMode == mode
            && (mode != .localLLM || lastTranslatedLocalModel == localModel)
        if !force, sameTranslatedResult, translationTask == nil {
            translationOverlayController.setVisible(true, animated: false)
            return
        }

        translationGeneration += 1
        let generation = translationGeneration
        translationTask?.cancel()
        translationTask = nil
        activeTranslationEngineMode = mode
        activeTranslationLocalModel = mode == .localLLM ? localModel : nil

        let chapterIdentifier = currentPage.map { "\($0.sourceId)|\($0.chapterId)" }
        let context = PageTranslationContext(
            pageIdentifier: pageIdentifier,
            chapterIdentifier: chapterIdentifier,
            chapterLanguage: currentPage?.language,
            readingRightToLeft: false
        )

        translationTask = ComicTranslationScheduler.schedule(
            image: image,
            context: context,
            mode: mode,
            priority: .visible,
            forceRefresh: force
        ) { [weak self] state in
            guard let self, generation == self.translationGeneration else { return }
            self.handleComicTranslationState(
                state,
                mode: mode,
                localModel: localModel,
                imageSize: image.size
            )
        }
    }

    private func handleComicTranslationState(
        _ state: PageTranslationState,
        mode: TranslationEngineMode,
        localModel: LocalLLMModel,
        imageSize: CGSize
    ) {
        currentComicTranslationState = state
        switch state {
            case .idle:
                translationOverlayController.setTranslating(false)
                onComicTranslationStateChange?(state)
            case .translating:
                translationOverlayController.setTranslating(true)
                onComicTranslationStateChange?(state)
            case let .translated(result):
                translationTask = nil
                activeTranslationEngineMode = nil
                activeTranslationLocalModel = nil
                translationOverlayController.setTranslating(false)
                guard let currentImage = imageView.image else { return }
                lastTranslatedEngineMode = mode
                lastTranslatedLocalModel = mode == .localLLM ? localModel : nil
                translationOverlayController.setVisible(isComicTranslationActive, animated: false)
                translationOverlayController.render(
                    bubbles: result.bubbles,
                    imageSize: currentImage.size.width > 0 ? currentImage.size : imageSize,
                    contentMode: .scaleAspectFit
                )
                onComicTranslationStateChange?(state)
            case .needsLanguagePack, .needsLocalModel, .failed:
                translationTask = nil
                activeTranslationEngineMode = nil
                activeTranslationLocalModel = nil
                translationOverlayController.setTranslating(false)
                onComicTranslationStateChange?(state)
        }
    }
}
