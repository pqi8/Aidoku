// swift-tools-version: 5.9
import PackageDescription

let package = Package(
    name: "LlamaCPP",
    platforms: [
        .iOS("16.4"),
        .macOS("13.3")
    ],
    products: [
        .library(
            name: "LlamaCPP",
            targets: ["llama"]
        )
    ],
    targets: [
        .binaryTarget(
            name: "llama",
            url: "https://github.com/ggml-org/llama.cpp/releases/download/b12887/llama-b12887-xcframework.zip",
            checksum: "fd7fa6f5df15c82551b816a08ccb9b7bcf998b70f1676ad435d71080c6e57cc0"
        )
    ]
)
