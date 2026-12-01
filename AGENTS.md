# Agent instructions

Always ship completed changes to `https://apps.local.pqi8.com` before wrapping up: commit all changes on `app-library` (only committed work ships) and run `./scripts/ship.sh`.

`./scripts/ship.sh` runs `~/repos/app-library/scripts/ship aidoku`, which pushes `app-library` to `origin` and triggers the `app-library` publish job to archive, sign, and deploy the new Aidoku build to `https://apps.local.pqi8.com`. Check publish status with `./scripts/ship.sh --status`.

For local verification builds, use `DEVELOPER_DIR=/Applications/Xcode-27.2.app/Contents/Developer` with `-skipPackagePluginValidation` and `-destination 'generic/platform=iOS'` (`llama.xcframework` is built for iOS device, not iOS Simulator).
