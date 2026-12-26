# Privacy Policy — Blaze ASR Chrome Extension

**Effective Date:** December 25, 2026  
**Extension Name:** Blaze ASR — Local GPU Voice-to-Text

## Zero Data Collection

**Blaze ASR — Local GPU Voice-to-Text** does **not** collect, store, sell, share, or transmit any personal data, user data, microphone audio, transcripts, browsing history, webpage contents, cookies, or telemetry to any external server, cloud service, or third party.

## How Your Audio & Text Are Processed

- **Microphone Audio:** Captured *only* after you explicitly click **Record** in the Chrome Side Panel. Audio is transmitted strictly over local OS standard I/O (`nativeMessaging`) to your own **Blaze ASR** desktop installation running on the exact same computer. No open network ports or remote APIs are used.
- **Plain-Text Insertion:** When you click **Paste into Page**, the extension inserts your transcribed plain text strictly into the currently focused text input or editor on your active browser tab (`activeTab` / `scripting`), or copies it to your local clipboard as a fallback.
- **Local Preferences:** Your UI toggle preference (*Clear after paste*) is stored solely in your browser's local storage (`chrome.storage.local`) and never leaves your device.

## Third-Party Services & Analytics

- None. The extension contains no analytics, no advertising, no tracking pixels, and no remote code.

## Contact

Questions or issues can be filed at:  
https://github.com/tidypy/BlazeACR/issues
