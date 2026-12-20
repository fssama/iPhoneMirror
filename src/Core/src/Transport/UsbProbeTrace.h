#pragma once

#include "Logging.h"

#include <chrono>
#include <format>
#include <string>
#include <string_view>
#include <utility>

namespace iPhoneMirror::transport {

// A single synchronous lookup runs on the capture thread. Keep per-attempt
// timings off the hot path and never log USB identifiers or descriptor data.
class UsbProbeTrace final {
    using Clock = std::chrono::steady_clock;
    inline static thread_local UsbProbeTrace* current_{};
    UsbProbeTrace* previous_{current_};
    Clock::time_point start_{Clock::now()};
    Clock::time_point phase_start_;
    std::string details_;

    static auto elapsed(Clock::time_point since) noexcept {
        return std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - since).count();
    }

public:
    UsbProbeTrace(std::string_view phase, bool usbdk, unsigned attempt,
        Clock::time_point phase_start) noexcept : phase_start_(phase_start) {
        current_ = this;
        try {
            details_ = std::format("usb_probe phase={} backend={} attempt={}",
                phase, usbdk ? "usbdk" : "libusb1", attempt);
            logging::write(logging::Level::Info, "usb",
                std::format("{} begin elapsed_ms={}", details_, elapsed(phase_start_)));
        } catch (...) {}
    }
    UsbProbeTrace(const UsbProbeTrace&) = delete;
    UsbProbeTrace& operator=(const UsbProbeTrace&) = delete;

    ~UsbProbeTrace() {
        current_ = previous_;
        try {
            logging::write(logging::Level::Info, "usb", std::format(
                "{} end attempt_ms={} elapsed_ms={}", details_, elapsed(start_), elapsed(phase_start_)));
        } catch (...) {}
    }

    template<class... Args>
    static void note(std::format_string<Args...> format, Args&&... args) noexcept {
        if (!current_) return;
        try { current_->details_ += std::format(format, std::forward<Args>(args)...); }
        catch (...) {}
    }

    // Preserve the return value and error handling of each libusb call.
    template<class F>
    static auto measure(std::string_view stage, F operation) {
        if (!current_) return operation();
        const auto start = Clock::now();
        const auto result = operation();
        note(" {}_ms={} {}_rc={}", stage, elapsed(start), stage, result);
        return result;
    }

    template<class F>
    static void timed(std::string_view stage, F operation) {
        if (!current_) return operation();
        const auto start = Clock::now();
        operation();
        note(" {}_ms={}", stage, elapsed(start));
    }
};

} // namespace iPhoneMirror::transport
